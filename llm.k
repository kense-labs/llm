// ============================================================================
// llm.k — 纯 K 语言 GPT-2 预训练引擎（忠实复现 karpathy/llm.c `train_gpt2.c`）
// ============================================================================
// 设计目标：零第三方依赖、无自动微分黑盒、全平坦连续内存布局，让你逐行看清
// 现代大语言模型预训练从 Embedding、Attention、前向/手写反向传播到 AdamW 的全流程。
//
// 核心模块一览：
//   1. 模型配置与平坦内存偏移表（Config / ParamOffsets / ActOffsets / Model）
//   2. GPT-2 风格高斯参数初始化（含残差投影 1/sqrt(2L) 缩放）
//   3. 全部 Transformer 算子的前向（Forward）与手写解析反向传播（Backward）：
//      - Token + Position 词嵌入（wte + wpe）
//      - Pre-LayerNorm（前归一化，f64 规约保精度）
//      - 线性层矩阵乘（MatMul，缓存友好访存顺序）
//      - 因果多头自注意力（Causal Multi-Head Attention，O(T^2) Softmax 反传）
//      - GELU 激活（tanh 近似 + 1 - tanh^2 防溢出求导）
//      - 残差连接（Residual，反向全量 `+=` 累加防覆盖）
//      - 权重共享输出头（Weight-Tied LM Head）+ Softmax + Cross-Entropy（支持 ignore_index = -1）
//   4. 完整前向/反向计算图串联（model_forward / model_backward）
//   5. 全局 L2 梯度裁剪、选择性 Weight Decay 的 AdamW、Warmup+Cosine 学习率调度
//   6. 贪婪/温度采样生成与小端二进制 Checkpoint 持久化

namespace llm;

import std;
import math;
import rand;
import binary;
import os;

// 二进制 Checkpoint 文件魔数（小端 ASCII "LLMK"）与版本号
const CKPT_MAGIC: u32 = 0x4B4D4C4C;
const CKPT_VERSION: u32 = 1;

// LayerNorm 方差防除零常数 epsilon，与 GPT-2 / PyTorch 默认值一致
const LN_EPS: f64 = 1e-5;

// GPT-2 GELU tanh 近似公式常量：0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
const GELU_SCALE: f64 = 0.7978845608028654; // sqrt(2 / pi)
const GELU_COEFF: f64 = 0.044715;

// ============================================================================
// 1. 模型超参数与平坦内存偏移表
// ============================================================================

// GPT-2 架构超参数：决定全部权重矩阵与中间激活的尺寸
struct Config {
    max_t:      i64 = 64,   // 最大上下文长度（位置编码表行数）
    vocab_size: i64 = 256,  // 词表大小 V（字节级为 256，数字任务为 14，GPT-2 为 50257）
    num_layers: i64 = 2,    // Transformer Block 层数 L
    num_heads:  i64 = 4,    // 多头注意力头数 nh（必须整除 channels）
    channels:   i64 = 64,   // 隐藏层维度 C（每个头的维度 hs = C / nh）
}

// 参数缓冲区偏移表：把 16 组权重连续打包进同一个 `params: f32[>..]` 数组中。
// 同样的偏移表也复用于 `grads`（梯度）、`m`（一阶矩）和 `v`（二阶矩），
// 训练时一次连续分配、零碎片、便于梯度裁剪与 Checkpoint 序列化。
struct ParamOffsets {
    wte:      i64 = 0, // Token Embedding 矩阵        [V, C]（与 LM Head 共享权重）
    wpe:      i64 = 0, // Position Embedding 矩阵     [max_T, C]
    ln1w:     i64 = 0, // 第 1 个 LayerNorm 缩放 gamma [L, C]
    ln1b:     i64 = 0, // 第 1 个 LayerNorm 偏置 beta  [L, C]
    qkvw:     i64 = 0, // 融合 Q/K/V 线性投影权重      [L, 3*C, C]
    qkvb:     i64 = 0, // 融合 Q/K/V 线性投影偏置      [L, 3*C]
    attprojw: i64 = 0, // 注意力输出投影权重           [L, C, C]
    attprojb: i64 = 0, // 注意力输出投影偏置           [L, C]
    ln2w:     i64 = 0, // 第 2 个 LayerNorm 缩放 gamma [L, C]
    ln2b:     i64 = 0, // 第 2 个 LayerNorm 偏置 beta  [L, C]
    fcw:      i64 = 0, // MLP 升维投影权重（C -> 4C）  [L, 4*C, C]
    fcb:      i64 = 0, // MLP 升维投影偏置             [L, 4*C]
    fcprojw:  i64 = 0, // MLP 降维投影权重（4C -> C）  [L, C, 4*C]
    fcprojb:  i64 = 0, // MLP 降维投影偏置             [L, C]
    lnfw:     i64 = 0, // 最终 LayerNorm 缩放 gamma    [C]
    lnfb:     i64 = 0, // 最终 LayerNorm 偏置 beta     [C]
    total:    i64 = 0, // 模型总参数量（float32 个数）
}

// 激活值缓冲区偏移表：前向传播缓存所有中间张量，供反向传播求导复用。
// `grads_acts`（激活梯度）共用完全相同的偏移表，避免维护两套容易错位的下标。
struct ActOffsets {
    encoded:   i64 = 0, // 词嵌入 + 位置编码输出        [B, T, C]
    ln1:       i64 = 0, // 每层 LN1 输出               [L, B, T, C]
    ln1_mean:  i64 = 0, // 每层 LN1 缓存均值（反传用）  [L, B, T]
    ln1_rstd:  i64 = 0, // 每层 LN1 缓存标准差倒数      [L, B, T]
    qkv:       i64 = 0, // 每层融合 Q/K/V 向量          [L, B, T, 3*C]
    atty:      i64 = 0, // 每层多头注意力加权输出       [L, B, T, C]
    preatt:    i64 = 0, // Softmax 前注意力打分矩阵     [L, B, nh, T, T]
    att:       i64 = 0, // Softmax 后注意力权重矩阵     [L, B, nh, T, T]
    attproj:   i64 = 0, // 注意力输出投影               [L, B, T, C]
    residual2: i64 = 0, // 第 1 次残差相加后的隐状态    [L, B, T, C]
    ln2:       i64 = 0, // 每层 LN2 输出               [L, B, T, C]
    ln2_mean:  i64 = 0, // 每层 LN2 缓存均值            [L, B, T]
    ln2_rstd:  i64 = 0, // 每层 LN2 缓存标准差倒数      [L, B, T]
    fch:       i64 = 0, // MLP 升维线性输出（GELU 前）  [L, B, T, 4*C]
    fch_gelu:  i64 = 0, // GELU 激活后的中间隐状态      [L, B, T, 4*C]
    fcproj:    i64 = 0, // MLP 降维投影输出             [L, B, T, C]
    residual3: i64 = 0, // 第 2 次残差相加（本层输出）  [L, B, T, C]
    lnf:       i64 = 0, // 最终 LayerNorm 输出          [B, T, C]
    lnf_mean:  i64 = 0, // 最终 LayerNorm 缓存均值      [B, T]
    lnf_rstd:  i64 = 0, // 最终 LayerNorm 缓存标准差倒数 [B, T]
    logits:    i64 = 0, // 词表未归一化打分             [B, T, V]
    probs:     i64 = 0, // Softmax 后的预测概率分布     [B, T, V]
    losses:    i64 = 0, // 每个 token 的交叉熵损失      [B, T]
    total:     i64 = 0, // 激活缓冲区总 float32 数量
}

// 顶层模型状态：仅包含 6 条连续 f32 缓冲区与元数据，无隐藏堆对象
root struct Model {
    cfg:        Config       = Config { .. },
    po:         ParamOffsets = ParamOffsets { .. },
    ao:         ActOffsets   = ActOffsets { .. },
    batch_size: i64          = 0,   // 当前激活缓冲区对应的 batch 大小 B
    seq_len:    i64          = 0,   // 当前激活缓冲区对应的序列长度 T
    mean_loss:  f64          = 0.0, // 最近一次前向传播的平均交叉熵损失
    params:     f32[>..]     = [],  // 所有可训练权重（连续存储）
    grads:      f32[>..]     = [],  // 对应权重的梯度缓冲区
    m:          f32[>..]     = [],  // AdamW 一阶矩估计（梯度滑动平均）
    v:          f32[>..]     = [],  // AdamW 二阶矩估计（梯度平方滑动平均）
    acts:       f32[>..]     = [],  // 前向激活缓存（随 (B, T) 按需复用）
    grads_acts: f32[>..]     = [],  // 反向激活梯度缓冲（每次反传前清零）
}

// 校验模型超参数合法性：所有维度必须为正，且 channels 必须能被 num_heads 整除
fn config_valid(cfg: const Config&) -> bool {
    return cfg.max_t > 0
        && cfg.vocab_size > 0
        && cfg.num_layers > 0
        && cfg.num_heads > 0
        && cfg.channels > 0
        && (cfg.channels % cfg.num_heads) == 0;
}

// 按顺序紧凑排布 16 组权重张量，计算各自的起始偏移和总参数量
fn compute_param_offsets(cfg: const Config&) -> ParamOffsets {
    let v = cfg.vocab_size;
    let c = cfg.channels;
    let max_t = cfg.max_t;
    let l = cfg.num_layers;
    var po = ParamOffsets { .. };
    var off: i64 = 0;

    po.wte = off;      off += v * c;
    po.wpe = off;      off += max_t * c;
    po.ln1w = off;     off += l * c;
    po.ln1b = off;     off += l * c;
    po.qkvw = off;     off += l * 3 * c * c;
    po.qkvb = off;     off += l * 3 * c;
    po.attprojw = off; off += l * c * c;
    po.attprojb = off; off += l * c;
    po.ln2w = off;     off += l * c;
    po.ln2b = off;     off += l * c;
    po.fcw = off;      off += l * 4 * c * c;
    po.fcb = off;      off += l * 4 * c;
    po.fcprojw = off;  off += l * c * 4 * c;
    po.fcprojb = off;  off += l * c;
    po.lnfw = off;     off += c;
    po.lnfb = off;     off += c;
    po.total = off;
    return po;
}

// 根据当前 (B, T) 计算所有前向激活张量的连续偏移
fn compute_act_offsets(cfg: const Config&, b: i64, t: i64) -> ActOffsets {
    let v = cfg.vocab_size;
    let c = cfg.channels;
    let l = cfg.num_layers;
    let nh = cfg.num_heads;
    let bt = b * t; // 将 (B, T) 展平为行维度，方便逐 token 并行和矩阵乘
    var ao = ActOffsets { .. };
    var off: i64 = 0;

    ao.encoded = off;   off += bt * c;
    ao.ln1 = off;       off += l * bt * c;
    ao.ln1_mean = off;  off += l * bt;
    ao.ln1_rstd = off;  off += l * bt;
    ao.qkv = off;       off += l * bt * 3 * c;
    ao.atty = off;      off += l * bt * c;
    ao.preatt = off;    off += l * b * nh * t * t;
    ao.att = off;       off += l * b * nh * t * t;
    ao.attproj = off;   off += l * bt * c;
    ao.residual2 = off; off += l * bt * c;
    ao.ln2 = off;       off += l * bt * c;
    ao.ln2_mean = off;  off += l * bt;
    ao.ln2_rstd = off;  off += l * bt;
    ao.fch = off;       off += l * bt * 4 * c;
    ao.fch_gelu = off;  off += l * bt * 4 * c;
    ao.fcproj = off;    off += l * bt * c;
    ao.residual3 = off; off += l * bt * c;
    ao.lnf = off;       off += bt * c;
    ao.lnf_mean = off;  off += bt;
    ao.lnf_rstd = off;  off += bt;
    ao.logits = off;    off += bt * v;
    ao.probs = off;     off += bt * v;
    ao.losses = off;    off += bt;
    ao.total = off;
    return ao;
}

// ============================================================================
// 2. 参数初始化与缓冲区管理
// ============================================================================

fn zero_f32(buf: f32[:]) {
    for i in buf.len { buf[i] = 0.0; }
}

// 用均值为 0、标准差为 stddev 的高斯分布填充权重切片
fn fill_normal(buf: f32[:], rng: rand::Rng&, stddev: f64) {
    for i in buf.len {
        buf[i] = rand::normal_f64(rng, 0.0, stddev) as f32;
    }
}

// 分配并按 GPT-2 论文规范初始化权重：
//   - 普通线性层与词嵌入：N(0, 0.02)
//   - 残差汇入层（attprojw / fcprojw）：N(0, 0.02 / sqrt(2 * L))，防止深层残差方差爆炸
//   - LayerNorm 缩放 gamma = 1.0，所有偏置 beta / bias = 0.0
fn model_init(model: Model&, cfg: Config, seed: u64) -> bool {
    if !config_valid(cfg) { return false; }
    model.cfg = cfg;
    model.po = compute_param_offsets(cfg);
    model.ao = ActOffsets { .. };
    model.batch_size = 0;
    model.seq_len = 0;
    model.mean_loss = 0.0;

    let n = model.po.total;
    model.params.resize(0);
    model.params.resize(n, 0.0);
    model.grads.resize(0);
    model.grads.resize(n, 0.0);
    model.m.resize(0);
    model.m.resize(n, 0.0);
    model.v.resize(0);
    model.v.resize(n, 0.0);
    model.acts.resize(0);
    model.grads_acts.resize(0);

    var rng = rand::from_seed(seed);
    let c = cfg.channels;
    let l = cfg.num_layers;
    let v = cfg.vocab_size;
    let max_t = cfg.max_t;
    let base_std = 0.02;
    // 每层有 2 次残差汇入（Attention 输出 + MLP 输出），共 2L 次累加
    let resid_std = 0.02 / sqrt((2 * l) as f64);

    fill_normal(model.params[model.po.wte..model.po.wte + v * c], rng, base_std);
    fill_normal(model.params[model.po.wpe..model.po.wpe + max_t * c], rng, base_std);

    // LayerNorm 初始为恒等缩放（gamma = 1, beta = 0）
    for i in l * c { model.params[model.po.ln1w + i] = 1.0; }
    for i in l * c { model.params[model.po.ln2w + i] = 1.0; }
    for i in c { model.params[model.po.lnfw + i] = 1.0; }

    fill_normal(model.params[model.po.qkvw..model.po.qkvw + l * 3 * c * c], rng, base_std);
    fill_normal(model.params[model.po.attprojw..model.po.attprojw + l * c * c], rng, resid_std);
    fill_normal(model.params[model.po.fcw..model.po.fcw + l * 4 * c * c], rng, base_std);
    fill_normal(model.params[model.po.fcprojw..model.po.fcprojw + l * c * 4 * c], rng, resid_std);
    return true;
}

// 懒分配激活缓冲区：当 (B, T) 与上次一致时直接复用，实现训练热循环零内存分配
fn ensure_acts(model: Model&, b: i64, t: i64) {
    if model.batch_size == b && model.seq_len == t && model.acts.len == model.ao.total {
        return;
    }
    model.batch_size = b;
    model.seq_len = t;
    model.ao = compute_act_offsets(model.cfg, b, t);
    model.acts.resize(0);
    model.acts.resize(model.ao.total, 0.0);
    model.grads_acts.resize(0);
    model.grads_acts.resize(model.ao.total, 0.0);
}

// 在每个优化步（第一个 micro-batch 之前）清零参数梯度
fn model_zero_grad(model: Model&) {
    zero_f32(model.grads[..]);
}

// ============================================================================
// 3. 基础算子前向与解析反向传播
//    核心约定：
//      - 所有 Forward 算子覆写（`=`）输出缓冲；
//      - 所有 Backward 算子一律累加（`+=`）到输入梯度与参数梯度！
//        这样残差分支汇合、权重共享（wte）和多 micro-batch 梯度累积都绝不会互相覆盖。
// ============================================================================

// [算子 1] 词嵌入 + 位置编码前向：out[b, t, :] = wte[inp[b, t], :] + wpe[t, :]
fn encoder_forward(
    out: f32[:],
    inp: const i32[:],
    wte: const f32[:],
    wpe: const f32[:],
    b: i64, t: i64, c: i64
) {
    for bi in b {
        for ti in t {
            let out_off = (bi * t + ti) * c;
            let ix = inp[bi * t + ti] as i64; // 当前位置的 token id
            let wte_off = ix * c;
            let wpe_off = ti * c;
            for ci in c {
                out[out_off + ci] = wte[wte_off + ci] + wpe[wpe_off + ci];
            }
        }
    }
}

// [算子 1 反传] 词嵌入查表的梯度是“散射累加”（scatter-add）：
// 同一个 token id 在 batch 中可能出现多次，因此必须用 `+=` 累加到对应行。
fn encoder_backward(
    dwte: f32[:],
    dwpe: f32[:],
    dout: const f32[:],
    inp: const i32[:],
    b: i64, t: i64, c: i64
) {
    for bi in b {
        for ti in t {
            let dout_off = (bi * t + ti) * c;
            let ix = inp[bi * t + ti] as i64;
            let dwte_off = ix * c;
            let dwpe_off = ti * c;
            for ci in c {
                let d = dout[dout_off + ci];
                dwte[dwte_off + ci] += d;
                dwpe[dwpe_off + ci] += d;
            }
        }
    }
}

// [算子 2] LayerNorm 前向：沿特征维度 C 独立归一化每个 token 向量
//   m = mean(x),  v = var(x),  s = 1 / sqrt(v + eps)
//   y_i = ((x_i - m) * s) * w_i + b_i
//   均值 m 与标准差倒数 s 用 f64 规约并缓存下来，避免反传时重复计算。
fn layernorm_forward(
    out: f32[:], mean: f32[:], rstd: f32[:],
    inp: const f32[:], weight: const f32[:], bias: const f32[:],
    bt: i64, c: i64
) {
    let inv_c = 1.0 / (c as f64);
    for row in bt {
        let off = row * c;
        // 1) 计算通道均值 m
        var m: f64 = 0.0;
        for i in c { m += inp[off + i]; }
        m *= inv_c;

        // 2) 计算通道方差 v 与标准差倒数 s = rstd
        var v: f64 = 0.0;
        for i in c {
            let diff = inp[off + i] - m;
            v += diff * diff;
        }
        v *= inv_c;
        let s = 1.0 / sqrt(v + LN_EPS);

        // 3) 归一化并施加可学习的仿射变换（gamma * x_hat + beta）
        for i in c {
            let n = (inp[off + i] - m) * s;
            out[off + i] = (n * weight[i] + bias[i]) as f32;
        }
        mean[row] = m as f32;
        rstd[row] = s as f32;
    }
}

// [算子 2 反传] LayerNorm 解析反向传播：
//   记 x_hat_i = (x_i - m) * s,  d_i = w_i * dout_i，由链式法则可得经典的“三项式”：
//     dx_i = s * (d_i - mean(d) - x_hat_i * mean(d * x_hat))
//   直觉理解：减去 mean(d) 抵消均值路径的梯度，减去 x_hat * mean(d * x_hat) 抵消方差路径的梯度。
fn layernorm_backward(
    dinp: f32[:], dweight: f32[:], dbias: f32[:],
    dout: const f32[:], inp: const f32[:], weight: const f32[:],
    mean: const f32[:], rstd: const f32[:],
    bt: i64, c: i64
) {
    let inv_c = 1.0 / (c as f64);
    for row in bt {
        let off = row * c;
        let m = mean[row] as f64;
        let s = rstd[row] as f64;

        // Pass 1：先规约出 mean(d) 与 mean(d * x_hat) 两个标量
        var dnorm_mean: f64 = 0.0;
        var dnorm_norm_mean: f64 = 0.0;
        for i in c {
            let norm = (inp[off + i] - m) * s;
            let dnorm = (weight[i] as f64) * dout[off + i];
            dnorm_mean += dnorm;
            dnorm_norm_mean += dnorm * norm;
        }
        dnorm_mean *= inv_c;
        dnorm_norm_mean *= inv_c;

        // Pass 2：同时累加 bias、weight 和 input 三路梯度
        for i in c {
            let norm = (inp[off + i] - m) * s;
            let dy = dout[off + i] as f64;
            let dnorm = weight[i] * dy;
            dbias[i] += dy as f32;
            dweight[i] += (norm * dy) as f32;
            let dval = (dnorm - dnorm_mean - norm * dnorm_norm_mean) * s;
            dinp[off + i] += dval as f32;
        }
    }
}

// [算子 3] 线性层矩阵乘前向：out[bt, oc] = inp[bt, c] @ weight[oc, c]^T (+ bias[oc])
// 权重按 [OC, C] 行主序存放（与 PyTorch `nn.Linear` 和 `llm.c` 一致），
// 内层循环 `i in c` 同时顺序读取 inp[row, :] 与 weight[o, :]，对 CPU 缓存和自动向量化非常友好。
fn matmul_forward(
    out: f32[:],
    inp: const f32[:],
    weight: const f32[:],
    bias: const f32[:],
    bt: i64, c: i64, oc: i64
) {
    let has_bias = bias.len > 0;
    for row in bt {
        let inp_off = row * c;
        let out_off = row * oc;
        for o in oc {
            var acc: f32 = if has_bias { bias[o] } else { 0.0 };
            let w_off = o * c;
            for i in c {
                acc += inp[inp_off + i] * weight[w_off + i];
            }
            out[out_off + o] = acc;
        }
    }
}

// [算子 3 反传] 线性层反向传播（支持无偏置层：传入空切片 `dbias` 即可，如 LM Head）：
//   dinp = dout @ weight      -> [bt, c]
//   dw   = dout^T @ inp       -> [oc, c]
//   db   = sum_row(dout)      -> [oc]
// 刻意将 `i in c` 放在最内层，使读写均为步长为 1 的连续地址，便于 LLVM/GCC 生成 SIMD FMA。
fn matmul_backward(
    dinp: f32[:], dweight: f32[:], dbias: f32[:],
    dout: const f32[:], inp: const f32[:], weight: const f32[:],
    bt: i64, c: i64, oc: i64
) {
    // 1) 对输入求导：dinp[row, :] += dout[row, o] * weight[o, :]
    for row in bt {
        let dinp_off = row * c;
        let dout_off = row * oc;
        for o in oc {
            let d = dout[dout_off + o];
            let w_off = o * c;
            for i in c {
                dinp[dinp_off + i] += d * weight[w_off + i];
            }
        }
    }
    // 2) 对权重与偏置求导：dw[o, :] += dout[row, o] * inp[row, :]
    let has_bias = dbias.len > 0;
    for o in oc {
        let dw_off = o * c;
        var b_acc: f32 = 0.0;
        for row in bt {
            let d = dout[row * oc + o];
            b_acc += d;
            let inp_off = row * c;
            for i in c {
                dweight[dw_off + i] += d * inp[inp_off + i];
            }
        }
        if has_bias { dbias[o] += b_acc; }
    }
}

// [算子 4] 因果多头自注意力前向（Causal Multi-Head Self-Attention）：
//   输入 qkv 形状为 [B, T, 3*C]，其中每个 token 的 3*C 按 [Q(C) | K(C) | V(C)] 拼接，
//   再拆分成 nh 个头，每头维度 hs = C / nh。
//   位置 ti 只能关注 t2 <= ti（因果掩码，防止模型偷看未来 token）。
fn attention_forward(
    out: f32[:], preatt: f32[:], att: f32[:],
    qkv: const f32[:],
    b: i64, t: i64, c: i64, nh: i64
) {
    let c3 = 3 * c;
    let hs = c / nh;
    let scale = (1.0 / sqrt(hs as f64)) as f32; // 缩放因子 1 / sqrt(d_k)，防止点积过大导致 Softmax 饱和

    for bi in b {
        for ti in t {
            for h in nh {
                let q_off = (bi * t + ti) * c3 + h * hs;
                let att_off = ((bi * nh + h) * t + ti) * t;

                // Pass 1：计算缩放点积得分 Q[ti] · K[t2] / sqrt(hs)（仅下三角 t2 <= ti）
                var maxval: f32 = -1e30;
                for t2 in 0..(ti + 1) {
                    let k_off = (bi * t + t2) * c3 + c + h * hs;
                    var val: f32 = 0.0;
                    for i in hs { val += qkv[q_off + i] * qkv[k_off + i]; }
                    val *= scale;
                    if val > maxval { maxval = val; }
                    preatt[att_off + t2] = val;
                }

                // Pass 2：减去最大值做数值稳定的 Softmax，未来位置 t2 > ti 严格置 0
                var expsum: f64 = 0.0;
                for t2 in 0..(ti + 1) {
                    let e = exp((preatt[att_off + t2] - maxval) as f64);
                    att[att_off + t2] = e as f32;
                    expsum += e;
                }
                let inv_sum = (1.0 / expsum) as f32;
                for t2 in t {
                    if t2 <= ti {
                        att[att_off + t2] *= inv_sum;
                    } else {
                        att[att_off + t2] = 0.0;
                    }
                }

                // Pass 3：按注意力权重对 V[0..=ti] 加权求和，写回对应头的通道切片
                let out_off = (bi * t + ti) * c + h * hs;
                for i in hs { out[out_off + i] = 0.0; }
                for t2 in 0..(ti + 1) {
                    let a = att[att_off + t2];
                    let v_off = (bi * t + t2) * c3 + 2 * c + h * hs;
                    for i in hs {
                        out[out_off + i] += a * qkv[v_off + i];
                    }
                }
            }
        }
    }
}

// [算子 4 反传] 因果多头自注意力反向传播：
//   按 Pass 3 -> Pass 2 -> Pass 1 逆序求导。
//   亮点优化：Softmax 反传利用恒等式 dpreatt[t2] = att[t2] * (datt[t2] - sum(att * datt))，
//   将单个查询 token 的复杂度从朴素双重循环的 O(T^2) 降为 O(T)，整体保持 O(T^2)！
fn attention_backward(
    dqkv: f32[:], dpreatt: f32[:], datt: f32[:],
    dout: const f32[:], qkv: const f32[:], att: const f32[:],
    b: i64, t: i64, c: i64, nh: i64
) {
    let c3 = 3 * c;
    let hs = c / nh;
    let scale = (1.0 / sqrt(hs as f64)) as f32;

    for bi in b {
        for ti in t {
            for h in nh {
                let q_off = (bi * t + ti) * c3 + h * hs;
                let att_off = ((bi * nh + h) * t + ti) * t;
                let dout_off = (bi * t + ti) * c + h * hs;

                // 逆 Pass 3：求 dV 与 datt，并顺便算出 dot = sum(att * datt)
                var dot: f64 = 0.0;
                for t2 in 0..(ti + 1) {
                    let a = att[att_off + t2];
                    let v_off = (bi * t + t2) * c3 + 2 * c + h * hs;
                    var da: f64 = 0.0;
                    for i in hs {
                        let dy = dout[dout_off + i];
                        da += (dy as f64) * qkv[v_off + i];
                        dqkv[v_off + i] += a * dy;
                    }
                    datt[att_off + t2] = da as f32;
                    dot += a * da;
                }

                // 逆 Pass 2（O(T) Softmax 雅可比向量积）+ 逆 Pass 1（Q·K^T 缩放点积求导）
                for t2 in 0..(ti + 1) {
                    let a = att[att_off + t2] as f64;
                    let da = datt[att_off + t2] as f64;
                    let dp = (a * (da - dot)) as f32;
                    dpreatt[att_off + t2] = dp;

                    let dp_scaled = dp * scale;
                    let k_off = (bi * t + t2) * c3 + c + h * hs;
                    for i in hs {
                        dqkv[q_off + i] += dp_scaled * qkv[k_off + i];
                        dqkv[k_off + i] += dp_scaled * qkv[q_off + i];
                    }
                }
            }
        }
    }
}

// [算子 5] GELU 前向（GPT-2 tanh 近似）：平滑版的 ReLU，负区间保留微弱梯度
fn gelu_forward(out: f32[:], inp: const f32[:]) {
    for i in inp.len {
        let x = inp[i] as f64;
        let cube = GELU_COEFF * x * x * x;
        let t = tanh(GELU_SCALE * (x + cube));
        out[i] = (0.5 * x * (1.0 + t)) as f32;
    }
}

// [算子 5 反传] GELU 解析求导：
//   用 `sech^2(u) = 1 - tanh(u)^2` 替代 `1 / cosh(u)^2`，即使 |x| 很大也绝不会出现 cosh 溢出 NaN。
fn gelu_backward(dinp: f32[:], inp: const f32[:], dout: const f32[:]) {
    for i in inp.len {
        let x = inp[i] as f64;
        let cube = GELU_COEFF * x * x * x;
        let t = tanh(GELU_SCALE * (x + cube));
        let sech2 = 1.0 - t * t;
        let darg = GELU_SCALE * (1.0 + 3.0 * GELU_COEFF * x * x);
        let local_grad = 0.5 * (1.0 + t) + 0.5 * x * sech2 * darg;
        dinp[i] += (local_grad * dout[i]) as f32;
    }
}

// [算子 6] 残差连接前向：out = a + b，为深层网络建立直通“梯度高速公路”
fn residual_forward(out: f32[:], a: const f32[:], b: const f32[:]) {
    for i in out.len { out[i] = a[i] + b[i]; }
}

// [算子 6 反传] 加法的梯度原样分流到两条支路（用 `+=` 累加，不破坏另一支路梯度）
fn residual_backward(da: f32[:], db: f32[:], dout: const f32[:]) {
    for i in dout.len {
        let d = dout[i];
        da[i] += d;
        db[i] += d;
    }
}

// [算子 7] 词表 Softmax 前向：将每个 token 的 V 维 logits 转为和为 1 的概率分布
fn softmax_forward(probs: f32[:], logits: const f32[:], bt: i64, v: i64) {
    for row in bt {
        let off = row * v;
        var maxval: f32 = logits[off];
        for i in 1..v {
            if logits[off + i] > maxval { maxval = logits[off + i]; }
        }
        var sum: f64 = 0.0;
        for i in v {
            let e = exp((logits[off + i] - maxval) as f64);
            probs[off + i] = e as f32;
            sum += e;
        }
        let inv = (1.0 / sum) as f32;
        for i in v { probs[off + i] *= inv; }
    }
}

// [算子 8] 交叉熵损失前向：返回 (有效 token 的平均 loss, 有效 token 个数)。
// 当 `targets[row] < 0`（如 prompt 掩码）时跳过该位置，不计入 loss 与分母。
fn crossentropy_forward(
    losses: f32[:], probs: const f32[:], targets: const i32[:],
    bt: i64, v: i64
) -> f64, i64 {
    var total_loss: f64 = 0.0;
    var valid: i64 = 0;
    for row in bt {
        let ix = targets[row] as i64;
        if ix < 0 || ix >= v {
            losses[row] = 0.0;
            continue;
        }
        var p = probs[row * v + ix] as f64;
        if p < 1e-30 { p = 1e-30; } // 防止 log(0) 产生 -inf
        let l = -log(p);
        losses[row] = l as f32;
        total_loss += l;
        valid += 1;
    }
    if valid == 0 { return 0.0, 0; }
    return total_loss / valid, valid;
}

// [算子 8 反传] Softmax + Cross-Entropy 融合求导：
//   数学上两者合并后极其简洁：dlogits[i] = (probs[i] - 1_{i == target}) * (1 / valid_count)
//   正确类别的 logit 被往上推（probs - 1 < 0），错误类别被往下压（probs > 0）。
fn crossentropy_softmax_backward(
    dlogits: f32[:], probs: const f32[:], targets: const i32[:],
    bt: i64, v: i64, dloss: f32
) {
    for row in bt {
        let ix = targets[row] as i64;
        if ix < 0 || ix >= v { continue; }
        let off = row * v;
        for i in v {
            let ind: f32 = if i == ix { 1.0 } else { 0.0 };
            dlogits[off + i] += (probs[off + i] - ind) * dloss;
        }
    }
}

// ============================================================================
// 4. 完整 GPT-2 前向与反向计算图串联
// ============================================================================

// 执行整网前向传播：
//   inputs[b * t] -> Encoder -> L × (LN1 -> QKV -> Attn -> Proj -> +Res -> LN2 -> MLP/GELU -> +Res)
//                 -> Final LN -> Weight-Tied LM Head -> Softmax -> Cross-Entropy Loss
// 若传入空 `targets`（如推理采样阶段），则只算到 probs，返回 -1.0。
fn model_forward(
    model: Model&,
    inputs: const i32[:],
    targets: const i32[:],
    b: i64, t: i64
) -> f64 {
    let v = model.cfg.vocab_size;
    let c = model.cfg.channels;
    let l_count = model.cfg.num_layers;
    let nh = model.cfg.num_heads;
    let bt = b * t;

    ensure_acts(model, b, t);

    let po = model.po;
    let ao = model.ao;
    let empty_bias: f32[0] = [];

    // 1) Token + Position 嵌入层
    encoder_forward(
        model.acts[ao.encoded..ao.encoded + bt * c],
        inputs,
        model.params[po.wte..po.wte + v * c],
        model.params[po.wpe..po.wpe + model.cfg.max_t * c],
        b, t, c
    );

    // 2) 依次流经 L 层 Pre-LN Transformer Block
    for l in l_count {
        // 第 0 层的输入来自 encoded，后续层来自上一层的 residual3
        let resid_off = if l == 0 { ao.encoded } else { ao.residual3 + (l - 1) * bt * c };
        let ln1_off = ao.ln1 + l * bt * c;
        let ln1_m_off = ao.ln1_mean + l * bt;
        let ln1_r_off = ao.ln1_rstd + l * bt;
        let qkv_off = ao.qkv + l * bt * 3 * c;
        let atty_off = ao.atty + l * bt * c;
        let preatt_off = ao.preatt + l * b * nh * t * t;
        let att_off = ao.att + l * b * nh * t * t;
        let attproj_off = ao.attproj + l * bt * c;
        let res2_off = ao.residual2 + l * bt * c;
        let ln2_off = ao.ln2 + l * bt * c;
        let ln2_m_off = ao.ln2_mean + l * bt;
        let ln2_r_off = ao.ln2_rstd + l * bt;
        let fch_off = ao.fch + l * bt * 4 * c;
        let gelu_off = ao.fch_gelu + l * bt * 4 * c;
        let fcproj_off = ao.fcproj + l * bt * c;
        let res3_off = ao.residual3 + l * bt * c;

        // 注意力子层：LN1 -> QKV 投影 -> 因果多头自注意力 -> 输出投影 -> 残差汇合
        layernorm_forward(
            model.acts[ln1_off..ln1_off + bt * c],
            model.acts[ln1_m_off..ln1_m_off + bt],
            model.acts[ln1_r_off..ln1_r_off + bt],
            model.acts[resid_off..resid_off + bt * c],
            model.params[po.ln1w + l * c..po.ln1w + (l + 1) * c],
            model.params[po.ln1b + l * c..po.ln1b + (l + 1) * c],
            bt, c
        );
        matmul_forward(
            model.acts[qkv_off..qkv_off + bt * 3 * c],
            model.acts[ln1_off..ln1_off + bt * c],
            model.params[po.qkvw + l * 3 * c * c..po.qkvw + (l + 1) * 3 * c * c],
            model.params[po.qkvb + l * 3 * c..po.qkvb + (l + 1) * 3 * c],
            bt, c, 3 * c
        );
        attention_forward(
            model.acts[atty_off..atty_off + bt * c],
            model.acts[preatt_off..preatt_off + b * nh * t * t],
            model.acts[att_off..att_off + b * nh * t * t],
            model.acts[qkv_off..qkv_off + bt * 3 * c],
            b, t, c, nh
        );
        matmul_forward(
            model.acts[attproj_off..attproj_off + bt * c],
            model.acts[atty_off..atty_off + bt * c],
            model.params[po.attprojw + l * c * c..po.attprojw + (l + 1) * c * c],
            model.params[po.attprojb + l * c..po.attprojb + (l + 1) * c],
            bt, c, c
        );
        residual_forward(
            model.acts[res2_off..res2_off + bt * c],
            model.acts[resid_off..resid_off + bt * c],
            model.acts[attproj_off..attproj_off + bt * c]
        );

        // 前馈 MLP 子层：LN2 -> 升维 4C -> GELU -> 降维 C -> 残差汇合
        layernorm_forward(
            model.acts[ln2_off..ln2_off + bt * c],
            model.acts[ln2_m_off..ln2_m_off + bt],
            model.acts[ln2_r_off..ln2_r_off + bt],
            model.acts[res2_off..res2_off + bt * c],
            model.params[po.ln2w + l * c..po.ln2w + (l + 1) * c],
            model.params[po.ln2b + l * c..po.ln2b + (l + 1) * c],
            bt, c
        );
        matmul_forward(
            model.acts[fch_off..fch_off + bt * 4 * c],
            model.acts[ln2_off..ln2_off + bt * c],
            model.params[po.fcw + l * 4 * c * c..po.fcw + (l + 1) * 4 * c * c],
            model.params[po.fcb + l * 4 * c..po.fcb + (l + 1) * 4 * c],
            bt, c, 4 * c
        );
        gelu_forward(
            model.acts[gelu_off..gelu_off + bt * 4 * c],
            model.acts[fch_off..fch_off + bt * 4 * c]
        );
        matmul_forward(
            model.acts[fcproj_off..fcproj_off + bt * c],
            model.acts[gelu_off..gelu_off + bt * 4 * c],
            model.params[po.fcprojw + l * c * 4 * c..po.fcprojw + (l + 1) * c * 4 * c],
            model.params[po.fcprojb + l * c..po.fcprojb + (l + 1) * c],
            bt, 4 * c, c
        );
        residual_forward(
            model.acts[res3_off..res3_off + bt * c],
            model.acts[res2_off..res2_off + bt * c],
            model.acts[fcproj_off..fcproj_off + bt * c]
        );
    }

    // 3) 最终 LayerNorm + 权重共享输出头（复用 wte 矩阵，无偏置）+ Softmax
    let last_res_off = ao.residual3 + (l_count - 1) * bt * c;
    layernorm_forward(
        model.acts[ao.lnf..ao.lnf + bt * c],
        model.acts[ao.lnf_mean..ao.lnf_mean + bt],
        model.acts[ao.lnf_rstd..ao.lnf_rstd + bt],
        model.acts[last_res_off..last_res_off + bt * c],
        model.params[po.lnfw..po.lnfw + c],
        model.params[po.lnfb..po.lnfb + c],
        bt, c
    );
    matmul_forward(
        model.acts[ao.logits..ao.logits + bt * v],
        model.acts[ao.lnf..ao.lnf + bt * c],
        model.params[po.wte..po.wte + v * c],
        empty_bias[..],
        bt, c, v
    );
    softmax_forward(
        model.acts[ao.probs..ao.probs + bt * v],
        model.acts[ao.logits..ao.logits + bt * v],
        bt, v
    );

    // 4) 若提供了监督标签，计算平均交叉熵损失
    if targets.len == bt {
        let loss, _ = crossentropy_forward(
            model.acts[ao.losses..ao.losses + bt],
            model.acts[ao.probs..ao.probs + bt * v],
            targets, bt, v
        );
        model.mean_loss = loss;
    } else {
        model.mean_loss = -1.0;
    }
    return model.mean_loss;
}

// 执行整网解析反向传播（严格按前向的完全逆序推进）：
//   每次调用前会清零 `grads_acts`，但不会清零 `model.grads`，以便支持多 micro-batch 梯度累积。
//   调用方应在每步开始前显式调用 `model_zero_grad(model)`。
fn model_backward(
    model: Model&,
    inputs: const i32[:],
    targets: const i32[:],
    b: i64, t: i64
) {
    let v = model.cfg.vocab_size;
    let c = model.cfg.channels;
    let l_count = model.cfg.num_layers;
    let nh = model.cfg.num_heads;
    let bt = b * t;
    let po = model.po;
    let ao = model.ao;

    // 统计有效监督位置数量，决定上游损失均值梯度 1 / valid
    var valid: i64 = 0;
    for i in bt {
        let ix = targets[i] as i64;
        if ix >= 0 && ix < v { valid += 1; }
    }
    if valid == 0 { return; }

    // 清零激活梯度缓存，确保后续全部 `+=` 累加从干净的 0 开始
    zero_f32(model.grads_acts[..]);

    // 1) Cross-Entropy + Softmax 联合反传 -> 得到 dlogits
    let dloss = (1.0 / valid) as f32;
    crossentropy_softmax_backward(
        model.grads_acts[ao.logits..ao.logits + bt * v],
        model.acts[ao.probs..ao.probs + bt * v],
        targets, bt, v, dloss
    );

    // 2) LM Head 反传：权重共享，梯度先累加到 `grads[po.wte..]`（末尾 encoder_backward 会再累加一次）
    var empty_dbias: f32[0] = [];
    matmul_backward(
        model.grads_acts[ao.lnf..ao.lnf + bt * c],
        model.grads[po.wte..po.wte + v * c],
        empty_dbias[..],
        model.grads_acts[ao.logits..ao.logits + bt * v],
        model.acts[ao.lnf..ao.lnf + bt * c],
        model.params[po.wte..po.wte + v * c],
        bt, c, v
    );

    // 3) 最终 LayerNorm 反传
    let last_res_off = ao.residual3 + (l_count - 1) * bt * c;
    layernorm_backward(
        model.grads_acts[last_res_off..last_res_off + bt * c],
        model.grads[po.lnfw..po.lnfw + c],
        model.grads[po.lnfb..po.lnfb + c],
        model.grads_acts[ao.lnf..ao.lnf + bt * c],
        model.acts[last_res_off..last_res_off + bt * c],
        model.params[po.lnfw..po.lnfw + c],
        model.acts[ao.lnf_mean..ao.lnf_mean + bt],
        model.acts[ao.lnf_rstd..ao.lnf_rstd + bt],
        bt, c
    );

    // 4) 从顶层 l = L-1 倒序回传至第 0 层
    var l = l_count - 1;
    while l >= 0 {
        let resid_off = if l == 0 { ao.encoded } else { ao.residual3 + (l - 1) * bt * c };
        let ln1_off = ao.ln1 + l * bt * c;
        let ln1_m_off = ao.ln1_mean + l * bt;
        let ln1_r_off = ao.ln1_rstd + l * bt;
        let qkv_off = ao.qkv + l * bt * 3 * c;
        let atty_off = ao.atty + l * bt * c;
        let preatt_off = ao.preatt + l * b * nh * t * t;
        let att_off = ao.att + l * b * nh * t * t;
        let attproj_off = ao.attproj + l * bt * c;
        let res2_off = ao.residual2 + l * bt * c;
        let ln2_off = ao.ln2 + l * bt * c;
        let ln2_m_off = ao.ln2_mean + l * bt;
        let ln2_r_off = ao.ln2_rstd + l * bt;
        let fch_off = ao.fch + l * bt * 4 * c;
        let gelu_off = ao.fch_gelu + l * bt * 4 * c;
        let fcproj_off = ao.fcproj + l * bt * c;
        let res3_off = ao.residual3 + l * bt * c;

        // 逆 MLP 子层：+Res -> fcproj -> GELU -> fc -> LN2
        residual_backward(
            model.grads_acts[res2_off..res2_off + bt * c],
            model.grads_acts[fcproj_off..fcproj_off + bt * c],
            model.grads_acts[res3_off..res3_off + bt * c]
        );
        matmul_backward(
            model.grads_acts[gelu_off..gelu_off + bt * 4 * c],
            model.grads[po.fcprojw + l * c * 4 * c..po.fcprojw + (l + 1) * c * 4 * c],
            model.grads[po.fcprojb + l * c..po.fcprojb + (l + 1) * c],
            model.grads_acts[fcproj_off..fcproj_off + bt * c],
            model.acts[gelu_off..gelu_off + bt * 4 * c],
            model.params[po.fcprojw + l * c * 4 * c..po.fcprojw + (l + 1) * c * 4 * c],
            bt, 4 * c, c
        );
        gelu_backward(
            model.grads_acts[fch_off..fch_off + bt * 4 * c],
            model.acts[fch_off..fch_off + bt * 4 * c],
            model.grads_acts[gelu_off..gelu_off + bt * 4 * c]
        );
        matmul_backward(
            model.grads_acts[ln2_off..ln2_off + bt * c],
            model.grads[po.fcw + l * 4 * c * c..po.fcw + (l + 1) * 4 * c * c],
            model.grads[po.fcb + l * 4 * c..po.fcb + (l + 1) * 4 * c],
            model.grads_acts[fch_off..fch_off + bt * 4 * c],
            model.acts[ln2_off..ln2_off + bt * c],
            model.params[po.fcw + l * 4 * c * c..po.fcw + (l + 1) * 4 * c * c],
            bt, c, 4 * c
        );
        layernorm_backward(
            model.grads_acts[res2_off..res2_off + bt * c],
            model.grads[po.ln2w + l * c..po.ln2w + (l + 1) * c],
            model.grads[po.ln2b + l * c..po.ln2b + (l + 1) * c],
            model.grads_acts[ln2_off..ln2_off + bt * c],
            model.acts[res2_off..res2_off + bt * c],
            model.params[po.ln2w + l * c..po.ln2w + (l + 1) * c],
            model.acts[ln2_m_off..ln2_m_off + bt],
            model.acts[ln2_r_off..ln2_r_off + bt],
            bt, c
        );

        // 逆注意力子层：+Res -> attproj -> Attention -> QKV -> LN1
        residual_backward(
            model.grads_acts[resid_off..resid_off + bt * c],
            model.grads_acts[attproj_off..attproj_off + bt * c],
            model.grads_acts[res2_off..res2_off + bt * c]
        );
        matmul_backward(
            model.grads_acts[atty_off..atty_off + bt * c],
            model.grads[po.attprojw + l * c * c..po.attprojw + (l + 1) * c * c],
            model.grads[po.attprojb + l * c..po.attprojb + (l + 1) * c],
            model.grads_acts[attproj_off..attproj_off + bt * c],
            model.acts[atty_off..atty_off + bt * c],
            model.params[po.attprojw + l * c * c..po.attprojw + (l + 1) * c * c],
            bt, c, c
        );
        attention_backward(
            model.grads_acts[qkv_off..qkv_off + bt * 3 * c],
            model.grads_acts[preatt_off..preatt_off + b * nh * t * t],
            model.grads_acts[att_off..att_off + b * nh * t * t],
            model.grads_acts[atty_off..atty_off + bt * c],
            model.acts[qkv_off..qkv_off + bt * 3 * c],
            model.acts[att_off..att_off + b * nh * t * t],
            b, t, c, nh
        );
        matmul_backward(
            model.grads_acts[ln1_off..ln1_off + bt * c],
            model.grads[po.qkvw + l * 3 * c * c..po.qkvw + (l + 1) * 3 * c * c],
            model.grads[po.qkvb + l * 3 * c..po.qkvb + (l + 1) * 3 * c],
            model.grads_acts[qkv_off..qkv_off + bt * 3 * c],
            model.acts[ln1_off..ln1_off + bt * c],
            model.params[po.qkvw + l * 3 * c * c..po.qkvw + (l + 1) * 3 * c * c],
            bt, c, 3 * c
        );
        layernorm_backward(
            model.grads_acts[resid_off..resid_off + bt * c],
            model.grads[po.ln1w + l * c..po.ln1w + (l + 1) * c],
            model.grads[po.ln1b + l * c..po.ln1b + (l + 1) * c],
            model.grads_acts[ln1_off..ln1_off + bt * c],
            model.acts[resid_off..resid_off + bt * c],
            model.params[po.ln1w + l * c..po.ln1w + (l + 1) * c],
            model.acts[ln1_m_off..ln1_m_off + bt],
            model.acts[ln1_r_off..ln1_r_off + bt],
            bt, c
        );
        l -= 1;
    }

    // 5) 词嵌入与位置编码反传：把输入端梯度累加回 wte（与 LM Head 梯度汇合）和 wpe
    encoder_backward(
        model.grads[po.wte..po.wte + v * c],
        model.grads[po.wpe..po.wpe + model.cfg.max_t * c],
        model.grads_acts[ao.encoded..ao.encoded + bt * c],
        inputs, b, t, c
    );
}

// ============================================================================
// 5. 优化器（AdamW）、梯度裁剪、学习率调度、采样生成与 Checkpoint
// ============================================================================

// 按常数缩放全部参数梯度（用于多 micro-batch 梯度累积后除以累计步数）
fn scale_grads(model: Model&, factor: f32) {
    for i in model.grads.len { model.grads[i] *= factor; }
}

// 全局 L2 梯度裁剪：防止训练早期出现异常尖峰梯度导致发散，返回裁剪前的梯度范数
fn model_clip_grad_norm(model: Model&, max_norm: f64) -> f64 {
    var sum_sq: f64 = 0.0;
    for i in model.grads.len {
        let g = model.grads[i] as f64;
        sum_sq += g * g;
    }
    let norm = sqrt(sum_sq);
    if max_norm > 0.0 && norm > max_norm {
        let scale = (max_norm / norm) as f32;
        for i in model.grads.len { model.grads[i] *= scale; }
    }
    return norm;
}

// 选择性权重衰减（GPT-2 / nanoGPT 最佳实践）：
// 仅对二维矩阵（Embedding 与线性层权重）施加 weight decay，不对偏置 bias 和 LayerNorm 缩放衰减。
fn should_decay(po: const ParamOffsets&, idx: i64) -> bool {
    if idx < po.ln1w { return true; }
    if idx >= po.qkvw && idx < po.qkvb { return true; }
    if idx >= po.attprojw && idx < po.attprojb { return true; }
    if idx >= po.fcw && idx < po.fcb { return true; }
    if idx >= po.fcprojw && idx < po.fcprojb { return true; }
    return false;
}

// 解耦权重衰减的 AdamW 更新：
//   m_t = beta1 * m_{t-1} + (1 - beta1) * g
//   v_t = beta2 * v_{t-1} + (1 - beta2) * g^2
//   m_hat = m_t / (1 - beta1^t),   v_hat = v_t / (1 - beta2^t)
//   p <- p - lr * (m_hat / (sqrt(v_hat) + eps) + wd * p)
fn model_update_adamw(
    model: Model&,
    lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64,
    step: i64
) {
    let bc1 = 1.0 - pow(beta1, step);
    let bc2 = 1.0 - pow(beta2, step);
    let po = model.po;

    for i in model.params.len {
        let p = model.params[i] as f64;
        let g = model.grads[i] as f64;
        let mi = beta1 * model.m[i] + (1.0 - beta1) * g;
        let vi = beta2 * model.v[i] + (1.0 - beta2) * g * g;
        model.m[i] = mi as f32;
        model.v[i] = vi as f32;
        let m_hat = mi / bc1;
        let v_hat = vi / bc2;
        let wd = if should_decay(po, i) { weight_decay * p } else { 0.0 };
        model.params[i] = (p - lr * (m_hat / (sqrt(v_hat) + eps) + wd)) as f32;
    }
}

// 线性预热（Warmup）+ 余弦退火（Cosine Decay）学习率调度
fn cosine_lr(step: i64, warmup_steps: i64, max_steps: i64, max_lr: f64, min_lr: f64) -> f64 {
    if warmup_steps > 0 && step <= warmup_steps {
        return max_lr * step / warmup_steps;
    }
    if step >= max_steps { return min_lr; }
    let progress = ((step - warmup_steps) as f64) / (max_steps - warmup_steps);
    let coeff = 0.5 * (1.0 + cos(PI * progress));
    return min_lr + coeff * (max_lr - min_lr);
}

// 自回归预测下一个 token：自动截取最后 max_t 个上下文。
// 当 temperature <= 0 时使用贪婪解码（argmax），否则按温度缩放后的概率分布采样。
fn model_sample_next(model: Model&, prompt: const i32[:], rng: rand::Rng&, temperature: f64) -> i32 {
    if prompt.len == 0 { return 0; }
    let start = if prompt.len > model.cfg.max_t { prompt.len - model.cfg.max_t } else { 0 };
    let window = prompt[start..];
    let t = window.len;
    let empty_targets: i32[0] = [];
    let _ = model_forward(model, window, empty_targets[..], 1, t);

    let v = model.cfg.vocab_size;
    let off = model.ao.logits + (t - 1) * v; // 取最后一个位置的词表打分
    if temperature <= 0.0 {
        var best: i64 = 0;
        var best_val = model.acts[off];
        for i in 1..v {
            if model.acts[off + i] > best_val {
                best_val = model.acts[off + i];
                best = i;
            }
        }
        return best as! i32;
    }

    var maxval = model.acts[off];
    for i in 1..v {
        if model.acts[off + i] > maxval { maxval = model.acts[off + i]; }
    }
    var probs: f64[>..] = [];
    probs.resize(v, 0.0);
    var sum: f64 = 0.0;
    for i in v {
        let e = exp((model.acts[off + i] - maxval) / temperature);
        probs[i] = e;
        sum += e;
    }
    // 逆变换采样（按累积分布函数 CDF 抽取）
    let coin = rand::next_f64(rng) * sum;
    var cdf: f64 = 0.0;
    for i in v {
        cdf += probs[i];
        if coin < cdf { return i as! i32; }
    }
    return (v - 1) as! i32;
}

// 将模型超参数和全部 FP32 权重以自描述小端二进制格式原子写入磁盘
fn model_save(model: const Model&, path: const u8[:]) -> bool {
    var out: u8[>..] = [];
    binary::write_u32le(out, CKPT_MAGIC);
    binary::write_u32le(out, CKPT_VERSION);
    binary::write_i64le(out, model.cfg.max_t);
    binary::write_i64le(out, model.cfg.vocab_size);
    binary::write_i64le(out, model.cfg.num_layers);
    binary::write_i64le(out, model.cfg.num_heads);
    binary::write_i64le(out, model.cfg.channels);
    binary::write_i64le(out, model.params.len);
    for i in model.params.len {
        binary::write_f32le(out, model.params[i]);
    }
    return os::write_file_atomic(path, out[..]);
}

// 从二进制 Checkpoint 完整恢复模型配置与权重（逐位精确还原）
fn model_load(model: Model&, path: const u8[:]) -> bool {
    var raw: u8[>..] = [];
    if !os::read_file(path, raw) { return false; }
    var r = binary::reader(raw[..]);

    let magic, ok0 = binary::read_u32le(r);
    let ver, ok1 = binary::read_u32le(r);
    if !ok0 || !ok1 || magic != CKPT_MAGIC || ver != CKPT_VERSION { return false; }

    let max_t, ok2 = binary::read_i64le(r);
    let vocab_size, ok3 = binary::read_i64le(r);
    let num_layers, ok4 = binary::read_i64le(r);
    let num_heads, ok5 = binary::read_i64le(r);
    let channels, ok6 = binary::read_i64le(r);
    let n_params, ok7 = binary::read_i64le(r);
    if !(ok2 && ok3 && ok4 && ok5 && ok6 && ok7) { return false; }

    let cfg = Config {
        max_t:      max_t,
        vocab_size: vocab_size,
        num_layers: num_layers,
        num_heads:  num_heads,
        channels:   channels,
    };
    if !model_init(model, cfg, 1) { return false; }
    if n_params != model.params.len { return false; }

    for i in n_params {
        let val, ok = binary::read_f32le(r);
        if !ok { return false; }
        model.params[i] = val;
    }
    return true;
}
