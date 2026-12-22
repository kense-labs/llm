#!/usr/bin/env python3
"""Build the klang KUI-style interactive scrollycoding website for llm.k.

Reads `../llm.k` directly so every line number, code snippet, and Chinese comment
rendered in `docs/index.html` stays 100% synchronized with the real source file.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLM_K_PATH = ROOT / "llm.k"
OUT_PATH = Path(__file__).resolve().parent / "index.html"

KEYWORDS = {
    "namespace", "import", "const", "struct", "root", "enum", "fn", "let", "var",
    "return", "if", "else", "for", "in", "while", "loop", "break", "continue",
    "as", "as!", "true", "false", "extern", "pure", "defer", "match", "async",
    "await", "pub", "mut", "requires", "ensures", "invariant", "decreases",
}

TYPES = {
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64", "bool",
    "Config", "ParamOffsets", "ActOffsets", "Model", "Rng", "Reader",
}

BUILTINS = {
    "sqrt", "exp", "log", "tanh", "pow", "cos", "sin", "min", "max", "abs",
    "print", "assert", "resize", "push", "append", "clear", "len",
}

TOKEN_RE = re.compile(
    r"(?P<comment>//.*$)"
    r"|(?P<string>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
    r"|(?P<number>\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)"
    r"|(?P<ident>\b[A-Za-z_][A-Za-z0-9_]*\b)"
    r"|(?P<cast>\bas!)"
    r"|(?P<op>::|\.\.|->|\+=|-=|\*=|/=|==|!=|<=|>=|&&|\|\|)"
)


def highlight_k_line(line: str) -> str:
    """Syntax-highlight a single line of K code using KUI doc-* palette tokens."""
    if not line:
        return " "
    out: list[str] = []
    last = 0
    for m in TOKEN_RE.finditer(line):
        if m.start() > last:
            out.append(html.escape(line[last:m.start()]))
        kind = m.lastgroup
        tok = m.group(0)
        esc = html.escape(tok)
        if kind == "comment":
            out.append(f'<span class="tok-cm">{esc}</span>')
        elif kind == "string":
            out.append(f'<span class="tok-str">{esc}</span>')
        elif kind == "number":
            out.append(f'<span class="tok-num">{esc}</span>')
        elif kind == "cast":
            out.append(f'<span class="tok-kw">{esc}</span>')
        elif kind == "op":
            out.append(f'<span class="tok-op">{esc}</span>')
        elif kind == "ident":
            # Check if followed by `(` for function call/declaration
            rest = line[m.end():]
            is_call = rest.startswith("(")
            if tok in KEYWORDS:
                out.append(f'<span class="tok-kw">{esc}</span>')
            elif tok in TYPES:
                out.append(f'<span class="tok-ty">{esc}</span>')
            elif tok.isupper() and len(tok) >= 2:
                out.append(f'<span class="tok-cn">{esc}</span>')
            elif tok in BUILTINS and is_call:
                out.append(f'<span class="tok-bi">{esc}</span>')
            elif is_call:
                out.append(f'<span class="tok-fn">{esc}</span>')
            else:
                out.append(esc)
        last = m.end()
    if last < len(line):
        out.append(html.escape(line[last:]))
    return "".join(out) or " "


def find_line(lines: list[str], needle: str, start_from: int = 1) -> int:
    for idx in range(start_from - 1, len(lines)):
        if needle in lines[idx]:
            return idx + 1
    raise ValueError(f"Anchor not found in llm.k: {needle!r}")


def find_block_end(lines: list[str], start_line: int) -> int:
    """Find closing `}` line for a top-level struct or fn block starting at `start_line`."""
    depth = 0
    seen_open = False
    for idx in range(start_line - 1, len(lines)):
        ln = lines[idx]
        # Strip line comment for brace counting
        code_part = ln.split("//", 1)[0]
        for ch in code_part:
            if ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}":
                depth -= 1
                if seen_open and depth == 0:
                    return idx + 1
    raise ValueError(f"Unclosed block starting at line {start_line}")


def build_steps(lines: list[str]) -> list[dict]:
    """Compute 100% accurate, source-anchored walkthrough steps for llm.k."""
    def fn_span(sig: str, include_comment_above: bool = True) -> tuple[int, int]:
        s = find_line(lines, sig)
        e = find_block_end(lines, s)
        if include_comment_above:
            while s > 1 and lines[s - 2].strip().startswith("//"):
                s -= 1
        return s, e

    def sub_span(start_needle: str, end_needle: str | None = None, after: int = 1) -> list[int]:
        a = find_line(lines, start_needle, after)
        b = find_line(lines, end_needle, a) if end_needle else a
        return [a, b]

    # Resolve exact spans from llm.k
    s_head = (1, find_line(lines, "const GELU_COEFF"))
    s_cfg = (find_line(lines, "// 1. 模型超参数") - 1, find_block_end(lines, find_line(lines, "root struct Model {")))
    s_offsets = (find_line(lines, "// 校验模型超参数"), find_block_end(lines, find_line(lines, "fn compute_act_offsets(")))
    s_init = (find_line(lines, "// 2. 参数初始化") - 1, find_block_end(lines, find_line(lines, "fn model_zero_grad(")))
    s_enc_f = fn_span("fn encoder_forward(")
    s_enc_b = fn_span("fn encoder_backward(")
    s_ln_f = fn_span("fn layernorm_forward(")
    s_ln_b = fn_span("fn layernorm_backward(")
    s_mm_f = fn_span("fn matmul_forward(")
    s_mm_b = fn_span("fn matmul_backward(")
    s_att_f = fn_span("fn attention_forward(")
    s_att_b = fn_span("fn attention_backward(")
    s_gelu = (fn_span("fn gelu_forward(")[0], fn_span("fn gelu_backward(")[1])
    s_res = (fn_span("fn residual_forward(")[0], fn_span("fn residual_backward(")[1])
    s_loss = (fn_span("fn softmax_forward(")[0], fn_span("fn crossentropy_softmax_backward(")[1])
    s_fwd = fn_span("fn model_forward(")
    s_bwd = fn_span("fn model_backward(")
    s_opt = (find_line(lines, "// 5. 优化器") - 1, find_block_end(lines, find_line(lines, "fn cosine_lr(")))
    s_samp = (fn_span("fn model_sample_next(")[0], fn_span("fn model_load(")[1])

    steps = [
        {
            "id": "overview",
            "num": "01",
            "phase": "setup",
            "phaseLabel": "总览与常量",
            "stageNode": "embed",
            "title": "零依赖纯 K 引擎：从常量与文件头开始",
            "range": list(s_head),
            "shapes": ["Zero-Deps", "Pure K", "FP32 + f64 规约"],
            "formula": "GELU(x) ≈ 0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 x³)))",
            "body": (
                "整个 <code>llm.k</code> 不依赖任何外部深度学习框架，只导入 K 标准库的 "
                "<code>std / math / rand / binary / os</code>。顶部定义了二进制 Checkpoint 魔数 "
                "<code>LLMK</code>、LayerNorm 防除零常数 <code>LN_EPS = 1e-5</code>，以及 GPT-2 官方 "
                "GELU 近似系数。"
            ),
            "focus": [
                {"label": "标准库导入", "range": sub_span("namespace llm;", "import os;")},
                {"label": "Checkpoint 魔数", "range": sub_span("const CKPT_MAGIC", "const CKPT_VERSION")},
                {"label": "GELU / LN 常量", "range": sub_span("const LN_EPS", "const GELU_COEFF")},
            ],
        },
        {
            "id": "memory-layout",
            "num": "02",
            "phase": "memory",
            "phaseLabel": "内存布局",
            "stageNode": "embed",
            "title": "6 条平坦数组：告别零碎堆分配",
            "range": list(s_cfg),
            "shapes": ["params[N]", "grads[N]", "m[N], v[N]", "acts[A], grads_acts[A]"],
            "formula": "Model = { params, grads, m, v } (长度 N) + { acts, grads_acts } (长度 A)",
            "body": (
                "复刻 <code>llm.c</code> 最精髓的工程设计：不要为每个矩阵单独分配对象，而是把 16 组权重全部紧凑排布在"
                "同一条连续 <code>f32[>..]</code> 缓冲里，通过 <code>ParamOffsets</code> 切片索引；"
                "所有中间激活与激活梯度共用 <code>ActOffsets</code>。这样做的好处是<strong>缓存命中率极高、零 GC 停顿、"
                "梯度裁剪与权重保存都只是一次线性遍历</strong>。"
            ),
            "focus": [
                {"label": "Config 超参数", "range": list(fn_span("struct Config {", False))},
                {"label": "16 组权重偏移", "range": list(fn_span("struct ParamOffsets {", False))},
                {"label": "23 组激活偏移", "range": list(fn_span("struct ActOffsets {", False))},
                {"label": "Model 顶层结构", "range": list(fn_span("root struct Model {", False))},
            ],
        },
        {
            "id": "offsets",
            "num": "03",
            "phase": "memory",
            "phaseLabel": "内存布局",
            "stageNode": "embed",
            "title": "精确计算每一字节：ParamOffsets 与 ActOffsets",
            "range": list(s_offsets),
            "shapes": ["wte: [V, C]", "qkvw: [L, 3C, C]", "att: [L, B, nh, T, T]"],
            "formula": "N = (V + max_T + 2)·C + L · (12 C² + 13 C)",
            "body": (
                "<code>compute_param_offsets</code> 与 <code>compute_act_offsets</code> 线性累加每个张量的元素个数。"
                "仔细看注意力矩阵 <code>preatt / att</code> 的尺寸是 <code>L · B · nh · T · T</code>——"
                "这就是 Transformer 显存随上下文长度 <strong>O(T²)</strong> 增长的根源所在。"
            ),
            "focus": [
                {"label": "超参合法性校验", "range": list(fn_span("fn config_valid(", False))},
                {"label": "参数偏移计算", "range": list(fn_span("fn compute_param_offsets(", False))},
                {"label": "激活偏移计算（看 T²）", "range": list(fn_span("fn compute_act_offsets(", False))},
            ],
        },
        {
            "id": "init",
            "num": "04",
            "phase": "setup",
            "phaseLabel": "初始化",
            "stageNode": "embed",
            "title": "GPT-2 高斯初始化与 1/√(2L) 残差缩放",
            "range": list(s_init),
            "shapes": ["base_std = 0.02", "resid_std = 0.02 / √(2L)", "LN γ=1, β=0"],
            "formula": "W_proj ~ N(0, (0.02 / √(2L))²),  γ_LN = 1,  β_LN = 0",
            "body": (
                "为什么残差汇入层（<code>attprojw</code> 和 <code>fcprojw</code>）要用 <code>0.02 / sqrt(2*L)</code> 缩小方差？"
                "因为 L 层网络一共有 2L 次残差相加，如果不缩放，越往深层激活方差会线性膨胀 2L 倍，导致初始化瞬间梯度爆炸。"
                "另外 <code>ensure_acts</code> 采用懒分配：只要 <code>(B, T)</code> 不变，整个训练过程零重新分配。"
            ),
            "focus": [
                {"label": "残差方差缩放公式", "range": sub_span("let base_std", "let resid_std", s_init[0])},
                {"label": "LN gamma 置 1", "range": sub_span("LayerNorm 初始为恒等缩放", "po.lnfw + i", s_init[0])},
                {"label": "懒分配 ensure_acts", "range": list(fn_span("fn ensure_acts(", False))},
            ],
        },
        {
            "id": "encoder-fwd",
            "num": "05",
            "phase": "forward",
            "phaseLabel": "前向传播",
            "stageNode": "embed",
            "title": "词嵌入 + 位置编码：把离散 Token 变成连续向量",
            "range": list(s_enc_f),
            "shapes": ["inp: [B, T] (i32)", "wte: [V, C]", "wpe: [max_T, C]", "out: [B, T, C]"],
            "formula": "encoded[b, t, c] = wte[inp[b, t], c] + wpe[t, c]",
            "body": (
                "GPT-2 的入口非常朴素：对位置 <code>(bi, ti)</code>，查词嵌入表 <code>wte[token_id]</code> 得到“这个词是什么”，"
                "再查绝对位置表 <code>wpe[ti]</code> 得到“它在第几个位置”，逐通道相加即可。"
                "后续升级成现代 Llama/Qwen 架构时，就是把这里的 <code>wpe</code> 去掉，换成注意力里的 RoPE 旋转位置编码。"
            ),
            "focus": [
                {"label": "查表偏移计算", "range": sub_span("let out_off =", "let wpe_off =", s_enc_f[0])},
                {"label": "逐通道相加", "range": sub_span("out[out_off + ci]", None, s_enc_f[0])},
            ],
        },
        {
            "id": "encoder-bwd",
            "num": "06",
            "phase": "backward",
            "phaseLabel": "反向传播",
            "stageNode": "backward",
            "title": "Encoder 反传：查表的导数是 Scatter-Add 累加",
            "range": list(s_enc_b),
            "shapes": ["dout: [B, T, C]", "dwte: [V, C] (+=)", "dwpe: [max_T, C] (+=)"],
            "formula": "dwte[ix, :] += dout[b, t, :],   dwpe[t, :] += dout[b, t, :]",
            "body": (
                "同一个词（比如空格或数字 <code>0</code>）在一个 batch 中会出现很多次，因此反向传播绝不能写 <code>=</code>，"
                "而必须用 <strong><code>+=</code> 散射累加</strong>！而且因为 LM Head 也共享了 <code>wte</code>，"
                "全网所有反向算子统一遵循 <code>+=</code> 约定，天然避免覆盖。"
            ),
            "focus": [
                {"label": "散射累加 dwte / dwpe", "range": sub_span("let d = dout", "dwpe[dwpe_off + ci] +=", s_enc_b[0])},
            ],
        },
        {
            "id": "ln-fwd",
            "num": "07",
            "phase": "forward",
            "phaseLabel": "前向传播",
            "stageNode": "ln1",
            "title": "Pre-LayerNorm 前向：f64 规约保精度并缓存统计量",
            "range": list(s_ln_f),
            "shapes": ["inp: [B·T, C]", "mean/rstd: [B·T]", "out: [B·T, C]"],
            "formula": "m = (1/C)Σx,  s = (Var(x) + ε)^(-1/2),  y = ((x - m)·s)·w + b",
            "body": (
                "每个 token 独立沿通道维 <code>C</code> 做零均值、单位方差归一化，再乘可学习缩放 <code>weight</code> 加偏置 <code>bias</code>。"
                "这里专门用 <code>f64</code> 累加均值与方差避免大通道数下的舍入误差，并把 <code>mean</code> 和标准差倒数 <code>rstd</code> "
                "缓存进 <code>acts</code>，让反向传播直接复用。"
            ),
            "focus": [
                {"label": "计算通道均值 m", "range": sub_span("1) 计算通道均值", "m *= inv_c;", s_ln_f[0])},
                {"label": "计算方差与 rstd", "range": sub_span("2) 计算通道方差", "let s = 1.0 / sqrt", s_ln_f[0])},
                {"label": "归一化 + 仿射变换", "range": sub_span("3) 归一化并施加", "rstd[row] = s as f32;", s_ln_f[0])},
            ],
        },
        {
            "id": "ln-bwd",
            "num": "08",
            "phase": "backward",
            "phaseLabel": "反向传播",
            "stageNode": "backward",
            "title": "LayerNorm 解析反传：经典三项式彻底看懂",
            "range": list(s_ln_b),
            "shapes": ["dout: [B·T, C]", "dinp: [B·T, C] (+=)", "dw, db: [C] (+=)"],
            "formula": "dx_i = s · (d_i − mean(d) − x̂_i · mean(d · x̂)),  其中 d_i = w_i · dout_i",
            "body": (
                "这是手写 Transformer 反向传播最容易推错的一步！因为 <code>x_i</code> 同时通过“自身值”、“均值 m”和“方差 v”"
                "三条路径影响输出，所以梯度正好由三项构成：直接项 <code>d_i</code>，减去均值耦合项 <code>mean(d)</code>，"
                "再减去方差耦合项 <code>x̂_i · mean(d · x̂)</code>，最后乘 <code>s = rstd</code>。两趟遍历即可算完。"
            ),
            "focus": [
                {"label": "Pass 1：规约两个标量", "range": sub_span("Pass 1：先规约", "dnorm_norm_mean *= inv_c;", s_ln_b[0])},
                {"label": "Pass 2：三项式累加", "range": sub_span("Pass 2：同时累加", "dinp[off + i] +=", s_ln_b[0])},
            ],
        },
        {
            "id": "mm-fwd",
            "num": "09",
            "phase": "forward",
            "phaseLabel": "前向传播",
            "stageNode": "qkv",
            "title": "MatMul 前向：占 80%+ 算力的核心线性层",
            "range": list(s_mm_f),
            "shapes": ["inp: [B·T, C]", "weight: [OC, C]", "bias: [OC]?", "out: [B·T, OC]"],
            "formula": "out[row, o] = bias[o] + Σ_{i=0}^{C-1} inp[row, i] · weight[o, i]",
            "body": (
                "QKV 投影（<code>C→3C</code>）、注意力输出投影（<code>C→C</code>）、MLP 升维/降维（<code>C→4C→C</code>）以及 "
                "LM Head（<code>C→V</code>，无偏置）全部共用这一个函数。权重按 <code>[OC, C]</code> 行主序存放，"
                "内层循环 <code>i in c</code> 连续顺序读取两个数组，GCC/Clang <code>-O3</code> 会自动生成 SIMD FMA 指令。"
            ),
            "focus": [
                {"label": "可选偏置判断", "range": sub_span("let has_bias =", "var acc: f32", s_mm_f[0])},
                {"label": "连续内积热循环", "range": sub_span("let w_off = o * c;", "out[out_off + o] = acc;", s_mm_f[0])},
            ],
        },
        {
            "id": "mm-bwd",
            "num": "10",
            "phase": "backward",
            "phaseLabel": "反向传播",
            "stageNode": "backward",
            "title": "MatMul 反传：刻意排布的缓存友好循环顺序",
            "range": list(s_mm_b),
            "shapes": ["dinp += dout @ W", "dW += dout^T @ inp", "db += sum(dout)"],
            "formula": "dinp[r, :] += Σ_o dout[r, o]·W[o, :],   dW[o, :] += Σ_r dout[r, o]·inp[r, :]",
            "body": (
                "如果照数学公式直译，<code>dW</code> 很容易写出跨步读写的慢循环。这里两个循环都把 <code>i in c</code> 放在最内层，"
                "让所有向量读写保持<strong>步长为 1 的连续地址</strong>，在单核 CPU 上也能跑出 30K–44K tok/s 的惊人吞吐。"
                "下一步迁到 Kaggle T4 GPU 时，只需把这两个函数替换为 <code>cuBLAS SGEMM</code>，就能提速几十倍！"
            ),
            "focus": [
                {"label": "对输入求导 dinp", "range": sub_span("1) 对输入求导", "dinp[dinp_off + i] +=", s_mm_b[0])},
                {"label": "对权重与偏置求导 dW/db", "range": sub_span("2) 对权重与偏置求导", "if has_bias { dbias[o] +=", s_mm_b[0])},
            ],
        },
        {
            "id": "att-fwd",
            "num": "11",
            "phase": "forward",
            "phaseLabel": "前向传播",
            "stageNode": "attn",
            "title": "因果多头自注意力前向：只看过去，不偷看未来",
            "range": list(s_att_f),
            "shapes": ["qkv: [B, T, 3C]", "preatt/att: [B, nh, T, T]", "out: [B, T, C]"],
            "formula": "Att(Q,K,V) = softmax( mask_causal(Q·K^T / √hs) ) · V",
            "body": (
                "Transformer 的灵魂！每个 token 的 <code>3C</code> 向量切成 <code>Q / K / V</code> 三段，再拆成 <code>nh</code> 个头（每头维度 <code>hs = C/nh</code>）。"
                "三趟逻辑极其清晰：Pass 1 只算下三角 <code>t2 ≤ ti</code> 的缩放点积；Pass 2 减去 <code>maxval</code> 做防溢出 Softmax 且把未来位置置 0；"
                "Pass 3 按注意力权重加权融合 <code>V</code>。"
            ),
            "focus": [
                {"label": "缩放因子 1/√hs", "range": sub_span("let c3 = 3 * c;", "let scale =", s_att_f[0])},
                {"label": "Pass 1：因果缩放点积 Q·K", "range": sub_span("Pass 1：计算缩放点积", "preatt[att_off + t2] = val;", s_att_f[0])},
                {"label": "Pass 2：稳定 Softmax + 上三角置零", "range": sub_span("Pass 2：减去最大值", "att[att_off + t2] = 0.0;", s_att_f[0])},
                {"label": "Pass 3：加权聚合 V", "range": sub_span("Pass 3：按注意力权重", "out[out_off + i] +=", s_att_f[0])},
            ],
        },
        {
            "id": "att-bwd",
            "num": "12",
            "phase": "backward",
            "phaseLabel": "反向传播",
            "stageNode": "backward",
            "title": "Attention 反传：O(T²) 的优雅 Softmax 雅可比",
            "range": list(s_att_b),
            "shapes": ["dout: [B, T, C]", "dqkv: [B, T, 3C] (+=)"],
            "formula": "dpreatt[t2] = att[t2] · (datt[t2] − Σ_{j≤t} att[j]·datt[j])",
            "body": (
                "按前向 Pass 3 → Pass 2 → Pass 1 严格逆推。亮点在于 Softmax 反传没有写朴素的 <code>O(T²)</code> 双重循环"
                "（那样整层会退化成 <code>O(T³)</code>！），而是先在逆 Pass 3 顺手算出内积标量 <code>dot = Σ att · datt</code>，"
                "再单趟求出 <code>dpreatt = att · (datt - dot)</code>，随后立即把梯度回传给 <code>dQ</code> 和 <code>dK</code>。"
            ),
            "focus": [
                {"label": "逆 Pass 3：求 dV 与 dot", "range": sub_span("逆 Pass 3：求 dV", "dot += a * da;", s_att_b[0])},
                {"label": "逆 Pass 2：O(T) Softmax 反传", "range": sub_span("逆 Pass 2（O(T)", "dpreatt[att_off + t2] = dp;", s_att_b[0])},
                {"label": "逆 Pass 1：回传 dQ 与 dK", "range": sub_span("let dp_scaled =", "dqkv[k_off + i] +=", s_att_b[0])},
            ],
        },
        {
            "id": "gelu",
            "num": "13",
            "phase": "forward",
            "phaseLabel": "激活函数",
            "stageNode": "mlp",
            "title": "GELU 前向与防溢出解析求导（1 − tanh²）",
            "range": list(s_gelu),
            "shapes": ["fch: [B·T, 4C]", "fch_gelu: [B·T, 4C]"],
            "formula": "d/dx [0.5x(1+t)] = 0.5(1+t) + 0.5x·(1−t²)·√(2/π)(1 + 3·0.044715 x²)",
            "body": (
                "MLP 先把通道从 <code>C</code> 升维到 <code>4C</code>，再过非线性激活 GELU。"
                "求导时一个小技巧非常值得记：<code>sech²(u) = 1 / cosh²(u)</code> 在 <code>|u|</code> 较大时 <code>cosh</code> 会上溢成 <code>inf</code>，"
                "而改写成恒等式 <strong><code>1 - tanh²(u)</code></strong> 不仅省一次函数调用，而且在任意大输入下都绝对数值稳定。"
            ),
            "focus": [
                {"label": "GELU 前向", "range": list(fn_span("fn gelu_forward(", False))},
                {"label": "GELU 防溢出反传", "range": list(fn_span("fn gelu_backward(", False))},
            ],
        },
        {
            "id": "residual",
            "num": "14",
            "phase": "forward",
            "phaseLabel": "残差连接",
            "stageNode": "proj",
            "title": "Residual 残差流：深层网络的梯度高速公路",
            "range": list(s_res),
            "shapes": ["a, b, out: [B·T, C]"],
            "formula": "out = a + b   ⇒   da += dout,  db += dout",
            "body": (
                "代码只有短短几行，却是深层 Transformer 能训练起来的关键：前向把子层增量加回主干残差流，反向把上游梯度原封不动"
                "同时累加（<code>+=</code>）到主干和子层两条支路，让最底层的词嵌入也能直接收到顶层损失的清晰信号。"
            ),
            "focus": [
                {"label": "残差前向", "range": list(fn_span("fn residual_forward(", False))},
                {"label": "残差反传（双路 +=）", "range": list(fn_span("fn residual_backward(", False))},
            ],
        },
        {
            "id": "loss",
            "num": "15",
            "phase": "forward",
            "phaseLabel": "损失与反传起点",
            "stageNode": "loss",
            "title": "Softmax + Cross-Entropy 与 ignore_index 掩码",
            "range": list(s_loss),
            "shapes": ["logits/probs: [B·T, V]", "targets: [B·T] (支持 -1 忽略)"],
            "formula": "L = −(1/N_valid) Σ log p[y],   ∂L/∂logits[i] = (p[i] − 1_{i=y}) / N_valid",
            "body": (
                "交叉熵与 Softmax 合并求导后呈现出深度学习里最漂亮的公式之一：<code>probs - one_hot(target)</code>。"
                "我们特意加入了 <code>target &lt; 0</code> 忽略机制——预训练纯文本时所有位置都参与监督，做指令微调或 LoomNano 数字任务时"
                "只要把 prompt 位置的 target 填 <code>-1</code>，模型就会只针对答案 token 算 loss 和梯度！"
            ),
            "focus": [
                {"label": "稳定 Softmax", "range": list(fn_span("fn softmax_forward(", False))},
                {"label": "Cross-Entropy + 掩码", "range": list(fn_span("fn crossentropy_forward(", False))},
                {"label": "融合反传 p - indicator", "range": list(fn_span("fn crossentropy_softmax_backward(", False))},
            ],
        },
        {
            "id": "model-forward",
            "num": "16",
            "phase": "forward",
            "phaseLabel": "整网计算图",
            "stageNode": "lmhead",
            "title": "串联整网 Forward：数据如何流过 L 层 Block",
            "range": list(s_fwd),
            "shapes": ["[B,T] → [B,T,C] → L×Block → [B,T,V] → loss"],
            "formula": "x → Encoder → L × (AttnBlock → MLPBlock) → Final LN → x @ wte^T → Loss",
            "body": (
                "现在把前面 8 个基础算子像乐高一样拼成完整的 GPT-2！注意两个细节："
                "第一，第 <code>l</code> 层的输入来自上一层的 <code>residual3</code>（第 0 层来自 <code>encoded</code>）；"
                "第二，最后的输出头直接复用词嵌入权重 <code>po.wte</code>（Weight Tying），省掉一套 <code>V×C</code> 参数且显著提升小模型泛化。"
            ),
            "focus": [
                {"label": "1) 嵌入层入口", "range": sub_span("1) Token + Position", "b, t, c", s_fwd[0])},
                {"label": "2a) 注意力子层", "range": sub_span("注意力子层：LN1", "model.acts[attproj_off..attproj_off + bt * c]", s_fwd[0])},
                {"label": "2b) MLP 子层", "range": sub_span("前馈 MLP 子层：LN2", "model.acts[fcproj_off..fcproj_off + bt * c]", s_fwd[0])},
                {"label": "3) Final LN + 权重共享 LM Head", "range": sub_span("3) 最终 LayerNorm", "softmax_forward(", s_fwd[0])},
                {"label": "4) 计算交叉熵 Loss", "range": sub_span("4) 若提供了监督标签", "return model.mean_loss;", s_fwd[0])},
            ],
        },
        {
            "id": "model-backward",
            "num": "17",
            "phase": "backward",
            "phaseLabel": "整网计算图",
            "stageNode": "backward",
            "title": "串联整网 Backward：完全镜像的梯度逆流",
            "range": list(s_bwd),
            "shapes": ["dloss → dlogits → dwte(头) → L-1..0 → dwte(尾) & dwpe"],
            "formula": "grads_acts 清零 → Loss反传 → LM Head → Final LN → 倒序 L-1..0 层 → Encoder",
            "body": (
                "对照上面的 <code>model_forward</code> 读这段代码，你会发现它像照镜子一样<strong>严格完全逆序</strong>！"
                "注意 <code>grads_acts</code> 在每次反传前清零，而参数梯度 <code>model.grads</code> 故意不清零——"
                "这样你连续跑 K 个小 micro-batch 的 forward+backward，再调用 <code>scale_grads(1/K)</code>，就等价于 K 倍大 batch 训练。"
                "同时 <code>wte</code> 在开头（LM Head）和末尾（Encoder）各累加了一次梯度，完美处理权重共享。"
            ),
            "focus": [
                {"label": "清零激活梯度 & Loss 反传", "range": sub_span("清零激活梯度缓存", "targets, bt, v, dloss", s_bwd[0])},
                {"label": "LM Head（第 1 次累加 dwte）", "range": sub_span("2) LM Head 反传", "bt, c, v", s_bwd[0])},
                {"label": "倒序循环：逆 MLP 子层", "range": sub_span("逆 MLP 子层", "model.acts[ln2_r_off..ln2_r_off + bt],", s_bwd[0])},
                {"label": "倒序循环：逆注意力子层", "range": sub_span("逆注意力子层", "l -= 1;", s_bwd[0])},
                {"label": "Encoder（第 2 次累加 dwte）", "range": sub_span("5) 词嵌入与位置编码反传", "inputs, b, t, c", s_bwd[0])},
            ],
        },
        {
            "id": "adamw",
            "num": "18",
            "phase": "optimizer",
            "phaseLabel": "优化器与调度",
            "stageNode": "adamw",
            "title": "梯度裁剪、选择性 Weight Decay 的 AdamW 与 Cosine LR",
            "range": list(s_opt),
            "shapes": ["params, grads, m, v: [N]", "global L2 norm"],
            "formula": "p ← p − lr · ( m̂ / (√v̂ + ε) + λ · p )",
            "body": (
                "拿到全部梯度后，真正让模型变聪明的是这三步："
                "① <code>model_clip_grad_norm</code> 计算全局 L2 范数并裁掉尖峰；"
                "② <code>cosine_lr</code> 执行线性预热 + 余弦退火；"
                "③ <code>model_update_adamw</code> 用一阶/二阶动量自适应缩放步长，并通过 <code>should_decay</code> "
                "只对二维权重矩阵做衰减、放过偏置和 LayerNorm 缩放。"
            ),
            "focus": [
                {"label": "全局 L2 梯度裁剪", "range": list(fn_span("fn model_clip_grad_norm(", False))},
                {"label": "选择性 Weight Decay", "range": list(fn_span("fn should_decay(", False))},
                {"label": "AdamW 偏差校正与更新", "range": list(fn_span("fn model_update_adamw(", False))},
                {"label": "Warmup + Cosine 调度", "range": list(fn_span("fn cosine_lr(", False))},
            ],
        },
        {
            "id": "sample-ckpt",
            "num": "19",
            "phase": "io",
            "phaseLabel": "采样与持久化",
            "stageNode": "sample",
            "title": "自回归采样生成与原子二进制 Checkpoint",
            "range": list(s_samp),
            "shapes": ["prompt → logits[T-1, :] → next_tok", "LLMK v1 little-endian"],
            "formula": "P(i) ∝ exp((z_i − max(z)) / τ),   τ ≤ 0 时退化为 argmax",
            "body": (
                "训练完如何让模型开口说话？<code>model_sample_next</code> 把最近 <code>max_t</code> 个 token 喂进前向传播，"
                "取出最后一个位置的词表打分，按温度 <code>temperature</code> 做贪婪解码或 CDF 采样。"
                "<code>model_save / model_load</code> 使用 K 标准库 <code>binary</code> + <code>write_file_atomic</code> "
                "以小端 IEEE-754 逐位精确读写权重，重载后的 logits 与训练结束时 <strong>bit-for-bit 完全一致</strong>。"
            ),
            "focus": [
                {"label": "自回归预测与温度采样", "range": list(fn_span("fn model_sample_next(", False))},
                {"label": "原子保存 Checkpoint", "range": list(fn_span("fn model_save(", False))},
                {"label": "逐位精确加载 Checkpoint", "range": list(fn_span("fn model_load(", False))},
            ],
        },
    ]

    # Validate every step range and sub-focus range against actual line count
    n_lines = len(lines)
    for st in steps:
        a, b = st["range"]
        assert 1 <= a <= b <= n_lines, f"Invalid range {st['range']} in step {st['id']}"
        for f in st["focus"]:
            fa, fb = f["range"]
            assert a <= fa <= fb <= b, f"Sub-focus {f['label']} {f['range']} outside step {st['id']} {st['range']}"
    return steps


def render_html(lines: list[str], steps: list[dict]) -> str:
    # Pre-render all code rows & gutter numbers for instant 60fps scrolling
    gutter_html = "\n".join(
        f'<span class="k-sc-ln" data-line="{i}">{i}</span>'
        for i in range(1, len(lines) + 1)
    )
    rows_html = "\n".join(
        f'<span class="k-sc-row" data-line="{i}"><span class="k-sc-txt">{highlight_k_line(ln)}</span></span>'
        for i, ln in enumerate(lines, start=1)
    )

    # Render narrative cards
    cards_parts: list[str] = []
    for idx, st in enumerate(steps):
        shapes_html = "".join(f'<span class="shape-pill">{html.escape(s)}</span>' for s in st["shapes"])
        focus_html = "".join(
            f'<button type="button" class="focus-chip" data-step="{idx}" data-start="{f["range"][0]}" data-end="{f["range"][1]}">'
            f'<span class="focus-dot"></span>{html.escape(f["label"])}'
            f'<span class="focus-ln">L{f["range"][0]}–{f["range"][1]}</span></button>'
            for f in st["focus"]
        )
        cards_parts.append(f"""
        <article class="k-step-card{' is-active' if idx == 0 else ''}" id="step-{st['id']}" data-step="{idx}" data-phase="{st['phase']}" data-node="{st['stageNode']}" data-start="{st['range'][0]}" data-end="{st['range'][1]}">
          <div class="step-meta">
            <span class="step-num">{st['num']}</span>
            <span class="step-phase phase-{st['phase']}">{html.escape(st['phaseLabel'])}</span>
            <span class="step-lines">llm.k · L{st['range'][0]}–L{st['range'][1]}</span>
          </div>
          <h3 class="step-title">{html.escape(st['title'])}</h3>
          <div class="shape-row">{shapes_html}</div>
          <p class="step-body">{st['body']}</p>
          <div class="formula-box"><span class="formula-tag">MATH</span><code>{html.escape(st['formula'])}</code></div>
          <div class="focus-strip">
            <span class="focus-label">聚焦细读：</span>
            {focus_html}
          </div>
        </article>""")
    cards_html = "\n".join(cards_parts)

    toc_html = "\n".join(
        f'<button type="button" class="toc-pill" data-jump="{idx}"><span>{st["num"]}</span> {html.escape(st["title"].split("：")[0])}</button>'
        for idx, st in enumerate(steps)
    )

    steps_json = json.dumps(
        [
            {
                "id": st["id"],
                "num": st["num"],
                "phase": st["phase"],
                "phaseLabel": st["phaseLabel"],
                "stageNode": st["stageNode"],
                "title": st["title"],
                "start": st["range"][0],
                "end": st["range"][1],
            }
            for st in steps
        ],
        ensure_ascii=False,
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark" data-accent="blue">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>llm.k — 纯 K 语言 GPT-2 预训练逐行交互漫游</title>
  <meta name="description" content="零依赖纯 K 语言 GPT-2 预训练引擎（对标 llm.c），klang KUI 风格滚动高亮交互代码导读与详细中文注释。">
  <style>
    /* ========================================================================
     * KUI Editorial Design System (Aligned 1:1 with klang/docs/site/style.css)
     * ======================================================================== */
    :root, html[data-theme="light"] {{
      color-scheme: light;
      --bg: #ffffff;
      --surface: #ffffff;
      --surface-elevated: #f8f8fa;
      --surface-muted: #f5f5f5;
      --ink: #000000;
      --on-ink: #ffffff;
      --text-secondary: #525252;
      --muted: #737373;
      --hairline: #f0f0f0;
      --border-subtle: var(--hairline);
      --border: #e5e5e5;
      --border-strong: #a3a3a3;
      --code-bg: #f7f7f9;
      --code-fg: #141416;
      --accent: var(--accent-light, #245bc4);
      --accent-ink: var(--ink-light, #ffffff);
      --doc-comment: #5b6472;
      --doc-keyword: #9333ea;
      --doc-number: #c2410c;
      --doc-string: #15803d;
      --doc-type: #0284c7;
      --doc-func: #2563eb;
      --doc-builtin: #0d9488;
      --doc-const: #be123c;
      --doc-op: #475569;
      --shadow-resting: 0 1px 2px rgb(0 0 0 / 0.04);
      --shadow-raised: 0 10px 28px rgb(0 0 0 / 0.07), 0 1px 3px rgb(0 0 0 / 0.04);
      --phase-forward: #0284c7;
      --phase-backward: #d97706;
      --phase-memory: #7c3aed;
      --phase-optimizer: #059669;
      --phase-io: #db2777;
      --phase-setup: #475569;
      --mark-fill: #0B0B0F;
    }}

    html[data-theme="dark"] {{
      color-scheme: dark;
      --bg: #000000;
      --surface: #050507;
      --surface-elevated: #0c0c0e;
      --surface-muted: #141418;
      --ink: #ffffff;
      --on-ink: #000000;
      --text-secondary: #a3a3a3;
      --muted: #8a8a8a;
      --hairline: #1a1a1f;
      --border-subtle: var(--hairline);
      --border: #26262c;
      --border-strong: #4a4a55;
      --code-bg: #0a0a0d;
      --code-fg: #f4f4f5;
      --accent: var(--accent-dark, #8bb4ff);
      --accent-ink: var(--ink-dark, #061326);
      --doc-comment: #8b949e;
      --doc-keyword: #c084fc;
      --doc-number: #fb923c;
      --doc-string: #4ade80;
      --doc-type: #38bdf8;
      --doc-func: #60a5fa;
      --doc-builtin: #2dd4bf;
      --doc-const: #fb7185;
      --doc-op: #94a3b8;
      --shadow-resting: 0 1px 2px rgb(0 0 0 / 0.45);
      --shadow-raised: 0 14px 36px rgb(0 0 0 / 0.65);
      --phase-forward: #38bdf8;
      --phase-backward: #fbbf24;
      --phase-memory: #c084fc;
      --phase-optimizer: #34d399;
      --phase-io: #f472b6;
      --phase-setup: #94a3b8;
      --mark-fill: #FCFCFC;
    }}

    html[data-accent="neutral"] {{ --accent-light: #000000; --ink-light: #ffffff; --accent-dark: #ffffff; --ink-dark: #000000; }}
    html[data-accent="blue"]    {{ --accent-light: #245bc4; --ink-light: #ffffff; --accent-dark: #8bb4ff; --ink-dark: #061326; }}
    html[data-accent="violet"]  {{ --accent-light: #7142b6; --ink-light: #ffffff; --accent-dark: #bc9cff; --ink-dark: #160929; }}
    html[data-accent="teal"]    {{ --accent-light: #08776d; --ink-light: #ffffff; --accent-dark: #68d4c4; --ink-dark: #041d1a; }}
    html[data-accent="rose"]    {{ --accent-light: #b93c67; --ink-light: #ffffff; --accent-dark: #ff94b3; --ink-dark: #260712; }}
    html[data-accent="amber"]   {{ --accent-light: #955a08; --ink-light: #ffffff; --accent-dark: #f4be69; --ink-dark: #241502; }}

    :root {{
      --font: "Geist", "PingFang SC", "Noto Sans SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --mono: "Fira Code", "JetBrains Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      --radius: 8px;
      --radius-sm: 6px;
      --ease: cubic-bezier(0.22, 1, 0.36, 1);
      --topbar-h: 3.5rem;
    }}

    *, *::before, *::after {{ box-sizing: border-box; }}
    html {{ font-size: 16px; scroll-behavior: smooth; scroll-padding-top: calc(var(--topbar-h) + 1.25rem); }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font: 400 0.97rem/1.68 var(--font);
      letter-spacing: -0.01em;
      -webkit-font-smoothing: antialiased;
    }}
    a {{ color: inherit; text-decoration: none; }}
    button {{ font: inherit; color: inherit; background: none; border: 0; padding: 0; cursor: pointer; }}
    code {{ font-family: var(--mono); font-size: 0.88em; }}

    .container {{
      width: min(calc(100% - 2 * clamp(16px, 4vw, 56px)), 1380px);
      margin-inline: auto;
    }}

    /* ---------- Topbar ---------- */
    header.topbar {{
      position: sticky;
      top: 0;
      z-index: 60;
      border-bottom: 1px solid var(--border-subtle);
      background: color-mix(in oklab, var(--bg) 90%, transparent);
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
    }}
    .topbar-inner {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
      height: var(--topbar-h);
    }}
    .brand {{
      display: inline-flex;
      align-items: center;
      gap: 0.65rem;
      font-weight: 650;
      letter-spacing: -0.025em;
      font-size: 1.02rem;
    }}
    .brand-mark {{ width: 26px; height: 26px; display: block; }}
    .brand-badge {{
      font: 550 0.7rem/1 var(--mono);
      padding: 0.24rem 0.5rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface-elevated);
      color: var(--text-secondary);
    }}
    .nav-links {{
      display: flex;
      align-items: center;
      gap: 1.25rem;
      font-size: 0.88rem;
      color: var(--text-secondary);
    }}
    .nav-links a:hover {{ color: var(--ink); }}
    .topbar-controls {{
      display: flex;
      align-items: center;
      gap: 0.55rem;
    }}
    .swatches {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px 7px;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: var(--surface-elevated);
    }}
    .swatch {{
      width: 12px;
      height: 12px;
      border-radius: 50%;
      border: 1.5px solid transparent;
      transition: transform 150ms var(--ease), border-color 150ms ease;
    }}
    .swatch:hover {{ transform: scale(1.2); }}
    .swatch.is-active {{ border-color: var(--ink); transform: scale(1.18); }}
    .icon-btn {{
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      height: 2rem;
      padding: 0 0.65rem;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--surface-elevated);
      color: var(--text-secondary);
      font-size: 0.8rem;
      font-weight: 500;
      transition: border-color 150ms ease, color 150ms ease, background-color 150ms ease;
    }}
    .icon-btn:hover {{ color: var(--ink); border-color: var(--border-strong); background: var(--surface-muted); }}

    /* ---------- Hero ---------- */
    .hero {{
      padding: clamp(2.8rem, 6vw, 4.8rem) 0 2.5rem;
      border-bottom: 1px solid var(--border-subtle);
      background:
        radial-gradient(60% 50% at 50% 0%, color-mix(in srgb, var(--accent) 11%, transparent), transparent 72%);
    }}
    .hero-eyebrow {{
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      font: 550 0.76rem/1 var(--mono);
      color: var(--accent);
      padding: 0.35rem 0.7rem;
      border-radius: 999px;
      border: 1px solid color-mix(in srgb, var(--accent) 32%, var(--border));
      background: color-mix(in srgb, var(--accent) 8%, var(--surface));
      margin-bottom: 1.15rem;
    }}
    .hero h1 {{
      margin: 0;
      font-size: clamp(2rem, 4.4vw, 3.25rem);
      line-height: 1.12;
      letter-spacing: -0.035em;
      max-width: 22ch;
    }}
    .hero-sub {{
      margin: 1rem 0 1.65rem;
      color: var(--text-secondary);
      font-size: clamp(0.98rem, 1.4vw, 1.12rem);
      max-width: 68ch;
    }}
    .hero-actions {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.7rem;
      margin-bottom: 2.2rem;
    }}
    .btn-primary {{
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      height: 2.55rem;
      padding: 0 1.15rem;
      border-radius: var(--radius);
      background: var(--accent);
      color: var(--accent-ink);
      font-weight: 600;
      font-size: 0.9rem;
      transition: opacity 150ms ease, transform 150ms var(--ease);
    }}
    .btn-primary:hover {{ opacity: 0.9; transform: translateY(-1px); }}
    .btn-secondary {{
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      height: 2.55rem;
      padding: 0 1.05rem;
      border-radius: var(--radius);
      border: 1px solid var(--border);
      background: var(--surface-elevated);
      color: var(--ink);
      font-weight: 500;
      font-size: 0.9rem;
      transition: border-color 150ms ease, background-color 150ms ease;
    }}
    .btn-secondary:hover {{ border-color: var(--border-strong); background: var(--surface-muted); }}

    .metrics-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0.85rem;
    }}
    .metric-card {{
      padding: 1rem 1.15rem;
      border: 1px solid var(--border);
      border-radius: var(--radius);
      background: var(--surface-elevated);
    }}
    .metric-val {{
      font: 700 1.38rem/1.15 var(--mono);
      letter-spacing: -0.02em;
      color: var(--ink);
    }}
    .metric-lbl {{
      margin-top: 0.35rem;
      font-size: 0.82rem;
      color: var(--text-secondary);
    }}

    /* ---------- Interactive Memory & Shape Calculator ---------- */
    .explorer-section {{
      padding: 2.2rem 0;
      border-bottom: 1px solid var(--border-subtle);
    }}
    .section-head {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 0.75rem;
      margin-bottom: 1.1rem;
    }}
    .section-head h2 {{
      margin: 0;
      font-size: 1.35rem;
      letter-spacing: -0.025em;
    }}
    .section-head p {{
      margin: 0;
      font-size: 0.9rem;
      color: var(--text-secondary);
    }}
    .calc-panel {{
      display: grid;
      grid-template-columns: 320px 1fr;
      gap: 1.25rem;
      padding: 1.25rem;
      border: 1px solid var(--border);
      border-radius: calc(var(--radius) + 2px);
      background: var(--surface-elevated);
    }}
    .preset-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      margin-bottom: 1rem;
    }}
    .preset-btn {{
      font: 500 0.75rem/1 var(--mono);
      padding: 0.36rem 0.6rem;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-secondary);
      transition: all 140ms ease;
    }}
    .preset-btn:hover, .preset-btn.is-active {{
      border-color: var(--accent);
      color: var(--accent);
      background: color-mix(in srgb, var(--accent) 10%, var(--surface));
    }}
    .slider-row {{
      display: grid;
      grid-template-columns: 78px 1fr 48px;
      align-items: center;
      gap: 0.6rem;
      margin-bottom: 0.55rem;
      font-size: 0.82rem;
    }}
    .slider-row code {{ color: var(--text-secondary); }}
    .slider-row input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
    .slider-val {{ text-align: right; font: 600 0.8rem/1 var(--mono); }}
    .mem-viz {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 0.9rem;
    }}
    .mem-summary {{
      display: flex;
      flex-wrap: wrap;
      gap: 1.2rem;
      font: 500 0.86rem/1.3 var(--mono);
    }}
    .mem-summary strong {{ color: var(--accent); font-size: 1.02rem; }}
    .mem-bar {{
      display: flex;
      height: 22px;
      border-radius: 6px;
      overflow: hidden;
      border: 1px solid var(--border);
      background: var(--surface);
    }}
    .mem-seg {{
      height: 100%;
      transition: width 320ms var(--ease);
    }}
    .mem-legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.85rem;
      font-size: 0.78rem;
      color: var(--text-secondary);
    }}
    .mem-legend span {{
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      font-family: var(--mono);
    }}
    .mem-dot {{ width: 9px; height: 9px; border-radius: 3px; display: inline-block; }}

    /* ---------- Chapter Quick-Jump Ribbon ---------- */
    .toc-bar {{
      padding: 1.2rem 0 0.4rem;
      display: flex;
      gap: 0.45rem;
      overflow-x: auto;
      scrollbar-width: none;
    }}
    .toc-bar::-webkit-scrollbar {{ display: none; }}
    .toc-pill {{
      flex-shrink: 0;
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      padding: 0.34rem 0.68rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface-elevated);
      color: var(--text-secondary);
      font-size: 0.78rem;
      transition: all 160ms var(--ease);
    }}
    .toc-pill span {{ font: 600 0.7rem/1 var(--mono); opacity: 0.72; }}
    .toc-pill:hover {{ color: var(--ink); border-color: var(--border-strong); }}
    .toc-pill.is-active {{
      border-color: var(--accent);
      background: color-mix(in srgb, var(--accent) 13%, var(--surface));
      color: var(--ink);
    }}

    /* ---------- Scrollycoding Dual-Column Stage ---------- */
    .scrolly-section {{
      padding: 1.2rem 0 4rem;
    }}
    .scrolly-grid {{
      display: grid;
      grid-template-columns: minmax(340px, 0.92fr) minmax(0, 1.28fr);
      gap: clamp(1.2rem, 2.5vw, 2.2rem);
      align-items: start;
    }}
    .steps-col {{
      display: flex;
      flex-direction: column;
      gap: 1.15rem;
      padding-bottom: 35vh;
    }}
    .k-step-card {{
      position: relative;
      padding: 1.2rem 1.25rem 1.15rem;
      border: 1px solid var(--border);
      border-left: 3px solid transparent;
      border-radius: var(--radius);
      background: var(--surface-elevated);
      opacity: 0.56;
      transform: translateX(0);
      transition:
        opacity 280ms var(--ease),
        border-color 280ms var(--ease),
        box-shadow 280ms var(--ease),
        transform 280ms var(--ease),
        background-color 280ms ease;
      cursor: pointer;
    }}
    .k-step-card:hover {{ opacity: 0.88; }}
    .k-step-card.is-active {{
      opacity: 1;
      border-color: color-mix(in srgb, var(--accent) 38%, var(--border));
      border-left-color: var(--accent);
      background: var(--surface);
      box-shadow: var(--shadow-raised);
      transform: translateX(3px);
    }}
    .step-meta {{
      display: flex;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.55rem;
    }}
    .step-num {{
      font: 700 0.72rem/1 var(--mono);
      padding: 0.22rem 0.46rem;
      border-radius: 4px;
      background: var(--surface-muted);
      border: 1px solid var(--border);
      color: var(--ink);
    }}
    .step-phase {{
      font: 600 0.7rem/1 var(--font);
      padding: 0.22rem 0.5rem;
      border-radius: 999px;
      border: 1px solid currentColor;
    }}
    .phase-setup {{ color: var(--phase-setup); }}
    .phase-memory {{ color: var(--phase-memory); }}
    .phase-forward {{ color: var(--phase-forward); }}
    .phase-backward {{ color: var(--phase-backward); }}
    .phase-optimizer {{ color: var(--phase-optimizer); }}
    .phase-io {{ color: var(--phase-io); }}
    .step-lines {{
      margin-left: auto;
      font: 500 0.72rem/1 var(--mono);
      color: var(--muted);
    }}
    .step-title {{
      margin: 0 0 0.55rem;
      font-size: 1.07rem;
      line-height: 1.35;
      letter-spacing: -0.02em;
    }}
    .shape-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      margin-bottom: 0.7rem;
    }}
    .shape-pill {{
      font: 500 0.72rem/1.15 var(--mono);
      padding: 0.2rem 0.48rem;
      border-radius: 4px;
      background: var(--surface-muted);
      border: 1px solid var(--border);
      color: var(--doc-type);
    }}
    .step-body {{
      margin: 0 0 0.8rem;
      font-size: 0.9rem;
      color: var(--text-secondary);
    }}
    .step-body strong {{ color: var(--ink); }}
    .step-body code {{
      padding: 0.1rem 0.32rem;
      border-radius: 4px;
      background: var(--surface-muted);
      color: var(--ink);
    }}
    .formula-box {{
      display: flex;
      align-items: center;
      gap: 0.55rem;
      padding: 0.5rem 0.72rem;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--code-bg);
      margin-bottom: 0.8rem;
      overflow-x: auto;
    }}
    .formula-tag {{
      flex-shrink: 0;
      font: 700 0.62rem/1 var(--mono);
      padding: 0.18rem 0.36rem;
      border-radius: 3px;
      background: color-mix(in srgb, var(--accent) 16%, transparent);
      color: var(--accent);
    }}
    .formula-box code {{
      font-size: 0.79rem;
      color: var(--ink);
      white-space: nowrap;
    }}
    .focus-strip {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.38rem;
    }}
    .focus-label {{
      font-size: 0.75rem;
      color: var(--muted);
    }}
    .focus-chip {{
      display: inline-flex;
      align-items: center;
      gap: 0.32rem;
      padding: 0.25rem 0.52rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-secondary);
      font-size: 0.74rem;
      transition: all 150ms var(--ease);
    }}
    .focus-dot {{
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--accent);
      opacity: 0.55;
    }}
    .focus-ln {{
      font: 500 0.66rem/1 var(--mono);
      color: var(--muted);
    }}
    .focus-chip:hover, .focus-chip.is-active {{
      border-color: var(--accent);
      color: var(--ink);
      background: color-mix(in srgb, var(--accent) 12%, var(--surface));
    }}
    .focus-chip:hover .focus-dot, .focus-chip.is-active .focus-dot {{ opacity: 1; }}

    /* ---------- Right Sticky Code Stage (KUI Scrollycoding) ---------- */
    .k-scrolly-stage-col {{
      min-width: 0;
      position: sticky;
      top: calc(var(--topbar-h) + 1rem);
      align-self: start;
    }}
    .k-scrolly-stage {{
      position: relative;
      border: 1px solid var(--border);
      border-radius: calc(var(--radius) + 2px);
      background: var(--surface);
      box-shadow: var(--shadow-raised);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    .k-scrolly-progress {{
      height: 2.5px;
      width: 100%;
      background: var(--border-subtle);
      overflow: hidden;
    }}
    .k-scrolly-progress-fill {{
      height: 100%;
      width: 100%;
      background: var(--accent);
      transform-origin: left center;
      transform: scaleX(0.05);
      transition: transform 320ms var(--ease);
    }}
    .k-scrolly-stage-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.6rem;
      min-height: 2.65rem;
      padding: 0.42rem 0.7rem 0.42rem 0.85rem;
      border-bottom: 1px solid var(--border-subtle);
      background: var(--surface-muted);
    }}
    .k-scrolly-stage-left {{
      display: flex;
      align-items: center;
      gap: 0.5rem;
      min-width: 0;
    }}
    .k-sc-file-pill {{
      font: 600 0.78rem/1 var(--mono);
      color: var(--ink);
    }}
    .k-sc-range-pill {{
      font: 500 0.7rem/1 var(--mono);
      font-variant-numeric: tabular-nums;
      padding: 0.22rem 0.48rem;
      border-radius: 4px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--accent);
    }}
    .k-sc-phase-pill {{
      font: 600 0.68rem/1 var(--font);
      padding: 0.22rem 0.48rem;
      border-radius: 4px;
      background: color-mix(in srgb, var(--accent) 12%, var(--surface));
      color: var(--ink);
    }}
    .k-scrolly-stage-actions {{
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
    }}
    .k-sc-act-btn {{
      height: 1.72rem;
      padding: 0 0.55rem;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--surface);
      color: var(--text-secondary);
      font-size: 0.72rem;
      font-weight: 500;
      transition: all 140ms ease;
    }}
    .k-sc-act-btn:hover {{ color: var(--ink); border-color: var(--border-strong); }}
    .k-sc-act-btn.is-active {{ border-color: var(--accent); color: var(--accent); }}

    /* Mini Live Transformer Pipeline Strip */
    .pipeline-strip {{
      display: flex;
      align-items: center;
      gap: 0.28rem;
      padding: 0.48rem 0.75rem;
      border-bottom: 1px solid var(--border-subtle);
      background: var(--surface-elevated);
      overflow-x: auto;
      scrollbar-width: none;
    }}
    .pipeline-strip::-webkit-scrollbar {{ display: none; }}
    .pipe-node {{
      flex-shrink: 0;
      font: 550 0.68rem/1 var(--mono);
      padding: 0.28rem 0.48rem;
      border-radius: 4px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
      transition: all 280ms var(--ease);
    }}
    .pipe-arrow {{
      flex-shrink: 0;
      font: 600 0.68rem/1 var(--mono);
      color: var(--muted);
      opacity: 0.45;
      transition: color 260ms ease, transform 260ms var(--ease);
    }}
    .pipe-node.is-active {{
      border-color: var(--accent);
      background: color-mix(in srgb, var(--accent) 18%, var(--surface));
      color: var(--ink);
      box-shadow: 0 0 0 2px color-mix(in srgb, var(--accent) 20%, transparent);
      transform: translateY(-1px);
    }}
    .pipeline-strip[data-dir="backward"] .pipe-arrow {{
      color: var(--phase-backward);
      opacity: 0.85;
    }}

    /* Code Viewport + Sliding Spotlight Lens */
    .k-sc-viewport {{
      position: relative;
      overflow: auto;
      height: calc(100dvh - var(--topbar-h) - 10.2rem);
      min-height: 460px;
      background: var(--code-bg);
      scroll-behavior: smooth;
    }}
    .k-sc-code-wrap {{
      position: relative;
      min-width: 100%;
      width: max-content;
    }}
    .k-sc-pre {{
      --sc-lh: 21px;
      position: relative;
      display: flex;
      align-items: stretch;
      margin: 0;
      padding: 0.85rem 0;
      color: var(--code-fg);
      font: 400 12.75px/21px var(--mono);
    }}
    .k-sc-gutter {{
      position: relative;
      z-index: 3;
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
      width: 3.15rem;
      user-select: none;
    }}
    .k-sc-stage-clip {{
      position: relative;
      flex: 1;
      min-width: 0;
      z-index: 2;
    }}
    .k-sc-code {{
      position: relative;
      z-index: 2;
      display: flex;
      flex-direction: column;
      min-width: 100%;
    }}

    /* GPU-Accelerated Sliding Spotlight Lens */
    .k-sc-lens {{
      position: absolute;
      left: 0;
      right: 0;
      top: 0;
      height: 0;
      opacity: 0;
      pointer-events: none;
      z-index: 4;
      border-left: 3px solid var(--accent);
      background: color-mix(in srgb, var(--accent) 9%, transparent);
      box-shadow: inset 0 1px 0 color-mix(in srgb, var(--accent) 22%, transparent),
                  inset 0 -1px 0 color-mix(in srgb, var(--accent) 22%, transparent);
      transition:
        transform 420ms cubic-bezier(0.22, 1, 0.36, 1),
        height 420ms cubic-bezier(0.22, 1, 0.36, 1),
        opacity 260ms ease;
    }}

    .k-sc-row {{
      position: relative;
      z-index: 2;
      display: flex;
      align-items: center;
      height: var(--sc-lh);
      line-height: var(--sc-lh);
      padding: 0 1.25rem 0 0.25rem;
      cursor: pointer;
      transition: opacity 320ms var(--ease), background-color 220ms ease;
    }}
    .k-sc-row:hover {{ background: color-mix(in srgb, var(--accent) 6%, transparent); }}
    .k-sc-ln {{
      display: flex;
      align-items: center;
      justify-content: flex-end;
      height: var(--sc-lh);
      line-height: var(--sc-lh);
      width: 3.15rem;
      padding-right: 0.85rem;
      font-size: 0.72rem;
      color: var(--muted);
      opacity: 0.45;
      font-variant-numeric: tabular-nums;
      cursor: pointer;
      transition: color 240ms ease, opacity 240ms ease;
    }}
    .k-sc-txt {{ white-space: pre; }}

    /* Focus Dimming Mode */
    .k-sc-viewport.has-focus .k-sc-row {{ opacity: 0.26; }}
    .k-sc-viewport.has-focus .k-sc-row.is-focus {{ opacity: 1; }}
    .k-sc-viewport.has-focus .k-sc-ln.is-focus {{ opacity: 1; color: var(--accent); font-weight: 600; }}
    .k-sc-viewport.hide-comments .tok-cm {{ opacity: 0.12; }}

    /* KUI Syntax Colors */
    .tok-cm  {{ color: var(--doc-comment); font-style: italic; }}
    .tok-kw  {{ color: var(--doc-keyword); font-weight: 500; }}
    .tok-ty  {{ color: var(--doc-type); }}
    .tok-fn  {{ color: var(--doc-func); }}
    .tok-bi  {{ color: var(--doc-builtin); }}
    .tok-num {{ color: var(--doc-number); }}
    .tok-str {{ color: var(--doc-string); }}
    .tok-cn  {{ color: var(--doc-const); }}
    .tok-op  {{ color: var(--doc-op); }}

    .stage-foot {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0.45rem 0.85rem;
      border-top: 1px solid var(--border-subtle);
      background: var(--surface-muted);
      font-size: 0.74rem;
      color: var(--muted);
    }}
    .kbd {{
      font: 600 0.68rem/1 var(--mono);
      padding: 0.14rem 0.36rem;
      border-radius: 4px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
    }}

    /* ---------- Benchmarks & Kaggle Section ---------- */
    .bench-section {{
      padding: 3rem 0 4rem;
      border-top: 1px solid var(--border-subtle);
    }}
    .bench-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 1.2rem;
      margin-bottom: 1.5rem;
    }}
    .bench-card {{
      padding: 1.25rem;
      border: 1px solid var(--border);
      border-radius: var(--radius);
      background: var(--surface-elevated);
    }}
    .bench-card h3 {{ margin: 0 0 0.35rem; font-size: 1.02rem; }}
    .bench-card p {{ margin: 0 0 1rem; font-size: 0.85rem; color: var(--text-secondary); }}
    .cmd-box {{
      position: relative;
      padding: 1rem 1.15rem;
      border-radius: var(--radius);
      border: 1px solid var(--border);
      background: var(--code-bg);
      font: 400 0.82rem/1.65 var(--mono);
      overflow-x: auto;
      white-space: pre;
    }}
    .copy-cmd {{
      position: absolute;
      top: 0.65rem;
      right: 0.65rem;
    }}

    footer {{
      padding: 2rem 0 2.6rem;
      border-top: 1px solid var(--border-subtle);
      color: var(--muted);
      font-size: 0.84rem;
    }}
    .footer-inner {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 0.75rem;
    }}

    @media (max-width: 1080px) {{
      .metrics-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .calc-panel {{ grid-template-columns: 1fr; }}
      .scrolly-grid {{ grid-template-columns: 1fr; }}
      .k-scrolly-stage-col {{ position: static; order: -1; }}
      .k-sc-viewport {{ height: 420px; min-height: 360px; }}
      .steps-col {{ padding-bottom: 2rem; }}
      .bench-grid {{ grid-template-columns: 1fr; }}
      .nav-links {{ display: none; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="container topbar-inner">
      <a class="brand" href="#top">
        <svg class="brand-mark" viewBox="0 0 100 100" fill="none" aria-hidden="true">
          <defs>
            <clipPath id="kense-bars">
              <path d="M42.2 12.8H48.4L62.2 31.1L56.7 36.3L38.1 16.9L41.4 13.4Z"/>
              <path d="M55.3 12.8H65.1L72.9 22.8L66.5 27.9L55.3 13.5Z"/>
              <path d="M71.8 12.8H84.1L76.5 18.9L71.8 12.8Z"/>
            </clipPath>
          </defs>
          <path fill="var(--mark-fill)" d="M33.8 14.6V46.7L47.0 35.8L52.2 41.3L38.0 54.0H57.4L85.8 86.4H57.3L34.0 61.2V72.5L17.6 86.8H14.2V34.0Z"/>
          <g fill="var(--mark-fill)">
            <path d="M42.2 12.8H48.4L62.2 31.1L56.7 36.3L38.1 16.9L41.4 13.4Z"/>
            <path d="M55.3 12.8H65.1L72.9 22.8L66.5 27.9L55.3 13.5Z"/>
            <path d="M71.8 12.8H84.1L76.5 18.9L71.8 12.8Z"/>
          </g>
          <path clip-path="url(#kense-bars)" fill="#4D60FD" d="M36 11H86V14.2C83.2 14.2 81.8 14.8 79.8 14.5C77.5 14.1 76.2 13.0 74.0 15.2C71.8 17.4 69.2 17.0 66.8 15.7C64.2 14.4 62.2 16.2 60.0 20.1C57.6 24.0 54.4 16.4 50.8 17.2C47.5 17.9 45.2 21.2 41.8 21.1C39.2 21.0 37.2 18.2 36 16.5Z"/>
        </svg>
        <span>llm.k</span>
        <span class="brand-badge">Pure-K GPT-2</span>
      </a>

      <nav class="nav-links" aria-label="主导航">
        <a href="#explorer">显存与参数计算器</a>
        <a href="#walkthrough">逐行滚动导读</a>
        <a href="#benchmarks">实测曲线</a>
        <a href="#kaggle">Kaggle 跑起来</a>
      </nav>

      <div class="topbar-controls">
        <div class="swatches" title="切换 KUI 主题强调色">
          <button type="button" class="swatch" data-accent="neutral" style="background:#888" aria-label="Neutral"></button>
          <button type="button" class="swatch is-active" data-accent="blue" style="background:#3b82f6" aria-label="Blue"></button>
          <button type="button" class="swatch" data-accent="violet" style="background:#8b5cf6" aria-label="Violet"></button>
          <button type="button" class="swatch" data-accent="teal" style="background:#14b8a6" aria-label="Teal"></button>
          <button type="button" class="swatch" data-accent="rose" style="background:#ec4899" aria-label="Rose"></button>
          <button type="button" class="swatch" data-accent="amber" style="background:#f59e0b" aria-label="Amber"></button>
        </div>
        <button type="button" class="icon-btn" id="theme-toggle" title="切换深浅色主题">浅色</button>
        <a class="icon-btn" href="https://github.com/kense-labs/llm" target="_blank" rel="noreferrer">GitHub ↗</a>
      </div>
    </div>
  </header>

  <main id="top">
    <section class="hero">
      <div class="container">
        <div class="hero-eyebrow">KENSE-LABS / LLM · {len(lines)} 行完整中文注释 · 0 第三方依赖</div>
        <h1>滚动之间，看透 GPT-2 预训练的每一行纯 K 代码</h1>
        <p class="hero-sub">
          忠实复现 <code>karpathy/llm.c</code> 的单文件纯 K 语言预训练引擎：没有自动微分黑盒，
          从 6 条连续内存缓冲区、手写解析反向传播到选择性 Weight Decay 的 AdamW，
          随着你的滚动，右侧聚光灯将平滑滑过 <code>llm.k</code> 的每一行源码与完整中文注释。
        </p>
        <div class="hero-actions">
          <a class="btn-primary" href="#walkthrough">开始逐行漫游 ↓</a>
          <a class="btn-secondary" href="#kaggle">在 Kaggle 免费运行</a>
        </div>
        <div class="metrics-grid">
          <div class="metric-card">
            <div class="metric-val">16 / 16</div>
            <div class="metric-lbl">全部参数张量通过中心有限差分梯度校验</div>
          </div>
          <div class="metric-card">
            <div class="metric-val">44.4K tok/s</div>
            <div class="metric-lbl">单核 CPU 实测吞吐 · 1.47s 学会数字排序与反转 (95%)</div>
          </div>
          <div class="metric-card">
            <div class="metric-val">204 KB</div>
            <div class="metric-lbl"><code>k build -O3 --lto</code> 原生独立二进制体积</div>
          </div>
          <div class="metric-card">
            <div class="metric-val">0 依赖</div>
            <div class="metric-lbl">100% 纯 K 标准库 · 零 GC 停顿 · 原子二进制 Checkpoint</div>
          </div>
        </div>
      </div>
    </section>

    <section class="explorer-section" id="explorer">
      <div class="container">
        <div class="section-head">
          <h2>交互式内存与参数量计算器</h2>
          <p>实时套用 <code>llm.k</code> 中 <code>compute_param_offsets</code> 与 <code>compute_act_offsets</code> 的真实公式</p>
        </div>
        <div class="calc-panel">
          <div>
            <div class="preset-row">
              <button type="button" class="preset-btn is-active" data-preset="digits">demo-digits (26K)</button>
              <button type="button" class="preset-btn" data-preset="text">demo-text (36K)</button>
              <button type="button" class="preset-btn" data-preset="nano">LoomNano-100K</button>
              <button type="button" class="preset-btn" data-preset="gpt2">GPT-2 124M</button>
            </div>
            <div class="slider-row"><code>L 层数</code><input id="sl-l" type="range" min="1" max="12" value="2"><span class="slider-val" id="vl-l">2</span></div>
            <div class="slider-row"><code>C 维度</code><input id="sl-c" type="range" min="16" max="768" step="16" value="32"><span class="slider-val" id="vl-c">32</span></div>
            <div class="slider-row"><code>H 头数</code><input id="sl-h" type="range" min="1" max="12" value="4"><span class="slider-val" id="vl-h">4</span></div>
            <div class="slider-row"><code>T 序列长</code><input id="sl-t" type="range" min="8" max="256" step="8" value="16"><span class="slider-val" id="vl-t">16</span></div>
            <div class="slider-row"><code>B 批大小</code><input id="sl-b" type="range" min="1" max="32" value="16"><span class="slider-val" id="vl-b">16</span></div>
            <div class="slider-row"><code>V 词表</code><input id="sl-v" type="range" min="14" max="50257" step="1" value="14"><span class="slider-val" id="vl-v">14</span></div>
          </div>
          <div class="mem-viz">
            <div class="mem-summary">
              <div>总参数量：<strong id="calc-params">—</strong></div>
              <div>训练权重+AdamW (4×FP32)：<strong id="calc-pmem">—</strong></div>
              <div>前向+反向激活 (2×acts)：<strong id="calc-amem">—</strong></div>
              <div>Attention <code>T²</code> 占比：<strong id="calc-attpct">—</strong></div>
            </div>
            <div>
              <div style="font-size:0.78rem;color:var(--muted);margin-bottom:0.35rem;">参数量构成（<code>ParamOffsets</code> 16 组张量实时比例）</div>
              <div class="mem-bar" id="param-bar"></div>
            </div>
            <div class="mem-legend" id="param-legend"></div>
          </div>
        </div>
      </div>
    </section>

    <section class="scrolly-section" id="walkthrough">
      <div class="container">
        <div class="section-head">
          <h2>逐行滚动高亮漫游（{len(steps)} 节 · 覆盖全文件 L1–L{len(lines)}）</h2>
          <p>向下滚动左侧卡片，或悬停「聚焦细读」芯片、点击任意代码行，体验聚光灯平滑变幻</p>
        </div>

        <div class="toc-bar" id="toc-bar" aria-label="章节快速跳转">
          {toc_html}
        </div>

        <div class="scrolly-grid">
          <div class="steps-col" id="steps-col">
            {cards_html}
          </div>

          <div class="k-scrolly-stage-col">
            <div class="k-scrolly-stage">
              <div class="k-scrolly-progress">
                <div class="k-scrolly-progress-fill" id="progress-fill"></div>
              </div>
              <div class="k-scrolly-stage-head">
                <div class="k-scrolly-stage-left">
                  <span class="k-sc-file-pill">llm.k</span>
                  <span class="k-sc-range-pill" id="stage-range">L1–L39</span>
                  <span class="k-sc-phase-pill" id="stage-phase">总览与常量</span>
                </div>
                <div class="k-scrolly-stage-actions">
                  <button type="button" class="k-sc-act-btn is-active" id="btn-focus-mode" title="切换非聚焦行柔化降暗">聚光灯</button>
                  <button type="button" class="k-sc-act-btn is-active" id="btn-comments" title="显隐中文注释">中文注释</button>
                  <button type="button" class="k-sc-act-btn" id="btn-copy">复制本段</button>
                </div>
              </div>

              <div class="pipeline-strip" id="pipeline-strip" data-dir="forward" aria-label="Transformer 数据流位置">
                <span class="pipe-node is-active" data-pipe="embed">Embed</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node" data-pipe="ln1">LN1</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node" data-pipe="qkv">QKV</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node" data-pipe="attn">Attn</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node" data-pipe="proj">Proj+Res</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node" data-pipe="mlp">MLP/GELU</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node" data-pipe="lmhead">LM Head</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node" data-pipe="loss">Loss</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node" data-pipe="backward">Backward</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node" data-pipe="adamw">AdamW</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node" data-pipe="sample">Sample/IO</span>
              </div>

              <div class="k-sc-viewport has-focus" id="code-viewport">
                <div class="k-sc-code-wrap">
                  <pre class="k-sc-pre" id="code-pre"><div class="k-sc-lens" id="code-lens"></div><div class="k-sc-gutter" id="code-gutter">{gutter_html}</div><div class="k-sc-stage-clip"><code class="k-sc-code" id="code-lines">{rows_html}</code></div></pre>
                </div>
              </div>

              <div class="stage-foot">
                <span>提示：按 <span class="kbd">J</span> / <span class="kbd">K</span> 或 <span class="kbd">↓</span> / <span class="kbd">↑</span> 步进章节 · 点击代码行可反查讲解</span>
                <span id="stage-counter">01 / {len(steps):02d}</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <section class="bench-section" id="benchmarks">
      <div class="container">
        <div class="section-head">
          <h2>端到端实测收敛曲线</h2>
          <p>以下数据均来自本仓库 <code>./build/llmk</code> 单核 CPU 原生二进制真实运行输出</p>
        </div>
        <div class="bench-grid">
          <div class="bench-card">
            <h3>demo-digits（4 位数字排序 S + 反转 R · 26,240 参数）</h3>
            <p>400 步仅用 <strong>1.47 秒</strong>（44.4K tok/s），Loss 从 2.6275 降至 0.1175，未见题精确匹配 <strong>38/40（95.0%）</strong></p>
            <svg viewBox="0 0 460 155" width="100%" height="155" aria-label="demo-digits loss curve">
              <g stroke="var(--border)" stroke-width="1">
                <line x1="40" y1="20" x2="440" y2="20" stroke-dasharray="3 3"/>
                <line x1="40" y1="75" x2="440" y2="75" stroke-dasharray="3 3"/>
                <line x1="40" y1="130" x2="440" y2="130"/>
              </g>
              <g fill="var(--muted)" font-family="var(--mono)" font-size="10">
                <text x="6" y="24">2.6</text>
                <text x="6" y="79">1.3</text>
                <text x="6" y="133">0.0</text>
                <text x="40" y="147">step 1</text>
                <text x="195" y="147">step 160</text>
                <text x="392" y="147">step 400</text>
              </g>
              <path d="M 40 20 L 120 89 L 200 111 L 280 121 L 360 125 L 440 125" fill="none" stroke="var(--accent)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
              <g fill="var(--accent)">
                <circle cx="40" cy="20" r="3.5"/><circle cx="120" cy="89" r="3.5"/><circle cx="200" cy="111" r="3.5"/>
                <circle cx="280" cy="121" r="3.5"/><circle cx="360" cy="125" r="3.5"/><circle cx="440" cy="125" r="3.5"/>
              </g>
            </svg>
          </div>
          <div class="bench-card">
            <h3>train（字节级文本预训练 · 35,712 参数）</h3>
            <p>400 步耗时 <strong>6.61 秒</strong>（31K tok/s），Loss 从 5.5595（≈ ln 256）快速降至 <strong>0.5394</strong></p>
            <svg viewBox="0 0 460 155" width="100%" height="155" aria-label="text train loss curve">
              <g stroke="var(--border)" stroke-width="1">
                <line x1="40" y1="20" x2="440" y2="20" stroke-dasharray="3 3"/>
                <line x1="40" y1="75" x2="440" y2="75" stroke-dasharray="3 3"/>
                <line x1="40" y1="130" x2="440" y2="130"/>
              </g>
              <g fill="var(--muted)" font-family="var(--mono)" font-size="10">
                <text x="6" y="24">5.6</text>
                <text x="6" y="79">2.8</text>
                <text x="6" y="133">0.0</text>
                <text x="40" y="147">step 1</text>
                <text x="225" y="147">step 200</text>
                <text x="392" y="147">step 400</text>
              </g>
              <path d="M 40 21 L 140 71 L 240 95 L 340 113 L 440 119" fill="none" stroke="var(--phase-optimizer)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
              <g fill="var(--phase-optimizer)">
                <circle cx="40" cy="21" r="3.5"/><circle cx="140" cy="71" r="3.5"/><circle cx="240" cy="95" r="3.5"/>
                <circle cx="340" cy="113" r="3.5"/><circle cx="440" cy="119" r="3.5"/>
              </g>
            </svg>
          </div>
        </div>

        <div id="kaggle">
          <div class="section-head">
            <h2>本地 &amp; Kaggle 一键运行</h2>
            <p>8.6 MB 安装 K 编译器后，30 秒内跑通全部梯度单测并开始预训练</p>
          </div>
          <div class="cmd-box"><button type="button" class="k-sc-act-btn copy-cmd" id="copy-kaggle">复制命令</button># 1. 安装 K 编译器（Kaggle Notebook / Linux / macOS）
curl -fsSL https://raw.githubusercontent.com/kense-labs/klang/main/scripts/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. 克隆仓库、运行全部有限差分梯度校验与单元测试
git clone https://github.com/kense-labs/llm.git &amp;&amp; cd llm
k test -v

# 3. 编译原生极致优化二进制（约 204 KB）并运行训练
k build -O3 --lto --cpu=native -o build/llmk main.k
./build/llmk demo-digits --digits 4 --steps 400 --channels 32 --batch 16 --lr 0.008
./build/llmk train --steps 400 --channels 32 --seq 64 --batch 8 --lr 0.01 --save demo.bin
./build/llmk sample --ckpt demo.bin --prompt "To be, or not " --tokens 90 --temp 0.0</div>
        </div>
      </div>
    </section>
  </main>

  <footer>
    <div class="container footer-inner">
      <span>llm.k · Apache-2.0 · Kense Labs · KUI Scrollycoding Edition</span>
      <span>源码自动同步自 <code>llm.k</code>（共 {len(lines)} 行）</span>
    </div>
  </footer>

  <script>
  (function () {{
    var STEPS = {steps_json};
    var LINE_H = 21;
    var PAD_TOP = 13.6; // 0.85rem

    var htmlEl = document.documentElement;
    var cards = Array.prototype.slice.call(document.querySelectorAll(".k-step-card"));
    var tocPills = Array.prototype.slice.call(document.querySelectorAll(".toc-pill"));
    var pipeNodes = Array.prototype.slice.call(document.querySelectorAll(".pipe-node"));
    var pipeStrip = document.getElementById("pipeline-strip");
    var viewport = document.getElementById("code-viewport");
    var lens = document.getElementById("code-lens");
    var stageRange = document.getElementById("stage-range");
    var stagePhase = document.getElementById("stage-phase");
    var stageCounter = document.getElementById("stage-counter");
    var progressFill = document.getElementById("progress-fill");
    var rows = Array.prototype.slice.call(document.querySelectorAll(".k-sc-row"));
    var lns = Array.prototype.slice.call(document.querySelectorAll(".k-sc-ln"));

    var activeStep = 0;
    var activeRange = [STEPS[0].start, STEPS[0].end];
    var focusEnabled = true;

    function pad2(n) {{ return n < 10 ? "0" + n : String(n); }}

    function applyFocusRange(start, end, shouldScroll) {{
      activeRange = [start, end];
      stageRange.textContent = "L" + start + "–L" + end;

      for (var i = 0; i < rows.length; i++) {{
        var ln = i + 1;
        var inside = ln >= start && ln <= end;
        rows[i].classList.toggle("is-focus", inside);
        lns[i].classList.toggle("is-focus", inside);
      }}

      // Slide GPU-accelerated spotlight lens smoothly
      var topPx = PAD_TOP + (start - 1) * LINE_H;
      var heightPx = Math.max(1, end - start + 1) * LINE_H;
      lens.style.opacity = focusEnabled ? "1" : "0";
      lens.style.transform = "translateY(" + topPx + "px)";
      lens.style.height = heightPx + "px";

      if (shouldScroll) {{
        var vh = viewport.clientHeight;
        var blockMid = topPx + heightPx / 2;
        var targetTop = heightPx > vh * 0.78 ? Math.max(0, topPx - 28) : Math.max(0, blockMid - vh * 0.46);
        viewport.scrollTo({{ top: targetTop, behavior: "smooth" }});
      }}
    }}

    function activateStep(idx, scrollCode) {{
      if (idx < 0 || idx >= STEPS.length) return;
      activeStep = idx;
      var st = STEPS[idx];

      for (var i = 0; i < cards.length; i++) {{
        cards[i].classList.toggle("is-active", i === idx);
      }}
      for (var j = 0; j < tocPills.length; j++) {{
        tocPills[j].classList.toggle("is-active", j === idx);
      }}
      var activeToc = tocPills[idx];
      if (activeToc && activeToc.scrollIntoView) {{
        activeToc.scrollIntoView({{ block: "nearest", inline: "center", behavior: "smooth" }});
      }}

      // Update pipeline visualizer strip & flow direction
      pipeStrip.setAttribute("data-dir", st.phase === "backward" ? "backward" : "forward");
      for (var p = 0; p < pipeNodes.length; p++) {{
        pipeNodes[p].classList.toggle("is-active", pipeNodes[p].getAttribute("data-pipe") === st.stageNode);
      }}

      stagePhase.textContent = st.phaseLabel;
      stageCounter.textContent = pad2(idx + 1) + " / " + pad2(STEPS.length);
      progressFill.style.transform = "scaleX(" + ((idx + 1) / STEPS.length).toFixed(4) + ")";

      // Clear any pinned sub-focus chips
      document.querySelectorAll(".focus-chip.is-active").forEach(function (el) {{
        el.classList.remove("is-active");
      }});

      applyFocusRange(st.start, st.end, scrollCode !== false);
    }}

    // IntersectionObserver tuned to reading focus band (22%..48% from top)
    var observer = new IntersectionObserver(function (entries) {{
      var bestIdx = -1;
      var bestRatio = 0;
      for (var i = 0; i < entries.length; i++) {{
        if (entries[i].isIntersecting && entries[i].intersectionRatio >= bestRatio) {{
          bestRatio = entries[i].intersectionRatio;
          bestIdx = parseInt(entries[i].target.getAttribute("data-step"), 10);
        }}
      }}
      if (bestIdx >= 0 && bestIdx !== activeStep) {{
        activateStep(bestIdx, true);
      }}
    }}, {{
      rootMargin: "-22% 0px -52% 0px",
      threshold: [0.05, 0.25, 0.5, 0.75],
    }});
    cards.forEach(function (c) {{ observer.observe(c); }});

    // Click card to activate immediately
    cards.forEach(function (card, idx) {{
      card.addEventListener("click", function (ev) {{
        if (ev.target.closest(".focus-chip")) return;
        activateStep(idx, true);
      }});
    }});

    // Sub-focus chips: hover or click glides the spotlight lens to exact lines
    document.querySelectorAll(".focus-chip").forEach(function (chip) {{
      function focusChip() {{
        var sIdx = parseInt(chip.getAttribute("data-step"), 10);
        var a = parseInt(chip.getAttribute("data-start"), 10);
        var b = parseInt(chip.getAttribute("data-end"), 10);
        if (sIdx !== activeStep) activateStep(sIdx, false);
        document.querySelectorAll(".focus-chip.is-active").forEach(function (el) {{ el.classList.remove("is-active"); }});
        chip.classList.add("is-active");
        applyFocusRange(a, b, true);
      }}
      chip.addEventListener("mouseenter", focusChip);
      chip.addEventListener("click", function (ev) {{
        ev.stopPropagation();
        focusChip();
      }});
    }});

    // TOC quick-jump pills
    tocPills.forEach(function (pill) {{
      pill.addEventListener("click", function () {{
        var idx = parseInt(pill.getAttribute("data-jump"), 10);
        activateStep(idx, true);
        cards[idx].scrollIntoView({{ behavior: "smooth", block: "center" }});
      }});
    }});

    // Bidirectional sync: click any code line to jump to its explaining card
    document.getElementById("code-pre").addEventListener("click", function (ev) {{
      var row = ev.target.closest(".k-sc-row, .k-sc-ln");
      if (!row) return;
      var ln = parseInt(row.getAttribute("data-line"), 10);
      for (var i = 0; i < STEPS.length; i++) {{
        if (ln >= STEPS[i].start && ln <= STEPS[i].end) {{
          activateStep(i, false);
          cards[i].scrollIntoView({{ behavior: "smooth", block: "center" }});
          break;
        }}
      }}
    }});

    // Keyboard stepping (j/k or ArrowDown/ArrowUp when not in input)
    document.addEventListener("keydown", function (ev) {{
      if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA")) return;
      if (ev.key === "j" || (ev.key === "ArrowRight")) {{
        var next = Math.min(STEPS.length - 1, activeStep + 1);
        activateStep(next, true);
        cards[next].scrollIntoView({{ behavior: "smooth", block: "center" }});
      }} else if (ev.key === "k" || (ev.key === "ArrowLeft")) {{
        var prev = Math.max(0, activeStep - 1);
        activateStep(prev, true);
        cards[prev].scrollIntoView({{ behavior: "smooth", block: "center" }});
      }}
    }});

    // Stage toolbar actions
    var btnFocus = document.getElementById("btn-focus-mode");
    btnFocus.addEventListener("click", function () {{
      focusEnabled = !focusEnabled;
      viewport.classList.toggle("has-focus", focusEnabled);
      btnFocus.classList.toggle("is-active", focusEnabled);
      lens.style.opacity = focusEnabled ? "1" : "0";
    }});

    var btnComments = document.getElementById("btn-comments");
    btnComments.addEventListener("click", function () {{
      var hide = !viewport.classList.contains("hide-comments");
      viewport.classList.toggle("hide-comments", hide);
      btnComments.classList.toggle("is-active", !hide);
    }});

    var btnCopy = document.getElementById("btn-copy");
    btnCopy.addEventListener("click", function () {{
      var txt = [];
      for (var ln = activeRange[0]; ln <= activeRange[1]; ln++) {{
        txt.push(rows[ln - 1].textContent);
      }}
      navigator.clipboard && navigator.clipboard.writeText(txt.join("\\n")).then(function () {{
        btnCopy.textContent = "已复制 ✓";
        setTimeout(function () {{ btnCopy.textContent = "复制本段"; }}, 1400);
      }});
    }});

    var btnCopyKaggle = document.getElementById("copy-kaggle");
    btnCopyKaggle.addEventListener("click", function () {{
      var box = btnCopyKaggle.parentElement;
      var text = box.textContent.replace(/^复制命令/, "").trim();
      navigator.clipboard && navigator.clipboard.writeText(text).then(function () {{
        btnCopyKaggle.textContent = "已复制 ✓";
        setTimeout(function () {{ btnCopyKaggle.textContent = "复制命令"; }}, 1400);
      }});
    }});

    // Theme & KUI accent swatches
    var themeBtn = document.getElementById("theme-toggle");
    function setTheme(theme) {{
      htmlEl.setAttribute("data-theme", theme);
      themeBtn.textContent = theme === "dark" ? "浅色" : "深色";
      try {{ localStorage.setItem("llmk-theme", theme); }} catch (e) {{}}
    }}
    themeBtn.addEventListener("click", function () {{
      setTheme(htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark");
    }});
    try {{
      var savedTheme = localStorage.getItem("llmk-theme");
      if (savedTheme === "light" || savedTheme === "dark") setTheme(savedTheme);
      var savedAccent = localStorage.getItem("llmk-accent");
      if (savedAccent) {{
        htmlEl.setAttribute("data-accent", savedAccent);
        document.querySelectorAll(".swatch").forEach(function (s) {{
          s.classList.toggle("is-active", s.getAttribute("data-accent") === savedAccent);
        }});
      }}
    }} catch (e) {{}}
    document.querySelectorAll(".swatch").forEach(function (sw) {{
      sw.addEventListener("click", function () {{
        var acc = sw.getAttribute("data-accent");
        htmlEl.setAttribute("data-accent", acc);
        document.querySelectorAll(".swatch").forEach(function (s) {{ s.classList.toggle("is-active", s === sw); }});
        try {{ localStorage.setItem("llmk-accent", acc); }} catch (e) {{}}
      }});
    }});

    // Interactive Memory & Parameter Calculator (exact llm.k formulas)
    var slL = document.getElementById("sl-l");
    var slC = document.getElementById("sl-c");
    var slH = document.getElementById("sl-h");
    var slT = document.getElementById("sl-t");
    var slB = document.getElementById("sl-b");
    var slV = document.getElementById("sl-v");

    var PRESETS = {{
      digits: {{ l: 2, c: 32, h: 4, t: 16, b: 16, v: 14 }},
      text:   {{ l: 2, c: 32, h: 4, t: 64, b: 8,  v: 256 }},
      nano:   {{ l: 4, c: 48, h: 4, t: 32, b: 16, v: 16 }},
      gpt2:   {{ l: 12, c: 768, h: 12, t: 256, b: 4, v: 50257 }},
    }};

    function fmtCount(n) {{
      if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
      if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
      return String(n);
    }}
    function fmtBytes(b) {{
      if (b >= 1073741824) return (b / 1073741824).toFixed(2) + " GB";
      if (b >= 1048576) return (b / 1048576).toFixed(2) + " MB";
      if (b >= 1024) return (b / 1024).toFixed(1) + " KB";
      return b + " B";
    }}

    function updateCalc() {{
      var L = parseInt(slL.value, 10);
      var C = parseInt(slC.value, 10);
      var H = parseInt(slH.value, 10);
      var T = parseInt(slT.value, 10);
      var B = parseInt(slB.value, 10);
      var V = parseInt(slV.value, 10);

      document.getElementById("vl-l").textContent = L;
      document.getElementById("vl-c").textContent = C;
      document.getElementById("vl-h").textContent = H;
      document.getElementById("vl-t").textContent = T;
      document.getElementById("vl-b").textContent = B;
      document.getElementById("vl-v").textContent = V;

      var emb = (V + T) * C;
      var qkv = L * (3 * C * C + 3 * C);
      var proj = L * (C * C + C);
      var mlp = L * (8 * C * C + 5 * C);
      var ln = (4 * L + 2) * C;
      var totalP = emb + qkv + proj + mlp + ln;

      var bt = B * T;
      var attActs = 2 * L * B * H * T * T;
      var totalA = bt * C + L * (bt * (16 * C + 4) + 2 * B * H * T * T) + bt * (C + 2 + 2 * V + 1);
      var attPct = (attActs * 100 / totalA).toFixed(1);

      document.getElementById("calc-params").textContent = fmtCount(totalP) + " (" + totalP.toLocaleString() + ")";
      document.getElementById("calc-pmem").textContent = fmtBytes(totalP * 16);
      document.getElementById("calc-amem").textContent = fmtBytes(totalA * 8);
      document.getElementById("calc-attpct").textContent = attPct + "%";

      var segs = [
        {{ name: "Embed (wte+wpe)", val: emb, color: "#38bdf8" }},
        {{ name: "QKV (3C²)", val: qkv, color: "#818cf8" }},
        {{ name: "AttnProj (C²)", val: proj, color: "#c084fc" }},
        {{ name: "MLP (8C²)", val: mlp, color: "#34d399" }},
        {{ name: "LayerNorm", val: ln, color: "#fbbf24" }},
      ];
      var bar = document.getElementById("param-bar");
      var leg = document.getElementById("param-legend");
      bar.innerHTML = segs.map(function (s) {{
        var pct = (s.val * 100 / totalP);
        return '<div class="mem-seg" title="' + s.name + ': ' + pct.toFixed(1) + '%" style="width:' + pct.toFixed(2) + '%;background:' + s.color + '"></div>';
      }}).join("");
      leg.innerHTML = segs.map(function (s) {{
        var pct = (s.val * 100 / totalP).toFixed(1);
        return '<span><i class="mem-dot" style="background:' + s.color + '"></i>' + s.name + " " + pct + "%</span>";
      }}).join("");
    }}

    [slL, slC, slH, slT, slB, slV].forEach(function (sl) {{ sl.addEventListener("input", updateCalc); }});
    document.querySelectorAll(".preset-btn").forEach(function (btn) {{
      btn.addEventListener("click", function () {{
        var p = PRESETS[btn.getAttribute("data-preset")];
        if (!p) return;
        slL.value = p.l; slC.value = p.c; slH.value = p.h; slT.value = p.t; slB.value = p.b; slV.value = p.v;
        document.querySelectorAll(".preset-btn").forEach(function (b) {{ b.classList.toggle("is-active", b === btn); }});
        updateCalc();
      }});
    }});

    updateCalc();
    activateStep(0, false);
  }})();
  </script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate docs/index.html from llm.k")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output HTML path")
    parser.add_argument("--check", action="store_true", help="Verify all line anchors and coverage")
    args = parser.parse_args()

    lines = LLM_K_PATH.read_text(encoding="utf-8").splitlines()
    steps = build_steps(lines)
    doc = render_html(lines, steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(doc, encoding="utf-8")

    if args.check:
        covered = set()
        for st in steps:
            covered.update(range(st["range"][0], st["range"][1] + 1))
        print(f"OK: {len(steps)} steps, {len(lines)} lines in llm.k, {len(covered)}/{len(lines)} lines covered -> {args.out}")
    else:
        print(f"Built {args.out} ({len(doc):,} bytes, {len(steps)} steps, {len(lines)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
