"""Chinese reading notes. Anchors are K symbols or bounded source snippets."""

from typing import NamedTuple


class Chapter(NamedTuple):
    slug: str
    stage: str
    title: str
    last_symbol: str
    body: str
    shape: str
    formula: str
    # A pair selects a whole definition. A triple selects an inclusive line range.
    focus: list[tuple[str, ...]]


CHAPTERS = [
    Chapter(
        "overview", "准备", "从一次训练开始", "GELU_COEFF",
        "给模型输入 <code>R9608=</code>，希望它依次写出 <code>8069</code>。"
        "每一步先预测下一个符号，再根据预测误差反向计算梯度，最后更新参数。"
        "计算都在 <code>llm.k</code> 里完成，<code>main.k</code> 负责准备样本和调度训练。",
        "B 批大小 · T 序列长度 · C 通道数 · V 词表大小",
        "输入 → 前向传播 → 损失 → 反向传播 → 更新权重",
        [("导入标准库", "namespace llm;", "import os;"),
         ("检查点标识", "const CKPT_MAGIC", "const CKPT_VERSION"),
         ("归一化与激活常量", "const LN_EPS", "const GELU_COEFF")],
    ),
    Chapter(
        "memory-layout", "准备", "六个数组存下整个模型", "Model",
        "沿着 <code>Model</code> 的字段看，权重、梯度和 AdamW 的两个动量缓冲区共用一份偏移表。"
        "前向激活和对应的梯度使用另一份。取出某一层时，只需在连续数组上切出它的区间。",
        "N 个参数 · A 个激活值 · 每个 f32 占 4 字节",
        "训练缓冲区 = 4 × (4N + 2A) 字节",
        [("模型维度", "Config"), ("16 组参数", "ParamOffsets"),
         ("23 组激活", "ActOffsets"), ("六个缓冲区", "Model")],
    ),
    Chapter(
        "offsets", "准备", "沿着偏移表数参数", "compute_act_offsets",
        "<code>reserve_span</code> 返回当前起点，并把游标移到下一段。"
        "把所有区间的长度加起来就得到数组长度。注意力分数和权重各保存一个 T × T 矩阵，"
        "序列长度翻倍时，这两段空间都会变为原来的四倍。",
        "L 层 · H 个注意力头 · 注意力矩阵 [L, B, H, T, T]",
        "N = (V + max_t + 2) × C + L × (12C² + 13C)",
        [("维度约束", "config_valid"), ("分配区间", "reserve_span"),
         ("参数布局", "compute_param_offsets"), ("激活布局", "compute_act_offsets")],
    ),
    Chapter(
        "init", "准备", "为残差分支缩小初始权重", "model_zero_grad",
        "每层把注意力和前馈网络的输出各加回主干一次。为控制这 2L 次相加引入的方差，"
        "两个输出投影采用较小的初始化标准差。批大小和序列长度不变时，"
        "<code>ensure_acts</code> 会复用上一步的激活缓冲区。",
        "LayerNorm 初值 γ = 1，β = 0",
        "σ = 0.02 / √(2L)",
        [("清空缓冲区", "reset_buffer"), ("残差缩放", "let base_std", "let resid_std"),
         ("初始化权重", "fill_normal(model.params[po.wte", "fill_normal(model.params[po.fcprojw"),
         ("复用激活", "ensure_acts")],
    ),
    Chapter(
        "encoder-fwd", "嵌入", "把符号和位置变成向量", "encoder_forward",
        "以 <code>R9608=</code> 为例，数字 9 位于下标 1。先读取词表 <code>wte</code> 的第 9 号向量，"
        "再读取位置表 <code>wpe</code> 的第 1 号向量。两个向量逐通道相加，得到这个位置的输入。",
        "输入 [B, T] → 输出 [B, T, C]",
        "x[b,t] = wte[token_id] + wpe[t]",
        [("定位两张表", "let out_off =", "let wpe_off ="),
         ("逐通道相加", "for ci in c", "out[out_off + ci] =")],
    ),
    Chapter(
        "encoder-bwd", "嵌入", "重复出现的词如何累积梯度", "encoder_backward",
        "如果一行里有两个 9，它们会读到同一个词向量。反向传播时，两个位置的梯度都要写回这一行。"
        "这里用 <code>+=</code> 保留之前的贡献，包括输出层复用 <code>wte</code> 时产生的梯度。",
        "词嵌入梯度 [V, C] · 位置梯度 [max_t, C]",
        "dwte[id] += dout[b,t]  ·  dwpe[t] += dout[b,t]",
        [("找出梯度的目标行", "let dout_off =", "let dwpe_off ="),
         ("累加两路梯度", "let d = dout", "dwpe[dwpe_off + ci] +=")],
    ),
    Chapter(
        "ln-fwd", "归一化", "沿通道做 LayerNorm", "layernorm_forward",
        "同一个位置的 C 个通道组成一行。先用 <code>f64</code> 累加均值和方差，再对标准化后的值做缩放和平移。"
        "均值和标准差倒数会以 <code>f32</code> 保存，留给反向传播复用。",
        "每行 C 个数 · 缓存 mean 和 rstd 各 B × T 个数",
        "x̂ = (x − μ) / √(σ² + ε)  ·  y = γx̂ + β",
        [("均值", "var m: f64", "m *= inv_c;"), ("方差与倒数", "var v: f64", "let s = 1.0 / sqrt"),
         ("缩放与平移", "let n = (inp", "rstd[row] = s as f32;")],
    ),
    Chapter(
        "ln-bwd", "归一化", "把均值和方差的影响传回去", "layernorm_backward",
        "改变一个通道也会改变整行的均值和方差。第一遍遍历求出两个共享的平均值，"
        "第二遍从每个通道的直接梯度中减去这两项的贡献，同时累加缩放和偏置的梯度。",
        "d = γ × dout · s 是缓存的标准差倒数",
        "dx = s × (d − mean(d) − x̂ × mean(d × x̂))",
        [("计算共享项", "var dnorm_mean", "dnorm_norm_mean *= inv_c;"),
         ("分配梯度", "let dy = dout", "dinp[off + i] +=")],
    ),
    Chapter(
        "mm-fwd", "线性层", "一次矩阵乘法，多种投影", "matmul_forward",
        "每个输出通道对应权重矩阵的一行。内层循环同时顺序读取输入和权重，计算它们的点积。"
        "同一段代码既生成 Q、K、V，也负责输出词表打分。最后一种用法传入空切片，省去偏置。",
        "[B × T, C] × [C, OC] → [B × T, OC]",
        "Y = XWᵀ + b",
        [("可选偏置", "let has_bias =", "var acc: f32"),
         ("逐行内积", "let w_off =", "out[out_off + o] = acc;")],
    ),
    Chapter(
        "mm-bwd", "线性层", "分别求输入和权重的梯度", "matmul_backward",
        "先固定输入行，把所有输出通道的梯度传回输入。再固定输出通道，"
        "把每个样本的贡献累加到对应的权重行。两次遍历都让最内层循环沿连续的 C 个元素移动。",
        "dX [B × T, C] · dW [OC, C] · db [OC]",
        "dX += dY W  ·  dW += dYᵀ X  ·  db += Σ dY",
        [("输入梯度", "let dinp_off =", "dinp[dinp_off + i] +="),
         ("权重和偏置", "let has_bias =", "if has_bias { dbias[o] +=")],
    ),
    Chapter(
        "att-fwd", "注意力", "因果注意力能看到哪些位置", "attention_forward",
        "在等号处预测第一个数字时，模型可以看到 <code>R9608=</code>，还看不到答案。"
        "<code>t2</code> 只遍历当前和更早的位置。每个头先求缩放点积，再用 Softmax 归一化，最后对 V 加权求和。",
        "头宽 d = C / H · 每个头一张 T × T 的注意力矩阵",
        "Attention = softmax(mask(QKᵀ / √d)) V",
        [("分头与缩放", "let c3 =", "let scale ="), ("因果点积", "var maxval:", "preatt[att_off + t2] = val;"),
         ("归一化与掩码", "var expsum:", "att[att_off + t2] = 0.0;"),
         ("聚合 V", "let out_off =", "out[out_off + i] +=")],
    ),
    Chapter(
        "att-bwd", "注意力", "用一个内积计算 Softmax 梯度", "attention_backward",
        "先求 V 的梯度和每个注意力权重的梯度，顺手累加两者所需的内积 <code>dot</code>。"
        "再遍历一次当前行，把打分梯度传给 Q 和 K。每个查询只需线性扫描，无需存储完整的雅可比矩阵。",
        "a 为注意力权重 · da 为权重的上游梯度",
        "dsᵢ = aᵢ × (daᵢ − Σⱼ aⱼ daⱼ)",
        [("求 dV 和内积", "var dot:", "dot += a * da;"),
         ("Softmax 梯度", "let a = att[att_off + t2] as f64", "dpreatt[att_off + t2] = dp;"),
         ("回传 Q 和 K", "let dp_scaled =", "dqkv[k_off + i] +=")],
    ),
    Chapter(
        "gelu", "前馈", "用 tanh 近似 GELU", "gelu_backward",
        "前馈网络先把通道扩展到 4C，再逐元素应用 GELU。求导时复用 <code>tanh</code> 的结果。"
        "循环前的长度断言让 K 在编译时确认每个下标都有效，<code>checkfree</code> 会检查这一点。",
        "输入和输出的形状均为 [B × T, 4C]",
        "t = tanh(u)  ·  dt/du = 1 − t²",
        [("激活值", "gelu_forward"), ("局部导数", "gelu_backward")],
    ),
    Chapter(
        "residual", "前馈", "残差相加，梯度分流", "residual_backward",
        "前向传播把子层的输出加回主干。加法对两个输入的偏导数都是 1，"
        "所以同一份上游梯度会沿两条分支继续传播。保留已有梯度，才能在分支汇合时得到完整的和。",
        "主干、子层输出和梯度均为 [B, T, C]",
        "y = a + b  →  da += dy  ·  db += dy",
        [("残差前向", "residual_forward"), ("两路累加", "residual_backward")],
    ),
    Chapter(
        "loss", "损失", "只为需要预测的符号计算损失", "crossentropy_softmax_backward",
        "训练 <code>R9608=8069</code> 时，等号位置的标签是 8。更早的提示词位置用 <code>-1</code> 标记，"
        "跳过这些位置。把其余位置的负对数概率求平均，就得到本批次的交叉熵。",
        "n 为有效标签数 · 目标类别为 y",
        "∂loss/∂logitsᵢ = (pᵢ − 𝟙[i = y]) / n",
        [("词表概率", "softmax_forward"), ("忽略掩码", "crossentropy_forward"),
         ("合并求导", "crossentropy_softmax_backward")],
    ),
    Chapter(
        "model-forward", "整网", "把算子连成一次前向传播", "model_forward",
        "第一层读取词嵌入，后续层读取上一层的 <code>residual3</code>。经过 L 个块之后，"
        "最终归一化的输出与 <code>wte</code> 相乘，得到整个词表的打分。输入和输出共享这张表，节省 V × C 个参数。",
        "[B, T] → [B, T, C] → [B, T, V]",
        "嵌入 → L × (注意力 + 前馈) → LayerNorm → 词表",
        [("输入嵌入", "encoder_forward(", "b, t, c,"),
         ("注意力子层", "layernorm_forward(", "model.acts[attproj_off..attproj_off + bt * c]"),
         ("前馈子层", "前馈 MLP 子层", "model.acts[fcproj_off..fcproj_off + bt * c]"),
         ("共享输出权重", "let last_res_off", "softmax_forward("),
         ("计算损失", "if targets.len == bt", "return model.mean_loss;")],
    ),
    Chapter(
        "model-backward", "整网", "按相反顺序传回梯度", "model_backward",
        "每次反向传播都清空激活梯度，但会保留参数梯度。共享的词嵌入在输出层和输入层各收到一次贡献。"
        "如果几个微批次的有效标签数相同，累加后除以微批次数就得到整批的平均梯度。",
        "激活梯度每次清零 · 参数梯度每个优化步清零",
        "损失 → 输出层 → 第 L 层 … 第 1 层 → 嵌入",
        [("从损失开始", "zero_f32(model.grads_acts", "targets, bt, v, dloss"),
         ("输出层", "var empty_dbias", "bt, c, v,"),
         ("逆向前馈", "逆 MLP 子层", "model.acts[ln2_r_off..ln2_r_off + bt],"),
         ("逆向注意力", "逆注意力子层", "l -= 1;"),
         ("嵌入梯度", "encoder_backward(", "inputs, b, t, c")],
    ),
    Chapter(
        "adamw", "优化", "裁剪梯度并更新参数", "cosine_lr",
        "先计算梯度的全局 L2 范数，超过阈值时按比例缩小全部梯度。学习率先线性预热，再按余弦下降。"
        "AdamW 用两个动量估计调整步长，只对嵌入和线性层的权重施加衰减。",
        "m̂ 和 v̂ 为偏差校正后的一阶矩与二阶矩",
        "p ← p − lr × (m̂ / (√v̂ + ε) + λp)",
        [("全局裁剪", "model_clip_grad_norm"), ("衰减范围", "should_decay"),
         ("更新权重", "model_update_adamw"), ("学习率", "cosine_lr")],
    ),
    Chapter(
        "sample-ckpt", "生成", "从最后一个位置生成下一个符号", "model_load",
        "只保留最近 <code>max_t</code> 个符号。温度为 0 时选打分最高的符号，温度为正时按概率采样。"
        "检查点按小端顺序写入配置和权重，加载后可以继续推理。文件中不包含优化器动量。",
        "LLMK v1 · 文件头 56 字节 · 每个权重 4 字节",
        "pᵢ ∝ exp((zᵢ − max(z)) / τ)  ·  τ > 0",
        [("取最高分", "if temperature <= 0.0", "return best as! i32;"),
         ("按概率采样", "var maxval =", "return (v - 1) as! i32;"),
         ("保存权重", "model_save"), ("校验并加载", "model_load")],
    ),
]
