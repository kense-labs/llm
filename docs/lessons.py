"""Keep the math, source annotations and 19 browser exercises in the same order."""

from __future__ import annotations

import base64
import json
import re
from html import escape
from pathlib import Path
from typing import NamedTuple

import build_lab

HERE = Path(__file__).resolve().parent
READINGS = {
    "overview": ("GPT-2 技术报告", "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"),
    "encoder-bwd": ("共享输入与输出词嵌入", "https://arxiv.org/abs/1608.05859"),
    "ln-fwd": ("Layer Normalization", "https://arxiv.org/abs/1607.06450"),
    "att-fwd": ("Attention Is All You Need", "https://arxiv.org/abs/1706.03762"),
    "gelu": ("Gaussian Error Linear Units", "https://arxiv.org/abs/1606.08415"),
    "residual": ("残差学习", "https://arxiv.org/abs/1512.03385"),
    "adamw": ("解耦权重衰减", "https://arxiv.org/abs/1711.05101"),
}
VIEWS = {
    "gradients": ("model-backward", "path", "损失怎样沿着网络传回来？",
                  "从 dlogits 开始，依次选中反向经过的节点。这里读取的是各条路径相加后的实际梯度。切换层与位置，对照一条向量的方向和大小。",
                  "∇ₓℒ = Σ_{y} J_{y,x}ᵀ ∇ᵧℒ"),
    "microbatch": ("model-backward", "batch", "两个平均梯度应该怎样合并？",
                   "把有效标签分成 A、B 两组，用当前权重各跑一次反向传播。改变分组大小，对照直接平均和按标签数加权的误差。",
                   "g = (n_{A}g_{A} + n_{B}g_{B}) / (n_{A}+n_{B})"),
    "generation": ("sample-ckpt", "generation", "模型写出的答案会影响下一步吗？",
                   "每生成一个符号，就把它接回输入。比较相同目标在两种前缀下的概率，最后再看超出最大长度时，哪个符号被移出窗口。",
                   "x_{n} = argmax z(x_{max(0,n−M):n})"),
    "checkpoint": ("sample-ckpt", "file", "一个模型文件里保存了什么？",
                   "点选文件头的字节，按小端序解读每个数字。可以模拟截断文件、改写字段，或下载并恢复本次试训的权重。",
                   "文件字节数 = 56 + 4N"),
}
BASICS = [
    ("符号与形状", "B = 1　 T = M = 10　 V = 14　 L = 2　 H = 4　 C = 32",
     "B 是批大小，T 是当前序列长度，M 是位置表上限。V 是词表大小，L 是层数，H 是头数，C 是通道数。这里每头 d=C/H=8。下标一律从 0 开始。注意力公式中的 Q、K、V 分别表示查询、键和值。", "memory-layout"),
    ("向量、点积与长度", "u · v = Σᵢ uᵢvᵢ = ‖u‖₂ ‖v‖₂ cos α",
     "Σ 表示把各项加起来，∏ 表示连乘。向量的长度是自身点积的平方根。例如 [1,2] 与 [3,4] 的点积为 11。若非零向量正交，点积为 0。逐元素乘法 ⊙ 则保留形状，结果是 [3,8]。", "mm-fwd"),
    ("矩阵、转置与外积", "(AB)ᵢⱼ = Σₖ Aᵢₖ Bₖⱼ　　(Aᵀ)ᵢⱼ = Aⱼᵢ",
     "矩阵乘的每项是左行与右列的点积。转置交换行列。列向量 u 乘行向量 vᵀ 得到外积，每格都是 uᵢvⱼ。乘到每个位置上的同一组权重，会在反向收到多个外积之和。", "mm-bwd"),
    ("均值、方差与协方差", "E[X] = Σₓ xP(X=x)　　Var(X) = E[(X−μ)²]",
     "离散随机变量的期望是按概率加权的平均值，方差度量偏离中心的平方，标准差是其平方根。协方差 E[(X−μₓ)(Y−μᵧ)] 衡量两个变量是否一起偏离均值。", "init"),
    ("条件概率、指数与对数", "P(A ∣ B) = P(A∩B) / P(B)　　ln(ab) = ln a + ln b",
     "已知 B 发生，且 P(B)>0，便把 B 作为新的样本空间。exp 和自然对数 ln 互为反函数。ln 只接受正数。把许多小概率换到对数空间相加，可以避免连乘下溢。", "loss"),
    ("导数、偏导与链式法则", "dℒ/dx = (dℒ/dy)(dy/dx)　　(uv)′ = u′v + uv′",
     "导数是局部斜率。偏导只改变一个变量，梯度把所有偏导排在一起。若 y=x² 且 ℒ=3y，在 x=2 时有 dℒ/dx=3×4=12。实验中的 dx 常指 ∂ℒ/∂x，dy 是从下游传来的梯度。", "gelu"),
    ("常用微分与雅可比矩阵", "(eˣ)′ = eˣ　 (ln x)′ = 1/x　 (xⁿ)′ = nxⁿ⁻¹",
     "向量函数的导数可排成雅可比矩阵 J，行对应输出，列对应输入。反向计算 Jᵀdy，把输出的影响加回每个输入。δᵢⱼ 和 𝟙[i=j] 都表示下标相等取 1，其余取 0。", "att-bwd"),
    ("有限精度与误差", "误差上限 = 绝对容差 + 相对容差 × 参考尺度",
     "标准化 f32 数通常用 1 位符号、8 位指数和 23 位小数存储。加法会舍入，结合顺序可能影响末位。f64 有更长的有效数字，适合累加。接近 0 时绝对容差尤为重要。", "model-backward"),
    ("范数、平滑与余弦", "‖g‖₂ = √Σᵢ gᵢ²　　Σ_{i=0…s−1} βⁱ = (1−βˢ)/(1−β)",
     "二范数把全部分量折成一个长度。对 0<β<1，越早的样本在指数平均中权重越低。余弦取弧度，cos 0=1，cos(π/2)=0，cos π=−1，可以平滑插值两个学习率。", "adamw"),
    ("复杂度与字节", "O(T)　　O(T²)　　1 KiB = 1024 字节",
     "大 O 描述输入增长时主要开销怎样增长。若长度翻倍，线性项翻倍，平方项变成四倍。内存中的元素个数乘每个元素的字节数才是存储量，文件还需加上头部。", "offsets"),
]


class Note(NamedTuple):
    start: int
    end: int
    title: str
    text: str


class Lesson(NamedTuple):
    title: str
    intro: str
    equation: str
    notes: list[Note]
    derivations: list[tuple[int, str, str, str]]


def groups(filename):
    return [[line.split("|") for line in block.splitlines()]
            for block in (HERE / filename).read_text(encoding="utf-8").strip().split("\n\n")]


def load_lessons(steps, source):
    lessons = []
    note_groups = groups("notes.txt")
    fact_groups = groups("formulas.txt")
    if len(note_groups) != len(steps) or len(fact_groups) != len(steps):
        raise ValueError("Each guide chapter needs both notes and formulas")
    for step, notes, facts in zip(steps, note_groups, fact_groups):
        slug, title, intro, eq = facts[0]
        if slug != step.chapter.slug or int(notes[0][0]) != step.start:
            raise ValueError(f"Missing chapter boundary for {slug}")
        items = []
        for i, (start, snippet, label, text) in enumerate(notes):
            start = int(start)
            end = int(notes[i+1][0]) - 1 if i+1 < len(notes) else step.end
            if not (step.start <= start <= end <= step.end and snippet in source[start-1]):
                raise ValueError(f"Stale source note {slug} at L{start}: {snippet}")
            items.append(Note(start, end, label, text))
        proofs = []
        for line, label, formula, text in facts[1:]:
            n = int(line)
            if not step.start <= n <= step.end or not source[n-1].strip():
                raise ValueError(f"Formula outside {slug} at L{n}")
            proofs.append((n, label, formula, text))
        if not items or not proofs:
            raise ValueError(f"Missing lesson material for {slug}")
        lessons.append(Lesson(title, intro, eq, items, proofs))
    return lessons


def equation(text):
    def script(match):
        tag = "sub" if match[1] == "_" else "sup"
        return f"<{tag}>{match[2]}</{tag}>"
    markup = re.sub(r"([_^])\{([^{}]+)\}", script, escape(text))
    return f'<div class="equation">{markup}</div>'


def render_notes(lesson, slug):
    options = "".join(f'<option value="{i}">L{n.start}–{n.end}　{escape(n.title)}</option>'
                      for i, n in enumerate(lesson.notes))
    notes = "".join(
        f'<div class="line-note" data-start="{n.start}" data-end="{n.end}"{" hidden" if i else ""}>'
        f'<a href="#L{n.start}-L{n.end}" class="note-link">{escape(n.title)} <span>L{n.start}–{n.end} ↗</span></a>'
        f'<p>{escape(n.text)}</p></div>' for i, n in enumerate(lesson.notes))
    return f"""
        <div class="card-resources">
          <a href="#math-{slug}" class="to-exercise">公式与实验 ↗</a>
          <details class="source-notes">
            <summary>分段讲解 <span>{len(lesson.notes)}</span></summary>
            <div class="note-nav">
              <button aria-label="上一段">←</button>
              <select aria-label="选择本节源码段落">{options}</select>
              <button aria-label="下一段">→</button>
            </div>
            <div aria-live="polite">{notes}</div>
          </details>
        </div>"""


def render_fact(title, eq, text, href, label):
    return (f'<div class="fact"><h4>{escape(title)}</h4>{equation(eq)}'
            f'<p>{escape(text)}</p><a class="reference" href="{href}">{label} ↗</a></div>')


def tensor_metadata(source):
    """Use the shapes and descriptions beside the fields that the K code uses."""
    result = {}
    for struct, field, count in [("ParamOffsets", "params", 16), ("ActOffsets", "acts", 23)]:
        start = source.index("struct " + struct + " {") + 1
        for i in range(start, start + count):
            match = re.fullmatch(r"\s*(\w+):\s*i64 = 0, // (.+?)\s+\[([^]]+)\].*", source[i])
            if not match:
                raise ValueError(f"Missing tensor name or shape at L{i+1}")
            name, title, shape = match.groups()
            result[name] = {"field": field, "line": i+1, "title": title, "axes": shape.split(", ")}
    return json.dumps(result, ensure_ascii=False).replace("<", "\\u003c")


def render_lab(steps, lessons, source):
    build_lab.verify()
    sections, proofs, options, anchors = [], [], [], []
    for i, (step, lesson) in enumerate(zip(steps, lessons)):
        slug = step.chapter.slug
        anchors.append(f'<span id="math-{slug}" class="lab-anchor"></span>')
        options.append(f'<option value="{slug}">{i+1:02}　{escape(step.chapter.title)}</option>')
        hidden = "" if slug == "att-fwd" else " hidden"
        sections.append(f"""
          <div class="lab-intro" data-lesson="{slug}"{hidden}>
            <h3>{escape(lesson.title)}</h3>
            <p>{escape(lesson.intro)}</p>
            {equation(lesson.equation)}
            <a class="reference" href="#step-{slug}">读源码 L{step.start}–{step.end} ↗</a>
          </div>""")
        facts = "".join(render_fact(title, eq, text, f"#L{n}", f"源码 L{n}")
                        for n, title, eq, text in lesson.derivations)
        readings = [READINGS[slug]] if slug in READINGS else []
        if slug == "adamw":
            readings.extend([("Adam", "https://arxiv.org/abs/1412.6980"),
                             ("余弦退火", "https://arxiv.org/abs/1608.03983")])
        links = "".join(f'<a href="{href}" target="_blank" rel="noreferrer">{title} ↗</a>'
                        for title, href in readings)
        if links:
            links = '<div class="papers">延伸阅读' + links + '</div>'
        proofs.append(f'<div class="lab-proof" data-lesson="{slug}"{hidden}>'
                      f'<div class="facts">{facts}</div>{links}</div>')
    for anchor, (slug, mode, title, intro, eq) in VIEWS.items():
        anchors.append(f'<span id="math-{anchor}" class="lab-anchor"></span>')
        step = next(s for s in steps if s.chapter.slug == slug)
        sections.append(f"""
          <div class="lab-intro" data-view="{anchor}" data-owner="{slug}" data-mode="{mode}" hidden>
            <h3>{escape(title)}</h3><p>{escape(intro)}</p>{equation(eq)}
            <a class="reference" href="#step-{slug}">读源码 L{step.start}–{step.end} ↗</a>
          </div>""")
    basics = "".join(render_fact(name, eq, text, "#math-" + slug, "相关实验")
                     for name, eq, text, slug in BASICS)
    replacements = {
        "ENGINE": base64.b64encode(build_lab.ENGINE.read_bytes()).decode("ascii"),
        "WEIGHTS": base64.b64encode(build_lab.CHECKPOINT.read_bytes()).decode("ascii"),
        "ANCHORS": "".join(anchors), "TOPICS": "".join(options), "INTRO": "".join(sections),
        "PROOFS": "".join(proofs), "BASICS": basics, "N": len(steps),
        "LAYOUT": tensor_metadata(source),
    }
    template = (HERE / "site" / "lab.html").read_text(encoding="utf-8")
    return re.sub(r"{{([A-Z]+)}}", lambda match: str(replacements[match[1]]), template)
