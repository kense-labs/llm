#!/usr/bin/env python3
"""Build one offline-capable HTML page, including the exact source of llm.k."""

from __future__ import annotations

import argparse
import csv
import html
import math
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

from guide import CHAPTERS, Chapter
from lessons import Lesson, load_lessons, render_lab, render_notes

DOCS = Path(__file__).resolve().parent
SITE = DOCS / "site"
ROOT = DOCS.parent
OUT_PATH = DOCS / "index.html"
REPO = "https://github.com/kense-labs/llm"
INSTALL = "curl -fsSL https://raw.githubusercontent.com/kense-labs/klang/main/scripts/install.sh | sh"
COMMANDS = {
    "安装 K": INSTALL,
    "获取源码": f"git clone {REPO}.git && cd llm",
    "测试与编译": "k test -v && k build -O3 --lto --cpu=native -o build/llmk main.k",
    "数字任务": "./build/llmk demo-digits --digits 4 --steps 400 --channels 32 --batch 16 --lr 0.008",
    "文本训练": "./build/llmk train --steps 400 --channels 32 --seq 64 --batch 8 --lr 0.01 --save build/demo.bin",
    "采样": './build/llmk sample --ckpt build/demo.bin --prompt "To be, or not " --tokens 90 --temp 0.0',
}

# Match the categories used in the K documentation site's klang.xml.
KEYWORDS = set("""
    namespace import const struct root enum type fn let var return if else guard for in upto
    while loop break continue as as! extern pure defer match async await requires ensures
    invariant decreases checkfree abortfree total recursive inline nowrap ghost par
""".split())
TYPES = set("i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 bool".split())
BUILTINS = set("sqrt exp log tanh pow cos sin min max abs print assert prove resize push append clear".split())
TOKEN = re.compile(
    r"(?P<cm>//.*$)"
    r"""|(?P<str>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"""
    r"|(?P<num>\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)"
    r"|(?P<id>\bas!|\b[A-Za-z_][A-Za-z0-9_]*\b)"
    r"|(?P<op>::|\.\.|->|\+=|-=|\*=|/=|==|!=|<=|>=|&&|\|\||[&!+*/%=<>-])"
)
DECLARATION = re.compile(r"^(?:(?:root|checkfree|abortfree|pure|total) )*(fn|struct|const) (\w+)")


def highlight_k_line(line: str) -> str:
    indent = len(line) - len(line.lstrip())
    parts = [f'<span class="indent">{line[:indent]}</span>'] if indent else []
    start = indent
    for match in TOKEN.finditer(line, indent):
        parts.append(html.escape(line[start:match.start()]))
        start = match.end()
        token, kind = match.group(), match.lastgroup
        if kind == "id":
            if token in KEYWORDS:
                kind = "kw"
            elif token in {"true", "false", "null"} or token.isupper():
                kind = "cn"
            elif token in TYPES or token[0].isupper():
                kind = "ty"
            elif line[start:].startswith("("):
                kind = "bi" if token in BUILTINS else "fn"
            else:
                parts.append(token)
                continue
        parts.append(f'<span class="tok-{kind}">{html.escape(token)}</span>')
    parts.append(html.escape(line[start:]))
    return "".join(parts)


@dataclass(frozen=True)
class Step:
    chapter: Chapter
    start: int
    end: int
    focus: list[tuple[str, int, int]]


def build_steps(lines: list[str]) -> list[Step]:
    """Resolve symbol spans in formatted K and partition the source without gaps."""
    symbols = {}
    for index, line in enumerate(lines):
        match = DECLARATION.match(line)
        if not match:
            continue
        kind, name = match.groups()
        if name in symbols:
            raise ValueError(f"Ambiguous declaration: {name}")
        # k format keeps the closing brace of top-level blocks in column one.
        end = index if kind == "const" else lines.index("}", index + 1)
        symbols[name] = (index + 1, end + 1)

    def find(needle: str, start: int, end: int) -> int:
        for num in range(start, end + 1):
            if needle in lines[num - 1]:
                return num
        raise ValueError(f"Anchor {needle!r} missing in llm.k:{start}–{end}")

    cursor = 1
    steps = []
    for chapter in CHAPTERS:
        end = symbols[chapter.last_symbol][1]
        while end < len(lines) and not lines[end].strip():
            end += 1
        focus = []
        for label, *anchors in chapter.focus:
            if len(anchors) == 1:
                first, last = symbols[anchors[0]]
            else:
                first = find(anchors[0], cursor, end)
                last = find(anchors[1], first, end)
            if not cursor <= first <= last <= end:
                raise ValueError(f"Invalid range for {chapter.slug}/{label}: {first}–{last}")
            focus.append((label, first, last))
        steps.append(Step(chapter, cursor, end, focus))
        cursor = end + 1
    if cursor != len(lines) + 1:
        raise ValueError(f"Uncovered code from line {cursor}")
    return steps


def render_card(number: int, step: Step, lesson: Lesson) -> str:
    chapter = step.chapter
    buttons = "".join(
        f'<button class="focus-chip" data-start="{first}" data-end="{last}" aria-pressed="false">'
        f'{html.escape(label)} <span>L{first}–{last}</span></button>'
        for label, first, last in step.focus
    )
    return f"""
      <article class="k-step-card{' is-active' if number == 1 else ''}" id="step-{chapter.slug}"
               data-start="{step.start}" data-end="{step.end}" data-stage="{chapter.stage}">
        <div class="step-meta">
          <span class="step-num">{number:02}</span> {chapter.stage}
          <a href="{REPO}/blob/main/llm.k#L{step.start}-L{step.end}" class="lines" target="_blank" rel="noreferrer"
             aria-label="L{step.start}–{step.end} ↗ 在 GitHub 查看源码">L{step.start}–{step.end} ↗</a>
        </div>
        <h3><a href="#step-{chapter.slug}">{html.escape(chapter.title)}</a></h3>
        <p>{chapter.body}</p>
        <div class="formula"><code>{html.escape(chapter.formula)}</code><small>{html.escape(chapter.shape)}</small></div>
        <div class="focus-strip">{buttons}</div>
{render_notes(lesson, chapter.slug)}
      </article>"""


def render_code(lines: list[str]) -> str:
    # Each number and its source are in one row. Blank lines have height via CSS.
    rows = []
    for i, line in enumerate(lines, 1):
        trimmed = line.lstrip()
        depth = (len(line) - len(trimmed)) // 4
        cls = "k-sc-row comment-only" if trimmed.startswith("//") else "k-sc-row"
        rows.append(
            f'<span class="{cls}" data-line="{i}" style="--depth:{depth}">'
            f'<span class="k-sc-ln" aria-hidden="true">{i}</span>'
            f'<span class="k-sc-txt">{highlight_k_line(line)}</span></span>'
        )
    return "\n".join(rows)



def render_charts() -> str:
    with (SITE / "loss.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    steps = [int(row["step"]) for row in rows]
    if steps != [1, *range(20, 401, 20)]:
        raise ValueError("Expected loss measurements for step 1 and every 20 steps through 400")
    charts = []
    for task, name, caption in [
        ("digits", "四位数字排序与反转", "26,240 个参数 · 贪心解码答对 38 / 40 题"),
        ("text", "字节级文本训练", "35,712 个参数 · 内置英文语料，序列长度 64"),
    ]:
        losses = [float(row[task]) for row in rows]
        if not all(math.isfinite(loss) and loss >= 0 for loss in losses):
            raise ValueError(f"Invalid losses for {task}")
        top = math.ceil(max(losses))
        points = [(36 + 444 * step / 400, 154 - 138 * loss / top) for step, loss in zip(steps, losses)]
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        grid = "".join(
            f'<path d="M36 {154-i*46}H480"/><text x="26" y="{158-i*46}" text-anchor="end">{top*i/3:g}</text>'
            for i in range(4)
        )
        ticks = "".join(
            f'<text x="{36 + 111*i}" y="176" text-anchor="middle">{100*i}</text>'
            for i in range(5)
        )
        dots = "".join(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" data-step="{step}" data-loss="{loss:.4f}"/>'
            for (x, y), step, loss in zip(points, steps, losses)
        )
        charts.append(f"""
        <article class="chart" data-task="{task}">
          <h3>{name}</h3>
          <p>{caption}</p>
          <div class="chart-label"><span>Loss</span><strong>{losses[0]:.4f} → {losses[-1]:.4f}</strong></div>
          <svg viewBox="0 0 508 184" role="img" aria-label="{name}的训练损失随步数变化">
            <g class="grid">{grid}{ticks}</g>
            <polyline points="{coords}"/>
            {dots}
          </svg>
          <label>查看训练步数 <output>{steps[-1]} 步 · {losses[-1]:.4f}</output>
            <input type="range" min="0" max="{len(points)-1}" value="{len(points)-1}" aria-label="{name}的采样点">
          </label>
        </article>""")
    return "".join(charts)



def minify_css(src: str) -> str:
    out, i, n, quote, line_start, last_space = [], 0, len(src), "", True, False
    while i < n:
        ch = src[i]
        if quote:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                i += 1
                out.append(src[i])
            elif ch == quote:
                quote = ""
            line_start = last_space = False
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            i = (end + 2) if end != -1 else n
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            line_start = last_space = False
            i += 1
            continue
        if ch in ("\n", "\r"):
            if not line_start:
                out.append("\n")
                line_start = True
                last_space = False
            i += 1
            continue
        if ch in (" ", "\t"):
            if not line_start and not last_space:
                out.append(" ")
                last_space = True
            i += 1
            continue
        out.append(ch)
        line_start = last_space = False
        i += 1
    return "".join(out)

def render_html(lines: list[str], steps: list[Step]) -> str:
    lessons = load_lessons(steps, lines)
    mark = (SITE / "mark.svg").read_text(encoding="utf-8").strip()
    favicon = mark.replace("<defs>", "<style>svg{color:#111}@media(prefers-color-scheme:dark){svg{color:white}}</style><defs>")
    tabs = "".join(
        f'<button class="cmd-tab" data-command="{html.escape(command)}" aria-pressed="{str(i == 0).lower()}">{name}</button>'
        for i, (name, command) in enumerate(COMMANDS.items())
    )
    options = "".join(
        f'<option value="{i}">{i+1:02}　{html.escape(step.chapter.title)}</option>'
        for i, step in enumerate(steps)
    )
    stages = {}
    for i, step in enumerate(steps):
        stages.setdefault(step.chapter.stage, i)
    pipeline = "".join(
        f'<button class="pipe-node" data-jump="{i}">{stage}</button>'
        for stage, i in stages.items()
    )
    run = "\n".join([INSTALL, 'export PATH="$HOME/.klang/current:$PATH"', *list(COMMANDS.values())[1:]])
    replacements = {
        "MARK": mark, "FAVICON": quote(favicon, safe=""), "LINES": len(lines), "COUNT": len(steps),
        "TABS": tabs, "COMMAND": html.escape(INSTALL), "RUN": html.escape(run),
        "OPTIONS": options, "PIPELINE": pipeline, "CODE": render_code(lines),
        "CARDS": "".join(render_card(i+1, step, lessons[i]) for i, step in enumerate(steps)),
        "LAB": render_lab(steps, lessons, lines),
        "CHARTS": render_charts(),
        "CSS": minify_css("\n".join((SITE / name).read_text(encoding="utf-8") for name in ("style.css", "lab.css"))),
        "JS": "\n".join((SITE / name).read_text(encoding="utf-8")
                         for name in ("scrollycoding.js", "engine.js", "experiments.js", "lab.js", "site.js")),
    }
    template = (SITE / "template.html").read_text(encoding="utf-8")
    return re.sub(r"{{([A-Z]+)}}", lambda m: str(replacements[m[1]]), template)


class SiteCheck(HTMLParser):
    """Validate rendered fragments and the text readers actually copy from the page."""

    def __init__(self):
        super().__init__()
        self.ids = set()
        self.targets = set()
        self.lines = []
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            ident = values["id"]
            if ident in self.ids:
                raise ValueError(f"Duplicate id: {ident}")
            self.ids.add(ident)
        href = values.get("href", "")
        if href.startswith("#"):
            self.targets.add(href[1:])
        for key in ("aria-controls", "aria-labelledby", "for", "data-copy"):
            self.targets.update(values.get(key, "").split())
        if tag == "span":
            if self.depth:
                self.depth += 1
            elif values.get("class") == "k-sc-txt":
                self.lines.append("")
                self.depth = 1

    def handle_data(self, data):
        if self.depth:
            self.lines[-1] += data

    def handle_endtag(self, tag):
        if tag == "span" and self.depth:
            self.depth -= 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--check", action="store_true", help="Verify rendered code and navigation before writing")
    args = parser.parse_args()
    lines = (ROOT / "llm.k").read_text(encoding="utf-8").splitlines()
    steps = build_steps(lines)
    page = render_html(lines, steps)
    if args.check:
        audit = SiteCheck()
        audit.feed(page)
        audit.close()
        if audit.lines != lines:
            raise ValueError("Rendered code differs from llm.k")
        # Source fragments are handled by jump_to_line in the sticky reader.
        missing = set()
        for target in audit.targets - audit.ids:
            span = re.fullmatch(r"L(\d+)(?:-L(\d+))?", target)
            if not span or not 1 <= int(span[1]) <= int(span[2] or span[1]) <= len(lines):
                missing.add(target)
        if missing:
            raise ValueError(f"Broken internal targets: {sorted(missing)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(page.encode("utf-8"))
    focus_count = sum(len(step.focus) for step in steps)
    print(f"Built {args.out}: {len(steps)} chapters, {focus_count} selections, {len(lines)} lines")


if __name__ == "__main__":
    main()
