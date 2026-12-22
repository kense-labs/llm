/*
 * Motion adapted from kense-labs/klang, docs/site/scrollycoding.js and style.css.
 * https://kense-labs.github.io/klang/samples/01_tour.k.html
 *
 * MIT License
 *
 * Copyright (c) 2026 The K contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

function create_code_motion(viewport, rows, source, reduced_motion) {
  "use strict";

  const lens = viewport.querySelector("#code-lens");
  const ghosts = viewport.querySelector(".k-sc-ghosts");
  const uncommented = rows.filter(row => !row.classList.contains("comment-only"));
  const moving = new Set();
  let previous_start = 0;
  let previous_end = -1;
  let glide;
  let cleanup;
  ghosts.addEventListener("animationend", event => event.target.remove());

  // The file stays in the DOM. Find only the visible lines, including partially
  // wrapped ones, without measuring the entire file at every chapter boundary.
  function visible_rows(top, height) {
    const lines = viewport.classList.contains("hide-comments") ? uncommented : rows;
    let low = 0;
    let high = lines.length;
    while (low < high) {
      const mid = (low + high) >>> 1;
      const row = lines[mid];
      if (row.offsetTop + row.offsetHeight <= top) low = mid + 1;
      else high = mid;
    }
    const result = [];
    for (let i = low; i < lines.length; i++) {
      const row = lines[i];
      const y = row.offsetTop - top;
      if (y >= height) break;
      const index = Number(row.dataset.line) - 1;
      result.push({ row, index, y, text: source[index].trim() });
    }
    return result;
  }

  // Match unchanged lines in order (longest common subsequence). Pair related
  // edits inside each gap, without treating a pair of blank lines as an anchor.
  function match_lines(before, after) {
    const m = before.length, n = after.length;
    const lengths = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
    for (let i = m - 1; i >= 0; --i) {
      for (let j = n - 1; j >= 0; --j) {
        const same = before[i].text && before[i].text === after[j].text;
        lengths[i][j] = same ? 1 + lengths[i + 1][j + 1] : Math.max(lengths[i + 1][j], lengths[i][j + 1]);
      }
    }

    const kept = new Set(), origins = new Map();
    const edited_out = new Set(), edited_in = new Set();
    let i = 0, j = 0;
    while (i < m && j < n) {
      const a = i, b = j;
      while (i < m && j < n && (!before[i].text || before[i].text !== after[j].text)) {
        if (lengths[i + 1][j] >= lengths[i][j + 1]) ++i;
        else ++j;
      }
      const old_size = i < m && j < n ? i - a : m - a;
      const new_size = i < m && j < n ? j - b : n - b;
      for (let k = 0; k < Math.min(old_size, new_size); ++k) {
        const left = before[a + k].text.match(/\w+/g) || [];
        const right = after[b + k].text.match(/\w+/g) || [];
        const shared = right.filter(word => left.includes(word)).length;
        if (Math.max(old_size, new_size) <= 6 || (shared && shared * 8 >= left.length + right.length)) {
          edited_out.add(a + k);
          edited_in.add(b + k);
        }
      }
      if (i < m && j < n) {
        kept.add(i);
        origins.set(j, before[i].y);
        ++i;
        ++j;
      }
    }
    return { kept, origins, edited_out, edited_in };
  }

  // Top/bottom bands enter vertically. Middle lines alternate sides and
  // paired edits cross in opposite directions, just as in the K tutorial.
  function edge(i, count, width, height, direction, edited, exiting) {
    const dx = Math.min(240, Math.max(115, Math.round(width * .44)));
    const dy = Math.min(148, Math.round(Math.max(220, height) * .4));
    const band = count < 5 ? 0 : Math.max(1, Math.floor(count * .18));
    const scale = exiting ? .78 : 1;
    const side = i % 2 ? 1 : -1;
    if (edited) return [(exiting ? -1 : 1) * Math.round(dx * .82 * scale), side * 10 * direction];
    if (i < band) return [side * 34, -direction * Math.round(dy * scale)];
    if (i >= count - band) return [-side * 34, direction * Math.round(dy * scale)];
    const offset = count > 1 ? i / (count - 1) - .5 : 0;
    return [Math.round(side * (exiting ? -1 : 1) * dx * scale), Math.round(offset * 46 * direction)];
  }

  function fly(element, kind, [x, y], delay) {
    element.style.setProperty("--sc-x", x + "px");
    element.style.setProperty("--sc-y", y + "px");
    element.style.setProperty("--sc-d", delay + "ms");
    element.classList.add(kind);
    if (kind !== "k-sc-ghost-out") moving.add(element);
  }

  function clear_motion() {
    clearTimeout(cleanup);
    glide?.cancel();
    glide = null;
    ghosts.replaceChildren();
    for (const element of moving) {
      element.classList.remove("k-sc-row-enter", "k-sc-row-arrive", "k-sc-row-glide", "is-changed");
      for (const key of ["--sc-x", "--sc-y", "--sc-d"]) element.style.removeProperty(key);
    }
    moving.clear();
  }

  function arrive(lines, direction, width, height) {
    const added = lines.filter(({ index }) => index < previous_start || index > previous_end);
    const focus = (added.length ? added : lines).slice(0, 28);
    focus.forEach(({ row }, i) => {
      const vector = edge(i, focus.length, width * .65, height * .65, direction, false, false);
      fly(row, "k-sc-row-arrive", vector, Math.min(180, 20 * i));
    });
    cleanup = setTimeout(clear_motion, 860);
  }

  function morph(before, after, direction, width, height, old_left) {
    const { kept, origins, edited_out, edited_in } = match_lines(before, after);
    const fragment = document.createDocumentFragment();
    ghosts.style.top = viewport.scrollTop + "px";
    ghosts.style.height = height + "px";
    ghosts.style.transform = "translateX(" + -old_left + "px)";
    let exits = 0;
    before.forEach(({ row, index, text, y }, i) => {
      if (kept.has(i) || !text || exits >= 36) return;
      // Copy only the painted text. The stationary gutter, selectable source,
      // line links and accessible tree continue to refer to the original file.
      const old = row.querySelector(".k-sc-txt").cloneNode(true);
      old.className = "";
      old.style.top = y + "px";
      old.style.setProperty("--depth", row.style.getPropertyValue("--depth"));
      if (index < previous_start || index > previous_end) old.classList.add("is-context");
      const vector = edge(i, before.length, width, height, direction, edited_out.has(i), true);
      fly(old, "k-sc-ghost-out", vector, Math.min(72, 9 * exits++));
      fragment.append(old);
    });
    ghosts.replaceChildren(fragment);

    let entries = 0;
    after.forEach(({ row, y, text }, i) => {
      if (!text) return;
      if (origins.has(i)) {
        const delta = origins.get(i) - y;
        if (Math.abs(delta) >= .5) fly(row, "k-sc-row-glide", [0, delta], 0);
        return;
      }
      const vector = edge(i, after.length, width, height, direction, edited_in.has(i), false);
      fly(row, "k-sc-row-enter", vector, 75 + Math.min(200, 22 * entries++));
      if (origins.size || edited_in.size) row.classList.add("is-changed");
    });
    cleanup = setTimeout(clear_motion, 1200);
  }

  // start and end are inclusive indices in the original file. The measured
  // coordinates reflect wrapping, comment visibility and the current font.
  return function move_code(start, end, animate) {
    const changed = start !== previous_start || end !== previous_end;
    const play = animate && changed && previous_end >= 0 && !reduced_motion.matches && !!lens.animate;
    const old_lens = lens.getBoundingClientRect();
    const box = viewport.getBoundingClientRect();
    const old_top = viewport.scrollTop;
    const old_left = viewport.scrollLeft;
    clear_motion();

    const width = viewport.clientWidth, height = viewport.clientHeight;
    const top = rows[start].offsetTop;
    const size = rows[end].offsetTop + rows[end].offsetHeight - top;
    const target = Math.max(0, Math.min(top - Math.max(32, height * .24), viewport.scrollHeight - height));
    const direction = start === previous_start ? Math.sign(end - previous_end) : Math.sign(start - previous_start);
    // Native smooth scrolling works for overlapping views. For disjoint views
    // it would finish the entry animation before the new lines came on screen.
    const far = play && Math.abs(target - old_top) >= height;
    const before = far ? visible_rows(old_top, height) : null;
    viewport.scrollTo({ top: target, left: 0, behavior: play && !far ? "smooth" : "instant" });
    lens.style.transform = "translateY(" + top + "px)";
    lens.style.height = size + "px";
    if (play) {
      const y = old_lens.top - box.top + (far ? viewport.scrollTop : old_top);
      glide = lens.animate([
        { transform: "translateY(" + y + "px)", height: old_lens.height + "px" },
        { transform: lens.style.transform, height: lens.style.height },
      ], { duration: 420, easing: "cubic-bezier(.22, 1, .36, 1)" });
      const after = visible_rows(far ? viewport.scrollTop : target, height);
      if (far) {
        morph(before, after, direction, width, height, old_left);
      } else {
        arrive(after.filter(line => line.index >= start && line.index <= end), direction, width, height);
      }
    }
    previous_start = start;
    previous_end = end;
  };
}
