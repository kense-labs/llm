(() => {
  "use strict";

  const $ = (selector, parent = document) => parent.querySelector(selector);
  const all = (selector, parent = document) => Array.from(parent.querySelectorAll(selector));
  const reduced_motion = matchMedia("(prefers-reduced-motion: reduce)");
  const mobile = matchMedia("(max-width: 850px)");
  const pad = number => String(number).padStart(2, "0");

  // Use the K site's font on Pages. Local files stay offline and use installed fonts.
  if (location.hostname === "kense-labs.github.io" && "FontFace" in window) {
    const font = new FontFace("Fira Code", "url(/klang/fonts/FiraCode-Regular.ttf)");
    font.load().then(loaded => document.fonts.add(loaded)).catch(() => {});
  }

  function remember(key, value) {
    try { localStorage.setItem("llmk-" + key, value); } catch { /* private browsing */ }
  }

  function select_button(buttons, selected) {
    for (const button of buttons) button.setAttribute("aria-pressed", button === selected);
  }

  function reveal_horizontally(button) {
    const parent = button.parentElement;
    const box = button.getBoundingClientRect();
    const bounds = parent.getBoundingClientRect();
    if (box.left < bounds.left || box.right > bounds.right) {
      parent.scrollLeft += box.left - bounds.left + (box.width - bounds.width) / 2;
    }
  }

  const menus = all(".topbar details");
  function close_menus(except) {
    for (const menu of menus) {
      if (menu !== except && menu.open) menu.open = false;
    }
  }
  document.addEventListener("click", event => {
    close_menus(event.target.closest("a") ? null : event.target.closest("details"));
  });
  document.addEventListener("focusin", event => close_menus(event.target.closest("details")));
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    const open = $(".topbar details[open]");
    if (open) {
      open.open = false;
      $("summary", open).focus();
    }
  });

  const theme_button = $("#theme-toggle");
  function set_theme(value) {
    root.dataset.theme = value;
    theme_button.setAttribute("aria-pressed", value === "dark");
    theme_button.title = value === "dark" ? "切换到浅色主题" : "切换到深色主题";
  }
  set_theme(root.dataset.theme);
  theme_button.onclick = () => {
    set_theme(root.dataset.theme === "light" ? "dark" : "light");
    remember("theme", root.dataset.theme);
  };
  color_scheme.addEventListener("change", event => {
    if (!load_pref("theme")) set_theme(event.matches ? "dark" : "light");
  });

  const palette = $("#palette");
  const options = all("[data-accent]", palette);
  const custom = $("#custom-color");
  function set_accent(value) {
    const button = options.find(item => item.dataset.accent === value);
    if (/^#[0-9a-f]{6}$/i.test(value)) {
      const channels = value.slice(1).match(/../g).map(pair => {
        const n = parseInt(pair, 16) / 255;
        return n <= .04045 ? n / 12.92 : ((n + .055) / 1.055) ** 2.4;
      });
      const luminance = channels[0] * .2126 + channels[1] * .7152 + channels[2] * .0722;
      root.style.setProperty("--custom", value);
      root.style.setProperty("--contrast", luminance > .179 ? "#000" : "#fff");
      custom.value = value;
    } else if (!button) {
      return set_accent("neutral");
    }
    root.dataset.accent = value;
    select_button(options, button);
  }
  set_accent(root.dataset.accent);
  for (const option of options) {
    option.onclick = () => {
      set_accent(option.dataset.accent);
      remember("accent", root.dataset.accent);
      palette.open = false;
      $("summary", palette).focus();
    };
  }
  custom.oninput = () => set_accent(custom.value);
  custom.onchange = () => remember("accent", custom.value);

  const tickets = all(".ticket");
  const reel = $("#reel");
  let slot = 0;
  reel.onclick = () => {
    slot = (slot + 1) % tickets.length;
    tickets.forEach((ticket, i) => { ticket.dataset.slot = (i - slot + 4) % 3 - 1; });
    reel.setAttribute("aria-label", tickets[slot].textContent.trim() + "，点击切换训练阶段");
  };

  let notice_timeout;
  function notify(message) {
    const notice = $("#notice");
    notice.textContent = message;
    clearTimeout(notice_timeout);
    notice_timeout = setTimeout(() => { notice.textContent = ""; }, 1800);
  }
  async function copy_text(text) {
    try {
      await navigator.clipboard.writeText(text);
      notify("已复制");
    } catch {
      // file: pages and some embedded browsers restrict the async clipboard API.
      const field = document.createElement("textarea");
      const previous = document.activeElement;
      field.style.cssText = "position:fixed;left:-10000px;top:0";
      field.value = text;
      document.body.append(field);
      field.select();
      try {
        if (!document.execCommand("copy")) throw new Error();
        notify("已复制");
      } catch {
        notify("无法访问剪贴板，请手动复制");
      } finally {
        field.remove();
        previous.focus({ preventScroll: true });
      }
    }
  }

  const tabs = all("[data-command]");
  for (const tab of tabs) {
    tab.onclick = () => {
      select_button(tabs, tab);
      $("#hero-cmd").textContent = tab.dataset.command;
      $("#hero-cmd").scrollLeft = 0;
      reveal_horizontally(tab);
    };
  }
  const modes = all("[data-mode]");
  const shell = $("#run-command").textContent;
  for (const mode of modes) {
    mode.onclick = () => {
      select_button(modes, mode);
      $("#run-command").textContent = mode.dataset.mode === "notebook" ? "%%bash\nset -e\n" + shell : shell;
    };
  }
  for (const copy of all("[data-copy]")) {
    copy.onclick = () => copy_text(document.getElementById(copy.dataset.copy).textContent);
  }

  // All line numbers below are one-based, just like GitHub's #L123-L128 links.
  const cards = all(".k-step-card");
  const rows = all(".k-sc-row");
  const source = rows.map(row => $(".k-sc-txt", row).textContent);
  const viewport = $("#code-viewport");
  const move_code = create_code_motion(viewport, rows, source, reduced_motion);
  const stage = $(".stage");
  const reader = $(".reader");
  const chapters = $("#chapters");
  const pipeline = all(".pipe-node");
  const first_line = element => Number(element.dataset.start);
  const last_line = element => Number(element.dataset.end);
  let active = -1;
  let first = 1;
  let last = 0;
  let pending_focus;

  function position_lens(animate) {
    let begin = first - 1;
    let end = last - 1;
    while (begin < end && !rows[begin].offsetHeight) begin++;
    while (end > begin && !rows[end].offsetHeight) end--;
    if (!rows[begin].offsetHeight) {
      viewport.classList.remove("hide-comments");
      $("#btn-comments").setAttribute("aria-pressed", "true");
      begin = first - 1;
      end = last - 1;
    }
    move_code(begin, end, animate);
  }

  function focus_lines(start, end, animate) {
    for (let i = first - 1; i < last; i++) rows[i].classList.remove("is-focus");
    first = start;
    last = end;
    for (let i = first - 1; i < last; i++) rows[i].classList.add("is-focus");
    const range = $("#stage-range");
    range.textContent = first === last ? "L" + first : "L" + first + "–" + last;
    range.href = "https://github.com/kense-labs/llm/blob/main/llm.k#L" + first + "-L" + last;
    position_lens(animate);
  }

  function select_note(card, line, expand) {
    const section = $(".source-notes", card);
    const notes = all(".line-note", section);
    const i = notes.findIndex(note => first_line(note) <= line && line <= last_line(note));
    if (i < 0) return;
    if (expand) section.open = true;
    $("select", section).selectedIndex = i;
    notes.forEach((note, j) => { note.hidden = i !== j; });
    const [prev, next] = all("button", section);
    prev.disabled = i === 0;
    next.disabled = i === notes.length - 1;
  }

  function activate(index, selection = null, origin = "action") {
    const card = cards[index];
    if (!card) return;
    clearTimeout(pending_focus);
    const old = $(".focus-chip[aria-pressed=true]");
    if (old) old.setAttribute("aria-pressed", "false");
    if (selection?.chip) selection.chip.setAttribute("aria-pressed", "true");
    if (selection) select_note(card, selection.first, !selection.chip);

    if (index !== active) {
      cards[active]?.classList.remove("is-active");
      active = index;
      card.classList.add("is-active");
      chapters.value = String(index);
      $("#prev").disabled = index === 0;
      $("#next").disabled = index === cards.length - 1;
      $("#stage-counter").textContent = pad(index + 1) + " / " + pad(cards.length);
      $("#progress-fill").style.transform = "scaleX(" + (index + 1) / cards.length + ")";
      for (const node of pipeline) {
        if (node.textContent === card.dataset.stage) {
          node.setAttribute("aria-current", "step");
          reveal_horizontally(node);
        } else {
          node.removeAttribute("aria-current");
        }
      }
    }
    // Update the narrative immediately, but allow a fast flick to skip
    // intermediate code transitions. Explicit selections always win.
    const render = () => focus_lines(selection?.first ?? first_line(card), selection?.last ?? last_line(card), origin !== "initial");
    if (origin === "scroll" && !reduced_motion.matches) pending_focus = setTimeout(render, 65);
    else render();
  }

  function jump(index, selection = null, update_url = true) {
    const card = cards[index];
    if (!card) return;
    activate(index, selection);
    card.scrollIntoView({ block: "start", behavior: "instant" });
    if (selection && !selection.chip) {
      const notes = $(".source-notes", card);
      if (notes.getBoundingClientRect().bottom > innerHeight - 12) {
        notes.scrollIntoView({ block: "start", behavior: "instant" });
      }
    }
    if (update_url) {
      const anchor = selection ? "L" + first + (last > first ? "-L" + last : "") : card.id;
      history.replaceState(null, "", "#" + anchor);
    }
  }

  function jump_to_line(start, end = start, update_url = true) {
    if (start < 1 || end > rows.length || start > end) return;
    const index = cards.findIndex(card => last_line(card) >= start);
    const chip = all(".focus-chip", cards[index]).find(button => first_line(button) === start && last_line(button) === end);
    jump(index, { first: start, last: end, chip }, update_url);
  }

  function follow_hash() {
    const hash = location.hash.slice(1);
    const line = /^L(\d+)(?:-L?(\d+))?$/i.exec(hash);
    if (line) return jump_to_line(Number(line[1]), Number(line[2] || line[1]), false);
    const index = cards.findIndex(card => card.id === hash);
    if (index >= 0) jump(index, null, false);
    else if (hash === "walkthrough") activate(0);
  }
  window.addEventListener("hashchange", follow_hash);

  cards.forEach((card, index) => {
    const details = $(".source-notes", card);
    const select = $("select", details);
    const notes = all(".line-note", details);
    const [prev, next] = all("button", details);
    const read_note = i => {
      if (!notes[i]) return;
      const start = first_line(notes[i]);
      const end = last_line(notes[i]);
      activate(index, { first: start, last: end });
      history.replaceState(null, "", "#L" + start + "-L" + end);
      const box = details.getBoundingClientRect();
      if (box.bottom > innerHeight || box.top < (mobile.matches ? stage.getBoundingClientRect().bottom : 65)) {
        details.scrollIntoView({ block: "start", behavior: "instant" });
      }
    };
    select_note(card, first_line(card), false);
    prev.onclick = () => read_note(select.selectedIndex - 1);
    next.onclick = () => read_note(select.selectedIndex + 1);
    select.onchange = () => read_note(select.selectedIndex);
    $("summary", details).onclick = event => {
      event.preventDefault();
      if (details.open) details.open = false;
      else read_note(select.selectedIndex);
    };
    card.onclick = event => {
      if (event.target.closest("a, details") || window.getSelection()?.toString()) return;
      const chip = event.target.closest(".focus-chip");
      if (chip && chip.getAttribute("aria-pressed") !== "true") {
        jump(index, { first: first_line(chip), last: last_line(chip), chip });
      } else {
        jump(index);
      }
    };
  });
  chapters.onchange = () => jump(Number(chapters.value));
  $("#prev").onclick = () => jump(active - 1);
  $("#next").onclick = () => jump(active + 1);
  for (const node of pipeline) node.onclick = () => jump(Number(node.dataset.jump));
  $("#code-lines").onclick = event => {
    const row = event.target.closest(".k-sc-row");
    if (row && !window.getSelection()?.toString()) jump_to_line(Number(row.dataset.line));
  };
  $("#btn-copy").onclick = () => copy_text(source.slice(first - 1, last).join("\n").trimEnd());
  $("#btn-focus-mode").onclick = event => {
    event.currentTarget.setAttribute("aria-pressed", viewport.classList.toggle("has-focus"));
  };
  $("#btn-comments").onclick = event => {
    event.currentTarget.setAttribute("aria-pressed", !viewport.classList.toggle("hide-comments"));
    position_lens(false);
  };
  $("#btn-wrap").onclick = event => {
    event.currentTarget.setAttribute("aria-pressed", viewport.classList.toggle("wrap"));
    position_lens(false);
  };

  const back_to_top = $("#k-btt-fab");
  const progress_ring = $(".k-btt-ring-fill", back_to_top);
  function sync_back_to_top() {
    const y = Math.max(0, window.scrollY);
    const distance = Math.max(1, root.scrollHeight - window.innerHeight);
    const visible = y > 320;
    if (visible !== back_to_top.classList.contains("is-visible")) {
      if (!visible && document.activeElement === back_to_top) $(".brand").focus({ preventScroll: true });
      back_to_top.classList.toggle("is-visible", visible);
      back_to_top.setAttribute("aria-hidden", String(!visible));
      back_to_top.tabIndex = visible ? 0 : -1;
    }
    progress_ring.style.strokeDashoffset = (100 * (1 - Math.min(1, y / distance))).toFixed(2);
  }
  back_to_top.onclick = () => {
    if (location.hash) history.replaceState(history.state, "", "#top");
    $(".brand").focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: reduced_motion.matches ? "instant" : "smooth" });
  };

  // K's reading line is at 34% of the visible area. On narrow screens the
  // sticky code panel occupies the top of that area, above the narrative.
  function sync_reader() {
    const region = reader.getBoundingClientRect();
    if (region.top >= innerHeight || region.bottom <= 0) return;
    const offset = mobile.matches ? parseFloat(getComputedStyle(stage).top) + stage.offsetHeight + 8 : 0;
    const target = offset + (innerHeight - offset) * .34;
    const edge = offset || 70;
    let index = active;
    let best = Infinity;
    for (const [i, card] of cards.entries()) {
      const { top, bottom } = card.getBoundingClientRect();
      if (bottom < edge || top > innerHeight - 50) continue;
      let distance = Math.abs((top + bottom) / 2 - target);
      if (top <= target && target <= bottom) distance *= .2;
      if (distance < best) {
        best = distance;
        index = i;
      }
    }
    if (index !== active) activate(index, null, "scroll");
  }
  // Share one frame update for document scrolls, leaving the code pane independent.
  let scheduled = false;
  let measure_code = false;
  function schedule_page_update() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      if (measure_code) {
        measure_code = false;
        position_lens(false);
      }
      sync_back_to_top();
      sync_reader();
    });
  }
  window.addEventListener("scroll", schedule_page_update, { passive: true });
  window.addEventListener("resize", schedule_page_update);
  window.addEventListener("pageshow", schedule_page_update);
  const observer = new ResizeObserver(entries => {
    if (entries.some(entry => entry.target !== document.body)) measure_code = true;
    schedule_page_update();
  });
  observer.observe(document.body);
  observer.observe(viewport);
  observer.observe($("#code-pre"));
  reduced_motion.addEventListener("change", () => position_lens(false));
  activate(0, null, "initial");
  if (location.hash) follow_hash();
  else sync_reader();
  sync_back_to_top();

  // Search only the bundled chapter notes and source. This also works from file:.
  const dialog = $("#search");
  const query = $("#query");
  const results = $("#results");
  const titles = cards.map(card => $("h3", card).textContent);
  const annotations = all(".line-note, .lab-intro, .lab-reading .fact").map(item => {
    const topic = item.dataset.view || item.closest("[data-lesson]")?.dataset.lesson;
    const match = item.classList.contains("line-note");
    const label = match ? "L" + first_line(item) : topic ? "实验" : "基础";
    const name = $("h3, h4, .note-link", item).textContent;
    return { name, label, text: item.textContent.toLowerCase(), open() {
      if (match) return jump_to_line(first_line(item), last_line(item));
      if (topic) math_lab.select(topic, true);
      const parent = item.closest("details");
      if (parent) {
        parent.open = true;
        item.scrollIntoView({ block: "start", behavior: "instant" });
      }
    } };
  });
  const declarations = source.map(line => /^(?:(?:checkfree|root) )?(?:fn|struct|const) (\w+)/.exec(line)?.[1]);
  function search() {
    const term = query.value.trim().toLowerCase();
    const matches = [];
    const range = /^#?l?(\d+)(?:-l?(\d+))?$/.exec(term);
    if (range) {
      const start = Number(range[1]);
      const end = Number(range[2] || start);
      if (1 <= start && start <= end && end <= source.length) {
        matches.push(["L" + start, source[start - 1].trim() || "空行", () => jump_to_line(start, end)]);
      }
    } else {
      titles.forEach((title, i) => {
        if (!term || (title + " " + cards[i].dataset.stage).toLowerCase().includes(term)) {
          matches.push([pad(i + 1), title, () => jump(i)]);
        }
      });
      if (term) {
        const hits = [];
        source.forEach((line, i) => {
          if (!line.toLowerCase().includes(term)) return;
          const hit = ["L" + (i + 1), line.trim(), () => jump_to_line(i + 1)];
          if (declarations[i]?.toLowerCase().includes(term)) matches.push(hit);
          else hits.push(hit);
        });
        for (const item of annotations) {
          if (item.text.includes(term)) matches.push([item.label, item.name, item.open]);
        }
        matches.push(...hits);
      }
    }
    results.replaceChildren();
    if (!matches.length) {
      const hint = document.createElement("p");
      hint.textContent = "没有找到匹配项。可以输入 L1 到 L" + source.length + " 之间的行号。";
      results.append(hint);
    }
    for (const [label, value, action] of matches.slice(0, 60)) {
      const button = document.createElement("button");
      const number = document.createElement("span");
      const text = document.createElement("strong");
      number.textContent = label;
      text.textContent = value;
      button.append(number, text);
      button.onclick = () => { dialog.close(); action(); };
      results.append(button);
    }
    results.scrollTop = 0;
  }
  function open_search() {
    close_menus();
    query.value = "";
    search();
    dialog.showModal();
    query.focus();
  }
  $("#open-search").onclick = $("#find-code").onclick = open_search;
  $("#close-search").onclick = () => dialog.close();
  query.oninput = search;
  dialog.onkeydown = event => {
    if (event.isComposing) return;
    if (event.key === "Enter" && event.target === query) {
      event.preventDefault();
      $("button", results)?.click();
      return;
    }
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    const items = [query, ...all("button", results)];
    const index = items.indexOf(document.activeElement);
    const delta = event.key === "ArrowDown" ? 1 : -1;
    items[(index + delta + items.length) % items.length].focus();
    event.preventDefault();
  };
  dialog.onclick = event => {
    if (event.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) {
      dialog.close();
    }
  };
  document.addEventListener("keydown", event => {
    if (event.isComposing || event.defaultPrevented) return;
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      if (!dialog.open) open_search();
      else query.focus();
      return;
    }
    if (dialog.open || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey ||
        event.target.closest("input, select, textarea, summary, [contenteditable]")) return;
    const box = reader.getBoundingClientRect();
    if (box.top > innerHeight / 2 || box.bottom < innerHeight / 2) return;
    const delta = { j: 1, k: -1, ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!delta || (viewport.contains(event.target) && event.key.startsWith("Arrow"))) return;
    event.preventDefault();
    jump(active + delta);
  });

  // Here max_t == T. Match compute_param_offsets and compute_act_offsets in llm.k.
  const presets = {
    digits: [2, 32, 4, 10, 16, 14],
    text: [2, 32, 4, 64, 8, 256],
    nano: [4, 48, 4, 32, 16, 16],
    gpt2: [12, 768, 12, 1024, 1, 50257],
  };
  const controls = ["l", "c", "h", "t", "b", "v"].map(key => $("#sl-" + key));
  const preset_buttons = all("[data-preset]");

  function bytes(n) {
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    const index = Math.min(units.length - 1, Math.floor(Math.log2(n) / 10));
    return (n / 1024 ** index).toFixed(2) + " " + units[index];
  }

  function calculate() {
    // Each tick of H represents a valid divisor of C. This keeps keyboard steps reversible.
    const channels = Number(controls[1].value);
    const divisors = Array.from({ length: 32 }, (_, i) => i + 1).filter(h => channels % h === 0);
    const head = controls[2];
    head.max = divisors.length;
    head.value = divisors.reduce((best, h, i) =>
      Math.abs(h - selected_heads) < Math.abs(divisors[best] - selected_heads) ? i : best, 0) + 1;
    const values = controls.map(input => Number(input.value));
    values[2] = divisors[Number(head.value) - 1];
    head.setAttribute("aria-valuetext", values[2] + " 个头");
    controls.forEach((input, i) => {
      input.nextElementSibling.value = values[i].toLocaleString("en-US");
    });
    const [l, c, h, t, b, v] = values;
    $("#head-width").textContent = "每个头分到 " + (c / h) + " 个通道。头数只提供能整除 C 的值。";
    select_button(preset_buttons, preset_buttons.find(button =>
      presets[button.dataset.preset].every((x, i) => x === values[i])));

    const groups = [
      ["词与位置嵌入", (v + t) * c, "blue"],
      ["QKV 投影", l * 3 * (c * c + c), "violet"],
      ["注意力输出", l * (c * c + c), "teal"],
      ["前馈网络", l * (8 * c * c + 5 * c), "amber"],
      ["LayerNorm", (4 * l + 2) * c, "rose"],
    ];
    const params = groups.reduce((sum, group) => sum + group[1], 0);
    const attention = 2 * l * b * h * t * t;
    const activations = b * t * (2 * c + 2 * v + 3 + l * (18 * c + 4)) + attention;
    $("#calc-params").textContent = params.toLocaleString("en-US");
    $("#calc-total").textContent = bytes(16 * params + 8 * activations);
    $("#calc-pmem").textContent = bytes(16 * params);
    $("#calc-amem").textContent = bytes(8 * activations);
    $("#calc-attpct").textContent = (100 * attention / activations).toFixed(1) + "%";
    const bar = $("#param-bar");
    const legend = $("#param-legend");
    bar.replaceChildren();
    legend.replaceChildren();
    for (const [name, count, color] of groups) {
      const segment = document.createElement("span");
      const label = document.createElement("span");
      const percent = count * 100 / params;
      for (const el of [segment, label]) {
        el.style.setProperty("--segment", "var(--" + color + ")");
        el.title = name + " · " + count.toLocaleString("en-US") + " 个参数";
      }
      segment.style.width = percent + "%";
      label.textContent = name + " " + (percent < .1 ? "<0.1" : percent.toFixed(1)) + "%";
      bar.append(segment);
      legend.append(label);
    }
    return divisors;
  }
  let selected_heads = presets.digits[2];
  let head_choices = calculate();
  for (const input of controls) {
    input.oninput = () => {
      if (input === controls[2]) selected_heads = head_choices[Number(input.value) - 1];
      head_choices = calculate();
    };
  }
  for (const button of preset_buttons) {
    button.onclick = () => {
      const values = presets[button.dataset.preset];
      selected_heads = values[2];
      controls.forEach((input, i) => { if (i !== 2) input.value = values[i]; });
      head_choices = calculate();
    };
  }

  // Plot coordinates and accessible values both come from site/loss.csv.
  for (const chart of all(".chart")) {
    const graph = $("svg", chart);
    const dots = all("circle", graph);
    const slider = $("input", chart);
    const readout = $("output", chart);
    function show_point(index) {
      const point = dots[index];
      $(".current", graph)?.classList.remove("current");
      point.classList.add("current");
      slider.value = index;
      readout.value = point.dataset.step + " 步 · " + point.dataset.loss;
      slider.setAttribute("aria-valuetext", readout.value);
    }
    function inspect(event) {
      const bounds = graph.getBoundingClientRect();
      const x = (event.clientX - bounds.left) * graph.viewBox.baseVal.width / bounds.width;
      const distance = dot => Math.abs(dot.cx.baseVal.value - x);
      show_point(dots.reduce((best, dot, i) => distance(dot) < distance(dots[best]) ? i : best, 0));
    }
    graph.onpointermove = graph.onpointerdown = inspect;
    slider.oninput = () => show_point(Number(slider.value));
    show_point(dots.length - 1);
  }
})();

(function initKenseUnifiedMega() {
  var cluster = document.querySelector("[data-kense-nav-cluster]");
  var veil = document.querySelector("[data-kense-nav-veil]");
  if (!cluster || cluster.hasAttribute("data-nav-bound")) return;
  cluster.setAttribute("data-nav-bound", "");
  var openKey = null, timer = 0;
  function clearTimer() { if (timer) { clearTimeout(timer); timer = 0; } }
  function clearHl(scope) {
    if (!scope) return;
    scope.querySelectorAll("[data-mega-col]").forEach(function (col) {
      col.removeAttribute("data-has-highlight");
      var hl = col.querySelector(".kense-mega-highlight");
      if (hl) hl.style.opacity = "0";
    });
  }
  function moveHl(entry) {
    var col = entry.closest("[data-mega-col]");
    if (!col) return;
    var panel = col.closest(".kense-mega-panel");
    if (panel) panel.querySelectorAll("[data-mega-col]").forEach(function (o) {
      if (o !== col) { o.removeAttribute("data-has-highlight"); var h = o.querySelector(".kense-mega-highlight"); if (h) h.style.opacity = "0"; }
    });
    var hl = col.querySelector(".kense-mega-highlight");
    if (!hl) return;
    var cr = col.getBoundingClientRect(), er = entry.getBoundingClientRect();
    col.setAttribute("data-has-highlight", "");
    hl.style.width = er.width.toFixed(1) + "px";
    hl.style.height = er.height.toFixed(1) + "px";
    hl.style.transform = "translate3d(" + (er.left - cr.left).toFixed(1) + "px," + (er.top - cr.top).toFixed(1) + "px,0)";
    hl.style.opacity = "1";
  }
  function setMenu(next) {
    clearTimer();
    if (openKey === next) return;
    openKey = next;
    if (next) cluster.setAttribute("data-menu-active", ""); else cluster.removeAttribute("data-menu-active");
    cluster.querySelectorAll("[data-kense-menu-toggle]").forEach(function (b) {
      b.setAttribute("aria-expanded", b.getAttribute("data-kense-menu-toggle") === next ? "true" : "false");
    });
    cluster.querySelectorAll("[data-kense-mega]").forEach(function (p) {
      var on = p.getAttribute("data-kense-mega") === next;
      if (on) { p.setAttribute("data-open", ""); p.removeAttribute("inert"); p.setAttribute("aria-hidden", "false"); }
      else { p.removeAttribute("data-open"); p.setAttribute("inert", ""); p.setAttribute("aria-hidden", "true"); clearHl(p); }
    });
    if (veil) { if (next) veil.setAttribute("data-open", ""); else veil.removeAttribute("data-open"); }
  }
  cluster.addEventListener("pointerover", function (e) {
    if (e.pointerType === "touch") return;
    clearTimer();
    var btn = e.target.closest && e.target.closest("[data-kense-menu-toggle]");
    if (btn) { clearHl(cluster); if ((window.innerWidth || 1024) >= 760) setMenu(btn.getAttribute("data-kense-menu-toggle")); return; }
    if (e.target.closest && e.target.closest(".company-nav-link")) { setMenu(null); return; }
    var entry = e.target.closest && e.target.closest("[data-mega-entry]");
    if (entry) moveHl(entry); else clearHl(cluster);
  });
  cluster.addEventListener("pointerleave", function (e) {
    if (e.pointerType === "touch") return;
    clearHl(cluster);
    if (!openKey) return;
    clearTimer();
    timer = setTimeout(function () { setMenu(null); timer = 0; }, 175);
  });
  cluster.addEventListener("click", function (e) {
    var btn = e.target.closest && e.target.closest("[data-kense-menu-toggle]");
    if (btn) { e.preventDefault(); var k = btn.getAttribute("data-kense-menu-toggle"); setMenu(openKey === k ? null : k); return; }
    if (e.target.closest && e.target.closest(".kense-mega-panel a")) setMenu(null);
  });
  if (veil) veil.addEventListener("click", function () { setMenu(null); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape" && openKey) setMenu(null); });
})();
