// One shared, in-memory four-digit experiment. Each model run starts in K.
const math_lab = (() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const root = $("math");
  const topics = $("lab-topics");
  const controls = $("lab-controls");
  const output = $("lab-output");
  const digits = $("lab-input");
  const options = Array.from(topics.options, item => item.value);
  const ui = make_experiments(JSON.parse($("k-layout").textContent));
  const model = {
    task: "R", digits: "9608", mask: [true, true, true, true, true], step: 0,
    tokens: [], answer: [], targets: [], run: null, trace: null, initial: null, check: null,
  };
  const state = ui.defaults();
  const views = Array.from(root.querySelectorAll("[data-view]"), el => el.dataset);
  const mode_keys = { "sample-ckpt": "mode", "model-backward": "backward" };
  // Each part represents a micro-batch with a disjoint set of active labels.
  const splits = new Map();
  model.partition = cut => {
    if (!splits.has(cut)) {
      const first = request(model.trace.state);
      const second = first.slice();
      let seen = 0;
      model.targets.forEach((id, i) => {
        if (id >= 0) (seen++ < cut ? second : first)[10 + i] = 255;
      });
      splits.set(cut, [model.run(first).grads, model.run(second).grads]);
    }
    return splits.get(cut);
  };
  const decode = id => Uint8Array.from(atob($(id).textContent.trim()), c => c.charCodeAt(0));
  let topic = "att-fwd";
  let failed = false;

  function draw(sliding = false) {
    if (!sliding) {
      const anchor = current_view();
      for (const el of root.querySelectorAll(".lab-intro")) {
        el.hidden = (el.dataset.view || el.dataset.lesson) !== anchor;
      }
    }
    if (!model.trace) return;
    if (topic === "init" && !model.initial) model.initial = model.run(request(null));
    const rendered = ui.render(topic, model, state);
    // Keep the active pointer and keyboard focus during native range drags.
    if (sliding) {
      for (const field of controls.querySelectorAll("input[type=range]")) {
        const text = rendered.values[field.dataset.field];
        field.closest(".lab-slider").querySelector("output, input[type=number]").value = text;
        field.setAttribute("aria-valuetext", text);
      }
    } else if (controls.innerHTML !== rendered.controls) {
      const focus = controls.contains(document.activeElement) && document.activeElement.dataset.field;
      controls.innerHTML = rendered.controls;
      if (focus) controls.querySelector('[data-field="' + focus + '"]')?.focus({ preventScroll: true });
    }
    const focus = output.contains(document.activeElement) && document.activeElement.id;
    output.innerHTML = rendered.view;
    if (focus) $(focus)?.focus({ preventScroll: true });
  }

  function select(slug, scroll = false) {
    const view = views.find(v => v.view === slug);
    if (view) {
      slug = view.owner;
      state[mode_keys[slug]] = view.mode;
    } else if (slug === "sample-ckpt") state.mode = "sample";
    else if (slug === "model-backward") state.backward = "check";
    if (!options.includes(slug)) return;
    topic = slug;
    topics.value = slug;
    const index = topics.selectedIndex;
    $("lab-prev").disabled = index === 0;
    $("lab-next").disabled = index === options.length - 1;
    for (const el of root.querySelectorAll(".lab-proof")) el.hidden = el.dataset.lesson !== slug;
    for (const el of root.querySelectorAll("[data-open]")) el.setAttribute("aria-pressed", el.dataset.open === slug);
    $("lab-proof-title").textContent = topics.selectedOptions[0].textContent;
    draw();
    if (scroll) {
      history.replaceState(null, "", "#math-" + current_view());
      const destination = root.clientWidth <= 800 || innerHeight < 780 ? $("lab-lesson") : root;
      destination.scrollIntoView({ block: "start", behavior: "instant" });
    }
  }

  function current_view() {
    return views.find(v => v.owner === topic && v.mode === state[mode_keys[topic]])?.view || topic;
  }

  function follow_hash() {
    const hash = location.hash.slice(1);
    if (hash === "math-basics") {
      $("math-basics").open = true;
    } else if (hash.startsWith("math-")) {
      const slug = hash.slice(5);
      select(slug);
      if (slug === current_view() && root.clientWidth <= 800) {
        $("lab-lesson").scrollIntoView({ block: "start", behavior: "instant" });
      }
    }
  }

  function request(payload, step = 0) {
    const bytes = new Uint8Array(21 + (payload?.length || 0));
    bytes.set(model.tokens);
    bytes.set(model.targets, 10);
    bytes[20] = step;
    if (payload) bytes.set(payload, 21);
    return bytes;
  }

  function status(message = "") {
    const incomplete = digits.value.length !== 4;
    const masked = !model.mask.some(Boolean);
    $("lab-train").disabled = failed || !model.trace || incomplete || masked || model.step >= 100;
    $("lab-hint").hidden = false;
    $("lab-hint").textContent = message || (
      failed ? "浏览器未能运行 WebAssembly。仍可阅读公式推导与全部源码说明。" :
      incomplete ? "请输入四位数字。下方仍显示 " + model.digits + " 的结果。" :
      masked ? "所有标签均已忽略。请在「目标」实验中恢复至少一个监督位置，才能继续试训。" :
      model.step >= 100 ? "本轮已试训 100 步。重置后可以从所选权重重新开始。" : "");
    $("lab-hint").hidden = !$("lab-hint").textContent;
  }

  function refresh(action = "inspect", restored = null) {
    const nums = Array.from(model.digits, Number);
    const reverse = model.task === "R";
    model.answer = [...(reverse ? nums.slice().reverse() : nums.slice().sort((a,b) => a-b)), 13];
    model.tokens = [reverse ? 11 : 10, ...nums, 12, ...model.answer.slice(0, 4)];
    model.targets = [...Array(5).fill(-1), ...model.answer.map((x, i) => model.mask[i] ? x : -1)];
    model.valid = model.mask.filter(Boolean).length;
    splits.clear();
    model.check = null;
    $("lab-prefix").textContent = model.task;
    for (const el of root.querySelectorAll("[data-task]")) el.setAttribute("aria-pressed", el.dataset.task === model.task);
    $("lab-answer").textContent = model.answer.map(ui.symbol).join("");
    $("lab-masks").textContent = "监督位置 " + model.valid + " / 5";
    if (!model.run || failed) return;

    const reset = action === "reset" || !model.trace;
    const step = action === "train" ? model.step + 1 : 0;
    const initial = { trained: model.checkpoint.subarray(56), fresh: null, imported: model.imported }[$("lab-model").value];
    const last = model.trace;
    const payload = reset ? initial : last.state;
    model.trace = restored || model.run(request(payload, step));
    if (model.trace.a !== ui.sizes.acts || model.trace.n !== ui.sizes.params) throw new Error("Tensor layout mismatch");
    model.step = reset ? 0 : step || model.step;
    if (reset && !initial) model.initial = model.trace;
    model.previous = step ? last : null;
    $("lab-greedy").textContent = Array.from(model.trace.greedy, ui.symbol).join("");
    $("lab-context").textContent = model.task + model.digits + "=" + $("lab-greedy").textContent + " · " + model.step + " 步";
    $("lab-greedy").classList.toggle("mismatch", !model.trace.greedy.every((x, i) => x === model.answer[i]));
    $("lab-loss").textContent = ui.format(model.trace.loss, 6);
    $("lab-norm").textContent = ui.format(model.trace.norm, 5);
    $("lab-step").textContent = model.step + " 步";
    status();
    draw();
  }

  function check_gradient() {
    const index = ui.layout[state.param].start + state.index;
    const h = Math.fround(Number(state.epsilon));
    const scratch = model.trace.state.slice(0, 4 * model.trace.n);
    const params = new DataView(scratch.buffer);
    const old = model.trace.params[index];
    const loss_at = delta => {
      params.setFloat32(4 * index, old + delta, true);
      return model.run(request(scratch)).loss;
    };
    const plus = loss_at(h);
    const minus = loss_at(-h);
    const numeric = (plus - minus) / (2 * h);
    const exact = model.trace.grads[index];
    const tolerance = 0.0025 + 0.025 * Math.max(Math.abs(numeric), Math.abs(exact));
    model.check = { index, plus, minus, numeric, tolerance, error: Math.abs(numeric - exact) };
    draw();
  }

  function save_checkpoint() {
    const weights = model.trace.state.subarray(0, model.trace.n * 4);
    const blob = new Blob([model.checkpoint.subarray(0, 56), weights], { type: "application/octet-stream" });
    const link = document.createElement("a");
    link.download = "llm-digits-" + model.step + ".bin";
    link.href = URL.createObjectURL(blob);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  // This lesson uses fixed dimensions. Keep the active model until the entire
  // file and a fresh pass through the K program have both been checked.
  async function import_checkpoint(file) {
    const report = text => {
      const message = $("lab-file-status");
      if (message) message.textContent = text;
    };
    if (!file || file.size !== model.checkpoint.length) {
      return report("文件长度不符合四位数字模型的 105,016 字节。当前权重保持不变。");
    }
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      if (!bytes.subarray(0, 56).every((x, i) => x === model.checkpoint[i])) {
        return report("文件标识、版本或模型形状不匹配。当前权重保持不变。");
      }
      const weights = bytes.subarray(56);
      const loaded = model.run(request(weights));
      if (![loaded.loss, loaded.norm].every(Number.isFinite) ||
          ![loaded.acts, loaded.grads_acts, loaded.grads, loaded.generation].every(xs => xs.every(Number.isFinite))) {
        return report("模型产生了非有限数值。当前权重保持不变。");
      }
      const picker = $("lab-model");
      if (!model.imported) picker.add(new Option("已导入的权重", "imported"));
      model.imported = weights;
      picker.value = "imported";
      state.check_type = "ok";
      refresh("reset", loaded);
      report("已恢复 " + file.name + " 的 26,240 个权重。试训步数和两组动量已归零。");
    } catch {
      report("读取失败，请检查权重是否完整且均为有限数值。");
    }
  }

  function change_field(name, value, sliding = false) {
    state[name] = typeof state[name] === "number" ? Number(value) : value;
    if (name === mode_keys[topic]) {
      history.replaceState(null, "", "#math-" + current_view());
    }
    if (["param", "tensor", "projection", "node"].includes(name)) {
      if (name === "param" || name === "tensor") state.index = 0;
      if (name === "projection") state.channel = state.out = 0;
      if (name === "node") state.feature = 0;
    }
    if (["param", "index", "epsilon"].includes(name)) model.check = null;
    draw(sliding);
  }

  topics.onchange = () => select(topics.value, true);
  $("lab-prev").onclick = () => select(options[topics.selectedIndex - 1], true);
  $("lab-next").onclick = () => select(options[topics.selectedIndex + 1], true);
  $("lab-model").onchange = () => refresh("reset");
  $("lab-import").onchange = event => {
    const file = event.target.files[0];
    if (file) import_checkpoint(file);
    event.target.value = "";
  };
  $("lab-train").onclick = () => refresh("train");
  $("lab-reset").onclick = () => {
    digits.value = model.digits;
    model.mask.fill(true);
    refresh("reset");
  };
  $("lab-random").onclick = () => {
    digits.value = String(Math.floor(Math.random() * 10000)).padStart(4, "0");
    model.digits = digits.value;
    refresh();
  };
  digits.onfocus = () => digits.select();
  digits.oninput = () => {
    digits.value = digits.value.replace(/[^0-9]/g, "").slice(0, 4);
    if (digits.value.length < 4) return status();
    model.digits = digits.value;
    refresh();
  };
  controls.oninput = event => {
    const el = event.target;
    if (el.type === "range") change_field(el.dataset.field, el.value, true);
  };
  controls.onchange = event => {
    const el = event.target;
    if (el.matches("select")) change_field(el.dataset.field, el.value);
    if (el.id === "lab-precise") {
      const value = Number.isFinite(el.valueAsNumber) ? Math.round(el.valueAsNumber) : state.index;
      change_field("index", value);
      $("lab-precise").value = state.index;
    }
  };
  controls.onkeydown = event => {
    if (event.key === "Enter" && event.target.id === "lab-precise") event.target.blur();
  };
  root.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button || button.disabled) return;
    const data = button.dataset;
    if (data.task) {
      model.task = data.task;
      return refresh();
    }
    if (data.open) return select(data.open, true);
    if (data.toggle !== undefined) {
      const i = Number(data.toggle);
      model.mask[i] = !model.mask[i];
      return refresh();
    }
    if (data.action === "all") {
      model.mask.fill(!model.mask.every(Boolean));
      return refresh();
    }
    if (data.action === "check") return check_gradient();
    if (data.action === "download") return save_checkpoint();
    if (data.action === "import") return $("lab-import").click();
    if (data.query !== undefined) state.position = Number(data.query);
    if (data.choose) change_field(data.choose, data.value);
  });
  window.addEventListener("hashchange", follow_hash);
  select(topic);
  follow_hash();

  async function start() {
    try {
      model.checkpoint = decode("k-checkpoint");
      const program = await WebAssembly.compile(decode("k-wasm"));
      // WebKit can resolve compilation between ResizeObserver deliveries.
      // Grow the initially empty exercise panel before the next layout pass.
      await new Promise(requestAnimationFrame);
      model.run = make_engine(program);
      refresh("reset");
      root.dataset.ready = "true";
    } catch (error) {
      failed = true;
      root.dataset.ready = "false";
      status();
      console.error(error);
    }
  }
  start();
  return { select };
})();
