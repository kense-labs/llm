// The visualizations read typed views of the K buffers. The short calculations
// alongside them explain one cell at a time and can be checked against the trace.
function make_experiments(layout) {
  "use strict";
  const dims = { B: 1, T: 10, max_T: 10, V: 14, L: 2, nh: 4, C: 32, "3*C": 96, "4*C": 128 };
  const { T, V, C, L, nh: H } = dims;
  const D = C / H;
  const sizes = { params: 0, acts: 0 };
  for (const [name, desc] of Object.entries(layout)) {
    desc.name = name;
    desc.shape = desc.axes.map(a => dims[a]);
    desc.count = desc.shape.reduce((n, k) => n * k, 1);
    desc.start = sizes[desc.field];
    desc.layered = desc.axes[0] === "L";
    desc.gradient = desc.field === "params" ? "grads" : "grads_acts";
    sizes[desc.field] += desc.count;
  }
  const names = Object.keys(layout);
  const params = names.filter(name => layout[name].field === "params");
  const decayed = ["wte", "wpe", "qkvw", "attprojw", "fcw", "fcprojw"];
  const symbols = [..."0123456789SR=", "↵"];
  const symbol = id => symbols[id] ?? "·";
  const range = (n, fn = i => i) => Array.from({ length: n }, (_, i) => fn(i));
  const sum = xs => xs.reduce((total, x) => total + x, 0);
  const mean = xs => sum(xs) / xs.length;
  const dot = (xs, ys) => xs.reduce((v, x, i) => v + x * ys[i], 0);
  const variance = xs => {
    const m = mean(xs);
    return mean(Array.from(xs, x => (x - m) ** 2));
  };
  const format = (x, n = 5) => {
    if (!Number.isFinite(x)) return "—";
    if (x === 0) return "0";
    if (Math.abs(x) < 10 ** (1 - n) || Math.abs(x) >= 1e6) return x.toExponential(3);
    return String(Number(x.toFixed(n)));
  };
  const f = format;
  const percent = x => (x > 0 && x < 0.0001 ? "＜0.01" : Number((x * 100).toFixed(2))) + "%";
  const num = x => x.toLocaleString("en-US");
  const softmax = (xs, temperature) => {
    const max = Math.max(...xs);
    if (temperature <= 0) return range(xs.length, i => Number(i === xs.indexOf(max)));
    const exp = Array.from(xs, x => Math.exp((x - max) / temperature));
    const total = sum(exp);
    return exp.map(e => e / total);
  };
  const plot_title = (title, detail = "") =>
    `<div class="plot-title"><strong>${title}</strong><span>${detail}</span></div>`;
  const caption = text => `<p class="lab-caption">${text}</p>`;
  const formula = text => `<div class="calculation">${text}</div>`;
  const link = (line, label) => `<a class="reference" href="#L${line}">${label} ↗</a>`;
  const metric = (...pairs) => '<dl class="lab-numbers">' + pairs.map(([name, value]) =>
    `<div><dt>${name}</dt><dd>${typeof value === "number" ? f(value,6) : value}</dd></div>`).join("") + "</dl>";
  const action = (name, text) => `<button id="lab-action-${name}" class="lab-light" data-action="${name}">${text}</button>`;
  function choose(field, value, body, current, attrs = "") {
    return `<button data-choose="${field}" data-value="${value}" aria-pressed="${current}" ${attrs}>${body}</button>`;
  }

  // Small signed sparklines all include a zero baseline. The same channel can
  // be selected with a full-sized slider even on very narrow screens.
  function bars(label, data, index, field, max = 0) {
    const peak = max || Math.max(...Array.from(data, Math.abs)) || 1;
    const columns = Array.from(data, (value, i) => {
      const top = 50 - Math.max(0, value / peak * 48);
      const height = Math.max(0.6, Math.abs(value) / peak * 48);
      const style = `--y:${top}%;--height:${height}%;--tone:var(--${value < 0 ? "rose" : "teal"})`;
      const title = `${i} · ${f(value, 6)}`;
      if (!field) return `<span style="${style}" title="${title}"><i></i></span>`;
      return choose(field, i, "<i></i>", i === index,
        `tabindex="-1" aria-label="${label} ${title}" title="${title}" style="${style}"`);
    }).join("");
    const right = index === null ? "±" + f(peak, 4) : "[" + index + "]  " + f(data[index], 6);
    return plot_title(label, right) + `<div class="vector-bars">${columns}</div>`;
  }

  function distribution(probs, selected, field, expected = -1, cdf = null) {
    return '<div class="prob-plot">' + Array.from(probs, (p, id) => {
      const name = symbol(id);
      const body = `<code>${name}</code><span><i style="width:${100*p}%"></i></span><b>${percent(p)}</b>`;
      const value = cdf ? Math.min(1-Number.EPSILON, cdf[id]-p/2) : id;
      const locked = cdf && (p === 0 || value < (cdf[id-1] || 0) || value >= cdf[id]);
      return choose(field, value, body, id === selected,
        `class="${id === expected ? "target" : ""}" id="class-${id}" ${locked ? "disabled" : ""}`);
    }).join("") + "</div>";
  }

  function curve(fn, xmax, xmin, ymax, ymin, selected, tangent, description) {
    const px = x => 40 + (x - xmin) * 456 / (xmax - xmin);
    const py = y => 196 - (y - ymin) * 176 / (ymax - ymin);
    const path = range(201, i => {
      const x = xmin + (xmax - xmin) * i / 200;
      return (i ? "L" : "M") + px(x).toFixed(2) + " " + py(fn(x)).toFixed(2);
    }).join("");
    const line = (a,b,c,d,cls) => `<line x1="${px(a)}" y1="${py(b)}" x2="${px(c)}" y2="${py(d)}" class="${cls}"/>`;
    const guides = range(5, i => {
      const x = xmin + i * (xmax - xmin) / 4;
      const y = ymin + i * (ymax - ymin) / 4;
      return line(x,ymin,x,ymax,"grid") + line(xmin,y,xmax,y,"grid") +
        `<text x="${px(x)}" y="216" text-anchor="middle">${f(x,3)}</text>` +
        `<text x="34" y="${py(y)+4}" text-anchor="end">${f(y,4)}</text>`;
    }).join("");
    const val = fn(selected);
    let extra = line(selected, ymin, selected, val, "guide");
    if (tangent !== null) {
      const d = Math.min(1.3, (ymax-val)/Math.max(Math.abs(tangent),1e-6), (val-ymin)/Math.max(Math.abs(tangent),1e-6));
      const a = Math.max(xmin, selected-d);
      const b = Math.min(xmax, selected+d);
      extra += line(a,val+(a-selected)*tangent,b,val+(b-selected)*tangent,"tangent");
    }
    return `<svg class="lab-curve" viewBox="0 0 512 226" role="img" aria-label="${description}">${guides}
      ${line(xmin,0,xmax,0,"axis")}${line(0,ymin,0,ymax,"axis")}<path d="${path}"/>
      ${extra}<circle cx="${px(selected)}" cy="${py(val)}" r="5"/></svg>`;
  }

  const defaults = () => ({
    layer: 0, head: 0, position: 5, key: 3, channel: 3, lane: 0, word: 8, candidate: 8,
    tensor: "qkv", index: 0, param: "wte", norm: "ln1", shift: 0, projection: "qkv",
    out: 0, branch: "attproj", node: "ln1", feature: 0, point: -0.6, gelu_channel: 0,
    epsilon: "0.001", schedule: 40, temperature: 1, coin: .5, header: 0, mode: "sample",
    check_type: "ok", group: "attprojw", backward: "check", cut: 1, prediction: 0,
  });

  function render(topic, model, s) {
    const { trace, tokens, targets, answer, valid } = model;
    const { layer: l, position: t, key: j, head: h, lane: k } = s;
    const values = {};
    let controls = "";
    let view = "";
    // Layer slicing happens before row addressing, just like model_forward.
    function tensor(name, grad = false, layer = l, data = trace) {
      const d = layout[name];
      const array = data[grad ? d.gradient : d.field];
      const count = d.layered && layer !== null ? d.count / L : d.count;
      const offset = d.start + (d.layered && layer !== null ? layer * count : 0);
      return array.subarray(offset, offset + count);
    }
    function row(name, index = t, grad = false, layer = l) {
      const d = layout[name];
      const width = d.shape[d.shape.length-1];
      return tensor(name, grad, layer).subarray(index * width, (index+1) * width);
    }
    const residual_input = (grad = false) => l === 0 ? row("encoded", t, grad) : row("residual3", t, grad, l-1);
    function slider(field, label, min, max, step = 1, describe = x => String(x)) {
      s[field] = Math.min(max, Math.max(min, s[field]));
      const text = values[field] = describe(s[field]);
      const readout = field === "index" ?
        `<input id="lab-precise" type="number" aria-label="输入组内下标" min="0" max="${max}" step="1" value="${text}">` :
        `<output for="lab-${field}">${text}</output>`;
      controls += `<div class="lab-slider"><label for="lab-${field}">${label}</label>${readout}
        <input type="range" id="lab-${field}" data-field="${field}" min="${min}" max="${max}" step="${step}"
          value="${s[field]}" aria-label="${label}" aria-valuetext="${text}"></div>`;
    }
    function menu(field, label, items) {
      const options = items.map(item => {
        const [value, text] = Array.isArray(item) ? item : [item, item];
        return `<option value="${value}" ${String(value) === String(s[field]) ? "selected" : ""}>${text}</option>`;
      }).join("");
      controls += `<label class="lab-select"><span>${label}</span>
        <select id="lab-${field}" data-field="${field}">${options}</select></label>`;
    }
    const layer = () => menu("layer", "网络层 ℓ", [[0,"第 1 层 · ℓ = 0"], [1,"第 2 层 · ℓ = 1"]]);
    const pos = () => slider("position", "位置 t", 0, T - 1, 1, i => i + " · " + symbol(tokens[i]));
    const channel = (width = C) => slider("channel", "通道 i", 0, width-1);
    const head = () => menu("head", "注意力头 h", range(H, i => [i,"头 " + i + " · 通道 " + i*D + "–" + ((i+1)*D-1)]));
    const key = () => slider("key", "来源 j", 0, T-1, 1, i => i + " · " + symbol(tokens[i]));
    const tensors = keys => keys.map(name => [name, name + "  [" + layout[name].shape.join("×") + "]"]);
    const select_param = () => {
      menu("param", "参数组", tensors(params));
      slider("index", "组内下标", 0, layout[s.param].count-1);
      return layout[s.param].start + s.index;
    };
    const token_row = () => '<div class="lab-tokens">' + tokens.map((x,i) =>
      choose("position",i,`<small>${i}</small> <b>${symbol(x)}</b>`,i === t,
        `id="position-${i}" title="位置 ${i}，符号 ${symbol(x)}"`)).join("") + "</div>";
    if (topic === "model-backward") {
      menu("backward","核对方式",[["check","中心差分"],["path","梯度路径"],["batch","微批次合并"]]);
    }

    function gradient_check() {
      const index = select_param();
      menu("epsilon","扰动 h",["0.1","0.01","0.001","0.0001","0.00001","0.000001"]);
      const exact = trace.grads[index];
      const g = model.check;
      const near = layout[s.param];
      const left = Math.max(near.start, Math.min(index - 16,near.start + near.count - 32));
      const slice = trace.grads.subarray(left,left+32);
      let view = plot_title("整网中心差分", "params[" + index + "]") +
        bars("附近的 32 个梯度",slice,index-left,null) +
        metric(["当前参数",trace.params[index]],["解析梯度",f(exact,8)],["损失 ℒ",f(trace.loss,8)]);
      view += action("check", "运行两次前向并核对");
      if (g && g.index === index) {
        const pass = g.error <= g.tolerance;
        view += `<div id="lab-checked" role="status" class="${pass ? "teal" : "rose"}">${pass ? "误差在容差内" : "误差超出容差，试试其他 h"}</div>`;
        view += formula(`(${f(g.plus,10)} − ${f(g.minus,10)}) / (2 × ${s.epsilon})`);
        view += metric(["数值梯度",f(g.numeric,8)], ["绝对误差",f(g.error,8)], ["容差",f(g.tolerance,8)]);
      } else {
        view += caption("每次只改变一个 f32 标量，分别取 θ+h 和 θ−h。还原原始损失后再比较梯度。可切换参数组检查全部 16 类权重与偏置。");
      }
      return view;
    }

    switch (topic) {
      case "overview": {
        pos();
        controls += action("all", valid === 5 ? "忽略全部目标" : "恢复全部目标");
        view = plot_title("输入序列", "位置 t · 点击查看预测") + token_row();
        view += plot_title("本行的监督目标", "点击答案可切换监督") +
          '<div class="lab-tokens masks">' + targets.map((x,i) => {
            if (i < 5) return '<span>−1</span>';
            return `<button data-toggle="${i-5}" id="mask-${i}" aria-pressed="${x >= 0}"
              aria-label="监督位置 ${i}，正确符号 ${symbol(answer[i-5])}">${symbol(answer[i-5])}</button>`;
          }).join("") + "</div>";
        const probs = row("probs");
        const best = probs.indexOf(Math.max(...probs));
        view += metric(["读到", tokens.slice(0, t+1).map(symbol).join("")],
          ["最可能符号", symbol(best) + " · " + percent(probs[best])],
          ["目标", targets[t] < 0 ? "忽略" : symbol(targets[t])],
          ["单项损失", tensor("losses")[t]]);
        view += formula(valid ? `Σ ℓ / n = ${f(sum(tensor("losses")),6)} / ${valid} ≈ ${f(trace.loss,6)}` : "n = 0　→　ℒ = 0　　‖g‖ = 0");
        view += caption("训练时每行使用正确前缀。上方的自主生成只给前六个符号，随后把每次预测接回输入。关闭标签只会改变损失与梯度。");
        break;
      }
      case "memory-layout": {
        menu("tensor", "张量", tensors(names));
        const d = layout[s.tensor];
        slider("index", "组内下标", 0, d.count - 1);
        const index = d.start + s.index;
        const group = names.filter(n => layout[n].field === d.field);
        view = plot_title(d.title, d.field + "[" + index + "]") +
          '<div class="tensor-map">' + group.map(key => {
            const item = layout[key];
            return choose("tensor", key, `<code>${key}</code><small>${num(item.count)}</small>`, key === d.name,
              `id="tensor-${key}"`);
          }).join("") + "</div>";
        const cache = ["ln1_mean","ln1_rstd","ln2_mean","ln2_rstd","lnf_mean","lnf_rstd","probs","losses"].includes(s.tensor);
        const future = d.name === "preatt" && s.index % T > Math.floor(s.index / T) % T;
        view += formula(`${d.name} [${d.axes.join(", ")}] = [${d.shape.join(" × ")}]　·　[${d.start}, ${d.start+d.count})`);
        const pairs = [[d.field, future ? "未计算" : trace[d.field][index]], [d.gradient, cache ? "未写入" : trace[d.gradient][index]]];
        if (d.field === "params") pairs.push(["m", trace.m[index]], ["v", trace.v[index]]);
        view += metric(...pairs);
        view += caption(`从数组起点偏移 ${num(index * 4)} 字节。${cache ? "该处留有梯度空间，融合求导没有单独写入。" : ""}${future ? "这格在因果掩码的上三角，未计算前向分数。" : ""}六个数组共 ${num(16*trace.n + 8*trace.a)} 字节。 ${link(d.line,"查看字段")}`);
        break;
      }
      case "offsets": {
        layer(); head(); pos(); key();
        const d = layout.att;
        const index = d.start + ((l*H + h)*T + t)*T + j;
        const offsets = [l*H*T*T,0,h*T*T,t*T,j];
        const strides = [H*T*T,H*T*T,T*T,T,1];
        view = plot_title("att 的五维地址", "B = 1 · b = 0") +
          '<div class="stride-map">' + ["层 ℓ","样本 b","头 h","查询 t","来源 j"].map((label,i) =>
            `<div><span>${label}</span><code>${[l,0,h,t,j][i]} × ${strides[i]}</code><b>+${offsets[i]}</b></div>`).join("") + "</div>";
        view += formula(`${d.start} + ${offsets.join(" + ")} = ${index}`);
        view += metric(["acts 中的值", trace.acts[index]], ["字节偏移", num(4 * index)],
          ["参数 N", num(trace.n)], ["激活 A", num(trace.a)]);
        view += caption(`${j>t ? "这格位于上三角，保留了地址，注意力权重固定为 0。" : "这格存的是当前头在查询 t 读位置 j 的权重。"} 改变模型尺寸可在 <a class="reference" href="#explorer">参数与训练内存 ↗</a> 中继续。`);
        break;
      }
      case "init": {
        menu("group", "参数组", tensors(params));
        const first = tensor(s.group, false, null, model.initial);
        const current = tensor(s.group, false, null);
        const lo = Math.min(...first, ...current);
        const hi = Math.max(...first, ...current);
        const bins = 26;
        const width = (hi - lo || 1) / bins;
        const low = lo === hi ? lo - 0.5 : lo;
        function hist(xs) {
          const counts = Array(bins).fill(0);
          for (const x of xs) counts[Math.min(bins - 1, Math.floor((x - low) / width))]++;
          return counts;
        }
        const init = hist(first), now = hist(current);
        const high = Math.max(...init, ...now);
        const residual = ["attprojw","fcprojw"].includes(s.group);
        const sigma = decayed.includes(s.group) ? residual ? 0.02/Math.sqrt(2*L) : 0.02 : 0;
        const center = /^ln(1|2|f)w$/.test(s.group) ? 1 : 0;
        view = plot_title(s.group + " · " + num(first.length) + " 个参数", "最高 " + high + " 个 / 组") +
          '<div class="histogram" role="img" aria-label="随机初值和当前权重的频数直方图">' +
          range(bins,i => `<div title="${f(low+i*width)} 至 ${f(low+(i+1)*width)} · 初值 ${init[i]} / 当前 ${now[i]}">
            <i style="height:${100*init[i]/high}%"></i><i style="height:${100*now[i]/high}%"></i></div>`).join("") + "</div>" +
          `<div class="plot-axis"><span>${f(low,4)}</span><span>参数值</span><span>${f(low+bins*width,4)}</span></div>`;
        view += metric(["初值 μ",mean(first)],["初值 σ",Math.sqrt(variance(first))],
                       ["当前 μ",mean(current)],["当前 σ",Math.sqrt(variance(current))]);
        view += caption(`<b class="blue">蓝色为初始化</b>，<b class="teal">青色为当前模型</b>。初始理论均值 ${center}，标准差 ${f(sigma)}。${residual ? "这个矩阵的输出要加回主路。" : sigma === 0 ? "初始没有随机扰动。" : "这是普通权重的初始尺度。"}`);
        break;
      }
      case "encoder-fwd": {
        pos(); channel();
        const x = row("wte", tokens[t]), p = row("wpe"), out = row("encoded");
        const c = s.channel;
        const peak = Math.max(...[...x,...p,...out].map(Math.abs));
        view = token_row() + bars("词向量 wte[" + tokens[t] + "]",x,c,"channel",peak) +
          bars("位置向量 wpe[" + t + "]",p,c,"channel",peak) + bars("相加后 encoded",out,c,"channel",peak) +
          formula(`${f(x[c],6)} + ${f(p[c],6)} ≈ ${f(out[c],6)}`);
        break;
      }
      case "encoder-bwd": {
        menu("word", "符号 k", symbols.map((v,i) => [i,v + " · ID " + i]));
        channel();
        const c = s.channel;
        const embed = tokens.map((id,i) => id === s.word ? row("encoded",i,true)[c] : 0);
        const head_grad = tokens.map((_,i) => row("logits",i,true)[s.word]*row("lnf",i)[c]);
        const total = row("wte",s.word,true)[c];
        const positions = tokens.flatMap((x,i) => x === s.word ? [i] : []);
        view = plot_title("共享词表 wte[" + s.word + ", " + c + "]", "出现 " + positions.length + " 次") +
          token_row() + bars("查表路径 · 各位置贡献",embed,t,"position") +
          bars("分类路径 · 各位置贡献",head_grad,t,"position");
        view += metric(["查表合计",sum(embed)],["分类合计",sum(head_grad)],["K 实际梯度",total]);
        view += caption(`位置 ${t} 的查表贡献为 ${f(embed[t],6)}，分类贡献为 ${f(head_grad[t],6)}。${positions.length ? "匹配该符号的位置有 " + positions.join("、") + "。" : "这个符号没在输入里出现，只有分类路径提供梯度。"}`);
        break;
      }
      case "ln-fwd":
      case "ln-bwd": {
        const back = topic === "ln-bwd";
        menu("norm", "归一化", [["ln1","LN₁ · 注意力前"],["ln2","LN₂ · 前馈前"],["lnf","LNf · 输出前"]]);
        const name = s.norm;
        if (name !== "lnf") layer();
        pos(); channel();
        const c = s.channel;
        const x = name === "ln1" ? residual_input() : name === "ln2" ? row("residual2") : row("residual3",t,false,L-1);
        const gamma = tensor(name+"w"), beta = tensor(name+"b");
        const mu = tensor(name+"_mean")[t], inv = tensor(name+"_rstd")[t];
        const normalized = Array.from(x, v => (v-mu)*inv);
        if (!back) {
          slider("shift", "整行平移 Δ", -2, 2, 0.05);
          const shifted = Array.from(x, v => v + s.shift);
          const avg = mean(shifted), v = variance(shifted);
          const scaled = shifted.map(value => (value-avg) / Math.sqrt(v + 1e-5));
          const out = row(name);
          view = bars("输入 x + Δ",shifted,c,"channel") + bars("标准化 x̂",scaled,c,"channel");
          view += metric(["平移后 μ",avg],["方差 v",v],["缓存 s",inv],["原始 μ",mu]);
          view += formula(`γx̂ + β = ${f(gamma[c])} × (${f(scaled[c])}) + (${f(beta[c])}) ≈ ${f(out[c],6)}`);
          view += caption("平移只用于复算本行。均值同时移动相同距离，减掉均值后结果不变。右端为未平移时 K 的实际输出。");
        } else {
          const dy = row(name,t,true);
          const u = Array.from(dy, (g,i) => g * gamma[i]);
          const a = mean(u), b = dot(u,normalized)/C;
          const dx = u.map((v,i) => inv*(v-a-normalized[i]*b));
          const total = name === "ln1" ? residual_input(true) :
            name === "ln2" ? row("residual2",t,true) : row("residual3",t,true,L-1);
          const shortcut = name === "lnf" ? 0 : row(name === "ln1" ? "residual2" : "residual3", t, true)[c];
          view = bars("直接项 u = γ ⊙ dy",u,c,"channel") + bars("归一化分支 dx",dx,c,"channel");
          view += metric(["mean(u)",a],["mean(u·x̂)",b],["Σ dx",sum(dx)],["本行 dγᵢ",dy[c]*normalized[c]]);
          view += formula(`s × (${f(u[c],6)} − (${f(a,6)}) − (${f(normalized[c]*b,6)})) ≈ ${f(dx[c],6)}`);
          view += caption(`归一化分支 ${f(dx[c],6)} 加上捷径 ${f(shortcut,6)}，K 缓存的总输入梯度为 ${f(total[c],6)}。本行 dβᵢ 为 ${f(dy[c],6)}。`);
        }
        break;
      }
      case "mm-fwd":
      case "mm-bwd": {
        const proj = {
          qkv: ["ln1","qkvw","qkvb","Q、K、V"],
          attproj: ["atty","attprojw","attprojb","注意力输出"],
          fch: ["ln2","fcw","fcb","前馈升维"],
          fcproj: ["fch_gelu","fcprojw","fcprojb","前馈降维"],
          logits: ["lnf","wte",null,"词表投影"],
        };
        menu("projection", "线性投影", Object.entries(proj).map(([name,def]) => [name,def[3]]));
        const y = s.projection;
        if (y !== "logits") layer();
        const [x,w,b] = proj[y];
        const input = row(x), output = row(y);
        pos();
        slider("out", "输出 o", 0, output.length-1);
        channel(input.length);
        const c = s.channel, o = s.out;
        const weights = row(w,o);
        const bias = b ? tensor(b)[o] : 0;
        if (topic === "mm-fwd") {
          const products = Array.from(input,(value,i) => value*weights[i]);
          view = plot_title(x + " → " + y, input.length + " → " + output.length) +
            bars("逐通道乘积",products,c,"channel") +
            formula(`X[${t},${c}] × W[${o},${c}] = ${f(input[c])} × (${f(weights[c])}) ≈ ${f(products[c],6)}`) +
            metric(["累加至 i",sum(products.slice(0,c+1))], ["完整点积",sum(products)],["偏置",bias],["K 输出",output[o]]);
          view += caption(`${input.length} 次乘法得到一个输出。${b ? "累加器从 " + b + "[" + o + "] 开始。" : "输出头没有偏置，直接读 wte 的第 " + o + " 个词向量。"}`);
        } else {
          const parts = range(T,r => row(y,r,true)[o]*row(x,r)[c]);
          const input_parts = range(output.length,q => row(y,t,true)[q]*row(w,q)[c]);
          const db = sum(range(T,r => row(y,r,true)[o]));
          const tie = b ? 0 : sum(tokens.map((v,i) => v === o ? row("encoded",i,true)[c] : 0));
          view = bars("各位置对 dW 的贡献",parts,t,"position") + bars("各输出对 dX 的贡献",input_parts,o,"out");
          view += metric(["Σ dW 贡献",sum(parts)],["K 的 dW",row(w,o,true)[c]],["Σ dX 贡献",sum(input_parts)],["K 的 dX",row(x,t,true)[c]]);
          view += caption(b ? `db[${o}] 对所有位置求和为 ${f(db,6)}，参数缓存为 ${f(tensor(b,true)[o],6)}。` :
            `这里与嵌入共享权重，K 的 dW 还含查表路径贡献 ${f(tie,6)}。本层没有偏置。`);
        }
        break;
      }
      case "att-fwd":
      case "att-bwd": {
        const back = topic === "att-bwd";
        layer(); head(); pos(); key();
        slider("lane","头内通道 i",0,D-1);
        const base = h*T*T;
        const weights = tensor("att").subarray(base,base+T*T);
        const deriv = tensor("preatt",true).subarray(base,base+T*T);
        const max = back ? Math.max(...Array.from(deriv,Math.abs)) || 1 : 1;
        const grid = back ? deriv : weights;
        const cell = (q,source) => {
          const value = grid[q*T+source];
          const title = `t = ${q}，j = ${source}，` + (source > q ? "不可见" : back ? f(value,7) : percent(value));
          const tone = value < 0 ? "rose" : back ? "blue" : "teal";
          const alpha = source > q ? 0 : 6 + 94 * Math.abs(value) / max;
          return choose("key",source,"",t === q && source === j,`data-query="${q}" tabindex="-1" aria-label="${title}" title="${title}"
            class="heat-cell${source > q ? " future" : ""}" style="--intensity:${alpha}%;--tone:var(--${tone})"`);
        };
        const heat = '<span></span>' + tokens.map((x,i) => `<span class="${j === i ? "chosen" : ""}">${symbol(x)}</span>`).join("") +
          tokens.map((x,i) => `<span class="${t === i ? "chosen" : ""}">${symbol(x)}</span>` + range(T,q => cell(i,q)).join("")).join("");
        const offset = t*T + j;
        const a = weights[offset];
        const query = row("qkv").subarray(h*D,(h+1)*D);
        const keyvec = row("qkv",j).subarray(C+h*D,C+(h+1)*D);
        const val = row("qkv",j).subarray(2*C+h*D,2*C+(h+1)*D);
        const visible = j <= t;
        const label = back ? "打分梯度 ∂ℒ/∂s" : "注意力权重 A";
        view = plot_title(label, "第 " + (l+1) + " 层 · 头 " + h) +
          `<div class="heat-layout"><div><div class="heat-grid" role="group" aria-label="${label}，行是查询，列是来源">${heat}</div>
           <div class="heat-legend"><i></i>${back ? "负　　0　　正" : "0　　　　1"}<span>斜线为未来</span></div></div><div class="heat-readout">`;
        view += `<div class="heat-pair">${symbol(tokens[t])}<span>t = ${t}</span>← ${symbol(tokens[j])}<span>j = ${j}</span></div>`;
        if (!visible) {
          view += formula("j > t　→　a = 0");
          view += caption("这个位置还没出现。循环直接跳过点积，归一化分母也不含它，对本行贡献与梯度均为零。");
        } else if (back) {
          const dy = row("atty", t, true).subarray(h*D,(h+1)*D);
          const da = tensor("att",true).subarray(base+t*T,base+(t+1)*T);
          const common = dot(da,weights.subarray(t*T,(t+1)*T));
          view += metric(["上游 da",dot(dy,val)],["Σ a·da",common],["K 的 ds",grid[offset]],
            ["对 dVᵢ 的贡献",a*dy[k]]);
          view += formula(`${f(a)} × (${f(da[j])} − (${f(common)}))`);
          view += caption(`对 dQᵢ 贡献 ${f(grid[offset]*keyvec[k]/Math.sqrt(D),6)}，对 dKᵢ 贡献 ${f(grid[offset]*query[k]/Math.sqrt(D),6)}。`);
        } else {
          view += `<div class="heat-value">${percent(a)}</div>`;
          view += metric(["Q · K",dot(query,keyvec)],["除以 √8",tensor("preatt")[base+offset]],
                         ["Vᵢ",val[k]],["贡献 aVᵢ",a*val[k]]);
          view += caption(`第 ${k} 个通道加总全部可见位置，得到 ${f(row("atty")[h*D+k],6)}。`);
        }
        view += "</div></div>" + formula(back ? `Σⱼ ds[${t}, j] ≈ ${f(sum(grid.subarray(t*T,(t+1)*T)),8)}` :
          `Σⱼ A[${t}, j] ≈ ${f(sum(weights.subarray(t*T,(t+1)*T)),6)}　·　可见 ${t+1} / ${T} 个位置`);
        break;
      }
      case "gelu": {
        const a = Math.sqrt(2/Math.PI), b = 0.044715;
        const gate = x => Math.tanh(a * (x + b*x*x*x));
        const gelu = x => 0.5*x*(1+gate(x));
        layer(); pos();
        slider("gelu_channel", "前馈通道", 0, C*4-1);
        const real = row("fch")[s.gelu_channel];
        const bound = Math.max(4,Math.ceil(Math.abs(real)),Math.ceil(Math.abs(s.point)));
        slider("point", "取样点 x", -bound, bound, 0.01, x => f(x,4));
        const x = s.point;
        const z = gate(x);
        const slope = 0.5*(1+z) + 0.5*x*(1-z*z)*a*(1+3*b*x*x);
        const approx = (gelu(x+0.001)-gelu(x-0.001))/0.002;
        view = plot_title("GELU 与切线", "x = " + f(x,5)) +
          curve(gelu,bound,-bound,bound+0.25,-0.75,x,slope,"GELU 近似曲线与取样点处的切线");
        view += metric(["函数值",gelu(x)],["解析斜率",slope],["中心差分",approx],["绝对误差",Math.abs(slope-approx)]);
        view += caption(`K 缓存的 fch = ${f(real,6)}，fch_gelu = ${f(row("fch_gelu")[s.gelu_channel],6)}。`);
        view += choose("point", real,"用这个真实输入取样",x === real,'class="lab-light" id="lab-real-point"');
        break;
      }
      case "residual": {
        menu("branch", "残差分支", [["attproj","注意力分支"],["fcproj","前馈分支"]]);
        layer(); pos(); channel();
        const att = s.branch === "attproj";
        const c = s.channel;
        const x = att ? residual_input() : row("residual2");
        const dx = att ? residual_input(true) : row("residual2",t,true);
        const part = row(s.branch);
        const y = att ? "residual2" : "residual3";
        const dy = row(y,t,true);
        const branch_grad = row(s.branch,t,true);
        const route = (title, first, op, second, total) => plot_title(title) +
          `<div class="lab-route"><div>${first}</div><span>${op}</span><div>${second}</div><span>→</span><div>${total}</div></div>`;
        const term = (name,v) => `<small>${name}</small><code>${f(v,6)}</code>`;
        view = route("前向 · 两路相加",term("x",x[c]),"+",term("F(x)",part[c]),term("y",row(y)[c]));
        view += route("反向 · 回到 x 的两份贡献",term("捷径 dy",dy[c]),"+",term("子层 Jᵀdy",dx[c]-dy[c]),term("dx",dx[c]));
        view += bars("输入梯度 dx",dx,c,"channel");
        view += caption(`加法先将 ${f(dy[c],6)} 原样送入捷径和分支。K 在 ${s.branch} 处收到的梯度也是 ${f(branch_grad[c],6)}。上方子层贡献由 dx−dy 求出。`);
        break;
      }
      case "loss": {
        pos();
        menu("candidate", "候选符号", symbols.map((v,i) => [i,v + " · ID " + i]));
        const probs = row("probs");
        const target = targets[t];
        const id = s.candidate;
        view = plot_title("词表概率", target < 0 ? "本行不计损失" : "目标 " + symbol(target) + " · 青色标记") +
          distribution(probs,id,"candidate",target);
        view += metric([symbol(id)+" 的 logit",row("logits")[id]], ["该类梯度",row("logits",t,true)[id]],
          ["位置损失",tensor("losses")[t]], ["整段 PPL",valid ? Math.exp(trace.loss) : "未定义"]);
        view += formula(target < 0 ? "标签为 −1，损失与本行 dlogits 均为 0" :
          `dZ[${t},${id}] = (${f(probs[id],7)} − ${Number(id === target)}) / ${valid} ≈ ${f(row("logits",t,true)[id],7)}`);
        view += caption(target < 0 ? "跳过本行的监督后，输入仍可能从后面的注意力路径获得梯度。" :
          `正确符号的概率为 ${percent(probs[target])}，该项损失为 −ln(${f(probs[target],7)}) ≈ ${f(tensor("losses")[t],6)}。`);
        break;
      }
      case "model-forward":
      case "model-backward": {
        const back = topic === "model-backward";
        if (back && s.backward === "batch") {
          if (valid < 2) {
            view = caption("需要至少两个有效标签。请在目标实验中重新开启监督。") +
              '<a href="#math-overview" class="reference">选择监督位置 ↗</a>';
            break;
          }
          const index = select_param();
          const n = s.cut = Math.max(1, Math.min(s.cut,valid-1));
          menu("cut","分组大小",range(valid-1,i => [i+1,`${i+1} 个 + ${valid-i-1} 个`]));
          const [a,b] = model.partition(n);
          const simple = (a[index]+b[index])/2;
          const weighted = (n*a[index]+(valid-n)*b[index])/valid;
          const gradient = trace.grads[index];
          let count = 0;
          view = plot_title("同一输入，分两次反向", "params[" + index + "]") +
            '<div class="lab-tokens groups">' + targets.map(x => {
              const first = x >= 0 && count++ < n;
              return x < 0 ? '<span>·</span>' : `<span class="${first?"teal":"blue"}">${symbol(x)}<small>${first?"A":"B"}</small></span>`;
            }).join("") + "</div>";
          view += metric(["A 的平均梯度",a[index]],["B 的平均梯度",b[index]],["整批 K 梯度",gradient]);
          view += formula(`(${n} × gA + ${valid-n} × gB) / ${valid} ≈ ${f(weighted,8)}`);
          view += metric(["简单平均",simple],["简单平均误差",Math.abs(simple-gradient)],["加权误差",Math.abs(weighted-gradient)]);
          view += caption("两组分别只保留自己的目标，其余标签设为 −1。各自的平均梯度乘回有效数后，再除以总数。简单平均会给较小的一组过多权重。");
          break;
        }
        if (back && s.backward === "check") {
          view = gradient_check();
          break;
        }
        const path = ["encoded","ln1","qkv","atty","attproj","residual2","ln2","fch","fch_gelu","fcproj","residual3","lnf","logits"];
        const lines = back ? [1025,1001,992,983,978,937,956,951,942,937,937,891,883].reverse()
                           : [714,744,753,760,767,774,781,790,797,801,808,817,826,833];
        if (back) {
          path.reverse();
          if (s.node === "probs") s.node = "logits";
        } else path.push("probs");
        layer(); pos();
        menu("node","计算节点",path);
        const d = layout[s.node];
        const vector = row(s.node,t,back);
        slider("feature","分量",0,vector.length-1);
        const rms = Math.sqrt(dot(vector,vector)/vector.length);
        const details = d.layered ? "当前层" : s.node === "encoded" ? "进入第 1 层前" : "离开第 2 层后";
        view = plot_title(back ? "反向梯度路径" : "前向计算图",details) + '<div class="network-path">' +
          path.map((name,i) => choose("node", name, `<span>${i+1}</span>${name}`, s.node === name,
            `id="node-${name}"`)).join("") + "</div>";
        view += bars(back ? "∂ℒ / ∂" + d.name : d.title,vector,s.feature,"feature") + metric(["宽度",vector.length],["均方根",rms],
          ["最小值",Math.min(...vector)],["最大值",Math.max(...vector)]);
        view += caption(`完整形状 [${d.shape.join(", ")}]。${back ? "这里读取反传结束时的梯度，分支节点已合并所有路径。融合求导从 logits 开始。" : "图中只展开一个块，LN₁ 到 residual3 重复两次。"} ${link(lines[path.indexOf(s.node)],"查看调用")}`);
        break;
      }
      case "adamw": {
        const index = select_param();
        slider("schedule", "曲线上的步数", 0, 400);
        const lr = step => step <= 40 ? .008*step/40 :
          .0008 + .0036*(1+Math.cos(Math.PI*(step-40)/360));
        const step = model.step+1;
        const clip = trace.norm > 1 ? 1/trace.norm : 1;
        const g = Math.fround(trace.grads[index]*Math.fround(clip));
        const m = .9*trace.m[index]+(1-.9)*g;
        const v = .999*trace.v[index]+(1-.999)*g*g;
        const mhat = m/(1-.9**step), vhat = v/(1-.999**step);
        const p = trace.params[index], decay = decayed.includes(s.param) ? .01*p : 0;
        const update = lr(step)*(mhat/(Math.sqrt(vhat)+1e-8)+decay);
        const can_train = valid > 0 && step <= 100;
        view = plot_title("AdamW · 第 " + step + " 步预估", "η = " + f(lr(step),7));
        view += metric(["当前权重",f(p,8)],["裁剪系数",clip],["裁剪后 g",g],["λθ",decay],
          ["修正 m̂",mhat],["修正 v̂",vhat]);
        view += formula(can_train ? `θ′ = ${f(p,8)} − (${f(update,8)}) ≈ ${f(Math.fround(p-update),8)}` : "本轮暂停试训，请恢复监督或重置。");
        if (model.previous) {
          view += caption(`上一步 K 实际更新了 ${f(p-model.previous.params[index],8)}。`);
        }
        view += plot_title("预热与余弦退火", "s = " + s.schedule + " · η = " + f(lr(s.schedule),7));
        view += curve(lr,400,0,.008,0,s.schedule,null,"前 40 步线性预热，之后余弦下降至 0.0008");
        view += caption("拖动曲线步数只查看学习率，试训仍按上方本地步数推进。");
        break;
      }
      case "sample-ckpt": {
        menu("mode","实验", [["sample","温度与累计概率"],["generation","逐步生成"],["file","检查点文件"]]);
        if (s.mode === "sample") {
          pos();
          slider("temperature", "温度 τ", 0, 4, .05);
          slider("coin", "均匀随机数 u", 0, 1-Number.EPSILON, .001, x => f(x,8));
          const probs = softmax(row("logits"),s.temperature);
          let end = 0;
          const cdf = probs.map(p => (end += p));
          const id = cdf.findIndex(x => x > s.coin);
          const a = cdf[id-1] || 0;
          view = plot_title("给定前缀 " + tokens.slice(0,t+1).map(symbol).join(""), "采到 " + symbol(id)) +
            distribution(probs,id,"coin",-1,cdf);
          view += `<div class="cdf-track">${probs.map((p,i) =>
            `<i style="width:${100*p}%" class="${i === id ? "hit" : ""}"></i>`).join("")}<b style="left:${s.coin*100}%"></b></div>`;
          view += '<div class="plot-axis"><span>0</span><span>累计概率</span><span>1</span></div>';
          const tiny = f(s.coin,8) === f(cdf[id],8);
          view += formula(s.temperature === 0 ? `argmax(z) → ${symbol(id)}　·　不使用 u` :
            tiny ? `命中宽度为 ${f(probs[id],8)} 的区间　→　${symbol(id)}` :
            `${f(a,8)} ≤ ${f(s.coin,8)} < ${f(cdf[id],8)}　→　${symbol(id)}`);
          view += caption("这里用所选位置之前及当前的正确前缀，按 K 的采样公式复算。点候选可将 u 移到它的区间。顶部的自主生成始终使用贪婪解码。");
          view += '<div class="lab-extra"><a href="#math-generation" class="reference">逐步生成 ↗</a><a href="#math-checkpoint" class="reference">下载或恢复检查点 ↗</a></div>';
        } else if (s.mode === "generation") {
          slider("prediction","生成步",0,5,1,i => i === 5 ? "窗口截断" : "第 " + (i+1) + " 步");
          const i = s.prediction;
          const prefix = [...tokens.slice(0,6), ...trace.generated.slice(0,i)];
          const window = prefix.slice(-T);
          const predicted = trace.generated[i];
          const scores = step => softmax(trace.generation.subarray(step*V,(step+1)*V),1);
          const p = scores(i);
          view = plot_title("只给提示词，逐步接回预测", "温度 0 · 贪婪选择") +
            '<div class="gen-steps">' + range(6,u =>
              choose("prediction",u,`<small>${u===5?"额外":u+1}</small><b>${symbol(trace.generated[u])}</b>`,i===u,
                `id="generated-${u}"`)).join("") + "</div>";
          view += plot_title("本步读入的上下文",window.length + " / " + T) +
            `<div class="gen-prefix">${i===5?"<del>"+symbol(prefix[0])+"</del>":""}${window.map(symbol).join("")} <span>→ ${symbol(predicted)}</span></div>`;
          view += bars("最后一个位置的 14 个 logits",trace.generation.subarray(i*V,(i+1)*V),predicted,null);
          view += metric(["所选符号概率",percent(p[predicted])],
            ["正确目标",i<5?symbol(answer[i]):"无"],
            ["正确前缀下的目标概率",i<5?percent(row("probs",5+i)[answer[i]]):"—"],
            ["生成前缀下的目标概率",i<5?percent(p[answer[i]]):"—"]);
          view += caption(i===5 ? "前五次已完成任务。此处额外调用一次采样函数，演示 11 个符号如何裁成最近 10 个。划线的符号已移出窗口，余下位置从 0 重新编号。" :
            "两种概率都按未调温的 Softmax 计算。前缀完全相同时，概率应一致。换到随机初始化，观察前一步出错后概率怎样分开。");
          view += link(1106,"查看采样循环中的单步预测");
        } else {
          const fields = [["魔数",0,4],["版本",4,4],["最大长度 M",8,8],["词表 V",16,8],
            ["层数 L",24,8],["头数 H",32,8],["通道 C",40,8],["参数数 N",48,8]];
          menu("header","头部字段",fields.map(([title],i) => [i,title]));
          menu("check_type","模拟读取", [["ok","完整文件"],["magic","改动魔数"],["truncate","截断一个字节"],["size","改动参数数目"]]);
          const header = model.checkpoint.slice(0,56);
          if (s.check_type === "magic") header[0] = 0;
          if (s.check_type === "size") header[48] += 1;
          const data = new DataView(header.buffer);
          const [label, start, length] = fields[s.header];
          const val = length === 4 ? data.getUint32(start,true) : Number(data.getBigInt64(start,true));
          const bytes = 56+4*trace.n-(s.check_type === "truncate" ? 1 : 0);
          const bad_magic = data.getUint32(0,true) !== 0x4b4d4c4c;
          const bad_size = (bytes-56)/4 !== Number(data.getBigInt64(48,true));
          view = plot_title("LLMK v1 · 小端序", "头部 56 字节") + '<div class="header-map">' +
            Array.from(header,(val,i) => {
              const field = fields.findIndex(([,p,n]) => i >= p && i < p+n);
              return choose("header",field,val.toString(16).padStart(2,"0").toUpperCase(),field === s.header,
                `tabindex="-1" aria-label="第 ${i} 字节，${fields[field][0]}"`);
            }).join("") + "</div>";
          view += formula(`${label} [${start}, ${start+length}) = ${val}${s.header === 0 && !bad_magic ? " · LLMK" : ""}`);
          view += metric(["文件长度",num(bytes) + " B"],["负载",num(bytes-56) + " B"]);
          view += caption(bad_magic ? "L1175 拒绝读取，文件标识不匹配。" : bad_size ? "L1195 拒绝读取，参数计数与负载长度不符。" :
            "文件头与权重总数吻合。这里只模拟读取检查，下载文件始终包含原始文件头和当前模型的完整权重。");
          view += '<div class="lab-actions">' + action("download","下载当前模型") + action("import","从文件恢复") + '</div>';
          view += '<p class="lab-caption" id="lab-file-status" role="status">仅接受同一配置的四位数字检查点。文件只在本机读取，恢复时重新计步并清空动量。</p>';
        }
        break;
      }
      default: throw new Error("Unknown experiment " + topic);
    }
    return { controls, values, view };
  }

  return { render, layout, sizes, defaults, format, symbol };
}

if (typeof module === "object" && module.exports) module.exports = make_experiments;
