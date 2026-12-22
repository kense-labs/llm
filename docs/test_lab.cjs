// Cross-check all six arrays, not just the last generated token.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { spawnSync } = require("node:child_process");
const make_engine = require("./site/engine.js");

const run = make_engine(fs.readFileSync(__dirname + "/lab/engine.wasm"));
const weights = fs.readFileSync(__dirname + "/lab/digits.llmk").subarray(56);
const native = process.argv[2];
const reverse = [11,9,6,0,8,12,8,0,6,9, 255,255,255,255,255,8,0,6,9,13];
const sort = [10,3,9,0,3,12,0,3,3,9, 255,255,255,255,255,0,3,3,9,13];
const none = [...reverse.slice(0, 10), ...Array(10).fill(255)];
const partial = [...sort];
partial[16] = 255;
partial[19] = 255;

function check(input, step, state) {
  const request = Buffer.concat([Buffer.from([...input, step]), state]);
  const result = run(request);
  assert.equal(result.n, 26240);
  assert.equal(result.a, 14150);
  assert.ok(Number.isFinite(result.norm) && Number.isFinite(result.loss));
  if (native) {
    const {status, stdout, stderr} = spawnSync(native, [], {input: request});
    assert.equal(status, 0, String(stderr));
    assert.equal(stdout.length, result.state.buffer.byteLength);
    assert.equal(stdout.readUInt32LE(0), result.n);
    assert.equal(stdout.readUInt32LE(4), result.a);
    assert.deepEqual([...stdout.subarray(-6)], [...result.generated]);
    function close(value, target, label) {
      if (Math.abs(value - target) <= 2e-5 + 2e-4 * Math.abs(target)) return;
      assert.fail(label + " wasm=" + value + " native=" + target);
    }
    close(result.loss, stdout.readDoubleLE(8), "mean_loss");
    close(result.norm, stdout.readDoubleLE(16), "gradient norm");
    let offset = 24;
    for (const name of ["params", "m", "v", "grads", "acts", "grads_acts", "generation"]) {
      for (const value of result[name]) {
        close(value, stdout.readFloatLE(offset), name + " at byte " + offset);
        offset += 4;
      }
    }
  }
  console.log("op=%d step=%d loss=%s norm=%s generated=%s", input[0], step,
    result.loss.toFixed(7), result.norm.toFixed(6), result.greedy.join(","));
  return result;
}
const first = check(reverse, 0, weights);
assert.deepEqual([...first.greedy], [8,0,6,9,13]);
const second = check(sort, 0, weights);
assert.deepEqual([...second.greedy], [0,3,3,9,13]);
const empty = check(none, 0, weights);
assert.equal(empty.loss, 0);
assert.equal(empty.norm, 0);
assert.ok(empty.grads.every(value => value === 0));
const masked = check(partial, 0, weights);
assert.deepEqual(masked.greedy, second.greedy);
assert.notEqual(masked.loss, second.loss);
const updated = check(reverse, 1, first.state);
assert.notEqual(updated.loss, first.loss);
assert.ok(updated.m.some(value => value !== 0));
assert.ok(updated.v.some(value => value > 0));
check(reverse, 2, updated.state);
assert.throws(() => run(Uint8Array.from([...none, 1])), /Invalid lab.k output/);
const fresh = run(Uint8Array.from([...reverse, 0]));
assert.ok(fresh.loss > first.loss);
assert.deepEqual(fresh.params, run(Uint8Array.from([...sort, 0])).params);

// Exercise every topic with real K values and the exact layout embedded in Pages.
const html = fs.readFileSync(__dirname + "/index.html", "utf8");
const layout = JSON.parse(/<script id="k-layout"[^>]*>(.+?)<\/script>/.exec(html)[1]);
const ui = require("./site/experiments.js")(layout);
const lessons = Array.from(html.matchAll(/class="lab-intro" data-lesson="([^"]+)"/g), m => m[1]);
assert.equal(lessons.length, 19);
assert.equal(new Set(lessons).size, 19);
assert.equal(ui.sizes.acts, first.a);
assert.equal(ui.sizes.params, first.n);
assert.equal(Object.keys(ui.layout).length, 39);
const sample = {
  trace: first, initial: fresh, checkpoint: fs.readFileSync(__dirname + "/lab/digits.llmk"),
  valid: 5, step: 0, tokens: reverse.slice(0,10), targets: reverse.slice(10,20).map(x => x === 255 ? -1 : x),
  answer: reverse.slice(15,20),
};
function render(topic, values, trace = first) {
  const state = Object.assign(ui.defaults(), values);
  const { view, controls } = ui.render(topic, {...sample, trace}, state);
  assert.ok(view.length && controls.length, topic);
  assert.doesNotMatch(view + controls, /NaN|undefined|Infinity/, topic);
  return view;
}
for (const topic of lessons) {
  render(topic, {});
  render(topic, {layer:1, position:9, head:3, key:9, channel:31, lane:7}, fresh);
  render(topic, {layer:0, position:0, key:9, channel:0}, empty);
}
for (const [name, d] of Object.entries(layout)) {
  render("memory-layout", { tensor:name, index:d.count-1 });
  if (d.field === "params") {
    render("init", {group:name});
    render("adamw", {param:name, index:d.count-1});
  }
}
for (const projection of ["qkv","attproj","fch","fcproj","logits"]) {
  for (const dir of ["fwd","bwd"]) render("mm-" + dir, {projection, channel:127, out:127});
}
for (const norm of ["ln1","ln2","lnf"]) {
  for (const dir of ["fwd","bwd"]) render("ln-" + dir, {norm, layer:1, shift:2});
}
for (const check_type of ["ok","magic","size","truncate"]) render("sample-ckpt", {mode:"file",check_type});
for (const temperature of [0,.05,1,4]) render("sample-ckpt", {temperature,coin:.999});
assert.match(render("att-fwd", {position:0,key:0}), /100%/);
assert.match(render("att-fwd", {position:0,key:1}), /j > t/);
const at = i => first.acts[layout.att.start + i];
for (let head = 0; head < 8; head++) {
  for (let q = 0; q < 10; q++) {
    let sum = 0, gradient = 0;
    for (let j = 0; j < 10; j++) {
      const index = head*100 + q*10 + j;
      if (j > q) assert.equal(at(index), 0);
      sum += at(index);
      gradient += first.grads_acts[layout.preatt.start + index];
    }
    assert.ok(Math.abs(sum - 1) < 1e-6 && Math.abs(gradient) < 1e-6);
  }
}
console.log("19 experiments, 39 tensors and 80 attention rows passed");

for (let step = 0; step < first.generated.length; step++) {
  const logits = first.generation.subarray(step*14,(step+1)*14);
  assert.equal(logits.indexOf(Math.max(...logits)), first.generated[step]);
  render("sample-ckpt", {mode:"generation",prediction:step});
}
const cropped = [...reverse.slice(1,6), ...first.greedy, ...Array(10).fill(255), 0];
const cropped_trace = run(Buffer.concat([Buffer.from(cropped),weights]));
const last = layout.logits.start + 9*14;
assert.deepEqual(first.generation.subarray(5*14), cropped_trace.acts.subarray(last,last+14));

sample.partition = cut => [true, false].map(take_left => {
  const input = reverse.slice();
  for (let i = 0; i < 5; i++) if ((i < cut) !== take_left) input[15+i] = 255;
  return run(Buffer.concat([Buffer.from([...input,0]),weights])).grads;
});
render("model-backward", {backward:"path",node:"logits"});
render("model-backward", {backward:"batch",cut:1});
for (const cut of [1,2,3,4]) {
  const [left,right] = sample.partition(cut);
  first.grads.forEach((g,i) => {
    const combined = (cut*left[i]+(5-cut)*right[i])/5;
    assert.ok(Math.abs(g-combined)<1e-6);
  });
}
console.log("Six generation steps including window cropping and all four micro-batch splits passed");
