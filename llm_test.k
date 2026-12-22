// `llm.k` 自动化单元测试与中心有限差分数值梯度检验套件。

import std;
import math;
import os;
import llm;

fn abs_f64(x: f64) -> f64 {
    return if x >= 0.0 { x } else { -x };
}

fn check_grad_slice(
    model:    llm::Model&,
    an_grads: const f32[:],
    inputs:   const i32[:],
    targets:  const i32[:],
    b:        i64, t: i64,
    start:    i64, len: i64,
    label:    const u8[:],
) {
    let eps:  f32 = 1e-3;
    let step: i64 = if len > 6 { len / 6 } else { 1 };
    var idx = start;
    let end = start + len;
    var checked: i64 = 0;

    while idx < end && checked < 6 {
        let orig = model.params[idx];
        model.params[idx] = orig + eps;
        let lp = llm::model_forward(model, inputs, targets, b, t);
        model.params[idx] = orig - eps;
        let lm = llm::model_forward(model, inputs, targets, b, t);
        model.params[idx] = orig;

        let num = (lp - lm) / (2.0 * eps);
        let an = an_grads[idx] as f64;
        let diff = abs_f64(an - num);
        let scale = max(abs_f64(an), abs_f64(num));
        let tol = 2.5e-3 + 2.5e-2 * scale;
        if diff > tol {
            print(str("GRAD MISMATCH in ", label, " idx=", idx, " an=", an, " num=", num, " diff=", diff));
            assert(false);
        }
        idx += step;
        checked += 1;
    }
}

fn test_config_and_layout() {
    let bad = llm::Config { max_t: 8, vocab_size: 16, num_layers: 2, num_heads: 3, channels: 8 };
    var m = llm::Model { .. };
    assert(!llm::model_init(m, bad, 42));

    let cfg = llm::Config { max_t: 16, vocab_size: 32, num_layers: 2, num_heads: 4, channels: 16 };
    assert(llm::model_init(m, cfg, 42));
    assert(m.params.len == m.po.total);
    assert(m.grads.len == m.po.total);
    // 核对 2 层 4 头模型的精确参数总量：
    // wte(512) + wpe(256) + 2*(ln1:32 + qkv:768+48 + attproj:256+16 + ln2:32 + fc:1024+64 + fcproj:1024+16) + lnf:32
    assert(m.po.total == 512 + 256 + 2 * (32 + 816 + 272 + 32 + 1088 + 1040) + 32);
}

fn test_finite_difference_all_tensors() {
    // 2 层 2 头测试模型：C=8, V=11, B=2, T=5（包含一个 -1 忽略标签，顺带验证 prompt 掩码）
    let cfg = llm::Config { max_t: 8, vocab_size: 11, num_layers: 2, num_heads: 2, channels: 8 };
    var m = llm::Model { .. };
    assert(llm::model_init(m, cfg, 1337));

    // 将 LayerNorm 权重与偏置微调离 1/0，确保反传中所有缩放项均非平凡。
    for i in m.po.ln1w..m.po.qkvw { m.params[i] += 0.13; }
    for i in m.po.ln2w..m.po.fcw { m.params[i] -= 0.09; }
    for i in m.po.lnfw..m.po.total { m.params[i] += 0.07; }

    let b:       i64     = 2;
    let t:       i64     = 5;
    let inputs:  i32[10] = [1, 4, 2, 7, 3, 0, 5, 9, 2, 6];
    let targets: i32[10] = [4, 2, 7, -1, 8, 5, 9, 2, 6, 1];

    llm::model_zero_grad(m);
    let loss = llm::model_forward(m, inputs[..], targets[..], b, t);
    assert(is_finite(loss) && loss > 0.5 && loss < 10.0);
    llm::model_backward(m, inputs[..], targets[..], b, t);

    var an_grads: f32[>..] = [];
    an_grads.append(m.grads[..]);

    let po = m.po;
    let c = cfg.channels;
    let l = cfg.num_layers;
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.wte, cfg.vocab_size * c, "wte");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.wpe, t * c, "wpe");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.ln1w, l * c, "ln1w");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.ln1b, l * c, "ln1b");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.qkvw, l * 3 * c * c, "qkvw");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.qkvb, l * 3 * c, "qkvb");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.attprojw, l * c * c, "attprojw");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.attprojb, l * c, "attprojb");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.ln2w, l * c, "ln2w");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.ln2b, l * c, "ln2b");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.fcw, l * 4 * c * c, "fcw");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.fcb, l * 4 * c, "fcb");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.fcprojw, l * c * 4 * c, "fcprojw");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.fcprojb, l * c, "fcprojb");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.lnfw, c, "lnfw");
    check_grad_slice(m, an_grads[..], inputs[..], targets[..], b, t, po.lnfb, c, "lnfb");
}

fn test_causal_mask_invariance() {
    let cfg = llm::Config { max_t: 8, vocab_size: 16, num_layers: 2, num_heads: 2, channels: 16 };
    var m = llm::Model { .. };
    assert(llm::model_init(m, cfg, 7));

    let empty: i32[0] = [];
    let seq_a: i32[6] = [1, 2, 3, 4, 5, 6];
    let seq_b: i32[6] = [1, 2, 3, 4, 15, 14]; // 仅在位置 4..5 分叉

    let _ = llm::model_forward(m, seq_a[..], empty[..], 1, 6);
    var logits_a: f32[>..] = [];
    logits_a.append(m.acts[m.ao.logits..m.ao.logits + 6 * cfg.vocab_size]);

    let _ = llm::model_forward(m, seq_b[..], empty[..], 1, 6);
    let base = m.ao.logits;
    // 位置 0..3 的 logits 必须逐位完全相等（因果掩码不泄露未来信息）
    for i in 4 * cfg.vocab_size {
        assert(logits_a[i] == m.acts[base + i]);
    }
    // 位置 4 必须产生明显差异
    var max_diff: f64 = 0.0;
    for i in (4 * cfg.vocab_size)..(5 * cfg.vocab_size) {
        let d = abs_f64((logits_a[i] as f64) - m.acts[base + i]);
        if d > max_diff { max_diff = d; }
    }
    assert(max_diff > 1e-4);
}

fn test_grad_accumulation_matches_full_batch() {
    let cfg = llm::Config { max_t: 8, vocab_size: 12, num_layers: 1, num_heads: 2, channels: 8 };
    var m = llm::Model { .. };
    assert(llm::model_init(m, cfg, 99));

    let inp: i32[8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let tgt: i32[8] = [2, 3, 4, 5, 6, 7, 8, 9];

    llm::model_zero_grad(m);
    let full_loss = llm::model_forward(m, inp[..], tgt[..], 2, 4);
    llm::model_backward(m, inp[..], tgt[..], 2, 4);
    var full_g: f32[>..] = [];
    full_g.append(m.grads[..]);

    llm::model_zero_grad(m);
    let l0 = llm::model_forward(m, inp[0..4], tgt[0..4], 1, 4);
    llm::model_backward(m, inp[0..4], tgt[0..4], 1, 4);
    let l1 = llm::model_forward(m, inp[4..8], tgt[4..8], 1, 4);
    llm::model_backward(m, inp[4..8], tgt[4..8], 1, 4);
    llm::scale_grads(m, 0.5);

    assert(abs_f64(full_loss - 0.5 * (l0 + l1)) < 1e-5);
    for i in full_g.len {
        let d = abs_f64((full_g[i] as f64) - m.grads[i]);
        assert(d < 1e-5);
    }
}

fn test_overfit_and_checkpoint_roundtrip() {
    let cfg = llm::Config { max_t: 16, vocab_size: 16, num_layers: 2, num_heads: 2, channels: 16 };
    var m = llm::Model { .. };
    assert(llm::model_init(m, cfg, 2026));

    let inp: i32[12] = [1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1];
    let tgt: i32[12] = [2, 3, 4, 5, 6, 7, 5, 4, 3, 2, 1, 0];

    let init_loss = llm::model_forward(m, inp[..], tgt[..], 2, 6);
    var last_loss = init_loss;
    for step in 1..121 {
        llm::model_zero_grad(m);
        last_loss = llm::model_forward(m, inp[..], tgt[..], 2, 6);
        llm::model_backward(m, inp[..], tgt[..], 2, 6);
        let _ = llm::model_clip_grad_norm(m, 1.0);
        let lr = llm::cosine_lr(step, 10, 120, 2e-2, 2e-3);
        llm::model_update_adamw(m, lr, 0.9, 0.999, 1e-8, 0.01, step);
    }
    assert(last_loss < 0.02);
    assert(last_loss < init_loss * 0.02);

    // Checkpoint 持久化往返后，重载模型的 logits 必须逐位完全一致
    let ckpt_path = "/tmp/llmk_test_roundtrip.bin";
    assert(llm::model_save(m, ckpt_path));
    var loaded = llm::Model { .. };
    assert(llm::model_load(loaded, ckpt_path));
    let _ = os::delete_file(ckpt_path);

    let reloaded_loss = llm::model_forward(loaded, inp[..], tgt[..], 2, 6);
    let _ = llm::model_forward(m, inp[..], tgt[..], 2, 6);
    assert(reloaded_loss == m.mean_loss);
    for i in 12 * cfg.vocab_size {
        assert(loaded.acts[loaded.ao.logits + i] == m.acts[m.ao.logits + i]);
    }
}

// 只计算偏移，不为 124M 参数的预设分配数 GB 内存。
fn check_layout(
    cfg: const llm::Config&, batch: i64, params: i64, activations: i64,
) {
    assert(llm::config_valid(cfg));
    let po = llm::compute_param_offsets(cfg);
    let ao = llm::compute_act_offsets(cfg, batch, cfg.max_t);
    assert(po.total == params);
    assert(ao.total == activations);
    assert(ao.att - ao.preatt == cfg.num_layers * batch * cfg.num_heads * cfg.max_t * cfg.max_t);
}

fn test_walkthrough_presets() {
    let digits = llm::Config { max_t: 10, vocab_size: 14, num_layers: 2, num_heads: 4, channels: 32 };
    let text = llm::Config { max_t: 64, vocab_size: 256, num_layers: 2, num_heads: 4, channels: 32 };
    let nano = llm::Config { max_t: 32, vocab_size: 16, num_layers: 4, num_heads: 4, channels: 48 };
    let gpt_two = llm::Config { max_t: 1024, vocab_size: 50257, num_layers: 12, num_heads: 12, channels: 768 };
    check_layout(digits, 16, 26240, 226400);
    check_layout(text, 8, 35712, 1414656);
    check_layout(nano, 16, 115488, 2369024);
    check_layout(gpt_two, 1, 124439808, 576410624);
}

fn test_masked_batch_keeps_accumulated_gradients() {
    let cfg = llm::Config { max_t: 3, vocab_size: 8, num_layers: 1, num_heads: 2, channels: 4 };
    var model = llm::Model { .. };
    assert(llm::model_init(model, cfg, 7));
    let inputs: i32[3] = [1, 2, 3];
    let labels: i32[3] = [2, 3, 4];
    let masked: i32[3] = [-1, -1, -1];

    let _ = llm::model_forward(model, inputs[..], labels[..], 1, 3);
    llm::model_backward(model, inputs[..], labels[..], 1, 3);
    var previous: f32[>..] = [];
    previous.append(model.grads[..]);

    assert(llm::model_forward(model, inputs[..], masked[..], 1, 3) == 0.0);
    llm::model_backward(model, inputs[..], masked[..], 1, 3);
    for i in model.grads_acts.len { assert(model.grads_acts[i] == 0.0); }
    for i in previous.len { assert(model.grads[i] == previous[i]); }
}

fn test_clip_gradients_and_reinitialize() {
    let cfg = llm::Config { max_t: 4, vocab_size: 8, num_layers: 1, num_heads: 2, channels: 4 };
    var model = llm::Model { .. };
    assert(llm::model_init(model, cfg, 9));
    let initial = model.params[0];
    model.grads[0] = 3.0;
    model.grads[1] = 4.0;
    assert(llm::model_clip_grad_norm(model, 2.5) == 5.0);
    assert(model.grads[0] == 1.5 && model.grads[1] == 2.0);
    llm::model_update_adamw(model, 0.01, 0.9, 0.999, 1e-8, 0.01, 1);
    assert(model.params[0] != initial);
    assert(llm::model_init(model, cfg, 9));
    assert(model.params[0] == initial);
    for i in model.po.total {
        assert(model.grads[i] == 0.0 && model.m[i] == 0.0 && model.v[i] == 0.0);
    }
}

fn test_truncated_checkpoint_preserves_model() {
    let path = "llmk_test_truncated.bin";
    let cfg = llm::Config { max_t: 4, vocab_size: 8, num_layers: 1, num_heads: 2, channels: 4 };
    var model = llm::Model { .. };
    assert(llm::model_init(model, cfg, 7));
    assert(llm::model_save(model, path));
    var raw: u8[>..] = [];
    assert(os::read_file(path, raw));
    assert(os::write_file_atomic(path, raw[..raw.len - 1]));
    model.params[0] = 42.0;
    assert(!llm::model_load(model, path));
    assert(model.params[0] == 42.0);
    let _ = os::delete_file(path);
}
