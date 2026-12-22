// Browser lesson entry point. The same program also runs natively for parity tests.
// stdin: 10 token IDs, 10 targets (255 masks a position), one update step (0 = inspect),
// followed by zero, one (params) or three (params, m, v) little-endian f32 arrays.
import std;
import math;
import binary;
import os;
import rand;
import llm;

fn read_array(r: binary::Reader&, values: f32[:]) -> bool {
    for i in values.len {
        let x, ok = binary::read_f32le(r);
        if !ok || !is_finite(x) { return false; }
        values[i] = x;
    }
    return true;
}

fn write_array(out: u8[>..]&, values: const f32[:]) {
    for i in values.len {
        binary::write_f32le(out, values[i]);
    }
}

fn inspect_sample(request: const u8[:], out: u8[>..]&) -> bool {
    if request.len < 21 { return false; }
    let cfg = llm::Config { max_t: 10, vocab_size: 14, num_layers: 2, num_heads: 4, channels: 32 };
    var inputs:  i32[10] = [0; 10];
    var targets: i32[10] = [0; 10];
    var valid:   i64     = 0;
    for i in 10 {
        let tok = request[i];
        let label = request[10 + i];
        if tok >= 14 || (label >= 14 && label != 255) { return false; }
        inputs[i] = tok;
        targets[i] = if label == 255 { -1 } else { label };
        if label != 255 { valid += 1; }
    }
    let step = request[20] as i64;
    if step > 0 && valid == 0 { return false; }
    var model = llm::Model { .. };
    if !llm::model_init(model, cfg, 42) { return false; }
    let n = model.po.total;
    let payload = request[21..];
    if payload.len > 0 {
        if payload.len != 4 * n && payload.len != 12 * n { return false; }
        var r = binary::reader(payload);
        if !read_array(r, model.params[..]) { return false; }
        if payload.len == 12 * n {
            if !read_array(r, model.m[..]) || !read_array(r, model.v[..]) { return false; }
        }
    }

    // A trial step uses main.k's digit schedule on just this one example.
    if step > 0 {
        llm::model_zero_grad(model);
        let _ = llm::model_forward(model, inputs[..], targets[..], 1, 10);
        llm::model_backward(model, inputs[..], targets[..], 1, 10);
        let _ = llm::model_clip_grad_norm(model, 1.0);
        let lr = llm::cosine_lr(step, 40, 400, 0.008, 0.0008);
        llm::model_update_adamw(model, lr, 0.9, 0.999, 1e-8, 0.01, step);
    }

    llm::model_zero_grad(model);
    let loss = llm::model_forward(model, inputs[..], targets[..], 1, 10);
    llm::model_backward(model, inputs[..], targets[..], 1, 10);
    let norm = llm::model_clip_grad_norm(model, 0.0);
    // stdout: counts, loss and pre-clip norm, six buffers, then the generation trace.
    binary::write_u32le(out, n as u32);
    binary::write_u32le(out, model.ao.total as u32);
    binary::write_f64le(out, loss);
    binary::write_f64le(out, norm);
    write_array(out, model.params[..]);
    write_array(out, model.m[..]);
    write_array(out, model.v[..]);
    write_array(out, model.grads[..]);
    write_array(out, model.acts[..]);
    write_array(out, model.grads_acts[..]);

    // Generate with only the prompt. model_sample_next can resize the activation
    // buffers, so capture the teacher-forced trace before the first call.
    var rng = rand::from_seed(42);
    var prefix: i32[>..] = [];
    prefix.append(inputs[0..6]);
    // The task scores five predictions. One extra diagnostic step illustrates
    // how an 11-token prefix is cropped to the last ten positions.
    var generated: u8[6] = [0; 6];
    for i in generated.len {
        let token = llm::model_sample_next(model, prefix[..], rng, 0.0);
        let last = model.ao.logits + (model.seq_len - 1) * cfg.vocab_size;
        write_array(out, model.acts[last..last + cfg.vocab_size]);
        generated[i] = token as u8;
        prefix.push(token);
    }
    out.append(generated[..]);
    return true;
}

fn main() {
    var request: u8[>..] = [];
    var out:     u8[>..] = [];
    read_stdin(request);
    if inspect_sample(request[..], out) {
        write_stdout(out[..]);
    }
}
