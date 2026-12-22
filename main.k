// `llm.k` 命令行入口 — 纯 K 语言 GPT-2 预训练与采样工具。
//
// 支持三种运行模式：
//   demo-digits  在 LoomNano 风格数字任务上从零训练（S=升序排序，R=反转）
//   train        在任意文本文件（或内置莎士比亚片段）上进行字节级 GPT-2 预训练
//   sample       加载已保存的二进制 Checkpoint 进行自回归生成

import std;
import cli;
import fmt;
import os;
import rand;
import time;
import llm;

// 紧凑数字词表（14 个 token）：'0'..'9' -> 0..9, 'S' -> 10, 'R' -> 11, '=' -> 12, '\n' -> 13
const DIGIT_VOCAB: i64 = 14;
const TOK_SORT:    i32 = 10;
const TOK_REV:     i32 = 11;
const TOK_EQ:      i32 = 12;
const TOK_EOS:     i32 = 13;

fn digit_tok_char(tok: i32) -> u8 {
    if tok >= 0 && tok <= 9 { return ('0' + tok) as! u8; }
    if tok == TOK_SORT { return 'S'; }
    if tok == TOK_REV { return 'R'; }
    if tok == TOK_EQ { return '='; }
    return '\n';
}

fn fill_digit_example(
    inp:     i32[:], tgt: i32[:],
    row_off: i64, n_digits: i64,
    is_sort: bool,
    rng:     rand::Rng&,
) {
    // 一行的前半段是提示词，后半段直接作为答案的工作区。
    // 例子 R9608=8069 只监督等号之后的四个数字和结束符。
    let start = row_off + 1;
    let answer = start + n_digits + 1;
    inp[row_off] = if is_sort { TOK_SORT } else { TOK_REV };
    inp[answer - 1] = TOK_EQ;

    for i in n_digits {
        let digit = rand::range_i64(rng, 0, 10) as! i32;
        inp[start + i] = digit;
        let pos = if is_sort { i } else { n_digits - 1 - i };
        inp[answer + pos] = digit;
    }
    if is_sort {
        // 原地插入排序，保留提示词中的原始顺序。
        for i in 1..n_digits {
            let digit = inp[answer + i];
            var j = answer + i;
            while j > answer && inp[j - 1] > digit {
                inp[j] = inp[j - 1];
                j -= 1;
            }
            inp[j] = digit;
        }
    }

    // 标签左移一位，等号所在的位置预测第一个答案。
    for i in row_off..(answer - 1) { tgt[i] = -1; }
    for i in n_digits { tgt[answer - 1 + i] = inp[answer + i]; }
    tgt[answer + n_digits - 1] = TOK_EOS;
}

fn format_step_log(step: i64, loss: f64, gnorm: f64, lr: f64, tok_per_s: f64, out: u8[>..]&) {
    out.clear();
    var a = fmt::Args { .. };
    fmt::args_i64(a, step);
    fmt::args_f64(a, loss, 4);
    fmt::args_f64(a, gnorm, 3);
    fmt::args_f64(a, lr, 6);
    fmt::args_f64(a, tok_per_s, 0);
    let _ = fmt::format("step {} | loss {} | gnorm {} | lr {} | {} tok/s", a, out);
}

struct TrainingSchedule {
    steps:     i64,
    max_lr:    f64,
    warmup:    i64,
    log_every: i64,
    last_time: i64,
    last_step: i64,
}

// 两个任务共用同一个训练步。输入和日志缓冲区由调用方持有并反复使用。
fn train_step(
    model:    llm::Model&,
    inputs:   const i32[:], targets: const i32[:],
    batch:    i64, step: i64,
    schedule: TrainingSchedule&,
    log_buf:  u8[>..]&,
) {
    let seq_len = model.cfg.max_t;
    llm::model_zero_grad(model);
    let loss = llm::model_forward(model, inputs, targets, batch, seq_len);
    llm::model_backward(model, inputs, targets, batch, seq_len);
    let gnorm = llm::model_clip_grad_norm(model, 1.0);
    let peak = schedule.max_lr;
    let lr = llm::cosine_lr(step, schedule.warmup, schedule.steps, peak, peak * 0.1);
    llm::model_update_adamw(model, lr, 0.9, 0.999, 1e-8, 0.01, step);

    // 按两次输出之间实际处理的 token 数计算吞吐量。间隔为 0 时只打印首尾。
    let interval = schedule.log_every;
    if step != 1 && step != schedule.steps && (interval <= 0 || step % interval != 0) {
        return;
    }
    let now = time::monotonic_ns();
    let elapsed = (now - schedule.last_time) as f64 / 1e9;
    let tokens = (step - schedule.last_step) * inputs.len;
    let tok_per_s = if elapsed > 1e-6 { tokens / elapsed } else { 0.0 };
    format_step_log(step, loss, gnorm, lr, tok_per_s, log_buf);
    print(log_buf[..]);
    schedule.last_time = now;
    schedule.last_step = step;
}

fn save_checkpoint(model: const llm::Model&, path: const u8[:]) -> i32 {
    if path.len == 0 { return 0; }
    if !llm::model_save(model, path) {
        write_stderr(str("error: failed to save checkpoint: ", path, "\n"));
        return 1;
    }
    print(str("saved checkpoint: ", path));
    return 0;
}

fn run_demo_digits(
    layers:    i64, heads: i64, channels: i64,
    n_digits:  i64, batch_size: i64, steps: i64,
    max_lr:    f64, seed: u64, log_every: i64,
    save_path: const u8[:],
) -> i32 {
    let seq_len = 2 * n_digits + 2;
    let cfg = llm::Config {
        max_t:      seq_len,
        vocab_size: DIGIT_VOCAB,
        num_layers: layers,
        num_heads:  heads,
        channels:   channels,
    };
    var model = llm::Model { .. };
    if !llm::model_init(model, cfg, seed) {
        write_stderr("error: invalid model config (channels must be divisible by heads)\n");
        return 1;
    }

    print(str(
        "llm.k demo-digits | params=", model.po.total,
        " L=", layers, " H=", heads, " C=", channels,
        " digits=", n_digits, " B=", batch_size, " steps=", steps,
    ));

    var rng = rand::from_seed(seed + 100);
    var inp: i32[>..] = [];
    var tgt: i32[>..] = [];
    inp.resize(batch_size * seq_len, 0);
    tgt.resize(batch_size * seq_len, -1);

    var log_buf: u8[>..] = [];
    let t0 = time::monotonic_ns();
    var schedule = TrainingSchedule {
        steps:     steps, max_lr: max_lr, warmup: max(10, steps / 10),
        log_every: log_every, last_time: t0, last_step: 0,
    };

    for step in 1..(steps + 1) {
        for bi in batch_size {
            let is_sort = (bi % 2) == 0;
            fill_digit_example(inp[..], tgt[..], bi * seq_len, n_digits, is_sort, rng);
        }
        train_step(model, inp[..], tgt[..], batch_size, step, schedule, log_buf);
    }

    // 在 40 道未见随机题上执行贪婪解码，统计严格完全匹配（exact match）准确率
    var eval_rng = rand::from_seed(seed + 99999);
    let n_eval: i64 = 40;
    var exact:   i64      = 0;
    var one_inp: i32[>..] = [];
    var one_tgt: i32[>..] = [];
    one_inp.resize(seq_len, 0);
    one_tgt.resize(seq_len, -1);

    print("--- held-out greedy eval ---");
    for k in n_eval {
        let is_sort = (k % 2) == 0;
        fill_digit_example(one_inp[..], one_tgt[..], 0, n_digits, is_sort, eval_rng);

        var prompt: i32[>..] = [];
        for i in (n_digits + 2) { prompt.push(one_inp[i]); }

        var ok = true;
        var pred_str: u8[>..] = [];
        for i in (n_digits + 1) {
            let next_tok = llm::model_sample_next(model, prompt[..], eval_rng, 0.0);
            let want_tok = one_tgt[n_digits + 1 + i];
            if next_tok != want_tok { ok = false; }
            if next_tok != TOK_EOS { pred_str.push(digit_tok_char(next_tok)); }
            prompt.push(next_tok);
        }
        if ok { exact += 1; }

        if k < 6 {
            var line: u8[>..] = [];
            for i in (n_digits + 2) { line.push(digit_tok_char(one_inp[i])); }
            line.append(pred_str[..]);
            line.append("  (want ");
            for i in n_digits { line.push(digit_tok_char(one_tgt[n_digits + 1 + i])); }
            line.append(if ok { ") OK" } else { ") MISS" });
            print(line[..]);
        }
    }

    let total_s = (time::monotonic_ns() - t0) as f64 / 1e9;
    var sum_args = fmt::Args { .. };
    fmt::args_i64(sum_args, exact);
    fmt::args_i64(sum_args, n_eval);
    fmt::args_f64(sum_args, exact * 100.0 / n_eval, 1);
    fmt::args_f64(sum_args, total_s, 2);
    log_buf.clear();
    let _ = fmt::format("exact match: {}/{} ({}%) | total {}s", sum_args, log_buf);
    print(log_buf[..]);

    return save_checkpoint(model, save_path);
}

fn builtin_corpus(out: u8[>..]&) {
    out.clear();
    for _ in 8 {
        out.append("To be, or not to be, that is the question:\n");
        out.append("Whether 'tis nobler in the mind to suffer\n");
        out.append("The slings and arrows of outrageous fortune,\n");
        out.append("Or to take arms against a sea of troubles,\n");
        out.append("And by opposing end them. To die, to sleep,\n");
        out.append("No more; and by a sleep to say we end\n");
        out.append("The heart-ache and the thousand natural shocks\n");
        out.append("That flesh is heir to: 'tis a consummation\n");
        out.append("Devoutly to be wish'd. To die, to sleep;\n");
        out.append("To sleep, perchance to dream: ay, there's the rub!\n\n");
    }
}

fn sample_text(model: llm::Model&, prompt_bytes: const u8[:], n_tokens: i64, temp: f64, rng: rand::Rng&, out: u8[>..]&) {
    out.clear();
    var tokens: i32[>..] = [];
    for i in prompt_bytes.len {
        tokens.push(prompt_bytes[i]);
        out.push(prompt_bytes[i]);
    }
    if tokens.len == 0 {
        tokens.push('\n');
    }
    for _ in n_tokens {
        let tok = llm::model_sample_next(model, tokens[..], rng, temp);
        tokens.push(tok);
        if tok >= 0 && tok < 256 { out.push(tok as! u8); }
    }
}

fn run_train_text(
    text_path: const u8[:], save_path: const u8[:],
    layers:    i64, heads: i64, channels: i64,
    seq_len:   i64, batch_size: i64, steps: i64,
    max_lr:    f64, temp: f64, sample_tokens: i64,
    seed:      u64, log_every: i64,
) -> i32 {
    var corpus: u8[>..] = [];
    if text_path.len > 0 {
        if !os::read_file(text_path, corpus) {
            write_stderr(str("error: failed to read text file: ", text_path, "\n"));
            return 1;
        }
    } else {
        builtin_corpus(corpus);
    }

    if corpus.len < seq_len + 1 {
        write_stderr("error: corpus is shorter than seq_len + 1\n");
        return 1;
    }

    let cfg = llm::Config {
        max_t:      seq_len,
        vocab_size: 256,
        num_layers: layers,
        num_heads:  heads,
        channels:   channels,
    };
    var model = llm::Model { .. };
    if !llm::model_init(model, cfg, seed) {
        write_stderr("error: invalid model config (channels must be divisible by heads)\n");
        return 1;
    }

    print(str(
        "llm.k train | corpus=", corpus.len, " bytes | params=", model.po.total,
        " L=", layers, " H=", heads, " C=", channels,
        " B=", batch_size, " T=", seq_len, " steps=", steps,
    ));

    var rng = rand::from_seed(seed + 100);
    var inp: i32[>..] = [];
    var tgt: i32[>..] = [];
    inp.resize(batch_size * seq_len, 0);
    tgt.resize(batch_size * seq_len, 0);

    // 保留原版的采样区间，确保相同种子可以复现实验。只有一个窗口时取起点 0。
    let start_limit = max(1, corpus.len - seq_len - 1);
    var log_buf: u8[>..] = [];
    let t0 = time::monotonic_ns();
    var schedule = TrainingSchedule {
        steps:     steps, max_lr: max_lr, warmup: max(10, steps / 10),
        log_every: log_every, last_time: t0, last_step: 0,
    };

    for step in 1..(steps + 1) {
        for bi in batch_size {
            let start = rand::range_i64(rng, 0, start_limit);
            let row = bi * seq_len;
            for ti in seq_len {
                inp[row + ti] = corpus[start + ti];
                tgt[row + ti] = corpus[start + ti + 1];
            }
        }
        train_step(model, inp[..], tgt[..], batch_size, step, schedule, log_buf);
    }

    let prompt_len = min(16, corpus.len);
    var gen: u8[>..] = [];
    var sample_rng = rand::from_seed(seed + 777);
    sample_text(model, corpus[0..prompt_len], sample_tokens, temp, sample_rng, gen);
    print("--- sample ---");
    print(gen[..]);

    let total_s = (time::monotonic_ns() - t0) as f64 / 1e9;
    var a = fmt::Args { .. };
    fmt::args_f64(a, total_s, 2);
    log_buf.clear();
    let _ = fmt::format("done in {}s", a, log_buf);
    print(log_buf[..]);

    return save_checkpoint(model, save_path);
}

fn run_sample(ckpt_path: const u8[:], prompt: const u8[:], tokens: i64, temp: f64, seed: u64) -> i32 {
    if ckpt_path.len == 0 {
        write_stderr("error: --ckpt <path> is required for sample mode\n");
        return 1;
    }
    var model = llm::Model { .. };
    if !llm::model_load(model, ckpt_path) {
        write_stderr(str("error: failed to load checkpoint: ", ckpt_path, "\n"));
        return 1;
    }
    if model.cfg.vocab_size != 256 {
        write_stderr("error: sample requires a byte-level checkpoint from train\n");
        return 1;
    }
    var rng = rand::from_seed(seed);
    var out: u8[>..] = [];
    sample_text(model, prompt, tokens, temp, rng, out);
    print(out[..]);
    return 0;
}

// 本地十进制浮点解析（规避 k v0.8.5 `fmt::parse_f64` 小数前导零 bug：如 "0.01" 被解析为 0.1）
fn parse_float(s: const u8[:]) -> f64, bool {
    if s.len == 0 { return 0.0, false; }
    var pos: i64 = 0;
    var neg = false;
    if s[pos] == '+' { pos += 1; }
    else if s[pos] == '-' { neg = true; pos += 1; }
    if pos >= s.len { return 0.0, false; }

    var val:        f64 = 0.0;
    var frac_scale: f64 = 1.0;
    var seen_dot = false;
    var digits: i64 = 0;
    while pos < s.len {
        let c = s[pos];
        if c >= '0' && c <= '9' {
            let d = (c - '0') as f64;
            digits += 1;
            if seen_dot {
                frac_scale *= 0.1;
                val += d * frac_scale;
            } else {
                val = val * 10.0 + d;
            }
            pos += 1;
        } else if c == '.' && !seen_dot {
            seen_dot = true;
            pos += 1;
        } else {
            break;
        }
    }
    if digits == 0 { return 0.0, false; }
    if pos < s.len && (s[pos] == 'e' || s[pos] == 'E') {
        pos += 1;
        var exp_neg = false;
        if pos < s.len && s[pos] == '+' { pos += 1; }
        else if pos < s.len && s[pos] == '-' { exp_neg = true; pos += 1; }
        var e_digits: i64 = 0;
        var e_val:    i64 = 0;
        while pos < s.len && s[pos] >= '0' && s[pos] <= '9' {
            if e_val < 1000 { e_val = e_val * 10 + (s[pos] - '0'); }
            e_digits += 1;
            pos += 1;
        }
        if e_digits == 0 { return 0.0, false; }
        let signed_e = if exp_neg { -e_val } else { e_val };
        val *= pow(10.0, signed_e);
    }
    if pos != s.len { return 0.0, false; }
    return if neg { -val } else { val }, true;
}

extern fn exit_process(code: i32) = "exit";

fn run_cli() -> i32 {
    var spec = cli::Spec { .. };
    let f_help = cli::add_bool(spec, "help", 'h', false, "Show this help message");
    let f_text = cli::add_str(spec, "text", 0, "", "Input UTF-8/ASCII text file for `train`");
    let f_ckpt = cli::add_str(spec, "ckpt", 0, "", "Checkpoint path for `sample`");
    let f_save = cli::add_str(spec, "save", 0, "", "Save trained checkpoint to path");
    let f_prompt = cli::add_str(spec, "prompt", 0, "To be", "Prompt text for `sample`");
    let f_layers = cli::add_i64(spec, "layers", 'L', 2, "Number of Transformer layers");
    let f_heads = cli::add_i64(spec, "heads", 'H', 4, "Number of attention heads");
    let f_channels = cli::add_i64(spec, "channels", 'C', 32, "Model embedding dimension");
    let f_seq = cli::add_i64(spec, "seq", 'T', 64, "Sequence length (for `train`)");
    let f_batch = cli::add_i64(spec, "batch", 'B', 8, "Batch size");
    let f_steps = cli::add_i64(spec, "steps", 0, 200, "Optimization steps");
    let f_lr = cli::add_str(spec, "lr", 0, "0.005", "Peak learning rate");
    let f_temp = cli::add_str(spec, "temp", 0, "0.8", "Sampling temperature (<=0 for greedy)");
    let f_tokens = cli::add_i64(spec, "tokens", 0, 120, "Tokens to generate");
    let f_digits = cli::add_i64(spec, "digits", 0, 4, "Digit count (for `demo-digits`)");
    let f_seed = cli::add_i64(spec, "seed", 0, 42, "PRNG seed");
    let f_log = cli::add_i64(spec, "log-every", 0, 20, "Log interval in steps");

    var args = cli::Args { .. };
    cli::args_from_os(args);
    var parsed = cli::Parsed { .. };
    if !cli::parse(spec, args, parsed) {
        write_stderr(str("error: ", parsed.error[..], "\n"));
        return 1;
    }
    if cli::get_bool(parsed, f_help) {
        var help: u8[>..] = [];
        cli::format_help(spec, "llmk [demo-digits|train|sample]", help);
        print(help[..]);
        return 0;
    }

    let mode = if cli::pos_count(parsed) > 0 { cli::pos_at(parsed, 0) } else { "demo-digits" };
    let lr, lr_ok = parse_float(cli::get_str(parsed, f_lr));
    if !lr_ok || !is_finite(lr) || lr <= 0.0 {
        write_stderr("error: invalid --lr value\n");
        return 1;
    }
    let temp, temp_ok = parse_float(cli::get_str(parsed, f_temp));
    if !temp_ok || !is_finite(temp) {
        write_stderr("error: invalid --temp value\n");
        return 1;
    }

    let layers = cli::get_i64(parsed, f_layers);
    let heads = cli::get_i64(parsed, f_heads);
    let channels = cli::get_i64(parsed, f_channels);
    let seq = cli::get_i64(parsed, f_seq);
    let batch = cli::get_i64(parsed, f_batch);
    let steps = cli::get_i64(parsed, f_steps);
    let tokens = cli::get_i64(parsed, f_tokens);
    let digits = cli::get_i64(parsed, f_digits);
    let seed = cli::get_i64(parsed, f_seed) as! u64;
    let log_every = cli::get_i64(parsed, f_log);

    if (mode == "demo-digits" || mode == "train") && (batch <= 0 || steps <= 0) {
        write_stderr("error: --batch and --steps must be positive\n");
        return 1;
    }
    if (mode == "demo-digits" && digits <= 0) || (mode == "train" && seq <= 0) {
        write_stderr("error: --digits and --seq must be positive\n");
        return 1;
    }
    if mode == "demo-digits" {
        return run_demo_digits(
            layers, heads, channels, digits, batch, steps,
            lr, seed, log_every, cli::get_str(parsed, f_save),
        );
    }
    if mode == "train" {
        return run_train_text(
            cli::get_str(parsed, f_text), cli::get_str(parsed, f_save),
            layers, heads, channels, seq, batch, steps,
            lr, temp, tokens, seed, log_every,
        );
    }
    if mode == "sample" {
        return run_sample(
            cli::get_str(parsed, f_ckpt), cli::get_str(parsed, f_prompt),
            tokens, temp, seed,
        );
    }
    write_stderr(str("error: unknown mode '", mode, "' (expected demo-digits, train, or sample)\n"));
    return 1;
}

fn main() {
    let code = run_cli();
    if code != 0 { exit_process(code); }
}
