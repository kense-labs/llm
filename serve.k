import std;
import cli;
import http.server;
import json;
import llm;
import net;
import rand;
import text.unicode;

extern fn exit_process(code: i32) = "exit";

fn reply(fd: i64, status: i32, body: const u8[:]) {
    var resp = http_server::Response { .. };
    http_server::resp_json(resp, status, body);
    resp.close = true;
    var wire: u8[>..] = [];
    http_server::format_response(resp, wire);
    let _ = net::write_all(fd, wire[..]);
}

fn completion(fd: i64, name: const u8[:], text: const u8[:], prompt: i64, generated: i64,
              stream: bool, done: bool) -> bool {
    var body: u8[>..] = [];
    if stream { body.append("data: "); }
    body.append("{\"object\":\"text_completion\",\"model\":");
    json::format_string(body, name);
    body.append(",\"choices\":[{\"index\":0,\"text\":");
    json::format_string(body, text);
    if done {
        format(body, ",\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":", prompt,
               ",\"completion_tokens\":", generated, ",\"total_tokens\":", prompt + generated, "}}");
    } else { body.append(",\"finish_reason\":null}]}"); }
    if !stream { reply(fd, 200, body[..]); return true; }
    body.append("\n\n");
    if done { body.append("data: [DONE]\n\n"); }
    return net::write_all(fd, body[..]);
}

fn generate(fd: i64, model: llm::Model&, name: const u8[:], body: const u8[:]) {
    var nodes: json::Node[>..] = [];
    var arena: u8[>..]         = [];
    let root, err = json::parse(body, nodes, arena);
    if err.len != 0 || root == null { reply(fd, 400, "{\"error\":\"invalid_json\"}"); return; }
    let requested, named = json::as_string(json::member(root, "model"));
    if !named || requested != name { reply(fd, 404, "{\"error\":\"unknown_model\"}"); return; }
    let prompt, ok = json::as_string(json::member(root, "prompt"));
    let count, counted = json::as_i64(json::member(root, "max_tokens"));
    let streaming = json::member(root, "stream");
    let stream, flag = json::as_bool(streaming);
    let temperature = json::member(root, "temperature");
    let temp, numeric = json::as_f64(temperature);
    if !ok || prompt.len == 0 || prompt.len > model.cfg.max_t || !counted || count < 1 || count > 256 ||
       (streaming != null && !flag) || (temperature != null && (!numeric || temp < 0.0 || temp > 2.0)) {
        reply(fd, 400, "{\"error\":\"invalid_generation_parameters\"}"); return;
    }
    if stream && !net::write_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n") { return; }
    var rng = rand::from_seed(42);
    var tokens: i32[>..] = [];
    for i in prompt.len { tokens.push(prompt[i]); }
    let prompt_size = prompt.len;
    var pending: u8[>..] = [];
    for i in count {
        let tok = llm::model_sample_next(model, tokens[..], rng, if numeric { temp } else { 0.0 });
        tokens.push(tok);
        pending.push(tok as! u8);
        if stream && unicode::valid_utf8(pending[..]) {
            if !completion(fd, name, pending[..], prompt_size, i + 1, true, false) { return; }
            pending.clear();
        }
    }
    var text: u8[>..] = [];
    unicode::sanitize_utf8(pending[..], text);
    let _ = completion(fd, name, text[..], prompt_size, count, stream, true);
}

fn handle(fd: i64, model: llm::Model&, name: const u8[:]) {
    defer net::close(fd);
    if !net::set_timeout(fd, 3000, 3000) { return; }
    var raw: u8[>..] = [];
    var req = http_server::Request { .. };
    loop {
        let rc = http_server::parse_request(raw[..], req, 8192, 16384);
        if rc == 1 { break; }
        if rc < 0 || raw.len >= 32768 { reply(fd, 400, "{\"error\":\"invalid_request\"}"); return; }
        if net::read(fd, raw, 4096) <= 0 { return; }
    }
    if req.method[..] == "GET" && req.path[..] == "/health" { reply(fd, 200, "{\"ready\":true}"); return; }
    if req.method[..] == "POST" && req.path[..] == "/v1/completions" {
        generate(fd, model, name, req.body[..]); return;
    }
    reply(fd, 404, "{\"error\":\"not_found\"}");
}

fn main() {
    var spec = cli::Spec { .. };
    let checkpoint = cli::add_str(spec, "ckpt", 0, "", "Byte checkpoint");
    let port = cli::add_i64(spec, "port", 0, 8081, "Loopback port");
    let model_name = cli::add_str(spec, "model", 0, "llmk", "Served name");
    var args = cli::Args { .. };
    cli::args_from_os(args);
    var parsed = cli::Parsed { .. };
    if !cli::parse(spec, args, parsed) { print(parsed.error[..]); exit_process(1); }
    let p = cli::get_i64(parsed, port);
    let name = cli::get_str(parsed, model_name);
    var model = llm::Model { .. };
    if p < 1 || p > 65535 || name.len == 0 || name.len > 128 ||
       !llm::model_load(model, cli::get_str(parsed, checkpoint)) || model.cfg.vocab_size != 256 {
        print("Expected --ckpt <byte checkpoint> [--port <port>] [--model <name>]"); exit_process(1);
    }
    let listener = net::listen_tcp("127.0.0.1", p as! i32);
    if listener < 0 { print("Cannot bind loopback listener"); exit_process(1); }
    loop {
        let fd = net::accept(listener, 1000);
        if fd >= 0 { handle(fd, model, name); }
    }
}
