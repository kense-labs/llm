// A single WASI command compiled from lab.k. Give each run fresh memory and
// only two byte streams. The model, the RNG and the optimizer all run in K.
function make_engine(wasm) {
  const program = wasm instanceof WebAssembly.Module ? wasm : new WebAssembly.Module(wasm);
  return function run_sample(input) {
    let cursor = 0;
    let size = 0;
    const parts = [];
    const view = () => new DataView(instance.exports.memory.buffer);
    const bytes = (ptr, len) => new Uint8Array(instance.exports.memory.buffer, ptr, len);
    const unsupported = () => 52; // WASI ENOSYS
    const wasi = {
      args_sizes_get(count, len) {
        view().setUint32(count, 1, true);
        view().setUint32(len, 4, true);
        return 0;
      },
      args_get(argv, data) {
        view().setUint32(argv, data, true);
        bytes(data, 4).set([108, 97, 98, 0]);
        return 0;
      },
      fd_read(fd, ptr, count, result) {
        if (fd !== 0) return 8;
        const data = view();
        const start = cursor;
        for (let i = 0; i < count && cursor < input.length; i++, ptr += 8) {
          const len = Math.min(data.getUint32(ptr + 4, true), input.length - cursor);
          bytes(data.getUint32(ptr, true), len).set(input.subarray(cursor, cursor + len));
          cursor += len;
        }
        data.setUint32(result, cursor - start, true);
        return 0;
      },
      fd_write(fd, ptr, count, result) {
        if (fd !== 1 && fd !== 2) return 8;
        const data = view();
        let written = 0;
        for (let i = 0; i < count; i++, ptr += 8) {
          const chunk = bytes(data.getUint32(ptr, true), data.getUint32(ptr + 4, true));
          if (fd === 1) {
            parts.push(chunk.slice());
            size += chunk.length;
          } else {
            console.warn(new TextDecoder().decode(chunk));
          }
          written += chunk.length;
        }
        data.setUint32(result, written, true);
        return 0;
      },
      fd_fdstat_get(fd, ptr) {
        if (fd > 2) return 8;
        bytes(ptr, 24).fill(0)[0] = 2;
        return 0;
      },
      fd_close: () => 0, fd_seek: unsupported,
      proc_exit(code) { throw new Error("lab.k exit " + code); },
    };
    const instance = new WebAssembly.Instance(program, { wasi_snapshot_preview1: wasi });
    instance.exports._start();
    if (size < 24) throw new Error("Invalid lab.k output");
    const buffer = new Uint8Array(size);
    let pos = 0;
    for (const part of parts) {
      buffer.set(part, pos);
      pos += part.length;
    }
    const header = new DataView(buffer.buffer);
    const n = header.getUint32(0, true);
    const a = header.getUint32(4, true);
    const steps = 6;
    const vocab = 14;
    if (size !== 24 + 16*n + 8*a + steps*(4*vocab+1)) throw new Error("Invalid trace length");
    pos = 24;
    const array = count => {
      const block = new Float32Array(buffer.buffer, pos, count);
      pos += count * 4;
      return block;
    };
    return {
      n, a, loss: header.getFloat64(8, true), norm: header.getFloat64(16, true),
      state: buffer.subarray(24, 24 + 12 * n),
      params: array(n), m: array(n), v: array(n), grads: array(n),
      acts: array(a), grads_acts: array(a), generation: array(steps*vocab),
      generated: buffer.subarray(pos), greedy: buffer.subarray(pos, pos+5),
    };
  };
}

if (typeof module === "object" && module.exports) module.exports = make_engine;
