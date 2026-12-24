// webapp/browser/engine.js behind a pipe, for tests/test_wasm.py.
// A request: length (u32), {method, args} as JSON, then the bytes of its arrays.
// A reply: length, {value, error}, then the arrays as the call left them.
import { readFileSync, readSync, writeSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [core, script] = process.argv.slice(2);
const { loadEngine } = await import(pathToFileURL(script));
const engine = await loadEngine(readFileSync(core));
const TYPES = { f8: Float64Array, i4: Int32Array, i8: BigInt64Array, u1: Uint8Array };

function retry(io) {                                 // a pipe may be busy
  for (;;) {
    try { return io(); } catch (e) { if (e.code !== "EAGAIN") throw e; }
  }
}
function read(n) {
  const bytes = Buffer.alloc(n);
  for (let k = 0; k < n;) {
    const got = retry(() => readSync(0, bytes, k, n - k, null));
    if (!got) process.exit(0);
    k += got;
  }
  return bytes;
}
function write(bytes) {
  for (let k = 0; k < bytes.length;) k += retry(() => writeSync(1, bytes, k));
}

for (;;) {
  const { method, args } = JSON.parse(read(read(4).readUInt32LE()).toString());
  const values = args.map((a) => {
    if (!a?.array) return a;
    const bytes = read(a.bytes);
    return new TYPES[a.array](bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + a.bytes));
  });
  let value = null, error = null;
  try { value = engine[method](...values) ?? null; } catch (e) { error = String(e?.stack ?? e); }
  const reply = Buffer.from(JSON.stringify({ value, error })), length = Buffer.alloc(4);
  length.writeUInt32LE(reply.length);
  write(length);
  write(reply);
  for (const a of values) {
    if (ArrayBuffer.isView(a)) write(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
  }
}
