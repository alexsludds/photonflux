// The circuit engine (photonflux/engine, compiled to WebAssembly) as an object
// for photonflux.engine.wasm.WasmLibrary: add(code, ints, names) takes a device
// kind, call(name, ...args) runs one of the core's functions.
//
// Arrays are typed arrays; what the core writes to them is copied back.

// which arguments of a function are written to
const WRITES = {
  pf_dc: [1], pf_run: [4], pf_last: [3], pf_state: [1, 2], pf_backward: [7, 8],
  pf_linear: [2, 3, 4, 5], pf_ac: [10], pf_symbols: [5],
};
const BIG = { pf_backward: [1] };                    // 64-bit integers

export async function loadEngine(core) {
  const unavailable = new Proxy({}, {
    get: (_, name) => () => { throw new Error(`the engine called ${String(name)}`); },
  });
  const { instance } = await WebAssembly.instantiate(core, { wasi_snapshot_preview1: unavailable });
  const x = instance.exports;
  x._initialize?.();
  const table = x.__indirect_function_table;
  let kinds = 0, fed = 0;

  const malloc = (size) => {
    const at = x.malloc(Math.max(size, 8));
    if (!at) throw new RangeError("the engine is out of memory");
    return at;
  };
  const put = (array) => {
    const at = malloc(array.byteLength);
    new Uint8Array(x.memory.buffer, at, array.byteLength)
      .set(new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
    return at;
  };

  return {
    exports: x,
    bytes: () => x.memory.buffer.byteLength,

    // A device kind: its module, the 11 sizes, 7 table lengths and tables that
    // pf_kind (core.h) wants, and the names of its functions.
    add(code, ints, names) {
      const made = new WebAssembly.Instance(new WebAssembly.Module(code), { core: x }).exports;
      const sizes = ints.slice(0, 11), lengths = ints.slice(11, 18);
      const lists = put(ints.slice(18));
      const kind = new Int32Array(25);
      kind.set(sizes, 1);
      let at = lists;
      lengths.forEach((n, k) => { kind[12 + k] = at; at += 4 * n; });
      names.split(",").forEach((name, k) => {
        if (name) {
          kind[19 + k] = table.grow(1);
          table.set(kind[19 + k], made[name]);
        }
      });
      const entry = put(kind);                  // (may move the memory: view it after)
      new Int32Array(x.memory.buffer, x.kinds(), kinds + 1)[kinds] = entry;
      return kinds++;
    },

    call(name, ...args) {
      const held = args.map((a) => (ArrayBuffer.isView(a) ? put(a) : 0));
      const sent = args.map((a, k) => (held[k] || (a ?? 0)));
      for (const k of BIG[name] ?? []) sent[k] = BigInt(sent[k]);
      try {
        return x[name](...sent);
      } finally {
        for (const k of WRITES[name] ?? []) {
          if (held[k]) {
            const a = args[k];
            new Uint8Array(a.buffer, a.byteOffset, a.byteLength)
              .set(new Uint8Array(x.memory.buffer, held[k], a.byteLength));
          }
        }
        if (name === "pf_feed") {                 // read by the calls that follow
          if (fed) x.free(fed);
          fed = held[1];
          held[1] = 0;
        }
        for (const at of held) if (at) x.free(at);
      }
    },
  };
}
