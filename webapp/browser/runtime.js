// The app's Python (host.py) in Pyodide, with the WebAssembly engine.
// worker.js runs it in a page, and the tests run it in node.
import { loadEngine } from "./engine.js";

// NumPy arrays as typed arrays over Python's memory, for the length of a call
function withArrays(args, use) {
  const held = [];
  try {
    return use(args.map((a) => {
      if (typeof a?.getBuffer !== "function") return a;
      held.push(a.getBuffer());
      return held.at(-1).data;
    }));
  } finally {
    for (const buffer of held) buffer.release();
  }
}

// site: the folder of the built site, as loadPyodide takes it.  read(name)
// gives a file of the site as bytes.  onProgress(json) hears from a run.
export async function startPython({ loadPyodide, site, read, onProgress }) {
  const [python, core, app] = await Promise.all([
    loadPyodide({ indexURL: `${site}pyodide/`, packages: ["numpy", "scipy"] }),
    read("core.wasm").then(loadEngine),
    read("app.zip"),
  ]);
  python.unpackArchive(app, "zip", { extractDir: "/app" });
  python.runPython(`import sys
sys.path[:0] = ["/app", "/app/webapp", "/app/webapp/browser", "/app/packages"]
import os
os.environ["PHOTONFLUX_DATA_DIR"] = "/app/data"`);
  const engine = {
    add: (code, ints, names) => withArrays([code, ints], ([c, i]) => core.add(c, i, names)),
    call: (name, ...args) => withArrays(args, (views) => core.call(name, ...views)),
  };
  const host = python.pyimport("host");
  host.start(engine, onProgress, "/app/packages/circulax_components");

  return {
    python,
    memory: () => ({ python: python._module.HEAPU8.byteLength, engine: core.bytes() }),
    // the app's response to a request: [status, JSON]
    answer(method, path, body) {
      const reply = host.answer(method, path, body);
      try {
        return reply.toJs();
      } finally {
        reply.destroy();
      }
    },
  };
}
