// Python in the background: answers the /api requests page.js passes on.
import { loadPyodide } from "./pyodide/pyodide.mjs";
import { startPython } from "./runtime.js";

const site = new URL(".", self.location).href;
const read = async (name) => {
  const response = await fetch(site + name);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
};
const started = startPython({
  loadPyodide, site, read, onProgress: (json) => postMessage({ progress: json }),
});
started.then(() => postMessage({ ready: true }),
  (e) => postMessage({ failed: String(e?.message ?? e) }));

onmessage = async ({ data: { id, method, path, body } }) => {
  try {
    const [status, text] = (await started).answer(method, path, body);
    postMessage({ id, status, text });
  } catch (e) {                        // (page.js answers for one that did not start)
    postMessage({ id, status: 500, text: JSON.stringify({ ok: false, error: String(e) }) });
  }
};
