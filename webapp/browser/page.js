// The app without a server. build.py loads this before the app's own scripts:
// it answers their requests from the site's files and, for what needs the
// simulator, from Python in a web worker (worker.js).
(() => {
  "use strict";
  const site = new URL(".", document.currentScript.src).href;
  const get = window.fetch.bind(window);
  const reply = (body, status = 200) => new Response(
    typeof body === "string" ? body : JSON.stringify(body),
    { status, headers: { "Content-Type": "application/json" } });

  // --- the worker ---------------------------------------------------------
  const IDLE = { active: false };
  const LOADING = { active: true, frac: 0, phase: "loading", runs: 1, run: 0, label: "" };
  let worker = null, ready = false, asked = 0;
  let progress = {};                               // by path, while a request runs
  const waiting = new Map();

  function start() {
    ready = false;
    progress = {};
    const mine = worker = new Worker(site + "worker.js", { type: "module" });
    const failed = (why) => {
      if (mine !== worker) return;
      const error = `The simulator did not start: ${why || "it could not be loaded"}. Try again, or check the connection.`;
      for (const answer of waiting.values()) answer(reply({ ok: false, error }, 500));
      waiting.clear();
      mine.terminate();
      worker = null;                               // the next request tries again
    };
    mine.onmessage = ({ data }) => {
      if (mine !== worker) return;
      if (data.ready) ready = true;
      else if (data.failed) failed(data.failed);
      else if (data.progress) {
        const { path, state } = JSON.parse(data.progress);
        progress[path] = state;
      } else {
        waiting.get(data.id)?.(reply(data.text, data.status));
        waiting.delete(data.id);
        progress = {};
      }
    };
    mine.onerror = (e) => failed(e.message);
    uploads().then((files) => files.forEach((body) => send("POST", "/api/upload", body)), () => {});
  }

  function send(method, path, body) {
    if (!worker) start();
    return new Promise((resolve) => {
      waiting.set(++asked, resolve);
      worker.postMessage({ id: asked, method, path, body });
    });
  }

  // Python cannot be interrupted, so Stop ends it and starts another
  function stop() {
    if (waiting.size) {
      worker.terminate();
      for (const answer of waiting.values()) answer(reply({ ok: false, cancelled: true }));
      waiting.clear();
      start();
    }
    return reply({ ok: true });
  }

  // --- uploaded files, which outlive the page --------------------------------
  function store(mode, use) {
    return new Promise((resolve, reject) => {
      const open = indexedDB.open("photonflux", 1);
      open.onupgradeneeded = () => open.result.createObjectStore("uploads");
      open.onerror = () => reject(open.error);
      open.onsuccess = () => {
        const request = use(open.result.transaction("uploads", mode).objectStore("uploads"));
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      };
    });
  }
  const uploads = () => store("readonly", (s) => s.getAll());
  async function upload(body) {
    const response = await send("POST", "/api/upload", body);
    const { ok, id } = await response.clone().json();
    if (ok) await store("readwrite", (s) => s.put(body, id)).catch(() => {});
    return response;
  }

  // --- requests ---------------------------------------------------------------
  // what build.py wrote down of the app's answers
  const FILES = [
    [/^\/api\/(components|examples|manifest)$/, (m) => `api/${m[1]}.json`],
    [/^\/api\/examples\/([^/?]+)$/, (m) => `api/examples/${m[1]}.json`],
    [/^\/api\/veriloga\?type=([^&]+)$/, (m) => `api/veriloga/${m[1]}.json`],
  ];

  function answer(path, method, body) {
    if (method === "GET") {
      for (const [pattern, name] of FILES) {
        const found = path.match(pattern);
        if (found) return get(site + name(found));
      }
      const [route] = path.split("?");
      if (route === "/api/tutorials/config") return reply({ can_save: false });
      if (route === "/api/progress" || route === "/api/eyemeasure/progress") {
        return reply(!waiting.size ? IDLE : ready ? progress[route] ?? IDLE : LOADING);
      }
    }
    if (path === "/api/schematic") return reply({ ok: false, disabled: true }, 403);
    if (path === "/api/cancel") return stop();
    if (path === "/api/upload") return upload(body);
    return send(method, path, body);
  }

  window.fetch = async (input, init = {}) => {
    if (typeof input !== "string" || !input.startsWith("/")) return get(input, init);
    if (!input.startsWith("/api/")) return get(site + input.slice(1), init);
    const { signal } = init;
    signal?.throwIfAborted();
    return new Promise((resolve, reject) => {
      signal?.addEventListener("abort", () => reject(signal.reason), { once: true });
      Promise.resolve(answer(input, init.method || "GET", init.body ?? "")).then(resolve, reject);
    });
  };
  // (the server tells the page of a notebook's edits; there is none here)
  window.EventSource = class { addEventListener() {} close() {} };

  window.addEventListener("load", () => { if (!worker) start(); });
})();
