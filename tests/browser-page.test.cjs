// webapp/browser/page.js, which answers the app's requests when there is no
// server, with a stand-in for the worker that runs Python.
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const SOURCE = fs.readFileSync(path.join(__dirname, "../webapp/browser/page.js"), "utf8");
const SITE = "https://host.example/app/";
const tick = () => new Promise((resolve) => setTimeout(resolve, 5));

function open() {
  const workers = [], fetched = [], stored = new Map();
  class Worker {
    constructor(url) { Object.assign(this, { url, sent: [], ended: false }); workers.push(this); }
    postMessage(m) { this.sent.push(m); }
    terminate() { this.ended = true; }
  }
  const request = (result) => {
    const r = { result };
    setTimeout(() => r.onsuccess?.());
    return r;
  };
  const objectStore = () => ({
    getAll: () => request([...stored.values()]),
    put: (body, id) => { stored.set(id, body); return request(id); },
  });
  const loaded = [];
  const window = {
    fetch: async (url) => { fetched.push(String(url)); return new Response("{}"); },
    addEventListener: (_, f) => loaded.push(f),
  };
  vm.runInNewContext(SOURCE, {
    window, Worker, Response, URL, Promise, console,
    document: { currentScript: { src: `${SITE}page.js` } },
    indexedDB: { open: () => request({ transaction: () => ({ objectStore }) }) },
  });
  loaded.forEach((f) => f());
  const json = async (url, init) => (await window.fetch(url, init)).json();
  return { workers, fetched, stored, window, json };
}

test("answers that never change come from the site's files", async () => {
  const { window, fetched, json } = open();
  await window.fetch("/api/examples/02_mzm_link");
  await window.fetch("/api/veriloga?type=ring_mod");
  await window.fetch("/vendor/x.js");
  await window.fetch("https://elsewhere.example/y");
  assert.deepEqual(fetched, [`${SITE}api/examples/02_mzm_link.json`,
    `${SITE}api/veriloga/ring_mod.json`, `${SITE}vendor/x.js`, "https://elsewhere.example/y"]);
  assert.deepEqual(await json("/api/tutorials/config"), { can_save: false });
});

test("a run goes to Python, and its progress comes back", async () => {
  const { workers, json, window } = open();
  const [python] = workers;
  assert.equal(python.url, `${SITE}worker.js`);
  assert.equal((await json("/api/progress")).active, false);
  const run = window.fetch("/api/run", { method: "POST", body: "{}" });
  await tick();
  assert.equal((await json("/api/progress")).phase, "loading");
  python.onmessage({ data: { ready: true } });
  python.onmessage({ data: { progress: JSON.stringify(
    { path: "/api/progress", state: { active: true, frac: 0.4 } }) } });
  assert.equal((await json("/api/progress?run=abc")).frac, 0.4);
  const { id, method, path: to } = python.sent.at(-1);
  assert.deepEqual([method, to], ["POST", "/api/run"]);
  python.onmessage({ data: { id, status: 200, text: '{"ok":true}' } });
  assert.deepEqual(await (await run).json(), { ok: true });
  assert.equal((await json("/api/progress")).active, false);
});

test("Stop ends Python and starts another", async () => {
  const { workers, window, json } = open();
  const run = window.fetch("/api/run", { method: "POST", body: "{}" });
  await tick();
  await json("/api/cancel", { method: "POST" });
  assert.deepEqual(await (await run).json(), { ok: false, cancelled: true });
  assert.equal(workers.length, 2);
  assert.ok(workers[0].ended && !workers[1].ended);
  // what the ended one still says is not heard
  const next = window.fetch("/api/run", { method: "POST", body: "{}" });
  await tick();
  workers[0].onmessage({ data: { id: workers[1].sent.at(-1).id, status: 200, text: "{}" } });
  assert.equal((await json("/api/progress")).phase, "loading");
  workers[1].onmessage({ data: { id: workers[1].sent.at(-1).id, status: 200, text: '{"ok":true}' } });
  assert.deepEqual(await (await next).json(), { ok: true });
});

test("uploads outlive the page's Python", async () => {
  const { workers, stored, window, json } = open();
  const sent = window.fetch("/api/upload", { method: "POST", body: '{"name":"a.s4p"}' });
  await tick();
  workers[0].onmessage({ data: { id: workers[0].sent.at(-1).id, status: 200, text: '{"ok":true,"id":"u1"}' } });
  assert.equal((await (await sent).json()).id, "u1");
  assert.equal(stored.get("u1"), '{"name":"a.s4p"}');
  window.fetch("/api/run", { method: "POST", body: "{}" });
  await tick();
  await json("/api/cancel", { method: "POST" });
  await tick();
  assert.deepEqual(workers[1].sent.map((m) => m.path), ["/api/upload"]);
});

test("a simulator that cannot start says so, and the next request tries again", async () => {
  const { workers, window } = open();
  const run = window.fetch("/api/run", { method: "POST", body: "{}" });
  await tick();
  workers[0].onerror({ message: "no WebAssembly" });
  const answer = await (await run).json();
  assert.match(answer.error, /did not start.*no WebAssembly/);
  // the script loads but something it needs does not
  const next = window.fetch("/api/run", { method: "POST", body: "{}" });
  await tick();
  assert.equal(workers.length, 2);
  workers[1].onmessage({ data: { failed: "core.wasm: 503" } });
  assert.match((await (await next).json()).error, /did not start.*core\.wasm: 503/);
  assert.ok(workers[1].ended);
  window.fetch("/api/run", { method: "POST", body: "{}" });
  await tick();
  assert.equal(workers.length, 3);
});

test("an aborted request ends with its reason", async () => {
  const { window } = open();
  const abort = new AbortController();
  const run = window.fetch("/api/run", { method: "POST", body: "{}", signal: abort.signal });
  abort.abort();
  await assert.rejects(run, { name: "AbortError" });
});
