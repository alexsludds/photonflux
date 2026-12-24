/* Export dialogs. AMI: the schematic from one source to one probe as an
 * IBIS-AMI model (webapp/amiexport.py does the work). */
"use strict";

async function postJson(url, payload, signal) {
  try {
    const r = await fetch(url, { method: "POST", signal,
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    return await r.json();
  } catch (e) {
    return e?.name === "AbortError" ? { ok: false, cancelled: true }
      : { ok: false, error: `server unreachable: ${e}` };
  }
}

function saveBase64(name, data, mime) {
  download(name, Uint8Array.from(atob(data), (c) => c.charCodeAt(0)), mime);
}

const AMI_KINDS = [
  ["redriver", "Optical module between two boards (redriver)"],
  ["rx", "Receiver: the output is decided on"],
  ["tx", "Transmitter: the output drives a channel"]];

async function openAmiExport() {
  const payload = runPayload(flowDocFields().analysis);
  const c = await postJson("/api/ami_export", { schematic: payload.schematic });
  if (!c.ok) { toast(c.error, { err: true }); return; }
  if (!c.sources.length || !c.outputs.length) {
    toast(c.sources.length ? "Probe the voltage that should be the model's output first."
      : "The model's input replaces a voltage source: this schematic has none.", { err: true });
    return;
  }
  const option = (v, text = v, on = false) =>
    `<option value="${uiEsc(v)}"${on ? " selected" : ""}>${uiEsc(text)}</option>`;
  const name = (tabs[activeTab]?.title || "").replace(/\W+/g, "_").replace(/^[^a-zA-Z]+|_+$/g, "")
    .slice(0, 40) || "pf_link";
  const m = openModal(`${modalHead("Export as IBIS-AMI model")}
    <form class="modal-form ami-export"><p>A library any IBIS-AMI signal-integrity tool can load. It
      solves this schematic's equations, nonlinearities included, with the tool's waveform in place
      of the source.</p>
      <fieldset>
      <div class="ami-two"><label>Model name<input name="name" spellcheck="false" value="${uiEsc(name)}"></label>
        <label>Use as<select name="kind">${AMI_KINDS.map(([v, t]) => option(v, t)).join("")}</select></label>
        <label>Input: replaces<select name="input">${c.sources.map((s) => option(s)).join("")}</select></label>
        <label>Output: probe<select name="output">${c.outputs.map((s, i) =>
          option(s, s, i === c.outputs.length - 1)).join("")}</select></label>
        <label>Less (differential)<select name="output_n">${option("", "nothing")}${
          c.outputs.map((s) => option(s)).join("")}</select></label></div>
      <details><summary>Parameters the tool can change <span class="ami-count"></span></summary>
        <input name="find" type="search" placeholder="Filter, e.g. LAS1 power" aria-label="Filter parameters">
        <div class="ami-params">${c.params.map((p, i) => `<label data-t="${uiEsc(`${p.instance} ${p.param} ${p.label}`.toLowerCase())}">
          <input type="checkbox" value="${i}"><span>${uiEsc(p.instance)}.${uiEsc(p.param)}</span>
          <span class="s">${uiEsc(p.label)}</span><span class="v">${uiEsc(fmtQty(p.value, p.unit))}</span></label>`).join("")}</div>
      </details></fieldset>
      <div class="flow-err" role="alert"></div><div class="ami-report" aria-live="polite"></div>
      <div class="foot"><button type="button" class="btn modal-x2">Close</button>
        <button class="btn primary">Export</button></div></form>`, "", "Export as IBIS-AMI model");
  const form = m.el.querySelector("form"), box = form.querySelector(".ami-params");
  const err = form.querySelector(".flow-err"), report = form.querySelector(".ami-report");
  const go = form.querySelector(".primary"), fields = form.querySelector("fieldset");
  let running = null;
  m.onclose = () => { if (running) { running.abort(); fetch("/api/cancel", { method: "POST" }).catch(() => {}); } };
  form.querySelector(".modal-x2").onclick = m.close;
  form.elements.find.oninput = (e) => {
    const words = e.target.value.toLowerCase().split(/\s+/);
    for (const row of box.children) row.hidden = !words.every((w) => row.dataset.t.includes(w));
  };
  const picked = () => [...box.querySelectorAll("input:checked")].map((b) => c.params[+b.value]);
  box.onchange = () => {
    const n = picked().length;
    form.querySelector(".ami-count").textContent = n ? `${n} chosen, each ±50 %` : "";
  };
  form.onsubmit = async (e) => {
    e.preventDefault();
    if (running) return;
    const v = form.elements;
    err.textContent = report.textContent = "";
    if (!/^[A-Za-z]\w{0,39}$/.test(v.name.value)) {
      err.textContent = "Model name: letters, digits and _ only, starting with a letter, at most 40.";
      return;
    }
    running = new AbortController();
    fields.disabled = go.disabled = true;
    const t0 = performance.now(), tick = setInterval(() => {
      report.textContent = `Compiling and checking, ${((performance.now() - t0) / 1000).toFixed(0)} s`;
    }, 250);
    const res = await postJson("/api/ami_export", { ...payload, export: {
      name: v.name.value, kind: v.kind.value, input: v.input.value, output: v.output.value,
      output_n: v.output_n.value,
      params: picked().map(({ instance, param }) => ({ instance, param })) } }, running.signal);
    clearInterval(tick);
    running = null;
    fields.disabled = go.disabled = false;
    report.textContent = "";
    if (res.cancelled) return;
    if (!res.ok) { err.textContent = res.error; return; }
    saveBase64(res.file, res.zip, "application/zip");
    report.innerHTML = amiReport(res);
  };
  form.elements.name.select();
}

function amiReport(r) {
  const pct = (x) => `${(100 * x).toPrecision(2)} %`, c = r.check;
  const lines = [`<b>${uiEsc(r.file)}</b> holds the .ibs, the .ami, the C sources and libraries for ${
    Object.keys(r.libraries).join(", ")}.`];
  for (const [p, why] of Object.entries(r.missing)) lines.push(`No library for ${uiEsc(p)}: ${uiEsc(why)}.`);
  if (r.inverted) lines.push("The circuit inverts; the model's output is turned back (out_gain = -1).");
  if (c) {
    lines.push(`Over ${c.ui} UI the model is within ${pct(c.relative)} of this app's own transient at half
      the time step, and takes ${c.us_per_ui.toPrecision(2)} µs per UI.`);
    lines.push(`Its linear model, for statistical analysis, is off by ${pct(c.linear)} on full-swing data.`);
  }
  return lines.map((l) => `<p>${l}</p>`).join("");
}
