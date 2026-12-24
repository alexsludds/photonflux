/* Layout tab: the photonic part of a schematic as a gdsfactory layout, read
 * back with its lengths and parasitics (webapp/layouts.py does the work). */
"use strict";

// colour means signal here too: silicon carries light, metal current
const LAYOUT_INKS = {
  slab: ["--optical", .12], n: ["--ink-3", .16], p: ["--ink-3", .28], silicon: ["--optical", 1],
  germanium: ["--ink", .55], heater: ["--optical", .4], M1: ["--electrical", .22],
  M2: ["--electrical", .32], M3: ["--electrical", .42],
};
const layoutOf = () => tabs[activeTab]?.layout;

async function openLayout(file = null) {
  const tab = tabs[activeTab], button = $("btn-run");
  const schematic = runPayload({}).schematic;
  for (const [id, i] of Object.entries(schematic.instances)) {
    const { x, y, rot, flip } = state.instances[id];
    Object.assign(i, { x, y, rot, flip });
  }
  $("run-status").textContent = file ? "Reading the layout" : "Drawing the layout";
  $("run-status").className = "";
  button.disabled = true;
  const res = await postJson("/api/layout", { schematic, ...(file ? { gds: file } : {}) });
  button.disabled = false;
  if (tabs[activeTab] === tab) $("run-status").textContent = "";
  if (!res.ok) { toast(res.error, { err: true }); return; }
  tab.layout = { res, edited: !!file, view: null };
  if (tabs[activeTab] !== tab) return;
  showResults("layout");
}

// a layout belongs to its schematic's tab
function layoutCheckout() {
  $("rtab-layout").hidden = !layoutOf();
  if (!layoutOf() && $("tab-layout").classList.contains("active")) setResultsTab("plots");
}

const um = (v) => v == null ? "" : v >= 1000 ? `${fmtNum(+(v / 1000).toFixed(3))} mm` : `${+v.toFixed(3)} µm`;

function layoutTables(r) {
  const row = (cells, head) => `<tr>${cells.map((c) => head ? `<th>${c}</th>` : `<td>${c}</td>`).join("")}</tr>`;
  const table = (title, head, rows) => rows.length
    ? `<h3>${title}</h3><table class="fl-table">${row(head, true)}${rows.map((c) => row(c)).join("")}</table>` : "";
  const problems = r.problems.length
    ? `<h3 class="err">${r.problems.length === 1 ? "1 problem" : `${r.problems.length} problems`}</h3>
      <ul class="lay-list">${r.problems.map((p) => `<li>${uiEsc(p)}</li>`).join("")}</ul>`
    : `<p class="lay-ok">${icon("check")} Joined as in the schematic</p>`;
  const added = Object.entries(r.added);
  const end = (p) => uiEsc(r.added[p.slice(0, p.lastIndexOf("."))]?.replace(",", ".") ?? p);
  const notes = [...r.notes.map(uiEsc), ...(added.length ? [`${added.map(([, pin]) => uiEsc(pin.replace(",", ".")))
    .join(", ")}: light comes through a grating coupler that the schematic does not have. Its loss is not simulated.`] : [])];
  return problems
    + table("Waveguides", ["", "schematic", "layout", "bends"], r.waveguides.map((w) => [
      `${end(w.from)} to ${end(w.to)}`, w.through.length ? um(w.schematic_um) : "direct",
      w.length_um == null ? "missing" : um(w.length_um), w.bends == null ? "" : String(Math.round(w.bends))]))
    + table("Wires", ["net", "R", "L", "C"], r.nets.flatMap((n) => n.branches.map((b) => [
      uiEsc(b.pin), b.ohm == null ? "open" : fmtQty(b.ohm, "Ohm"), fmtQty((b.pH || 0) * 1e-12, "H"),
      fmtQty((n.pad_fF + n.pin_fF) * 1e-15, "F")])))
    + table("Devices", ["", "measured"], r.devices.filter((d) => Object.keys(d.measured).length).map((d) => [
      uiEsc(d.name), Object.entries(d.measured).map(([k, v]) => `${uiEsc(k.replace("_um", ""))} ${
        k.endsWith("_um") ? um(v) : +v.toPrecision(4)}`).join(", ")]))
    + (notes.length ? `<h3>Notes</h3><ul class="lay-list">${notes.map((n) => `<li>${n}</li>`).join("")}</ul>` : "");
}

function layoutRender() {
  const lay = layoutOf(), pane = $("tab-layout");
  if (!lay) { pane.innerHTML = ""; return; }
  const [w, h] = lay.res.report.size_um;
  pane.innerHTML = `<div class="lay">
    <div class="lay-stage"><canvas aria-label="Layout"></canvas>
      <div class="lay-size">${Math.round(w)} × ${Math.round(h)} µm${lay.edited ? ", from a file" : ""}</div></div>
    <div class="lay-side"><div class="lay-acts">
      <button class="btn primary" data-do="open" title="The schematic with these lengths, couplings and wires, in a new tab">Open with parasitics</button>
      <button class="btn" data-do="save">Download GDS</button>
      <button class="btn" data-do="load" title="Measure a layout you edited, in KLayout for instance">Read edited GDS…</button>
      <input type="file" accept=".gds,.gds2" hidden></div>
      ${layoutTables(lay.res.report)}</div></div>`;
  const title = tabTitle(tabs[activeTab]), input = pane.querySelector("input");
  pane.querySelector('[data-do="save"]').onclick = () =>
    saveBase64(`${title.replace(/\W+/g, "_") || "chip"}.gds`, lay.res.gds, "application/octet-stream");
  pane.querySelector('[data-do="load"]').onclick = () => input.click();
  input.onchange = async () => {
    const [f] = input.files;
    if (!f) return;
    const bytes = new Uint8Array(await f.arrayBuffer());
    let text = "";
    for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    openLayout(btoa(text));
  };
  pane.querySelector('[data-do="open"]').onclick = () => {
    const { schematic } = lay.res, keep = JSON.parse(JSON.stringify(state));
    const doc = { title: `${title} after layout`, analysis: collectAnalysis(),
      schematic: { ...keep, instances: schematic.instances, wires: schematic.wires,
        // (subcircuits come back as their parts, and so do the places of the probes)
        ...(Object.keys(keep.subcircuits || {}).length
          ? { subcircuits: {}, probes: schematic.probes } : {}) } };
    const flow = flowDocFields().flow;
    newTab();
    loadDocument({ ...doc, ...(flow ? { flow } : {}) });
    tabs[activeTab].title = doc.title;
    renderTabStrip();
  };
  layoutStage(pane.querySelector("canvas"), lay);
}

/* The picture: drag to pan, wheel to zoom, double-click to fit. */
function layoutStage(canvas, lay) {
  const { view, report } = lay.res, [x0, y0, x1, y1] = view.size;
  const paths = view.layers.map(({ name, shapes }) => {
    const p = new Path2D();
    for (const rings of shapes) for (const r of rings) {
      p.moveTo(r[0], r[1]);
      for (let i = 2; i < r.length; i += 2) p.lineTo(r[i], r[i + 1]);
      p.closePath();
    }
    return [name, p];
  });
  const box = () => canvas.parentElement.getBoundingClientRect();
  const fit = () => {
    const { width, height } = box(), k = Math.min(width / (x1 - x0), height / (y1 - y0)) * .94;
    lay.view = { k, x: width / 2 - (x0 + x1) / 2 * k, y: height / 2 + (y0 + y1) / 2 * k };
  };
  const draw = () => {
    const { width, height } = box(), dpr = devicePixelRatio || 1;
    if (!width || !height) return;
    if (!lay.view) fit();
    canvas.width = width * dpr; canvas.height = height * dpr;
    const c = canvas.getContext("2d"), css = getComputedStyle(document.documentElement);
    const ink = (name) => css.getPropertyValue(name).trim(), { k, x, y } = lay.view;
    c.setTransform(k * dpr, 0, 0, -k * dpr, x * dpr, y * dpr);
    for (const [name, p] of paths) {
      const [color, alpha] = LAYOUT_INKS[name] || ["--ink-3", .3];
      c.globalAlpha = alpha;
      c.fillStyle = c.strokeStyle = ink(color);
      c.fill(p, "evenodd");
      // a waveguide stays visible when it is thinner than a pixel
      if (name === "silicon") { c.lineWidth = 1 / k; c.stroke(p); }
    }
    c.globalAlpha = 1;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.font = "11px Instrument Sans, system-ui, sans-serif";
    c.fillStyle = ink("--ink"); c.strokeStyle = ink("--line-strong");
    for (const d of view.devices) {
      const [a, b, e, f] = d.box, w = (e - a) * k, h = (f - b) * k;
      if (d.kind === "crossing") continue;
      c.strokeRect(x + a * k, y - f * k, w, h);
      const name = report.added[d.name]?.replace(",", ".") ?? d.name;
      if (w > 24 || h > 24) c.fillText(name, x + a * k, y - f * k - 4);
    }
    c.textAlign = "center";
    for (const p of view.pads) {
      if (100 * k > 40) c.fillText(p.name, x + p.at[0] * k, y - p.at[1] * k + 4);
    }
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    const b = box(), s = Math.exp(-e.deltaY * (e.ctrlKey ? .01 : .0015)), v = lay.view;
    const px = e.clientX - b.left, py = e.clientY - b.top;
    const k = Math.min(Math.max(v.k * s, .02), 400), q = k / v.k;
    lay.view = { k, x: px - (px - v.x) * q, y: py - (py - v.y) * q };
    draw();
  };
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    const from = { ...lay.view }, sx = e.clientX, sy = e.clientY;
    canvas.onpointermove = (m) => { lay.view = { ...from, x: from.x + m.clientX - sx, y: from.y + m.clientY - sy }; draw(); };
    canvas.onpointerup = canvas.onpointercancel = () => { canvas.onpointermove = null; };
  };
  canvas.ondblclick = () => { fit(); draw(); };
  const watch = new ResizeObserver(() => { if (canvas.isConnected) draw(); else watch.disconnect(); });
  watch.observe(canvas.parentElement);
  canvas.redraw = draw;
}
