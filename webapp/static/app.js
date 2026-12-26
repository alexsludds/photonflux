/* photonflux web schematic editor + simulation frontend.
 *
 * Vanilla JS + SVG. State is a plain JSON document (instances/wires/probes,
 * plus optional render-only `notes` text annotations) that maps 1:1 onto the
 * backend's /api/run schematic payload; the backend ignores `notes`. Rendering
 * is a full redraw of a handful of SVG layers (plenty fast at schematic scale).
 */
"use strict";

const GRID = 10;                 // snap pitch [px]
const PROBE_COLORS = ["#fbbf24", "#6ecbf5", "#4ade80", "#f472d0", "#f87171",
                      "#a78bfa", "#fb923c", "#34d399"];

const ID_PREFIX = {
  cw_laser: "LAS", mzm: "MZM", pulse_mod: "MOD", ring_mod: "RING", ring_mod_thermal: "RING",
  phase_shifter: "PS", pn_phase_shifter: "PN",
  waveguide: "WG", splitter: "SPL", dir_coupler: "DC", photodiode: "PD",
  apd: "APD",
  vdc: "V", vpulse: "VP", vsin: "VS", idc: "I", resistor: "R",
  prbs: "PRBS", qam_source: "QAM", opt_atten: "ATT",
  capacitor: "C", inductor: "L", diode: "D", nmos: "MN", pmos: "MP",
  sky130_nfet: "XN", sky130_nfet_lvt: "XN", sky130_nfet_5v: "XN",
  sky130_nfet_nvt: "XN", sky130_pfet: "XP", sky130_pfet_lvt: "XP",
  sky130_pfet_hvt: "XP", sky130_pfet_5v: "XP",
  sky130_res_po: "R", sky130_res_nd: "R", sky130_res_high_po: "R",
  sky130_res_xhigh_po: "R", sky130_cap_mim: "C", sky130_cap_mim2: "C",
  opamp: "OA", ground: "GND",
};

// ---------------------------------------------------------------------------
// global state
// ---------------------------------------------------------------------------
let CAT = {};                    // backend catalog: type -> {ports, params, ...}
// `globals` holds schematic-wide parameters. `baud` (symbols/s) is the single
// source of truth for the signaling rate: the PRBS unit interval and the eye
// fold both derive UI = 1/baud from it, rather than each carrying their own.
const DEFAULT_BAUD = 10e9;       // 10 GBd -> 100 ps UI
let state = { instances: {}, wires: [], probes: [], notes: [],
              subcircuits: {}, globals: { baud: DEFAULT_BAUD } };
// `sheet` is the schematic surface currently being edited and rendered.
// `state` stays "the whole document" — what undo snapshots, autosave persists
// and Run serializes. At the top level sheet === state; hierarchy navigation
// repoints it (a subcircuit definition, or a synthesized read-only view of a
// built-in composite's internals) without touching the document root.
let sheet = state;
let sheetReadOnly = false;   // true inside a built-in composite's internals
let sheetCat = null;         // catalog overlay for composite pseudo-types
let undoStack = [], redoStack = [];

// Open documents. Each tab bundles a full editor context; the module globals
// (state/sheet/undoStack/view/selection/...) are "the active tab, checked
// out" — snapshotActiveTab()/checkoutTab() swap the bundle on switch.
let tabs = [];
let activeTab = 0;
let tabSeq = 0;
let view = { x: 60, y: 40, k: 1 };

let mode = { kind: "idle" };     // idle | place | wire | probe | drag | pan
// {kind:"inst"|"wire"|"probe", id}, or {kind:"multi", ids:[...]} for several parts
let selection = null;
let clipboard = null;            // {items: {id: instance}, wires} detached copies
let lastPastePos = null;         // {x,y} of the previous paste, for cascading
let pointer = null;              // last pointer world coords over the canvas
let lastResult = null;
let plots = [], linkPlots = [];     // uPlot instances of the Waveforms and Link tabs

const $ = (id) => document.getElementById(id);

// Typeset any LaTeX in `el` (in place) using the vendored KaTeX auto-render.
// Doc/help strings mark math with $…$ (inline) or $$…$$ (display); everything
// else is left untouched. Fails soft if KaTeX didn't load or a formula is
// malformed, so a bad delimiter never blanks the panel.
function renderMath(el) {
  if (!el || typeof renderMathInElement !== "function") return;
  try {
    renderMathInElement(el, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
        { left: "\\[", right: "\\]", display: true },
      ],
      throwOnError: false,
    });
  } catch (e) { /* leave the raw text in place */ }
}

// Turn a LaTeX doc string into readable ASCII for plain-text contexts (native
// tooltips) that can't typeset. Converts the handful of macros used in the
// catalog — \frac, \sqrt, \text, \mathcal and a few symbols — then drops the
// remaining markup, so e.g. "$$H=\frac{a}{b}$$" reads as "H=(a)/(b)".
const _TEX_SYMBOLS = {
  omega: "w", lambda: "lambda", phi: "phi", beta: "beta", Delta: "d",
  pi: "pi", pm: "+-", cdot: "*", times: "x", approx: "~", mathcal: "",
};
function texToPlain(tex) {
  const src = String(tex);
  let out = "", i = 0;
  // read a single {…}-delimited group (brace-matched), or one following char
  const group = () => {
    if (src[i] !== "{") return src[i++] ?? "";
    let depth = 0, start = ++i;
    for (; i < src.length; i++) {
      if (src[i] === "{") depth++;
      else if (src[i] === "}") { if (depth === 0) break; depth--; }
    }
    const inner = src.slice(start, i);
    i++;                       // skip closing brace
    return texToPlain(inner);  // recurse so nested macros resolve
  };
  while (i < src.length) {
    const c = src[i];
    if (c === "\\") {
      const m = /^\\([a-zA-Z]+|[,;!\s])/.exec(src.slice(i));
      if (!m) { out += src[++i] ?? ""; i++; continue; }
      const name = m[1].trim();
      i += m[0].length;
      if (name === "frac" || name === "tfrac" || name === "dfrac") {
        out += "(" + group() + ")/(" + group() + ")";
      } else if (name === "sqrt") {
        out += "sqrt(" + group() + ")";
      } else if (name === "text" || name === "mathcal") {
        out += group();
      } else if (name === "" || name === "," || name === ";" || name === "!") {
        out += " ";               // spacing macros: \(space) \, \; \!
      } else {
        out += _TEX_SYMBOLS[name] ?? name;
      }
    } else if (c === "{" || c === "}") {
      i++;                        // drop stray grouping braces
    } else {
      out += c; i++;
    }
  }
  return out;
}
function stripMathDelims(s) {
  return String(s || "")
    .replace(/\$\$([\s\S]*?)\$\$/g, (_, t) => texToPlain(t))
    .replace(/\$([^$]*?)\$/g, (_, t) => texToPlain(t));
}

// the selected parts, whether one or several
function selIds() {
  if (selection?.kind === "inst") return sheet.instances[selection.id] ? [selection.id] : [];
  if (selection?.kind === "multi") return selection.ids.filter((id) => sheet.instances[id]);
  return [];
}
function selectInsts(ids) {
  selection = !ids.length ? null
    : ids.length === 1 ? { kind: "inst", id: ids[0] } : { kind: "multi", ids };
  renderInspector();
  render();
}

const svg = $("canvas");
const layers = {
  notes: $("layer-notes"), wires: $("layer-wires"), comps: $("layer-comps"),
  probes: $("layer-probes"), tool: $("layer-tool"),
};

// ---------------------------------------------------------------------------
// geometry helpers
// ---------------------------------------------------------------------------
const snap = (v) => Math.round(v / GRID) * GRID;

function rotPt(px, py, w, h, rot) {
  const cx = w / 2, cy = h / 2, dx = px - cx, dy = py - cy;
  switch (((rot % 360) + 360) % 360) {
    case 90:  return [cx - dy, cy + dx];
    case 180: return [cx - dx, cy - dy];
    case 270: return [cx + dy, cy - dx];
    default:  return [px, py];
  }
}

// component-local point -> world: horizontal flip (mirror about the vertical
// centre line) is applied first, then rotation, then the instance origin.
// The SVG group transform below mirrors this order exactly.
function localToWorld(inst, sym, px, py) {
  if (inst.flip) px = sym.w - px;
  const [rx, ry] = rotPt(px, py, sym.w, sym.h, inst.rot || 0);
  return [inst.x + rx, inst.y + ry];
}

// full group transform string for an instance (flip composes with rotate to
// give all 8 orientations of the dihedral group)
function compTransform(inst, sym) {
  let tf = `translate(${inst.x},${inst.y}) `
         + `rotate(${inst.rot || 0} ${sym.w / 2} ${sym.h / 2})`;
  if (inst.flip) tf += ` translate(${sym.w},0) scale(-1,1)`;
  return tf;
}

// World coords of a pin, or null if it no longer resolves. A pin can vanish
// under a live edit — e.g. renaming/removing a Subcircuit Port while instances
// of that definition still carry wires to the old port name — so callers must
// tolerate null rather than assume every wire endpoint is drawable.
function pinPos(inst, pin) {
  const sym = inst && S[inst.type];
  if (!sym || !sym.pins[pin]) return null;
  return localToWorld(inst, sym, ...sym.pins[pin]);
}

// catalog entry for a type as seen from the current sheet: composite
// pseudo-types (sheetCat) shadow the real catalog while descended; user-defined
// subcircuit definitions (state.subcircuits) act as document-local catalog
// entries so instances of them wire/inspect/render like any other component.
function catEntry(type) {
  if (sheetCat && sheetCat[type]) return sheetCat[type];
  if (CAT[type]) return CAT[type];
  const def = state.subcircuits && state.subcircuits[type];
  return def ? subcircuitEntry(type, def) : null;
}

// The ports a subcircuit exposes, read from the `port` pseudo-components on its
// definition sheet (name + domain, in placement order). Mirrors the backend
// webapp/subcircuit.py:subcircuit_ports so symbol pins match the flattener.
function subcircuitPorts(def) {
  const out = [];
  const insts = (def.schematic && def.schematic.instances) || {};
  for (const inst of Object.values(insts)) {
    if (inst.type !== "port") continue;
    const nm = ((inst.settings && inst.settings.name) || "").trim();
    if (!nm) continue;
    out.push({ name: nm, domain: (inst.settings && inst.settings.domain) || "optical" });
  }
  return out;
}

// synthesize a catalog entry for a subcircuit type — its exported params become
// editable number settings, its declared ports drive wiring checks.
function subcircuitEntry(name, def) {
  return {
    label: def.label || name,
    category: "Subcircuits",
    isSubcircuit: true,
    ports: subcircuitPorts(def),
    params: (def.params || []).map((p) => ({
      name: p.name, default: p.default, unit: "", label: p.name,
    })),
    doc: `Subcircuit <b>${escapeHtml(def.label || name)}</b>: double-click an instance to `
      + `descend into its definition.`,
  };
}

function portDomain(type, pin) {
  const e = catEntry(type);
  const p = e && e.ports.find((p) => p.name === pin);
  return p ? p.domain : "electrical";
}

// Port domain for a concrete instance. A `port` pseudo-component's domain is
// per-instance (its `domain` setting), not fixed by the catalog, so wiring
// checks inside a definition respect the port you drew.
function pinDomain(inst, pin) {
  if (inst && inst.type === "port")
    return (inst.settings && inst.settings.domain) || "optical";
  return portDomain(inst ? inst.type : null, pin);
}

function toWorld(ev) {
  const r = svg.getBoundingClientRect();
  return [(ev.clientX - r.left - view.x) / view.k,
          (ev.clientY - r.top - view.y) / view.k];
}

// ---------------------------------------------------------------------------
// state mutation + undo
// ---------------------------------------------------------------------------
function commit(mutate) {
  if (sheetReadOnly) {
    setHint("Read-only view — built-in composite internals cannot be edited.", true);
    return;
  }
  undoStack.push(JSON.stringify(state));
  if (undoStack.length > 100) undoStack.shift();
  redoStack = [];
  mutate();
  autosave();
  render();
  if (!selection) renderInspector();   // the outline lists parts and probes
}

function undo() {
  if (!undoStack.length) return;
  redoStack.push(JSON.stringify(state));
  state = JSON.parse(undoStack.pop());
  selection = null; resolveSheet(); autosave(); renderInspector(); render();
}
// "Did X · Undo": only undoes X, so not once another edit or tab got in between
function toastUndo(msg, after = () => {}) {
  const stack = undoStack, before = stack.at(-1);
  toast(msg, { label: "Undo", action: () => {
    if (undoStack !== stack || stack.at(-1) !== before) {
      toast("There are newer changes. Use Undo in that tab to step back through them.");
      return;
    }
    undo(); after();
  } });
}
function redo() {
  if (!redoStack.length) return;
  undoStack.push(JSON.stringify(state));
  state = JSON.parse(redoStack.pop());
  selection = null; resolveSheet(); autosave(); renderInspector(); render();
}

// Recompute sheet/sheetReadOnly/sheetCat after anything that replaces the
// `state` object (undo/redo/load/new). Hierarchy navigation extends this to
// re-resolve the active breadcrumb level against the new document.
function resolveSheet() {
  const t = tabs[activeTab];
  if (t) t.state = state;     // keep the active record pointing at the live doc
  sheet = state;
  sheetReadOnly = false;
  sheetCat = null;
  // walk the hierarchy breadcrumb: each step descends into a subcircuit
  // definition's own sheet (editable). A step that no longer resolves (its
  // definition was deleted/renamed under us) truncates the crumb back to there.
  const crumb = (t && t.crumb) || [];
  for (let i = 0; i < crumb.length; i++) {
    const step = crumb[i];
    const def = step.kind === "subdef"
      && state.subcircuits && state.subcircuits[step.name];
    if (!def) { crumb.length = i; break; }
    def.schematic = normSubSchematic(def.schematic);
    sheet = def.schematic;
  }
}

// a subcircuit definition's body, coerced to the editable sheet shape
function normSubSchematic(s) {
  s = s || {};
  return {
    instances: s.instances || {},
    wires: (s.wires || []).map((w) =>
      Array.isArray(w) ? { from: w[0], to: w[1] } : w),
    probes: s.probes || [],
    notes: s.notes || [],
    globals: s.globals || {},
  };
}

// true when the active sheet is a subcircuit definition (vs the top document)
function editingSubDef() {
  const t = tabs[activeTab];
  return !!(t && t.crumb && t.crumb.length);
}

function activeSubDef() {
  const t = tabs[activeTab];
  if (!t || !t.crumb || !t.crumb.length) return null;
  const name = t.crumb[t.crumb.length - 1].name;
  return state.subcircuits ? state.subcircuits[name] : null;
}

const _IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

// Descend into a subcircuit definition to edit its body. Navigation only — it
// does not snapshot undo (the definition already lives in `state`, so its edits
// ride the normal undo stack). Refuses to nest a definition inside itself.
function descendInto(name) {
  const t = tabs[activeTab];
  if (!t) return;
  if (!(state.subcircuits && state.subcircuits[name])) {
    setHint(`No subcircuit definition '${name}'.`, true);
    return;
  }
  const path = (t.crumb || []).map((s) => s.name);
  if (path.includes(name)) {
    setHint(`'${name}' is already open above — a subcircuit cannot contain itself.`, true);
    return;
  }
  disarm();
  t.viewStack = (t.viewStack || []).concat([view]);
  t.crumb = (t.crumb || []).concat([{ kind: "subdef", name }]);
  selection = null;
  resolveSheet();
  view = { x: 60, y: 40, k: 1 };
  buildPalette();
  renderInspector();
  render();
  zoomToFit();
  autosave();
}

// Pop the breadcrumb back to `depth` levels (0 = top document).
function ascendTo(depth) {
  const t = tabs[activeTab];
  if (!t || !t.crumb) return;
  depth = Math.max(0, Math.min(depth, t.crumb.length));
  while (t.crumb.length > depth) {
    t.crumb.pop();
    const v = (t.viewStack || []).pop();
    if (v) view = v;
  }
  disarm();
  selection = null;
  resolveSheet();
  buildPalette();
  renderInspector();
  render();
  autosave();
}

function _suggestSubName() {
  let n = 1;
  while ((state.subcircuits && state.subcircuits["SUB" + n]) || CAT["SUB" + n]) n++;
  return "SUB" + n;
}

// Create a new (empty) subcircuit definition and descend into it to build it.
async function newSubcircuit() {
  if (editingSubDef()) {
    setHint("Go back to the top schematic before defining a new subcircuit.", true);
    return;
  }
  const v = await askForm("New subcircuit", [
    { name: "name", label: "Name (letters, digits and _)", value: _suggestSubName() },
    { name: "label", label: "Label on the symbol", placeholder: "same as the name" },
  ], "Create", ({ name }) => !_IDENT_RE.test(name)
    ? "Use letters, digits and _, starting with a letter."
    : (state.subcircuits && state.subcircuits[name]) || CAT[name] ? `${name} already exists.` : "");
  if (!v) return;
  const { name } = v, label = v.label || name;
  commit(() => {
    state.subcircuits = state.subcircuits || {};
    state.subcircuits[name] = {
      name, label, params: [],
      schematic: { instances: {}, wires: [], probes: [], notes: [], globals: {} },
    };
  });
  descendInto(name);
}

// Breadcrumb shown while descended into a definition.
function renderCrumb() {
  const bar = $("subcircuit-crumb");
  const crumb = tabs[activeTab]?.crumb || [];
  bar.hidden = !crumb.length;
  if (!crumb.length) return;
  const parts = [`<button data-depth="0">${escapeHtml(tabTitle(tabs[activeTab]))}</button>`];
  crumb.forEach((s, i) => {
    const label = escapeHtml(state.subcircuits?.[s.name]?.label || s.name);
    parts.push("<span>/</span>", i < crumb.length - 1
      ? `<button data-depth="${i + 1}">${label}</button>` : `<b>${label}</b>`);
  });
  bar.innerHTML = parts.join("");
  bar.querySelectorAll("button").forEach((b) => { b.onclick = () => ascendTo(+b.dataset.depth); });
}

// Inspector shown while editing a definition with nothing selected: manage the
// exported parameters (name, default, and which inner settings they bind to).
function renderSubDefInspector() {
  const body = $("inspector-body");
  const def = activeSubDef();
  if (!def) { body.innerHTML = ""; return; }
  const ports = subcircuitPorts(def);
  body.innerHTML = `<div class="insp-title">${escapeHtml(def.label || def.name)}</div>
    <div class="insp-type">Subcircuit definition</div>
    <div class="out-h">Ports<span>${ports.length || ""}</span></div>
    ${ports.length ? ports.map((p) => `<div class="out-row" style="cursor:default"><span class="swatch"
        style="background:var(--${p.domain === "optical" ? "optical" : "electrical"})"></span>
        <span class="nm">${escapeHtml(p.name)}</span><span class="sub">${escapeHtml(p.domain)}</span></div>`).join("")
      : `<p class="note">Place a Subcircuit Port for each connection to the outside, and wire
        its pin to the net you want to expose.</p>`}
    <div class="out-h">Exported parameters<span>${(def.params || []).length || ""}</span></div>
    ${(def.params || []).map((p, i) => {
      const binds = (p.bind || []).map((b) => `${escapeHtml(b.instance)}.${escapeHtml(b.param)}`).join(", ");
      return `<div class="out-row" style="cursor:default"><span class="nm">${escapeHtml(p.name)}</span>
        <span class="sub">${binds ? `sets ${binds}` : "not bound"}</span>
        <span class="v">${escapeHtml(fmtNum(+p.default))}</span>
        <button data-delparam="${i}" class="icon-btn" title="Remove">${icon("close")}</button></div>`;
    }).join("")}
    <p class="note">An instance sets these; each value is pushed onto the inner settings it is bound to.</p>
    <div class="row"><button id="insp-addparam" class="btn">Export a parameter</button></div>`;
  $("insp-addparam").onclick = () => addExportedParam(def);
  body.querySelectorAll("button[data-delparam]").forEach((btn) => {
    btn.onclick = () => commitAnd(() => def.params.splice(+btn.dataset.delparam, 1));
  });
}

// small helper: commit a mutation then refresh the inspector too
function commitAnd(mut) { commit(mut); renderInspector(); }

async function addExportedParam(def) {
  const parseBind = (text) => text.split(",").map((t) => t.trim()).filter(Boolean).map((t) => {
    const dot = t.indexOf(".");
    return dot < 1 ? null : { instance: t.slice(0, dot), param: t.slice(dot + 1) };
  });
  const v = await askForm("Export a parameter", [
    { name: "name", label: "Name (letters, digits and _)" },
    { name: "bind", label: "Inner settings it sets, comma-separated", placeholder: "R1.R, R2.R" },
    { name: "def", label: "Default value", placeholder: "the first bound setting's value" },
  ], "Export", ({ name, bind, def: d }) => !_IDENT_RE.test(name)
    ? "Use letters, digits and _, starting with a letter."
    : (def.params || []).some((p) => p.name === name) ? `${name} is already exported.`
      : parseBind(bind).includes(null) ? "Write each setting as INST.param."
        : d && isNaN(parseSI(d)) ? `${d} is not a number.` : "");
  if (!v) return;
  const bind = parseBind(v.bind);
  const inner = bind[0] && def.schematic.instances[bind[0].instance];
  const fallback = inner ? inner.settings?.[bind[0].param]
    ?? catEntry(inner.type)?.params.find((p) => p.name === bind[0].param)?.default : 0;
  commitAnd(() => {
    def.params = def.params || [];
    def.params.push({ name: v.name, default: v.def ? parseSI(v.def) : (+fallback || 0), bind });
  });
}

// Workspace persistence: every open tab's document + analysis/pane state in
// one blob. Undo stacks and results are session-only, as before. The legacy
// single-document key ("photonflux_sch") is no longer written but is migrated
// on boot and left in place so an older build can still find it.
const WS_KEY = "photonflux_ws_v1";

function autosave() {
  if (!tabs.length) return;   // boot hasn't built the workspace yet
  snapshotActiveTab();
  try {
    localStorage.setItem(WS_KEY, JSON.stringify({
      active: activeTab,
      tabs: tabs.map((t) => ({ title: t.title || "", state: t.state,
        view: t.view, analysis: t.analysis, runCfg: t.runCfg, exprs: t.exprs,
        flow: t.flow, flowOn: t.flowOn, flowSel: t.flowSel })),
    }));
  } catch {}
  updateExperimentBar();
  schedulePushMirror();   // keep the notebook-facing mirror in step
}

// ---------------------------------------------------------------------------
// live session mirror — the notebook bridge (/api/schematic)
// ---------------------------------------------------------------------------
// The active tab is debounce-pushed to the server on every edit so notebook
// clients (photonflux.nb) can read what's on the canvas right now; pushes
// coming back from a notebook are applied through commit(), so they land in
// the undo stack like any other edit. `applying` suppresses the push that the
// apply's own autosave/renderInspector would otherwise schedule, breaking the
// echo loop.
const MIRROR_SOURCE = "browser";
let mirror = { rev: 0, timer: null, applying: false, lastPushed: "",
               disabled: false };   // set on 403: bridge off on this server

function mirrorDoc() {
  const t = tabs[activeTab];
  return { title: (t && t.title) || "", schematic: state,
           ...flowDocFields(),
           // notebooks know single selections only
           selection: selection?.kind === "multi" ? null : selection };
}

function schedulePushMirror() {
  if (mirror.applying || mirror.disabled || !tabs.length) return;
  clearTimeout(mirror.timer);
  mirror.timer = setTimeout(pushMirror, 250);
}

async function pushMirror() {
  let body;
  try { body = JSON.stringify({ source: MIRROR_SOURCE, doc: mirrorDoc() }); }
  catch { return; }
  if (body === mirror.lastPushed) return;   // selection-only re-renders etc.
  try {
    const r = await fetch("/api/schematic", {
      method: "POST", headers: { "Content-Type": "application/json" }, body,
    });
    if (r.status === 403) { mirror.disabled = true; return; }
    const resp = await r.json();
    if (resp.ok) {
      // max(): a slow push response must not rewind past an applied doc
      mirror.rev = Math.max(mirror.rev, resp.rev);
      mirror.lastPushed = body;
    }
  } catch {}  // server briefly away (dev reload) — the EventSource re-seeds
}

function applyRemoteDoc(doc) {
  mirror.applying = true;
  try {
    const wasEmpty = docEmpty(state);
    commit(() => {
      state = normalizeSchematic(doc.schematic);
      adoptGlobals(state);
      resolveSheet();
    });
    // keep an instance selection that survived the edit; drop everything else
    // (wire/probe selections are positional and may now point elsewhere)
    if (!(selection && selection.kind === "inst" &&
          state.instances[selection.id]))
      selection = null;
    // in flow mode the Run panel shows a step: the doc's analysis is the
    // tab's stashed single analysis, and a pushed flow replaces the tab's
    if (tabs[activeTab]?.flowOn) {
      if (doc.analysis) tabs[activeTab].flowSingle = doc.analysis;
    } else if (doc.analysis) applyAnalysis(doc.analysis);
    if (doc.flow) flowAdoptRemote(doc.flow);
    if (doc.title && tabs[activeTab] && tabs[activeTab].title !== doc.title) {
      tabs[activeTab].title = doc.title;
      renderTabStrip();
    }
    renderInspector();
    render();
    if (wasEmpty) zoomToFit();
    setHint("Schematic updated from notebook session.");
  } finally { mirror.applying = false; }
}

function startMirror() {
  const es = new EventSource("/api/schematic/events");
  // (re)connect: force a full push so a freshly restarted server re-seeds
  es.onopen = () => { mirror.lastPushed = ""; schedulePushMirror(); };
  es.addEventListener("change", async (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    if (msg.source === MIRROR_SOURCE || msg.rev === mirror.rev) return;
    if (!msg.rev) { schedulePushMirror(); return; }  // empty mirror: seed it
    try {
      const resp = await (await fetch("/api/schematic")).json();
      if (!resp.doc || resp.rev === mirror.rev ||
          resp.source === MIRROR_SOURCE) return;
      mirror.rev = resp.rev;
      applyRemoteDoc(resp.doc);
    } catch {}
  });
}

// ---------------------------------------------------------------------------
// schematic tabs
// ---------------------------------------------------------------------------
function freshTabRecord() {
  return {
    id: ++tabSeq, title: "",
    state: { instances: {}, wires: [], probes: [], notes: [],
             subcircuits: {}, globals: { baud: DEFAULT_BAUD } },
    undoStack: [], redoStack: [],
    view: null,                       // null -> zoomToFit on first checkout
    crumb: [], viewStack: [],         // hierarchy breadcrumb (per tab)
    analysis: null,
    runCfg: { enabled: false, second: false, colorMode: "shaded",
              inst: "", param: "", values: "", inst2: "", param2: "", values2: "" },
    exprs: "",
    lastResult: null,
    // testbench flow (flow.js): the document, whether the Run panel edits it,
    // the selected step, the single analysis stashed while it does, the last
    // flow result and which step's result the plot tabs show
    flow: null, flowOn: false, flowSel: 0, flowSingle: null,
    flowResult: null, flowView: null,
  };
}

function tabTitle(t) { return t.title || "Untitled"; }

// a document is "empty" when it holds nothing the user could lose
function docEmpty(s) {
  return !Object.keys(s.instances || {}).length && !(s.wires || []).length &&
         !(s.probes || []).length && !(s.notes || []).length;
}

function snapshotActiveTab() {
  const t = tabs[activeTab];
  if (!t) return;
  t.state = state;
  t.undoStack = undoStack; t.redoStack = redoStack;
  t.view = view;
  // in flow mode the Run panel shows a step; the tab's own analysis is stashed
  t.analysis = t.flowOn ? flowSingleAnalysis(t) : collectAnalysis();
  t.runCfg = readRunCfg();
  t.eyeSkip = $("eye-skip").value;
  t.exprs = exprText();
  t.lastResult = lastResult;
}

// Load a tab record into the module globals. Does NOT snapshot the previous
// tab — activateTab does; boot and closeTab check out without snapshotting.
function checkoutTab(i) {
  activeTab = i;
  const t = tabs[i];
  state = t.state;
  adoptGlobals(state);
  undoStack = t.undoStack || []; redoStack = t.redoStack || [];
  selection = null;
  mode = { kind: "idle" };
  layers.tool.innerHTML = "";
  document.querySelectorAll(".pal-item").forEach((el) => el.classList.remove("armed"));
  setHint("");
  syncMode();
  resolveSheet();
  buildPalette();             // subcircuits are per document
  if (t.analysis) applyAnalysis(t.analysis);
  applyRunCfg(t.runCfg);
  $("expr-text").value = t.exprs || "";
  $("eye-skip").value = t.eyeSkip ?? "10%";
  syncGlobalsUI();
  $("eye-ui").value = fmtNum(globalUI());
  renderInspector();
  if (t.view) { view = t.view; render(); }
  else { view = { x: 60, y: 40, k: 1 }; t.view = view; render(); zoomToFit(); }
  paintResult(t.lastResult);
  flowCheckout(t);
  layoutCheckout();
  if (lastResult || t.flowResult || t.flowLive || t.layout) showResults(); else hideResults();   // no empty dock
  updateExperimentBar();
  renderTabStrip();
}

function activateTab(i) {
  if (i === activeTab || !tabs[i]) return;
  snapshotActiveTab();
  checkoutTab(i);
  autosave();
}

function newTab() {
  snapshotActiveTab();
  tabs.push(freshTabRecord());
  checkoutTab(tabs.length - 1);
  autosave();
}

// closing is immediate; the toast's Undo brings the whole tab record back
function closeTab(i) {
  const t = tabs[i];
  if (!t) return;
  if (i === activeTab) snapshotActiveTab();
  tabs.splice(i, 1);
  if (!tabs.length) tabs.push(freshTabRecord());
  if (i === activeTab) checkoutTab(Math.min(i, tabs.length - 1));
  else {
    if (i < activeTab) activeTab--;
    renderTabStrip();
  }
  autosave();
  if (!docEmpty(t.state)) {
    toast(`Closed ${tabTitle(t)}`, { label: "Undo", action: () => {
      snapshotActiveTab();
      const at = Math.min(i, tabs.length);
      tabs.splice(at, 0, t);
      checkoutTab(at);
      autosave();
    } });
  }
}

function renderTabStrip() {
  const holder = $("tabs");
  holder.innerHTML = "";
  tabs.forEach((t, i) => {
    const el = document.createElement("div");
    el.className = "stab" + (i === activeTab ? " active" : "");
    el.title = `${tabTitle(t)} (double-click to rename)`;
    el.setAttribute("role", "tab");
    el.setAttribute("aria-selected", i === activeTab);
    const name = document.createElement("span");
    name.className = "stab-title";
    name.textContent = tabTitle(t);
    const close = document.createElement("button");
    close.className = "stab-close";
    close.title = "Close";
    close.innerHTML = icon("close");
    el.appendChild(name);
    el.appendChild(close);
    el.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0 || close.contains(ev.target)) return;
      if (i !== activeTab) activateTab(i);
    });
    close.addEventListener("click", () => closeTab(i));
    name.addEventListener("dblclick", () => beginTabRename(t, name));
    holder.appendChild(el);
  });
  showActiveTab();
}
const showActiveTab = () => $("tabs").querySelector(".active")?.scrollIntoView({ block: "nearest", inline: "nearest" });

function beginTabRename(t, nameEl) {
  const inp = document.createElement("input");
  inp.className = "stab-rename";
  inp.value = t.title || "";
  nameEl.replaceWith(inp);
  inp.focus();
  inp.select();
  let finished = false;
  const done = (save) => {
    if (finished) return;
    finished = true;
    if (save) { t.title = inp.value.trim(); autosave(); }
    renderTabStrip();
    if (!selection) renderInspector();
  };
  inp.addEventListener("keydown", (e) => {
    if (e.key === "Enter") done(true);
    else if (e.key === "Escape") done(false);
  });
  inp.addEventListener("blur", () => done(true));
}

// ---------------------------------------------------------------------------
// global baud rate (schematic-wide). UI = 1/baud; the PRBS source and the eye
// diagram both pull from here instead of carrying a per-instance unit interval.
// ---------------------------------------------------------------------------
function globalBaud() {
  const b = state.globals && state.globals.baud;
  return b > 0 ? b : DEFAULT_BAUD;
}
function globalUI() { return 1 / globalBaud(); }
// PDK process corner for every FET ("all" = overlay / optimize across all)
function globalCorner() { return (state.globals && state.globals.corner) || "tt"; }

// Make `state.globals.baud` authoritative. On a schematic that predates the
// global (or a fresh load), seed it from the first PRBS source's unit interval
// so legacy circuits keep their rate, then strip the now-vestigial per-instance
// `ui` so the global stays the sole source of truth.
function adoptGlobals(st) {
  st.globals = st.globals || {};
  if (!(st.globals.baud > 0)) {
    let baud = DEFAULT_BAUD;
    for (const inst of Object.values(st.instances || {})) {
      const ui = isPatternSrc(inst.type) ? (inst.settings || {}).ui : undefined;
      if (ui > 0) { baud = 1 / ui; break; }
    }
    st.globals.baud = baud;
  }
  for (const inst of Object.values(st.instances || {})) {
    if (isPatternSrc(inst.type) && inst.settings) delete inst.settings.ui;
  }
}

// mirror state -> top-bar input (skip while the user is mid-edit). fmtNum, not
// fmtSI: baud is an editable field that must round-trip through parseSI, so a
// fractional lane rate (10.3125 GBd) isn't collapsed to "10.3G" and corrupted.
function syncGlobalsUI() {
  const el = document.getElementById("glob-baud");
  if (el && document.activeElement !== el) el.value = fmtNum(globalBaud());
  const ce = document.getElementById("glob-corner");
  if (ce) ce.value = globalCorner();
}

function newId(type) {
  // subcircuit instances get an "X" refdes (X1.WG1 hierarchical naming); the
  // `port` boundary marker gets a "PORT" refdes on definition sheets
  const isSub = state.subcircuits && state.subcircuits[type];
  const prefix = ID_PREFIX[type] || (isSub ? "X" : type === "port" ? "PORT" : "U");
  let n = 1;
  while (sheet.instances[prefix + n]) n++;
  return prefix + n;
}

function freshProbeName() {
  let n = 1;
  while (sheet.probes.some((p) => p.name === "probe" + n)) n++;
  return "probe" + n;
}

function deleteSelection() {
  if (!selection || sheetReadOnly) return;
  const sel = selection, gone = new Set(selIds());
  commit(() => {
    if (sel.kind === "wire") sheet.wires.splice(sel.id, 1);
    else if (sel.kind === "probe") sheet.probes.splice(sel.id, 1);
    else {
      const owner = (ep) => ep.split(",")[0];
      for (const id of gone) delete sheet.instances[id];
      sheet.wires = sheet.wires.filter((w) => !gone.has(owner(w.from)) && !gone.has(owner(w.to)));
      sheet.probes = sheet.probes.filter((p) => !gone.has(owner(p.at)));
    }
    selection = null;
  });
  renderInspector();
}

// ---------------------------------------------------------------------------
// rendering
// ---------------------------------------------------------------------------
// the one value worth showing next to a part's name
function headlineValue(inst) {
  if (inst.type === "port") return inst.settings?.name || "?";   // boundary port name
  if (isPatternSrc(inst.type)) return `${fmtQty(globalUI(), "s")} UI`;   // from the baud rate
  const spec = catEntry(inst.type)?.params.find((p) => p.name === HEADLINE_PARAM[inst.type]);
  const v = spec && (inst.settings?.[spec.name] ?? spec.default);
  return v === undefined ? "" : typeof v === "string" ? v : fmtQty(+v, spec.unit || "");
}

// push the pan/zoom onto the drawing, its grid and the zoom readout
function applyView() {
  $("viewport").setAttribute("transform", `translate(${view.x},${view.y}) scale(${view.k})`);
  // thin the dots out as you zoom away, so the grid never turns to fog
  const step = view.k < 0.35 ? 4 : view.k < 0.7 ? 2 : 1;
  $("grid").setAttribute("patternTransform",
    `translate(${view.x},${view.y}) scale(${view.k * step})`);
  $("grid").firstElementChild.setAttribute("r", (0.9 / (view.k * step)).toFixed(3));
  $("zoom-label").textContent = `${Math.round(view.k * 100)}%`;
}

function render() {
  syncGlobalsUI();
  syncSubcircuitSymbols();
  if (paletteKey() !== shownPalette) buildPalette();
  renderCrumb();
  layers.notes.innerHTML = "";
  layers.comps.innerHTML = "";
  layers.wires.innerHTML = "";
  layers.probes.innerHTML = "";
  applyView();
  $("canvas-empty").hidden = !!Object.keys(sheet.instances).length;
  $("btn-undo").disabled = !undoStack.length;
  $("btn-redo").disabled = !redoStack.length;
  const picked = new Set(selIds());

  // --- notes (render-only text annotations, painted behind the circuit) -----
  for (const note of sheet.notes || []) renderNote(note);

  // wired-port + junction bookkeeping
  const useCount = {};
  for (const w of sheet.wires) {
    useCount[w.from] = (useCount[w.from] || 0) + 1;
    useCount[w.to] = (useCount[w.to] || 0) + 1;
  }

  // --- wires ---------------------------------------------------------------
  sheet.wires.forEach((w, i) => {
    const a = pinPos(sheet.instances[w.from.split(",")[0]], w.from.split(",")[1]);
    const b = pinPos(sheet.instances[w.to.split(",")[0]], w.to.split(",")[1]);
    if (!a || !b) return;   // endpoint pin gone (e.g. a definition's port renamed)
    const [x1, y1] = a, [x2, y2] = b;
    const dom = pinDomain(sheet.instances[w.from.split(",")[0]], w.from.split(",")[1]);
    const d = wirePath(x1, y1, x2, y2, dom);
    const g = document.createElementNS(svg.namespaceURI, "g");
    g.dataset.wire = i;
    g.innerHTML = `
      <path class="wire-hit" d="${d}"/>
      <path class="wire ${dom} ${selection?.kind === "wire" && selection.id === i ? "selected" : ""}" d="${d}"/>`;
    g.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;       // right/middle click: leave for contextmenu
      ev.stopPropagation();
      selection = { kind: "wire", id: i };
      renderInspector(); render();
    });
    layers.wires.appendChild(g);
  });

  // --- components ----------------------------------------------------------
  for (const [id, inst] of Object.entries(sheet.instances)) {
    const sym = S[inst.type];
    if (!sym) continue;
    const compClass = "comp" +
      (picked.has(id) ? " selected" : "");
    const g = document.createElementNS(svg.namespaceURI, "g");
    g.setAttribute("class", compClass);
    g.dataset.id = id;
    g.setAttribute("transform", compTransform(inst, sym));
    // Transparent bounding-box rect so the whole symbol is clickable, not just
    // its stroked lines (mirrors the `.wire-hit` fat-stroke trick for wires).
    // Drawn first → sits beneath the glyph and the later-appended port circles,
    // so ports still win the click while empty interior space selects the body.
    g.innerHTML =
      `<rect class="comp-hit" x="-4" y="-4" width="${sym.w + 8}" height="${sym.h + 8}" rx="5"/>`
      + sym.draw();

    // Text (refdes/value/pin labels) lives in a separate, un-transformed
    // overlay so it always renders upright and unmirrored, positioned by
    // transforming its anchor through the same flip+rotate as the body. It
    // carries the same `comp`/`selected` class as the body group so the
    // `.comp text` / `.comp .refdes` fills apply — without it the labels fall
    // back to SVG-default black and vanish against the dark canvas.
    const labels = document.createElementNS(svg.namespaceURI, "g");
    labels.setAttribute("class", compClass);
    labels.style.pointerEvents = "none";
    let ltext = "";
    if (!sym.hideRef) {
      const valTxt = headlineValue(inst);
      const [wx, wy] = labelPos(inst, sym);
      ltext += `<text class="refdes" x="${wx}" y="${wy - 11}">${escapeHtml(id)}</text>
        <text class="val" x="${wx}" y="${wy + 1}">${escapeHtml(valTxt)}</text>`;
    }
    // pin labels for multiport symbols: offset each label away from the
    // (transform-invariant) component centre so it stays clear of the body
    if (sym.pinLabels) {
      const ccx = inst.x + sym.w / 2, ccy = inst.y + sym.h / 2;
      for (const pn of Object.keys(sym.pins)) {
        const [px, py] = localToWorld(inst, sym, ...sym.pins[pn]);
        const dx = px - ccx, dy = py - ccy;
        const len = Math.hypot(dx, dy) || 1;
        const ex = px + (dx / len) * 7, ey = py + (dy / len) * 7 + 3;
        const anchor = dx > 2 ? "start" : dx < -2 ? "end" : "middle";
        const wired = useCount[`${id},${pn}`] > 0 ? " wired" : "";
        ltext += `<text class="pin-lab${wired}" x="${ex}" y="${ey}" text-anchor="${anchor}">${pn}</text>`;
      }
    }
    labels.innerHTML = ltext;

    // ports (drawn inside the rotated group at local coords)
    for (const pn of Object.keys(sym.pins)) {
      const [px, py] = sym.pins[pn];
      const dom = pinDomain(inst, pn);
      const wired = useCount[`${id},${pn}`] > 0;
      const c = document.createElementNS(svg.namespaceURI, "circle");
      c.setAttribute("cx", px); c.setAttribute("cy", py); c.setAttribute("r", 4);
      c.setAttribute("class", `port ${dom}${wired ? " wired" : ""}`);
      // the visible dot is small: a larger ring around it takes the pointer
      const hit = document.createElementNS(svg.namespaceURI, "circle");
      hit.setAttribute("cx", px); hit.setAttribute("cy", py); hit.setAttribute("r", 8);
      hit.setAttribute("class", "port-hit");
      hit.dataset.ep = `${id},${pn}`;
      hit.addEventListener("mousedown", (ev) => {
        if (ev.button !== 0) return;     // right/middle click: leave for contextmenu
        ev.stopPropagation();
        onPortMouseDown(`${id},${pn}`);
      });
      hit.addEventListener("mouseup", (ev) => {
        if (mode.kind === "wire" && mode.from !== `${id},${pn}`) {
          ev.stopPropagation();
          finishWire(`${id},${pn}`);
        }
      });
      g.appendChild(hit);
      g.appendChild(c);
    }

    g.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;       // right/middle click: leave for contextmenu
      if (ev.target.classList.contains("port-hit")) return;
      // In place/wire/probe modes let the event bubble to the svg handler so you
      // can still drop a new component (or route) over an existing symbol's now
      // fully-clickable bounding box, instead of the click being swallowed here.
      if (mode.kind === "probe" || mode.kind === "wire" || mode.kind === "place") return;
      ev.stopPropagation();
      const have = selIds();
      if (ev.shiftKey) {                 // add to / take out of the selection
        selectInsts(have.includes(id) ? have.filter((q) => q !== id) : have.concat(id));
        return;
      }
      const ids = have.includes(id) ? have : [id];
      if (!sheetReadOnly) {
        const [wx, wy] = toWorld(ev);
        mode = { kind: "drag", id, ids, wx, wy, moved: false, snapshot: JSON.stringify(state),
                 from: ids.map((q) => [sheet.instances[q].x, sheet.instances[q].y]) };
      }
      selectInsts(ids);
    });
    // double-click a subcircuit instance to descend into its definition
    if (catEntry(inst.type)?.isSubcircuit) {
      g.addEventListener("dblclick", (ev) => {
        ev.stopPropagation();
        descendInto(inst.type);
      });
    }
    layers.comps.appendChild(g);
    layers.comps.appendChild(labels);
  }

  // --- junction dots ---------------------------------------------------------
  for (const [ep, n] of Object.entries(useCount)) {
    if (n < 2) continue;
    const [id, pin] = ep.split(",");
    const inst = sheet.instances[id];
    if (!inst) continue;
    const pos = pinPos(inst, pin);
    if (!pos) continue;
    const [x, y] = pos;
    const dom = pinDomain(inst, pin);
    const c = document.createElementNS(svg.namespaceURI, "circle");
    c.setAttribute("cx", x); c.setAttribute("cy", y); c.setAttribute("r", 3.2);
    c.setAttribute("class", `junction ${dom}`);
    c.style.pointerEvents = "none";
    layers.wires.appendChild(c);
  }

  // --- probes -----------------------------------------------------------------
  const tags = probeTags();
  sheet.probes.forEach((p, i) => {
    if (!tags[i]) return;
    const { x, y, dir, up, bx, by, w } = tags[i], hue = traceInk(p.color);
    const g = document.createElementNS(svg.namespaceURI, "g");
    g.dataset.probe = i;
    g.setAttribute("class", "probe-flag" +
      (selection?.kind === "probe" && selection.id === i ? " selected" : "") +
      (p.hide ? " hidden-probe" : ""));
    // a tag in the trace's colour, so the plot's legend can be read off the canvas
    g.innerHTML = `
      <line x1="${x}" y1="${y}" x2="${x + 9 * dir}" y2="${y + 15 * up}" stroke="${hue}" stroke-width="1.5"/>
      <rect x="${bx}" y="${by}" width="${w}" height="16" rx="4" fill="${hue}"/>
      <text x="${bx + w / 2}" y="${by + 11.6}" text-anchor="middle">${escapeHtml(p.name)}</text>`;
    g.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;       // right/middle click: leave for contextmenu
      ev.stopPropagation();
      selection = { kind: "probe", id: i };
      renderInspector(); render();
    });
    layers.probes.appendChild(g);
  });

  updateSweepSelectors();
  updateRunCount();
  // the Learn panel re-applies its canvas spotlight + callouts (learn.js)
  if (typeof learnAfterRender === "function") learnAfterRender();
}

// the part's outline on the sheet, after its rotation and flip
function bodyBox(inst, sym) {
  const c = [[0, 0], [sym.w, 0], [0, sym.h], [sym.w, sym.h]].map(([x, y]) => localToWorld(inst, sym, x, y));
  const xs = c.map((p) => p[0]), ys = c.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}
const boxesHit = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];

// Where a part's name goes. The text stays upright, so a turned part would run
// through its own label: that one moves to the part's right.
function labelPos(inst, sym) {
  const [x, y] = localToWorld(inst, sym, ...(sym.label || [0, -6]));
  if (!inst.rot && !inst.flip) return [x, y];
  const b = bodyBox(inst, sym);
  return boxesHit([x, y - 20, x + 24, y + 2], b) ? [b[2] + 6, (b[1] + b[3]) / 2 + 5] : [x, y];
}

// Name tags for the sheet's probes: above the port and leaning away from its
// part, or whichever other corner is clear of labels, parts and earlier tags.
function probeTags() {
  const taken = [];
  for (const [id, inst] of Object.entries(sheet.instances)) {
    const sym = S[inst.type];
    if (!sym) continue;
    taken.push(bodyBox(inst, sym));
    if (sym.hideRef) continue;
    const [x, y] = labelPos(inst, sym);
    taken.push([x, y - 20, x + 6 * Math.max(id.length, headlineValue(inst).length), y + 2]);
  }
  return sheet.probes.map((p) => {
    const [id, pin] = p.at.split(","), inst = sheet.instances[id];
    const pos = inst && pinPos(inst, pin);
    if (!pos) return null;
    const [x, y] = pos, w = p.name.length * 6 + 13;
    const away = x < inst.x + S[inst.type].w / 2 - 1 ? -1 : 1;
    const spots = [[away, -1], [-away, -1], [away, 1], [-away, 1]].map(([dir, up]) => {
      const bx = dir > 0 ? x + 5 : x - 5 - w, by = up < 0 ? y - 31 : y + 15;
      return { x, y, dir, up, bx, by, w, box: [bx, by, bx + w, by + 16] };
    });
    const tag = spots.find((s) => !taken.some((b) => boxesHit(s.box, b))) || spots[0];
    taken.push(tag.box);
    return tag;
  });
}

// A note is a plain block of text: {x, y, title?, text|lines, w?}. Text is
// NOT auto-wrapped — author it as `lines` (array) or `text` with "\n" breaks.
// Render-only: pointer-events are off so notes never intercept schematic edits.
function renderNote(note) {
  const body = note.lines || String(note.text || "").split("\n");
  const rows = note.title ? [note.title, ...body] : body;
  const PAD = 9, LH = 15, FS = 11;
  const x = note.x || 0, y = note.y || 0;
  const head = note.title ? 1 : 0;
  const tspans = rows.map((s, i) => {
    const cls = note.title && i === 0 ? "note-title" : "note-line";
    const dy = i === 0 ? FS : LH;
    return `<tspan class="${cls}" x="${x}" dy="${dy}">${escapeHtml(s)}</tspan>`;
  }).join("");
  const g = document.createElementNS(svg.namespaceURI, "g");
  g.setAttribute("class", "note");
  g.style.pointerEvents = "none";
  g.innerHTML = `
    <text class="note-text" y="${y + PAD}">${tspans}</text>
    ${head ? "" : `<line class="note-rule" x1="${x}" x2="${x + 24}" y1="${y + 3}" y2="${y + 3}"/>`}`;
  layers.notes.appendChild(g);
}

function wirePath(x1, y1, x2, y2, dom) {
  if (dom === "optical") {
    const d = Math.max(40, Math.abs(x2 - x1) * 0.5);
    return `M ${x1} ${y1} C ${x1 + d} ${y1}, ${x2 - d} ${y2}, ${x2} ${y2}`;
  }
  const mx = snap((x1 + x2) / 2);
  return `M ${x1} ${y1} L ${mx} ${y1} L ${mx} ${y2} L ${x2} ${y2}`;
}

// ---------------------------------------------------------------------------
// interaction: wiring / placing / probing
// ---------------------------------------------------------------------------
function onPortMouseDown(ep) {
  if (sheetReadOnly) return;
  if (mode.kind === "probe") {
    const name = freshProbeName();
    const color = PROBE_COLORS[sheet.probes.length % PROBE_COLORS.length];
    commit(() => sheet.probes.push({ name, at: ep, color }));
    setHint(`Placed ${name}. Click another port, or press Esc.`);
    return;
  }
  if (mode.kind === "wire") {
    if (mode.from !== ep) finishWire(ep);
    return;
  }
  startWire(ep);
}

function startWire(ep) {
  mode = { kind: "wire", from: ep };
  syncMode();
  setHint("Click another port to connect. Esc cancels.");
}

// reflect the active tool on the canvas (cursor, lit ports) and its toolbar
function syncMode() {
  const k = mode.kind;
  svg.dataset.mode = k;
  if (k === "wire") {
    const [id, pin] = mode.from.split(",");
    const inst = sheet.instances[id];
    // ground takes either domain, so nothing dims when wiring from it
    svg.dataset.wire = inst?.type === "ground" ? "" : pinDomain(inst, pin);
  } else delete svg.dataset.wire;
  document.querySelectorAll("#canvas-tools [data-tool]").forEach((b) => b.classList.toggle("on",
    b.dataset.tool === (k === "probe" ? "probe" : k === "place"
      ? (mode.type === "ground" ? "ground" : "") : "select")));
}

function armProbe() {
  if (sheetReadOnly) return;
  disarm();
  mode = { kind: "probe" };
  syncMode();
  setHint("Click a port to probe it. Esc when done.");
}

function finishWire(ep) {
  const from = mode.from;
  const dFrom = pinDomain(sheet.instances[from.split(",")[0]], from.split(",")[1]);
  const dTo = pinDomain(sheet.instances[ep.split(",")[0]], ep.split(",")[1]);
  const isGnd = (e) => sheet.instances[e.split(",")[0]].type === "ground";
  if (dFrom !== dTo && !isGnd(from) && !isGnd(ep)) {
    setHint(`An ${dFrom} port cannot connect to an ${dTo} one. Bridge them with a photodiode or a modulator.`, true);
    return;
  }
  const dup = sheet.wires.some((w) =>
    (w.from === from && w.to === ep) || (w.from === ep && w.to === from));
  mode = { kind: "idle" };
  syncMode();
  layers.tool.innerHTML = "";
  if (!dup) commit(() => sheet.wires.push({ from, to: ep }));
  setHint("");
}

function armPlacement(type) {
  if (sheetReadOnly) {
    setHint("Read-only view — built-in composite internals cannot be edited.", true);
    return;
  }
  mode = { kind: "place", type, rot: 0, flip: false };
  document.querySelectorAll(".pal-item").forEach((el) =>
    el.classList.toggle("armed", el.dataset.type === type));
  syncMode();
  setHint(`Click to place ${catEntry(type)?.label || type}. R rotates, F flips, Esc cancels.`);
}

function disarm() {
  mode = { kind: "idle" };
  layers.tool.innerHTML = "";
  document.querySelectorAll(".pal-item").forEach((el) => el.classList.remove("armed"));
  syncMode();
  setHint("");
}

// A tool's instructions sit above the toolbar while that tool is active;
// everything else that is said once goes to a toast.
function setHint(msg, isErr) {
  if (isErr) { toast(msg, { err: true }); return; }
  const tool = mode.kind === "place" || mode.kind === "wire" || mode.kind === "probe";
  $("canvas-hint").textContent = tool ? msg : "";
  if (msg && !tool) toast(msg);
}

// put the armed part down under the pointer and select it
function dropPart(ev) {
  const [wx, wy] = toWorld(ev);
  const { type, rot, flip } = mode, sym = S[type];
  const id = newId(type);
  selection = { kind: "inst", id };
  commit(() => {
    sheet.instances[id] = {
      type, x: snap(wx - sym.w / 2), y: snap(wy - sym.h / 2),
      rot, ...(flip ? { flip: true } : {}), settings: {},
    };
  });
  renderInspector();
}

// --- svg-level mouse handling -----------------------------------------------
svg.addEventListener("mousedown", (ev) => {
  // Middle mouse button pans from anywhere, regardless of the active tool. We
  // stash the prior mode so releasing the button drops you back into whatever
  // you were doing (placing, wiring, probing) instead of resetting to idle.
  if (ev.button === 1) {
    ev.preventDefault();                 // suppress the browser's autoscroll
    if (mode.kind === "drag") return;    // don't hijack an in-progress drag
    mode = {
      kind: "pan", sx: ev.clientX, sy: ev.clientY, ox: view.x, oy: view.y,
      prev: mode.kind === "pan" ? { kind: "idle" } : mode,
    };
    return;
  }
  if (ev.button !== 0) return;           // right click: leave for contextmenu
  if (mode.kind === "place") {
    dropPart(ev);
    if (!ev.shiftKey) disarm();
    return;
  }
  if (mode.kind === "wire" || mode.kind === "probe") return;
  document.activeElement?.blur?.();
  if (ev.shiftKey) {                     // drag out an area to select
    const [x, y] = toWorld(ev);
    mode = { kind: "marquee", x, y, had: selIds() };
    return;
  }
  // background: pan + deselect
  selection = null;
  renderInspector();
  mode = { kind: "pan", sx: ev.clientX, sy: ev.clientY, ox: view.x, oy: view.y };
  render();
});

svg.addEventListener("mousemove", (ev) => {
  pointer = toWorld(ev);                  // track pointer for paste placement
  if (mode.kind === "pan") {
    view.x = mode.ox + ev.clientX - mode.sx;
    view.y = mode.oy + ev.clientY - mode.sy;
    view.fit = false;
    svg.classList.add("panning");
    applyView();
    return;
  }
  if (mode.kind === "marquee") {
    const [wx, wy] = pointer;
    const x0 = Math.min(wx, mode.x), y0 = Math.min(wy, mode.y);
    const x1 = Math.max(wx, mode.x), y1 = Math.max(wy, mode.y);
    layers.tool.innerHTML = `<rect class="marquee" x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}"/>`;
    const hit = Object.entries(sheet.instances).filter(([, q]) => {
      const sym = S[q.type];
      if (!sym) return false;
      // a quarter turn swaps the box's sides about its centre
      const turned = (q.rot || 0) % 180 !== 0;
      const w = turned ? sym.h : sym.w, h = turned ? sym.w : sym.h;
      const cx = q.x + sym.w / 2, cy = q.y + sym.h / 2;
      return cx + w / 2 > x0 && cx - w / 2 < x1 && cy + h / 2 > y0 && cy - h / 2 < y1;
    }).map(([id]) => id);
    const ids = [...new Set([...mode.had, ...hit])];
    if (ids.join() !== selIds().join()) selectInsts(ids);
    return;
  }
  if (mode.kind === "drag") {
    const [wx, wy] = pointer;
    const dx = snap(wx - mode.wx), dy = snap(wy - mode.wy);
    const lead = sheet.instances[mode.ids[0]], [x0, y0] = mode.from[0];
    if (x0 + dx === lead.x && y0 + dy === lead.y) return;
    if (!mode.moved) { undoStack.push(mode.snapshot); redoStack = []; mode.moved = true; }
    mode.ids.forEach((id, i) => {
      sheet.instances[id].x = mode.from[i][0] + dx;
      sheet.instances[id].y = mode.from[i][1] + dy;
    });
    render();
    return;
  }
  if (mode.kind === "place") {
    const [wx, wy] = toWorld(ev);
    const sym = S[mode.type];
    const ghost = {
      x: snap(wx - sym.w / 2), y: snap(wy - sym.h / 2),
      rot: mode.rot, flip: mode.flip,
    };
    layers.tool.innerHTML =
      `<g opacity="0.5" transform="${compTransform(ghost, sym)}">${sym.draw()}</g>`;
    return;
  }
  if (mode.kind === "wire") {
    const [wx, wy] = toWorld(ev);
    const from = mode.from;
    const inst = sheet.instances[from.split(",")[0]];
    const p0 = pinPos(inst, from.split(",")[1]);
    if (!p0) return;
    const [x1, y1] = p0;
    const dom = pinDomain(inst, from.split(",")[1]);
    layers.tool.innerHTML =
      `<path class="wire ghost ${dom}" d="${wirePath(x1, y1, wx, wy, dom)}"/>`;
  }
});

window.addEventListener("mouseup", (ev) => {
  svg.classList.remove("panning");
  if (mode.kind === "place" && mode.dragged) {   // dragged in from the parts list
    if (svg.contains(ev.target)) dropPart(ev);
    disarm();
    return;
  }
  if (mode.kind === "marquee") { layers.tool.innerHTML = ""; mode = { kind: "idle" }; return; }
  if (mode.kind === "pan" || mode.kind === "drag") {
    const was = mode;
    mode = mode.prev || { kind: "idle" };
    if (was.kind === "drag" && was.moved) autosave();
    // a plain click on one part of a group narrows the selection to it
    else if (was.kind === "drag" && was.ids.length > 1) selectInsts([was.id]);
  }
});

function zoomAt(mx, my, factor) {
  const k2 = Math.min(4, Math.max(0.15, view.k * factor));
  view.x = mx - (mx - view.x) * (k2 / view.k);
  view.y = my - (my - view.y) * (k2 / view.k);
  view.k = k2;
  view.fit = false;
  applyView();
}
function zoomBy(factor) {
  const r = svg.getBoundingClientRect();
  zoomAt(r.width / 2, r.height / 2, factor);
}

// A mouse wheel zooms; two fingers on a trackpad pan and a pinch (which the
// browser reports as ctrl+wheel) zooms. A wheel moves in whole notches with
// nothing sideways, and the call is made once per gesture so that a fast
// trackpad flick cannot flip it halfway.
let wheelGesture = { t: 0, zoom: false };
svg.addEventListener("wheel", (ev) => {
  ev.preventDefault();
  const now = performance.now();
  if (now - wheelGesture.t > 180) {
    const notch = Math.abs(ev.wheelDeltaY || 0);
    wheelGesture.zoom = ev.deltaMode !== 0
      || (ev.deltaX === 0 && notch >= 120 && notch % 120 === 0);
  }
  wheelGesture.t = now;
  if (ev.ctrlKey || ev.metaKey || wheelGesture.zoom) {
    const r = svg.getBoundingClientRect();
    const dy = ev.deltaMode ? ev.deltaY * 33 : ev.deltaY;
    zoomAt(ev.clientX - r.left, ev.clientY - r.top, Math.exp(-dy * (ev.ctrlKey ? 0.01 : 0.0015)));
  } else {
    view.x -= ev.deltaX;
    view.y -= ev.deltaY;
    view.fit = false;
    applyView();
  }
}, { passive: false });

// ---------------------------------------------------------------------------
// custom right-click context menu
//
// Replaces the browser's default menu over the schematic canvas with an
// application menu whose entries depend on what sits under the cursor
// (component / wire / probe / port / empty canvas). The native menu is left
// intact everywhere else (toolbar, inspector, text inputs) so ordinary
// copy/paste still works. render() tags each element with a data-* attribute
// (data-id / data-wire / data-probe / a port's data-ep) which is how we map a
// click back to a schematic object.
// ---------------------------------------------------------------------------
let ctxMenuEl = null;

function closeContextMenu() {
  if (ctxMenuEl) { ctxMenuEl.remove(); ctxMenuEl = null; }
  window.removeEventListener("mousedown", onCtxOutside, true);
  window.removeEventListener("wheel", closeContextMenu, true);
  window.removeEventListener("blur", closeContextMenu);
}
function onCtxOutside(ev) {
  if (ctxMenuEl && !ctxMenuEl.contains(ev.target)) closeContextMenu();
}

function showContextMenu(clientX, clientY, items) {
  closeContextMenu();
  const menu = document.createElement("div");
  menu.className = "ctx-menu";
  for (const it of items) {
    if (it.sep) { menu.appendChild(Object.assign(
      document.createElement("div"), { className: "ctx-sep" })); continue; }
    if (it.header) {
      const h = document.createElement("div");
      h.className = "ctx-header";
      h.textContent = it.header;
      menu.appendChild(h);
      continue;
    }
    const b = document.createElement("button");
    b.type = "button";
    b.className = "ctx-item" + (it.danger ? " danger" : "");
    b.disabled = !!it.disabled;
    b.innerHTML = `<span>${escapeHtml(it.label)}</span>` +
      (it.hint ? `<span class="ctx-key">${escapeHtml(keyText(it.hint))}</span>` : "");
    if (!it.disabled) b.addEventListener("click", () => {
      closeContextMenu();
      it.action();
    });
    menu.appendChild(b);
  }
  // measure off-screen, then clamp so the menu stays inside the viewport
  menu.style.visibility = "hidden";
  document.body.appendChild(menu);
  const r = menu.getBoundingClientRect();
  const x = Math.max(4, Math.min(clientX, window.innerWidth - r.width - 4));
  const y = Math.max(4, Math.min(clientY, window.innerHeight - r.height - 4));
  menu.style.left = x + "px";
  menu.style.top = y + "px";
  menu.style.visibility = "visible";
  ctxMenuEl = menu;
  window.addEventListener("mousedown", onCtxOutside, true);
  window.addEventListener("wheel", closeContextMenu, true);
  window.addEventListener("blur", closeContextMenu);
}

$("canvas-wrap").addEventListener("contextmenu", (ev) => {
  ev.preventDefault();
  // right-click during an in-progress gesture just cancels it
  if (mode.kind === "place" || mode.kind === "wire" || mode.kind === "probe") {
    disarm();
    setHint("");
    render();
    return;
  }
  const t = ev.target;
  const portEl = t.closest?.("[data-ep]");
  if (portEl?.dataset.ep) return showContextMenu(ev.clientX, ev.clientY, portMenu(portEl.dataset.ep));
  const probeEl = t.closest?.("[data-probe]");
  if (probeEl) return showContextMenu(ev.clientX, ev.clientY, probeMenu(+probeEl.dataset.probe));
  const compEl = t.closest?.("[data-id]");
  if (compEl) return showContextMenu(ev.clientX, ev.clientY, compMenu(compEl.dataset.id));
  const wireEl = t.closest?.("[data-wire]");
  if (wireEl) return showContextMenu(ev.clientX, ev.clientY, wireMenu(+wireEl.dataset.wire));
  showContextMenu(ev.clientX, ev.clientY, canvasMenu());
});

function compMenu(id) {
  const inst = sheet.instances[id];
  if (!inst) return canvasMenu();
  if (!selIds().includes(id)) selectInsts([id]);   // act on the group it is part of
  const n = selIds().length;
  return [
    { header: n > 1 ? `${n} parts` : `${id}, ${catEntry(inst.type)?.label || inst.type}` },
    ...(catEntry(inst.type)?.isSubcircuit && n === 1
      ? [{ label: "Open subcircuit", hint: "Double-click", action: () => descendInto(inst.type) }] : []),
    { label: "Rotate", hint: "R", action: () => rotateSelected() },
    { label: "Flip horizontal", hint: "F", action: () => flipSelected(false) },
    { label: "Flip vertical", hint: "⇧F", action: () => flipSelected(true) },
    { sep: true },
    { label: "Duplicate", hint: "⌘D", action: duplicateSelection },
    { label: "Copy", hint: "⌘C", action: copySelection },
    { label: "Paste", hint: "⌘V", disabled: !clipboard,
      action: () => { lastPastePos = null; pasteClipboard(); } },
    { sep: true },
    { label: "Delete", hint: "Del", danger: true, action: deleteSelection },
  ];
}

function wireMenu(i) {
  return [
    { header: "Wire" },
    { label: "Delete wire", hint: "Del", danger: true,
      action: () => { selection = { kind: "wire", id: i }; deleteSelection(); } },
  ];
}

function probeMenu(i) {
  const p = sheet.probes[i];
  if (!p) return canvasMenu();
  return [
    { header: `Probe ${p.name}` },
    { label: p.hide ? "Show in plots" : "Hide from plots",
      action: () => commit(() => { p.hide = !p.hide; if (!p.hide) delete p.hide; }) },
    { label: "Rename…",
      action: () => { selection = { kind: "probe", id: i }; renderInspector(); render(); } },
    { sep: true },
    { label: "Delete probe", hint: "Del", danger: true,
      action: () => { selection = { kind: "probe", id: i }; deleteSelection(); } },
  ];
}

function portMenu(ep) {
  const [id, pin] = ep.split(",");
  const probed = sheet.probes.some((p) => p.at === ep);
  return [
    { header: `${id}.${pin}` },
    { label: "Start wire from here",
      action: () => startWire(ep) },
    { label: probed ? "Already probed" : "Add probe here", disabled: probed,
      action: () => addProbeAt(ep) },
  ];
}

function canvasMenu() {
  const empty = !Object.keys(sheet.instances).length;
  return [
    { label: "Run simulation", hint: "⌘↩", disabled: !!runAbort, action: () => runSim() },
    { sep: true },
    { label: "Fit to view", hint: "0", disabled: empty, action: zoomToFit },
    { label: "Select all", hint: "⌘A", disabled: empty,
      action: () => selectInsts(Object.keys(sheet.instances)) },
    { sep: true },
    { label: "Paste", hint: "⌘V", disabled: !clipboard,
      action: () => { lastPastePos = null; pasteClipboard(); } },
    { sep: true },
    { label: "Undo", hint: "⌘Z", disabled: !undoStack.length, action: () => undo() },
    { label: "Redo", hint: "⇧⌘Z", disabled: !redoStack.length, action: () => redo() },
  ];
}

// --- clipboard (copy/paste of components) ----------------------------------
// The clipboard holds detached deep copies of the selected instances and the
// wires that run between them. Copy/paste is internal to the page (no system
// clipboard).
function copyOf(ids) {
  const inside = (ep) => ids.includes(ep.split(",")[0]);
  return JSON.parse(JSON.stringify({
    items: Object.fromEntries(ids.map((id) => [id, sheet.instances[id]])),
    wires: sheet.wires.filter((w) => inside(w.from) && inside(w.to)) }));
}

function copySelection() {
  const ids = selIds();
  if (!ids.length) return;
  clipboard = copyOf(ids);
  lastPastePos = null;                    // next paste drops at the pointer
  setHint(ids.length > 1 ? `Copied ${ids.length} parts` : `Copied ${ids[0]}`);
}

// add a copyOf() payload shifted by (dx, dy), under fresh names, and select it
function insertCopy(src, dx, dy) {
  const names = {};
  commit(() => {
    for (const [id, inst] of Object.entries(src.items)) {
      const nid = names[id] = newId(inst.type);
      sheet.instances[nid] = { ...JSON.parse(JSON.stringify(inst)),
                               x: snap(inst.x + dx), y: snap(inst.y + dy) };
    }
    const move = (ep) => { const [id, pin] = ep.split(","); return `${names[id]},${pin}`; };
    for (const w of src.wires) sheet.wires.push({ from: move(w.from), to: move(w.to) });
  });
  selectInsts(Object.values(names));
}

// paste centred on the pointer the first time, then cascading down-right so
// repeated pastes don't stack
function pasteClipboard() {
  if (!clipboard || sheetReadOnly) return;
  const items = Object.values(clipboard.items).filter((i) => S[i.type]);
  if (!items.length) return;
  const mid = (lo, size) => {
    const a = Math.min(...items.map((i) => i[lo]));
    return (a + Math.max(...items.map((i) => i[lo] + S[i.type][size]))) / 2;
  };
  let d = lastPastePos ? { x: lastPastePos.x + 20, y: lastPastePos.y + 20 }
    : pointer ? { x: pointer[0] - mid("x", "w"), y: pointer[1] - mid("y", "h") } : { x: 20, y: 20 };
  insertCopy(clipboard, d.x, d.y);
  lastPastePos = d;
}

function duplicateSelection() {
  const ids = selIds();
  if (ids.length && !sheetReadOnly) insertCopy(copyOf(ids), 20, 20);
}

// place a probe at a specific endpoint (mirrors probe-mode placement)
function addProbeAt(ep) {
  if (sheet.probes.some((p) => p.at === ep)) return;
  const name = freshProbeName();
  const color = PROBE_COLORS[sheet.probes.length % PROBE_COLORS.length];
  commit(() => sheet.probes.push({ name, at: ep, color }));
}

// select a part and bring it on screen
function revealInstance(id) {
  const inst = sheet.instances[id], sym = inst && S[inst.type];
  if (!sym) return;
  const r = svg.getBoundingClientRect();
  const cx = inst.x + sym.w / 2, cy = inst.y + sym.h / 2;
  const sx = view.x + cx * view.k, sy = view.y + cy * view.k;
  if (sx < 60 || sy < 60 || sx > r.width - 60 || sy > r.height - 100) {
    view.x = r.width / 2 - cx * view.k;
    view.y = r.height / 2 - cy * view.k;
    view.fit = false;
  }
  selectInsts([id]);
}

function toggleNotes() {
  const off = document.body.classList.toggle("no-notes");
  $("btn-notes").classList.toggle("on", !off);
  if (view.fit) zoomToFit();
}

// --- keyboard -----------------------------------------------------------------
window.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && ctxMenuEl) { closeContextMenu(); return; }
  if (modalOpen()) return;
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  const mod = ev.metaKey || ev.ctrlKey;
  if (mod && ev.key === "z" && !ev.shiftKey) { ev.preventDefault(); undo(); return; }
  if (mod && (ev.key === "y" || (ev.key === "z" && ev.shiftKey))) { ev.preventDefault(); redo(); return; }
  if (mod && ev.key === "s") { ev.preventDefault(); saveJSON(); return; }
  if (mod && ev.key === "c" && !ev.shiftKey) {
    if (!window.getSelection().isCollapsed) return;   // let native text copy run
    ev.preventDefault(); copySelection(); return;
  }
  if (mod && ev.key === "v" && !ev.shiftKey) { ev.preventDefault(); pasteClipboard(); return; }
  if (mod && ev.key === "x" && selIds().length) { ev.preventDefault(); copySelection(); deleteSelection(); return; }
  if (mod && ev.key === "d") { ev.preventDefault(); duplicateSelection(); return; }
  if (mod && ev.key === "a") { ev.preventDefault(); selectInsts(Object.keys(sheet.instances)); return; }
  if (mod && ev.key === "Enter") {
    // a flow: Shift = from the selected step, Alt = that step only
    ev.preventDefault(); runSim(ev.shiftKey ? "from" : ev.altKey ? "only" : "all");
    return;
  }
  if (mod) return;                       // leave the browser's own shortcuts alone
  switch (ev.key) {
    case "Escape":
      if (mode.kind !== "idle") { disarm(); render(); }
      else if (runAbort) stopSim();
      else if (selection) { selection = null; renderInspector(); render(); }
      break;
    case "ArrowLeft": case "ArrowRight": case "ArrowUp": case "ArrowDown": {
      const ids = selIds();
      if (!ids.length) break;
      ev.preventDefault();
      const dx = { ArrowLeft: -GRID, ArrowRight: GRID }[ev.key] || 0;
      const dy = { ArrowUp: -GRID, ArrowDown: GRID }[ev.key] || 0;
      commit(() => ids.forEach((id) => { sheet.instances[id].x += dx; sheet.instances[id].y += dy; }));
      break;
    }
    case "0": zoomToFit(); break;
    case "1": zoomBy(1 / view.k); break;
    case "+": case "=": zoomBy(1.25); break;
    case "-": zoomBy(0.8); break;
    case "n": case "N": toggleNotes(); break;
    case "e": case "E": ev.preventDefault(); showLibrary(); break;
    case "l": case "L": ev.preventDefault(); railShow("learn"); break;
    case "?": openShortcuts(); break;
    case "Delete": case "Backspace": ev.preventDefault(); deleteSelection(); break;
    case "r": case "R":
      if (mode.kind === "place") { mode.rot = (mode.rot + 90) % 360; }
      else rotateSelected();
      break;
    case "f": case "F":
      // horizontal flip; Shift+F flips vertically (= h-flip + 180 rotate)
      if (mode.kind === "place") {
        mode.flip = !mode.flip;
        if (ev.shiftKey) mode.rot = (mode.rot + 180) % 360;
      } else flipSelected(ev.shiftKey);
      break;
    case "p": case "P":
      armProbe();
      break;
    case "i": case "I":
      // focus the components search box (preventDefault so "i" isn't typed in)
      ev.preventDefault();
      railShow("parts");
      $("palette-search").focus();
      break;
    case "g": case "G":
      if (CAT.ground) armPlacement("ground");
      break;
  }
});

// Turn or mirror the selection about its own centre. `place` maps an offset
// from that centre; `orient` updates one instance's rot/flip.
function transformSelection(place, orient) {
  const ids = selIds();
  if (!ids.length) return;
  const mid = ids.map((id) => {
    const inst = sheet.instances[id], sym = S[inst.type];
    return [inst.x + sym.w / 2, inst.y + sym.h / 2];
  });
  const span = (k) => (Math.min(...mid.map((m) => m[k])) + Math.max(...mid.map((m) => m[k]))) / 2;
  const cx = span(0), cy = span(1);
  commit(() => ids.forEach((id, i) => {
    const inst = sheet.instances[id], sym = S[inst.type];
    orient(inst);
    if (ids.length > 1) {
      const [dx, dy] = place(mid[i][0] - cx, mid[i][1] - cy);
      inst.x = snap(cx + dx - sym.w / 2);
      inst.y = snap(cy + dy - sym.h / 2);
    }
  }));
  renderInspector();
}

function rotateSelected() {
  transformSelection((x, y) => [-y, x], (inst) => { inst.rot = ((inst.rot || 0) + 90) % 360; });
}

// Mirror as seen on screen: a flip composed with the reversed rotation; the
// vertical mirror is the horizontal one turned half way round.
function flipSelected(vertical) {
  transformSelection((x, y) => (vertical ? [x, -y] : [-x, y]), (inst) => {
    inst.rot = (360 - (inst.rot || 0) + (vertical ? 180 : 0)) % 360;
    inst.flip = !inst.flip;
    if (!inst.flip) delete inst.flip;   // keep JSON clean when unset
  });
}

// ---------------------------------------------------------------------------
// Verilog-A source viewer (read-only modal)
// ---------------------------------------------------------------------------
function showVeriloga(type, path) {
  const m = openModal(`${modalHead(escapeHtml(path))}<pre class="modal-body" tabindex="0">Loading&hellip;</pre>`,
    "", "Verilog-A source");
  const pre = m.el.querySelector("pre");
  pre.focus();
  fetch("/api/veriloga?type=" + encodeURIComponent(type))
    .then((r) => r.json())
    .then((d) => { pre.textContent = d.ok ? d.source : `Could not load the source: ${d.error || "unknown error"}`; })
    .catch((e) => { pre.textContent = `Could not load the source: ${e}`; });
}

// ---------------------------------------------------------------------------
// inspector
// ---------------------------------------------------------------------------
/* IBIS-AMI blocks: one inspector row per settable .ami parameter of the
   chosen model (/api/ami_params), kept in sync with the block's raw
   `ami_params` overrides line, which holds only the values that differ from
   the model's defaults. Rows set away from their default are highlighted. */
const _amiDescribed = new Map();

function amiOverrides(text) {
  return String(text || "").split(/[\s,;]+/).filter((t) => t.includes("="))
    .map((t) => [t.slice(0, t.indexOf("=")), t.slice(t.indexOf("=") + 1)]);
}

const AMI_UNITS = [[/_db$/, "dB"], [/(_fp\d|_bw|_hz)$/, "Hz"], [/_ui$/, "UI"],
  [/_nv$/, "nV/\u221aHz"]];

async function fillAmiForm(body, inst, cat) {
  const box = body.querySelector("#insp-ami");
  if (!box) return;
  const model = inst.settings?.model
    ?? cat.params.find((p) => p.name === "model")?.default;
  let d = _amiDescribed.get(model);
  if (!d) {
    box.innerHTML = `<div class="insp-type">loading ${escapeHtml(model)} parameters&hellip;</div>`;
    try {
      d = await (await fetch(`/api/ami_params?model=${encodeURIComponent(model)}`)).json();
    } catch (e) {
      d = { ok: false, error: String(e) };
    }
    if (d.ok) _amiDescribed.set(model, d);
  }
  // the inspector moved on, or the block's model changed, while we waited
  const nowModel = inst.settings?.model
    ?? cat.params.find((p) => p.name === "model")?.default;
  if (!body.contains(box) || nowModel !== model) return;
  if (!d.ok) {
    box.innerHTML = `<div class="insp-type">${escapeHtml(d.error)}</div>`;
    return;
  }
  const cur = Object.fromEntries(amiOverrides(inst.settings?.ami_params));
  const byKey = Object.fromEntries(d.params.map((p) => [p.key, p]));
  const unknown = Object.keys(cur).filter((k) => !byKey[k]);
  let html = `<div class="insp-ami-head">${escapeHtml(model)} parameters</div>`;
  let group = null;
  for (const p of d.params) {
    if (p.group !== group) {
      group = p.group;
      if (group) html += `<div class="insp-ami-group">${escapeHtml(group)}</div>`;
    }
    const set = cur[p.key] !== undefined;
    const v = set ? cur[p.key] : p.default;
    const tip = escapeHtml(p.description + (p.min !== null && p.max !== null
      ? ` [${fmtNum(p.min)} .. ${fmtNum(p.max)}]` : "")
      + ` (default ${p.default})`);
    const unit = (AMI_UNITS.find(([re]) => re.test(p.key)) || [0, ""])[1];
    let field;
    if (p.choices || p.type === "Boolean") {
      const choices = p.choices || ["True", "False"];
      const opts = choices.map((c, i) => {
        const lab = p.tips && p.tips[i] ? `${c} \u2014 ${p.tips[i]}` : String(c);
        const sel = String(c).toLowerCase() === String(v).toLowerCase();
        return `<option value="${escapeHtml(c)}" ${sel ? "selected" : ""}>${escapeHtml(lab)}</option>`;
      }).join("");
      field = `<select data-ami="${escapeHtml(p.key)}">${opts}</select>`;
    } else {
      const num = p.type !== "String";
      // a Value-format parameter is fixed by the model: shown, not edited
      field = `<input data-ami="${escapeHtml(p.key)}" ${p.format === "Value" ? "disabled" : ""}
        value="${escapeHtml(num && isFinite(+v) ? fmtNum(+v) : v)}">`;
    }
    html += `<div class="insp-row${set ? " ami-set" : ""}" title="${tip}">
      <label>${escapeHtml(p.key)}</label>${field}<span class="unit">${unit}</span></div>`;
  }
  if (unknown.length) {
    html += `<div class="insp-type" style="color:var(--err)">not
      ${escapeHtml(model)} parameters: ${escapeHtml(unknown.join(", "))}</div>`;
  }
  box.innerHTML = html;

  const write = (key, value, el) => {
    if (sheetReadOnly) {
      setHint("Read-only view — built-in composite internals cannot be edited.", true);
      fillAmiForm(body, inst, cat);
      return;
    }
    const p = byKey[key];
    let val = value;
    let err = null;
    if (p.type === "String" && !p.choices) {
      if (/[\s,;=]/.test(val)) err = "may not contain spaces, commas, ';' or '='";
    } else if (!p.choices && p.type !== "Boolean") {
      val = parseSI(value);
      if (isNaN(val)) err = `${value} is not a number`;
      else if ((p.min !== null && val < p.min) || (p.max !== null && val > p.max)) {
        err = `${value} is outside [${fmtNum(p.min)} .. ${fmtNum(p.max)}]`;
      }
      if (p.type === "Integer") val = Math.round(val);
    }
    el.classList.toggle("bad", !!err);
    if (err) {
      setHint(`${key}: ${err}`, true);
      return;
    }
    const isDefault = typeof val === "number"
      ? val === Number(p.default)
      : String(val).toLowerCase() === String(p.default).toLowerCase();
    const pairs = amiOverrides(inst.settings?.ami_params);
    const at = pairs.findIndex(([k]) => k === key);
    if (isDefault) {
      if (at >= 0) pairs.splice(at, 1);
    } else if (at >= 0) {
      pairs[at][1] = String(val);
    } else {
      pairs.push([key, String(val)]);
    }
    const text = pairs.map(([k, x]) => `${k}=${x}`).join(" ");
    commit(() => {
      inst.settings = inst.settings || {};
      inst.settings.ami_params = text;
    });
    const line = body.querySelector('input[data-lparam="ami_params"]');
    if (line) line.value = text;
    fillAmiForm(body, inst, cat);
  };
  box.querySelectorAll("[data-ami]").forEach((el) => {
    el.addEventListener("change", () => write(el.dataset.ami, el.value, el));
    if (el.tagName === "INPUT") {
      el.addEventListener("keydown", (e) => { if (e.key === "Enter") el.blur(); });
    }
  });
}

// one editable parameter: name, field, unit. A row set away from its default
// is marked; clicking its name puts the default back.
function paramRow(p, inst) {
  const own = inst.settings?.[p.name];
  const v = own !== undefined ? own : p.default;
  const set = own !== undefined && String(own) !== String(p.default);
  const label = `<label title="${escapeHtml(p.name)}${set ? " (click to reset)" : ""}"
    ${set ? "data-reset" : ""} data-of="${p.name}">${escapeHtml(p.label)}</label>`;
  const cls = `insp-row${set ? " set" : ""}`;
  const unit = `<span class="unit">${prettyUnit(p.unit)}</span>`;
  if (p.kind === "enum")
    return `<div class="${cls}">${label}<select data-eparam="${p.name}">${(p.choices || []).map((c) =>
      `<option value="${c}" ${String(c) === String(v) ? "selected" : ""}>${c}</option>`).join("")}</select>${unit}</div>`;
  if (p.kind === "file")
    return `<div class="insp-row wide">${label}<button class="btn" data-upload="${p.name}">Upload&hellip;</button></div>
      <div class="insp-type">${v ? escapeHtml(String(v).replace(/^[0-9a-f]+_/, "")) : "No file yet"}</div>`;
  if (p.kind === "line")
    return `<div class="${cls}">${label}<input data-lparam="${p.name}" value="${escapeHtml(v)}" spellcheck="false"></div>`;
  if (p.kind === "text")
    return `<div class="insp-row wide">${label}<button class="btn" data-loadcsv="${p.name}">Load CSV&hellip;</button></div>
      <textarea data-tparam="${p.name}" rows="7" spellcheck="false">${escapeHtml(v)}</textarea>`;
  return `<div class="${cls}">${label}<input data-param="${p.name}" value="${fmtNum(+v)}">${unit}</div>`;
}

// open a file picker and hand its text over
function pickFile(accept, use) {
  const file = document.createElement("input");
  file.type = "file";
  file.accept = accept;
  file.onchange = async () => { if (file.files[0]) use(await file.files[0].text(), file.files[0].name); };
  file.click();
}
async function postJSON(url, body) {
  try {
    return await (await fetch(url, { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
  } catch (e) { return { ok: false, error: String(e) }; }
}

const orientButtons = () => `<div class="insp-btns">
  <button class="icon-btn" data-do="rot" title="Rotate (R)">${icon("rotate")}</button>
  <button class="icon-btn" data-do="fh" title="Flip horizontal (F)">${icon("flip-h")}</button>
  <button class="icon-btn" data-do="fv" title="Flip vertical (Shift+F)">${icon("flip-v")}</button>
  <button class="icon-btn" data-do="dup" title="Duplicate (Cmd+D)">${icon("copy")}</button>
  <button class="icon-btn" data-do="del" title="Delete (Del)">${icon("trash")}</button></div>`;
const BACK_BTN = `<button class="insp-back" data-do="back">${icon("back")}Circuit</button>`;

let inspShown = "";      // which selection the right column last switched for

function renderInspector() {
  schedulePushMirror();   // selection is part of the notebook-facing mirror
  const body = $("inspector-body");
  const key = selection ? JSON.stringify(selection) : "";
  if (key !== inspShown) {
    inspShown = key;
    setRightView(selection ? "inspect" : rightHome);
    $("inspector").scrollTop = 0;
  }
  if (!selection) {
    if (editingSubDef()) renderSubDefInspector(); else renderOutline(body);
    return;
  }
  if (selection.kind === "inst") renderPartInspector(body, selection.id);
  else if (selection.kind === "multi") {
    body.innerHTML = `${BACK_BTN}<div class="insp-title">${selIds().length} parts</div>${orientButtons()}
      ${selIds().map((id) => `<button class="out-row" data-inst="${escapeHtml(id)}"><span class="nm">${escapeHtml(id)}</span>
        <span class="sub">${escapeHtml(catEntry(sheet.instances[id].type)?.label || "")}</span></button>`).join("")}`;
  } else if (selection.kind === "wire") {
    const w = sheet.wires[selection.id];
    body.innerHTML = `${BACK_BTN}<div class="insp-title">Wire</div>
      <div class="insp-type">${escapeHtml(w.from.replace(",", "."))} to ${escapeHtml(w.to.replace(",", "."))}</div>
      <div class="row"><button class="btn danger" data-do="del">Delete wire</button></div>`;
  } else renderProbeInspector(body, sheet.probes[selection.id]);
}

$("inspector-body").addEventListener("click", (ev) => {
  const row = ev.target.closest("[data-inst], [data-probe-row]");
  const eye = ev.target.closest("[data-hide]");
  if (eye) {
    const p = sheet.probes[+eye.dataset.hide];
    commit(() => { if (p.hide) delete p.hide; else p.hide = true; });
    renderInspector();
    rerenderResults();
    return;
  }
  if (row) {
    if (row.dataset.inst) revealInstance(row.dataset.inst);
    else { selection = { kind: "probe", id: +row.dataset.probeRow }; renderInspector(); render(); }
    return;
  }
  const act = ev.target.closest("[data-do]")?.dataset.do;
  if (act === "back") { rightHome = "inspect"; selection = null; renderInspector(); render(); }
  if (act === "rot") rotateSelected();
  if (act === "fh") flipSelected(false);
  if (act === "fv") flipSelected(true);
  if (act === "dup") duplicateSelection();
  if (act === "del") deleteSelection();
});

// nothing selected: the circuit at a glance. Every row leads to its part.
function renderOutline(body) {
  const insts = Object.entries(sheet.instances).filter(([, i]) => i.type !== "ground");
  if (!insts.length) {
    body.innerHTML = `<div class="insp-title">Circuit</div><p class="note">Parts and probes are listed here once you place them.</p>`;
    return;
  }
  const probes = sheet.probes.map((p, i) => `<div class="out-row" data-probe-row="${i}" role="button" tabindex="0">
    <span class="swatch" style="background:${traceInk(p.color)}"></span><span class="nm">${escapeHtml(p.name)}</span>
    <span class="sub">${escapeHtml(p.at.replace(",", "."))}</span>
    <button class="icon-btn" data-hide="${i}" title="${p.hide ? "Show in plots" : "Hide from plots"}">${
      icon(p.hide ? "eye-off" : "eye")}</button></div>`).join("");
  body.innerHTML = `<div class="insp-title">${escapeHtml(tabTitle(tabs[activeTab] || {}))}</div>
    ${(sheet.notes || []).map((n) => `<details class="about"><summary>About this circuit</summary>
      <div>${escapeHtml((n.lines || String(n.text || "").split("\n")).join("\n"))}</div></details>`).join("")}
    <div class="out-h">Probes<span>${sheet.probes.length || ""}</span></div>
    ${probes || `<p class="note">Press P and click a port to record its signal.</p>`}
    <div class="out-h">Parts<span>${insts.length}</span></div>
    ${insts.map(([id, inst]) => `<button class="out-row" data-inst="${id}"><span class="nm">${id}</span>
      <span class="sub">${escapeHtml(catEntry(inst.type)?.label || inst.type)}</span>
      <span class="v">${escapeHtml(headlineValue(inst))}</span></button>`).join("")}`;
}

function renderPartInspector(body, id) {
  const inst = sheet.instances[id];
  const cat = catEntry(inst.type) || { params: [], doc: "", label: inst.type };
  body.innerHTML = `${BACK_BTN}
    <div class="insp-head"><input id="insp-rename" value="${id}" aria-label="Name" spellcheck="false"></div>
    <div class="insp-type">${escapeHtml(cat.label)}</div>
    ${orientButtons()}
    ${cat.isSubcircuit ? `<div class="row"><button class="btn" id="insp-open">Open subcircuit</button></div>` : ""}
    ${cat.params.map((p) => paramRow(p, inst)).join("")}
    ${cat.ami ? `<div id="insp-ami"></div>` : ""}
    ${cat.doc ? `<div class="insp-doc">${cat.doc.replace(/`([^`]+)`/g, "<code>$1</code>")}</div>` : ""}
    ${cat.veriloga ? `<div class="row"><button id="insp-va" class="text-btn" style="margin-left:-8px"
      title="${escapeHtml(cat.veriloga)}">${icon("code")}Verilog-A source</button></div>` : ""}`;
  renderMath(body.querySelector(".insp-doc"));

  const spec = (name) => cat.params.find((q) => q.name === name);
  const store = (name, val) => {
    commit(() => { (inst.settings = inst.settings || {})[name] = val; });
    // re-mark the row in place: a full redraw would drop the focus on its way
    // to the next field
    const lab = body.querySelector(`label[data-of="${name}"]`), p = spec(name);
    const set = String(val) !== String(p?.default);
    lab?.parentElement.classList.toggle("set", set);
    lab?.toggleAttribute("data-reset", set);
  };
  body.querySelectorAll("input[data-param]").forEach((inp) => {
    inp.addEventListener("change", () => {
      const name = inp.dataset.param, val = parseSI(inp.value);
      if (isNaN(val)) {
        setHint(`${inp.value} is not a number. Suffixes like 4n, 1.5u and 50G work.`, true);
        inp.value = fmtNum(+(inst.settings?.[name] ?? spec(name).default));
        return;
      }
      store(name, val);
      inp.value = fmtNum(val);
    });
  });
  body.querySelectorAll("select[data-eparam]").forEach((sel) => {
    sel.addEventListener("change", () => {
      const numeric = typeof (spec(sel.dataset.eparam).choices || [])[0] === "number";
      store(sel.dataset.eparam, numeric ? parseFloat(sel.value) : sel.value);
    });
  });
  body.querySelectorAll("input[data-lparam]").forEach((inp) =>
    inp.addEventListener("change", () => store(inp.dataset.lparam, inp.value.trim())));
  body.querySelectorAll("textarea[data-tparam]").forEach((ta) =>
    ta.addEventListener("change", () => store(ta.dataset.tparam, ta.value)));
  body.querySelectorAll("input").forEach((inp) =>
    inp.addEventListener("keydown", (e) => { if (e.key === "Enter") inp.blur(); }));
  body.querySelectorAll("label[data-of]").forEach((lab) => lab.addEventListener("click", () => {
    if (!lab.hasAttribute("data-reset")) return;
    commit(() => { delete inst.settings[lab.dataset.of]; });
    renderInspector();
  }));
  body.querySelectorAll("button[data-upload]").forEach((btn) => btn.addEventListener("click", () =>
    pickFile(".s2p,.s1p,.txt,.dat", async (content, name) => {
      const resp = await postJSON("/api/upload", { name, content });
      if (!resp.ok) { setHint(`Upload failed: ${resp.error}`, true); return; }
      store(btn.dataset.upload, resp.id);
      if (selection?.id === id) renderInspector();
    })));
  body.querySelectorAll("button[data-loadcsv]").forEach((btn) => btn.addEventListener("click", () =>
    pickFile(".csv,.txt,.dat", (text) => {
      // keep lines whose first two comma/space fields parse as numbers
      const rows = text.split(/\r?\n/).map((line) => {
        const cols = line.trim().split(/[,;\s]+/);
        return cols.length >= 2 && isFinite(+cols[0]) && isFinite(+cols[1]) ? `${cols[0]} ${cols[1]}` : null;
      }).filter(Boolean);
      if (!rows.length) { setHint("That file has no rows of two numbers (time, value).", true); return; }
      const ta = body.querySelector(`textarea[data-tparam="${btn.dataset.loadcsv}"]`);
      ta.value = rows.join("\n");
      ta.dispatchEvent(new Event("change"));
    })));
  if (cat.isSubcircuit) $("insp-open").onclick = () => descendInto(inst.type);
  if (cat.veriloga) $("insp-va").onclick = () => showVeriloga(inst.type, cat.veriloga);
  $("insp-rename").addEventListener("change", () => renameInstance(id, $("insp-rename").value));
  if (cat.ami) {
    // the raw overrides line and the model menu both redraw the form
    const refill = () => fillAmiForm(body, inst, cat);
    body.querySelector('input[data-lparam="ami_params"]')?.addEventListener("change", refill);
    body.querySelector('select[data-eparam="model"]')?.addEventListener("change", refill);
    refill();
  }
}

function renderProbeInspector(body, p) {
  const [pi, pp] = (p.at || "").split(",");
  const isOptical = pinDomain(sheet.instances[pi], pp) === "optical";
  const win = (id, label, key, ph) => `<div class="insp-row"><label for="${id}">${label}</label>
    <input id="${id}" placeholder="${ph}" value="${p[key] != null ? fmtSI(p[key]) : ""}"><span class="unit">s</span></div>`;
  body.innerHTML = `${BACK_BTN}
    <div class="insp-head"><span class="swatch" style="background:${traceInk(p.color)};width:14px;height:14px"></span>
      <input id="insp-pname" value="${p.name}" aria-label="Probe name" spellcheck="false"></div>
    <div class="insp-type">Probe at ${p.at.replace(",", ".")}</div>
    <div class="insp-row"><label for="insp-phide">Hide from plots</label>
      <input type="checkbox" id="insp-phide" ${p.hide ? "checked" : ""}></div>
    <p class="note">A hidden probe is still measured, so AC pairing and expressions keep working.</p>
    ${isOptical ? `<div class="insp-row"><label for="insp-pspec">Optical spectrum</label>
      <input type="checkbox" id="insp-pspec" ${p.spectrum ? "checked" : ""}></div>
      <p class="note">Adds a plot of |FFT(E)|&sup2; in dB against wavelength, centred on the laser carrier,
        next to the transient.</p>` : ""}
    ${isOptical && p.spectrum ? `${win("insp-pspec-start", "From", "specStart", "0")}
      ${win("insp-pspec-stop", "To", "specStop", "stop time")}
      <p class="note">The time span the FFT covers. Shorten it to leave out the turn-on transient.</p>` : ""}
    <div class="row"><button class="btn danger" data-do="del">Delete probe</button></div>`;
  $("insp-pname").addEventListener("change", () => {
    const name = $("insp-pname").value.trim();
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) {
      setHint("Probe names use letters, digits and _, starting with a letter.", true);
      $("insp-pname").value = p.name;
      return;
    }
    commit(() => { p.name = name; });
  });
  $("insp-pname").addEventListener("keydown", (e) => { if (e.key === "Enter") e.target.blur(); });
  $("insp-phide").addEventListener("change", () => {
    commit(() => { p.hide = $("insp-phide").checked; });
    rerenderResults();  // reflect immediately without a re-run
  });
  if (!isOptical) return;
  $("insp-pspec").addEventListener("change", () => {
    commit(() => {
      if ($("insp-pspec").checked) p.spectrum = true;
      // drop the window when the plot is turned off
      else { delete p.spectrum; delete p.specStart; delete p.specStop; }
    });
    renderInspector();   // show/hide the window inputs
  });
  if (!p.spectrum) return;
  // ok(v, other): reject a non-numeric/negative bound, or one that would
  // invert the window (start past stop, or stop before start).
  const bindWin = (elId, key, otherKey, ok) => $(elId).addEventListener("change", () => {
    const raw = $(elId).value.trim();
    if (raw === "") { commit(() => { delete p[key]; }); return; }
    const v = parseSI(raw);
    if (isNaN(v) || v < 0 || !ok(v, p[otherKey])) {   // restore prior value
      $(elId).value = p[key] != null ? fmtSI(p[key]) : ""; return;
    }
    commit(() => { p[key] = v; });
    $(elId).value = fmtSI(v);          // echo back canonicalised
  });
  bindWin("insp-pspec-start", "specStart", "specStop", (v, stop) => stop == null || v < stop);
  bindWin("insp-pspec-stop", "specStop", "specStart", (v, start) => start == null || v > start);
}

function renameInstance(oldId, newId_) {
  newId_ = newId_.trim();
  if (newId_ === oldId) return;
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(newId_) || sheet.instances[newId_]) {
    renderInspector(); return;
  }
  commit(() => {
    sheet.instances[newId_] = sheet.instances[oldId];
    delete sheet.instances[oldId];
    const fix = (ep) => ep.split(",")[0] === oldId ? newId_ + "," + ep.split(",")[1] : ep;
    sheet.wires = sheet.wires.map((w) => ({ from: fix(w.from), to: fix(w.to) }));
    sheet.probes.forEach((p) => { p.at = fix(p.at); });
  });
  selection = { kind: "inst", id: newId_ };
  renderInspector();
}

// ---------------------------------------------------------------------------
// palette
// ---------------------------------------------------------------------------
// Current palette search query (fuzzy filter). Empty = show everything.
let paletteFilter = "";

// Subsequence fuzzy match: every char of `query` appears in `text` in order.
// Case-insensitive; an empty query matches anything.
function fuzzyMatch(query, text) {
  if (!query) return true;
  query = query.toLowerCase();
  text = (text || "").toLowerCase();
  let qi = 0;
  for (let ti = 0; ti < text.length && qi < query.length; ti++) {
    if (text[ti] === query[qi]) qi++;
  }
  return qi === query.length;
}

const PART_ORDER = ["Subcircuits", "Subcircuit", "Lasers", "Modulators",
  "Photonic Passives", "Detectors & Bridges", "Channels", "Sources", "Electrical",
  "Amplifiers & EQ", "SKY130 FETs", "SKY130 Passives", "Reference"];

// every part that can be placed on the current sheet, in category order
function placeableParts() {
  const path = (tabs[activeTab]?.crumb || []).map((s) => s.name);
  const parts = Object.entries(CAT)
    // the `port` boundary marker is only placeable inside a definition sheet
    .filter(([type]) => type !== "port" || editingSubDef())
    .map(([type, entry]) => ({ type, entry }));
  // document-local subcircuit definitions are placeable parts too (nesting is
  // allowed, but never a definition that is itself open above us: that cycles)
  for (const [name, def] of Object.entries(state.subcircuits || {}))
    if (!path.includes(name)) parts.push({ type: name, entry: subcircuitEntry(name, def) });
  const rank = (c) => (PART_ORDER.includes(c) ? PART_ORDER.indexOf(c) : 99);
  return parts.filter((p) => S[p.type])
    .sort((a, b) => rank(a.entry.category) - rank(b.entry.category));
}

// which categories are open is remembered across sessions
let openCats = new Set(["Subcircuits", "Lasers", "Modulators"]);
try {
  const v = JSON.parse(localStorage.getItem("photonflux_cats"));
  if (Array.isArray(v)) openCats = new Set(v);
} catch {}

// what the parts list depends on besides the catalog: this document's subcircuits
const paletteKey = () => JSON.stringify([tabs[activeTab]?.crumb,
  Object.entries(state.subcircuits || {}).map(([n, d]) => [n, d.label, subcircuitPorts(d)])]);
let shownPalette = "";
function buildPalette() {
  syncSubcircuitSymbols();
  shownPalette = paletteKey();
  const holder = $("palette-items");
  $("btn-newsub").querySelector("span").textContent =
    editingSubDef() ? "Back to the top schematic" : "New subcircuit";
  $("btn-newsub").querySelector("use").setAttribute("href", editingSubDef() ? "#i-back" : "#i-plus");
  const q = paletteFilter.trim().toLowerCase();
  const cats = new Map();
  for (const p of placeableParts()) {
    p.score = q ? matchScore(q, p.entry.label, `${p.type} ${p.entry.category}`) : 1;
    if (!p.score) continue;
    const c = p.entry.category;
    (cats.get(c) || cats.set(c, []).get(c)).push(p);
  }
  const row = ({ type, entry }) => `<button class="pal-item" data-type="${escapeHtml(type)}"
    title="${escapeHtml(stripMathDelims(entry.doc))}">${partGlyph(type)}
    <span class="pal-label">${escapeHtml(entry.label)}</span>${type === "ground" ? "<kbd>G</kbd>" : ""}</button>`;
  if (q) {
    // searching: one flat list, best match first, so Enter places the top one
    const hits = [...cats.values()].flat().sort((a, b) => b.score - a.score);
    holder.innerHTML = hits.map(row).join("")
      || `<div class="empty">No part matches &ldquo;${escapeHtml(q)}&rdquo;.</div>`;
    holder.querySelector(".pal-item")?.classList.add("kbd");
  } else {
    holder.innerHTML = [...cats].map(([cat, ps]) => {
      const open = openCats.has(cat);
      return `<button class="pal-cat${open ? " open" : ""}" data-cat="${escapeHtml(cat)}" aria-expanded="${open}">
        ${icon("chevron")}${escapeHtml(cat)}<span class="n">${ps.length}</span></button>${open ? ps.map(row).join("") : ""}`;
    }).join("");
  }
}

$("palette-items").addEventListener("click", (ev) => {
  const cat = ev.target.closest(".pal-cat")?.dataset.cat;
  if (cat) {
    if (!openCats.delete(cat)) openCats.add(cat);
    try { localStorage.setItem("photonflux_cats", JSON.stringify([...openCats])); } catch {}
    buildPalette();
    return;
  }
  const type = ev.target.closest(".pal-item")?.dataset.type;
  if (!type) return;
  if (mode.kind === "place" && mode.type === type) disarm();
  else armPlacement(type);
});
// or drag a part straight onto the canvas
$("palette-items").addEventListener("mousedown", (ev) => {
  const type = ev.target.closest(".pal-item")?.dataset.type;
  if (!type || ev.button !== 0) return;
  const { clientX: x0, clientY: y0 } = ev;
  const move = (e) => {
    if (Math.hypot(e.clientX - x0, e.clientY - y0) < 5) return;
    stop();
    armPlacement(type);
    if (mode.kind === "place") mode.dragged = true;
  };
  const stop = () => {
    window.removeEventListener("mousemove", move);
    window.removeEventListener("mouseup", stop);
  };
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", stop);
});

(function initPaletteSearch() {
  const box = $("palette-search");
  box.addEventListener("input", () => { paletteFilter = box.value; buildPalette(); });
  box.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      ev.preventDefault();
      if (box.value) { box.value = ""; paletteFilter = ""; buildPalette(); }
      else box.blur();
    } else if (ev.key === "Enter") {
      const type = $("palette-items").querySelector(".pal-item")?.dataset.type;
      if (type && box.value) { box.blur(); armPlacement(type); }
    }
  });
  $("btn-newsub").addEventListener("click", () => (editingSubDef() ? ascendTo(0) : newSubcircuit()));
})();

// ---------------------------------------------------------------------------
// analysis toolbar
// ---------------------------------------------------------------------------
function analysisMode() { return $("sel-analysis").value; }

const AN_BLURB = {
  transient: "Waveforms over time, and from them the eye and BER.",
  long: "Steps self-heating ring modulators through up to 2M symbols without the circuit solver. Each ring needs its own CW laser at pin and a pattern source at vp.",
  dc: "One bias point, or a DC curve with Sweep on.",
  ac: "Pairs probes by name: in_x drives, out_x responds. A current source drives transimpedance, a voltage source gain; two-ports give |S21| and |h21|. Both probes across one voltage source in a feedback loop give its loop gain and margins.",
  noise: "Output voltage noise density at an electrical probe, from resistors, SKY130 channels, TIAs and photodiodes.",
  pulse: "One pulse through the link, a Wiener FFE/DFE for it, and the ISI-limited figure of merit. Needs a PRBS source.",
  optimize: "Searches parameter values that improve an objective, re-running a transient each time.",
};

// the analysis picker: one button per option of the (hidden) select, which
// stays the single source of truth
function syncModeChips() {
  const sel = $("sel-analysis");
  $("an-modes").innerHTML = [...sel.options].filter((o) => !o.hidden).map((o) =>
    `<button type="button" role="radio" data-mode="${o.value}" class="${o.value === sel.value ? "on" : ""}"
      aria-checked="${o.value === sel.value}">${o.textContent}</button>`).join("");
  $("an-blurb").textContent = AN_BLURB[sel.value] || "";
}
$("an-modes").addEventListener("click", (e) => {
  const m = e.target.closest("button")?.dataset.mode;
  if (!m || m === analysisMode()) return;
  $("sel-analysis").value = m;
  $("sel-analysis").dispatchEvent(new Event("change", { bubbles: true }));
});
// setup edits survive a reload without waiting for the next schematic edit
$("runpanel").addEventListener("change", () => autosave());

$("sel-analysis").addEventListener("change", () => {
  // a group shows for one mode (data-mode) or a list of them (data-modes)
  document.querySelectorAll(".an-group").forEach((g) =>
    g.hidden = !(g.dataset.modes || g.dataset.mode || "").split(" ")
      .includes(analysisMode()));
  syncModeChips();
  updateSweepSelectors();
  if (typeof syncRunCfgDisabled === "function") { syncRunCfgDisabled(); updateRunCount(); }
});

// probe selects for the link-report / pulse-COM / noise controls
function updateProbeSelectors() {
  for (const [id, blank] of [["link-probe", true], ["an-pl-probe", false],
                             ["an-nq-probe", false]]) {
    const sel = $(id);
    const prev = sel.value;
    sel.innerHTML = blank ? '<option value="">off</option>' : "";
    for (const p of state.probes) {
      const o = document.createElement("option");
      o.value = p.name; o.textContent = p.name;
      sel.appendChild(o);
    }
    if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
  }
}

// fill an instance <select> with every placed instance that has live params
// (plus an optional "* (all)" lockstep option), preserving the current value
function fillInstOptions(selId, star) {
  const sel = $(selId);
  const prev = sel.value;
  sel.innerHTML = "";
  if (star) {
    const o = document.createElement("option");
    o.value = "*"; o.textContent = "* (all)";
    sel.appendChild(o);
  }
  for (const [id, inst] of Object.entries(state.instances)) {
    if (!(CAT[inst.type]?.params || []).length) continue;
    const o = document.createElement("option");
    o.value = id; o.textContent = id;
    sel.appendChild(o);
  }
  if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
}

// the run-configuration pane owns all sweep instance/param selectors now
function refreshRunCfgSelectors() {
  fillInstOptions("rc-inst", true); fillParamOptions("rc-inst", "rc-param");
  fillInstOptions("rc-inst2", true); fillParamOptions("rc-inst2", "rc-param2");
}

// called on analysis-mode change and after any schematic mutation
function updateSweepSelectors() {
  updateProbeSelectors();
  refreshRunCfgSelectors();
}

function fillParamOptions(instSelId, paramSelId) {
  const instSel = $(instSelId), paramSel = $(paramSelId);
  const prev = paramSel.value;
  paramSel.innerHTML = "";
  let names;
  if (instSel.value === "*") {
    // union of live params over placed instances (baked kinds are skipped
    // server-side; keep the list simple here)
    names = [...new Set(Object.values(state.instances)
      .flatMap((i) => (CAT[i.type]?.params || []).map((p) => p.name)))];
  } else {
    const inst = state.instances[instSel.value];
    if (!inst) return;
    names = (CAT[inst.type]?.params || []).map((p) => p.name);
  }
  for (const n of names) {
    const o = document.createElement("option");
    o.value = n; o.textContent = n;
    paramSel.appendChild(o);
  }
  if ([...paramSel.options].some((o) => o.value === prev)) paramSel.value = prev;
}
// probes may be added after the mode was selected — refresh on focus
$("link-probe").addEventListener("focus", updateProbeSelectors);
$("an-pl-probe").addEventListener("focus", updateProbeSelectors);
$("an-nq-probe").addEventListener("focus", updateProbeSelectors);

// ---------------------------------------------------------------------------
// run-configuration pane: parameter sweep + overlay (orthogonal to the
// analysis type). Enabled -> the Run button fans the analysis out over the
// swept value(s) and overlays the plots; disabled -> a single run, unchanged.
// ---------------------------------------------------------------------------
function parseSweepValues(text) {
  const t = (text || "").trim();
  if (!t) return [];
  const m = t.match(/^([^:,]+):([^:,]+):([^:,]+)$/);   // start:stop:count
  if (m) {
    const a = parseSI(m[1]), b = parseSI(m[2]);
    const n = Math.max(2, parseInt(m[3]) || 2);
    if (isNaN(a) || isNaN(b)) return [];
    return Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
  }
  return t.split(",").map((s) => parseSI(s)).filter((v) => !isNaN(v));
}

function readAxis(instId, paramId, valId) {
  const inst = $(instId).value, param = $(paramId).value;
  const values = parseSweepValues($(valId).value);
  if (!inst || !param || !values.length) return null;
  return { instance: inst, param, values };
}

function runCfgAxes() {
  const prim = readAxis("rc-inst", "rc-param", "rc-values");
  const axes = prim ? [prim] : [];
  if (prim && $("rc-2nd-on").checked) {
    const sec = readAxis("rc-inst2", "rc-param2", "rc-values2");
    if (sec) axes.push(sec);
  }
  return axes;
}

function updateRunCount() {
  const on = $("rc-enable").checked && !$("rc-enable").disabled;
  const axes = runCfgAxes();
  const n = axes.length ? axes.reduce((k, ax) => k * ax.values.length, 1) : 1;
  const el = $("rc-count");
  // DC sweeps solve vectorized (no per-run cap); everything else caps at 24
  const capped = on && analysisMode() !== "dc" && n > 24;
  el.textContent = !on ? ""
    : capped ? `${n} runs (max 24)` : `${n} run${n === 1 ? "" : "s"}`;
  el.classList.toggle("over", capped);
}

function syncRunCfgDisabled() {
  const m = analysisMode();
  const blocked = (m === "optimize");
  $("rc-enable").disabled = blocked;
  if (blocked) $("rc-enable").checked = false;
  const on = $("rc-enable").checked && !blocked;
  $("rc-body").setAttribute("aria-disabled", String(!on));
  const sec = $("rc-2nd-on").checked;
  $("rc-second").hidden = !sec;
  $("rc-hint").textContent = blocked
    ? "Optimize runs its own parameter search."
    : m === "dc" ? "Solved in one vectorized pass."
      : "Runs the analysis once per value and overlays the results.";
}

function readRunCfg() {
  return { enabled: $("rc-enable").checked, second: $("rc-2nd-on").checked,
           colorMode: $("rc-colormode").value,
           inst: $("rc-inst").value, param: $("rc-param").value,
           values: $("rc-values").value, inst2: $("rc-inst2").value,
           param2: $("rc-param2").value, values2: $("rc-values2").value };
}
function persistRunCfg() {
  try { localStorage.setItem("photonflux_runcfg",
    JSON.stringify(readRunCfg())); } catch {}
}
function restoreRunCfg() {
  let c; try { c = JSON.parse(localStorage.getItem("photonflux_runcfg")); } catch {}
  applyRunCfg(c);
}

// drive the sweep pane from a stored config object (per-tab or legacy key)
function applyRunCfg(c) {
  refreshRunCfgSelectors();
  if (c) {
    $("rc-enable").checked = !!c.enabled;
    $("rc-2nd-on").checked = !!c.second;
    $("rc-colormode").value = c.colorMode || "shaded";
    if (c.inst) { $("rc-inst").value = c.inst; fillParamOptions("rc-inst", "rc-param"); }
    if (c.param) $("rc-param").value = c.param;
    $("rc-values").value = c.values || "";
    if (c.inst2) { $("rc-inst2").value = c.inst2; fillParamOptions("rc-inst2", "rc-param2"); }
    if (c.param2) $("rc-param2").value = c.param2;
    $("rc-values2").value = c.values2 || "";
  }
  syncRunCfgDisabled(); updateRunCount();
}

// restore the pane from a loaded analysis object (Save/Load JSON + examples),
// mapping the legacy dcsweep / ac-sweep payloads and the new run_config alike
function restorePaneFromAnalysis(a) {
  refreshRunCfgSelectors();
  let axes = null, colorMode = "shaded", enabled = null;
  const rc = a.run_config;
  // fmtNum, not fmtSI: these strings populate editable sweep inputs (rc-values)
  // that must round-trip through parseSI on re-run. fmtSI keeps only ~3 sig figs,
  // collapsing e.g. start 1309.5 / stop 1310.5 both to "1.31k" — the displayed
  // sweep then no longer matches the testbench and re-parses to 1310:1310 (ALE-65).
  if (rc && rc.sweep && rc.sweep.length) {
    axes = rc.sweep.map((ax) => ({ instance: ax.instance, param: ax.param,
      values: (ax.values || []).map(analysisNumber).join(", ") }));
    colorMode = (rc.overlay || {}).color_mode || "shaded";
  } else if (a.mode === "dcsweep" && a.instance) {
    axes = [{ instance: a.instance, param: a.param,
      values: a.values ? a.values.map(analysisNumber).join(", ")
        : `${analysisNumber(a.start)}:${analysisNumber(a.stop)}:${a.points || 101}` }];
    if (a.step_instance && (a.step_values || []).length)
      axes.push({ instance: a.step_instance, param: a.step_param,
        values: (a.step_values || []).map(analysisNumber).join(", ") });
    colorMode = (a.overlay || {}).color_mode || "shaded";
  } else if (a.mode === "ac" && a.sweep_instance) {
    axes = [{ instance: a.sweep_instance, param: a.sweep_param,
      values: (a.sweep_values || []).map(analysisNumber).join(", ") }];
    // a testbench may ship the sweep pre-configured but off (sweep_enabled: false),
    // so it sits ready in the pane for the user to enable with one click
    enabled = a.sweep_enabled !== false;
  }
  // "shipped" -> the pane should be filled in; "enabled" -> the checkbox is on.
  // Legacy paths (dcsweep / run_config) enable whenever a sweep is present.
  const shipped = !!(axes && axes.length);
  if (enabled === null) enabled = shipped;
  $("rc-enable").checked = enabled;
  $("rc-colormode").value = colorMode;
  $("rc-2nd-on").checked = shipped && axes.length > 1;
  if (shipped) {
    $("rc-inst").value = axes[0].instance; fillParamOptions("rc-inst", "rc-param");
    $("rc-param").value = axes[0].param; $("rc-values").value = axes[0].values;
    if (axes.length > 1) {
      $("rc-inst2").value = axes[1].instance; fillParamOptions("rc-inst2", "rc-param2");
      $("rc-param2").value = axes[1].param; $("rc-values2").value = axes[1].values;
    } else { $("rc-values2").value = ""; }
  }
  syncRunCfgDisabled(); updateRunCount(); persistRunCfg();
}

// translate the pane + current analysis type into the run payload
function withRunCfg(a) {
  if (!$("rc-enable").checked || $("rc-enable").disabled) return a;
  const axes = runCfgAxes();
  if (!axes.length) return a;                 // incomplete -> single run
  const colorMode = $("rc-colormode").value;
  if (a.mode === "dc") {
    // fast vectorized DC parameter sweep (the _run_dcsweep engine)
    const b = { ...a, mode: "dcsweep", instance: axes[0].instance,
                param: axes[0].param, values: axes[0].values,
                overlay: { color_mode: colorMode } };
    if (axes[1]) {
      b.step_instance = axes[1].instance;
      b.step_param = axes[1].param;
      b.step_values = axes[1].values.slice(0, 10);
    }
    return b;
  }
  if (a.mode === "ac" && axes.length === 1) {
    // single-axis AC keeps its own recompile+prewarm engine (sweep_values)
    a.sweep_instance = axes[0].instance;
    a.sweep_param = axes[0].param;
    a.sweep_values = axes[0].values.slice(0, 8);
    return a;
  }
  // transient / noise / pulse, and 2-axis AC -> generic per-point overlay
  a.run_config = {
    sweep: axes.map((ax) => ({ instance: ax.instance, param: ax.param,
                               values: ax.values })),
    overlay: { color_mode: colorMode },
  };
  return a;
}

// pane edits also autosave the workspace, so the per-tab runCfg survives a
// reload without waiting for the next schematic mutation
$("rc-inst").addEventListener("change", () => {
  fillParamOptions("rc-inst", "rc-param"); updateRunCount(); persistRunCfg();
  autosave();
});
$("rc-inst2").addEventListener("change", () => {
  fillParamOptions("rc-inst2", "rc-param2"); updateRunCount(); persistRunCfg();
  autosave();
});
for (const id of ["rc-enable", "rc-2nd-on", "rc-colormode", "rc-param", "rc-param2"])
  $(id).addEventListener("change", () => {
    syncRunCfgDisabled(); updateRunCount(); persistRunCfg(); autosave();
  });
for (const id of ["rc-values", "rc-values2"])
  $(id).addEventListener("input", () => {
    updateRunCount(); persistRunCfg(); autosave();
  });

// derived-trace expressions (edited in the fx panel, sent with every run)
function exprText() { return $("expr-text").value; }
$("expr-text").addEventListener("change", () => {
  try { localStorage.setItem("photonflux_exprs", exprText()); } catch {}
  autosave();     // per-tab exprs survive a reload
});
try { $("expr-text").value = localStorage.getItem("photonflux_exprs") || ""; } catch {}

function withExprs(a) {
  if (exprText().trim()) a.expressions = exprText();
  return a;
}

function collectAnalysis() {
  return withRunCfg(withExprs(collectAnalysisBase()));
}

function collectAnalysisBase() {
  const m = analysisMode();
  if (m === "dc") return { mode: "dc" };   // + a run-config sweep -> "dcsweep"
  if (m === "ac") {
    return {
      mode: "ac",
      f_start: parseSI($("an-ac-fstart").value),
      f_stop: parseSI($("an-ac-fstop").value),
      points: parseSI($("an-ac-points").value) || 121,
      z0: parseSI($("an-ac-z0").value) || 50,
    };
  }
  if (m === "optimize") {
    const params = $("an-op-params").value.split(",")
      .map((s) => s.trim()).filter(Boolean)
      .map((tok) => {
        const mm = tok.match(/^([\w*?]+)\.(\w+)\s*=\s*([^:]+):(.+)$/);
        // (a range that makes no sense goes along: the server says what is wrong)
        return mm && { inst: mm[1], param: mm[2], min: flowBound(mm[3]), max: flowBound(mm[4]) };
      }).filter(Boolean);
    const obj = $("an-op-obj").value.trim();
    return {
      mode: "optimize",
      t_stop: parseSI($("an-op-tstop").value),
      points: parseSI($("an-op-points").value) || 4000,
      optimize: {
        params, objective: obj,
        // ber and tdec are penalties (lower is better); everything else,
        // omatdec included, is a quantity to maximize. NB "omatdec" must not
        // match the "tdec" test — OMA - TDEC is maximized.
        maximize: !(obj.startsWith("ber") || obj.startsWith("tdec")),
        method: $("an-op-method").value,
        iters: parseInt($("an-op-iters").value) || 30,
        aggregate: $("an-op-agg").value,
      },
    };
  }
  if (m === "long") {
    return { mode: "long", symbols: parseSI($("an-lp-symbols").value) || 1e6 };
  }
  if (m === "noise") {
    return {
      mode: "noise",
      f_start: parseSI($("an-nq-fstart").value),
      f_stop: parseSI($("an-nq-fstop").value),
      points: parseSI($("an-nq-points").value) || 121,
      probe: $("an-nq-probe").value,
    };
  }
  if (m === "pulse") {
    return {
      mode: "pulse",
      t_stop: parseSI($("an-pl-tstop").value),
      points: parseSI($("an-pl-points").value) || 2000,
      probe: $("an-pl-probe").value,
      ffe_taps: parseInt($("an-pl-ffe").value) || 0,
      dfe_taps: parseInt($("an-pl-dfe").value) || 0,
    };
  }
  const a = {
    mode: "transient",
    t_stop: parseSI($("an-tstop").value),
    points: parseSI($("an-points").value) || 800,
  };
  const solver = $("an-solver").value;
  if (solver) a.solver = solver;
  const dtmax = parseSI($("an-dtmax").value);
  if (!isNaN(dtmax) && dtmax > 0) a.dtmax = dtmax;
  // tap counts and quantization come from Rx ADC / Rx FFE / Rx DFE blocks on the
  // schematic (read server-side)
  const lp = $("link-probe").value;
  if (lp) a.link = { probe: lp };
  // coherent link: auto-wire the report from a probed coherent_rx (I/Q rails)
  const coh = coherentConfig();
  if (coh) a.coherent = coh;
  const nzSeeds = parseInt($("an-nz-seeds").value);
  if (nzSeeds >= 1) {
    a.noise = { seeds: nzSeeds, bw: parseSI($("an-nz-bw").value) || 50e9 };
  }
  return a;
}

// Build the coherent-report config by locating a probed coherent_rx: its
// i_p / q_p output nets give the in-phase and quadrature probe names.
function coherentConfig() {
  const insts = state.instances || {};
  const probes = state.probes || [];
  const probeOf = (inst, port) => {
    const p = probes.find((pr) => pr.at === `${inst},${port}`);
    return p ? p.name : null;
  };
  for (const [name, inst] of Object.entries(insts)) {
    if (inst.type !== "coherent_rx") continue;
    const pi = probeOf(name, "i_p"), pq = probeOf(name, "q_p");
    const taps = parseSI(String(inst.settings.ffe_taps ?? 0));
    if (pi && pq) return { probe_i: pi, probe_q: pq, ...taps >= 1 ? { eq: "ls", eq_taps: Math.round(taps) } : {} };
  }
  return null;
}

// Editable values must survive a save/restore without changing the solver input.
function analysisNumber(v) {
  const text = fmtNum(v);
  return parseSI(text) === v ? text : String(v);
}

function applyAnalysis(a) {
  if (!a) return;
  $("expr-text").value = a.expressions || "";
  try { localStorage.setItem("photonflux_exprs", $("expr-text").value); } catch {}
  // "dcsweep" is no longer a dropdown mode — a DC sweep is DC + a pane sweep
  $("sel-analysis").value = a.mode === "dcsweep" ? "dc" : (a.mode || "transient");
  $("sel-analysis").dispatchEvent(new Event("change"));
  if (a.mode === "transient") {
    if (a.t_stop) $("an-tstop").value = analysisNumber(a.t_stop);
    if (a.points) $("an-points").value = a.points;
    $("an-solver").value = a.solver || "";
    $("an-dtmax").value = a.dtmax ? analysisNumber(a.dtmax) : "";
    updateProbeSelectors();
    $("link-probe").value = a.link?.probe || "";
    $("an-nz-seeds").value = a.noise?.seeds || "";
    $("an-nz-bw").value = a.noise?.bw ? analysisNumber(a.noise.bw) : "50G";
  } else if (a.mode === "long") {
    $("an-lp-symbols").value = analysisNumber(a.symbols || 1e6);
  } else if (a.mode === "optimize") {
    if (a.t_stop) $("an-op-tstop").value = analysisNumber(a.t_stop);
    if (a.points) $("an-op-points").value = a.points;
    const o = a.optimize || {};
    $("an-op-obj").value = o.objective || "";
    $("an-op-method").value = o.method || "nelder-mead";
    $("an-op-iters").value = o.iters || 30;
    $("an-op-agg").value = o.aggregate || "worst";
    $("an-op-params").value = (o.params || []).map((p) =>
      `${p.inst}.${p.param}=${[p.min, p.max].map((v) =>
        (typeof v === "string" ? v : analysisNumber(v))).join(":")}`).join(", ");
  } else if (a.mode === "noise") {
    if (a.f_start) $("an-nq-fstart").value = analysisNumber(a.f_start);
    if (a.f_stop) $("an-nq-fstop").value = analysisNumber(a.f_stop);
    if (a.points) $("an-nq-points").value = a.points;
    updateProbeSelectors();
    if (a.probe) $("an-nq-probe").value = a.probe;
  } else if (a.mode === "pulse") {
    if (a.t_stop) $("an-pl-tstop").value = analysisNumber(a.t_stop);
    if (a.points) $("an-pl-points").value = a.points;
    updateProbeSelectors();
    if (a.probe) $("an-pl-probe").value = a.probe;
    $("an-pl-ffe").value = a.ffe_taps ?? 5;
    $("an-pl-dfe").value = a.dfe_taps ?? 1;
  } else if (a.mode === "ac") {
    if (a.f_start) $("an-ac-fstart").value = analysisNumber(a.f_start);
    if (a.f_stop) $("an-ac-fstop").value = analysisNumber(a.f_stop);
    if (a.points) $("an-ac-points").value = a.points;
    if (a.z0) $("an-ac-z0").value = a.z0;
  }
  // sweeps (legacy dcsweep / ac-sweep and the new run_config) live in the pane
  restorePaneFromAnalysis(a);
}

// ---------------------------------------------------------------------------
// run + results
// ---------------------------------------------------------------------------
// Poll GET /api/progress while a run is in flight and drive the header bar.
// The backend fraction covers the transient solve (spanning noise seeds and
// sweep points); compile time reports no fraction, so we hold the bar in an
// indeterminate sweep until the first real step arrives. onSnap, if given,
// sees every snapshot of the run; with the run's token a flow's live record
// rides along as p.flow (the server shows it to no one else).
let progressGen = 0;
function startProgressPoll(onSnap, token) {
  const bar = $("run-progress"), fill = $("run-progress-fill");
  const label = $("run-progress-label");
  if (!bar || !fill) return { stop() {} };
  // Each poll owns a generation; a stale hide-timeout from a previous run must
  // not hide the bar a newer run has just shown (rapid re-run via Cmd+Enter).
  const gen = ++progressGen;
  let stopped = false, seenFrac = false;
  bar.hidden = false;
  bar.classList.add("indeterminate");
  fill.style.width = "";
  // Text beside the bar: a short phase word while the run isn't yet stepping
  // (compile dominates the first run and reports no fraction), then a live
  // percentage once the transient solver starts advancing through sim time.
  if (label) { label.hidden = false; label.textContent = "Compiling…"; }
  const timer = setInterval(async () => {
    let p;
    try { p = await (await fetch(`/api/progress${token ? `?run=${token}` : ""}`)).json(); }
    catch { return; }
    if (stopped || !p || !p.active) return;
    if (onSnap) onSnap(p);
    // a flow names its stage ("step 3/4, eval 12/30, <step title>")
    const stage = p.label ? `${p.label}, ` : "";
    if (p.frac > 0 || p.phase === "solving") {
      seenFrac = true;
      bar.classList.remove("indeterminate");
      const pct = Math.min(100, Math.max(0, p.frac * 100));
      fill.style.width = `${pct.toFixed(1)}%`;
      if (label) label.textContent = `${stage}${pct.toFixed(0)}%`;
    } else if (label) {
      label.textContent = p.phase === "loading" ? "Loading the simulator…"
        : `${stage}Compiling…`;                  // (loading: in the browser version)
    }
  }, 200);
  return {
    stop() {
      stopped = true;
      clearInterval(timer);
      // A finished solve briefly shows a full bar before it disappears.
      if (seenFrac) { fill.style.width = "100%"; if (label) label.textContent = "100%"; }
      setTimeout(() => {
        if (gen !== progressGen) return;  // a newer run now owns the bar
        bar.hidden = true;
        bar.classList.remove("indeterminate");
        fill.style.width = "0";
        if (label) { label.hidden = true; label.textContent = ""; }
      }, seenFrac ? 220 : 0);
    },
  };
}

// Holds the in-flight run's AbortController so the Stop button can abort the
// fetch, and the tab it runs for. Null when no run is active.
let runAbort = null;

// Stop the current run: ask the backend to abort the solve cooperatively
// (POST /api/cancel — the transient solver checks this at its next step) and
// abort the fetch so the UI is freed immediately even if a DC/AC solve, which
// has no interruptible step loop, keeps running to completion in the background.
function stopSim() {
  if (!runAbort) return;
  const status = $("run-status");
  status.textContent = "Stopping…";
  fetch("/api/cancel", { method: "POST" }).catch(() => {});
  runAbort.abort();
}

function runPayload(analysis) {
  return {
    schematic: {
      // PRBS sources pull their unit interval from the global baud rate: inject
      // UI = 1/baud here so the backend waveform builder, eye and BER post-proc
      // all see one consistent rate.
      instances: Object.fromEntries(Object.entries(state.instances).map(
        ([id, i]) => [id, { type: i.type, settings: isPatternSrc(i.type)
          ? { ...(i.settings || {}), ui: globalUI() } : (i.settings || {}) }])),
      wires: state.wires.map((w) => [w.from, w.to]),
      probes: state.probes.map((p) => ({ name: p.name, at: p.at,
        ...(p.spectrum ? { spectrum: true,
          ...(p.specStart != null ? { spec_start: p.specStart } : {}),
          ...(p.specStop != null ? { spec_stop: p.specStop } : {}) } : {}) })),
      // subcircuit definitions travel with the run so the server can flatten
      // instances of them (namespaced refdes, spliced ports, baked params)
      ...(state.subcircuits && Object.keys(state.subcircuits).length
        ? { subcircuits: state.subcircuits } : {}),
      // the server fills the same UI into pattern sources inside subcircuit
      // bodies (simulate.with_global_ui), which the map above never reaches
      globals: { baud: globalBaud() },
      corner: globalCorner(),
    },
    analysis,
  };
}

// runKind ("all" | "from" | "only") picks how much of a flow to run; a click
// event or no argument runs the whole flow (or the single analysis)
async function runSim(runKind) {
  if (runAbort) return;
  const btn = $("btn-run"), stopBtn = $("btn-stop"), status = $("run-status");
  const flowOn = !!tabs[activeTab]?.flowOn;
  let analysis;
  if (flowOn) {
    analysis = flowRunAnalysis(typeof runKind === "string" ? runKind : "all");
    if (!analysis) return;           // the flow editor flagged a config error
  } else analysis = collectAnalysis();
  const payload = runPayload(analysis);
  const experiment = captureExperiment(payload);
  // The tab this run belongs to: if the user switches tabs while the solve is
  // in flight, the result is filed on this record instead of being displayed.
  const runTab = tabs[activeTab];
  // Swap Run for Stop while the solve is in flight so the user can abort it.
  btn.hidden = true;
  stopBtn.hidden = false;
  status.className = "";
  const run = runAbort = Object.assign(new AbortController(), { tab: runTab });
  const t0 = performance.now();
  // AC sweeps over a SKY130 w_um/l_um recompile per value and may extract a
  // BSIM4 card the first time (tens of seconds each) — set expectations so a
  // slow first run doesn't look hung.
  const a = payload.analysis;
  const slowSky = a.mode === "ac" && a.sweep_values &&
    /^sky130_/.test(state.instances[a.sweep_instance]?.type || "") &&
    /_um$/.test(a.sweep_param || "");
  // number of overlaid runs (generic run_config fan-out), for the ticker
  const nRuns = a.run_config?.sweep
    ? a.run_config.sweep.reduce((k, ax) => k * (ax.values?.length || 1), 1)
    : 0;
  const tick = setInterval(() => {
    const s = ((performance.now() - t0) / 1000).toFixed(0);
    status.textContent = slowSky
      ? `${s} s, the first run extracts SKY130 cards (about 1 min)`
      : nRuns > 1 ? `${s} s, ${nRuns} runs` : `${s} s`;
  }, 250);
  status.textContent = "Running";
  // Live progress bar: poll the backend, which reports where the transient
  // solver is in simulated time (see webapp/progress.py). It sits indeterminate
  // during the compile phase (no fraction yet) and fills once stepping begins.
  // Only time-domain runs report a fraction, so skip the bar for DC/AC/op —
  // their existing elapsed-time ticker is enough and avoids a bar that can
  // only ever sit indeterminate. Swept transients keep mode "transient", so
  // this covers them too, while excluding e.g. a 2-axis AC sweep.
  const timeDomain = a.mode === "transient" || a.mode === "pulse";
  // a flow also streams its step states, evaluations and log into the Flow
  // tab; its random token lets only this page read that live record
  let progPoll = { stop() {} };
  if (a.mode === "flow") {
    payload.run_token = Array.from(crypto.getRandomValues(new Uint8Array(12)),
      (b) => b.toString(16).padStart(2, "0")).join("");
    flowLiveStart(runTab);
    progPoll = startProgressPoll((p) => flowLiveUpdate(runTab, p.flow), payload.run_token);
  } else if (timeDomain) progPoll = startProgressPoll();
  let res, aborted = false;
  try {
    const resp = await fetch("/api/run", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload), signal: runAbort.signal,
    });
    res = await resp.json();
  } catch (e) {
    if (e && e.name === "AbortError") { aborted = true; res = { ok: false, cancelled: true }; }
    else res = { ok: false, error: `server unreachable: ${e}` };
  }
  clearInterval(tick);
  progPoll.stop();
  if (a.mode === "flow") flowLiveEnd(runTab, !!(res.ok && res.kind === "flow"));
  runAbort = null;
  btn.hidden = false;
  stopBtn.hidden = true;
  const dt = ((performance.now() - t0) / 1000).toFixed(1);
  if (res.ok && !aborted && !res.cancelled) {
    queueMicrotask(() => saveExperiment(runTab, experiment, res, +dt));
  }
  // Run stopped by the user (fetch aborted, or the backend returned a
  // cooperatively-cancelled result): show a neutral "stopped" state, not a
  // red failure, and leave the previous results untouched.
  if (aborted || res.cancelled) {
    status.textContent = `Stopped after ${dt} s`;
    status.className = "";
    if (run.dropped) document.dispatchEvent(new Event("pf:dropped"));
    return;
  }
  if (runTab && tabs[activeTab] !== runTab) {
    if (res.ok && res.kind === "flow") flowStoreResult(runTab, res, a);
    else {
      runTab.lastResult = res;
      if (!res.ok && a.mode !== "flow") runTab.experiment = null;
    }
    status.textContent = res.ok
      ? `${tabTitle(runTab)} ran in ${dt} s` : `${tabTitle(runTab)} failed after ${dt} s`;
    toast(status.textContent, { err: !res.ok });
    status.className = res.ok ? "ok" : "err";
    return;
  }
  if (res.ok && res.kind === "flow") {
    flowStoreResult(runTab, res, a);
    flowShowResult(runTab);
    status.textContent = `${res.flow.passed ? "Flow passed" : res.flow.failed
      ? "A flow step failed" : "Flow ran, some checks fail"}, ${dt} s`;
    status.className = res.flow.passed ? "ok" : "err";
    showResults("flow");
    return;
  }
  lastResult = res;
  // tutorials grade their challenges against each finished run (learn.js)
  document.dispatchEvent(new CustomEvent("pf:result", { detail: res }));
  if (!res.ok) {
    // not the plots of an earlier run, which look like this one's (History has them)
    paintResult(res);
    if (a.mode !== "flow") runTab.experiment = null;   // (a flow's last results stay in its tab)
    updateExperimentBar();
    status.textContent = `Failed after ${dt} s`;
    status.className = "err";
    showResults("log");
    return;
  }
  clearResults();
  showLog(res);
  status.textContent = `Ran in ${dt} s`;
  status.className = "ok";
  // stay on a results tab that still applies, so tweak-and-rerun keeps its view
  const here = document.querySelector(".rtab.active")?.dataset.tab;
  showResults(here);
  if (res.kind === "op") { renderOpTable(res); setResultsTab("op"); }
  else if (res.pulse || res.optim || res.coherent) {
    renderPlots(res); renderLink(); setResultsTab("link");
  }
  else {
    renderPlots(res);
    if (res.link) renderLink();
    setResultsTab((here === "eye" && res.kind === "transient")
      || (here === "link" && (res.link || res.ami)) ? here : "plots");
  }
}
$("btn-run").addEventListener("click", runSim);
$("btn-stop").addEventListener("click", stopSim);

function probeColor(name) {
  const p = state.probes.find((q) => q.name === name);
  return traceInk(p ? p.color : "#a5afab");
}

/* shade a probe color across a stepped family: low step -> dim, high -> bright */
function stepShade(hex, frac) {
  const r = parseInt(hex.slice(1, 3), 16) / 255,
        g = parseInt(hex.slice(3, 5), 16) / 255,
        b = parseInt(hex.slice(5, 7), 16) / 255;
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
  let h = 0;
  const l = (mx + mn) / 2, d = mx - mn;
  const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1));
  if (d !== 0) {
    if (mx === r) h = ((g - b) / d) % 6;
    else if (mx === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h *= 60; if (h < 0) h += 360;
  }
  const lit = isLight() ? 62 - 38 * frac : 36 + 42 * frac;   // high always stands out most
  return `hsl(${h.toFixed(0)} ${(s * 100).toFixed(0)}% ${lit.toFixed(0)}%)`;
}

function traceStroke(tr) {
  if (tr.color) return traceInk(tr.color);   // server-assigned (derived traces)
  const base = state.probes.find((q) => q.name === (tr.probe || tr.name))?.color || "#a5afab";
  return tr.step_frac !== undefined ? stepShade(base, tr.step_frac) : traceInk(base);
}

// a probe marked "hide" keeps its trace out of the results view (still sent to
// the backend so AC pairing / op-point math is unaffected). A trace maps to
// its probe via `probe` (stepped families, AC) or `name` (plain sweep/tran).
// A loop gain always shows: hiding its two probes only removes their waveforms.
function probeHidden(probeName) {
  const p = state.probes.find((q) => q.name === probeName);
  return !!(p && p.hide);
}
const visibleTraces = (traces) =>
  (traces || []).filter((tr) => tr.loop || !probeHidden(tr.probe || tr.name));

// every results pane from this result, and nothing of the one before
function paintResult(res) {
  lastResult = res || null;
  clearResults();
  if (lastResult?.ok) { rerenderResults(); renderLink(); }
  if (lastResult) showLog(lastResult);
  if (lastResult && !lastResult.ok) {
    $("tab-plots").innerHTML = `<div class="empty">The last run failed, so there is nothing to plot.
      The Log tab says why.</div>`;
    setResultsTab("log");
  }
}

// the tab holds another circuit now: its results go too, and a run on its way
function dropResults() {
  const t = tabs[activeTab], running = runAbort?.tab === t;
  if (!t || !(running || lastResult || t.flowResult || t.layout)) return;
  if (running) { runAbort.dropped = true; stopSim(); }
  t.lastResult = t.experiment = t.flowResult = t.flowView = t.layout = null;
  paintResult(null);
  flowSyncResultsBar(); flowRenderSteps(); flowRenderTab();
  layoutCheckout();
  hideResults();
  updateExperimentBar();
}

// wipe every results pane (switching to a tab with no cached run)
function clearResults() {
  plots.forEach((p) => p.destroy());
  plots = [];
  plotCells = [];
  $("tab-plots").innerHTML = "";
  $("tab-op").innerHTML = "";
  linkPlots.forEach((p) => p.destroy());
  linkPlots = [];
  $("link-report").innerHTML = "";
  $("log-pre").innerHTML = "";
  $("log-error").hidden = true;
  document.querySelector('.rtab[data-tab="log"]').classList.remove("err");
  $("run-status").textContent = "";
  $("run-status").className = "";
  if (document.querySelector("#tab-eye.active")) renderEye();
}

// re-render whatever the results panel currently shows, from the cached run
function rerenderResults() {
  if (!lastResult?.ok) return;
  if (lastResult.kind === "op") renderOpTable(lastResult);
  else if (lastResult.traces) renderPlots(lastResult);
  if (document.querySelector("#tab-eye.active")) renderEye();
}

// per-unit-group plot preferences (y/x scale), persisted across sessions
let plotPrefs = {};
try { plotPrefs = JSON.parse(localStorage.getItem("photonflux_plotprefs")) || {}; } catch {}

function plotPref(unit) {
  return Object.assign({ y: "linear", x: "linear" }, plotPrefs[unit] || {});
}

function setPlotPref(unit, key, val) {
  plotPrefs[unit] = Object.assign(plotPref(unit), { [key]: val });
  try { localStorage.setItem("photonflux_plotprefs", JSON.stringify(plotPrefs)); } catch {}
  if (lastResult?.ok && lastResult.traces) renderPlots(lastResult);
}

// Ticks take an SI prefix (0.0001 -> "100u"), except where the unit already
// carries one: 0.8 mW must not read "800m".
const plainNum = (v) => { const a = Math.abs(v); return a && (a < 1e-4 || a >= 1e6) ? v.toExponential(0) : String(+v.toPrecision(7)); };
const tickNum = (unit) => (["mW", "nm", "dB", "dBm", "V/V"].includes(unit) ? plainNum : fmtSI);
const linTicks = (unit) => (u, splits) => {
  const top = Math.max(...splits.map((v) => Math.abs(v || 0)));
  const num = top >= 0.1 && top < 1e4 ? plainNum : tickNum(unit);   // no prefix needed
  const step = Math.abs(splits[1] - splits[0]);
  if (step > 0 && num === plainNum && step < top * 2e-6)            // a very narrow sweep: long labels, so every second one
    return splits.map((v, i) => (v == null || i % 2 ? "" : v.toFixed(Math.min(9, Math.ceil(-Math.log10(step))))));
  return splits.map((v) => (v == null ? "" : num(v)));
};
// On log axes uPlot splits every mantissa 1..9 per decade; label only the
// 1/2/5 ones so they resolve.
const logTicks = (unit) => (u, splits) => splits.map((v) => {
  if (v == null || v === 0) return "";
  const a = Math.abs(v);
  const m = Math.round(a / 10 ** Math.floor(Math.log10(a) + 1e-12));
  return (m === 1 || m === 2 || m === 5 || m === 10) ? tickNum(unit)(v) : "";
});
const readout = (u, v) => (v == null ? "" : v.toPrecision(5));

// uPlot draws on a canvas, so the theme's colours are passed in by value
const PLOT_FONT = '11px "Units", "Instrument Sans", sans-serif';
function plotAxis(label, extra = {}) {
  const line = { stroke: cssVar("--line"), width: 1 };
  return { stroke: cssVar("--ink-3"), grid: line, ticks: { ...line, size: 4 }, font: PLOT_FONT,
           labelFont: PLOT_FONT, gap: 4, ...(label ? { label, labelSize: 16 } : {}), ...extra };
}

let plotCells = [];     // {u, box}: the Waveforms tab's plots, sized by layoutPlots

// Fill the panel: as many columns as stay readable, rows stretched to its
// height while there is one, scrolling once they would get too flat.
function layoutPlots() {
  const holder = $("tab-plots"), body = $("results-body"), n = plotCells.length;
  if (!n || !holder.classList.contains("active") || !body.clientWidth) return;
  const cols = Math.max(1, Math.min(n, 3, Math.floor(body.clientWidth / 380)));
  const h = Math.max(200, Math.floor(body.clientHeight / Math.ceil(n / cols)));
  holder.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
  holder.style.gridAutoRows = `${h}px`;
  for (const { u, box } of plotCells) {
    const legend = box.querySelector(".u-legend").offsetHeight;
    u.setSize({ width: box.clientWidth - 24, height: h - 24 - legend - 16 });
  }
}

// one plot with its header; axes = {y: [...], x: [...]} adds scale pickers
function addPlot(title, unit, opts, data, { pref = {}, axes = {}, onPref } = {}) {
  const box = document.createElement("div");
  box.className = "plot-box";
  box.innerHTML = `<div class="plot-head"><span class="plot-title">${escapeHtml(title)}${
    unit ? `<span class="dim">${escapeHtml(prettyUnit(unit))}</span>` : ""}</span><span class="spacer"></span>
    ${Object.entries(axes).map(([k, modes]) => `<span class="axis-pick" role="group" aria-label="${k} axis">${k}
      ${modes.map((m) => `<button data-k="${k}" data-v="${m}" class="${m === pref[k] ? "on" : ""}">${
        { linear: "lin" }[m] || m}</button>`).join("")}</span>`).join("")}
    <button class="icon-btn plot-reset" title="Reset zoom (or double-click the plot)">${icon("fit")}</button></div>`;
  $("tab-plots").appendChild(box);
  const u = new uPlot({ width: 400, height: 160, legend: { live: true }, ...opts,
    cursor: { drag: { x: true, y: false }, points: { size: 7 }, ...opts.cursor } }, data, box);
  box.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.k) onPref(b.dataset.k, b.dataset.v);
    else {
      // drag zooms x only, so a reset restores x; y stays auto-ranged
      const xd = u.data[0], a = xd[0], z = xd[xd.length - 1];
      u.setScale("x", { min: Math.min(a, z), max: Math.max(a, z) });
    }
  });
  plots.push(u);
  plotCells.push({ u, box });
}

function renderPlots(res) {
  const holder = $("tab-plots");
  plots.forEach((p) => p.destroy());
  plots = [];
  plotCells = [];
  holder.innerHTML = "";
  const shown = visibleTraces(res.traces);
  const groups = {};
  for (const tr of shown) (groups[tr.unit] = groups[tr.unit] || []).push(tr);
  if (!shown.length) {
    holder.innerHTML = `<div class="empty">Every probe is hidden. Turn one back on with the eye
      button in the Circuit panel to see its trace.</div>`;
    return;
  }

  const isTime = res.kind === "transient" || res.kind === "long";
  const xs = isTime ? res.x.map((t) => t * 1e9) : res.x;
  const xLabel = isTime ? "time [ns]" : (res.xlabel || "x");
  const xLogOk = xs.length && xs.every((v) => v > 0);

  for (const [unit, traces] of Object.entries(groups)) {
    const pref = plotPref(unit);
    // AC sweeps default to a log frequency axis unless the user chose one
    if (res.xlog && xLogOk && !(plotPrefs[unit] && plotPrefs[unit].x)) pref.x = "log";
    if (pref.x === "log" && !xLogOk) pref.x = "linear";

    // dBm only makes sense for the optical-power (mW) group
    const yModes = unit === "mW" ? ["linear", "log", "dBm"] : ["linear", "log"];
    // noise densities span decades: default to a log y axis
    if (unit === "V/rtHz" && !(plotPrefs[unit] && plotPrefs[unit].y)) pref.y = "log";
    if (!yModes.includes(pref.y)) pref.y = "linear";
    const yLog = pref.y === "log";
    const mapY = (v) => {
      if (v == null) return null;
      if (pref.y === "dBm") return v > 0 ? 10 * Math.log10(v) : null;
      if (yLog) return v > 0 ? v : null;  // log axis: hide non-positive points
      return v;
    };
    const yTicks = (yLog ? logTicks : linTicks)(unit);
    const opts = {
      scales: {
        x: { time: false, ...(pref.x === "log" ? { distr: 3 } : {}) },
        y: yLog ? { distr: 3 } : {},
      },
      axes: [plotAxis(xLabel, { size: 26, values: pref.x === "log" ? logTicks("") : linTicks("") }),
             plotAxis("", { size: 52, values: yTicks })],
      series: [
        { label: xLabel.split(" ")[0], value: readout },
        ...traces.map((tr) => ({ label: tr.name, stroke: traceStroke(tr), width: 1.75, value: readout })),
      ],
      cursor: { sync: { key: "photonflux", setSeries: false } },
    };
    const data = [xs, ...traces.map((t) => t.values.map(mapY))];
    // AC dB plots: dashed 0 dB reference — |h21| crossing it marks f_T, and
    // for a normalised EO |H(f)| it marks the passband the -3 dB is measured from
    if (res.kind === "ac" && unit === "dB" && pref.y === "linear") {
      opts.series.push({ label: "0 dB", stroke: cssVar("--ink-3"), width: 1, dash: [6, 5], value: () => "" });
      data.push(xs.map(() => 0));
    }
    // the phase margin is the distance to -180 deg at the 0 dB crossing
    if (unit === "deg" && traces.some((tr) => tr.loop) && pref.y === "linear") {
      opts.series.push({ label: "−180°", stroke: cssVar("--ink-3"), width: 1, dash: [6, 5], value: () => "" });
      data.push(xs.map(() => -180));
    }
    const title = { mW: "Optical power", V: "Voltage", A: "Current", dB: "Magnitude", deg: "Phase", "V/rtHz": "Noise density" }[unit]
      || "Signal";
    addPlot(title, pref.y === "dBm" ? "dBm" : unit, opts, data, {
      pref, axes: { y: yModes, ...(xLogOk ? { x: ["linear", "log"] } : {}) },
      onPref: (k, v) => setPlotPref(unit, k, v) });
  }

  // extra plots with their own x axis (e.g. spec()/psd() expression results)
  for (const ep of res.extra_plots || []) {
    const epTraces = ep.traces || [];
    if (!epTraces.length) continue;
    const xlog = !!ep.xlog && ep.x.every((v) => v > 0);
    const ydb = !!ep.ydb;                    // linear dB axis (negatives OK)
    addPlot(epTraces.map((t) => t.name).join(", "), ep.yunit || epTraces[0].unit, {
      scales: { x: { time: false, ...(xlog ? { distr: 3 } : {}) }, y: ydb ? {} : { distr: 3 } },
      axes: [plotAxis(ep.xlabel || "x", { size: 26, values: (xlog ? logTicks : linTicks)(ep.xunit || "") }),
             plotAxis("", { size: 52, values: ydb ? linTicks("dB") : logTicks("") })],
      series: [
        { label: ep.xunit === "nm" ? "λ" : "f", value: (u, v) => (v == null ? "" : v.toPrecision(6)) },
        ...epTraces.map((tr) => ({ label: tr.name, stroke: traceStroke(tr), width: 1.5,
          value: (u, v) => (v == null ? "" : v.toPrecision(4)) })),
      ],
    }, [ep.x, ...epTraces.map((t) => (ydb ? t.values : t.values.map((v) => (v > 0 ? v : null))))]);
  }
  layoutPlots();
}

// --- results panel resize (drag its top edge) -------------------------------
(() => {
  const rz = $("results-resizer"), panel = $("results");
  let saved = NaN;
  try { saved = parseInt(localStorage.getItem("photonflux_results_h") || "", 10); } catch {}
  if (saved >= 160) panel.style.height = `${Math.min(saved, innerHeight - 200)}px`;
  let drag = null;
  rz.addEventListener("mousedown", (ev) => {
    ev.preventDefault();
    drag = { y0: ev.clientY, h0: panel.clientHeight };
    rz.classList.add("active");
  });
  window.addEventListener("mousemove", (ev) => {
    if (!drag) return;
    const h = Math.min(window.innerHeight - 180, Math.max(160, drag.h0 + (drag.y0 - ev.clientY)));
    panel.style.height = h + "px";
  });
  window.addEventListener("mouseup", () => {
    if (!drag) return;
    drag = null;
    rz.classList.remove("active");
    try { localStorage.setItem("photonflux_results_h", String(panel.clientHeight)); } catch {}
  });
})();

// Window, side panels and the results divider all end up here: keep the
// circuit framed while the user has not moved it, and refill the results.
{
  let eyeTimer = 0;
  new ResizeObserver(() => { if (view.fit) zoomToFit(); }).observe($("canvas-wrap"));
  new ResizeObserver(showActiveTab).observe($("tabs"));
  new ResizeObserver(() => {
    layoutPlots();
    clearTimeout(eyeTimer);
    eyeTimer = setTimeout(() => {
      if ($("tab-eye").classList.contains("active")) renderEye();
      if ($("tab-link").classList.contains("active")) renderLink();
    }, 80);
  }).observe($("results-body"));
}

function renderOpTable(res) {
  const rows = res.rows.filter((r) => !probeHidden(r.name)).map((r) => [
    probeColor(r.name), escapeStrings(r)]).map(([color, r]) => `
    <tr><td><span class="swatch" style="background:${color}"></span>${r.name}</td>
        <td class="num">${(+r.value).toPrecision(6)} ${prettyUnit(r.unit)}</td>
        <td class="dim">${r.domain}</td><td class="dim">${r.extra || ""}</td></tr>`).join("");
  $("tab-op").innerHTML = rows ? `<table>
    <tr><th>Probe</th><th>Value</th><th>Domain</th><th></th></tr>${rows}</table>`
    : `<div class="empty">No visible probes. Press P and click a port to add one.</div>`;
}

function showLog(res) {
  const err = $("log-error");
  err.hidden = !res.error;
  if (res.error) err.innerHTML = `<h3>The run failed</h3><p>${escapeHtml(res.error)}</p>`;
  document.querySelector('.rtab[data-tab="log"]').classList.toggle("err", !!res.error);
  $("log-pre").textContent = [...(res.log || []), ...(res.traceback || [])].join("\n")
    || (res.error ? "" : "Nothing logged yet.");
}

const escapeHtml = uiEsc;
// A copy of a result with every string escaped, for the reports built as HTML:
// a shared experiment's results are someone else's data.
const escapeStrings = (o) => typeof o === "string" ? escapeHtml(o)
  : Array.isArray(o) ? o.map(escapeStrings)
  : o && typeof o === "object"
    ? Object.fromEntries(Object.entries(o).map(([k, v]) => [escapeHtml(k), escapeStrings(v)]))
  : o;

// open the results panel (on a tab)
function showResults(tab) {
  $("results").classList.remove("collapsed");
  syncPanes();
  if (tab) setResultsTab(tab);
}
function hideResults() {
  $("results").classList.add("collapsed");
  document.body.classList.remove("results-max");
  $("btn-results-max").classList.remove("on");
  syncPanes();
}

function setResultsTab(tab) {
  document.querySelectorAll(".rtab").forEach((b) =>
    b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".rpane").forEach((p) =>
    p.classList.toggle("active", p.id === "tab-" + tab));
  if (tab === "plots") layoutPlots();
  if (tab === "eye") renderEye();
  if (tab === "link") renderLink();
  if (tab === "flow") flowRenderTab();
  if (tab === "layout") layoutRender();
  $("rtab-layout").hidden = !layoutOf();
}

// ---------------------------------------------------------------------------
// eye diagram: fold the transient record at the UI, density-render + metrics
// ---------------------------------------------------------------------------
function eyeDefaults() {
  // UI folds at the global baud rate; modulation levels come from a pattern
  // source on the canvas, if any
  let mod = 2;
  for (const inst of Object.values(state.instances)) {
    if (inst.type === "prbs" || inst.type === "ami_tx") {
      mod = (inst.settings || {}).mode === "pam4" ? 4 : 2;
      break;
    }
  }
  return { ui: globalUI(), mod };
}

function eyeTraceOptions() {
  if (lastResult?.ok && lastResult.kind === "long")
    return Object.keys(lastResult.eyes).filter((n) => !probeHidden(n.split(" @ ")[0]));
  if (!(lastResult?.ok && lastResult.kind === "transient")) return [];
  // multi-seed noise families ("vout#0"..) fold together under their probe
  return [...new Set(visibleTraces(lastResult.traces)
    .map((tr) => tr.probe || tr.name))];
}

let eyeInit = false;
// ---------------------------------------------------------------------------
// stateye scoring of the Eye tab's current trace: TDECQ (PAM4) / TDEC (NRZ)
// ---------------------------------------------------------------------------
let eyeScored = null;   // {result, trace, t, values}: the eye stateye measured

function eyeSkipSeconds(t) {
  const tEnd = t[t.length - 1];
  const raw = $("eye-skip").value.trim();
  return raw.endsWith("%") ? tEnd * parseFloat(raw) / 100 : (parseSI(raw) || 0);
}

// the PRBS source's full settings (catalog defaults filled in) + the UI, so
// the server can regenerate the transmitted symbols for training
function patternForEye() {
  const inst = Object.values(state.instances).find(
    (i) => i.type === "prbs" || i.type === "ami_tx");
  if (!inst) return null;
  const defs = Object.fromEntries((catEntry(inst.type)?.params || [])
    .map((p) => [p.name, p.default]));
  return { ...defs, ...(inst.settings || {}), ui: globalUI() };
}

function syncTdecqControls() {
  const nlv = $("eye-mod").value === "auto" ? eyeDefaults().mod
    : parseInt($("eye-mod").value);
  const m = $("tq-method").value;
  document.querySelectorAll("#eye-tdecq .tq-pam").forEach((el) => {
    el.hidden = nlv !== 4
      || (el.classList.contains("tq-lms") && m !== "lms")
      || (el.classList.contains("tq-opt") && m !== "optimal")
      || (el.classList.contains("tq-manual") && m !== "manual");
  });
  $("tq-ser").title = nlv === 4
    ? "Target symbol error rate. auto = the lane rate's standard: 4.56e-4 (802.3dj, 200G/lane), 4.8e-4 (802.3cd, 100G/lane)"
    : "Target BER for TDEC";
  const ser = $("tq-ser").value.trim().toLowerCase();
  if (nlv !== 4 && (ser === "auto" || ser === "")) $("tq-ser").value = "1e-12";
  if (nlv === 4 && ser === "1e-12") $("tq-ser").value = "auto";
}
$("tq-method").addEventListener("change", syncTdecqControls);
$("eye-mod").addEventListener("change", syncTdecqControls);

// the Eye tab's stateye settings (a flow's figures of merit use them too);
// "auto" passes through: the server picks the lane rate's 802.3 value
function stateyeCfg(nlv) {
  const rxbw = $("tq-rxbw").value.trim().toLowerCase();
  const auto = (id, parse, bad = 0) => {
    const v = $(id).value.trim().toLowerCase();
    return v === "auto" || v === "" ? "auto" : (parse(v) || bad);
  };
  return {
    rx_bw: rxbw === "auto" ? 0.5 : (rxbw === "off" ? "off" : parseFloat(rxbw)),
    rx_order: parseInt($("tq-rxorder").value) || 4,
    taps: auto("tq-taps", parseInt),
    dfe: auto("tq-dfe", parseInt),
    manual_dfe: $("tq-manual-dfe").value,
    limits: $("tq-limits").checked,
    pre: auto("tq-pre", parseInt),
    method: $("tq-method").value,
    mu: parseFloat($("tq-mu").value) || 0.05,
    passes: parseInt($("tq-passes").value) || 5,
    max_evals: parseInt($("tq-evals").value) || 40,
    manual: $("tq-manual").value,
    use_pattern: $("tq-pattern").checked,
    s_noise: parseFloat($("tq-snoise").value) || 0,
    nx: parseInt($("tq-grid").value.split("x")[0]),
    ny: parseInt($("tq-grid").value.split("x")[1]),
    // the field holds "auto" until the eye is NRZ: TDEC's BER then is 1e-12
    [nlv === 4 ? "ser" : "ber"]: nlv === 4 ? auto("tq-ser", parseFloat, "auto")
      : (parseFloat($("tq-ser").value) || 1e-12),
  };
}

async function measureEye() {
  const out = $("tq-result"), btn = $("tq-run");
  if (!lastResult) return;
  btn.closest("#eye-tdecq").scrollIntoView({ block: "nearest" });
  const sel = $("eye-trace").value;
  let fam = visibleTraces(lastResult.traces)
    .filter((q) => (q.probe || q.name) === sel);
  const sw = $("eye-sweep");
  if (!$("eye-sweep-wrap").hidden && sw.value !== "__all__")
    fam = fam.filter((q) => (q.name || "").endsWith(` @ ${sw.value}`));
  if (!fam.length) { out.innerHTML = `<span class="tq-err">no trace ${escapeHtml(sel)}</span>`; return; }
  const tr = fam[0], t = lastResult.x;
  const measuredRun = !pfStale() && tabs[activeTab].experiment;
  const nlv = $("eye-mod").value === "auto" ? eyeDefaults().mod
    : parseInt($("eye-mod").value);
  const cfg = stateyeCfg(nlv);
  const payload = { t, values: tr.values, unit: tr.unit || "",
    ui: parseSI($("eye-ui").value), levels: nlv, skip_s: eyeSkipSeconds(t),
    pattern: patternForEye(), cfg };
  btn.disabled = true;
  out.innerHTML = `<span class="tq-dim">Measuring with stateye${
    cfg.method === "optimal" ? ` (TDECQ search, up to ${cfg.max_evals} eye analyses)` : ""}…</span>`;
  const t0 = performance.now();
  // poll the server's status while the measurement runs: the TDECQ-optimal
  // search reports each evaluation (i / n, this and best TDECQ)
  const poll = setInterval(async () => {
    try {
      const st = await (await fetch("/api/eyemeasure/progress")).json();
      if (st.active && st.text && btn.disabled)
        out.innerHTML = `<span class="tq-dim">${escapeHtml(st.text)} &nbsp;(${
          ((performance.now() - t0) / 1000).toFixed(0)} s)</span>`;
    } catch {}
  }, 700);
  let r;
  try {
    r = await (await fetch("/api/eyemeasure", { method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload) })).json();
  } catch (e) {
    r = { ok: false, error: String(e) };
  }
  clearInterval(poll);
  btn.disabled = false;
  if (!r.ok) { out.innerHTML = `<span class="tq-err">${escapeHtml(r.error)}</span>`; return; }
  if (measuredRun) {
    const {t: times, values, ...settings} = payload;
    recordEyeMeasurement(measuredRun, tr.name, settings, r);
  }
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  const q = (x) => (x === null || x === undefined) ? "—" : fmtQty(x, tr.unit || "");
  const f = (x, d = 2) => (x === null || x === undefined) ? "—" : x.toFixed(d);
  const notes = (r.log || []).map((l) => `<div class="${
    l.startsWith("outside the 802.3") ? "tq-err" : "tq-dim"}">${escapeHtml(l)}</div>`).join("");
  const oma = `OMA<sub>${escapeHtml(r.family)}</sub>`;
  const kv = (rows) => `<table class="kv">${rows.filter(Boolean).map(([k, v]) =>
    `<tr><th>${k}</th><td>${v}</td></tr>`).join("")}</table>`;
  if (r.format === "NRZ") {
    out.innerHTML = `<div class="stats">${statHtml("TDEC", `${f(r.tdec_db)} dB`, r.at_floor ? "at its floor" : "")}
      ${statHtml("OMA &minus; TDEC", `${f(r.oma_tdec_dbm)} dBm`)}</div>
      ${kv([[oma, q(r.oma)], ["ER", `${f(r.er_db)} dB`]])}${notes}<div class="tq-dim">Took ${secs} s</div>`;
  } else {
    const taps = (xs) => xs.map((c) => c.toFixed(3)).join(", ");
    const eq = r.taps.length || r.dfe_b.length;
    out.innerHTML = `<div class="stats">${statHtml("TDECQ", `${f(r.tdecq_db)} dB`)}
      ${statHtml("Unequalized", `${f(r.tdecq_raw_db)} dB`)}</div>
      ${kv([[oma, q(r.oma)], ["Levels", r.levels.map((x) => (x === null ? "—" : q(x))).join(" / ")],
        r.taps.length && [`FFE, ${r.method}`, taps(r.taps)], r.dfe_b.length && ["DFE b", taps(r.dfe_b)],
        eq ? ["C<sub>eq</sub>", f(r.ceq, 3)] : ["Equalizer", "none"],
        r.rms_after != null && ["Rms error", `${q(r.rms_before)} to ${q(r.rms_after)}`],
        r.evals && ["Evaluations", r.evals],
        ["Reference", `${r.standard ? `${r.standard}, ` : ""}SER ${r.ser_target}`]])}
      ${notes}<div class="tq-dim">Took ${secs} s</div>`;
  }
  const rxTxt = cfg.rx_bw === "off" ? "no ref Rx" : `BT${cfg.rx_order} ref Rx at ${cfg.rx_bw}×baud`;
  const eqTxt = r.format === "NRZ" ? "no equalizer"
    : [r.taps && r.taps.length ? `${r.taps.length}-tap ${r.method} FFE` : "",
       r.dfe_b && r.dfe_b.length ? `${r.dfe_b.length}-tap DFE` : ""]
      .filter(Boolean).join(" + ") || "no equalizer";
  eyeScored = { result: lastResult, trace: sel,
                t: r.scored.t, values: r.scored.values,
                caption: `Scored: ${rxTxt}, ${eqTxt}. ` + (r.format === "NRZ"
                  ? `TDEC ${f(r.tdec_db)} dB` : `TDECQ ${f(r.tdecq_db)} dB`) };
  renderEye();
}
$("tq-run").addEventListener("click", measureEye);

function renderEye() {
  const hint = $("eye-hint"), canvas = $("eye-canvas"),
        sel = $("eye-trace"),
        swSel = $("eye-sweep"), swWrap = $("eye-sweep-wrap");
  const names = eyeTraceOptions();
  const usable = names.length > 0;
  hint.hidden = usable;
  $("tab-eye").classList.toggle("none", !usable);
  syncTdecqControls();   // NRZ/PAM4 follows the loaded pattern source
  if (!usable) {
    hint.textContent = "Run a transient with at least one visible probe to fold it into an eye.";
    return;
  }
  if (!eyeInit) {
    eyeInit = true;
    // fmtNum, not fmtSI: the fold needs the exact 1/baud. fmtSI's "18.8p"
    // for 53.125 GBd is 0.12% short, which drifts a full UI across an
    // 800-UI record and smears the eye shut.
    $("eye-ui").value = fmtNum(eyeDefaults().ui);
    $("eye-mod").value = "auto";
    ["eye-ui", "eye-skip"].forEach((id) =>
      $(id).addEventListener("change", renderEye));
    $("eye-mod").addEventListener("change", renderEye);
    sel.addEventListener("change", renderEye);
    swSel.addEventListener("change", renderEye);
  }
  const prev = sel.value;
  sel.innerHTML = names.map((n) => `<option>${escapeHtml(n)}</option>`).join("");
  if (names.includes(prev)) sel.value = prev;

  // a long-pattern run arrives folded: its UI and levels are the pattern's
  const long = lastResult.kind === "long";
  $("eye-ui").disabled = $("eye-mod").disabled = $("eye-tdecq").hidden = long;
  if (long) {
    // with several probes the next one sits beside the chosen one, on one scale
    swWrap.hidden = true;
    const pair = names.length > 1
      ? [sel.value, names[(names.indexOf(sel.value) + 1) % names.length]] : [sel.value];
    const eyes = pair.map((n) => lastResult.eyes[n]);
    const range = [Math.min(...eyes.map((e) => e.lo)), Math.max(...eyes.map((e) => e.hi))];
    $("eye-pair").classList.toggle("paired", pair.length > 1);
    $("eye-panel-eq").hidden = $("eye-cap-sim").hidden = pair.length < 2;
    const views = [["eye-cap-sim", canvas, $("eye-metrics")],
                   ["eye-cap-eq", $("eye-canvas-eq"), $("eye-metrics-eq")]].slice(0, pair.length);
    views.forEach(([cap], i) => { $(cap).textContent = pair[i]; });   // captions first: they take height
    // right to left: the right eye's figures take height from both
    for (let i = views.length - 1; i >= 0; i--)
      drawLongEye(views[i][1], eyes[i], lastResult.x, range, pair[i], views[i][2]);
    return;
  }
  $("eye-cap-sim").textContent = "Simulated, as probed";
  $("eye-metrics").title = $("eye-metrics-eq").title = "";

  const fam = visibleTraces(lastResult.traces)
    .filter((q) => (q.probe || q.name) === sel.value);
  if (!fam.length) return;

  // parameter sweep: overlay every swept eye, or isolate a single value.
  // Merged sweep traces are named "<probe> @ <label>" (see _merge_run); the
  // shared `probe` otherwise pools them all together, so group by that label.
  const labelOf = (q) => {
    const nm = q.name || "";
    const i = nm.indexOf(" @ ");
    return i >= 0 ? nm.slice(i + 3) : null;
  };
  const labels = [...new Set(fam.map(labelOf).filter(Boolean))];
  const isSweep = !!lastResult.sweep_overlay && labels.length > 1;
  swWrap.hidden = !isSweep;
  if (isSweep) {
    const prevSw = swSel.value;
    swSel.innerHTML = '<option value="__all__">overlay all</option>'
      + labels.map((l) => `<option value="${escapeHtml(l)}">${escapeHtml(l)}</option>`).join("");
    swSel.value = (prevSw === "__all__" || labels.includes(prevSw))
      ? prevSw : "__all__";
  }
  let shown = (isSweep && swSel.value !== "__all__")
    ? fam.filter((q) => labelOf(q) === swSel.value)
    : fam;
  if (!shown.length) return;
  const t = lastResult.x;
  const perSweep = isSweep && swSel.value === "__all__";
  const sc = eyeScored;
  const paired = !!(sc && sc.result === lastResult && sc.trace === sel.value);
  // side by side after a stateye measurement: the simulated eye, and the eye
  // stateye scored (after its reference receiver and equalizer)
  $("eye-pair").classList.toggle("paired", paired);
  $("eye-panel-eq").hidden = !paired;
  $("eye-cap-sim").hidden = !paired;
  drawEye(canvas, shown, t, perSweep, $("eye-metrics"));
  if (paired) {
    $("eye-cap-eq").textContent = sc.caption;
    drawEye($("eye-canvas-eq"),
            [{ ...shown[0], name: `${sel.value} (stateye)`, values: sc.values }],
            sc.t, false, $("eye-metrics-eq"));
  }
}

// Draw a long-pattern eye (see longrun.fold): the histogram of every symbol, on a
// log colour scale so a one-in-a-million trace still shows, over the power range
// [lo, hi]. The skip box drops whole slices of the record.
function drawLongEye(canvas, eye, x, [lo, hi], name, metricsEl) {
  const { columns, rows, samples, slices, unit } = eye;
  const tEnd = x[x.length - 1];
  const first = Math.min(slices - 1, Math.max(0, Math.round(eyeSkipSeconds(x) / tEnd * slices)));
  const counts = new Float64Array(columns * rows);
  let peak = 1;
  for (let s = first; s < slices; s++)
    for (let i = 0; i < counts.length; i++)
      peak = Math.max(peak, counts[i] += eye.hist[s][i]);

  // pool each level over the kept slices, sample by sample
  const n = eye.min[0][0].length;
  const at = Array.from({ length: samples }, (_, m) => {
    const lv = Array.from({ length: n }, (_, k) => {
      let mn = Infinity, mx = -Infinity, sum = 0, cnt = 0;
      for (let s = first; s < slices; s++) {
        if (eye.mean[s][m][k] === null) continue;
        mn = Math.min(mn, eye.min[s][m][k]);
        mx = Math.max(mx, eye.max[s][m][k]);
        sum += eye.mean[s][m][k]; cnt++;
      }
      return { mn, mx, mean: sum / cnt };
    }).sort((a, b) => a.mean - b.mean);
    const gaps = lv.slice(1).map((l, k) => l.mn - lv[k].mx);
    return { lv, gaps, open: Math.min(...gaps) };
  });
  const best = at.reduce((b, a, m) => a.open > at[b].open ? m : b, 0);
  const open = at.filter((a) => a.open > 0).length / samples;

  const kept = Math.floor(eye.symbols / slices) * (slices - first);
  const db = eye.tdec_db?.[first];
  const heights = at[best].gaps.map((v) => escapeHtml(fmtQty(Math.max(0, v), unit)));
  metricsEl.title = "TDEC: BER 1e-12 through the BT4 reference receiver at baud/2, over the symbols shown";
  metricsEl.innerHTML =
    (eye.tdec_db ? statHtml("TDEC", db == null ? "undefined" : `${db.toFixed(2)} dB`,
      db == null ? "a level crosses the average power" : `OMA ${escapeHtml(fmtQty(eye.oma[first], unit))}`) : "")
    + statHtml("Worst eye height", heights.join(" / "), escapeHtml(name))
    + statHtml("Eye width", `${(open * 100).toFixed(0)}% UI`,
      `${kept.toLocaleString("en-US")} symbols${first ? ` from ${fmtQty(first / slices * tEnd, "s")}` : ""}`);

  const { ctx, W, H } = crispCanvas(canvas);
  const g = { plotX: 52, plotY: 6, plotW: W - 62, plotH: H - 40 };
  const img = document.createElement("canvas");
  img.width = 2 * columns; img.height = rows;
  const ictx = img.getContext("2d"), data = ictx.createImageData(2 * columns, rows);
  ictx.fillStyle = cssVar(unit === "V" ? "--electrical" : "--optical");   // let the canvas parse the colour
  const rgb = [1, 3, 5].map((k) => parseInt(ictx.fillStyle.slice(k, k + 2), 16));
  // centre the best sample: column c ends at (c + 1) / columns of a UI
  const shift = columns / 2 - Math.round((best + 1) / samples * columns);
  for (let c = 0; c < columns; c++) for (let r = 0; r < rows; r++) {
    const v = counts[c * rows + r];
    if (!v) continue;
    const a = 255 * (0.12 + 0.88 * Math.log(1 + v) / Math.log(1 + peak));
    for (const rep of [0, columns]) {
      const col = (c + shift + columns) % columns + rep;
      data.data.set([...rgb, a], 4 * ((rows - 1 - r) * img.width + col));
    }
  }
  ictx.putImageData(data, 0, 0);
  const y = (v) => g.plotY + g.plotH * (hi - v) / (hi - lo);
  ctx.drawImage(img, g.plotX, y(eye.hi), g.plotW, y(eye.lo) - y(eye.hi));
  drawEyeAxes(ctx, g, lo, hi, unit);
}

// Fold `shown` records (sharing time axis `t`) at the Eye tab's UI and draw a
// density eye into `canvas`; the level / height / width metrics go to
// `metricsEl`. `perSweep` tints each record with its sweep colour.
function drawEye(canvas, shown, t, perSweep, metricsEl) {
  const say = (msg) => {
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    metricsEl.innerHTML = `<div class="note wide">${msg}</div>`;
  };
  const swSel = $("eye-sweep");
  const isSweep = perSweep || (!$("eye-sweep-wrap").hidden);
  const tr = shown[0];
  const ui = parseSI($("eye-ui").value);
  if (!(ui > 0) || t.length < 8) return;
  const tEnd = t[t.length - 1];
  const skipRaw = $("eye-skip").value.trim();
  const tSkip = skipRaw.endsWith("%")
    ? tEnd * parseFloat(skipRaw) / 100 : (parseSI(skipRaw) || 0);
  const nlv = $("eye-mod").value === "auto"
    ? eyeDefaults().mod : parseInt($("eye-mod").value);

  // resample each family record onto a uniform grid
  const osr = 64, dt = ui / osr;
  const n = Math.floor((tEnd - tSkip) / dt);
  if (n < 4 * osr) {
    say("The record is too short for this unit interval.");
    return;
  }
  const records = shown.map((q) => {
    const v = q.values;
    const ys = new Float64Array(n);
    let j = 0;
    for (let i = 0; i < n; i++) {
      const tt = tSkip + i * dt;
      while (j < t.length - 2 && t[j + 1] < tt) j++;
      const f = (tt - t[j]) / (t[j + 1] - t[j] || 1);
      ys[i] = v[j] + (v[j + 1] - v[j]) * Math.min(Math.max(f, 0), 1);
    }
    return ys;
  });
  let lo = Infinity, hi = -Infinity;
  for (const ys of records) {
    for (const y of ys) { if (y < lo) lo = y; if (y > hi) hi = y; }
  }
  if (!(hi > lo)) { say("This trace is flat."); return; }
  const pad = 0.08 * (hi - lo);
  lo -= pad; hi += pad;

  // the plot area leaves margins for the time axis [UI] and the amplitude axis
  const { ctx, W, H, dpr } = crispCanvas(canvas);
  const plotX = 52, plotY = 6;
  const plotW = W - plotX - 10, plotH = H - plotY - 34;
  const span = 2 * osr;                       // 2 UI across the plot area
  const px = (k) => plotX + (k / span) * plotW;
  const py = (y) => plotY + plotH - ((y - lo) / (hi - lo)) * plotH;
  // the fold starts at the skip time, not at a symbol boundary: centre the
  // drawing (and the metrics) on the eye's most open phase
  const phase0 = eyeDecisionPhase(records, n, osr, nlv);
  const shift = (osr / 2 - phase0 + osr) % osr;
  const ink3 = cssVar("--ink-3"), rule = cssVar("--line-strong");
  // Persistence, as on a sampling scope: count how often the trace crosses
  // each pixel of one UI and light it accordingly. Swept eyes keep their own
  // plot colour; otherwise the hue is the domain's.
  const domHue = cssVar(tr.domain === "optical" ? "--optical" : "--electrical");
  ctx.save();
  ctx.globalCompositeOperation = isLight() ? "multiply" : "lighter";
  for (const [recs, hue] of perSweep ? records.map((ys, i) => [[ys], traceStroke(shown[i])]) : [[records, domHue]]) {
    const img = eyeDensity(recs, n, osr, shift, Math.max(8, Math.round(plotW * dpr / 2)),
                           Math.max(8, Math.round(plotH * dpr)), lo, hi, hue, 1.3 * dpr);
    for (const rep of [0, 1]) ctx.drawImage(img, plotX + rep * plotW / 2, plotY, plotW / 2, plotH);
  }
  ctx.restore();
  // UI boundaries
  ctx.strokeStyle = rule;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 4]);
  for (const k of [osr / 2, osr, 3 * osr / 2]) {
    ctx.beginPath();
    ctx.moveTo(px(k), plotY); ctx.lineTo(px(k), plotY + plotH); ctx.stroke();
  }
  ctx.setLineDash([]);

  // metrics from samples near the decision phase of each folded UI
  const centre = [];
  for (const ys of records) {
    for (let i = 0; i + 1 < n; i++) {
      const ph = (i + shift) % osr;
      if (Math.abs(ph - osr / 2) <= osr * 0.06) centre.push(ys[i]);
    }
  }
  const km = kmeans1d(centre, nlv);
  const eyes = [];
  for (let e = 0; e + 1 < km.levels.length; e++) {
    const a = km.levels[e], b = km.levels[e + 1];
    // worst-case inner opening between adjacent clusters
    let top = -Infinity, botm = Infinity;
    for (let i = 0; i < centre.length; i++) {
      const y = centre[i];
      if (km.assign[i] === e && y > top) top = y;
      if (km.assign[i] === e + 1 && y < botm) botm = y;
    }
    eyes.push(Math.max(0, botm - top));
  }
  // eye width: longest run of phases where no trajectory comes near a
  // decision threshold (guard band = 5% of the smallest level separation)
  const thrs = [];
  let minSep = Infinity;
  for (let e = 0; e + 1 < km.levels.length; e++) {
    thrs.push(0.5 * (km.levels[e] + km.levels[e + 1]));
    minSep = Math.min(minSep, km.levels[e + 1] - km.levels[e]);
  }
  const guard = 0.05 * minSep;
  const phDist = new Array(osr).fill(Infinity);
  for (const ys of records) {
    for (let i = 0; i < n; i++) {
      const ph = i % osr, y = ys[i];
      for (const thr of thrs) {
        const d = Math.abs(y - thr);
        if (d < phDist[ph]) phDist[ph] = d;
      }
    }
  }
  let run = 0, best = 0;
  for (let k = 0; k < 2 * osr; k++) {          // wrap once around
    if (phDist[k % osr] > guard) { run++; if (run > best) best = run; }
    else run = 0;
  }
  const widthUI = Math.min(best, osr) / osr;

  const unit = tr.unit || "";
  // say whether these metrics pool several swept eyes or describe just one
  const swNote = !isSweep ? "" : perSweep ? `${records.length} eyes overlaid` : swSel.value;
  const q = (x) => escapeHtml(fmtQty(x, unit));
  metricsEl.innerHTML =
    statHtml("Eye height", q(Math.min(...eyes)), eyes.length > 1 ? eyes.map(q).join(" / ") : "")
    + statHtml("Eye width", `${(widthUI * 100).toFixed(0)}% UI`, `${centre.length} samples`)
    + statHtml("Levels", km.levels.map(q).join(" / "), escapeHtml(swNote), "wide long");

  // decided levels
  ctx.strokeStyle = ink3;
  ctx.setLineDash([1, 5]);
  for (const l of km.levels) {
    ctx.beginPath();
    ctx.moveTo(plotX, py(l)); ctx.lineTo(plotX + plotW, py(l)); ctx.stroke();
  }
  ctx.setLineDash([]);
  drawEyeAxes(ctx, { plotX, plotY, plotW, plotH }, lo, hi, unit);
}

// Frame, ticks and labels around an eye's plot area.
function drawEyeAxes(ctx, { plotX, plotY, plotW, plotH }, lo, hi, unit) {
  const ink3 = cssVar("--ink-3");
  const y = (v) => plotY + plotH - ((v - lo) / (hi - lo)) * plotH;
  ctx.strokeStyle = cssVar("--line-strong");
  ctx.lineWidth = 1;
  ctx.strokeRect(plotX + 0.5, plotY + 0.5, plotW - 1, plotH - 1);
  // amplitude ticks on round values, time ticks every half UI
  ctx.font = PLOT_FONT;
  ctx.fillStyle = ink3;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const raw = (hi - lo) / Math.max(2, plotH / 48), mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].find((m) => m * mag >= raw) * mag;
  const top = Math.max(Math.abs(lo), Math.abs(hi));
  const num = top >= 0.1 && top < 1e4 ? plainNum : tickNum(unit);
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    const val = Math.abs(v) < step / 1e6 ? 0 : v;
    ctx.fillRect(plotX - 4, y(val), 4, 1);
    ctx.fillText(num(val), plotX - 8, y(val));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let i = 0; i <= 4; i++) ctx.fillText((i / 2).toFixed(1), plotX + plotW * i / 4, plotY + plotH + 5);
  ctx.fillText("time [UI]", plotX + plotW / 2, plotY + plotH + 19);
  ctx.textAlign = "left";
  ctx.fillStyle = cssVar("--ink");
  if (unit) ctx.fillText(prettyUnit(unit), plotX + 7, plotY + 6);
}

// size a canvas's pixels to its laid-out box, in device pixels
function crispCanvas(canvas, w = canvas.clientWidth, h = canvas.clientHeight) {
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(w, 160), H = Math.max(h, 120);
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  return { ctx, W, H, dpr };
}

// One UI of a folded eye as a hit-count image: `cols` x `rows` pixels, brighter
// where the records pass more often (log scale, so rare edges stay visible).
function eyeDensity(records, n, osr, shift, cols, rows, lo, hi, hue, thick) {
  const hits = new Float32Array(cols * rows);
  const row = (y) => (rows - 1) * (1 - (y - lo) / (hi - lo));
  const dx = cols / osr;
  for (const ys of records) {
    for (let i = 0; i + 1 < n; i++) {
      const xa = ((i + shift) % osr) * dx;
      const ra = row(ys[i]), rb = row(ys[i + 1]);
      const slope = (rb - ra) / dx, reach = Math.max(thick, Math.abs(slope)) / 2;
      for (let c = Math.ceil(xa); c < xa + dx && c < cols; c++) {
        const mid = ra + slope * (c - xa);
        const top = mid - reach, bot = mid + reach;
        const w = 1 / (2 * reach);           // a steep edge spreads its hit
        for (let r = Math.max(0, Math.floor(top)); r <= bot && r < rows; r++)
          hits[r * cols + c] += w * (Math.min(r + 1, bot) - Math.max(r, top));
      }
    }
  }
  let max = 0;
  for (const v of hits) if (v > max) max = v;
  const cv = document.createElement("canvas");
  cv.width = cols; cv.height = rows;
  const ctx = cv.getContext("2d");
  ctx.fillStyle = hue;                      // let the canvas parse any CSS colour
  const base = [1, 3, 5].map((k) => parseInt(ctx.fillStyle.slice(k, k + 2), 16));
  const end = isLight() ? base.map((v) => v * 0.35) : base.map((v) => v + (255 - v) * 0.85);
  const img = ctx.createImageData(cols, rows), px = img.data;
  const norm = 1 / Math.log1p(60);
  for (let i = 0; i < hits.length; i++) {
    if (!hits[i]) continue;
    const u = Math.log1p(60 * hits[i] / max) * norm;
    const m = Math.max(0, (u - 0.55) / 0.45);
    for (let k = 0; k < 3; k++) px[4 * i + k] = base[k] + (end[k] - base[k]) * m;
    px[4 * i + 3] = 255 * Math.min(1, 0.08 + 1.5 * u);
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

// ---------------------------------------------------------------------------
// coherent link report: constellation scatter + EVM / per-cluster EVM / BER
// ---------------------------------------------------------------------------
function drawConstellation(canvas, coh) {
  const { ctx, W, H } = crispCanvas(canvas);
  const m = 12, plotX = m, plotY = m, plotW = W - 2 * m, plotH = H - 2 * m;
  // symmetric range from the reference constellation (with headroom)
  let lim = 0;
  for (let i = 0; i < coh.const_re.length; i++)
    lim = Math.max(lim, Math.abs(coh.const_re[i]), Math.abs(coh.const_im[i]));
  lim *= 1.35;
  if (!(lim > 0)) lim = 1.5;
  const px = (x) => plotX + (x + lim) / (2 * lim) * plotW;
  const py = (y) => plotY + plotH - (y + lim) / (2 * lim) * plotH;
  // axes
  ctx.strokeStyle = cssVar("--line-strong"); ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(px(-lim), py(0)); ctx.lineTo(px(lim), py(0));
  ctx.moveTo(px(0), py(-lim)); ctx.lineTo(px(0), py(lim));
  ctx.stroke();
  // received cloud
  const n = coh.rx_re.length;
  ctx.fillStyle = cssVar(coh.counted.ber > 1e-2 ? "--err" : "--electrical");
  const alpha = Math.max(0.15, Math.min(0.6, 400 / Math.max(n, 1)));
  ctx.globalAlpha = alpha;
  for (let i = 0; i < n; i++) {
    ctx.beginPath();
    ctx.arc(px(coh.rx_re[i]), py(coh.rx_im[i]), 1.6, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  // reference points
  ctx.fillStyle = cssVar("--ink");
  for (let i = 0; i < coh.const_re.length; i++) {
    ctx.beginPath();
    ctx.arc(px(coh.const_re[i]), py(coh.const_im[i]), 3, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function renderCoherent(holder, coh) {
  const c = coh.counted;
  const cfo = Math.abs(coh.freq_offset_hz) > 1
    ? `${fmtSI(coh.freq_offset_hz)}Hz` : "—";
  // per-cluster EVM (16/64-QAM): compact worst/mean summary
  const cl = coh.clusters || [];
  const evms = cl.filter((x) => x.count > 0).map((x) => x.evm);
  const clTxt = evms.length
    ? `${(Math.min(...evms) * 100).toFixed(1)}–${(Math.max(...evms) * 100).toFixed(1)}%
       (mean ${(evms.reduce((a, b) => a + b, 0) / evms.length * 100).toFixed(1)}%)`
    : "—";
  holder.insertAdjacentHTML("beforeend", `
    <div class="link-grid">
      <div class="stats">${statHtml("EVM", `${coh.evm_pct.toFixed(2)}%`, `${coh.evm_db.toFixed(1)} dB rms`)}
        ${statHtml("SNR", `${coh.snr_db.toFixed(1)} dB`)}${berStat(c)}
        ${statHtml("BER estimate, EVM fit", sciHtml(coh.ber_evm))}</div>
      <table class="kv">
        <tr><th>Modulation</th><td>${coh.name}, ${coh.pattern}, UI ${fmtQty(coh.ui, "s")}</td></tr>
        <tr><th>EVM per cluster</th><td>${clTxt}</td></tr>
        <tr><th>Symbol errors</th><td>${c.sym_errors} of ${c.symbols}</td></tr>
        <tr><th>Equalizer</th><td>${coh.eq === "ls" ? "complex FFE, least squares" : coh.eq}</td></tr>
        <tr><th>Carrier recovery</th><td>${coh.cpr}, frequency offset ${cfo}, lag ${coh.lag}</td></tr>
      </table>
      <div id="link-plot"><canvas></canvas></div>
    </div>`);
  const box = holder.querySelector("#link-plot"), canvas = box.firstElementChild;
  const side = Math.max(220, Math.min(box.clientWidth, $("results-body").clientHeight - 120));
  canvas.style.width = canvas.style.height = `${side}px`;
  drawConstellation(canvas, coh);
}

// 2.4e-12 as 2.4 x 10^-12
function sciHtml(x) {
  if (x === null || x === undefined || !isFinite(x)) return "—";
  if (x === 0) return "0";
  const [m, e] = Number(x).toExponential(1).split("e");
  return `${m}&times;10<sup style="font-size:.65em">${+e}</sup>`;
}
// counted bit errors; with none seen, the bound the record length supports
function berStat(c) {
  return statHtml("BER", c.bit_errors === 0 ? "No errors" : sciHtml(c.ber),
    `${c.bit_errors} errors in ${c.bits} bits`);
}

// link report tab: BER/Q metrics + bathtub (transient) or pulse/COM (pulse)
// ---------------------------------------------------------------------------
function renderLink() {
  const holder = $("link-report");
  linkPlots.forEach((p) => p.destroy());
  linkPlots = [];
  holder.innerHTML = "";
  const { optim: opt, coherent: coh, ami, link: rep, pulse: pul } = escapeStrings({
    optim: lastResult?.optim, coherent: lastResult?.coherent, ami: lastResult?.ami,
    link: lastResult?.link, pulse: lastResult?.pulse });
  if (opt) {
    const rows = opt.best.map((b, i) =>
      `<tr><th>${b.inst}.${b.param}</th><td>${flowParamFmt(b.value)}</td>
       <td class="num">${Number.isFinite(opt.sens[i]) ? opt.sens[i].toExponential(2) : "—"}</td></tr>`)
      .join("");
    const div = document.createElement("div");
    div.className = "link-grid";
    div.innerHTML = `
      <table class="kv">
        <tr><th>Objective</th><td colspan="2">${opt.objective},
          ${opt.maximize ? "maximized" : "minimized"}</td></tr>
        <tr><th>Best value</th><td colspan="2"><b>${flowParamFmt(opt.best_obj)}</b>
          after ${opt.evals} ${opt.corners
            ? `points &times; ${opt.evals_per_point} corners` : "runs"}</td></tr>
        ${opt.corners ? `<tr><th>${opt.aggregate} of</th><td colspan="2">${
          Object.entries(opt.corners).map(([c, v]) =>
            `${c === opt.plotted_corner ? `<b>${c}</b>` : c} ${fmtSI(v)}`).join(" &middot; ")}
          <span class="link-hint">(plots: ${opt.plotted_corner})</span></td></tr>` : ""}
        <tr><th></th><td class="dim">Optimum</td><td class="dim">Sensitivity</td></tr>
        ${rows}
        <tr><td colspan="3"><button id="btn-opt-apply" class="btn primary">Apply to schematic</button></td></tr>
      </table>`;
    holder.appendChild(div);
    div.querySelector("#btn-opt-apply").addEventListener("click", () => {
      commit(() => {
        for (const b of lastResult.optim.best) {
          const inst = state.instances[b.inst];
          if (inst) { inst.settings = inst.settings || {}; inst.settings[b.param] = b.value; }
        }
      });
      renderInspector();
      toastUndo("Applied the optimum to the schematic");
    });
    // fall through: also show link/pulse cards from the final run, if any
  }
  if (coh) { renderCoherent(holder, coh); return; }
  if (ami) renderAmi(holder, ami);
  if ((opt || ami) && !rep && !pul) return;
  if (!rep && !pul) {
    holder.innerHTML = `<div class="empty">No link report for this run. Set &ldquo;BER at probe&rdquo; under
      Measure (the circuit needs a PRBS source), then run a transient. Rx&nbsp;FFE and Rx&nbsp;DFE blocks
      on the receive path equalize it. A QAM source, IQ&nbsp;modulator and coherent&nbsp;receiver with both
      rails probed give a constellation; the Pulse analysis gives an ISI-limited figure of merit.</div>`;
    return;
  }
  const fmtTaps = (taps) => taps.map((v) => v.toFixed(3)).join(", ") || "—";
  if (rep) {
    const c = rep.counted, q = rep.qfit;
    const eqMode = rep.adaptive
      ? ` <span class="link-hint">(LMS, rate ${rep.adapt_rate})</span>`
      : (rep.ffe_taps.length > 1 || rep.dfe_taps.length
        ? ' <span class="link-hint">(least-squares)</span>' : "");
    holder.insertAdjacentHTML("beforeend", `
      <div class="link-grid">
        <div class="stats">${berStat(c)}
          ${q.ok ? statHtml("BER estimate, Q fit", sciHtml(q.ber_est))
            + statHtml(q.q.length > 1 ? "Q, worst eye" : "Q", Math.min(...q.q).toFixed(2),
                       q.q.length > 1 ? q.q.map((x) => x.toFixed(2)).join(" / ") : "") : ""}
          ${rep.tdecq ? statHtml("TDECQ", `${rep.tdecq.tdecq_db.toFixed(2)} dB`, rep.tdecq.tdecq_raw_db == null
            ? "eye closed unequalized" : `${rep.tdecq.tdecq_raw_db.toFixed(2)} dB unequalized`) : ""}</div>
        <table class="kv">
          <tr><th>Received at</th><td>${rep.probe}, ${rep.pattern}
            ${rep.nlv === 4 ? "PAM4" : "NRZ"}, UI ${fmtQty(rep.ui, "s")}</td></tr>
          <tr><th>Sampling phase</th><td>${(rep.sampling_phase_ui * 100).toFixed(0)}%
            UI, lag ${rep.lag_ui} UI, corr ${rep.corr.toFixed(3)}</td></tr>
          <tr><th>Symbol errors</th><td>${c.sym_errors} of ${c.symbols}</td></tr>
          ${q.ok ? `
          <tr><th>Levels</th><td>${q.levels.map((x) => fmtQty(x, rep.unit || "")).join(" / ")}</td></tr>`
          : `<tr><th>Q fit</th><td>${q.reason || "failed"}</td></tr>`}
          ${rep.tdecq ? `
${rep.tdecq.family === "outer" ? "" : `<tr><th>OMA</th><td>Crossing point
            <span class="link-hint">(set the PRBS sequence to prbs+oma, or run a full PRBS-13Q, for OMA_outer)</span></td></tr>`}
          <tr><th>TDECQ ref. EQ</th><td>${fmtTaps(rep.tdecq.ffe_taps)}${
              (rep.tdecq.dfe_b || []).length ? ` + DFE b ${fmtTaps(rep.tdecq.dfe_b)}` : ""}
            <span class="link-hint">(${rep.tdecq.standard ? `${rep.tdecq.standard}; ` : ""}C<sub>eq</sub> ${rep.tdecq.ceq.toFixed(3)};
            BT4 ref Rx at baud/2, SER ${rep.tdecq.ser}, S ${fmtSI(rep.tdecq.s_noise_mw * 1e-3)}W)</span></td></tr>` : ""}
          ${rep.adc ? `
          <tr><th>RX ADC</th><td>${rep.adc.n_bits} bits, ${fmtSI(rep.adc.vfs)}V p-p,
            ${fmtSI(rep.adc.lsb)}V/LSB, ${(rep.adc.clipped * 100).toFixed(2)}% clipped in second half</td></tr>` : ""}
          ${Number.isFinite(rep.snr_db) ? `
          <tr><th>Slicer SNR</th><td>${rep.snr_db.toFixed(2)} dB</td></tr>` : ""}
          <tr><th>RX FFE taps</th><td>${fmtTaps(rep.ffe_taps)}${eqMode}</td></tr>
          <tr><th>RX DFE taps</th><td>${fmtTaps(rep.dfe_taps)}</td></tr>
        </table>
        <div id="link-plot"></div>
      </div>`);
    const tub = rep.bathtub;
    if (tub && tub.phase_ui.length > 4) {
      const opts = {
        width: Math.max(280, holder.querySelector("#link-plot").clientWidth),
        height: Math.max(200, $("results-body").clientHeight - 130),
        scales: { x: { time: false } },
        axes: [
          plotAxis("sampling phase [UI]"), plotAxis("log10(BER)", { size: 46 }),
        ],
        series: [
          { label: "phase" },
          { label: rep.adc ? "bathtub (pre-ADC)" : "bathtub", stroke: cssVar("--ink"), width: 1.6,
            value: (u, v) => v == null ? "" : v.toFixed(2) },
        ],
        cursor: { drag: { x: true, y: false } },
      };
      linkPlots.push(new uPlot(opts, [tub.phase_ui, tub.log10_ber],
                           holder.querySelector("#link-plot")));
    }
    return;
  }
  // pulse / COM report
  holder.insertAdjacentHTML("beforeend", `
    <div class="link-grid">
      <div class="stats">${statHtml("ISI-limited figure of merit", `${pul.fom_db.toFixed(1)} dB`,
          "half eye over rms residual ISI")}
        ${statHtml("Residual ISI, rms", sciHtml(pul.sigma_isi))}</div>
      <table class="kv">
        <tr><th>Probe</th><td>${pul.probe}, ${pul.levels === 4 ? "PAM4" : "NRZ"}, UI ${fmtQty(pul.ui, "s")}</td></tr>
        <tr><th>Raw cursor</th><td>${fmtSI(pul.h_raw_peak)} at symbol
          ${pul.cursor}</td></tr>
        <tr><th>Wiener FFE taps</th><td>${fmtTaps(pul.ffe_taps)}</td></tr>
        <tr><th>DFE taps</th><td>${fmtTaps(pul.dfe_taps)}</td></tr>
      </table>
      <div id="link-plot"></div>
    </div>`);
  const n = pul.h.length;
  const idx = Array.from({ length: n }, (_, i) => i - pul.cursor);
  const eqAligned = new Array(n).fill(null);
  for (let i = 0; i < n; i++) {
    const j = i - pul.cursor + pul.eq_cursor;
    if (j >= 0 && j < pul.eq_pulse.length) eqAligned[i] = pul.eq_pulse[j];
  }
  const opts = {
    width: Math.max(280, holder.querySelector("#link-plot").clientWidth),
        height: Math.max(200, $("results-body").clientHeight - 130),
    scales: { x: { time: false } },
    axes: [
      plotAxis("symbol"), plotAxis("normalised", { size: 46 }),
    ],
    series: [
      { label: "k" },
      { label: "pulse h[k]", stroke: cssVar("--electrical"), width: 1.6,
        points: { show: true, size: 5 } },
      { label: "after EQ", stroke: cssVar("--ink"), width: 1.6, dash: [5, 4],
        points: { show: true, size: 4 } },
    ],
    cursor: { drag: { x: true, y: false } },
  };
  linkPlots.push(new uPlot(opts, [idx, pul.h, eqAligned],
                       holder.querySelector("#link-plot")));
}

// Decision phase of a folded eye (0..osr-1): the middle of the widest run of
// phases whose samples keep the most distance from every level threshold
// (levels from a k-means over all samples, so transitions only blur them).
function eyeDecisionPhase(records, n, osr, nlv) {
  const total = records.length * n;
  // an odd stride never aliases onto one phase (osr is a power of two)
  const stride = total > 200000 ? (Math.ceil(total / 200000) | 1) : 1;
  const all = [];
  for (const ys of records) for (let i = 0; i < n; i += stride) all.push(ys[i]);
  const levels = kmeans1d(all, nlv).levels;
  const thrs = [];
  for (let e = 0; e + 1 < levels.length; e++) thrs.push(0.5 * (levels[e] + levels[e + 1]));
  const dist = new Array(osr).fill(Infinity);
  for (const ys of records) {
    for (let i = 0; i < n; i++) {
      const ph = i % osr;
      for (const thr of thrs) {
        const d = Math.abs(ys[i] - thr);
        if (d < dist[ph]) dist[ph] = d;
      }
    }
  }
  const top = Math.max(...dist);
  if (!isFinite(top) || top <= 0) return osr / 2;
  // longest circular run within 2 % of the best margin; its centre
  const ok = dist.map((d) => d >= 0.98 * top);
  let bestLen = 0, bestEnd = osr / 2, run = 0;
  for (let k = 0; k < 2 * osr; k++) {
    if (ok[k % osr]) { run++; if (run > bestLen && run <= osr) { bestLen = run; bestEnd = k; } }
    else run = 0;
  }
  return Math.round(bestEnd - (bestLen - 1) / 2) % osr;
}

// IBIS-AMI Rx report (webapp/amilink.py): statistical + time-domain flows
// ---------------------------------------------------------------------------
const AMI_COLORS = ["#6ecbf5", "#f0b46e", "#8fd18f", "#f08fb0", "#c39bf0",
  "#e6e67a", "#7ae6d2", "#f07a7a", "#a0a0ff", "#ffa0d0", "#d0ffa0", "#a0d0ff"];

function amiAxes(xlabel, ylabel) {
  return [plotAxis(xlabel), plotAxis(ylabel, { size: 46 })];
}

function drawBerMap(canvas, map) {
  // log10(BER) over phase (x) and threshold (y): the open eye keeps the panel's
  // colour, ink builds up with the error rate; outlines at 1e-6 and 1e-12
  const { ctx, W, H } = crispCanvas(canvas), m = 34;
  const z = map.log10_ber, nv = z.length, np = z[0].length;
  const cw = (W - 2 * m) / np, ch = (H - 2 * m) / nv;
  const at = (i, j) => z[i]?.[j] ?? -30;
  ctx.fillStyle = cssVar("--electrical");
  for (let i = 0; i < nv; i++) {
    for (let j = 0; j < np; j++) {
      ctx.globalAlpha = 0.45 * Math.min(1, Math.max(0, (at(i, j) + 16) / (16 + Math.log10(0.5)))) ** 1.6;
      const x = Math.round(m + j * cw), y = Math.round(H - m - (i + 1) * ch);
      ctx.fillRect(x, y, Math.round(m + (j + 1) * cw) - x, Math.round(H - m - i * ch) - y);
    }
  }
  ctx.globalAlpha = 1; ctx.strokeStyle = cssVar("--ink"); ctx.lineWidth = 1.25;
  for (const [level, dash] of [[-6, []], [-12, [3, 3]]]) {
    ctx.setLineDash(dash); ctx.beginPath();
    for (let i = 0; i < nv; i++) {
      for (let j = 0; j < np; j++) {
        const x = m + (j + 1) * cw, y = H - m - (i + 1) * ch, over = at(i, j) > level;
        if (j + 1 < np && over !== at(i, j + 1) > level) { ctx.moveTo(x, y); ctx.lineTo(x, y + ch); }
        if (i + 1 < nv && over !== at(i + 1, j) > level) { ctx.moveTo(x - cw, y); ctx.lineTo(x, y); }
      }
    }
    ctx.stroke();
  }
  ctx.setLineDash([]); ctx.lineWidth = 1; ctx.strokeStyle = cssVar("--line-strong");
  ctx.strokeRect(m + 0.5, m + 0.5, W - 2 * m - 1, H - 2 * m - 1);
  ctx.fillStyle = cssVar("--ink-2"); ctx.font = PLOT_FONT;
  const ph = map.phase_ui, vv = map.v;
  ctx.fillText(`${ph[0].toFixed(2)}`, m, H - m + 14);
  ctx.fillText(`${ph[ph.length - 1].toFixed(2)} UI`, W - m - 34, H - m + 14);
  ctx.fillText(`${(vv[vv.length - 1] * 1e3).toFixed(0)} mV`, m + 5, m + 14);
  ctx.fillText(`${(vv[0] * 1e3).toFixed(0)} mV`, m + 5, H - m - 6);
  ctx.fillText("Statistical eye: BER 1e-6 solid, 1e-12 dashed", m, 14);
}

function renderAmi(holder, ami) {
  const fmtE = (x) => (x === null || x === undefined) ? "\u2014"
    : (x === 0 ? "0" : Number(x).toExponential(2));
  const c = ami.td.counted;
  const eyes = ami.stat.eyes.map((e, i) =>
    `${ami.stat.eyes.length > 1 ? `eye ${i}: ` : ""}${(e["height_v@1e-06"] * 1e3).toFixed(1)} mV
     &times; ${e["width_ui@1e-06"].toFixed(3)} UI @1e-6,
     ${(e["height_v@1e-12"] * 1e3).toFixed(1)} mV &times; ${e["width_ui@1e-12"].toFixed(3)} UI @1e-12`)
    .join("<br>");
  // adaptation: one row per reported quantity (and per tap), Init's design
  // against the value at the end of GetWave; rows that moved are marked
  const flat = (params) => {
    const out = {};
    for (const [k, v] of Object.entries(params || {})) {
      if (k === "symbols") continue;
      if (Array.isArray(v)) v.forEach((x, i) => { out[`${k}[${i}]`] = +x; });
      else if (typeof v === "number") out[k] = v;
    }
    return out;
  };
  const init = flat(ami.init_params);
  const fin = flat(ami.final_params);
  const fmtV = (x) => (x === undefined ? "\u2014" : Math.abs(x) >= 1e4 || (x !== 0 && Math.abs(x) < 1e-3)
    ? x.toExponential(3) : (+x).toPrecision(4));
  const adaptRows = [...new Set([...Object.keys(init), ...Object.keys(fin)])].map((k) => {
    const a = init[k];
    const b = fin[k];
    const moved = a !== undefined && b !== undefined
      && Math.abs(b - a) > 1e-4 * Math.max(Math.abs(a), Math.abs(b), 1e-12);
    return `<tr class="${moved ? "moved" : ""}"><td>${k}</td><td>${fmtV(a)}</td>
      <td>${fmtV(b)}</td></tr>`;
  }).join("");
  const div = document.createElement("div");
  div.className = "link-grid";
  div.innerHTML = `<div class="stats">${berStat(c)}
      ${statHtml("Statistical BER estimate", sciHtml(ami.stat.ber), `${sciHtml(ami.stat.ber_lti)} as pure LTI`)}
      ${statHtml("BER estimate, Q fit", sciHtml(ami.td.qfit_ber))}</div>
    <div style="display:flex;flex-direction:column;gap:16px;min-width:0">
    <table class="kv">
      <tr><th>IBIS-AMI Rx</th><td><b>${ami.model}</b> (${ami.where}) on
        ${ami.probe}, ${ami.modulation}, UI ${fmtSI(ami.ui)}s</td></tr>
      <tr><th>Counted BER</th><td>GetWave with its recovered clock,
        after ${ami.td.skip} ignored UI</td></tr>
      <tr><th>Statistical BER estimate</th><td>${fmtE(ami.stat.ber)}
        <span class="link-hint">(Init on the channel estimated from the probe;
        noise ${fmtSI(ami.noise_at_slicer)}V incl. ${fmtSI(ami.distortion_at_slicer)}V
        of nonlinear distortion at the slicer${(ami.level_offsets || []).length
          ? `, level shifts ${ami.level_offsets.map((x) => fmtSI(x) + "V").join(" / ")}` : ""}.
        As pure LTI: ${fmtE(ami.stat.ber_lti)})</span></td></tr>
      <tr><th>eye</th><td>${eyes}</td></tr>
      <tr><th>CDR samples at</th><td>${ami.td.sampling_phase_ui >= 0 ? "+" : ""}${ami.td.sampling_phase_ui.toFixed(3)}
        UI from the pulse peak</td></tr>
      <tr><th>linear fit</th><td>${(100 * ami.linear_residual).toFixed(1)} % residual
        <span class="link-hint">(how far the link is from the LTI channel
        Init assumes)</span></td></tr>
      <tr><th>Init</th><td class="link-hint">${ami.init_message ?? ""}</td></tr>
    </table>
    <table class="ami-adapt">
      <tr><th colspan="3">Rx adaptation <span class="link-hint">(Init's design
        &rarr; the end of GetWave; highlighted rows moved; vs time in the
        chart${ami.td.trace_t_ui.length > 1 ? "" : " (no trace)"})</span></th></tr>
      <tr class="hdr"><td>quantity</td><td>Init</td><td>end</td></tr>
      ${adaptRows}
    </table></div>
    <div id="ami-plots"></div>`;
  holder.appendChild(div);
  const box = div.querySelector("#ami-plots");
  const ph = Math.max(180, Math.min(260, $("results").clientHeight - 60));
  const canvas = document.createElement("canvas");
  canvas.style.cssText = `width:300px;height:${ph}px`;
  box.appendChild(canvas);
  drawBerMap(canvas, ami.stat.map);

  // bathtubs: statistical per eye + time domain on a common phase grid
  const xs = [...new Set([...ami.stat.bathtubs[0].phase_ui,
    ...ami.td.bathtub.phase_ui])].sort((a, b) => a - b);
  const on = (px, py) => xs.map((x) => { const k = px.indexOf(x); return k >= 0 ? py[k] : null; });
  const tubSeries = [{ label: "phase" }];
  const tubData = [xs];
  ami.stat.bathtubs.forEach((tb, i) => {
    tubSeries.push({ label: ami.stat.bathtubs.length > 1 ? `stat eye ${i}` : "statistical",
      stroke: traceInk(AMI_COLORS[i]), width: 1.5, spanGaps: true });
    tubData.push(on(tb.phase_ui, tb.log10_ber));
  });
  tubSeries.push({ label: "time domain", stroke: cssVar("--ink"), width: 0,
    points: { show: true, size: 4, fill: cssVar("--ink") } });
  tubData.push(on(ami.td.bathtub.phase_ui, ami.td.bathtub.log10_ber));
  const tub = document.createElement("div");
  box.appendChild(tub);
  linkPlots.push(new uPlot({ width: 330, height: ph, scales: { x: { time: false },
    y: { range: [-16, 0] } }, axes: amiAxes("sampling phase [UI]", "log10 BER"),
    series: tubSeries }, tubData, tub));

  // adaptation trace: every varying quantity the model reported per call
  const t = ami.td.trace_t_ui;
  const keys = Object.keys(ami.td.series).filter((k) => {
    const v = ami.td.series[k].filter((x) => x !== null);
    return v.length && Math.max(...v) - Math.min(...v) > 1e-12
      && !/fom|peaking/.test(k);
  });
  if (t.length > 1 && keys.length) {
    const ad = document.createElement("div");
    ad.innerHTML = `<div class="ami-plot-title">Rx adaptation vs time
      (GetWave; click legend entries to show / hide)</div>`;
    box.appendChild(ad);
    // ppm and gain live on other scales: listed, toggled on from the legend
    linkPlots.push(new uPlot({ width: 420, height: ph, scales: { x: { time: false } },
      axes: amiAxes("time [UI]", "adaptation"),
      series: [{ label: "UI" }, ...keys.map((k, i) => ({
        label: k, stroke: traceInk(AMI_COLORS[i % AMI_COLORS.length]), width: 1.2,
        show: !/ppm|agc_gain|symbols/.test(k) }))] },
    [t, ...keys.map((k) => ami.td.series[k])], ad));
  }
}

/* tiny 1-D k-means for eye levels (k = 2 or 4), quantile-initialised */
function kmeans1d(xs, k) {
  const sorted = [...xs].sort((a, b) => a - b);
  let levels = Array.from({ length: k }, (_, i) =>
    sorted[Math.floor((i + 0.5) / k * sorted.length)]);
  const assign = new Array(xs.length).fill(0);
  for (let iter = 0; iter < 24; iter++) {
    for (let i = 0; i < xs.length; i++) {
      let best = 0, bd = Infinity;
      for (let c = 0; c < k; c++) {
        const d = Math.abs(xs[i] - levels[c]);
        if (d < bd) { bd = d; best = c; }
      }
      assign[i] = best;
    }
    const sum = new Array(k).fill(0), cnt = new Array(k).fill(0);
    for (let i = 0; i < xs.length; i++) { sum[assign[i]] += xs[i]; cnt[assign[i]]++; }
    let moved = 0;
    for (let c = 0; c < k; c++) {
      if (!cnt[c]) continue;
      const nl = sum[c] / cnt[c];
      moved += Math.abs(nl - levels[c]);
      levels[c] = nl;
    }
    if (moved < 1e-12) break;
  }
  levels.sort((a, b) => a - b);
  // re-assign against sorted levels so eye pairing is ordered
  for (let i = 0; i < xs.length; i++) {
    let best = 0, bd = Infinity;
    for (let c = 0; c < k; c++) {
      const d = Math.abs(xs[i] - levels[c]);
      if (d < bd) { bd = d; best = c; }
    }
    assign[i] = best;
  }
  return { levels, assign };
}
document.querySelectorAll(".rtab").forEach((b) =>
  b.addEventListener("click", () => setResultsTab(b.dataset.tab)));
$("btn-results-close").addEventListener("click", hideResults);
$("btn-results-max").addEventListener("click", () => {
  $("btn-results-max").classList.toggle("on", document.body.classList.toggle("results-max"));
});
$("btn-results-toggle").addEventListener("click", () =>
  ($("results").classList.contains("collapsed") ? showResults() : hideResults()));

$("btn-csv").addEventListener("click", () => {
  if (!lastResult?.ok || !lastResult.traces) return;
  const res = lastResult;
  const traces = visibleTraces(res.traces);  // export matches what's plotted
  const cols = [res.xlabel || "x", ...traces.map((t) => `${t.name} [${t.unit}]`)];
  let csv = cols.join(",") + "\n";
  for (let i = 0; i < res.x.length; i++) {
    csv += [res.x[i], ...traces.map((t) => t.values[i])].join(",") + "\n";
  }
  // append each extra plot (optical spectra, spec()/psd() results) as its own
  // block: they live on a different x axis (wavelength/frequency), so they get
  // their own header + rows below a blank separator line
  for (const ep of res.extra_plots || []) {
    const eTraces = ep.traces || [];
    if (!eTraces.length) continue;
    const eCols = [ep.xlabel || "x",
      ...eTraces.map((t) => `${t.name} [${t.unit || ep.yunit || "-"}]`)];
    csv += "\n" + eCols.join(",") + "\n";
    for (let i = 0; i < ep.x.length; i++) {
      csv += [ep.x[i], ...eTraces.map((t) => t.values[i])].join(",") + "\n";
    }
  }
  download("photonflux_results.csv", csv, "text/csv");
});

// ---------------------------------------------------------------------------
// save / load / examples
// ---------------------------------------------------------------------------
function download(name, text, mime) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: mime }));
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

function saveJSON() {
  const name = (tabs[activeTab]?.title || "circuit").replace(/[^\w.-]+/g, "_");
  download(`${name}.json`, JSON.stringify(
    { title: tabs[activeTab]?.title || "photonflux circuit",
      schematic: state, ...flowDocFields() },
    null, 2), "application/json");
}
$("file-load").addEventListener("change", async () => {
  const f = $("file-load").files[0];
  if (!f) return;
  $("file-load").value = "";
  try {
    const doc = JSON.parse(await f.text());
    if (doc.format === "photonflux-1") return previewExperiment(doc);
    // don't clobber work in progress: open in a fresh tab unless this one is empty
    if (!docEmpty(state)) newTab();
    loadDocument(doc);
    tabs[activeTab].title = f.name.replace(/\.json$/i, "");
    renderTabStrip();
    autosave();
  } catch (e) { setHint(`Could not open ${f.name}: ${e}`, true); }
});

function clearSchematic() {
  const t = tabs[activeTab], flowOn = t.flowOn;
  const { title, experiment, flowResult, flowView, layout } = t, result = lastResult;
  const analysis = flowOn ? t.flowSingle : collectAnalysis();
  selection = null;
  commit(() => { state = { instances: {}, wires: [], probes: [], notes: [],
    globals: { baud: DEFAULT_BAUD } }; resolveSheet(); });
  t.title = "";
  flowSetMode(false);           // its steps are about the parts that went
  dropResults();
  renderTabStrip(); renderInspector();
  toastUndo("Cleared the schematic", () => {
    Object.assign(t, { title, experiment, flowResult, flowView, layout });
    paintResult(result);
    applyAnalysis(analysis);    // (it names probes, which are back)
    flowSetMode(flowOn);
    flowSyncResultsBar(); flowRenderSteps(); flowRenderTab(); layoutCheckout();
    if (result || flowResult || layout) showResults();
    updateExperimentBar(); renderTabStrip(); renderInspector(); autosave();
  });
}

$("btn-undo").addEventListener("click", undo);
$("btn-redo").addEventListener("click", redo);
$("btn-newtab").addEventListener("click", newTab);
$("btn-fit").addEventListener("click", zoomToFit);
$("btn-zoom-in").addEventListener("click", () => zoomBy(1.25));
$("btn-zoom-out").addEventListener("click", () => zoomBy(0.8));
$("zoom-label").addEventListener("click", () => zoomBy(1 / view.k));
$("btn-notes").addEventListener("click", toggleNotes);
$("btn-notes").classList.add("on");
document.querySelectorAll("#canvas-tools [data-tool]").forEach((b) => b.addEventListener("click", () => {
  const t = b.dataset.tool;
  if (t === "probe" && mode.kind !== "probe") armProbe();
  else if (t === "ground" && !(mode.kind === "place" && mode.type === "ground")) armPlacement("ground");
  else { disarm(); render(); }
}));

$("glob-baud").addEventListener("change", () => {
  const v = parseSI($("glob-baud").value);
  if (!(v > 0)) { $("glob-baud").value = fmtNum(globalBaud()); return; }
  commit(() => { state.globals = state.globals || {}; state.globals.baud = v; });
  // the eye folds at the global UI — keep its control in step
  $("eye-ui").value = fmtNum(globalUI());
  if ($("tab-eye").classList.contains("active")) renderEye();
});
$("glob-baud").addEventListener("keydown",
  (e) => { if (e.key === "Enter") e.target.blur(); });
$("glob-corner").addEventListener("change", () => {
  const v = $("glob-corner").value;
  commit(() => { state.globals = state.globals || {}; state.globals.corner = v; });
});

function loadDocument(doc) {
  const sch = doc.schematic || doc;
  commit(() => {
    state = normalizeSchematic(sch);
    adoptGlobals(state);
    resolveSheet();
  });
  selection = null;
  applyAnalysis(doc.analysis);
  dropResults();
  flowLoadDoc(doc);
  $("eye-ui").value = fmtNum(globalUI());   // eye folds at the loaded baud rate
  renderInspector();
  zoomToFit();
}

function zoomToFit() {
  const insts = Object.values(sheet.instances);
  if (!insts.length) return;
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  for (const i of insts) {
    const sym = S[i.type];
    x0 = Math.min(x0, i.x - 20); y0 = Math.min(y0, i.y - 30);
    x1 = Math.max(x1, i.x + sym.w + 20); y1 = Math.max(y1, i.y + sym.h + 30);
  }
  for (const tag of probeTags()) {
    if (!tag) continue;
    x0 = Math.min(x0, tag.bx - 10); x1 = Math.max(x1, tag.bx + tag.w + 10);
    y0 = Math.min(y0, tag.by - 5); y1 = Math.max(y1, tag.by + 21);
  }
  const circuitBox = [x0, y0, x1, y1];
  const notes = document.body.classList.contains("no-notes") ? [] : sheet.notes || [];
  for (const note of notes) {
    const rows = (note.title ? 1 : 0) +
      (note.lines || String(note.text || "").split("\n")).length;
    const longest = (note.lines || String(note.text || "").split("\n"))
      .concat(note.title || []).reduce((m, s) => Math.max(m, s.length), 0);
    const nx = note.x || 0, ny = note.y || 0;
    x0 = Math.min(x0, nx); y0 = Math.min(y0, ny);
    x1 = Math.max(x1, nx + (note.w || longest * 6.1 + 18));
    y1 = Math.max(y1, ny + 18 + rows * 15);
  }
  const r = svg.getBoundingClientRect();
  if (r.width < 60 || r.height < 60) {  // pane hidden/not laid out yet
    view.fit = true;    // the canvas's resize observer fits it once it shows
    return;
  }
  const usable = Math.max(80, r.height - 56);   // the toolbar floats below
  const fit = (bx0, by0, bx1, by1) => Math.min(1.6, Math.max(0.25,
    Math.min(r.width / (bx1 - bx0), usable / (by1 - by0)) * 0.94));
  // Frame the notes too, unless a long note would shrink the circuit itself
  // to under 3/4 of its own fit -- then the circuit wins and the note is a
  // pan away.
  let k = fit(x0, y0, x1, y1);
  const kCircuit = fit(...circuitBox);
  if (k < 0.75 * kCircuit) { [x0, y0, x1, y1] = circuitBox; k = kCircuit; }
  view.k = k;
  view.x = (r.width - (x1 + x0) * k) / 2;
  view.y = (usable - (y1 + y0) * k) / 2;
  view.fit = true;      // stays framed as panels open, until the user moves it
  render();
}

let EXAMPLES = [];      // [{id, title, description, group}], in display order

async function loadExamples() {
  try { EXAMPLES = await (await fetch("/api/examples")).json(); } catch {}
}

// Open a reference testbench (webapp/examples/<id>.json) in a fresh tab, or in
// this one while it is empty, so work in progress is never clobbered. Returns
// the loaded document.
async function openExample(id) {
  const resp = await fetch("/api/examples/" + encodeURIComponent(id));
  if (!resp.ok) throw new Error(`no example ${id}`);
  const doc = await resp.json();
  if (!docEmpty(state)) newTab();
  loadDocument(doc);
  tabs[activeTab].title = doc.title || "";
  renderTabStrip();
  renderInspector();
  autosave();
  return doc;
}
const loadExample = (id) => openExample(id)
  .catch((e) => setHint(`Could not open the example: ${e.message}`, true));

// ---------------------------------------------------------------------------
// boot
// ---------------------------------------------------------------------------
// synthesize a box glyph for catalog types without a hand-drawn symbol
// (user-uploaded .va models): ports split left/right, labels on
function genericSymbol(type, entry) {
  const ports = entry.ports || [];
  const left = ports.filter((_, i) => i % 2 === 0);
  const right = ports.filter((_, i) => i % 2 === 1);
  const rows = Math.max(left.length, right.length, 1);
  const h = Math.max(40, rows * 20 + 20);
  const pins = {};
  left.forEach((p, i) => { pins[p.name] = [0, 20 + i * 20]; });
  right.forEach((p, i) => { pins[p.name] = [100, 20 + i * 20]; });
  return {
    w: 100, h, pins, label: [8, -6], pinLabels: true,
    draw: () => `
      <rect class="body body-fill" x="12" y="4" width="76" height="${h - 8}" rx="5"/>
      ${left.map((p, i) => `<line class="body" x1="0" y1="${20 + i * 20}" x2="12" y2="${20 + i * 20}"/>`).join("")}
      ${right.map((p, i) => `<line class="body" x1="88" y1="${20 + i * 20}" x2="100" y2="${20 + i * 20}"/>`).join("")}
      <text x="18" y="${h / 2 + 3}" style="font-size:8px">${type.replace(/^uva_/, "")}</text>`,
  };
}

function ensureSymbols() {
  for (const [type, entry] of Object.entries(CAT)) {
    if (entry.pdk) {
      S[type] = entry.kind === "pfet" ? S.sky130_pfet : S.sky130_nfet;
      ID_PREFIX[type] = entry.kind === "pfet" ? "XP" : "XN";
      HEADLINE_PARAM[type] = entry.params[0].name;
    } else if (!S[type]) S[type] = genericSymbol(type, entry);
  }
}

// (Re)generate box symbols for the document's subcircuit definitions so their
// instances render with the declared ports. Rebuilt each render so editing a
// definition's ports updates every instance symbol live. Never clobbers a
// built-in symbol (a definition named like a primitive keeps the primitive's).
function syncSubcircuitSymbols() {
  const subs = (state && state.subcircuits) || {};
  for (const [name, def] of Object.entries(subs)) {
    if (CAT[name]) continue;
    S[name] = genericSymbol(name, subcircuitEntry(name, def));
  }
}

// upload a .va model: compiles server-side, appears in the palette
function uploadVa() {
  pickFile(".va", async (content, name) => {
    toast(`Compiling ${name}`);
    const resp = await postJSON("/api/upload_va", { name, content });
    if (!resp.ok) {
      openModal(`${modalHead("The model did not compile")}<pre class="modal-body">${
        escapeHtml(resp.error)}</pre>`, "", "Compile error");
      return;
    }
    CAT = await (await fetch("/api/components")).json();
    ensureSymbols();
    openCats.add(resp.entry.category);
    buildPalette();
    toast([`Added ${resp.entry.label} to the parts list`, ...(resp.warnings || [])].join("\n"),
      { ms: resp.warnings?.length ? 12000 : 0 });
  });
}
$("btn-upva").addEventListener("click", uploadVa);

// coerce a persisted schematic into the in-memory shape (missing collections
// default to empty; wires may be legacy [from, to] pairs)
// sources whose symbol rate is the global baud rate (UI injected on Run)
function isPatternSrc(type) {
  return type === "prbs" || type === "qam_source" || type === "ami_tx";
}

// Older schematics: QAM drive was a PRBS-source mode, and SJ was called
// "periodic jitter" (pj_*). Rewrite them in place to the current parts.
function migrateInstances(insts) {
  for (const inst of Object.values(insts || {})) {
    const st = inst.settings;
    if (inst.type !== "prbs" || !st) continue;
    if (st.mode === "qam") {
      inst.type = "qam_source";
      // the PRBS default order was 7; keep the old symbol stream rather
      // than inheriting the QAM Source's default of 15
      if (!("order" in st)) st.order = 7;
      for (const k of ["mode", "tr", "ffe_pre_db", "ffe_post_db", "rlm_vpi",
                       "rj_ui", "pj_ui", "pj_freq", "dcd_ui"]) delete st[k];
      continue;
    }
    if ("pj_ui" in st) { st.sj_ui = st.pj_ui; delete st.pj_ui; }
    if ("pj_freq" in st) { st.sj_freq = st.pj_freq; delete st.pj_freq; }
    // TX FFE taps were dB knobs (tap = -10^(-dB/20), 0 dB = off); they are
    // now linear, signed ratios to the main cursor
    for (const k of ["ffe_pre", "ffe_post"]) {
      if (!(k + "_db" in st)) continue;
      const db = Number(st[k + "_db"]);
      if (!st[k] && db > 0) st[k] = -(10 ** (-db / 20));
      delete st[k + "_db"];
    }
  }
  return insts;
}

// Names from a file end up in markup all over the page; no legitimate one holds
// these characters, so they are dropped once, here, on the way in.
const cleanName = (s) => String(s ?? "").replace(/[<>&"'`]/g, "_");

function normalizeSchematic(s) {
  const wires = (w) => (w || []).map((e) => {
    const [from, to] = Array.isArray(e) ? e : [e.from, e.to];
    return { from: cleanName(from), to: cleanName(to) };
  });
  // files and links are untrusted, and these values end up in markup
  const num = (v) => (v == null || v === "" || !Number.isFinite(+v) ? undefined : +v);
  const probes = (ps) => (ps || []).map((p) => {
    const q = { ...p, name: cleanName(p.name), at: cleanName(p.at) };
    for (const k of ["specStart", "specStop"]) if (k in q && (q[k] = num(q[k])) === undefined) delete q[k];
    return q;
  });
  const notes = (ns) => (ns || []).map((n) => ({ ...n, x: num(n.x) ?? 0, y: num(n.y) ?? 0 }));
  const instances = (insts) => migrateInstances(Object.fromEntries(Object.entries(insts || {}).map(([id, i]) => {
    const inst = { ...i, type: cleanName(i.type) };
    if (inst.type === "port" && inst.settings?.name)
      inst.settings = { ...inst.settings, name: cleanName(inst.settings.name) };
    if (inst.settings?.domain && inst.settings.domain !== "electrical")
      inst.settings = { ...inst.settings, domain: "optical" };
    return [cleanName(id), inst];
  })));
  // subcircuit definitions ride inside the document so save/load, undo and the
  // notebook mirror round-trip them with everything else
  const subs = {};
  for (const [name, d] of Object.entries((s && s.subcircuits) || {})) {
    const ds = d.schematic || {};
    subs[cleanName(name)] = {
      name: cleanName(d.name || name),
      label: d.label || name,
      params: (d.params || []).map((p) => ({
        name: cleanName(p.name), default: p.default,
        bind: (p.bind || []).map((b) => ({ instance: cleanName(b.instance), param: cleanName(b.param) })),
      })),
      schematic: {
        instances: instances(ds.instances),
        wires: wires(ds.wires),
        probes: probes(ds.probes),
        notes: notes(ds.notes),
        globals: ds.globals || {},
      },
    };
  }
  return {
    instances: instances(s && s.instances),
    wires: wires(s && s.wires),
    probes: probes(s && s.probes),
    notes: notes(s && s.notes),
    subcircuits: subs,
    globals: (s && s.globals) || {},
  };
}

async function boot() {
  initShell();
  // canvas text (axes, eyes) needs the font present before it draws
  await document.fonts.load(PLOT_FONT).catch(() => {});
  CAT = await (await fetch("/api/components")).json();
  ensureSymbols();
  buildPalette();
  $("sel-analysis").dispatchEvent(new Event("change"));

  let loaded = false;
  // multi-tab workspace
  try {
    const ws = JSON.parse(localStorage.getItem(WS_KEY) || "null");
    if (ws && Array.isArray(ws.tabs) && ws.tabs.length) {
      tabs = ws.tabs.map((r) => {
        const t = freshTabRecord();
        t.title = r.title || "";
        t.state = normalizeSchematic(r.state);
        t.view = r.view || null;
        t.analysis = r.analysis || null;
        if (r.runCfg) t.runCfg = r.runCfg;
        t.exprs = r.exprs || "";
        t.flow = r.flow || null;
        t.flowOn = !!(r.flowOn && r.flow);
        t.flowSel = r.flowSel | 0;
        return t;
      });
      loaded = true;    // before checkout: a render failure must not fall
      checkoutTab(Math.min(Math.max(0, ws.active | 0), tabs.length - 1));
    }                   // through and let a later autosave clobber the blob
  } catch {}

  if (!loaded) {
    // legacy single-document autosave -> migrate into tab 0 (the old key is
    // left in place so an older build can still find it)
    try {
      const sch = JSON.parse(localStorage.getItem("photonflux_sch") || "null");
      if (sch && Object.keys(sch.instances || {}).length) {
        const t = freshTabRecord();
        t.state = normalizeSchematic(sch);
        t.exprs = exprText();     // field was seeded from its legacy key above
        tabs = [t];
        checkoutTab(0);
        // analysis config wasn't autosaved, but the sweep pane should survive
        // a plain reload (like the fx panel) — restore it from its legacy key
        restoreRunCfg();
        loaded = true;
      }
    } catch {}
  }

  if (!loaded) {
    // first visit: show the photodiode + TIA example (loadDocument ->
    // applyAnalysis -> restorePaneFromAnalysis sets the pane from the doc)
    tabs = [freshTabRecord()];
    checkoutTab(0);
    try {
      const doc = await (await fetch("/api/examples/01_photodiode_tia")).json();
      loadDocument(doc);
      tabs[activeTab].title = doc.title || "";
      renderTabStrip();
      undoStack.length = 0;     // a fresh session starts with no undo history
      render();
    } catch { render(); }
  }
  renderInspector();
  startMirror();
  initExperiments();
  window.initLab?.();
  window.initInstrument?.();
  window.initRobust?.();
}
document.addEventListener("DOMContentLoaded", boot);     // flow.js and the scripts after it are loaded
