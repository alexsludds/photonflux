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
let selection = null;            // {kind:"inst"|"wire"|"probe", id}
let clipboard = null;            // detached copy of an instance (no id/wires)
let lastPastePos = null;         // {x,y} of the previous paste, for cascading
let pointer = null;              // last pointer world coords over the canvas
let lastResult = null;
let plots = [];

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
    doc: `Subcircuit **${def.label || name}** — double-click an instance to `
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
}

function undo() {
  if (!undoStack.length) return;
  redoStack.push(JSON.stringify(state));
  state = JSON.parse(undoStack.pop());
  selection = null; resolveSheet(); autosave(); render();
}
function redo() {
  if (!redoStack.length) return;
  undoStack.push(JSON.stringify(state));
  state = JSON.parse(redoStack.pop());
  selection = null; resolveSheet(); autosave(); render();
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
const _esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");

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
function newSubcircuit() {
  if (editingSubDef()) {
    setHint("Go back to the top document (breadcrumb) before defining a new subcircuit.", true);
    return;
  }
  const name = (prompt("New subcircuit name (identifier):", _suggestSubName()) || "").trim();
  if (!name) return;
  if (!_IDENT_RE.test(name)) {
    setHint("Subcircuit name must be a plain identifier (letters, digits, _).", true);
    return;
  }
  if ((state.subcircuits && state.subcircuits[name]) || CAT[name]) {
    setHint(`'${name}' already exists.`, true);
    return;
  }
  const label = (prompt("Display label:", name) || name).trim() || name;
  commit(() => {
    state.subcircuits = state.subcircuits || {};
    state.subcircuits[name] = {
      name, label, params: [],
      schematic: { instances: {}, wires: [], probes: [], notes: [], globals: {} },
    };
  });
  buildPalette();
  descendInto(name);
  setHint(`Editing '${label}'. Place a Subcircuit Port for each boundary `
    + `connection, wire it in, then export parameters from the inspector.`);
}

// Breadcrumb bar shown while descended into a definition (created lazily).
function renderCrumb() {
  const wrap = document.getElementById("canvas-wrap");
  if (!wrap) return;
  let bar = $("subcircuit-crumb");
  if (!bar) {
    bar = document.createElement("div");
    bar.id = "subcircuit-crumb";
    bar.style.cssText = "position:absolute;top:8px;left:8px;z-index:5;display:none;"
      + "gap:6px;align-items:center;font:12px/1.4 inherit;background:var(--panel2,#1b1b1b);"
      + "border:1px solid var(--border,#333);border-radius:6px;padding:3px 9px;"
      + "color:var(--text,#ddd);box-shadow:0 1px 4px rgba(0,0,0,.3)";
    wrap.appendChild(bar);
  }
  const t = tabs[activeTab];
  const crumb = (t && t.crumb) || [];
  if (!crumb.length) { bar.style.display = "none"; return; }
  bar.style.display = "flex";
  const link = (d, txt) =>
    `<a data-depth="${d}" style="cursor:pointer;color:var(--accent,#6ecbf5)">${txt}</a>`;
  const parts = [link(0, "top")];
  crumb.forEach((s, i) => {
    const def = state.subcircuits && state.subcircuits[s.name];
    const label = _esc((def && def.label) || s.name);
    parts.push('<span style="opacity:.4">/</span>');
    parts.push(i < crumb.length - 1 ? link(i + 1, label) : `<b>${label}</b>`);
  });
  bar.innerHTML = parts.join(" ");
  bar.querySelectorAll("a[data-depth]").forEach((a) =>
    a.addEventListener("click", () => ascendTo(+a.dataset.depth)));
}

// Inspector shown while editing a definition with nothing selected: manage the
// exported parameters (name, default, and which inner settings they bind to).
function renderSubDefInspector() {
  const body = $("inspector-body");
  const def = activeSubDef();
  if (!def) { body.innerHTML = ""; return; }
  const ports = subcircuitPorts(def);
  const portList = ports.length
    ? ports.map((p) => `${_esc(p.name)} <span class="unit">(${p.domain[0]})</span>`).join(", ")
    : "<i>none — place Subcircuit Port parts</i>";
  let html = `<div class="insp-title">${_esc(def.label || def.name)}</div>
    <div class="insp-type">Subcircuit definition</div>
    <div class="insp-row" style="display:block"><label>Ports</label>
      <div style="margin-top:3px">${portList}</div></div>
    <div class="insp-row" style="display:block;margin-top:8px">
      <label>Exported parameters</label></div>`;
  (def.params || []).forEach((p, i) => {
    const binds = (p.bind || []).map((b) => `${_esc(b.instance)}.${_esc(b.param)}`).join(", ") || "—";
    html += `<div class="insp-row" style="align-items:baseline">
      <span style="flex:1"><b>${_esc(p.name)}</b> = ${_esc(fmtNum(+p.default))}
        <span class="unit" style="display:block">→ ${binds}</span></span>
      <button data-delparam="${i}" class="danger" title="Remove">&#x2715;</button></div>`;
  });
  html += `<button id="insp-addparam" style="margin-top:6px">+ Export parameter</button>
    <div class="insp-doc">Wire each Subcircuit Port's pin to the internal net
      you want to expose. Exported parameters push a value onto the bound inner
      settings when the subcircuit is instantiated.</div>`;
  body.innerHTML = html;
  $("insp-addparam").onclick = () => addExportedParam(def);
  body.querySelectorAll("button[data-delparam]").forEach((btn) => {
    btn.onclick = () => commitAnd(() => def.params.splice(+btn.dataset.delparam, 1));
  });
}

// small helper: commit a mutation then refresh the inspector too
function commitAnd(mut) { commit(mut); renderInspector(); }

function addExportedParam(def) {
  const name = (prompt("Exported parameter name (identifier):", "") || "").trim();
  if (!name) return;
  if (!_IDENT_RE.test(name)) { setHint("Parameter name must be an identifier.", true); return; }
  if ((def.params || []).some((p) => p.name === name)) {
    setHint(`'${name}' is already exported.`, true); return;
  }
  const bindStr = (prompt(
    "Bind to inner setting(s) as REF.param (comma-separated):", "") || "").trim();
  const bind = [];
  for (const tok of bindStr.split(",").map((s) => s.trim()).filter(Boolean)) {
    const dot = tok.indexOf(".");
    if (dot < 1) { setHint(`Bad binding '${tok}' — want REF.param.`, true); return; }
    bind.push({ instance: tok.slice(0, dot), param: tok.slice(dot + 1) });
  }
  let def0 = 0;
  const first = bind[0] && def.schematic.instances[bind[0].instance];
  const dv = prompt("Default value:", String(
    (first && first.settings && first.settings[bind[0].param]) ?? 0));
  if (dv === null) return;
  def0 = parseSI(dv);
  if (isNaN(def0)) def0 = 0;
  commitAnd(() => {
    def.params = def.params || [];
    def.params.push({ name, default: def0, bind });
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
           ...flowDocFields(), selection };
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
  resolveSheet();
  if (t.analysis) applyAnalysis(t.analysis);
  applyRunCfg(t.runCfg);
  $("expr-text").value = t.exprs || "";
  $("eye-skip").value = t.eyeSkip ?? "10%";
  syncGlobalsUI();
  $("eye-ui").value = fmtNum(globalUI());
  renderInspector();
  if (t.view) { view = t.view; render(); }
  else { view = { x: 60, y: 40, k: 1 }; t.view = view; render(); zoomToFit(); }
  lastResult = t.lastResult || null;
  clearResults();               // wipe the previous tab's panes unconditionally
  if (lastResult?.ok) { rerenderResults(); renderLink(); showLog(lastResult); }
  flowCheckout(t);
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

function closeTab(i) {
  const t = tabs[i];
  if (!t) return;
  const st = i === activeTab ? state : t.state;
  if (!docEmpty(st) &&
      !confirm(`Close "${tabTitle(t)}"? Unsaved changes and undo history are lost.`))
    return;
  tabs.splice(i, 1);
  if (!tabs.length) tabs.push(freshTabRecord());
  if (i === activeTab) checkoutTab(Math.min(i, tabs.length - 1));
  else {
    if (i < activeTab) activeTab--;
    renderTabStrip();
  }
  autosave();
}

function renderTabStrip() {
  const holder = $("tabs");
  holder.innerHTML = "";
  tabs.forEach((t, i) => {
    const el = document.createElement("div");
    el.className = "stab" + (i === activeTab ? " active" : "");
    el.title = "Double-click to rename";
    const name = document.createElement("span");
    name.className = "stab-title";
    name.textContent = tabTitle(t);
    const close = document.createElement("span");
    close.className = "stab-close";
    close.title = "Close tab";
    close.textContent = "×";
    el.appendChild(name);
    el.appendChild(close);
    el.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0 || ev.target === close) return;
      if (i !== activeTab) activateTab(i);
    });
    close.addEventListener("click", () => closeTab(i));
    name.addEventListener("dblclick", () => beginTabRename(t, name));
    holder.appendChild(el);
  });
}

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
  const sel = selection;
  commit(() => {
    if (sel.kind === "inst") {
      delete sheet.instances[sel.id];
      sheet.wires = sheet.wires.filter(
        (w) => w.from.split(",")[0] !== sel.id && w.to.split(",")[0] !== sel.id);
      sheet.probes = sheet.probes.filter((p) => p.at.split(",")[0] !== sel.id);
    } else if (sel.kind === "wire") {
      sheet.wires.splice(sel.id, 1);
    } else if (sel.kind === "probe") {
      sheet.probes.splice(sel.id, 1);
    }
  });
  selection = null;
  renderInspector();
}

// ---------------------------------------------------------------------------
// rendering
// ---------------------------------------------------------------------------
function render() {
  syncGlobalsUI();
  syncSubcircuitSymbols();
  renderCrumb();
  layers.notes.innerHTML = "";
  layers.comps.innerHTML = "";
  layers.wires.innerHTML = "";
  layers.probes.innerHTML = "";
  $("viewport").setAttribute(
    "transform", `translate(${view.x},${view.y}) scale(${view.k})`);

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
      (selection?.kind === "inst" && selection.id === id ? " selected" : "");
    const g = document.createElementNS(svg.namespaceURI, "g");
    g.setAttribute("class", compClass);
    g.dataset.id = id;
    g.setAttribute("transform", compTransform(inst, sym));
    // Transparent bounding-box rect so the whole symbol is clickable, not just
    // its stroked lines (mirrors the `.wire-hit` fat-stroke trick for wires).
    // Drawn first → sits beneath the glyph and the later-appended port circles,
    // so ports still win the click while empty interior space selects the body.
    g.innerHTML =
      `<rect class="comp-hit" x="0" y="0" width="${sym.w}" height="${sym.h}"/>`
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
    const [lx, ly] = sym.label || [0, -6];
    if (!sym.hideRef) {
      const hp = HEADLINE_PARAM[inst.type];
      const cat = catEntry(inst.type);
      let valTxt = "";
      if (inst.type === "port") {
        valTxt = (inst.settings && inst.settings.name) || "?";  // boundary port name
      } else if (isPatternSrc(inst.type)) {
        valTxt = `${fmtSI(globalUI())}s`;   // UI pulled from the global baud rate
      } else if (hp && cat) {
        const spec = cat.params.find((p) => p.name === hp);
        const v = (inst.settings && inst.settings[hp] !== undefined)
          ? inst.settings[hp] : spec?.default;
        if (v !== undefined) {
          valTxt = typeof v === "string" ? v : `${fmtSI(+v)}${spec?.unit || ""}`;
        }
      }
      const [wx, wy] = localToWorld(inst, sym, lx, ly);
      ltext += `<text class="refdes" x="${wx}" y="${wy - 11}">${escapeHtml(id)}</text>
        <text x="${wx}" y="${wy}">${escapeHtml(valTxt)}</text>`;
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
        ltext += `<text x="${ex}" y="${ey}" text-anchor="${anchor}"
          style="font-size:8px">${pn}</text>`;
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
      c.dataset.ep = `${id},${pn}`;
      c.addEventListener("mousedown", (ev) => {
        if (ev.button !== 0) return;     // right/middle click: leave for contextmenu
        ev.stopPropagation();
        onPortMouseDown(`${id},${pn}`);
      });
      c.addEventListener("mouseup", (ev) => {
        if (mode.kind === "wire" && mode.from !== `${id},${pn}`) {
          ev.stopPropagation();
          finishWire(`${id},${pn}`);
        }
      });
      g.appendChild(c);
    }

    g.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;       // right/middle click: leave for contextmenu
      if (ev.target.classList.contains("port")) return;
      // In place/wire/probe modes let the event bubble to the svg handler so you
      // can still drop a new component (or route) over an existing symbol's now
      // fully-clickable bounding box, instead of the click being swallowed here.
      if (mode.kind === "probe" || mode.kind === "wire" || mode.kind === "place") return;
      ev.stopPropagation();
      selection = { kind: "inst", id };
      if (sheetReadOnly) { renderInspector(); render(); return; }   // select, no drag
      const [wx, wy] = toWorld(ev);
      mode = { kind: "drag", id, dx: wx - inst.x, dy: wy - inst.y, moved: false,
               snapshot: JSON.stringify(state) };
      renderInspector(); render();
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
  sheet.probes.forEach((p, i) => {
    const [id, pin] = p.at.split(",");
    const inst = sheet.instances[id];
    if (!inst) return;
    const pos = pinPos(inst, pin);
    if (!pos) return;
    const [x, y] = pos;
    const g = document.createElementNS(svg.namespaceURI, "g");
    g.dataset.probe = i;
    g.setAttribute("class", "probe-flag" +
      (selection?.kind === "probe" && selection.id === i ? " selected" : "") +
      (p.hide ? " hidden-probe" : ""));
    const color = escapeHtml(p.color);
    const dot = p.hide
      ? `<circle cx="${x + 16}" cy="${y - 18}" r="6" fill="none"
           stroke="${color}" stroke-width="1.5" stroke-dasharray="2 2"/>`
      : `<circle cx="${x + 16}" cy="${y - 18}" r="6" fill="${color}" stroke="none"/>`;
    g.innerHTML = `
      <line x1="${x}" y1="${y}" x2="${x + 12}" y2="${y - 14}" stroke="${color}" stroke-width="1.5"/>
      ${dot}
      <text x="${x + 26}" y="${y - 14}" fill="${color}">${escapeHtml(p.name)}${p.hide ? " (hidden)" : ""}</text>`;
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

// A note is a plain annotation box: {x, y, title?, text|lines, w?}. Text is
// NOT auto-wrapped — author it as `lines` (array) or `text` with "\n" breaks.
// Render-only: pointer-events are off so notes never intercept schematic edits.
function renderNote(note) {
  const body = note.lines || String(note.text || "").split("\n");
  const rows = note.title ? [note.title, ...body] : body;
  const PAD = 9, LH = 15, FS = 11, CHAR_W = 6.1;
  const longest = rows.reduce((m, s) => Math.max(m, s.length), 0);
  const w = note.w || Math.ceil(longest * CHAR_W) + PAD * 2;
  const h = PAD * 2 + rows.length * LH;
  const x = note.x || 0, y = note.y || 0;
  const tspans = rows.map((s, i) => {
    const cls = note.title && i === 0 ? "note-title" : "note-line";
    const dy = i === 0 ? FS : LH;
    return `<tspan class="${cls}" x="${x + PAD}" dy="${dy}">${escapeHtml(s)}</tspan>`;
  }).join("");
  const g = document.createElementNS(svg.namespaceURI, "g");
  g.setAttribute("class", "note");
  g.style.pointerEvents = "none";
  g.innerHTML = `
    <rect class="note-box" x="${x}" y="${y}" width="${w}" height="${h}" rx="6"/>
    <text class="note-text" y="${y + PAD}">${tspans}</text>`;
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
    setHint("Probe placed. Click another port, or Esc to exit probe mode.");
    return;
  }
  if (mode.kind === "wire") {
    if (mode.from !== ep) finishWire(ep);
    return;
  }
  mode = { kind: "wire", from: ep };
  setHint("Click a destination port to finish the wire — Esc cancels.");
}

function finishWire(ep) {
  const from = mode.from;
  const dFrom = pinDomain(sheet.instances[from.split(",")[0]], from.split(",")[1]);
  const dTo = pinDomain(sheet.instances[ep.split(",")[0]], ep.split(",")[1]);
  const isGnd = (e) => sheet.instances[e.split(",")[0]].type === "ground";
  if (dFrom !== dTo && !isGnd(from) && !isGnd(ep)) {
    setHint(`Cannot connect ${dFrom} to ${dTo} — use a photodiode or modulator to bridge domains.`, true);
    return;
  }
  const dup = sheet.wires.some((w) =>
    (w.from === from && w.to === ep) || (w.from === ep && w.to === from));
  mode = { kind: "idle" };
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
  setHint(`Placing ${catEntry(type)?.label || type} — click to drop, `
    + `R rotates, F flips, Esc cancels.`);
}

function disarm() {
  mode = { kind: "idle" };
  layers.tool.innerHTML = "";
  document.querySelectorAll(".pal-item").forEach((el) => el.classList.remove("armed"));
  setHint("");
}

function setHint(msg, isErr) {
  const el = $("canvas-hint");
  el.textContent = msg;
  el.style.color = isErr ? "var(--err)" : "var(--text-dim)";
  if (isErr) setTimeout(() => { if (el.textContent === msg) el.textContent = ""; }, 4000);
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
    const [wx, wy] = toWorld(ev);
    const type = mode.type, rot = mode.rot, flip = !!mode.flip;
    const id = newId(type);
    commit(() => {
      sheet.instances[id] = {
        type, x: snap(wx - S[type].w / 2), y: snap(wy - S[type].h / 2),
        rot, ...(flip ? { flip: true } : {}), settings: {},
      };
    });
    if (!ev.shiftKey) disarm();
    return;
  }
  if (mode.kind === "wire" || mode.kind === "probe") return;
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
    $("viewport").setAttribute("transform",
      `translate(${view.x},${view.y}) scale(${view.k})`);
    return;
  }
  if (mode.kind === "drag") {
    const [wx, wy] = toWorld(ev);
    const inst = sheet.instances[mode.id];
    const nx = snap(wx - mode.dx), ny = snap(wy - mode.dy);
    if (nx !== inst.x || ny !== inst.y) {
      if (!mode.moved) { undoStack.push(mode.snapshot); redoStack = []; mode.moved = true; }
      inst.x = nx; inst.y = ny;
      render();
    }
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

window.addEventListener("mouseup", () => {
  if (mode.kind === "pan" || mode.kind === "drag") {
    if (mode.kind === "drag" && mode.moved) autosave();
    mode = mode.prev || { kind: "idle" };
  }
});

svg.addEventListener("wheel", (ev) => {
  ev.preventDefault();
  const r = svg.getBoundingClientRect();
  const mx = ev.clientX - r.left, my = ev.clientY - r.top;
  const factor = Math.exp(-ev.deltaY * 0.0015);
  const k2 = Math.min(4, Math.max(0.2, view.k * factor));
  view.x = mx - (mx - view.x) * (k2 / view.k);
  view.y = my - (my - view.y) * (k2 / view.k);
  view.k = k2;
  $("viewport").setAttribute("transform",
    `translate(${view.x},${view.y}) scale(${view.k})`);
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
      (it.hint ? `<span class="ctx-key">${escapeHtml(it.hint)}</span>` : "");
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
  const portEl = t.closest?.(".port");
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
  return [
    { header: `${id} — ${catEntry(inst.type)?.label || inst.type}` },
    { label: "Rotate 90°", hint: "R",
      action: () => { selection = { kind: "inst", id }; rotateSelected(90); } },
    { label: "Flip horizontal", hint: "F",
      action: () => { selection = { kind: "inst", id }; flipSelected(false); } },
    { label: "Flip vertical", hint: "⇧F",
      action: () => { selection = { kind: "inst", id }; flipSelected(true); } },
    { label: "Duplicate", action: () => duplicateInstance(id) },
    { label: "Copy", hint: "⌘C",
      action: () => { selection = { kind: "inst", id }; copySelection(); } },
    { label: "Paste", hint: "⌘V", disabled: !clipboard,
      action: () => { lastPastePos = null; pasteClipboard(); } },
    { sep: true },
    { label: "Edit parameters…",
      action: () => { selection = { kind: "inst", id }; renderInspector(); render(); } },
    { sep: true },
    { label: "Delete", hint: "Del", danger: true,
      action: () => { selection = { kind: "inst", id }; deleteSelection(); } },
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
    { header: `probe: ${p.name}` },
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
    { header: `port: ${id}.${pin}` },
    { label: "Start wire from here",
      action: () => { mode = { kind: "wire", from: ep };
        setHint("Click a destination port to finish the wire — Esc cancels."); } },
    { label: probed ? "Already probed" : "Add probe here", disabled: probed,
      action: () => addProbeAt(ep) },
  ];
}

function canvasMenu() {
  const empty = !Object.keys(sheet.instances).length;
  return [
    { label: "Run simulation", hint: "⌘⏎", disabled: !!runAbort, action: () => runSim() },
    { sep: true },
    { label: "Fit to view", disabled: empty, action: () => fitView() },
    { label: "Reset zoom",
      action: () => { view.x = 60; view.y = 40; view.k = 1; render(); } },
    { sep: true },
    { label: "Paste", hint: "⌘V", disabled: !clipboard,
      action: () => { lastPastePos = null; pasteClipboard(); } },
    { sep: true },
    { label: "Undo", hint: "⌘Z", disabled: !undoStack.length, action: () => undo() },
    { label: "Redo", hint: "⇧⌘Z", disabled: !redoStack.length, action: () => redo() },
    { sep: true },
    { label: "New schematic", danger: true, disabled: empty,
      action: () => $("btn-new").click() },
  ];
}

// --- clipboard (copy/paste of components) ----------------------------------
// The clipboard holds a detached deep copy of an instance's data — type,
// orientation and settings, but never its id or wires. Copy/paste is internal
// to the page (no system clipboard); it mirrors duplicateInstance but lets the
// copy outlive the source and land near the pointer.
function copySelection() {
  if (selection?.kind !== "inst") return;
  const src = sheet.instances[selection.id];
  if (!src) return;
  clipboard = JSON.parse(JSON.stringify(src));
  lastPastePos = null;                    // next paste drops at the pointer
  setHint(`Copied ${catEntry(clipboard.type)?.label || clipboard.type} — ⌘V to paste.`);
}

// paste a fresh instance from the clipboard: at the pointer for the first
// paste, then cascading down-right so repeated pastes don't stack.
function pasteClipboard() {
  if (!clipboard || sheetReadOnly) return;
  const sym = S[clipboard.type];
  if (!sym) return;
  let x, y;
  if (lastPastePos) {
    x = snap(lastPastePos.x + 20);
    y = snap(lastPastePos.y + 20);
  } else if (pointer) {
    x = snap(pointer[0] - sym.w / 2);
    y = snap(pointer[1] - sym.h / 2);
  } else {
    x = snap(clipboard.x + 20);
    y = snap(clipboard.y + 20);
  }
  const nid = newId(clipboard.type);
  commit(() => {
    const copy = JSON.parse(JSON.stringify(clipboard));
    copy.x = x; copy.y = y;
    sheet.instances[nid] = copy;
  });
  lastPastePos = { x, y };
  selection = { kind: "inst", id: nid };
  renderInspector(); render();
}

// clone an instance offset slightly down-right and select the copy
function duplicateInstance(id) {
  const src = sheet.instances[id];
  if (!src || sheetReadOnly) return;
  const nid = newId(src.type);
  commit(() => {
    const copy = JSON.parse(JSON.stringify(src));
    copy.x = snap(src.x + 20);
    copy.y = snap(src.y + 20);
    sheet.instances[nid] = copy;
  });
  selection = { kind: "inst", id: nid };
  renderInspector(); render();
}

// place a probe at a specific endpoint (mirrors probe-mode placement)
function addProbeAt(ep) {
  if (sheet.probes.some((p) => p.at === ep)) return;
  const name = freshProbeName();
  const color = PROBE_COLORS[sheet.probes.length % PROBE_COLORS.length];
  commit(() => sheet.probes.push({ name, at: ep, color }));
}

// zoom/pan so every instance fits within the canvas viewport
function fitView() {
  const ids = Object.keys(sheet.instances);
  if (!ids.length) return;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const id of ids) {
    const inst = sheet.instances[id], sym = S[inst.type];
    if (!sym) continue;
    for (const [cx, cy] of [[0, 0], [sym.w, 0], [0, sym.h], [sym.w, sym.h]]) {
      const [wx, wy] = localToWorld(inst, sym, cx, cy);
      minX = Math.min(minX, wx); minY = Math.min(minY, wy);
      maxX = Math.max(maxX, wx); maxY = Math.max(maxY, wy);
    }
  }
  if (!isFinite(minX)) return;
  const rect = svg.getBoundingClientRect();
  const pad = 60;
  const bw = Math.max(1, maxX - minX), bh = Math.max(1, maxY - minY);
  const k = Math.min(4, Math.max(0.2,
    Math.min((rect.width - pad * 2) / bw, (rect.height - pad * 2) / bh)));
  view.k = k;
  view.x = (rect.width - bw * k) / 2 - minX * k;
  view.y = (rect.height - bh * k) / 2 - minY * k;
  render();
}

// --- keyboard -----------------------------------------------------------------
window.addEventListener("keydown", (ev) => {
  if (document.querySelector("dialog[open]")) return;
  if (ev.key === "Escape" && ctxMenuEl) { closeContextMenu(); return; }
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
  if (mod && ev.key === "Enter") {
    // a flow: Shift = from the selected step, Alt = that step only
    ev.preventDefault(); runSim(ev.shiftKey ? "from" : ev.altKey ? "only" : "all");
    return;
  }
  switch (ev.key) {
    case "Escape": if (runAbort) { stopSim(); } else { disarm(); render(); } break;
    case "Delete": case "Backspace": ev.preventDefault(); deleteSelection(); break;
    case "r": case "R":
      if (mode.kind === "place") { mode.rot = (mode.rot + 90) % 360; }
      else if (selection?.kind === "inst") rotateSelected(90);
      break;
    case "f": case "F":
      // horizontal flip; Shift+F flips vertically (= h-flip + 180 rotate)
      if (mode.kind === "place") {
        mode.flip = !mode.flip;
        if (ev.shiftKey) mode.rot = (mode.rot + 180) % 360;
      } else if (selection?.kind === "inst") {
        flipSelected(ev.shiftKey);
      }
      break;
    case "p": case "P":
      if (sheetReadOnly) break;
      mode = { kind: "probe" };
      setHint("Probe mode — click a port to attach a probe. Esc exits.");
      break;
    case "i": case "I":
      // focus the components search box (preventDefault so "i" isn't typed in)
      ev.preventDefault();
      if (typeof railShow === "function") railShow("parts");
      $("palette-search")?.focus();
      break;
    case "g": case "G":
      if (CAT.ground) armPlacement("ground");
      break;
  }
});

function rotateSelected(deg) {
  const id = selection.id;
  commit(() => {
    const inst = sheet.instances[id];
    inst.rot = ((inst.rot || 0) + deg + 360) % 360;
  });
  renderInspector();
}

// Horizontal flip (mirror about the component's vertical axis); vertical flip
// is the same mirror composed with a 180-degree rotation.
function flipSelected(vertical) {
  const id = selection.id;
  commit(() => {
    const inst = sheet.instances[id];
    inst.flip = !inst.flip;
    if (!inst.flip) delete inst.flip;   // keep JSON clean when unset
    if (vertical) inst.rot = ((inst.rot || 0) + 180) % 360;
  });
  renderInspector();
}

// ---------------------------------------------------------------------------
// Verilog-A source viewer (read-only modal)
// ---------------------------------------------------------------------------
function showVeriloga(type, path) {
  document.getElementById("va-modal")?.remove();  // one at a time
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  const back = document.createElement("div");
  back.id = "va-modal";
  back.className = "modal-backdrop";
  back.innerHTML = `
    <div class="modal" role="dialog" aria-label="Verilog-A source">
      <div class="modal-head">
        <span class="modal-title">${esc(path)}</span>
        <button class="modal-close" title="Close (Esc)">&#x2715;</button>
      </div>
      <pre class="modal-body" tabindex="0">Loading&hellip;</pre>
    </div>`;
  document.body.appendChild(back);
  const close = () => { back.remove(); document.removeEventListener("keydown", onKey); };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", onKey);
  back.addEventListener("mousedown", (e) => { if (e.target === back) close(); });
  back.querySelector(".modal-close").onclick = close;
  const pre = back.querySelector(".modal-body");
  pre.focus();
  fetch("/api/veriloga?type=" + encodeURIComponent(type))
    .then((r) => r.json())
    .then((d) => {
      pre.textContent = d.ok ? d.source
        : `Could not load Verilog-A source: ${d.error || "unknown error"}`;
    })
    .catch((e) => { pre.textContent = `Could not load Verilog-A source: ${e}`; });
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
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/"/g, "&quot;");
  const model = inst.settings?.model
    ?? cat.params.find((p) => p.name === "model")?.default;
  let d = _amiDescribed.get(model);
  if (!d) {
    box.innerHTML = `<div class="insp-type">loading ${esc(model)} parameters&hellip;</div>`;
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
    box.innerHTML = `<div class="insp-type">${esc(d.error)}</div>`;
    return;
  }
  const cur = Object.fromEntries(amiOverrides(inst.settings?.ami_params));
  const byKey = Object.fromEntries(d.params.map((p) => [p.key, p]));
  const unknown = Object.keys(cur).filter((k) => !byKey[k]);
  let html = `<div class="insp-ami-head">${esc(model)} parameters</div>`;
  let group = null;
  for (const p of d.params) {
    if (p.group !== group) {
      group = p.group;
      if (group) html += `<div class="insp-ami-group">${esc(group)}</div>`;
    }
    const set = cur[p.key] !== undefined;
    const v = set ? cur[p.key] : p.default;
    const tip = esc(p.description + (p.min !== null && p.max !== null
      ? ` [${fmtNum(p.min)} .. ${fmtNum(p.max)}]` : "")
      + ` (default ${p.default})`);
    const unit = (AMI_UNITS.find(([re]) => re.test(p.key)) || [0, ""])[1];
    let field;
    if (p.choices || p.type === "Boolean") {
      const choices = p.choices || ["True", "False"];
      const opts = choices.map((c, i) => {
        const lab = p.tips && p.tips[i] ? `${c} \u2014 ${p.tips[i]}` : String(c);
        const sel = String(c).toLowerCase() === String(v).toLowerCase();
        return `<option value="${esc(c)}" ${sel ? "selected" : ""}>${esc(lab)}</option>`;
      }).join("");
      field = `<select data-ami="${esc(p.key)}">${opts}</select>`;
    } else {
      const num = p.type !== "String";
      // a Value-format parameter is fixed by the model: shown, not edited
      field = `<input data-ami="${esc(p.key)}" ${p.format === "Value" ? "disabled" : ""}
        value="${esc(num && isFinite(+v) ? fmtNum(+v) : v)}">`;
    }
    html += `<div class="insp-row${set ? " ami-set" : ""}" title="${tip}">
      <label>${esc(p.key)}</label>${field}<span class="unit">${unit}</span></div>`;
  }
  if (unknown.length) {
    html += `<div class="insp-type" style="color:var(--danger,#f87171)">not
      ${esc(model)} parameters: ${esc(unknown.join(", "))}</div>`;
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

function renderInspector() {
  schedulePushMirror();   // selection is part of the notebook-facing mirror
  const body = $("inspector-body");
  // an empty inspector shrinks to a one-line hint so the run panel above it
  // gets the height
  $("inspector").classList.toggle("empty", !selection && !editingSubDef());
  if (!selection) {
    if (editingSubDef()) { renderSubDefInspector(); return; }
    body.innerHTML = `<div class="insp-empty">Select a part, wire or probe
      to edit it.</div>`;
    return;
  }
  if (selection.kind === "inst") {
    const id = selection.id;
    const inst = sheet.instances[id];
    const cat = catEntry(inst.type) || { params: [], doc: "", label: inst.type };
    let html = `
      <div class="insp-title"><input id="insp-rename" value="${escapeHtml(id)}"
        style="width:100%;background:var(--panel2);color:var(--text);
        border:1px solid var(--border);border-radius:4px;padding:3px 6px;font:inherit;font-weight:700"></div>
      <div class="insp-type">${cat.label}</div>
      <div class="insp-btns">
        <button id="insp-rot-ccw" title="Rotate CCW">&#x27F2;</button>
        <button id="insp-rot-cw" title="Rotate CW (R)">&#x27F3;</button>
        <button id="insp-flip-h" title="Flip horizontal (F)">&#x2194;</button>
        <button id="insp-flip-v" title="Flip vertical (Shift+F)">&#x2195;</button>
        <button id="insp-del" class="danger" title="Delete (Del)">&#x2715;</button>
      </div>`;
    const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
    for (const p of cat.params) {
      const v = inst.settings?.[p.name] !== undefined ? inst.settings[p.name] : p.default;
      if (p.kind === "enum") {
        const opts = (p.choices || []).map((c) =>
          `<option value="${c}" ${String(c) === String(v) ? "selected" : ""}>${c}</option>`).join("");
        html += `<div class="insp-row">
          <label title="${p.name}">${p.label}</label>
          <select data-eparam="${p.name}" style="flex:1;background:var(--panel2);
            color:var(--text);border:1px solid var(--border);border-radius:4px;
            padding:3px 4px;font:inherit">${opts}</select>
          <span class="unit">${p.unit || ""}</span></div>`;
      } else if (p.kind === "file") {
        const cur = String(v || "");
        html += `<div class="insp-row">
          <label title="${p.name}">${p.label}</label>
          <button data-upload="${p.name}">Upload&hellip;</button></div>
          <div class="insp-type" data-upname="${p.name}"
            style="word-break:break-all">${cur ? escapeHtml(cur.replace(/^[0-9a-f]+_/, "")) : "no file"}</div>`;
      } else if (p.kind === "line") {
        html += `<div class="insp-row"><label title="${p.name}">${p.label}</label>
          <input data-lparam="${p.name}" value="${esc(v).replace(/"/g, "&quot;")}"
            spellcheck="false" style="flex:1;font:11px ui-monospace,monospace"></div>`;
      } else if (p.kind === "text") {
        html += `<div class="insp-row"><label title="${p.name}">${p.label}</label>
          <button data-loadcsv="${p.name}" style="margin-left:auto">Load CSV&hellip;</button></div>
          <textarea data-tparam="${p.name}" rows="7" spellcheck="false"
            style="width:100%;background:var(--panel2);color:var(--text);
            border:1px solid var(--border);border-radius:4px;padding:4px 6px;
            font:11px/1.5 ui-monospace,monospace;resize:vertical">${esc(v)}</textarea>`;
      } else {
        html += `<div class="insp-row">
          <label title="${p.name}">${p.label}</label>
          <input data-param="${p.name}" value="${fmtNum(+v)}">
          <span class="unit">${p.unit || ""}</span></div>`;
      }
    }
    if (cat.ami) html += `<div id="insp-ami"></div>`;
    if (cat.veriloga) {
      const vaTitle = esc(cat.veriloga).replace(/"/g, "&quot;");
      html += `<button id="insp-va" class="insp-va-btn"
        title="View ${vaTitle}">&#x1F441; View Verilog-A source</button>`;
    }
    html += `<div class="insp-doc">${cat.doc || ""}</div>`;
    body.innerHTML = html;
    renderMath(body.querySelector(".insp-doc"));

    body.querySelectorAll("input[data-param]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const val = parseSI(inp.value);
        const p = cat.params.find((q) => q.name === inp.dataset.param);
        if (isNaN(val)) { inp.value = fmtNum(+(inst.settings?.[p.name] ?? p.default)); return; }
        commit(() => {
          inst.settings = inst.settings || {};
          inst.settings[p.name] = val;
        });
        inp.value = fmtNum(val);
      });
      inp.addEventListener("keydown", (e) => { if (e.key === "Enter") inp.blur(); });
    });
    body.querySelectorAll("select[data-eparam]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const p = cat.params.find((q) => q.name === sel.dataset.eparam);
        const numeric = typeof (p.choices || [])[0] === "number";
        commit(() => {
          inst.settings = inst.settings || {};
          inst.settings[p.name] = numeric ? parseFloat(sel.value) : sel.value;
        });
      });
    });
    body.querySelectorAll("input[data-lparam]").forEach((inp) => {
      inp.addEventListener("change", () => {
        commit(() => {
          inst.settings = inst.settings || {};
          inst.settings[inp.dataset.lparam] = inp.value.trim();
        });
      });
      inp.addEventListener("keydown", (e) => { if (e.key === "Enter") inp.blur(); });
    });
    body.querySelectorAll("textarea[data-tparam]").forEach((ta) => {
      ta.addEventListener("change", () => {
        commit(() => {
          inst.settings = inst.settings || {};
          inst.settings[ta.dataset.tparam] = ta.value;
        });
      });
    });
    body.querySelectorAll("button[data-upload]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const file = document.createElement("input");
        file.type = "file";
        file.accept = ".s2p,.s1p,.txt,.dat";
        file.onchange = () => {
          const f = file.files[0];
          if (!f) return;
          f.text().then(async (text) => {
            const resp = await (await fetch("/api/upload", {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ name: f.name, content: text }),
            })).json();
            if (!resp.ok) { alert(`upload failed: ${resp.error}`); return; }
            commit(() => {
              inst.settings = inst.settings || {};
              inst.settings[btn.dataset.upload] = resp.id;
            });
            const lab = body.querySelector(
              `[data-upname="${btn.dataset.upload}"]`);
            if (lab) lab.textContent = resp.name;
          });
        };
        file.click();
      });
    });
    body.querySelectorAll("button[data-loadcsv]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const file = document.createElement("input");
        file.type = "file";
        file.accept = ".csv,.txt,.dat";
        file.onchange = () => {
          const f = file.files[0];
          if (!f) return;
          f.text().then((text) => {
            // keep lines whose first two comma/space fields parse as numbers
            const rows = text.split(/\r?\n/).map((line) => {
              const cols = line.trim().split(/[,;\s]+/);
              return cols.length >= 2 && isFinite(+cols[0]) && isFinite(+cols[1])
                ? `${cols[0]} ${cols[1]}` : null;
            }).filter(Boolean);
            if (!rows.length) { alert("No numeric 't v' rows found in file."); return; }
            const ta = body.querySelector(
              `textarea[data-tparam="${btn.dataset.loadcsv}"]`);
            ta.value = rows.join("\n");
            ta.dispatchEvent(new Event("change"));
          });
        };
        file.click();
      });
    });
    $("insp-rot-cw").onclick = () => rotateSelected(90);
    $("insp-rot-ccw").onclick = () => rotateSelected(-90);
    $("insp-flip-h").onclick = () => flipSelected(false);
    $("insp-flip-v").onclick = () => flipSelected(true);
    $("insp-del").onclick = deleteSelection;
    if (cat.veriloga) $("insp-va").onclick = () => showVeriloga(inst.type, cat.veriloga);
    $("insp-rename").addEventListener("change", () => renameInstance(id, $("insp-rename").value));
    if (cat.ami) {
      // the raw overrides line and the model menu both redraw the form
      const refill = () => fillAmiForm(body, inst, cat);
      body.querySelector('input[data-lparam="ami_params"]')?.addEventListener("change", refill);
      body.querySelector('select[data-eparam="model"]')?.addEventListener("change", refill);
      refill();
    }
    return;
  }
  if (selection.kind === "wire") {
    const w = sheet.wires[selection.id];
    body.innerHTML = `
      <div class="insp-title">Wire</div>
      <div class="insp-type">${escapeHtml(w.from)} &#8596; ${escapeHtml(w.to)}</div>
      <div class="insp-btns"><button id="insp-del" class="danger">Delete wire</button></div>`;
    $("insp-del").onclick = deleteSelection;
    return;
  }
  if (selection.kind === "probe") {
    const p = sheet.probes[selection.id];
    const [pi, pp] = (p.at || "").split(",");
    const isOptical = portDomain(sheet.instances[pi]?.type, pp) === "optical";
    const winRow = isOptical && p.spectrum ? `
      <div class="insp-row"><label for="insp-pspec-start">Window start</label>
        <input id="insp-pspec-start" placeholder="0"
          value="${p.specStart != null ? fmtSI(p.specStart) : ""}"></div>
      <div class="insp-row"><label for="insp-pspec-stop">Window stop</label>
        <input id="insp-pspec-stop" placeholder="t_stop"
          value="${p.specStop != null ? fmtSI(p.specStop) : ""}"></div>
      <div class="insp-doc">Time span the FFT is taken over. Leave blank for the
        full simulation; shorten it to isolate a settled window (e.g. skip the
        turn-on transient). SI suffixes are accepted (e.g. 10n, 5u).</div>` : "";
    const specRow = isOptical ? `
      <div class="insp-row"><label for="insp-pspec">Optical spectrum</label>
        <input type="checkbox" id="insp-pspec" style="width:auto"
          ${p.spectrum ? "checked" : ""}></div>
      <div class="insp-doc">Adds an OSA-style plot of this node — |FFT(E)|&sup2;
        (dB) vs wavelength, centred on the laser carrier — beside the
        transient traces. One coherent carrier per node, so it shows that
        wavelength's carrier and its modulation sidebands.</div>
      ${winRow}` : "";
    body.innerHTML = `
      <div class="insp-title" style="color:${escapeHtml(p.color)}">&#9873; Probe</div>
      <div class="insp-row"><label>Name</label><input id="insp-pname" value="${escapeHtml(p.name)}"></div>
      <div class="insp-type">at ${escapeHtml(p.at)}</div>
      <div class="insp-row"><label for="insp-phide">Hide from plots</label>
        <input type="checkbox" id="insp-phide" style="width:auto"
          ${p.hide ? "checked" : ""}></div>
      <div class="insp-doc">Still measured (kept in the netlist for AC pairing
        and operating-point math) but its traces are left off the plots.</div>
      ${specRow}
      <div class="insp-btns"><button id="insp-del" class="danger">Delete probe</button></div>`;
    $("insp-pname").addEventListener("change", () => {
      const name = $("insp-pname").value.trim();
      if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) { $("insp-pname").value = p.name; return; }
      commit(() => { p.name = name; });
    });
    $("insp-phide").addEventListener("change", () => {
      commit(() => { p.hide = $("insp-phide").checked; });
      rerenderResults();  // reflect immediately without a re-run
    });
    if (isOptical) $("insp-pspec").addEventListener("change", () => {
      commit(() => {
        if ($("insp-pspec").checked) {
          p.spectrum = true;
        } else {
          delete p.spectrum;
          delete p.specStart;   // drop the window when the plot is turned off
          delete p.specStop;
        }
      });
      renderInspector();   // show/hide the window inputs
    });
    if (isOptical && p.spectrum) {
      // ok(v, other): reject a non-numeric/negative bound, or one that would
      // invert the window (start past stop, or stop before start).
      const bindWin = (elId, key, otherKey, ok) =>
        $(elId).addEventListener("change", () => {
          const raw = $(elId).value.trim();
          if (raw === "") { commit(() => { delete p[key]; }); return; }
          const v = parseSI(raw);
          if (isNaN(v) || v < 0 || !ok(v, p[otherKey])) {   // restore prior value
            $(elId).value = p[key] != null ? fmtSI(p[key]) : ""; return;
          }
          commit(() => { p[key] = v; });
          $(elId).value = fmtSI(v);          // echo back canonicalised
        });
      bindWin("insp-pspec-start", "specStart", "specStop",
              (v, stop) => stop == null || v < stop);
      bindWin("insp-pspec-stop", "specStop", "specStart",
              (v, start) => start == null || v > start);
    }
    $("insp-del").onclick = deleteSelection;
  }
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

function buildPalette() {
  syncSubcircuitSymbols();
  const holder = $("palette-items");
  holder.innerHTML = "";
  // "New subcircuit" affordance (top of the palette; disabled while descended)
  const nb = document.createElement("button");
  nb.className = "pal-btn pal-newsub";
  nb.textContent = editingSubDef() ? "◀ Back to top document" : "＋ New subcircuit";
  nb.addEventListener("click", () => editingSubDef() ? ascendTo(0) : newSubcircuit());
  holder.appendChild(nb);
  const q = paletteFilter.trim();
  // Match a component against label, type key, and category so a search like
  // "laser" or "cw" finds the part regardless of which field it lives in.
  const matches = (type, entry) =>
    fuzzyMatch(q, entry.label) || fuzzyMatch(q, type) || fuzzyMatch(q, entry.category);
  let shown = 0;
  const cats = {};
  const path = ((tabs[activeTab] || {}).crumb || []).map((s) => s.name);
  for (const [type, entry] of Object.entries(CAT)) {
    // the `port` boundary marker is only placeable inside a definition sheet
    if (type === "port" && !editingSubDef()) continue;
    (cats[entry.category] = cats[entry.category] || []).push([type, entry]);
  }
  // document-local subcircuit definitions are placeable parts too (nesting is
  // allowed — but never a definition that is itself open above us: that cycles)
  for (const [name, def] of Object.entries(state.subcircuits || {})) {
    if (path.includes(name)) continue;
    (cats["Subcircuits"] = cats["Subcircuits"] || []).push([name, subcircuitEntry(name, def)]);
  }
  const order = ["Subcircuits", "Subcircuit", "Lasers", "Modulators",
                 "Photonic Passives", "Detectors & Bridges", "Channels",
                 "Sources", "Electrical", "Amplifiers & EQ", "SKY130 FETs",
                 "SKY130 Passives", "Reference"];
  for (const cat of order.concat(Object.keys(cats).filter((c) => !order.includes(c)))) {
    if (!cats[cat]) continue;
    const visible = cats[cat].filter(([type, entry]) => S[type] && matches(type, entry));
    if (!visible.length) continue;
    const h = document.createElement("div");
    h.className = "pal-cat"; h.textContent = cat;
    holder.appendChild(h);
    for (const [type, entry] of visible) {
      const sym = S[type];
      const item = document.createElement("div");
      item.className = "pal-item";
      item.dataset.type = type;
      item.title = stripMathDelims(entry.doc);
      const scale = Math.min(28 / sym.w, 24 / sym.h, 0.6);
      item.innerHTML = `
        <svg width="34" height="26" viewBox="0 0 34 26">
          <g class="comp" transform="translate(${17 - sym.w * scale / 2},${13 - sym.h * scale / 2}) scale(${scale})">
            ${sym.draw()}</g></svg>
        <span class="pal-label">${entry.label}${type === "ground" ? " <b>(G)</b>" : ""}</span>`;
      item.addEventListener("click", () => {
        if (mode.kind === "place" && mode.type === type) disarm();
        else armPlacement(type);
      });
      holder.appendChild(item);
      shown++;
    }
  }
  // probe tool
  if (fuzzyMatch(q, "probe") || fuzzyMatch(q, "measure")) {
    const h = document.createElement("div");
    h.className = "pal-cat"; h.textContent = "Measure";
    holder.appendChild(h);
    const item = document.createElement("div");
    item.className = "pal-item";
    item.innerHTML = `
      <svg width="34" height="26"><circle cx="14" cy="15" r="5" fill="#fbbf24"/>
        <line x1="17" y1="12" x2="26" y2="4" stroke="#fbbf24" stroke-width="1.5"/></svg>
      <span class="pal-label">Probe <b>(P)</b></span>`;
    item.addEventListener("click", () => {
      mode = { kind: "probe" };
      setHint("Probe mode — click a port to attach a probe. Esc exits.");
    });
    holder.appendChild(item);
    shown++;
  }
  if (!shown) {
    const empty = document.createElement("div");
    empty.className = "pal-empty";
    empty.textContent = `No parts match “${q}”`;
    holder.appendChild(empty);
  }
}

// Wire up the palette search box: filter as the user types, Esc clears/blurs.
(function initPaletteSearch() {
  const box = $("palette-search");
  if (!box) return;
  box.addEventListener("input", () => { paletteFilter = box.value; buildPalette(); });
  box.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      ev.preventDefault();
      if (box.value) { box.value = ""; paletteFilter = ""; buildPalette(); }
      else box.blur();
    }
  });
})();

// ---------------------------------------------------------------------------
// analysis toolbar
// ---------------------------------------------------------------------------
function analysisMode() { return $("sel-analysis").value; }

$("sel-analysis").addEventListener("change", () => {
  // a group shows for one mode (data-mode) or a list of them (data-modes)
  document.querySelectorAll(".an-group").forEach((g) =>
    g.hidden = !(g.dataset.modes || g.dataset.mode || "").split(" ")
      .includes(analysisMode()));
  updateSweepSelectors();
  if (typeof syncRunCfgDisabled === "function") { syncRunCfgDisabled(); updateRunCount(); }
});

// probe selects for the link-report / pulse-COM / noise controls
function updateProbeSelectors() {
  for (const [id, blank] of [["link-probe", true], ["an-pl-probe", false],
                             ["an-nq-probe", false]]) {
    const sel = $(id);
    const prev = sel.value;
    sel.innerHTML = blank ? '<option value="">—</option>' : "";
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
  el.textContent = !on ? "off"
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
  for (const id of ["rc-inst2", "rc-param2", "rc-values2"]) $(id).disabled = !sec;
  $("rc-hint").textContent = blocked
    ? "Optimize runs its own parameter search — sweep unavailable here."
    : m === "dc"
      ? "DC + sweep = a fast vectorized DC sweep (the former “DC sweep” mode)."
      : "runs the current analysis once per value and overlays the plots";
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

$("rp-open-fx").addEventListener("click", () => $("btn-exprs").click());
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
$("btn-exprs").addEventListener("click", () => {
  const p = $("expr-panel");
  p.hidden = !p.hidden;
  $("btn-exprs").classList.toggle("active", !p.hidden);
  if (!p.hidden) $("expr-text").focus();
});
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
        const mm = tok.match(/^(\w+)\.(\w+)\s*=\s*([^:]+):(.+)$/);
        return mm && { inst: mm[1], param: mm[2],
                       min: parseSI(mm[3].trim()), max: parseSI(mm[4].trim()) };
      }).filter((p) => p && !isNaN(p.min) && !isNaN(p.max));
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
  // "BER vs" probe lives in the Link results tab now; FFE/DFE tap counts come
  // from Rx ADC / Rx FFE / Rx DFE blocks placed on the schematic (read server-side).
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
    if (pi && pq) return { probe_i: pi, probe_q: pq };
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
    $("an-op-iters").value = o.iters || 30;
    $("an-op-agg").value = o.aggregate || "worst";
    $("an-op-params").value = (o.params || []).map((p) =>
      `${p.inst}.${p.param}=${analysisNumber(p.min)}:${analysisNumber(p.max)}`).join(", ");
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
      label.textContent = `${stage}Compiling…`;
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
// fetch. Null when no run is active.
let runAbort = null;

// Stop the current run: ask the backend to abort the solve cooperatively
// (POST /api/cancel — the transient solver checks this at its next step) and
// abort the fetch so the UI is freed immediately even if a DC/AC solve, which
// has no interruptible step loop, keeps running to completion in the background.
function stopSim() {
  if (!runAbort) return;
  const status = $("run-status");
  status.textContent = "stopping…";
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
  runAbort = new AbortController();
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
      ? `running… ${s}s (first run extracts SKY130 cards, ~1 min)`
      : nRuns > 1 ? `sweeping ${nRuns} runs… ${s}s`
      : a.mode === "flow" ? `running flow… ${s}s`
      : `running… ${s}s`;
  }, 250);
  status.textContent = "running…";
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
    status.textContent = `stopped (${dt}s)`;
    status.className = "";
    return;
  }
  if (runTab && tabs[activeTab] !== runTab) {
    if (res.ok && res.kind === "flow") flowStoreResult(runTab, res, a);
    else if (res.ok) runTab.lastResult = res;   // keep a prior good result on failure
    status.textContent = res.ok
      ? `done in ${dt}s (other tab)` : `failed (${dt}s, other tab)`;
    status.className = res.ok ? "ok" : "err";
    return;
  }
  if (res.ok && res.kind === "flow") {
    flowStoreResult(runTab, res, a);
    flowShowResult(runTab);
    status.textContent = `${res.flow.passed ? "flow passed" : res.flow.failed
      ? "flow step failed" : "flow ran — checks fail"} in ${dt}s`;
    status.className = res.flow.passed ? "ok" : "err";
    $("results").classList.remove("collapsed");
    setResultsTab("flow");
    return;
  }
  lastResult = res;
  // tutorials grade their challenges against each finished run (learn.js)
  document.dispatchEvent(new CustomEvent("pf:result", { detail: res }));
  showLog(res);
  if (!res.ok) {
    status.textContent = `failed (${dt}s)`;
    status.className = "err";
    setResultsTab("log");
    $("results").classList.remove("collapsed");
    return;
  }
  status.textContent = `done in ${dt}s`;
  status.className = "ok";
  $("results").classList.remove("collapsed");
  if (res.kind === "op") { renderOpTable(res); setResultsTab("op"); }
  else if (res.pulse || res.optim || res.coherent) {
    renderPlots(res); renderLink(); setResultsTab("link");
  }
  else {
    renderPlots(res);
    if (res.link) renderLink();
    setResultsTab("plots");
  }
}
$("btn-run").addEventListener("click", runSim);
$("btn-stop").addEventListener("click", stopSim);

function probeColor(name) {
  const p = state.probes.find((q) => q.name === name);
  return p ? p.color : "#d6d6e3";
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
  return `hsl(${h.toFixed(0)} ${(s * 100).toFixed(0)}% ${(34 + 41 * frac).toFixed(0)}%)`;
}

function traceStroke(tr) {
  if (tr.color) return tr.color;   // server-assigned (derived traces)
  const base = probeColor(tr.probe || tr.name);
  return tr.step_frac !== undefined ? stepShade(base, tr.step_frac) : base;
}

// a probe marked "hide" keeps its trace out of the results view (still sent to
// the backend so AC pairing / op-point math is unaffected). A trace maps to
// its probe via `probe` (stepped families, AC) or `name` (plain sweep/tran).
function probeHidden(probeName) {
  const p = state.probes.find((q) => q.name === probeName);
  return !!(p && p.hide);
}
const visibleTraces = (traces) =>
  (traces || []).filter((tr) => !probeHidden(tr.probe || tr.name));

// wipe every results pane (switching to a tab with no cached run)
function clearResults() {
  plots.forEach((p) => p.destroy());
  plots = [];
  $("tab-plots").innerHTML = "";
  $("tab-op").innerHTML = "";
  $("link-report").innerHTML = "";
  $("log-pre").innerHTML = "";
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

function renderPlots(res) {
  const holder = $("tab-plots");
  plots.forEach((p) => p.destroy());
  plots = [];
  holder.innerHTML = "";
  const shown = visibleTraces(res.traces);
  const groups = {};
  for (const tr of shown) (groups[tr.unit] = groups[tr.unit] || []).push(tr);
  if (!shown.length) {
    holder.innerHTML = `<div class="insp-empty" style="padding:16px">
      All probes are hidden — un-hide a probe (select it, uncheck
      &ldquo;Hide from plots&rdquo;) to see its trace.</div>`;
    return;
  }

  const isTime = res.kind === "transient" || res.kind === "long";
  const xs = isTime ? res.x.map((t) => t * 1e9) : res.x;
  const xLabel = isTime ? "time [ns]" : (res.xlabel || "x");
  const xLogOk = xs.length && xs.every((v) => v > 0);

  const axisStyle = {
    stroke: "#8a8aa3",
    grid: { stroke: "#33334a", width: 1 },
    ticks: { stroke: "#33334a" },
    font: "11px -apple-system, sans-serif",
  };
  // width divisor counts every box we're about to lay out — the main-plot
  // unit groups AND the extra plots (optical spectra, spec()/psd()) — so a
  // time-domain + spectrum pair sits two-across instead of stacking full-width
  const nExtra = (res.extra_plots || [])
    .filter((ep) => (ep.traces || []).length).length;
  const nBoxes = Object.keys(groups).length + nExtra;
  const wrapW = Math.max(420,
    Math.min(760, ($("results-body").clientWidth - 40) /
      Math.min(2, nBoxes) - 20));
  const plotH = Math.max(150, $("results").clientHeight - 150);

  // SI-formatted ticks: 0.0001 -> "100u". On log axes uPlot splits every
  // mantissa 1..9 per decade; label only the 1/2/5 ones so they resolve.
  const siTicks = (u, splits) => splits.map((v) =>
    v == null ? "" : v === 0 ? "0" : fmtSI(v));
  const logTicks = (u, splits) => splits.map((v) => {
    if (v == null || v === 0) return "";
    const a = Math.abs(v);
    const m = Math.round(a / 10 ** Math.floor(Math.log10(a) + 1e-12));
    return (m === 1 || m === 2 || m === 5 || m === 10) ? fmtSI(v) : "";
  });
  const nmTicks = (u, splits) => splits.map((v) =>
    v == null ? "" : v.toFixed(3).replace(/\.?0+$/, ""));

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
    const yLabel = pref.y === "dBm" ? "dBm" : unit;
    const yLog = pref.y === "log";
    const mapY = (v) => {
      if (v == null) return null;
      if (pref.y === "dBm") return v > 0 ? 10 * Math.log10(v) : null;
      if (yLog) return v > 0 ? v : null;  // log axis: hide non-positive points
      return v;
    };

    const box = document.createElement("div");
    box.className = "plot-box";
    const head = document.createElement("div");
    head.className = "plot-head";
    const titleTxt = unit === "mW"
      ? `Optical power [${yLabel}]` : `Signal [${escapeHtml(yLabel)}]`;
    head.innerHTML = `<span class="plot-title">${titleTxt}</span>
      <span class="spacer"></span>
      <label>y <select data-k="y">
        ${yModes.map((m) => `<option ${m === pref.y ? "selected" : ""}>${m}</option>`).join("")}
      </select></label>
      ${xLogOk ? `<label>x <select data-k="x">
        <option ${pref.x === "linear" ? "selected" : ""}>linear</option>
        <option ${pref.x === "log" ? "selected" : ""}>log</option>
      </select></label>` : ""}
      <button class="plot-reset" title="Reset zoom to full range (or double-click the plot)">&#9635; reset</button>`;
    head.querySelectorAll("select").forEach((sel) =>
      sel.addEventListener("change", () => setPlotPref(unit, sel.dataset.k, sel.value)));
    box.appendChild(head);
    holder.appendChild(box);

    const yTicks = yLog ? logTicks
      : pref.y === "dBm" ? undefined   // dB values: plain numbers read best
      : siTicks;

    const opts = {
      width: wrapW, height: plotH,
      scales: {
        x: { time: false, ...(pref.x === "log" ? { distr: 3 } : {}) },
        y: yLog ? { distr: 3 } : {},
      },
      axes: [
        { ...axisStyle, label: xLabel, labelFont: "11px sans-serif", labelSize: 18,
          ...(pref.x === "log" ? { values: logTicks } : {}) },
        { ...axisStyle, label: axisQuantity(unit, yLabel), labelFont: "11px sans-serif",
          labelSize: 18, size: 60, ...(yTicks ? { values: yTicks } : {}) },
      ],
      series: [
        { label: xLabel.split(" ")[0],
          value: (u, v) => v == null ? "" : v.toPrecision(5) },
        ...traces.map((tr) => ({
          label: tr.name, stroke: traceStroke(tr), width: 1.6,
          value: (u, v) => v == null ? "" : v.toPrecision(5),
        })),
      ],
      cursor: { drag: { x: true, y: false },
                sync: { key: "photonflux", setSeries: false } },
      legend: { live: true },
    };
    // AC dB plots: dashed 0 dB reference — |h21| crossing it marks f_T, and
    // for a normalised EO |H(f)| it marks the passband the -3 dB is measured from
    const withZeroRef = res.kind === "ac" && unit === "dB" && pref.y === "linear";
    if (withZeroRef) {
      opts.series.push({ label: "0 dB ref", stroke: "#8a8aa3",
                         width: 1, dash: [6, 5],
                         value: () => "" });
    }
    const data = [xs, ...traces.map((t) => t.values.map(mapY))];
    if (withZeroRef) data.push(xs.map(() => 0));
    const u = new uPlot(opts, data, box);
    // drag zooms x only (drag.y is off), so a full reset just restores the
    // x scale to the data extent; y stays auto-ranged throughout.
    head.querySelector(".plot-reset").addEventListener("click", () => {
      const xd = u.data[0];
      if (xd && xd.length) {
        const a = xd[0], b = xd[xd.length - 1];
        u.setScale("x", { min: Math.min(a, b), max: Math.max(a, b) });
      }
    });
    plots.push(u);
  }

  // extra plots with their own x axis (e.g. spec()/psd() expression results)
  for (const ep of res.extra_plots || []) {
    const epTraces = ep.traces || [];
    if (!epTraces.length) continue;
    const box = document.createElement("div");
    box.className = "plot-box";
    const head = document.createElement("div");
    head.className = "plot-head";
    head.innerHTML = `<span class="plot-title">
        ${escapeHtml(epTraces.map((t) => t.name).join(", "))} [${escapeHtml(epTraces[0].unit || "-")}]
      </span><span class="spacer"></span>
      <button class="plot-reset" title="Reset zoom">&#9635; reset</button>`;
    box.appendChild(head);
    holder.appendChild(box);
    const xlog = !!ep.xlog && ep.x.every((v) => v > 0);
    const ydb = !!ep.ydb;                    // linear dB axis (negatives OK)
    const xvals = ep.xunit === "nm" ? nmTicks : (xlog ? logTicks : siTicks);
    const opts = {
      width: wrapW, height: plotH,
      scales: { x: { time: false, ...(xlog ? { distr: 3 } : {}) },
                y: ydb ? {} : { distr: 3 } },
      axes: [
        { ...axisStyle, label: ep.xlabel || "x", labelFont: "11px sans-serif",
          labelSize: 18, values: xvals },
        { ...axisStyle, label: ep.yunit || epTraces[0].unit || "", size: 60,
          labelFont: "11px sans-serif", labelSize: 18,
          ...(ydb ? {} : { values: logTicks }) },
      ],
      series: [
        { label: ep.xunit === "nm" ? "λ" : "f",
          value: (u2, v) => v == null ? "" : v.toPrecision(6) },
        ...epTraces.map((tr) => ({
          label: tr.name, stroke: traceStroke(tr), width: 1.4,
          value: (u2, v) => v == null ? "" : v.toPrecision(4),
        })),
      ],
      cursor: { drag: { x: true, y: false } },
      legend: { live: true },
    };
    const u = new uPlot(opts,
      [ep.x, ...epTraces.map((t) => ydb ? t.values
        : t.values.map((v) => v > 0 ? v : null))],
      box);
    head.querySelector(".plot-reset").addEventListener("click", () => {
      const xd = u.data[0];
      if (xd && xd.length) {
        u.setScale("x", { min: xd[0], max: xd[xd.length - 1] });
      }
    });
    plots.push(u);
  }
}

// --- results panel resize (drag the strip above the tab bar) ---------------
(() => {
  const rz = $("results-resizer"), panel = $("results");
  const saved = parseInt(localStorage.getItem("photonflux_results_h") || "", 10);
  if (saved >= 140) panel.style.height = saved + "px";
  let drag = null;
  rz.addEventListener("mousedown", (ev) => {
    ev.preventDefault();
    drag = { y0: ev.clientY, h0: panel.clientHeight };
    rz.classList.add("active");
  });
  window.addEventListener("mousemove", (ev) => {
    if (!drag) return;
    const h = Math.min(window.innerHeight - 160,
      Math.max(140, drag.h0 + (drag.y0 - ev.clientY)));
    panel.style.height = h + "px";
    const plotH = Math.max(150, h - 150);
    plots.forEach((p) => p.setSize({ width: p.width, height: plotH }));
  });
  window.addEventListener("mouseup", () => {
    if (!drag) return;
    drag = null;
    rz.classList.remove("active");
    try { localStorage.setItem("photonflux_results_h", String(panel.clientHeight)); } catch {}
  });
})();

window.addEventListener("resize", () => {
  if (lastResult?.ok && lastResult.traces &&
      document.querySelector("#tab-plots.active")) renderPlots(lastResult);
});

function renderOpTable(res) {
  const rows = res.rows.filter((r) => !probeHidden(r.name)).map((r) => [
    escapeHtml(probeColor(r.name)), escapeStrings(r)]).map(([color, r]) => `
    <tr><td style="color:${color}">&#9873; ${r.name}</td>
        <td>${r.domain}</td>
        <td class="num">${(+r.value).toPrecision(6)} ${r.unit}</td>
        <td>${r.extra || ""}</td></tr>`).join("");
  $("tab-op").innerHTML = `<table>
    <tr><th>Probe</th><th>Domain</th><th>Value</th><th></th></tr>${rows}</table>`;
}

function showLog(res) {
  const lines = [];
  if (res.log) lines.push(...res.log.map(escapeHtml));
  if (res.error) lines.push(`<span class="err">ERROR: ${escapeHtml(res.error)}</span>`);
  if (res.traceback) lines.push(...res.traceback.map(escapeHtml));
  $("log-pre").innerHTML = lines.join("\n") || "(no log)";
}

const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// A copy of a result with every string escaped, for the reports built as HTML:
// a shared experiment's results are someone else's data.
const escapeStrings = (o) => typeof o === "string" ? escapeHtml(o)
  : Array.isArray(o) ? o.map(escapeStrings)
  : o && typeof o === "object"
    ? Object.fromEntries(Object.entries(o).map(([k, v]) => [escapeHtml(k), escapeStrings(v)]))
  : o;

function setResultsTab(tab) {
  document.querySelectorAll(".rtab").forEach((b) =>
    b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".rpane").forEach((p) =>
    p.classList.toggle("active", p.id === "tab-" + tab));
  if (tab === "eye") renderEye();
  if (tab === "link") renderLink();
  if (tab === "flow") flowRenderTab();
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
  out.innerHTML = `<span class="tq-dim">measuring with stateye${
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
    l.startsWith("outside the 802.3dj") ? "tq-err" : "tq-dim"}">${escapeHtml(l)}</div>`).join("");
  if (r.format === "NRZ") {
    out.innerHTML = `<span class="tq-big">TDEC ${f(r.tdec_db)} dB</span>
      &nbsp; OMA&minus;TDEC ${f(r.oma_tdec_dbm)} dBm${r.at_floor ? " (at floor)" : ""}
      &nbsp;|&nbsp; OMA<sub>${r.family}</sub> ${q(r.oma)}
      &nbsp;|&nbsp; ER ${f(r.er_db)} dB <span class="tq-dim">(${secs} s)</span>${notes}`;
  } else {
    const taps = (r.taps.length || r.dfe_b.length)
      ? (r.taps.length ? `${r.method} FFE [${r.taps.map((c) => c.toFixed(3)).join(", ")}]` : `${r.method}`)
        + (r.dfe_b.length ? ` + DFE b [${r.dfe_b.map((c) => c.toFixed(3)).join(", ")}]` : "")
        + `, C<sub>eq</sub> ${f(r.ceq, 3)}`
        + (r.evals ? `, ${r.evals} evals` : "")
        + (r.rms_after !== null && r.rms_after !== undefined
          ? `, rms err ${q(r.rms_before)} &rarr; ${q(r.rms_after)}` : "")
      : "no equalizer";
    out.innerHTML = `<span class="tq-big">TDECQ ${f(r.tdecq_db)} dB</span>
      <span class="tq-dim">(${f(r.tdecq_raw_db)} dB unequalized)</span>
      &nbsp;|&nbsp; OMA<sub>${r.family}</sub> ${q(r.oma)}
      &nbsp;|&nbsp; ${taps}
      &nbsp;|&nbsp; levels ${r.levels.map((x) => x === null ? "—" : q(x)).join(" / ")}
      <span class="tq-dim">(${r.standard ? `${r.standard} reference, ` : ""}SER ${r.ser_target}; ${secs} s)</span>${notes}`;
  }
  const rxTxt = cfg.rx_bw === "off" ? "no ref Rx" : `BT${cfg.rx_order} ref Rx at ${cfg.rx_bw}×baud`;
  const eqTxt = r.format === "NRZ" ? "no equalizer"
    : [r.taps && r.taps.length ? `${r.taps.length}-tap ${r.method} FFE` : "",
       r.dfe_b && r.dfe_b.length ? `${r.dfe_b.length}-tap DFE` : ""]
      .filter(Boolean).join(" + ") || "no equalizer";
  eyeScored = { result: lastResult, trace: sel,
                t: r.scored.t, values: r.scored.values,
                caption: `stateye: ${rxTxt} + ${eqTxt} — ` + (r.format === "NRZ"
                  ? `TDEC ${f(r.tdec_db)} dB` : `TDECQ ${f(r.tdecq_db)} dB`) };
  renderEye();
}
$("tq-run").addEventListener("click", measureEye);

function renderEye() {
  const hint = $("eye-hint"), canvas = $("eye-canvas"),
        ctrls = $("eye-controls"), sel = $("eye-trace"),
        swSel = $("eye-sweep"), swWrap = $("eye-sweep-wrap");
  const names = eyeTraceOptions();
  const usable = names.length > 0;
  hint.hidden = usable;
  canvas.style.display = usable ? "" : "none";
  ctrls.style.display = usable ? "" : "none";
  $("eye-tdecq").style.display = usable ? "" : "none";
  syncTdecqControls();   // NRZ/PAM4 follows the loaded pattern source
  if (!usable) {
    hint.textContent = "Run a transient analysis with at least one visible "
      + "probe, then fold it into an eye here.";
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
  $("eye-ui").disabled = $("eye-mod").disabled = long;
  if (long) {
    // with several probes the next one sits beside the chosen one, on one scale
    $("eye-tdecq").style.display = "none";
    swWrap.hidden = true;
    const pair = names.length > 1
      ? [sel.value, names[(names.indexOf(sel.value) + 1) % names.length]] : [sel.value];
    const eyes = pair.map((n) => lastResult.eyes[n]);
    const range = [Math.min(...eyes.map((e) => e.lo)), Math.max(...eyes.map((e) => e.hi))];
    $("eye-pair").classList.toggle("paired", pair.length > 1);
    $("eye-panel-eq").hidden = pair.length < 2;
    $("eye-metrics").textContent = "";
    [["eye-cap-sim", canvas], ["eye-cap-eq", $("eye-canvas-eq")]].slice(0, pair.length)
      .forEach(([cap, cv], i) => {
        $(cap).hidden = false;
        drawLongEye(cv, eyes[i], lastResult.x, range, pair.length > 1 ? 620 : 900, pair[i], $(cap));
      });
    $("eye-metrics-eq").textContent = "";
    return;
  }
  $("eye-cap-sim").textContent = "simulation (probe as recorded)";
  $("eye-cap-sim").title = "";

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
  drawEye(canvas, shown, t, perSweep, $("eye-metrics"), paired ? 620 : 900);
  if (paired) {
    $("eye-cap-eq").textContent = sc.caption;
    drawEye($("eye-canvas-eq"),
            [{ ...shown[0], name: `${sel.value} (stateye)`, values: sc.values }],
            sc.t, false, $("eye-metrics-eq"), 620);
  }
}

// Size an eye canvas to the dock.
function sizeEyeCanvas(canvas, width) {
  if (canvas.width !== width) canvas.width = width;
  // as tall as the dock leaves below the controls (150-420 px), so the eye
  // is not cut off at the default dock height
  const body = $("results-body").getBoundingClientRect();
  const top = canvas.getBoundingClientRect().top;
  // the room is in CSS pixels; when CSS stretches the canvas (the paired
  // view's width: 100%), its pixel height scales with the same factor
  const scale = canvas.clientWidth > 0 ? canvas.width / canvas.clientWidth : 1;
  const fit = body.height > 0 && top > 0
    ? Math.floor((body.bottom - top - 14) * scale) : 420;
  const height = Math.max(150, Math.min(420, fit));
  if (canvas.height !== height) canvas.height = height;
}

// Frame, ticks and labels around an eye's plot area.
function drawEyeAxes(ctx, { plotX, plotY, plotW, plotH, H }, lo, hi, unit) {
  ctx.save();
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(255,255,255,0.35)";
  ctx.strokeRect(plotX + 0.5, plotY + 0.5, plotW, plotH);
  ctx.font = '11px "SF Mono", ui-monospace, monospace';

  // y-axis: amplitude ticks (fmtSI-formatted), evenly spaced across the range
  ctx.fillStyle = "rgba(255,255,255,0.75)";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const yTicks = 5;
  for (let i = 0; i <= yTicks; i++) {
    const val = lo + (hi - lo) * i / yTicks;
    const yp = plotY + plotH * (1 - i / yTicks);
    ctx.beginPath();
    ctx.moveTo(plotX - 4, yp); ctx.lineTo(plotX, yp); ctx.stroke();
    ctx.fillText(fmtSI(val), plotX - 7, yp);
  }

  // x-axis: time in unit intervals, 0 .. 2 UI
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let i = 0; i <= 4; i++) {
    const ui2 = i / 2;                          // 0, 0.5, 1, 1.5, 2
    const xp = plotX + plotW * i / 4;
    ctx.beginPath();
    ctx.moveTo(xp, plotY + plotH); ctx.lineTo(xp, plotY + plotH + 4); ctx.stroke();
    ctx.fillText(ui2.toFixed(1), xp, plotY + plotH + 7);
  }

  // axis titles
  ctx.fillStyle = "rgba(255,255,255,0.55)";
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("time [UI]", plotX + plotW / 2, H - 1);
  ctx.translate(12, plotY + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textBaseline = "top";
  ctx.fillText(unit ? `amplitude [${unit}]` : "amplitude", 0, 0);
  ctx.restore();
}

// Draw a long-pattern eye (see longrun.fold): the histogram of every symbol, on a
// log colour scale so a one-in-a-million trace still shows, over the power range
// [lo, hi]. The skip box drops whole slices of the record.
function drawLongEye(canvas, eye, x, [lo, hi], width, name, caption) {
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

  // the caption first: its height decides how tall the canvas can be
  const kept = Math.floor(eye.symbols / slices) * (slices - first);
  const db = eye.tdec_db?.[first];
  const tdec = !eye.tdec_db ? "" : `TDEC ${db == null ? "undefined (a level crosses the average power)"
    : db.toFixed(2) + " dB"} &nbsp;|&nbsp; OMA ${escapeHtml(fmtQty(eye.oma[first], unit))}`;
  caption.innerHTML = `<b>${escapeHtml(name)}</b> &nbsp; <b>${tdec}</b><br>`
    + `worst eye height ${escapeHtml(at[best].gaps.map((v) => fmtQty(Math.max(0, v), unit)).join(" / "))}`
    + ` &nbsp;|&nbsp; width ${(open * 100).toFixed(0)}% UI`
    + ` &nbsp;|&nbsp; ${kept.toLocaleString("en-US")} symbols`
    + (first ? ` from ${fmtSI(first / slices * tEnd)}s` : "");
  caption.title = "TDEC: BER 1e-12 through the BT4 reference receiver at baud/2, over the symbols shown";
  sizeEyeCanvas(canvas, width);

  const W = canvas.width, H = canvas.height, ctx = canvas.getContext("2d");
  const g = { plotX: 64, plotY: 12, plotW: W - 78, plotH: H - 46, H };
  ctx.fillStyle = "#121218";
  ctx.fillRect(0, 0, W, H);
  const img = document.createElement("canvas");
  img.width = 2 * columns; img.height = rows;
  const ictx = img.getContext("2d"), data = ictx.createImageData(2 * columns, rows);
  // centre the best sample: column c ends at (c + 1) / columns of a UI
  const shift = columns / 2 - Math.round((best + 1) / samples * columns);
  for (let c = 0; c < columns; c++) for (let r = 0; r < rows; r++) {
    const v = counts[c * rows + r];
    if (!v) continue;
    const a = 255 * (0.12 + 0.88 * Math.log(1 + v) / Math.log(1 + peak));
    for (const rep of [0, columns]) {
      const col = (c + shift + columns) % columns + rep;
      data.data.set([255, 183, 77, a], 4 * ((rows - 1 - r) * img.width + col));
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
function drawEye(canvas, shown, t, perSweep, metricsEl, width) {
  sizeEyeCanvas(canvas, width);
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
    metricsEl.textContent = "record too short for this UI";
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
  if (!(hi > lo)) { metricsEl.textContent = "flat trace"; return; }
  const pad = 0.08 * (hi - lo);
  lo -= pad; hi += pad;

  // density render: overlay 2-UI segments with low alpha, inside a plot area
  // that leaves margins for the x-axis (time in UI) and y-axis (amplitude)
  const W = canvas.width, H = canvas.height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#121218";
  ctx.fillRect(0, 0, W, H);
  const mL = 64, mR = 14, mT = 12, mB = 34;   // axis margins
  const plotX = mL, plotY = mT;
  const plotW = W - mL - mR, plotH = H - mT - mB;
  const span = 2 * osr;                       // 2 UI across the plot area
  const px = (k) => plotX + (k / span) * plotW;
  const py = (y) => plotY + plotH - ((y - lo) / (hi - lo)) * plotH;
  const alpha = Math.max(0.03, 0.10 / Math.sqrt(records.length));
  // the fold starts at the skip time, not at a symbol boundary: centre the
  // drawing (and the metrics) on the eye's most open phase
  const phase0 = eyeDecisionPhase(records, n, osr, nlv);
  const shift = (osr / 2 - phase0 + osr) % osr;
  // overlaying several swept values: tint each eye with its plot colour so the
  // families stay distinguishable; otherwise use the flat per-domain hue.
  const domHue = tr.domain === "optical"
    ? "rgb(255,183,77)" : "rgb(110,203,245)";
  ctx.lineWidth = 1;
  ctx.globalAlpha = alpha;
  records.forEach((ys, ri) => {
    ctx.strokeStyle = perSweep ? traceStroke(shown[ri]) : domHue;
    for (let i = 0; i + 1 < n; i++) {
      const k = (i + shift) % osr;            // phase within one UI
      for (const rep of [0, osr]) {           // draw into both UI windows
        ctx.beginPath();
        ctx.moveTo(px(k + rep), py(ys[i]));
        ctx.lineTo(px(k + rep + 1), py(ys[i + 1]));
        ctx.stroke();
      }
    }
  });
  ctx.globalAlpha = 1;
  // UI gridlines + centre markers
  ctx.strokeStyle = "rgba(255,255,255,0.18)";
  ctx.setLineDash([4, 5]);
  for (const k of [0, osr, 2 * osr]) {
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
  // note whether these metrics pool several swept eyes or describe just one
  const swNote = isSweep
    ? (perSweep ? `${records.length} eyes overlaid  |  ` : `${swSel.value}  |  `)
    : "";
  metricsEl.textContent = swNote +
    `levels: ${km.levels.map((x) => fmtQty(x, unit)).join(" / ")}` +
    `  |  eye height: ${eyes.map((h) => fmtQty(h, unit)).join(" / ")}` +
    `  |  width: ${(widthUI * 100).toFixed(0)}% UI` +
    `  |  ${centre.length} samples`;

  // draw level lines
  ctx.strokeStyle = "rgba(120,255,160,0.35)";
  ctx.setLineDash([2, 6]);
  for (const l of km.levels) {
    ctx.beginPath();
    ctx.moveTo(plotX, py(l)); ctx.lineTo(plotX + plotW, py(l)); ctx.stroke();
  }
  ctx.setLineDash([]);

  drawEyeAxes(ctx, { plotX, plotY, plotW, plotH, H }, lo, hi, unit);
}

// ---------------------------------------------------------------------------
// coherent link report: constellation scatter + EVM / per-cluster EVM / BER
// ---------------------------------------------------------------------------
function drawConstellation(canvas, coh) {
  const W = canvas.width, H = canvas.height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#121218";
  ctx.fillRect(0, 0, W, H);
  const m = 30, plotX = m, plotY = m, plotW = W - 2 * m, plotH = H - 2 * m;
  // symmetric range from the reference constellation (with headroom)
  let lim = 0;
  for (let i = 0; i < coh.const_re.length; i++)
    lim = Math.max(lim, Math.abs(coh.const_re[i]), Math.abs(coh.const_im[i]));
  lim *= 1.35;
  if (!(lim > 0)) lim = 1.5;
  const px = (x) => plotX + (x + lim) / (2 * lim) * plotW;
  const py = (y) => plotY + plotH - (y + lim) / (2 * lim) * plotH;
  // axes
  ctx.strokeStyle = "#33334a"; ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(px(-lim), py(0)); ctx.lineTo(px(lim), py(0));
  ctx.moveTo(px(0), py(-lim)); ctx.lineTo(px(0), py(lim));
  ctx.stroke();
  // received cloud
  const n = coh.rx_re.length;
  ctx.fillStyle = coh.counted.ber > 1e-2
    ? "rgba(240,143,176,0.5)" : "rgba(110,203,245,0.45)";
  const alpha = Math.max(0.15, Math.min(0.6, 400 / Math.max(n, 1)));
  ctx.globalAlpha = alpha;
  for (let i = 0; i < n; i++) {
    ctx.beginPath();
    ctx.arc(px(coh.rx_re[i]), py(coh.rx_im[i]), 1.6, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  // reference points
  ctx.fillStyle = "#ffb74d";
  for (let i = 0; i < coh.const_re.length; i++) {
    ctx.beginPath();
    ctx.arc(px(coh.const_re[i]), py(coh.const_im[i]), 3, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function renderCoherent(holder, coh) {
  const c = coh.counted;
  const berTxt = c.bit_errors === 0
    ? `0 / ${c.bits} bits (no errors observed)`
    : `${c.bit_errors} / ${c.bits} bits = ${c.ber.toExponential(2)}`;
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
      <table id="link-table">
        <tr><th>modulation</th><td>${coh.name} (vs ${coh.pattern},
          UI ${fmtSI(coh.ui)}s)</td></tr>
        <tr><th>EVM (rms)</th><td><b>${coh.evm_pct.toFixed(2)}%</b>
          (${coh.evm_db.toFixed(1)} dB, SNR ${coh.snr_db.toFixed(1)} dB)</td></tr>
        <tr><th>per-cluster EVM</th><td>${clTxt}</td></tr>
        <tr><th>counted BER</th><td>${berTxt}</td></tr>
        <tr><th>counted SER</th><td>${c.sym_errors} / ${c.symbols} symbols</td></tr>
        <tr><th>EVM-fit BER estimate</th><td>${coh.ber_evm.toExponential(2)}</td></tr>
        <tr><th>DSP</th><td>eq: ${coh.eq}, CPR: ${coh.cpr}, CFO ${cfo},
          lag ${coh.lag}</td></tr>
      </table>
      <div id="link-plot" style="display:flex;align-items:center;
        justify-content:center"></div>
    </div>`);
  const box = holder.querySelector("#link-plot");
  const side = Math.max(220, Math.min(box.clientWidth || 360,
    $("results").clientHeight - 40));
  const canvas = document.createElement("canvas");
  canvas.width = side; canvas.height = side;
  canvas.style.maxWidth = "100%";
  box.appendChild(canvas);
  drawConstellation(canvas, coh);
}

// link report tab: BER/Q metrics + bathtub (transient) or pulse/COM (pulse)
// ---------------------------------------------------------------------------
function renderLink() {
  const holder = $("link-report");
  holder.innerHTML = "";
  const { optim: opt, coherent: coh, ami, link: rep, pulse: pul } = escapeStrings({
    optim: lastResult?.optim, coherent: lastResult?.coherent, ami: lastResult?.ami,
    link: lastResult?.link, pulse: lastResult?.pulse });
  if (opt) {
    const rows = opt.best.map((b, i) =>
      `<tr><th>${b.inst}.${b.param}</th><td>${fmtSI(b.value)}</td>
       <td class="num">${isFinite(opt.sens[i]) ? opt.sens[i].toExponential(2) : "—"}</td></tr>`)
      .join("");
    const div = document.createElement("div");
    div.className = "link-grid";
    div.innerHTML = `
      <table id="link-table">
        <tr><th>objective</th><td colspan="2">${opt.objective}
          (${opt.maximize ? "maximized" : "minimized"})</td></tr>
        <tr><th>best value</th><td colspan="2"><b>${fmtSI(opt.best_obj)}</b>
          after ${opt.evals} ${opt.corners
            ? `points &times; ${opt.evals_per_point} corners` : "runs"}</td></tr>
        ${opt.corners ? `<tr><th>${opt.aggregate} of</th><td colspan="2">${
          Object.entries(opt.corners).map(([c, v]) =>
            `${c === opt.plotted_corner ? `<b>${c}</b>` : c} ${fmtSI(v)}`).join(" &middot; ")}
          <span class="link-hint">(plots: ${opt.plotted_corner})</span></td></tr>` : ""}
        <tr><th></th><td><b>optimum</b></td><td><b>d(obj)/d(param)</b></td></tr>
        ${rows}
        <tr><td colspan="3"><button id="btn-opt-apply">Apply to schematic</button></td></tr>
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
      alert("optimum applied to the schematic");
    });
    // fall through: also show link/pulse cards from the final run, if any
  }
  if (coh) { renderCoherent(holder, coh); return; }
  if (ami) renderAmi(holder, ami);
  if ((opt || ami) && !rep && !pul) return;
  if (!rep && !pul) {
    holder.innerHTML = `<div class="insp-empty" style="padding:16px">
      No link report. Transient: pick a received probe in the
      &ldquo;BER vs&rdquo; select above (needs a PRBS source), then Run.
      Drop Rx&nbsp;FFE / Rx&nbsp;DFE blocks on the receive path to equalize.
      Coherent link: build a QAM source &rarr; IQ&nbsp;modulator &rarr;
      coherent&nbsp;receiver and set the coherent report&rsquo;s I/Q probes.
      Or run the Pulse&nbsp;/&nbsp;COM analysis.</div>`;
    return;
  }
  const fmtTaps = (taps) => taps.map((v) => v.toFixed(3)).join(", ") || "—";
  if (rep) {
    const c = rep.counted, q = rep.qfit;
    const eqMode = rep.adaptive
      ? ` <span class="link-hint">(LMS, rate ${rep.adapt_rate})</span>`
      : (rep.ffe_taps.length > 1 || rep.dfe_taps.length
        ? ' <span class="link-hint">(least-squares)</span>' : "");
    const berTxt = c.bit_errors === 0
      ? `0 / ${c.bits} bits (no errors observed)`
      : `${c.bit_errors} / ${c.bits} bits = ${c.ber.toExponential(2)}`;
    holder.insertAdjacentHTML("beforeend", `
      <div class="link-grid">
        <table id="link-table">
          <tr><th>received probe</th><td>${rep.probe} (vs ${rep.pattern},
            ${rep.nlv === 4 ? "PAM4" : "NRZ"}, UI ${fmtSI(rep.ui)}s)</td></tr>
          <tr><th>sampling phase</th><td>${(rep.sampling_phase_ui * 100).toFixed(0)}%
            UI, lag ${rep.lag_ui} UI, corr ${rep.corr.toFixed(3)}</td></tr>
          <tr><th>counted BER</th><td>${berTxt}</td></tr>
          <tr><th>counted SER</th><td>${c.sym_errors} / ${c.symbols} symbols</td></tr>
          ${q.ok ? `
          <tr><th>Q (per eye)</th><td>${q.q.map((x) => x.toFixed(2)).join(" / ")}</td></tr>
          <tr><th>Q-fit BER estimate</th><td>${q.ber_est.toExponential(2)}</td></tr>
          <tr><th>levels</th><td>${q.levels.map((x) => fmtQty(x, rep.unit || "")).join(" / ")}</td></tr>`
          : `<tr><th>Q fit</th><td>${q.reason || "failed"}</td></tr>`}
          ${rep.tdecq ? `
          <tr><th>TDECQ</th><td><b>${rep.tdecq.tdecq_db.toFixed(2)} dB</b>
            <span class="link-hint">(${rep.tdecq.tdecq_raw_db == null ? "unequalized eye closed" : `${rep.tdecq.tdecq_raw_db.toFixed(2)} dB unequalized`}${
              rep.tdecq.family === "outer" ? "" : "; crossing-point OMA — set the PRBS sequence to prbs+oma, or run a full PRBS-13Q, for OMA_outer"})</span></td></tr>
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
        width: 460, height: Math.max(170, $("results").clientHeight - 170),
        scales: { x: { time: false } },
        axes: [
          { stroke: "#8a8aa3", grid: { stroke: "#33334a", width: 1 },
            ticks: { stroke: "#33334a" }, label: "sampling phase [UI]",
            labelFont: "11px sans-serif", labelSize: 18, font: "11px sans-serif" },
          { stroke: "#8a8aa3", grid: { stroke: "#33334a", width: 1 },
            ticks: { stroke: "#33334a" }, label: "log10(BER)", size: 46,
            labelFont: "11px sans-serif", labelSize: 18, font: "11px sans-serif" },
        ],
        series: [
          { label: "phase" },
          { label: rep.adc ? "bathtub (pre-ADC)" : "bathtub", stroke: "#f08fb0", width: 1.6,
            value: (u, v) => v == null ? "" : v.toFixed(2) },
        ],
        cursor: { drag: { x: true, y: false } },
      };
      plots.push(new uPlot(opts, [tub.phase_ui, tub.log10_ber],
                           holder.querySelector("#link-plot")));
    }
    return;
  }
  // pulse / COM report
  holder.insertAdjacentHTML("beforeend", `
    <div class="link-grid">
      <table id="link-table">
        <tr><th>probe</th><td>${pul.probe} (UI ${fmtSI(pul.ui)}s)</td></tr>
        <tr><th>raw cursor</th><td>${fmtSI(pul.h_raw_peak)} at symbol
          ${pul.cursor}</td></tr>
        <tr><th>ISI-limited FOM</th><td><b>${pul.fom_db.toFixed(1)} dB</b>
          (half eye / &sigma;<sub>ISI</sub>, ${pul.levels === 4 ? "PAM4" : "NRZ"})</td></tr>
        <tr><th>&sigma;_ISI (residual)</th><td>${pul.sigma_isi.toExponential(3)}</td></tr>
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
    width: 460, height: Math.max(170, $("results").clientHeight - 170),
    scales: { x: { time: false } },
    axes: [
      { stroke: "#8a8aa3", grid: { stroke: "#33334a", width: 1 },
        ticks: { stroke: "#33334a" }, label: "symbol", labelSize: 18,
        labelFont: "11px sans-serif", font: "11px sans-serif" },
      { stroke: "#8a8aa3", grid: { stroke: "#33334a", width: 1 },
        ticks: { stroke: "#33334a" }, label: "normalised", size: 46,
        labelFont: "11px sans-serif", font: "11px sans-serif" },
    ],
    series: [
      { label: "k" },
      { label: "pulse h[k]", stroke: "#6ecbf5", width: 1.6,
        points: { show: true, size: 5 } },
      { label: "after EQ", stroke: "#8fd18f", width: 1.6, dash: [5, 4],
        points: { show: true, size: 4 } },
    ],
    cursor: { drag: { x: true, y: false } },
  };
  plots.push(new uPlot(opts, [idx, pul.h, eqAligned],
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
  const ax = (label, size) => ({
    stroke: "#8a8aa3", grid: { stroke: "#33334a", width: 1 },
    ticks: { stroke: "#33334a" }, label, labelSize: 18, size,
    labelFont: "11px sans-serif", font: "11px sans-serif" });
  return [ax(xlabel), ax(ylabel, 46)];
}

function drawBerMap(canvas, map) {
  // log10(BER) heat map: phase (x) x threshold (y), magma-ish ramp, with
  // the 1e-6 / 1e-12 contour bands picked out
  const W = canvas.width, H = canvas.height, m = 34;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#121218"; ctx.fillRect(0, 0, W, H);
  const z = map.log10_ber, nv = z.length, np = z[0].length;
  const cw = (W - 2 * m) / np, ch = (H - 2 * m) / nv;
  const ramp = (t) => {        // t: 0 (BER 1e-16 or less) .. 1 (BER 0.5)
    const r = Math.round(255 * Math.min(1, 0.05 + 1.2 * t));
    const g = Math.round(255 * Math.max(0, Math.min(1, 1.3 * t - 0.35)));
    const b = Math.round(255 * Math.max(0, Math.min(1, 0.45 - 0.4 * t + 0.6 * t * t)));
    return `rgb(${r},${g},${b})`;
  };
  for (let i = 0; i < nv; i++) {
    for (let j = 0; j < np; j++) {
      const v = z[i][j] ?? -30;
      ctx.fillStyle = (Math.abs(v + 12) < 0.35 || Math.abs(v + 6) < 0.25)
        ? "#ffffff" : ramp(Math.max(0, (v + 16) / (16 + Math.log10(0.5))));
      ctx.fillRect(m + j * cw, H - m - (i + 1) * ch, cw + 0.6, ch + 0.6);
    }
  }
  ctx.fillStyle = "#8a8aa3"; ctx.font = "11px sans-serif";
  const ph = map.phase_ui, vv = map.v;
  ctx.fillText(`${ph[0].toFixed(2)}`, m, H - m + 14);
  ctx.fillText(`${ph[ph.length - 1].toFixed(2)} UI`, W - m - 34, H - m + 14);
  ctx.fillText(`${(vv[vv.length - 1] * 1e3).toFixed(0)} mV`, 2, m + 4);
  ctx.fillText(`${(vv[0] * 1e3).toFixed(0)}`, 2, H - m);
  ctx.fillText("statistical eye (white: 1e-6 / 1e-12)", m, 14);
}

function renderAmi(holder, ami) {
  const fmtE = (x) => (x === null || x === undefined) ? "\u2014"
    : (x === 0 ? "0" : Number(x).toExponential(2));
  const c = ami.td.counted;
  const berTxt = c.bit_errors === 0
    ? `0 / ${c.bits} bits (no errors observed)`
    : `${c.bit_errors} / ${c.bits} bits = ${fmtE(c.ber)}`;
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
  div.innerHTML = `<div style="display:flex;flex-direction:column;gap:10px;max-width:560px">
    <table id="link-table" style="max-width:560px">
      <tr><th>IBIS-AMI Rx</th><td><b>${ami.model}</b> (${ami.where}) on
        ${ami.probe}, ${ami.modulation}, UI ${fmtSI(ami.ui)}s</td></tr>
      <tr><th>counted BER</th><td><b>${berTxt}</b>
        <span class="link-hint">(GetWave + its recovered clock, after
        ${ami.td.skip} ignored UI; Q-fit estimate ${fmtE(ami.td.qfit_ber)})</span></td></tr>
      <tr><th>statistical BER estimate</th><td>${fmtE(ami.stat.ber)}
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
    <div id="ami-plots" style="display:flex;gap:12px;flex-wrap:wrap;flex:1;min-width:340px"></div>`;
  holder.appendChild(div);
  const box = div.querySelector("#ami-plots");
  const ph = Math.max(180, Math.min(260, $("results").clientHeight - 60));
  const canvas = document.createElement("canvas");
  canvas.width = 300; canvas.height = ph;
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
      stroke: AMI_COLORS[i], width: 1.5, spanGaps: true });
    tubData.push(on(tb.phase_ui, tb.log10_ber));
  });
  tubSeries.push({ label: "time domain", stroke: "#ffffff", width: 0,
    points: { show: true, size: 4, fill: "#ffffff" } });
  tubData.push(on(ami.td.bathtub.phase_ui, ami.td.bathtub.log10_ber));
  const tub = document.createElement("div");
  box.appendChild(tub);
  plots.push(new uPlot({ width: 330, height: ph, scales: { x: { time: false },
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
    plots.push(new uPlot({ width: 420, height: ph, scales: { x: { time: false } },
      axes: amiAxes("time [UI]", "adaptation"),
      series: [{ label: "UI" }, ...keys.map((k, i) => ({
        label: k, stroke: AMI_COLORS[i % AMI_COLORS.length], width: 1.2,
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
$("btn-results-toggle").addEventListener("click", () => {
  $("results").classList.toggle("collapsed");
  $("btn-results-toggle").innerHTML =
    $("results").classList.contains("collapsed") ? "&#9650;" : "&#9660;";
});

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
  download("circuit.json", JSON.stringify(
    { title: tabs[activeTab]?.title || "photonflux circuit",
      schematic: state, ...flowDocFields() },
    null, 2), "application/json");
}
$("btn-save").addEventListener("click", saveJSON);

$("btn-load").addEventListener("click", () => $("file-load").click());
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
  } catch (e) { setHint(`could not load: ${e}`, true); }
});

$("btn-new").addEventListener("click", () => {
  commit(() => { state = { instances: {}, wires: [], probes: [], notes: [],
    globals: { baud: DEFAULT_BAUD } }; resolveSheet(); });
  selection = null;
  const t = tabs[activeTab];
  if (t) { t.title = ""; t.experiment = null; renderTabStrip(); updateExperimentBar(); }
  renderInspector();
});

$("btn-undo").addEventListener("click", undo);
$("btn-redo").addEventListener("click", redo);
$("btn-newtab").addEventListener("click", newTab);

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
  const circuitBox = [x0, y0, x1, y1];
  for (const note of sheet.notes || []) {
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
    requestAnimationFrame(() => setTimeout(zoomToFit, 120));
    return;
  }
  const fit = (bx0, by0, bx1, by1) => Math.min(1.6, Math.max(0.25,
    Math.min(r.width / (bx1 - bx0), r.height / (by1 - by0)) * 0.92));
  // Frame the notes too, unless a long note would shrink the circuit itself
  // to under 3/4 of its own fit -- then the circuit wins and the note is a
  // pan away.
  let k = fit(x0, y0, x1, y1);
  const kCircuit = fit(...circuitBox);
  if (k < 0.75 * kCircuit) { [x0, y0, x1, y1] = circuitBox; k = kCircuit; }
  view.k = k;
  view.x = (r.width - (x1 + x0) * k) / 2;
  view.y = (r.height - (y1 + y0) * k) / 2;
  render();
}

// Open a reference testbench (webapp/examples/<id>.json) — from the Library
// and Learn panels (learn.js). Opens in a fresh tab unless this one is empty,
// so work in progress is never clobbered; returns the loaded document.
async function openExample(id) {
  const resp = await fetch("/api/examples/" + encodeURIComponent(id));
  if (!resp.ok) throw new Error(`no example ${id}`);
  const doc = await resp.json();
  if (!docEmpty(state)) newTab();
  loadDocument(doc);
  tabs[activeTab].title = doc.title || "";
  renderTabStrip();
  autosave();
  // The full write-up already lives in the on-schematic notes textbox, so
  // don't also echo the one-line description into the bottom hint bar (ALE-43).
  return doc;
}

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
$("btn-upva").addEventListener("click", () => {
  const file = document.createElement("input");
  file.type = "file";
  file.accept = ".va";
  file.onchange = () => {
    const f = file.files[0];
    if (!f) return;
    f.text().then(async (text) => {
      const resp = await (await fetch("/api/upload_va", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: f.name, content: text }),
      })).json();
      if (!resp.ok) { alert(`compile failed:\n${resp.error}`); return; }
      CAT = await (await fetch("/api/components")).json();
      ensureSymbols();
      buildPalette();
      const w = (resp.warnings || []).join("\n");
      alert(`registered ${resp.entry.label}` + (w ? `\n\nnotes:\n${w}` : ""));
    });
  };
  file.click();
});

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

function normalizeSchematic(s) {
  const wires = (w) => (w || []).map((e) =>
    Array.isArray(e) ? { from: e[0], to: e[1] } : e);
  // subcircuit definitions ride inside the document so save/load, undo and the
  // notebook mirror round-trip them with everything else
  const subs = {};
  for (const [name, d] of Object.entries((s && s.subcircuits) || {})) {
    const ds = d.schematic || {};
    subs[name] = {
      name: d.name || name,
      label: d.label || name,
      params: (d.params || []).map((p) => ({
        name: p.name, default: p.default,
        bind: (p.bind || []).map((b) => ({ instance: b.instance, param: b.param })),
      })),
      schematic: {
        instances: migrateInstances(ds.instances || {}),
        wires: wires(ds.wires),
        probes: ds.probes || [],
        notes: ds.notes || [],
        globals: ds.globals || {},
      },
    };
  }
  return {
    instances: migrateInstances((s && s.instances) || {}),
    wires: wires(s && s.wires),
    probes: (s && s.probes) || [],
    notes: (s && s.notes) || [],
    subcircuits: subs,
    globals: (s && s.globals) || {},
  };
}

async function boot() {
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
    } catch { render(); }
  }
  renderInspector();
  startMirror();
  initExperiments();
  window.initLab?.();
  window.initInstrument?.();
  window.initRobust?.();
}
boot();
