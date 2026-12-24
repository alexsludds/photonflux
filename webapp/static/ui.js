// ---------------------------------------------------------------------------
// Shell UI: theme, toasts, dialogs, the main menu, the command palette, the
// library and the shortcut sheet. Loaded before app.js, whose globals
// ($, state, sheet, CAT, ...) are only touched from inside functions.
// ---------------------------------------------------------------------------
"use strict";

const uiEsc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const icon = (name) => `<svg class="ico" aria-hidden="true"><use href="#i-${name}"/></svg>`;
// shortcuts are written the Mac way and spelled out elsewhere
const isMac = /Mac|iP(hone|ad)/.test(navigator.platform);
const keyText = (s) => (isMac ? s : s.replace(/⇧\s?/g, "Shift+").replace(/⌥/g, "Alt+")
  .replace(/⌘/g, "Ctrl+").replace(/↩/g, "Enter"));
const cssVar = (name) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// one headline number: label, value, optional small print
function statHtml(label, value, sub = "", cls = "") {
  return `<div class="stat ${cls}"><div class="k">${label}</div>
    <div class="v${cls.includes("long") ? " long" : ""}">${value}</div>${
    sub ? `<div class="s">${sub}</div>` : ""}</div>`;
}

const UNIT_GLYPH = { Ohm: "Ω", "Ohm*mm": "Ω·mm", "um": "µm", "um^2": "µm²",
  "m^2": "m²", "m^3": "m³", "1/m^3": "m⁻³", "A/V^2": "A/V²", "m^2/W": "m²/W",
  "V*cm": "V·cm", "A/rtHz": "A/√Hz", "V/rtHz": "V/√Hz", "fF/um": "fF/µm", "deg": "°" };
const prettyUnit = (u) => UNIT_GLYPH[u] || u || "";

// ---------------------------------------------------------------------------
// theme
// ---------------------------------------------------------------------------
const lightQuery = matchMedia("(prefers-color-scheme: light)");
function themeMode() { return document.documentElement.dataset.theme || "system"; }
function isLight() {
  const m = themeMode();
  return m === "light" || (m === "system" && lightQuery.matches);
}
function setTheme(mode) {
  if (mode === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = mode;
  try {
    if (mode === "system") localStorage.removeItem("photonflux_theme");
    else localStorage.setItem("photonflux_theme", mode);
  } catch {}
  themeChanged();
}
// plots and canvases bake their colours in, so they are redrawn
function themeChanged() {
  render();
  rerenderResults();
  if (lastResult?.ok) renderLink();
  buildPalette();
  renderInspector();
  $("tab-layout").querySelector("canvas")?.redraw();
}
lightQuery.addEventListener("change", () => { if (themeMode() === "system") themeChanged(); });

// Probe and trace colours are stored for a dark background; on the light one
// darken each until it reads (3:1 against white), keeping its hue.
const inkCache = new Map();
function traceInk(hex) {
  if (!/^#[0-9a-f]{6}$/i.test(hex || "")) hex = "#a5afab";   // a probe saved without a colour
  const light = isLight(), key = light + hex;
  if (inkCache.has(key)) return inkCache.get(key);
  let rgb = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
  const lum = (c) => c.map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
    .reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0);
  if (light) while (1.05 / (lum(rgb) + 0.05) < 3.4) rgb = rgb.map((v) => v * 0.94);
  else while (lum(rgb) < 0.14) rgb = rgb.map((v) => v + (1 - v) * 0.08);
  const out = "#" + rgb.map((v) => Math.round(v * 255).toString(16).padStart(2, "0")).join("");
  inkCache.set(key, out);
  return out;
}

// ---------------------------------------------------------------------------
// toasts + dialogs
// ---------------------------------------------------------------------------
function toast(msg, { err = false, action = null, label = "", ms = 0 } = {}) {
  const holder = document.getElementById("toasts");
  for (const old of holder.children) if (old.dataset.msg === msg) old.remove();
  const el = document.createElement("div");
  el.className = "toast" + (err ? " err" : "");
  el.dataset.msg = msg;
  el.innerHTML = `<span>${uiEsc(msg)}</span>`;
  if (action) {
    const b = document.createElement("button");
    b.className = "btn"; b.textContent = label;
    b.onclick = () => { el.remove(); action(); };
    el.appendChild(b);
  }
  holder.appendChild(el);
  while (holder.children.length > 3) holder.firstChild.remove();
  setTimeout(() => el.remove(), ms || (err || action ? 7000 : 3500));
}

const modalOpen = () => !!document.querySelector(".modal-backdrop, dialog[open]");

// A modal surface: Esc or a click on the backdrop closes it, focus stays in it
// and returns to where it was.
function openModal(inner, cls = "", label = "") {
  document.querySelector(".modal-backdrop")?._close?.();
  const back = document.createElement("div");
  const prev = document.activeElement;
  back.className = "modal-backdrop";
  back.innerHTML = `<div class="modal ${cls}" tabindex="-1" role="dialog" aria-modal="true"
    aria-label="${uiEsc(label)}">${inner}</div>`;
  document.body.appendChild(back);
  const m = { el: back.firstElementChild, onclose: null };
  m.close = () => {
    if (!back.isConnected) return;
    back.remove();
    prev?.focus?.();
    m.onclose?.();
  };
  back._close = m.close;
  back.addEventListener("mousedown", (e) => { if (e.target === back) m.close(); });
  back.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); m.close(); return; }
    if (e.key !== "Tab") return;
    const f = [...back.querySelectorAll("button, input, select, textarea, a[href], [tabindex='0']")]
      .filter((x) => x.offsetParent && !x.disabled);
    if (!f.length) return;
    const first = f[0], last = f[f.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });
  back.querySelectorAll(".modal-x").forEach((b) => { b.onclick = m.close; });
  return m;
}
const modalHead = (title, extra = "") => `<div class="modal-head">
  <span class="modal-title">${title}</span>${extra}
  <button class="icon-btn modal-x" title="Close (Esc)" aria-label="Close">${icon("close")}</button></div>`;

// Ask for one or more text values. fields: [{name, label, value, placeholder}];
// check(values) returns an error string or "". Resolves to values, or null.
function askForm(title, fields, okLabel, check = () => "") {
  return new Promise((resolve) => {
    let result = null;
    const m = openModal(`${modalHead(uiEsc(title))}<form class="modal-form">
      ${fields.map((f) => `<label>${uiEsc(f.label)}<input name="${f.name}" autocomplete="off"
        spellcheck="false" value="${uiEsc(f.value ?? "")}" placeholder="${uiEsc(f.placeholder ?? "")}"></label>`).join("")}
      <div class="flow-err"></div>
      <div class="foot"><button type="button" class="btn modal-x2">Cancel</button>
        <button class="btn primary">${uiEsc(okLabel)}</button></div></form>`, "small", title);
    m.onclose = () => resolve(result);
    const form = m.el.querySelector("form");
    form.querySelector(".modal-x2").onclick = m.close;
    form.onsubmit = (e) => {
      e.preventDefault();
      const v = Object.fromEntries(fields.map((f) => [f.name, form.elements[f.name].value.trim()]));
      const err = check(v);
      form.querySelector(".flow-err").textContent = err || "";
      if (err) return;
      result = v;
      m.close();
    };
    form.querySelector("input").select();
  });
}

// ---------------------------------------------------------------------------
// main menu + shortcuts
// ---------------------------------------------------------------------------
function openMainMenu() {
  const r = document.getElementById("btn-menu").getBoundingClientRect();
  const mode = themeMode();
  const th = (m, label) => ({ label, hint: mode === m ? "✓" : "", action: () => setTheme(m) });
  showContextMenu(r.left, r.bottom + 6, [
    { label: "New schematic", action: newTab },
    { label: "Open file…", action: () => $("file-load").click() },
    { label: "Library…", hint: "E", action: showLibrary },
    { label: "Lessons", hint: "L", action: () => railShow("learn") },
    { label: "Run history…", action: () => $("history-run").click() },
    { label: "Save as JSON", hint: "⌘S", action: saveJSON },
    { label: "Export results as CSV", disabled: !(lastResult?.ok && lastResult.traces),
      action: () => $("btn-csv").click() },
    { label: "Lay out the chip", disabled: docEmpty(state), action: () => openLayout() },
    { label: "Export as IBIS-AMI model…", disabled: docEmpty(state), action: openAmiExport },
    { sep: true },
    { label: "Clear this schematic", danger: true, disabled: docEmpty(state), action: clearSchematic },
    { sep: true },
    { header: "Appearance" },
    th("system", "Match system"), th("dark", "Dark"), th("light", "Light"),
    { sep: true },
    { label: "Keyboard shortcuts", hint: "?", action: openShortcuts },
  ]);
}

function openShortcuts() {
  const rows = [
    ["Search everything", "⌘K"], ["Run", "⌘↩"], ["Stop, cancel, deselect", "Esc"],
    ["Find a part", "I"], ["Library", "E"], ["Lessons", "L"], ["Place a probe", "P"], ["Place ground", "G"],
    ["Rotate", "R"], ["Flip horizontal / vertical", "F / ⇧F"],
    ["Duplicate", "⌘D"], ["Copy, cut, paste", "⌘C  ⌘X  ⌘V"], ["Delete", "Del"],
    ["Select all", "⌘A"], ["Add to selection", "⇧ click"], ["Select an area", "⇧ drag"],
    ["Nudge selection", "Arrow keys"], ["Keep placing the same part", "⇧ click"],
    ["Pan", "Drag background or two-finger scroll"], ["Zoom", "Wheel, pinch, + / −"],
    ["Fit / 100%", "0 / 1"], ["Show or hide notes", "N"], ["Undo / redo", "⌘Z / ⇧⌘Z"],
    ["Save", "⌘S"], ["Run flow from this step", "⇧⌘↩"], ["Run this flow step only", "⌥⌘↩"],
  ];
  openModal(`${modalHead("Keyboard shortcuts")}<div class="modal-body"><div class="keys">${
    rows.map(([a, b]) => `<div><span>${a}</span><kbd>${keyText(b)}</kbd></div>`).join("")}</div></div>`,
    "", "Keyboard shortcuts").el.querySelector(".modal-x").focus();
}

// ---------------------------------------------------------------------------
// command palette (Cmd+K): actions, parts, lessons, examples and the circuit's parts
// ---------------------------------------------------------------------------
function partGlyph(type, w = 34, h = 26) {
  const sym = S[type];
  if (!sym) return `<svg width="${w}" height="${h}"></svg>`;
  const k = Math.min((w - 4) / sym.w, (h - 3) / sym.h, 0.62);
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><g class="comp"
    transform="translate(${w / 2 - sym.w * k / 2},${h / 2 - sym.h * k / 2}) scale(${k})">${sym.draw()}</g></svg>`;
}

function commandItems() {
  const act = (t, sub, run) => ({ g: "Actions", t, sub: keyText(sub), run });
  const items = [
    act("Run simulation", "⌘↩", () => runSim("all")),
    act("Browse the library", "E", showLibrary),
    act("Browse lessons", "L", () => railShow("learn")),
    act("Run history", "", () => $("history-run").click()),
    act("Robustness study", "", () => $("robust-run").click()),
    act("New schematic", "", newTab),
    act("Open file", "", () => $("file-load").click()),
    act("Save as JSON", "⌘S", saveJSON),
    act("Lay out the chip", "", () => openLayout()),
    act("Export as IBIS-AMI model", "", openAmiExport),
    act("Fit to view", "0", zoomToFit),
    act("Place a probe", "P", armProbe),
    act("Show or hide notes", "N", toggleNotes),
    act("New subcircuit", "", newSubcircuit),
    act("Add a Verilog-A model", "", uploadVa),
    act(isLight() ? "Switch to dark" : "Switch to light", "", () => setTheme(isLight() ? "dark" : "light")),
    act("Keyboard shortcuts", "?", openShortcuts),
  ];
  for (const o of $("sel-analysis").options)
    if (!o.hidden) items.push(act(`Analysis: ${o.textContent}`, "", () => {
      setRightView("setup", true);
      $("sel-analysis").value = o.value;
      // bubbles: the run panel's listener files it on the selected flow step
      $("sel-analysis").dispatchEvent(new Event("change", { bubbles: true }));
    }));
  for (const [id, inst] of Object.entries(sheet.instances))
    items.push({ g: "In this circuit", t: id, sub: catEntry(inst.type)?.label || inst.type, type: inst.type,
                 run: () => revealInstance(id) });
  for (const { type, entry } of placeableParts())
    items.push({ g: "Place a part", t: entry.label, sub: entry.category, type, key: type,
                 run: () => armPlacement(type) });
  for (const [id, m] of Object.entries(pfLearn.INDEX.lessons || {}))
    items.push({ g: "Lessons", t: m.title, sub: `${m.minutes} min`, run: () => pfLearn.startLesson(id) });
  for (const [id, lab] of Object.entries(labCases))
    items.push({ g: "Guided experiments", t: lab.title, sub: "", key: lab.help, run: () => openLab(id) });
  for (const ex of EXAMPLES)
    items.push({ g: "Library", t: ex.title, sub: ex.group, run: () => loadExample(ex.id) });
  return items;
}

// rank: a word that starts with the query, then a substring, then a loose
// subsequence of the title; 0 = no match
function matchScore(q, title, extra = "") {
  const t = title.toLowerCase();
  const at = t.indexOf(q);
  if (at === 0) return 5;
  if (at > 0) return /\W/.test(t[at - 1]) ? 4 : 3;
  if (extra.toLowerCase().includes(q)) return 2;
  if (q.split(/\s+/).every((w) => (t + " " + extra.toLowerCase()).includes(w))) return 2;
  return q.length > 2 && fuzzyMatch(q, title) ? 1 : 0;
}

function openCommand() {
  const all = commandItems();
  const m = openModal(`<input type="text" placeholder="Search parts, circuits, lessons and actions" role="combobox"
      aria-expanded="true" autocomplete="off" spellcheck="false" aria-label="Search">
    <div class="cmd-list" role="listbox"></div>`, "cmd", "Search");
  const inp = m.el.querySelector("input"), list = m.el.querySelector(".cmd-list");
  let shown = [], on = 0;
  const mark = () => {
    list.querySelectorAll(".cmd-i").forEach((el, i) => {
      el.classList.toggle("on", i === on);
      el.setAttribute("aria-selected", i === on);
      if (i === on) el.scrollIntoView({ block: "nearest" });
    });
  };
  const fill = () => {
    const q = inp.value.trim().toLowerCase();
    const groups = new Map();
    if (!q) {
      for (const it of all) if (it.g === "Actions" || it.g === "In this circuit")
        (groups.get(it.g) || groups.set(it.g, []).get(it.g)).push({ it, s: 1 });
    } else {
      for (const it of all) {
        const s = matchScore(q, it.t, `${it.sub || ""} ${it.key || ""}`);
        if (s) (groups.get(it.g) || groups.set(it.g, []).get(it.g)).push({ it, s });
      }
    }
    // best group first, so Enter takes the best match overall
    const order = [...groups].map(([g, v]) => [g, v.sort((a, b) => b.s - a.s).slice(0, q ? 8 : 12)])
      .sort((a, b) => (q ? b[1][0].s - a[1][0].s : 0));
    shown = order.flatMap(([, v]) => v.map((x) => x.it));
    let k = 0;
    list.innerHTML = order.map(([g, v]) => `<div class="cmd-g">${g}</div>` + v.map(({ it }) =>
      `<div class="cmd-i" role="option" data-i="${k++}">${it.type ? partGlyph(it.type) : ""}
        <span class="t">${uiEsc(it.t)}</span><span class="sub">${uiEsc(it.sub || "")}</span></div>`).join("")).join("")
      || `<div class="empty">Nothing matches “${uiEsc(q)}”.</div>`;
    on = 0;
    mark();
  };
  const go = (i) => { const it = shown[i]; if (!it) return; m.close(); it.run(); };
  inp.addEventListener("input", fill);
  inp.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      on = (on + (e.key === "ArrowDown" ? 1 : -1) + shown.length) % (shown.length || 1);
      mark();
    } else if (e.key === "Enter") { e.preventDefault(); go(on); }
  });
  list.addEventListener("mousemove", (e) => {
    const el = e.target.closest(".cmd-i");
    if (el && +el.dataset.i !== on) { on = +el.dataset.i; mark(); }
  });
  list.addEventListener("click", (e) => {
    const el = e.target.closest(".cmd-i");
    if (el) go(+el.dataset.i);
  });
  fill();
  inp.focus();
}

// ---------------------------------------------------------------------------
// library: every example with its schematic drawn from the document, and links
// to the lessons built on it
// ---------------------------------------------------------------------------
const thumbCache = new Map();

function schematicSvg(raw) {
  const sch = normalizeSchematic(raw);
  const local = {};
  for (const [n, def] of Object.entries(sch.subcircuits || {}))
    if (!CAT[n]) local[n] = { sym: genericSymbol(n, subcircuitEntry(n, def)), entry: subcircuitEntry(n, def) };
  const symOf = (t) => local[t]?.sym || S[t];
  const domOf = (t, pin) => (local[t]?.entry || CAT[t])?.ports.find((p) => p.name === pin)?.domain || "electrical";
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, comps = "", wires = "";
  for (const inst of Object.values(sch.instances)) {
    const sym = symOf(inst.type);
    if (!sym) continue;
    for (const [px, py] of [[0, 0], [sym.w, sym.h]]) {
      const [x, y] = localToWorld(inst, sym, px, py);
      x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
    }
    comps += `<g class="comp" transform="${compTransform(inst, sym)}">${sym.draw()}</g>`;
  }
  if (!isFinite(x0)) return "";
  const at = (ep) => {
    const [id, pin] = ep.split(",");
    const inst = sch.instances[id], sym = inst && symOf(inst.type);
    return sym?.pins[pin] ? localToWorld(inst, sym, ...sym.pins[pin]) : null;
  };
  for (const w of sch.wires) {
    const a = at(w.from), b = at(w.to);
    if (!a || !b) continue;
    const [id, pin] = w.from.split(",");
    const dom = domOf(sch.instances[id].type, pin);
    wires += `<path class="wire ${dom}" d="${wirePath(...a, ...b, dom)}"/>`;
  }
  const pad = 24;
  // keep a two-part circuit from filling the card
  const w = Math.max(x1 - x0 + 2 * pad, 320), h = Math.max(y1 - y0 + 2 * pad, 150);
  return `<svg viewBox="${(x0 + x1 - w) / 2} ${(y0 + y1 - h) / 2} ${w} ${h}" aria-hidden="true">${wires}${comps}</svg>`;
}

async function fillThumb(el) {
  const id = el.dataset.ex;
  if (!thumbCache.has(id)) {
    try {
      const doc = await (await fetch("/api/examples/" + id)).json();
      thumbCache.set(id, schematicSvg(doc.schematic || doc));
    } catch { return; }
  }
  el.innerHTML = thumbCache.get(id);
}

// The Library tab of the left panel. Groups fold like the parts list; a search
// shows every match, and Enter opens the first.
let openGroups = new Set(["Links & receivers"]);
try { openGroups = new Set(JSON.parse(localStorage.getItem("photonflux_groups")) || openGroups); } catch {}
let thumbWatch = null;

function renderLibrary() {
  const list = $("library-items"), q = $("library-search").value.trim().toLowerCase();
  const hit = (text) => q.split(/\s+/).every((w) => text.toLowerCase().includes(w));
  const groups = new Map();
  const add = (g, html) => (groups.get(g) || groups.set(g, []).get(g)).push(html);
  for (const e of EXAMPLES) {
    if (!hit(`${e.title} ${e.description} ${e.group} ${e.id}`)) continue;
    // the description often repeats the title: only show what it adds
    const d = e.description && e.description !== e.title ? e.description : "";
    add(e.group || "More", `<div class="lib-item"><button class="lib-card" data-id="${uiEsc(e.id)}" title="${uiEsc(d)}">
      <span class="lib-thumb" data-ex="${uiEsc(e.id)}"></span>
      <span><b>${uiEsc(e.title)}</b><small>${/^\d+/.exec(e.id)?.[0] || ""}${d ? ` · ${uiEsc(d)}` : ""}</small></span></button>${
        pfLearn.lessonsFor(e.id).map((l) => `<button class="lib-lesson" data-lesson="${uiEsc(l)}">${
          icon("learn")}<span>Lesson: ${uiEsc(pfLearn.INDEX.lessons[l].title)}</span></button>`).join("")}</div>`);
  }
  list.innerHTML = [...groups].map(([g, rows]) => {
    const open = !!q || openGroups.has(g);
    return `<button class="pal-cat${open ? " open" : ""}" data-group="${uiEsc(g)}" aria-expanded="${open}">${
      icon("chevron")}${uiEsc(g)}<span class="n">${rows.length}</span></button>${open ? rows.join("") : ""}`;
  }).join("") || `<div class="empty">Nothing in the library matches “${uiEsc(q)}”.</div>`;
  // each schematic is fetched and drawn as it scrolls into view
  thumbWatch?.disconnect();
  thumbWatch = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) { thumbWatch.unobserve(e.target); fillThumb(e.target); }
  }), { root: list, rootMargin: "240px" });
  list.querySelectorAll(".lib-thumb").forEach((el) => thumbWatch.observe(el));
}

function showLibrary() {
  railShow("library");
  $("library-search").focus();
  $("library-search").select();
}

function initLibrary() {
  $("library-search").addEventListener("input", renderLibrary);
  $("library-search").addEventListener("keydown", (e) => {
    const box = e.target;
    if (e.key === "Escape") {
      e.preventDefault();
      if (box.value) { box.value = ""; renderLibrary(); } else box.blur();
    }
    if (e.key !== "Enter") return;
    e.preventDefault();
    box.blur();        // so the canvas shortcuts work on what opens
    $("library-items").querySelector(".lib-card")?.click();
  });
  $("library-items").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const { group, lesson, id } = b.dataset;
    if (lesson) pfLearn.startLesson(lesson);
    else if (id) loadExample(id);
    else if (!$("library-search").value.trim()) {
      if (!openGroups.delete(group)) openGroups.add(group);
      try { localStorage.setItem("photonflux_groups", JSON.stringify([...openGroups])); } catch {}
      const top = $("library-items").scrollTop;
      renderLibrary();
      $("library-items").scrollTop = top;
    }
  });
}

// ---------------------------------------------------------------------------
// frame: side panels and the right column's two views
// ---------------------------------------------------------------------------
// what each side shows is remembered; a narrow window starts with both closed
function syncPanes() {
  $("btn-pane-left").classList.toggle("on", !document.body.classList.contains("no-left"));
  $("btn-pane-right").classList.toggle("on", !document.body.classList.contains("no-right"));
  $("btn-results-toggle").classList.toggle("on", !$("results").classList.contains("collapsed"));
}
function setPane(side, open) {
  document.body.classList.toggle(`no-${side}`, !open);
  try { localStorage.setItem(`photonflux_pane_${side}`, open ? "1" : "0"); } catch {}
  syncPanes();
}

// "setup" = what to simulate, "inspect" = the circuit or the selected part.
// Selecting a part opens "inspect"; clearing the selection goes back to
// whichever view the user picked themselves.
let rightHome = "setup";
function setRightView(view, chosen = false) {
  if (chosen) rightHome = view;
  $("rightcol").dataset.view = view;
  document.querySelectorAll("#right-tabs button").forEach((b) => {
    b.classList.toggle("on", b.dataset.view === view);
    b.setAttribute("aria-selected", b.dataset.view === view);
  });
}

function initShell() {
  const narrow = innerWidth < 900;
  for (const side of ["left", "right"]) {
    let v = null;
    try { v = localStorage.getItem(`photonflux_pane_${side}`); } catch {}
    document.body.classList.toggle(`no-${side}`, narrow || v === "0");
    $(`btn-pane-${side}`).addEventListener("click", () =>
      setPane(side, document.body.classList.contains(`no-${side}`)));
  }
  if (!isMac) document.querySelectorAll("kbd").forEach((k) => { k.textContent = keyText(k.textContent); });
  $("btn-menu").addEventListener("click", openMainMenu);
  $("btn-command").addEventListener("click", openCommand);
  initLibrary();
  $("right-tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) setRightView(b.dataset.view, true);
  });
  $("canvas-empty").addEventListener("click", (e) => {
    const a = e.target.closest("button")?.dataset.act;
    if (a === "library") showLibrary();
    if (a === "learn") railShow("learn");
    if (a === "parts") { railShow("parts"); $("palette-search").focus(); }
  });
  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && !e.shiftKey && e.key.toLowerCase() === "k"
        && !document.querySelector("dialog[open]")) {
      e.preventDefault();
      openCommand();
    }
  });
  setRightView("setup");
  syncPanes();
}
