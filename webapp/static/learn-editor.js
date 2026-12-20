// Lesson editor: build a lesson in the app, no JSON by hand.
//
// The author sets the circuit up on the canvas and *captures* it: "capture my
// changes" records every parameter that differs from the lesson's starting
// testbench, "capture analysis" records the Analysis panel. Parts are
// spotlit by clicking them on the canvas. Knobs, buttons, quizzes and
// challenges are forms with dropdowns filled from the circuit. Drafts autosave
// in the browser; "Save to project" writes webapp/static/tutorials/<id>.json
// (developer checkouts only), "Download" gives the JSON file anywhere.
//
// Builds on learn.js (window.pfLearn) and app.js's globals.
(() => {
"use strict";

const DRAFTS_KEY = "photonflux.lessons.drafts.v1";
const L = () => window.pfLearn;
const el = (id) => document.getElementById(id);
const esc = (s) => escapeHtml(s == null ? "" : String(s));

let drafts = {};
try { drafts = JSON.parse(localStorage.getItem(DRAFTS_KEY) || "{}") || {}; } catch {}
const saveDrafts = () => {
  try { localStorage.setItem(DRAFTS_KEY, JSON.stringify(drafts)); }
  catch { setHint("Browser storage is full: download the lesson to keep it.", true); }
};

// ed: { lesson, meta, sel, tab, base, pick, open: {section: bool}, creating }
let ed = null;
let creating = false;

const slugify = (t) => String(t || "").toLowerCase().normalize("NFKD")
  .replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60).replace(/^index$/, "index-lesson") || "lesson";
const blankSlide = (title = "New slide") => ({ title, body: "" });
const cur = () => ed.lesson.slides[ed.sel];

// ---------------------------------------------------------------------------
// opening / closing
// ---------------------------------------------------------------------------
async function newLesson(title, source) {
  const doc = { id: slugify(title), title, slides: [
    { title: "Welcome", body: "What this lesson is about, and what the circuit on the canvas does." }] };
  if (source === "__canvas__") {
    doc.document = { title: tabs[activeTab]?.title || title,
      schematic: JSON.parse(JSON.stringify(state)), analysis: collectAnalysis() };
  } else doc.example = source;
  let id = doc.id, n = 2;
  while (drafts[id] || L().INDEX.lessons?.[id]) id = `${doc.id}-${n++}`;
  doc.id = id;
  await openEditor(doc, { track: "My lessons", level: "intro", minutes: 10, summary: "" });
}

async function openEditor(doc, meta, { load = true } = {}) {
  if (load) {
    try { await L().openTestbench(doc); }
    catch (e) { setHint(`could not open the testbench: ${e}`, true); return; }
  }
  const base = doc.example
    ? await (await fetch("/api/examples/" + encodeURIComponent(doc.example))).json()
    : doc.document;
  ed = { lesson: doc, meta, sel: 0, tab: tabs[activeTab], base: base.schematic || base,
         pick: false, open: { text: true } };
  if (ed.tab && load) { ed.tab.title = `✎ ${doc.title}`; renderTabStrip(); }
  persist();
  L().railShow("learn");
  L().renderLearn();
  render();
}

function closeEditor() {
  ed = null;
  document.body.classList.remove("lesson-wide");
  L().renderLearn();
  render();
}

let persistTimer = null;
function persist() {
  if (!ed) return;
  clearTimeout(persistTimer);
  persistTimer = setTimeout(() => {
    if (!ed) return;
    drafts[ed.lesson.id] = { lesson: ed.lesson, meta: ed.meta, updated: Date.now() };
    saveDrafts();
    const s = el("learn").querySelector(".le-saved");
    if (s) s.textContent = "draft saved";
  }, 300);
  const s = el("learn").querySelector(".le-saved");
  if (s) s.textContent = "…";
}

const onTab = () => !!ed && tabs[activeTab] === ed.tab;
function toTab() {
  const i = tabs.indexOf(ed.tab);
  if (i < 0) { setHint("The lesson's tab was closed: reopen the lesson from Learn.", true); return false; }
  if (i !== activeTab) activateTab(i);
  return true;
}

// ---------------------------------------------------------------------------
// capturing the circuit
// ---------------------------------------------------------------------------
function defaultOf(type, p) {
  const d = (CAT[type]?.params || []).find((q) => q.name === p);
  return d ? d.default : undefined;
}
const same = (a, b) => a === b || (a !== "" && b !== "" && a != null && b != null &&
  !isNaN(+a) && !isNaN(+b) && Math.abs(+a - +b) <= 1e-12 * Math.max(1, Math.abs(+a)));

// every INST.param whose value differs from the lesson's starting testbench
function diffFromBase() {
  const out = {};
  for (const [id, inst] of Object.entries(state.instances)) {
    const b = ed.base.instances?.[id];
    if (!b) continue;                                   // parts added since: not settable
    const keys = new Set([...Object.keys(inst.settings || {}), ...Object.keys(b.settings || {})]);
    for (const p of keys) {
      const now = inst.settings?.[p] ?? defaultOf(inst.type, p);
      const was = b.settings?.[p] ?? defaultOf(b.type, p);
      if (!same(now, was) && now !== undefined) out[`${id}.${p}`] = now;
    }
  }
  return out;
}

const numericParams = (type) => (CAT[type]?.params || [])
  .filter((p) => typeof p.default === "number");
const fmtV = (v) => typeof v === "number" ? +v.toPrecision(4) : v;

// ---------------------------------------------------------------------------
// rendering
// ---------------------------------------------------------------------------
function renderEditor(pane) {
  const sl = cur();
  const n = ed.lesson.slides.length;
  const isOpen = (k) => !!ed.open[k];
  const sec = (k, title, count, body) => `<details class="le-sec" data-sec="${k}" ${isOpen(k) ? "open" : ""}>
    <summary>${title}${count ? `<span class="le-count">${count}</span>` : ""}</summary>
    <div class="le-sec-b">${body}</div></details>`;
  const tracks = [...new Set((L().INDEX.tracks || []).map((t) => t.title).concat(ed.meta.track || []))];

  pane.innerHTML = `
  <div class="ls-top le-top">
    <button type="button" class="ls-back" data-do="close" title="Close the editor (your draft is kept)">&#8249; Done</button>
    <span class="le-saved">draft saved</span>
    <button type="button" class="le-btn" data-do="preview" title="Play the lesson from this slide">&#9654; Preview</button>
    <div class="le-save-wrap">
      <button type="button" class="le-btn le-primary" data-do="save-menu">Save &#9662;</button>
      <div class="le-menu" hidden>
        <button type="button" data-do="save-project" ${L().canSave ? "" : "disabled"}
          title="${L().canSave ? "Write webapp/static/tutorials/" + esc(ed.lesson.id) + ".json, ready to commit" : "Only a developer checkout can save into the project"}">
          Save to project</button>
        <button type="button" data-do="download">Download .json</button>
        <button type="button" data-do="delete-draft" class="le-danger">Discard draft</button>
      </div>
    </div>
  </div>
  <div class="le-scroll">
    ${sec("meta", "Lesson details", "", `
      <label class="le-f"><span>Title</span><input data-m="title" value="${esc(ed.lesson.title)}"></label>
      <label class="le-f"><span>Summary</span><textarea data-m="summary" rows="2"
        placeholder="One or two sentences for the lesson card">${esc(ed.meta.summary)}</textarea></label>
      <div class="le-row3">
        <label class="le-f"><span>Track</span><input data-m="track" list="le-tracks" value="${esc(ed.meta.track)}"></label>
        <label class="le-f"><span>Level</span><select data-m="level">${["intro", "core", "advanced"].map((v) =>
          `<option ${ed.meta.level === v ? "selected" : ""}>${v}</option>`).join("")}</select></label>
        <label class="le-f"><span>Minutes</span><input data-m="minutes" type="number" min="1" value="${esc(ed.meta.minutes)}"></label>
      </div>
      <datalist id="le-tracks">${tracks.map((t) => `<option value="${esc(t)}">`).join("")}</datalist>
      <div class="le-hint">Testbench: <b>${esc(ed.lesson.example || "circuit saved in the lesson")}</b> &middot; file
        <code>${esc(ed.lesson.id)}.json</code></div>`)}

    <div class="le-strip">
      ${ed.lesson.slides.map((s, i) => `<button type="button" class="le-chip${i === ed.sel ? " on" : ""}"
        data-sel="${i}" title="${esc(s.title)}">${i + 1}${s.check ? "<i>&#9733;</i>" : s.quiz ? "<i>?</i>" : ""}</button>`).join("")}
      <button type="button" class="le-chip le-add" data-do="add" title="Add a slide after this one">+</button>
    </div>
    <div class="le-slidebar">
      <span>Slide ${ed.sel + 1} of ${n}</span>
      <button type="button" data-do="up" ${ed.sel === 0 ? "disabled" : ""} title="Move earlier">&#8593;</button>
      <button type="button" data-do="down" ${ed.sel === n - 1 ? "disabled" : ""} title="Move later">&#8595;</button>
      <button type="button" data-do="dup" title="Duplicate">&#10697;</button>
      <button type="button" data-do="del" ${n === 1 ? "disabled" : ""} title="Delete this slide">&#128465;</button>
    </div>

    ${sec("text", "Text", "", `
      <input class="le-title" data-s="title" value="${esc(sl.title)}" placeholder="Slide title">
      <div class="le-tools">
        <button type="button" data-wrap="**|**" title="Bold"><b>B</b></button>
        <button type="button" data-wrap="*|*" title="Italic"><i>I</i></button>
        <button type="button" data-wrap="\`|\`" title="Code / part name">&lt;/&gt;</button>
        <button type="button" data-wrap="$|$" title="Inline math (LaTeX)">x&sup2;</button>
        <button type="button" data-wrap="\n$$\n|\n$$\n" title="Equation on its own line">&sum;</button>
        <button type="button" data-wrap="\n- |" title="Bullet">&bull;</button>
        <button type="button" data-wrap="\n> |" title="Callout box">&#10077;</button>
        <button type="button" data-wrap="\n### |" title="Subheading">H</button>
      </div>
      <textarea class="le-body" data-s="body" rows="9" placeholder="Write like an email. Blank line = new paragraph. Select text and press a button above to format it.">${esc(sl.body)}</textarea>
      <div class="le-figure">${sl.figure ? `<div class="le-figprev">${sl.figure}</div>
        <button type="button" data-do="fig-del">Remove picture</button>` : ""}
        <label class="le-btn le-file">${sl.figure ? "Replace picture" : "+ Picture"}
          <input type="file" accept="image/*" data-do="fig" hidden></label>
        <span class="le-hint">or paste an image into the text box</span></div>`)}

    ${sec("spot", "Spotlight parts", Object.keys(L().normFocus(sl.focus)).length, `
      <button type="button" class="le-btn le-pick${ed.pick ? " on" : ""}" data-do="pick">
        ${ed.pick ? "&#9679; Click parts on the canvas&hellip; (done)" : "&#127919; Pick parts on the canvas"}</button>
      ${Object.entries(L().normFocus(sl.focus)).map(([id, t]) => `
        <div class="le-line"><b class="le-id">${esc(id)}</b>
          <input data-focus="${esc(id)}" value="${esc(t)}" placeholder="callout label (optional)">
          <button type="button" class="le-x" data-unfocus="${esc(id)}" title="Remove">&times;</button></div>`).join("")
        || `<div class="le-hint">Spotlit parts stay bright with a label; the rest of the circuit dims.</div>`}`)}

    ${sec("enter", "When this slide opens", Object.keys(sl.enter?.set || {}).length + (sl.enter?.analysis ? 1 : 0) + (sl.enter?.run ? 1 : 0), `
      <div class="le-hint">Set the circuit up the way this slide needs, then capture it.</div>
      <div class="le-btns">
        <button type="button" class="le-btn" data-do="cap-set" title="Record every parameter you changed from the starting testbench">Capture my circuit changes</button>
        <button type="button" class="le-btn" data-do="cap-an" title="Record the Analysis panel as it is now">Capture analysis settings</button>
      </div>
      ${chips(sl.enter?.set, "enter")}
      ${sl.enter?.analysis ? `<div class="le-line"><span class="le-chipv">analysis: ${esc(anSummary(sl.enter.analysis))}</span>
        <button type="button" class="le-x" data-do="an-del" title="Remove">&times;</button></div>` : ""}
      <label class="le-cb"><input type="checkbox" data-enter="run" ${sl.enter?.run ? "checked" : ""}> Run the simulation</label>
      <label class="le-f le-inline"><span>Show results tab</span>${tabSelect(sl.enter?.tab, 'data-enter="tab"')}</label>`)}

    ${sec("knobs", "Knobs (sliders)", (sl.knobs || []).length, `
      ${(sl.knobs || []).map((k, i) => knobForm(k, i)).join("")}
      <button type="button" class="le-btn" data-do="knob-add">+ Add a knob${selection?.kind === "inst" ? ` for ${esc(selection.id)}` : ""}</button>
      <div class="le-hint">Students drag it; releasing re-runs the simulation.</div>`)}

    ${sec("acts", "Buttons", (sl.actions || []).length, `
      ${(sl.actions || []).map((a, i) => `
        <div class="le-card">
          <div class="le-line"><input data-act="${i}" data-k="label" value="${esc(a.label)}" placeholder="Button label">
            <button type="button" class="le-x" data-act-del="${i}" title="Remove">&times;</button></div>
          ${chips(a.set, "act" + i)}
          <div class="le-line le-small">
            <label class="le-cb"><input type="checkbox" data-act="${i}" data-k="run" ${a.run ? "checked" : ""}> runs</label>
            <label class="le-cb"><input type="checkbox" data-act="${i}" data-k="reset" ${a.reset ? "checked" : ""}> resets circuit first</label>
            ${tabSelect(a.tab, `data-act="${i}" data-k="tab"`)}
            <button type="button" class="le-link" data-act-cap="${i}">re-capture changes</button></div>
        </div>`).join("")}
      <div class="le-btns">
        <button type="button" class="le-btn" data-do="act-add">+ Button from my circuit changes</button>
        <button type="button" class="le-btn" data-do="act-run">+ Run button</button>
      </div>`)}

    ${sec("quiz", "Question", sl.quiz ? 1 : 0, sl.quiz ? quizForm(sl.quiz) : `
      <button type="button" class="le-btn" data-do="quiz-add">+ Add a multiple-choice question</button>
      <div class="le-hint">"Predict before you run" questions work well before a Run button.</div>`)}

    ${sec("check", "Challenge", sl.check ? 1 : 0, sl.check ? checkForm(sl.check) : `
      <button type="button" class="le-btn" data-do="check-add">+ Add a challenge</button>
      <div class="le-hint">Graded automatically against the student's next run, from a probe on the canvas.</div>`)}

    ${sec("plot", "Theory plot", sl.plot ? 1 : 0, sl.plot ? plotForm(sl.plot) : `
      <button type="button" class="le-btn" data-do="plot-add">+ Add a formula plot</button>
      <div class="le-hint">Draw the textbook curve, with a dot that follows a part's value as students turn a knob.</div>`)}

    ${sec("aside", "Footnote", sl.aside ? 1 : 0, `
      <textarea data-s="aside" rows="2" placeholder="Small print under the slide (optional)">${esc(sl.aside)}</textarea>`)}
  </div>`;
  renderMath(pane.querySelector(".le-figprev"));
  wire(pane);
}

function chips(set, owner) {
  const e = Object.entries(set || {});
  if (!e.length) return "";
  return `<div class="le-chips">${e.map(([k, v]) => `<span class="le-chipv">${esc(k)} = ${esc(fmtV(v))}
    <button type="button" data-unset="${esc(owner)}|${esc(k)}" title="Remove">&times;</button></span>`).join("")}</div>`;
}
function anSummary(a) {
  const m = a.mode === "dcsweep" ? `sweep ${a.instance}.${a.param} ${a.start}→${a.stop}` : a.mode;
  return m + (a.t_stop ? `, ${fmtNum(a.t_stop)}s` : "") + (a.step_values ? `, stepping ${a.step_instance}.${a.step_param}` : "") +
    (a.run_config?.sweep ? ", with sweep" : "");
}
const TABS = [["", "— keep —"], ["plots", "Waveforms"], ["eye", "Eye"], ["link", "Link"], ["op", "Operating point"]];
const tabSelect = (v, attrs) => `<select ${attrs}>${TABS.map(([k, t]) =>
  `<option value="${k}" ${(v || "") === k ? "selected" : ""}>${t}</option>`).join("")}</select>`;

function partOptions(selected) {
  return Object.entries(state.instances).filter(([, i]) => numericParams(i.type).length)
    .map(([id, i]) => `<option value="${esc(id)}" ${id === selected ? "selected" : ""}>${esc(id)} · ${esc(CAT[i.type]?.label || i.type)}</option>`).join("");
}
function knobForm(k, i) {
  const [id, p] = k.param.split(".");
  const type = state.instances[id]?.type;
  return `<div class="le-card">
    <div class="le-line">
      <select data-knob="${i}" data-k="part">${partOptions(id)}</select>
      <select data-knob="${i}" data-k="p">${numericParams(type).map((q) =>
        `<option value="${esc(q.name)}" ${q.name === p ? "selected" : ""}>${esc(q.label || q.name)}</option>`).join("")}</select>
      <button type="button" class="le-x" data-knob-del="${i}" title="Remove">&times;</button></div>
    <div class="le-line le-small">
      <input data-knob="${i}" data-k="label" value="${esc(k.label)}" placeholder="label">
      <label>from <input data-knob="${i}" data-k="min" value="${esc(k.min)}" size="5"></label>
      <label>to <input data-knob="${i}" data-k="max" value="${esc(k.max)}" size="5"></label>
      <label>step <input data-knob="${i}" data-k="step" value="${esc(k.step)}" size="4"></label>
      ${k.unit ? `<span class="le-unit">${esc(k.unit)}${k.scale && k.scale !== 1 ? ` (×${k.scale})` : ""}</span>` : ""}
    </div>
    <label class="le-cb le-small"><input type="checkbox" data-knob="${i}" data-k="run" ${k.run !== false ? "checked" : ""}> re-run when released</label>
  </div>`;
}
function quizForm(q) {
  return `
    <div class="le-line"><select data-q="kind">${["Predict", "Check", "Think", "Calculate"].map((k) =>
      `<option ${(q.kind || "Predict") === k ? "selected" : ""}>${k}</option>`).join("")}</select>
      <button type="button" class="le-x" data-do="quiz-del" title="Remove the question">&times;</button></div>
    <textarea data-q="q" rows="2" placeholder="The question">${esc(q.q)}</textarea>
    <div class="le-hint">Answers (tick the right one):</div>
    ${q.options.map((o, i) => `<div class="le-line">
      <input type="radio" name="le-ans" data-ans="${i}" ${q.answer === i ? "checked" : ""} title="This is the right answer">
      <input data-opt="${i}" value="${esc(o)}" placeholder="Answer ${i + 1}">
      <button type="button" class="le-x" data-opt-del="${i}" ${q.options.length <= 2 ? "disabled" : ""}>&times;</button></div>`).join("")}
    <button type="button" class="le-link" data-do="opt-add">+ answer</button>
    <textarea data-q="explain" rows="2" placeholder="Explanation shown after answering">${esc(q.explain)}</textarea>`;
}
function checkForm(c) {
  const probes = state.probes.map((p) => p.name);
  if (c.probe && !probes.includes(c.probe)) probes.push(c.probe);
  const S = L().STAT_LABEL;
  return `
    <div class="le-line"><textarea data-c="text" rows="2" placeholder="What should the student achieve?">${esc(c.text)}</textarea>
      <button type="button" class="le-x" data-do="check-del" title="Remove the challenge">&times;</button></div>
    <div class="le-line le-small">
      <select data-c="stat">${Object.entries(S).map(([k, t]) => `<option value="${k}" ${c.stat === k ? "selected" : ""}>${t}</option>`).join("")}</select>
      of <select data-c="probe">${probes.map((p) => `<option ${c.probe === p ? "selected" : ""}>${esc(p)}</option>`).join("")}</select>
      ${c.stat === "xcross" ? `at level <input data-c="level" value="${esc(c.level ?? "")}" size="5">` : ""}
    </div>
    <div class="le-line le-small">
      must be <select data-c="op">${[[">=", "at least"], ["<=", "at most"], ["within", "within"]].map(([k, t]) =>
        `<option value="${k}" ${c.op === k ? "selected" : ""}>${t}</option>`).join("")}</select>
      <input data-c="value" value="${esc(c.value)}" size="6">
      ${c.op === "within" ? `± <input data-c="tol" value="${esc(c.tol ?? "")}" size="5">` : ""}
      <input data-c="unit" value="${esc(c.unit || "")}" size="4" placeholder="unit">
    </div>
    <div class="le-line le-small">
      <button type="button" class="le-link" data-do="check-last">use the value from the last run</button>
      <label>ignore first <input data-c="skip" value="${esc(Math.round((c.skip || 0) * 100))}" size="3">% of the record</label>
    </div>
    <div class="le-hint le-goal">${esc(L().describeCheck(c))}</div>
    <textarea data-c="hint" rows="2" placeholder="Hint shown when the target is missed">${esc(c.hint || "")}</textarea>
    <textarea data-c="success" rows="2" placeholder="Shown on success">${esc(c.success || "")}</textarea>`;
}
function plotForm(P) {
  return `
    <div class="le-line"><input data-p="expr" value="${esc(P.expr)}" placeholder="formula in x, e.g. 0.5+0.5*cos(PI*x/MZM1.vpi)">
      <button type="button" class="le-x" data-do="plot-del" title="Remove the plot">&times;</button></div>
    <div class="le-line le-small">
      <label>x from <input data-p="x0" value="${esc(P.x[0])}" size="5"></label>
      <label>to <input data-p="x1" value="${esc(P.x[1])}" size="5"></label>
      <label>dot at <input data-p="marker" value="${esc(P.marker || "")}" size="12" placeholder="CPL.coupling"></label>
    </div>
    <div class="le-line le-small">
      <input data-p="xlabel" value="${esc(P.xlabel || "")}" placeholder="x label">
      <input data-p="ylabel" value="${esc(P.ylabel || "")}" placeholder="y label">
      <label>line at y <input data-p="hline" value="${esc(P.hline ?? "")}" size="4"></label>
    </div>
    <div class="le-hint">Use <code>x</code>, any part value like <code>WG.loss_dB_cm</code>, and
      <code>sqrt cos exp log10 pow PI</code>&hellip; The plot previews live in Preview.</div>`;
}

// ---------------------------------------------------------------------------
// events
// ---------------------------------------------------------------------------
function rerender() { renderEditor(el("learn")); }
const numOr = (v, d) => { const x = parseSI(String(v)); return Number.isFinite(x) ? x : d; };
// a value field of a set: numbers stay numbers, everything else stays text
const asVal = (v) => { const x = parseSI(String(v)); return Number.isFinite(x) && String(v).trim() !== "" ? x : v; };

function wire(pane) {
  pane.querySelectorAll("details.le-sec").forEach((d) =>
    d.addEventListener("toggle", () => { ed.open[d.dataset.sec] = d.open; }));
  pane.querySelectorAll("[data-sel]").forEach((b) => b.addEventListener("click", () => {
    ed.sel = +b.dataset.sel; ed.pick = false; rerender(); render(); }));

  // lesson details
  pane.querySelectorAll("[data-m]").forEach((inp) => inp.addEventListener("input", () => {
    const k = inp.dataset.m;
    if (k === "title") ed.lesson.title = inp.value;
    else ed.meta[k] = k === "minutes" ? +inp.value : inp.value;
    persist();
  }));
  // slide text fields
  pane.querySelectorAll("[data-s]").forEach((inp) => inp.addEventListener("input", () => {
    const k = inp.dataset.s;
    if (inp.value) cur()[k] = inp.value; else if (k !== "title") delete cur()[k];
    if (k === "title") { const c = pane.querySelector(`.le-chip.on`); if (c) c.title = inp.value; }
    persist();
  }));
  const body = pane.querySelector(".le-body");
  pane.querySelectorAll("[data-wrap]").forEach((b) => b.addEventListener("click", () => {
    const [pre, post] = b.dataset.wrap.split("|");
    const { selectionStart: a, selectionEnd: z, value } = body;
    body.value = value.slice(0, a) + pre + value.slice(a, z) + post + value.slice(z);
    body.focus();
    body.selectionStart = a + pre.length; body.selectionEnd = z + pre.length;
    body.dispatchEvent(new Event("input"));
  }));
  body.addEventListener("paste", (e) => {
    const f = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"))?.getAsFile();
    if (f) { e.preventDefault(); addPicture(f); }
  });
  pane.querySelector('[data-do="fig"]')?.addEventListener("change", (e) => {
    if (e.target.files[0]) addPicture(e.target.files[0]);
  });

  // spotlight callouts
  pane.querySelectorAll("[data-focus]").forEach((inp) => inp.addEventListener("input", () => {
    cur().focus = { ...L().normFocus(cur().focus), [inp.dataset.focus]: inp.value };
    persist(); render();
  }));
  pane.querySelectorAll("[data-unfocus]").forEach((b) => b.addEventListener("click", () => {
    const f = L().normFocus(cur().focus); delete f[b.dataset.unfocus];
    if (Object.keys(f).length) cur().focus = f; else delete cur().focus;
    persist(); rerender(); render();
  }));

  // entry
  pane.querySelectorAll("[data-enter]").forEach((inp) => inp.addEventListener("change", () => {
    const en = cur().enter = cur().enter || {};
    const k = inp.dataset.enter;
    if (k === "run") { if (inp.checked) en.run = true; else delete en.run; }
    if (k === "tab") { if (inp.value) en.tab = inp.value; else delete en.tab; }
    tidy(); persist();
  }));
  pane.querySelectorAll("[data-unset]").forEach((b) => b.addEventListener("click", () => {
    const [owner, key] = b.dataset.unset.split("|");
    const set = owner === "enter" ? cur().enter?.set : cur().actions?.[+owner.slice(3)]?.set;
    if (set) delete set[key];
    tidy(); persist(); rerender();
  }));

  // knobs
  pane.querySelectorAll("[data-knob]").forEach((inp) => {
    const ev = inp.tagName === "SELECT" || inp.type === "checkbox" ? "change" : "input";
    inp.addEventListener(ev, () => {
      const k = cur().knobs[+inp.dataset.knob];
      const f = inp.dataset.k;
      if (f === "part" || f === "p") {
        const [id0, p0] = k.param.split(".");
        const id = f === "part" ? inp.value : id0;
        const ps = numericParams(state.instances[id]?.type);
        const p = f === "p" ? inp.value : (ps.find((q) => q.name === p0) || ps[0])?.name;
        Object.assign(k, knobDefaults(id, p));
        persist(); rerender(); return;
      }
      if (f === "run") { if (inp.checked) delete k.run; else k.run = false; }
      else if (f === "label") k.label = inp.value;
      else k[f] = numOr(inp.value, k[f]);
      persist();
    });
  });
  pane.querySelectorAll("[data-knob-del]").forEach((b) => b.addEventListener("click", () => {
    cur().knobs.splice(+b.dataset.knobDel, 1); tidy(); persist(); rerender(); }));

  // buttons
  pane.querySelectorAll("[data-act]").forEach((inp) => {
    const ev = inp.tagName === "SELECT" || inp.type === "checkbox" ? "change" : "input";
    inp.addEventListener(ev, () => {
      const a = cur().actions[+inp.dataset.act], f = inp.dataset.k;
      if (f === "label") a.label = inp.value;
      else if (f === "tab") { if (inp.value) a.tab = inp.value; else delete a.tab; }
      else if (inp.checked) a[f] = true; else delete a[f];
      persist();
    });
  });
  pane.querySelectorAll("[data-act-del]").forEach((b) => b.addEventListener("click", () => {
    cur().actions.splice(+b.dataset.actDel, 1); tidy(); persist(); rerender(); }));
  pane.querySelectorAll("[data-act-cap]").forEach((b) => b.addEventListener("click", () => {
    const a = cur().actions[+b.dataset.actCap];
    const d = diffFromBase();
    if (Object.keys(d).length) a.set = d; else delete a.set;
    persist(); rerender();
  }));

  // quiz
  pane.querySelectorAll("[data-q]").forEach((inp) => inp.addEventListener(
    inp.tagName === "SELECT" ? "change" : "input", () => { cur().quiz[inp.dataset.q] = inp.value; persist(); }));
  pane.querySelectorAll("[data-opt]").forEach((inp) => inp.addEventListener("input", () => {
    cur().quiz.options[+inp.dataset.opt] = inp.value; persist(); }));
  pane.querySelectorAll("[data-ans]").forEach((r) => r.addEventListener("change", () => {
    cur().quiz.answer = +r.dataset.ans; persist(); }));
  pane.querySelectorAll("[data-opt-del]").forEach((b) => b.addEventListener("click", () => {
    const q = cur().quiz, i = +b.dataset.optDel;
    q.options.splice(i, 1);
    if (q.answer >= q.options.length || q.answer === i) q.answer = 0;
    else if (q.answer > i) q.answer--;
    persist(); rerender();
  }));

  // challenge
  pane.querySelectorAll("[data-c]").forEach((inp) => {
    const ev = inp.tagName === "SELECT" ? "change" : "input";
    inp.addEventListener(ev, () => {
      const c = cur().check, f = inp.dataset.c;
      if (["value", "tol", "level"].includes(f)) c[f] = numOr(inp.value, c[f]);
      else if (f === "skip") c.skip = Math.max(0, Math.min(0.9, numOr(inp.value, 0) / 100)) || undefined;
      else c[f] = inp.value;
      if (f === "skip" && !c.skip) delete c.skip;
      if (f === "stat" && c.stat === "xcross" && c.level == null) c.level = 0;
      if (f === "op" && c.op === "within" && c.tol == null) c.tol = Math.abs(+c.value || 1) * 0.05;
      persist();
      if (ev === "change") rerender();
      else { const g = el("learn").querySelector(".le-goal"); if (g) g.textContent = L().describeCheck(c); }
    });
  });

  // theory plot
  pane.querySelectorAll("[data-p]").forEach((inp) => inp.addEventListener("input", () => {
    const P = cur().plot, f = inp.dataset.p;
    if (f === "x0") P.x[0] = numOr(inp.value, P.x[0]);
    else if (f === "x1") P.x[1] = numOr(inp.value, P.x[1]);
    else if (f === "hline") { if (inp.value.trim() === "") delete P.hline; else P.hline = numOr(inp.value, P.hline); }
    else if (inp.value) P[f] = inp.value; else delete P[f];
    persist();
  }));

  pane.querySelectorAll("[data-do]").forEach((b) => {
    if (b.tagName === "INPUT") return;
    b.addEventListener("click", (e) => act(b.dataset.do, e));
  });
}

function knobDefaults(id, p) {
  const inst = state.instances[id];
  const d = (CAT[inst?.type]?.params || []).find((q) => q.name === p) || {};
  let v = +(inst?.settings?.[p] ?? d.default);
  if (!Number.isFinite(v)) v = 0;
  // engineering scale for tiny SI values (W = 2e-5 m -> 20 µm on the slider)
  let scale = 1, unit = d.unit || "";
  const PREF = [[1e-15, "f"], [1e-12, "p"], [1e-9, "n"], [1e-6, "µ"], [1e-3, "m"]];
  if (v !== 0 && Math.abs(v) < 0.1 && unit && !/^dB/.test(unit)) {
    const hit = PREF.find(([f]) => Math.abs(v) / f < 1000);
    if (hit) { scale = hit[0]; unit = hit[1] + unit; }
  }
  const sv = v / scale;
  let min = d.min ?? (sv > 0 ? sv / 4 : sv < 0 ? sv * 4 : 0);
  let max = d.max ?? (sv > 0 ? sv * 4 : sv < 0 ? sv / 4 : 1);
  if (d.min != null) min = d.min / scale;
  if (d.max != null) max = d.max / scale;
  const nice = (x) => +x.toPrecision(2);
  min = nice(min); max = nice(max);
  return { param: `${id}.${p}`, label: d.label || p, min, max,
           step: +((max - min) / 100).toPrecision(2), unit,
           ...(scale !== 1 ? { scale } : {}) };
}

// drop empty containers so the saved JSON stays tidy
function tidy() {
  const sl = cur();
  if (sl.enter) {
    if (sl.enter.set && !Object.keys(sl.enter.set).length) delete sl.enter.set;
    if (!Object.keys(sl.enter).length) delete sl.enter;
  }
  for (const k of ["knobs", "actions"]) if (sl[k] && !sl[k].length) delete sl[k];
}

async function act(what, e) {
  const sl = cur();
  const S = ed.lesson.slides;
  switch (what) {
    case "close": closeEditor(); return;
    case "preview": {
      if (!toTab()) return;
      // the slides' set/reset ops run on this tab: put the author's circuit
      // back afterwards, so preview never leaks into the next capture
      const snap = JSON.stringify(state);
      L().playLesson(JSON.parse(JSON.stringify(ed.lesson)), ed.meta, {
        noLoad: true, preview: true, startAt: ed.sel, backLabel: "Editor",
        onExit: () => {
          if (ed && onTab() && JSON.stringify(state) !== snap) {
            state = JSON.parse(snap); resolveSheet(); autosave(); render(); renderInspector();
          }
          if (ed) L().renderLearn();
        } });
      return;
    }
    case "save-menu": {
      const m = el("learn").querySelector(".le-menu");
      m.hidden = !m.hidden;
      if (!m.hidden) setTimeout(() => document.addEventListener("click", function off(ev) {
        if (!ev.target.closest(".le-save-wrap")) { m.hidden = true; document.removeEventListener("click", off); }
      }), 0);
      return;
    }
    case "save-project": return saveProject();
    case "download":
      download(`${ed.lesson.id}.json`, JSON.stringify(ed.lesson, null, 1), "application/json");
      return;
    case "delete-draft":
      if (!confirm(`Discard the draft of "${ed.lesson.title}"? Anything saved to the project stays.`)) return;
      delete drafts[ed.lesson.id]; saveDrafts(); closeEditor(); return;
    case "add": S.splice(ed.sel + 1, 0, blankSlide()); ed.sel++; break;
    case "dup": S.splice(ed.sel + 1, 0, JSON.parse(JSON.stringify(sl))); ed.sel++; break;
    case "del":
      if (!confirm(`Delete slide ${ed.sel + 1}, "${sl.title}"?`)) return;
      S.splice(ed.sel, 1); ed.sel = Math.min(ed.sel, S.length - 1); break;
    case "up": [S[ed.sel - 1], S[ed.sel]] = [S[ed.sel], S[ed.sel - 1]]; ed.sel--; break;
    case "down": [S[ed.sel + 1], S[ed.sel]] = [S[ed.sel], S[ed.sel + 1]]; ed.sel++; break;
    case "fig-del": delete sl.figure; break;
    case "pick":
      ed.pick = !ed.pick;
      ed.lastPicked = selection?.kind === "inst" ? selection.id : null;
      if (ed.pick) { toTab(); setHint("Click parts to add or remove them from the spotlight."); }
      break;
    case "cap-set": {
      if (!onTab()) { toTab(); }
      const d = diffFromBase();
      sl.enter = sl.enter || {};
      if (Object.keys(d).length) sl.enter.set = d; else delete sl.enter.set;
      setHint(Object.keys(d).length ? `Captured ${Object.keys(d).length} change(s).`
        : "Nothing differs from the starting testbench.");
      break;
    }
    case "cap-an": sl.enter = { ...(sl.enter || {}), analysis: collectAnalysis() }; break;
    case "an-del": if (sl.enter) delete sl.enter.analysis; break;
    case "knob-add": {
      const id = selection?.kind === "inst" && numericParams(state.instances[selection.id]?.type).length
        ? selection.id : Object.keys(state.instances).find((i) => numericParams(state.instances[i].type).length);
      if (!id) { setHint("This circuit has no part with a numeric parameter.", true); return; }
      (sl.knobs = sl.knobs || []).push(knobDefaults(id, numericParams(state.instances[id].type)[0].name));
      break;
    }
    case "act-add": {
      const d = diffFromBase();
      (sl.actions = sl.actions || []).push({ label: Object.keys(d).length ? "Try it" : "Run",
        ...(Object.keys(d).length ? { set: d } : {}), run: true });
      break;
    }
    case "act-run": (sl.actions = sl.actions || []).push({ label: "▶ Run", run: true }); break;
    case "quiz-add": sl.quiz = { kind: "Predict", q: "", options: ["", ""], answer: 0, explain: "" }; break;
    case "quiz-del": delete sl.quiz; break;
    case "opt-add": sl.quiz.options.push(""); break;
    case "check-add": {
      const probe = state.probes[0]?.name || "";
      sl.check = { text: "", probe, stat: "max", op: ">=", value: 0, unit: "" };
      if (lastResult?.ok) {
        const m = L().measure(lastResult, sl.check);
        if (!m.err) sl.check.value = +m.v.toPrecision(3);
        const tr = (lastResult.traces || []).find((t) => t.name === probe);
        if (tr?.unit) sl.check.unit = tr.unit;
      }
      break;
    }
    case "check-del": delete sl.check; break;
    case "check-last": {
      if (!lastResult?.ok) { setHint("Run the simulation first.", true); return; }
      const m = L().measure(lastResult, sl.check);
      if (m.err) { setHint(m.err, true); return; }
      sl.check.value = +m.v.toPrecision(4);
      break;
    }
    case "plot-add": {
      const k = sl.knobs?.[0];
      sl.plot = { x: k ? [k.min * (k.scale || 1), k.max * (k.scale || 1)] : [0, 1], expr: "x",
                  ...(k ? { marker: k.param, xlabel: k.label } : {}) };
      break;
    }
    case "plot-del": delete sl.plot; break;
    default: return;
  }
  tidy();
  persist();
  rerender();
  render();
}

// downscale a picture to <= 900 px wide and embed it in the slide
function addPicture(file) {
  const img = new Image();
  const url = URL.createObjectURL(file);
  img.onload = () => {
    const k = Math.min(1, 900 / img.width);
    const c = document.createElement("canvas");
    c.width = Math.round(img.width * k); c.height = Math.round(img.height * k);
    c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
    const png = c.toDataURL("image/png"), jpg = c.toDataURL("image/jpeg", 0.85);
    const data = png.length < 400e3 ? png : jpg;   // keep diagrams crisp, photos small
    cur().figure = `<img src="${data}" alt="">`;
    URL.revokeObjectURL(url);
    persist(); rerender();
  };
  img.onerror = () => setHint("Could not read that image.", true);
  img.src = url;
}

async function saveProject() {
  const lesson = ed.lesson;
  if (!lesson.title.trim()) { setHint("Give the lesson a title first.", true); return; }
  try {
    const r = await (await fetch("/api/tutorials", { method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lesson, meta: ed.meta }) })).json();
    if (!r.ok) throw new Error(r.error);
    setHint(`Saved ${r.path} — commit it to ship the lesson.`);
    await L().reloadIndex();
    const s = el("learn").querySelector(".le-saved");
    if (s) s.textContent = "saved to project";
  } catch (e) { setHint(`Save failed: ${e.message || e}`, true); }
}

// ---------------------------------------------------------------------------
// catalog additions: New lesson, drafts, edit buttons
// ---------------------------------------------------------------------------
function catalogHtml() {
  const list = Object.entries(drafts).sort((a, b) => b[1].updated - a[1].updated);
  const ex = L().EXAMPLES;
  const groups = new Map();
  for (const e of ex) { if (!groups.has(e.group)) groups.set(e.group, []); groups.get(e.group).push(e); }
  return `
  <div class="learn-track le-cat">
    <div class="learn-track-h"><span class="learn-track-dot" style="background:var(--text-dim)"></span>Make your own</div>
    ${creating ? `<div class="le-new">
      <label class="le-f"><span>Lesson title</span><input id="le-new-title" placeholder="e.g. Why rings need heaters"></label>
      <label class="le-f"><span>Testbench</span><select id="le-new-src">
        <option value="__canvas__">The circuit on the canvas now (${esc(tabs[activeTab]?.title || "untitled")})</option>
        ${[...groups].map(([g, l]) => `<optgroup label="${esc(g)}">${l.map((e) =>
          `<option value="${esc(e.id)}">${esc(e.title)}</option>`).join("")}</optgroup>`).join("")}
      </select></label>
      <div class="le-btns"><button type="button" class="le-btn le-primary" data-ed="create">Create</button>
        <button type="button" class="le-btn" data-ed="cancel">Cancel</button></div>
    </div>` : `<button type="button" class="le-btn le-newbtn" data-ed="new">+ New lesson</button>`}
    ${list.map(([id, d]) => `<div class="le-draft">
      <div><b>${esc(d.lesson.title || id)}</b><span>${d.lesson.slides.length} slides &middot; draft</span></div>
      <button type="button" class="le-btn" data-ed="play" data-id="${esc(id)}" title="Play">&#9654;</button>
      <button type="button" class="le-btn" data-ed="edit-draft" data-id="${esc(id)}">Edit</button>
    </div>`).join("")}
  </div>`;
}

function wireCatalog(pane) {
  pane.querySelectorAll("[data-ed]").forEach((b) => b.addEventListener("click", async () => {
    const k = b.dataset.ed, id = b.dataset.id;
    if (k === "new") { creating = true; L().renderLearn(); el("le-new-title")?.focus(); }
    if (k === "cancel") { creating = false; L().renderLearn(); }
    if (k === "create") {
      const title = el("le-new-title").value.trim() || "Untitled lesson";
      const src = el("le-new-src").value;
      creating = false;
      await newLesson(title, src);
    }
    if (k === "edit-draft") openEditor(JSON.parse(JSON.stringify(drafts[id].lesson)), { ...drafts[id].meta });
    if (k === "play") L().playLesson(JSON.parse(JSON.stringify(drafts[id].lesson)), drafts[id].meta, { preview: true });
  }));
  pane.querySelectorAll("[data-edit]").forEach((b) => b.addEventListener("click", async (ev) => {
    ev.stopPropagation();
    const id = b.dataset.edit;
    if (drafts[id] && !confirm("You have an unsaved draft of this lesson. Open the draft? (Cancel opens the saved version)")) {
      delete drafts[id]; saveDrafts();
    }
    if (drafts[id]) { openEditor(JSON.parse(JSON.stringify(drafts[id].lesson)), { ...drafts[id].meta }); return; }
    try {
      const doc = await (await fetch(`/tutorials/${encodeURIComponent(id)}.json`)).json();
      const m = L().INDEX.lessons[id] || {};
      openEditor(doc, { track: m.track, level: m.level, minutes: m.minutes, summary: m.summary });
    } catch (e) { setHint(`could not open lesson: ${e}`, true); }
  }));
}

// pick mode: selecting a part on the canvas toggles it in the spotlight
function afterRender() {
  if (!ed || !ed.pick || !onTab()) return;
  const id = selection?.kind === "inst" ? selection.id : null;
  if (!id || id === ed.lastPicked) { if (!id) ed.lastPicked = null; return; }
  ed.lastPicked = id;
  const f = L().normFocus(cur().focus);
  if (id in f) delete f[id]; else f[id] = "";
  if (Object.keys(f).length) cur().focus = f; else delete cur().focus;
  persist();
  setTimeout(rerender, 0);     // not inside app.js's render pass
}

window.pfEditor = {
  active: () => !!ed,
  render: renderEditor,
  catalogHtml, wireCatalog, afterRender,
  focusInfo: () => ({ focus: cur().focus, onTab: onTab() }),
};
})();
