// Learn + Library side panels: the left rail, the reference-testbench library
// and the interactive lessons (webapp/static/tutorials/*.json).
//
// A lesson is a slide deck tied to a live testbench. Opening one loads its
// example into a tab; each slide can spotlight parts on the canvas with
// callouts, set parameters or the analysis, run, flip the results tab, offer
// knobs (sliders bound to INST.param, optionally re-running on release), plot
// the textbook formula next to the simulation, ask a quiz, and grade a
// challenge against the next run's traces. Lesson JSON is authored in the
// repo (trusted): figure HTML and plot expressions are used as written.
//
// Shares app.js's global scope (classic scripts): state, tabs, activeTab,
// CAT, S, view, svg, commit, render, renderInspector, applyAnalysis, runSim,
// runAbort, lastResult, setResultsTab, openExample, loadDocument, renderMath,
// escapeHtml, fmtNum, zoomToFit.
(() => {
"use strict";

const PROGRESS_KEY = "photonflux.learn.v1";
const el = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// rail: Parts / Library / Learn. Clicking the open panel's button folds the
// side panel away for more canvas.
// ---------------------------------------------------------------------------
let railPanel = "parts";
function railShow(name, { toggle = false } = {}) {
  const side = el("sidepanel");
  if (toggle && name === railPanel && !side.classList.contains("folded")) {
    side.classList.add("folded");
  } else {
    side.classList.remove("folded");
    railPanel = name;
  }
  document.querySelectorAll(".rail-btn").forEach((b) =>
    b.classList.toggle("on", b.dataset.panel === railPanel &&
      !side.classList.contains("folded")));
  document.querySelectorAll(".sp-pane").forEach((p) => {
    p.hidden = p.dataset.pane !== railPanel;
  });
  document.body.classList.toggle("lesson-wide",
    railPanel === "learn" && !!lesson && !side.classList.contains("folded"));
  if (railPanel === "learn") renderLearn();
  if (railPanel === "library") el("library-search").focus({ preventScroll: true });
  refit();
}
window.railShow = railShow;
document.querySelectorAll(".rail-btn").forEach((b) =>
  b.addEventListener("click", () => railShow(b.dataset.panel, { toggle: true })));

// the canvas changes width with the panels: re-frame after the CSS transition
let refitTimer = null;
function refit() {
  clearTimeout(refitTimer);
  refitTimer = setTimeout(() => {
    if (lesson?.slideFocusIds?.length && onLessonTab()) frameIds(lesson.slideFocusIds);
    else render();
  }, 230);
}

// ---------------------------------------------------------------------------
// data: lesson index, example index, saved progress
// ---------------------------------------------------------------------------
let INDEX = { tracks: [], lessons: {} };
let EXAMPLES = [];
const lessonsByExample = {};
let progress = {};
try { progress = JSON.parse(localStorage.getItem(PROGRESS_KEY) || "{}") || {}; } catch {}
const saveProgress = () => {
  try { localStorage.setItem(PROGRESS_KEY, JSON.stringify(progress)); } catch {}
};
const scratchProg = {};
const lessonProg = (id) => {
  const bag = lesson?.preview ? scratchProg : progress;
  return (bag[id] = bag[id] || { seen: [], quiz: {}, checks: {} });
};

let canSave = false;
async function loadIndexes() {
  try { INDEX = await (await fetch("/tutorials/index.json")).json(); } catch {}
  try { canSave = !!(await (await fetch("/api/tutorials/config")).json()).can_save; } catch {}
  for (const k of Object.keys(lessonsByExample)) delete lessonsByExample[k];
  try { EXAMPLES = await (await fetch("/api/examples")).json(); } catch {}
  for (const [id, m] of Object.entries(INDEX.lessons || {})) {
    if (m.example) (lessonsByExample[m.example] = lessonsByExample[m.example] || []).push(id);
  }
  buildLibrary();
  renderLearn();
}

// ---------------------------------------------------------------------------
// Library: every reference testbench, grouped, searchable
// ---------------------------------------------------------------------------
let libFilter = "";
const libOpen = new Set();   // groups the user expanded; all start collapsed
function buildLibrary() {
  const holder = el("library-items");
  holder.innerHTML = "";
  const q = libFilter.trim().toLowerCase();
  const groups = new Map();
  for (const ex of EXAMPLES) {
    const hay = `${ex.title} ${ex.description} ${ex.group} ${ex.id}`.toLowerCase();
    if (q && !q.split(/\s+/).every((w) => hay.includes(w))) continue;
    const g = ex.group || "More";
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(ex);
  }
  for (const [g, list] of groups) {
    const sec = document.createElement("details");
    sec.className = "lib-sec";
    sec.open = !!q || libOpen.has(g);    // a search shows its matches
    sec.innerHTML = `<summary class="lib-group"><span>${escapeHtml(g)}</span><span class="lib-n">${list.length}</span></summary>`;
    sec.firstChild.addEventListener("click", () => {
      if (!q) sec.open ? libOpen.delete(g) : libOpen.add(g);   // runs before the toggle
    });
    holder.appendChild(sec);
    for (const ex of list) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "lib-card";
      const num = (ex.id.match(/^(\d+)_/) || [])[1];
      const lessons = lessonsByExample[ex.id] || [];
      card.innerHTML = `
        <div class="lib-title">${num ? `<span class="lib-num">${num}</span>` : ""}${escapeHtml(ex.title)}</div>
        ${ex.description ? `<div class="lib-desc">${escapeHtml(ex.description)}</div>` : ""}
        ${lessons.map((l) => `<span class="lib-lesson" data-lesson="${escapeHtml(l)}"
          title="Open the guided lesson for this testbench">&#127891; ${escapeHtml(INDEX.lessons[l].title)}</span>`).join("")}`;
      card.title = ex.description || ex.title;
      card.addEventListener("click", async (ev) => {
        const tag = ev.target.closest(".lib-lesson");
        if (tag) { startLesson(tag.dataset.lesson); return; }
        try { await openExample(ex.id); } catch (e) { setHint(`could not load example: ${e}`, true); }
      });
      sec.appendChild(card);
    }
  }
  if (!groups.size) {
    holder.innerHTML = `<div class="lib-empty">No testbench matches &ldquo;${escapeHtml(q)}&rdquo;</div>`;
  }
}
el("library-search").addEventListener("input", (e) => { libFilter = e.target.value; buildLibrary(); });
el("library-search").addEventListener("keydown", (e) => {
  if (e.key === "Escape") { e.target.value = ""; libFilter = ""; buildLibrary(); e.target.blur(); }
});

// ---------------------------------------------------------------------------
// Learn panel: the lesson catalog, or the open lesson's slide viewer
// ---------------------------------------------------------------------------
let lesson = null;   // { id, meta, doc, slide, tab, slideFocusIds, checkState }

function renderLearn() {
  const pane = el("learn");
  if (lesson) { renderSlide(); return; }
  if (window.pfEditor?.active()) {
    document.body.classList.toggle("lesson-wide", !el("sidepanel").classList.contains("folded"));
    window.pfEditor.render(pane);
    return;
  }
  document.body.classList.remove("lesson-wide");
  // chapters start collapsed; which ones are open is remembered
  const open = new Set(progress._open || []);
  let html = "";
  for (const tr of INDEX.tracks || []) {
    html += `<details class="learn-chap" data-chap="${escapeHtml(tr.id || tr.title)}" ${open.has(tr.id || tr.title) ? "open" : ""}>
      <summary><span class="learn-track-dot" style="background:${escapeHtml(tr.color || "var(--accent)")}"></span>
      ${escapeHtml(tr.title)}<span class="learn-chap-n">${tr.lessons.length}</span></summary>`;
    for (const id of tr.lessons) {
      const m = INDEX.lessons[id];
      if (!m) continue;
      const done = progress[id]?.done;
      html += `<button type="button" class="learn-row${done ? " done" : ""}" data-lesson="${escapeHtml(id)}">
        <span class="learn-row-t">${escapeHtml(m.title)}</span>
        ${done ? `<span class="learn-done" title="Completed">&#10003;</span>` : ""}
        ${canSave ? `<span class="learn-edit" data-edit="${escapeHtml(id)}" title="Edit this lesson">&#9998;</span>` : ""}
      </button>`;
    }
    if (!tr.lessons.length) html += `<div class="learn-empty">No lessons yet</div>`;
    html += `</details>`;
  }
  html += window.pfEditor ? window.pfEditor.catalogHtml() : "";
  pane.innerHTML = html;
  pane.querySelectorAll("[data-lesson]").forEach((b) =>
    b.addEventListener("click", (ev) => {
      if (ev.target.closest("[data-edit]")) return;
      startLesson(b.dataset.lesson);
    }));
  pane.querySelectorAll("details.learn-chap").forEach((d) => d.addEventListener("toggle", () => {
    const set = new Set(progress._open || []);
    if (d.open) set.add(d.dataset.chap); else set.delete(d.dataset.chap);
    progress._open = [...set];
    saveProgress();
  }));
  window.pfEditor?.wireCatalog(pane);
}

async function startLesson(id) {
  const meta = INDEX.lessons[id];
  if (!meta || !canLeave()) return;
  let doc;
  try { doc = await (await fetch(`/tutorials/${encodeURIComponent(id)}.json`)).json(); }
  catch (e) { setHint(`could not load lesson: ${e}`, true); return; }
  const last = progress._last;
  playLesson(doc, meta, { startAt: last && last.id === id ? last.slide : 0 });
}

// Open a lesson's testbench in a fresh tab (unless this one is empty): a
// Library example by id, or a circuit embedded in the lesson itself.
async function openTestbench(doc) {
  if (doc.example) return openExample(doc.example);
  if (!doc.document) throw new Error("the lesson has no testbench");
  if (!docEmpty(state)) newTab();
  loadDocument(doc.document);
  tabs[activeTab].title = doc.document.title || doc.title || "";
  renderTabStrip();
  autosave();
  return doc.document;
}

// Play a lesson document. opts: startAt (slide), noLoad (stay on the current
// tab, for the editor's preview), preview (keep no progress), onExit,
// backLabel.
async function playLesson(doc, meta, opts = {}) {
  if (!opts.noLoad) {
    try { await openTestbench(doc); }
    catch (e) { setHint(`could not load the lesson's testbench: ${e}`, true); return; }
  }
  lesson = { id: doc.id, meta: meta || {}, doc, slide: 0, tab: tabs[activeTab], slideFocusIds: [],
             checkState: null, pendingRun: false, preview: !!opts.preview,
             onExit: opts.onExit || null, backLabel: opts.backLabel || "Lessons" };
  if (lesson.tab && !opts.noLoad) lesson.tab.title = `🎓 ${doc.title}`;
  renderTabStrip();
  railShow("learn");
  goSlide(Math.min(opts.startAt || 0, doc.slides.length - 1), { force: true });
}

// unsaved in-place edits: ask before dropping them, never mid-save
function canLeave() {
  if (lesson?.saving) return false;
  return !lesson?.dirty || confirm("Leave without saving your edits to this lesson?");
}
window.addEventListener("beforeunload", (ev) => { if (lesson?.dirty) ev.preventDefault(); });

function exitLesson() {
  if (!canLeave()) return;
  const done = lesson?.onExit;
  if (lesson) lesson.pendingRun = false;
  lesson = null;
  document.body.classList.remove("present", "lesson-wide");
  clearSpotlight();
  if (done) done();
  renderLearn();
  refit();
}

const onLessonTab = () => !!lesson && tabs[activeTab] === lesson.tab;

// bring the lesson's tab forward (the user may have wandered to another one)
function toLessonTab() {
  if (!lesson) return false;
  const i = tabs.indexOf(lesson.tab);
  if (i < 0) { setHint("The lesson's tab was closed: go back to Lessons and reopen it.", true); return false; }
  if (i !== activeTab) activateTab(i);
  return true;
}

// ---------------------------------------------------------------------------
// slide navigation + entry effects
// ---------------------------------------------------------------------------
async function goSlide(i, { force = false } = {}) {
  if (!lesson) return;
  const n = lesson.doc.slides.length;
  i = Math.max(0, Math.min(n - 1, i));
  if (i === lesson.slide && !force) return;
  lesson.slide = i;
  lesson.checkState = null;
  lesson.stickyTab = null;
  lesson.neutralRun = false;
  lesson.pendingRun = false;
  const p = lessonProg(lesson.id);
  if (!p.seen.includes(i)) p.seen.push(i);
  if (i === n - 1) p.done = true;
  if (!lesson.preview) {
    progress._last = { id: lesson.id, slide: i };
    saveProgress();
  }
  const sl = lesson.doc.slides[i];
  lesson.slideFocusIds = Object.keys(normFocus(sl.focus));
  if (sl.enter && toLessonTab()) {
    // the run a slide makes on entry shows the starting point; it isn't graded
    if (sl.enter.run) lesson.neutralRun = true;
    renderSlide();
    await applyOps(sl.enter);         // a reset reloads first: frame after it
    if (!lesson || lesson.slide !== i) return;
  }
  renderSlide();
  if (onLessonTab()) {
    if (lesson.slideFocusIds.length) frameIds(lesson.slideFocusIds);
    else render();
  }
}

const normFocus = (f) => !f ? {} : Array.isArray(f)
  ? Object.fromEntries(f.map((id) => [id, ""])) : f;

// set / analysis / tab / reset / run — shared by slide entry and buttons
async function applyOps(op) {
  if (op.reset) {
    try {
      const doc = lesson.doc.example
        ? await (await fetch("/api/examples/" + encodeURIComponent(lesson.doc.example))).json()
        : lesson.doc.document;
      if (!toLessonTab()) return;     // the user may have switched tabs meanwhile
      loadDocument(doc);
    } catch (e) { setHint(`could not reset: ${e}`, true); return; }
  }
  if (op.analysis) applyAnalysis(op.analysis);
  if (op.set) setParams(op.set);
  if (op.tab) {
    el("results").classList.remove("collapsed");
    setResultsTab(op.tab);
    lesson.stickyTab = op.tab;        // a run would flip back to Waveforms
  }
  if (op.run) requestRun();
}

function writeParams(map) {
  for (const [key, val] of Object.entries(map)) {
    const [id, p] = key.split(".");
    const inst = state.instances[id];
    if (!inst) continue;
    inst.settings = { ...(inst.settings || {}), [p]: val };
  }
}
function setParams(map) {
  commit(() => writeParams(map));     // commit re-renders
  renderInspector();
}
// a knob drag is one undo step: snapshot on its first tick, save on release
let knobDragging = false;
function setParamsLive(map) {
  if (!knobDragging) {
    undoStack.push(JSON.stringify(state));
    if (undoStack.length > 100) undoStack.shift();
    redoStack = [];
    knobDragging = true;
  }
  writeParams(map);
  render();
  renderInspector();
}

// current value of INST.param (falls back to the catalog default)
function paramValue(key) {
  const [id, p] = key.split(".");
  const inst = state.instances[id];
  if (!inst) return NaN;
  const v = inst.settings?.[p];
  if (v !== undefined && v !== "") return +v;
  const d = (CAT[inst.type]?.params || []).find((q) => q.name === p);
  return d ? +d.default : NaN;
}

function requestRun() {
  if (!toLessonTab()) return;
  if (runAbort) { lesson.pendingRun = true; return; }   // one in flight: queue one
  runSim();
}

// ---------------------------------------------------------------------------
// slide rendering
// ---------------------------------------------------------------------------
function renderSlide() {
  const pane = el("learn");
  if (!lesson) return;
  const { doc, slide } = lesson;
  const sl = doc.slides[slide];
  const n = doc.slides.length;
  const p = lessonProg(lesson.id);
  const dots = doc.slides.map((s, i) => `<button type="button" class="ls-dot${
    i === slide ? " on" : p.seen.includes(i) ? " seen" : ""}${s.check ? " chk" : ""}${
    s.quiz ? " quiz" : ""}" data-go="${i}" title="${escapeHtml(s.title)}"></button>`).join("");
  const focus = normFocus(sl.focus);
  pane.innerHTML = `
    <div class="ls-top">
      <button type="button" class="ls-back" title="${lesson.preview ? "Back to the editor" : "All lessons"}">&#8249; ${escapeHtml(lesson.backLabel)}</button>
      <span class="ls-track">${escapeHtml(lesson.meta.track || "")}</span>
      ${canEditInPlace() ? `<button type="button" class="ls-edit${lesson.editing ? " on" : ""}"
        title="${lesson.editing ? "Finish editing and save" : "Edit this lesson's wording in place"}">${
        lesson.editing ? (lesson.dirty ? "Save &amp; done" : "Done") : "&#9998; Edit"}</button>` : ""}
      <button type="button" class="ls-present" title="Presentation mode: slides beside the live circuit, editor chrome hidden">${
        document.body.classList.contains("present") ? "Exit present" : "&#9707; Present"}</button>
    </div>
    <div class="ls-dots">${dots}</div>
    <div class="ls-scroll">${lesson.editing ? editHtml(sl) : `
      <div class="ls-kicker">${escapeHtml(doc.title)} &middot; ${slide + 1} / ${n}</div>
      <h2 class="ls-title">${escapeHtml(sl.title)}</h2>
      ${sl.figure ? `<div class="ls-figure">${sl.figure}</div>` : ""}
      <div class="ls-body">${md(sl.body || "")}</div>
      ${sl.plot ? `<div class="ls-plot" data-plot></div>` : ""}
      ${Object.values(focus).some(Boolean) ? `<div class="ls-legend">${
        Object.entries(focus).filter(([, t]) => t).map(([id, t]) =>
          `<button type="button" class="ls-part" data-part="${escapeHtml(id)}"><b>${escapeHtml(id)}</b> ${escapeHtml(t)}</button>`).join("")
        }</div>` : ""}
      ${(sl.knobs || []).length ? `<div class="ls-knobs">${sl.knobs.map(knobHtml).join("")}</div>` : ""}
      ${(sl.actions || []).length ? `<div class="ls-actions">${sl.actions.map((a, i) =>
        `<button type="button" class="ls-act${a.run ? " run" : ""}" data-act="${i}">${escapeHtml(a.label)}</button>`).join("")}</div>` : ""}
      ${sl.quiz ? quizHtml(sl.quiz, p.quiz[slide]) : ""}
      ${sl.check ? checkHtml(sl.check, p.checks[slide]) : ""}
      ${sl.aside ? `<div class="ls-aside">${md(sl.aside)}</div>` : ""}`}
    </div>
    <div class="ls-nav">
      <button type="button" class="ls-prev" ${slide === 0 ? "disabled" : ""}>&#8592; Back</button>
      <span class="ls-keys">&larr; &rarr; keys</span>
      ${slide < n - 1
        ? `<button type="button" class="ls-next">Next &#8594;</button>`
        : `<button type="button" class="ls-next ls-finish">Finish &#10003;</button>`}
    </div>`;
  renderMath(pane.querySelector(".ls-scroll"));
  wireSlide(pane, sl);
  if (lesson.editing) wireEdit(pane, sl);
  drawPlot();
}

// ---------------------------------------------------------------------------
// in-place editing: the slide's words become fields where they sit; Done
// saves the lesson file (developer checkouts, like the editor's Save)
// ---------------------------------------------------------------------------
const canEditInPlace = () => canSave && !!lesson && !lesson.preview && !!INDEX.lessons?.[lesson.id];

function editHtml(sl) {
  const f = (path, val, { rows = 0, ph = "", cls = "" } = {}) => rows
    ? `<textarea class="lx ${cls}" data-e="${escapeHtml(path)}" rows="${rows}" placeholder="${escapeHtml(ph)}">${escapeHtml(val || "")}</textarea>`
    : `<input class="lx ${cls}" data-e="${escapeHtml(path)}" value="${escapeHtml(val || "")}" placeholder="${escapeHtml(ph)}">`;
  const focus = normFocus(sl.focus);
  const { doc, slide } = lesson;
  return `
    <div class="ls-kicker lx-kicker">${f("@title", doc.title, { ph: "lesson title" })}
      <span>${slide + 1} / ${doc.slides.length}</span></div>
    ${f("title", sl.title, { cls: "lx-title", ph: "slide title" })}
    ${sl.figure ? `<div class="ls-figure">${sl.figure}</div>` : ""}
    <div class="lx-tools">
      <button type="button" data-wrap="**|**" title="Bold"><b>B</b></button>
      <button type="button" data-wrap="*|*" title="Italic"><i>I</i></button>
      <button type="button" data-wrap="\`|\`" title="Code">&lt;/&gt;</button>
      <button type="button" data-wrap="$|$" title="Math">x&sup2;</button>
      <span>blank line = new paragraph &middot; <code>- </code> bullets &middot; <code>$$…$$</code> equation</span>
    </div>
    ${f("body", sl.body, { rows: 8, cls: "lx-body", ph: "slide text" })}
    ${sl.plot ? `<div class="ls-plot" data-plot></div>` : ""}
    ${Object.keys(focus).length ? `<div class="lx-group"><div class="lx-lbl">Spotlight labels</div>${
      Object.entries(focus).map(([id, t]) => `<div class="lx-line"><b>${escapeHtml(id)}</b>${
        f("focus." + id, t, { ph: "label" })}</div>`).join("")}</div>` : ""}
    ${(sl.knobs || []).length ? `<div class="lx-group"><div class="lx-lbl">Knob labels</div>${
      sl.knobs.map((k, i) => `<div class="lx-line"><code>${escapeHtml(k.param)}</code>${
        f(`knobs.${i}.label`, k.label)}</div>`).join("")}</div>` : ""}
    ${(sl.actions || []).length ? `<div class="lx-group"><div class="lx-lbl">Buttons</div>${
      sl.actions.map((a, i) => f(`actions.${i}.label`, a.label)).join("")}</div>` : ""}
    ${sl.quiz ? `<div class="lx-group"><div class="lx-lbl">Question (${escapeHtml(sl.quiz.kind || "Predict")})</div>
      ${f("quiz.q", sl.quiz.q, { rows: 2 })}
      ${sl.quiz.options.map((o, i) => `<div class="lx-line"><span class="lx-ans${i === sl.quiz.answer ? " ok" : ""}"
        title="${i === sl.quiz.answer ? "correct answer" : ""}">${i === sl.quiz.answer ? "&#10003;" : i + 1}</span>${
        f(`quiz.options.${i}`, o)}</div>`).join("")}
      ${f("quiz.explain", sl.quiz.explain, { rows: 2, ph: "explanation" })}</div>` : ""}
    ${sl.check ? `<div class="lx-group"><div class="lx-lbl">Challenge &middot; <code>${escapeHtml(describeCheck(sl.check))}</code></div>
      ${f("check.text", sl.check.text, { rows: 2 })}
      ${f("check.hint", sl.check.hint, { rows: 2, ph: "hint when missed" })}
      ${f("check.success", sl.check.success, { rows: 2, ph: "message on success" })}</div>` : ""}
    ${f("aside", sl.aside, { rows: 2, ph: "footnote (optional)" })}
    <div class="lx-foot">Settings, knobs ranges and challenges: open the full editor from the lesson list (&#9998;).</div>`;
}

function setPath(sl, path, val) {
  if (path === "@title") { lesson.doc.title = val; return; }
  const keys = path.split(".");
  if (keys[0] === "focus") { sl.focus = { ...normFocus(sl.focus), [keys.slice(1).join(".")]: val }; return; }
  let o = sl;
  for (const k of keys.slice(0, -1)) o = o[k];
  const last = keys[keys.length - 1];
  if (val === "" && !Array.isArray(o) && ["aside", "hint", "success", "explain"].includes(last)) delete o[last];
  else o[last] = val;
}

function wireEdit(pane, sl) {
  const grow = (t) => { t.style.height = "auto"; t.style.height = t.scrollHeight + 2 + "px"; };
  pane.querySelectorAll("[data-e]").forEach((inp) => {
    if (inp.tagName === "TEXTAREA") grow(inp);
    inp.addEventListener("input", () => {
      setPath(sl, inp.dataset.e, inp.value);
      if (inp.tagName === "TEXTAREA") grow(inp);
      if (inp.dataset.e.startsWith("focus.")) render();   // relabel the canvas callout
      if (!lesson.dirty) {
        lesson.dirty = true;
        const b = pane.querySelector(".ls-edit");
        if (b) b.innerHTML = "Save &amp; done";
      }
    });
  });
  const body = pane.querySelector(".lx-body");
  pane.querySelectorAll("[data-wrap]").forEach((b) => b.addEventListener("click", () => {
    const [pre, post] = b.dataset.wrap.split("|");
    const { selectionStart: a, selectionEnd: z, value } = body;
    body.value = value.slice(0, a) + pre + value.slice(a, z) + post + value.slice(z);
    body.focus();
    body.selectionStart = a + pre.length; body.selectionEnd = z + pre.length;
    body.dispatchEvent(new Event("input"));
  }));
}

async function toggleEdit() {
  if (lesson.saving) return;
  if (lesson.dirty && !(await saveLessonInPlace())) return;   // stay in edit mode on failure
  lesson.editing = !lesson.editing;
  renderSlide();
}

async function saveLessonInPlace() {
  const m = INDEX.lessons[lesson.id] || {};
  const pane = el("learn");
  // freeze the panel (typing, paging, leaving) until the server answers
  lesson.saving = true;
  pane.inert = true;
  try {
    const r = await (await fetch("/api/tutorials", { method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lesson: lesson.doc,
        meta: { track: m.track || lesson.meta.track, level: m.level, minutes: m.minutes, summary: m.summary } }) })).json();
    if (!r.ok) throw new Error(r.error);
    lesson.dirty = false;
    setHint(`Saved ${r.path}.`);
    loadIndexes();
    return true;
  } catch (e) { setHint(`Save failed: ${e.message || e}`, true); return false; }
  finally { lesson.saving = false; pane.inert = false; }
}

function wireSlide(pane, sl) {
  pane.querySelector(".ls-back").addEventListener("click", exitLesson);
  pane.querySelector(".ls-present").addEventListener("click", togglePresent);
  pane.querySelector(".ls-edit")?.addEventListener("click", toggleEdit);
  pane.querySelectorAll("[data-go]").forEach((b) =>
    b.addEventListener("click", () => goSlide(+b.dataset.go)));
  pane.querySelector(".ls-prev").addEventListener("click", () => goSlide(lesson.slide - 1));
  pane.querySelector(".ls-next").addEventListener("click", () => {
    if (lesson.slide < lesson.doc.slides.length - 1) goSlide(lesson.slide + 1);
    else finishLesson();
  });
  pane.querySelectorAll("[data-act]").forEach((b) =>
    b.addEventListener("click", () => { if (toLessonTab()) applyOps(sl.actions[+b.dataset.act]); }));
  pane.querySelectorAll("[data-part]").forEach((b) =>
    b.addEventListener("click", () => {
      if (!toLessonTab()) return;
      selection = { kind: "inst", id: b.dataset.part };
      renderInspector(); render();
    }));
  pane.querySelectorAll("[data-knob]").forEach((inp) => {
    const k = sl.knobs[+inp.dataset.knob];
    const out = inp.parentElement.querySelector(".kn-val");
    inp.addEventListener("input", () => {
      out.textContent = fmtKnob(k, +inp.value);
      if (!toLessonTab()) return;
      setParamsLive({ [k.param]: +inp.value * (k.scale || 1) });
    });
    inp.addEventListener("change", () => {
      knobDragging = false;
      autosave();
      if (k.run !== false) requestRun();
    });
  });
  pane.querySelectorAll("[data-opt]").forEach((b) =>
    b.addEventListener("click", () => {
      const p = lessonProg(lesson.id);
      if (p.quiz[lesson.slide] != null) return;          // one answer per quiz
      p.quiz[lesson.slide] = +b.dataset.opt;
      saveProgress();
      renderSlide();
    }));
  pane.querySelector(".ck-run")?.addEventListener("click", () => requestRun());
}

function finishLesson() {
  if (lesson.preview) { exitLesson(); return; }
  const p = lessonProg(lesson.id);
  p.done = true;
  saveProgress();
  const tracks = INDEX.tracks || [];
  const order = tracks.flatMap((t) => t.lessons);
  const next = order[order.indexOf(lesson.id) + 1];
  const pane = el("learn");
  const quizzes = lesson.doc.slides.map((s, i) => s.quiz ? (p.quiz[i] === s.quiz.answer) : null)
    .filter((v) => v !== null);
  const checks = lesson.doc.slides.map((s, i) => s.check ? !!p.checks[i]?.pass : null)
    .filter((v) => v !== null);
  pane.querySelector(".ls-scroll").innerHTML = `
    <div class="ls-complete">
      <div class="ls-trophy">&#127891;</div>
      <h2>Lesson complete</h2>
      <p>${escapeHtml(lesson.doc.title)}</p>
      <div class="ls-score">
        ${quizzes.length ? `<div><b>${quizzes.filter(Boolean).length}/${quizzes.length}</b><span>quiz answers right</span></div>` : ""}
        ${checks.length ? `<div><b>${checks.filter(Boolean).length}/${checks.length}</b><span>challenges passed</span></div>` : ""}
      </div>
      ${next && INDEX.lessons[next] ? `<button type="button" class="ls-act run" data-next="${escapeHtml(next)}">
        Next lesson: ${escapeHtml(INDEX.lessons[next].title)} &#8594;</button>` : ""}
      <button type="button" class="ls-act" data-all>All lessons</button>
    </div>`;
  pane.querySelector("[data-next]")?.addEventListener("click", (e) => {
    progress._last = null; startLesson(e.currentTarget.dataset.next); });
  pane.querySelector("[data-all]").addEventListener("click", () => { progress._last = null; saveProgress(); exitLesson(); });
}

function togglePresent() {
  document.body.classList.toggle("present");
  if (railPanel !== "learn") railShow("learn");
  renderSlide();
  refit();
}

// --- knobs ------------------------------------------------------------------
const fmtKnob = (k, v) => `${+v.toFixed(k.digits ?? 3)}${k.unit ? " " + k.unit : ""}`;
function knobHtml(k, i) {
  const v = paramValue(k.param) / (k.scale || 1);
  const val = Number.isFinite(v) ? v : k.min;
  return `<label class="kn">
    <span class="kn-l">${escapeHtml(k.label || k.param)} <code>${escapeHtml(k.param)}</code></span>
    <input type="range" data-knob="${i}" min="${k.min}" max="${k.max}" step="${k.step || (k.max - k.min) / 100}" value="${val}">
    <span class="kn-val">${fmtKnob(k, val)}</span></label>`;
}

// --- quiz -------------------------------------------------------------------
function quizHtml(q, picked) {
  const answered = picked != null;
  return `<div class="ls-quiz${answered ? " answered" : ""}">
    <div class="qz-k">${escapeHtml(q.kind || "Predict")}</div>
    <div class="qz-q">${mdInline(q.q)}</div>
    ${q.options.map((o, i) => `<button type="button" class="qz-opt${
      answered && i === q.answer ? " right" : ""}${answered && i === picked && i !== q.answer ? " wrong" : ""}"
      data-opt="${i}" ${answered ? "disabled" : ""}>${mdInline(o)}</button>`).join("")}
    ${answered ? `<div class="qz-x ${picked === q.answer ? "ok" : "no"}">${
      picked === q.answer ? "Right. " : "Not quite. "}${mdInline(q.explain || "")}</div>` : ""}
  </div>`;
}

// --- challenges: graded against the next finished run -----------------------
function checkHtml(c, saved) {
  const st = lesson.checkState || saved;
  const verdict = !st ? "" : st.neutral ? `<div class="ck-res base">${escapeHtml(st.msg)}</div>`
    : `<div class="ck-res ${st.pass ? "ok" : "no"}">${st.pass ? "&#10003; " : "&#10007; "}${
    escapeHtml(st.msg)}${st.pass && c.success ? `<div class="ck-more">${mdInline(c.success)}</div>` : ""}${
    !st.pass && c.hint ? `<div class="ck-more">Hint: ${mdInline(c.hint)}</div>` : ""}</div>`;
  return `<div class="ls-check${st?.pass ? " passed" : ""}">
    <div class="qz-k">Challenge</div>
    <div class="qz-q">${mdInline(c.text)}</div>
    <div class="ck-goal">target: <code>${escapeHtml(describeCheck(c))}</code>
      <button type="button" class="ck-run">&#9654; Run &amp; grade</button></div>
    ${verdict}
  </div>`;
}
const STAT_LABEL = { max: "max", min: "min", mean: "mean", pk2pk: "peak-to-peak",
  ext_db: "max/min ratio", xcross: "crossing", xmin: "x at min", xmax: "x at max", final: "final" };
function describeCheck(c) {
  const what = c.stat === "xcross" ? `${c.probe} crosses ${c.level}` : `${STAT_LABEL[c.stat] || c.stat}(${c.probe})`;
  const tgt = c.op === "within" ? `${c.value} ± ${c.tol}` : `${c.op} ${c.value}`;
  return `${what} ${tgt}${c.unit ? " " + c.unit : ""}`;
}

function measure(res, c) {
  const tr = (res.traces || []).find((t) => t.name === c.probe) ||
             (res.traces || []).find((t) => t.name.startsWith(c.probe));
  if (!tr) return { err: `no trace named ${c.probe} in this run` };
  const x = res.x, i0 = Math.floor((c.skip || 0) * x.length);
  const xs = x.slice(i0), vs = tr.values.slice(i0).map(Number);
  const scale = c.scale || 1;
  let mn = Infinity, mx = -Infinity, imn = 0, imx = 0, sum = 0;
  vs.forEach((v, i) => {
    if (v < mn) { mn = v; imn = i; }
    if (v > mx) { mx = v; imx = i; }
    sum += v;
  });
  switch (c.stat) {
    case "max": return { v: mx * scale };
    case "min": return { v: mn * scale };
    case "mean": return { v: sum / vs.length * scale };
    case "pk2pk": return { v: (mx - mn) * scale };
    case "final": return { v: vs[vs.length - 1] * scale };
    case "ext_db": return { v: mn > 0 ? 10 * Math.log10(mx / mn) : Infinity };
    case "xmin": return { v: xs[imn] * scale };
    case "xmax": return { v: xs[imx] * scale };
    case "xcross": {
      for (let i = 1; i < vs.length; i++) {
        const a = vs[i - 1] - c.level, b = vs[i] - c.level;
        if (a === 0) return { v: xs[i - 1] * scale };
        if (a * b < 0) return { v: (xs[i - 1] + (xs[i] - xs[i - 1]) * a / (a - b)) * scale };
      }
      return { err: `${c.probe} never crosses ${c.level}` };
    }
  }
  return { err: `unknown stat ${c.stat}` };
}

function grade(res) {
  if (!lesson || !onLessonTab()) return;
  const sl = lesson.doc.slides[lesson.slide];
  const c = sl.check;
  if (!c) return;
  let st;
  const neutral = lesson.neutralRun;
  lesson.neutralRun = false;
  if (!res.ok) st = { pass: false, msg: "the run failed — see the Log tab" };
  else {
    const m = measure(res, c);
    if (m.err) st = { pass: false, msg: m.err };
    else {
      const v = m.v;
      const pass = c.op === ">=" ? v >= c.value : c.op === "<=" ? v <= c.value
        : c.op === "within" ? Math.abs(v - c.value) <= c.tol : false;
      const shown = Number.isFinite(v) ? +v.toPrecision(4) : v;
      st = { pass, msg: `measured ${shown}${c.unit ? " " + c.unit : ""}${pass ? " — target met" : ""}` };
      if (neutral && !pass) st = { pass: false, neutral: true, msg: `starting point: ${shown}${c.unit ? " " + c.unit : ""}` };
    }
  }
  lesson.checkState = st;
  const p = lessonProg(lesson.id);
  if (!st.neutral && (st.pass || !p.checks[lesson.slide]?.pass)) p.checks[lesson.slide] = st;
  saveProgress();
  const box = el("learn").querySelector(".ls-check");
  if (box) {
    box.outerHTML = checkHtml(c, st);
    el("learn").querySelector(".ck-run")?.addEventListener("click", () => requestRun());
    renderMath(el("learn").querySelector(".ls-check"));
    if (st.pass) el("learn").querySelector(".ls-check")?.classList.add("pop");
  }
}

document.addEventListener("pf:result", (e) => {
  if (!lesson) return;
  grade(e.detail);
  // runSim picks its results tab right after this event: re-pick the slide's
  const tab = lesson.stickyTab;
  if (tab && e.detail.ok && onLessonTab()) setTimeout(() => setResultsTab(tab), 0);
  if (lesson.pendingRun) { lesson.pendingRun = false; setTimeout(requestRun, 0); }
});

// ---------------------------------------------------------------------------
// theory plot: the textbook curve, its parameters read live from the circuit
//   plot: { x: [lo, hi], expr: "f(x)", vars: {name: "expr"}, marker: "expr",
//           band: ["lo-expr", "hi-expr"], hline: number, xlabel, ylabel,
//           ylim: [lo, hi] }
// Expressions may name INST.param (substituted with the current value) and
// any Math function.
// ---------------------------------------------------------------------------
const MATH_NAMES = "PI,E,abs,sqrt,cbrt,exp,log,log10,log2,pow,sin,cos,tan,atan,atan2,min,max,tanh,hypot";
function compile(expr, args) {
  const sub = String(expr).replace(/\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b/g,
    (m, id, p) => (state.instances[id] ? `(${paramValue(`${id}.${p}`)})` : m));
  // eslint-disable-next-line no-new-func
  return new Function(...args, `const {${MATH_NAMES}} = Math; return (${sub});`);
}

// render() runs on every pan and drag: redraw the theory plot once per frame
let plotFrame = 0;
function schedulePlot() {
  if (plotFrame) return;
  plotFrame = requestAnimationFrame(() => { plotFrame = 0; drawPlot(); });
}

function drawPlot() {
  if (!lesson) return;
  const sl = lesson.doc.slides[lesson.slide];
  const box = el("learn").querySelector("[data-plot]");
  if (!sl.plot || !box) return;
  const P = sl.plot;
  let f, varVals = {};
  try {
    for (const [k, e] of Object.entries(P.vars || {})) varVals[k] = compile(e, Object.keys(varVals))(...Object.values(varVals));
    f = compile(P.expr, ["x", ...Object.keys(varVals)]);
  } catch (e) { box.textContent = `plot error: ${e.message}`; return; }
  const ev = (e) => { try { return compile(e, Object.keys(varVals))(...Object.values(varVals)); } catch { return NaN; } };
  const [x0, x1] = P.x, N = 240;
  const pts = [];
  for (let i = 0; i <= N; i++) {
    const x = x0 + (x1 - x0) * i / N;
    let y;
    try { y = f(x, ...Object.values(varVals)); } catch { y = NaN; }
    if (Number.isFinite(y)) pts.push([x, y]);
  }
  let [y0, y1] = P.ylim || [Math.min(...pts.map((p) => p[1])), Math.max(...pts.map((p) => p[1]))];
  if (P.hline != null && !P.ylim) { y0 = Math.min(y0, P.hline); y1 = Math.max(y1, P.hline); }
  if (!(y1 > y0)) { y1 = y0 + 1; }
  const pad = (y1 - y0) * 0.08; if (!P.ylim) { y0 -= pad; y1 += pad; }
  const W = 300, H = 150, L = 38, R = 8, T = 8, B = 28;
  const X = (x) => L + (x - x0) / (x1 - x0) * (W - L - R);
  const Y = (y) => T + (1 - (Math.min(y1, Math.max(y0, y)) - y0) / (y1 - y0)) * (H - T - B);
  const path = pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
  const ticks = (a, b) => [a, a + (b - a) / 2, b];
  const fmt = (v) => Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v !== 0) ? v.toExponential(0) : +v.toPrecision(3);
  let extra = "";
  if (P.band) {
    const [ba, bb] = P.band.map(ev);
    if (Number.isFinite(ba) && Number.isFinite(bb)) {
      extra += `<rect class="lp-band" x="${X(Math.max(x0, Math.min(ba, bb)))}" y="${T}"
        width="${Math.max(0, X(Math.min(x1, Math.max(ba, bb))) - X(Math.max(x0, Math.min(ba, bb))))}" height="${H - T - B}"/>`;
    }
  }
  if (P.hline != null) extra += `<line class="lp-h" x1="${L}" x2="${W - R}" y1="${Y(P.hline)}" y2="${Y(P.hline)}"/>`;
  if (P.marker) {
    const mx = ev(P.marker);
    if (Number.isFinite(mx) && mx >= x0 && mx <= x1) {
      let my; try { my = f(mx, ...Object.values(varVals)); } catch { my = NaN; }
      extra += `<line class="lp-m" x1="${X(mx)}" x2="${X(mx)}" y1="${T}" y2="${H - B}"/>`;
      if (Number.isFinite(my)) extra += `<circle class="lp-dot" cx="${X(mx)}" cy="${Y(my)}" r="4"/>
        <text class="lp-read" x="${Math.min(W - R - 4, X(mx) + 6)}" y="${Math.max(T + 10, Y(my) - 6)}"
          text-anchor="${X(mx) > W - 80 ? "end" : "start"}">${fmt(my)}</text>`;
    }
  }
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="lp">
    ${ticks(y0, y1).map((t) => `<line class="lp-grid" x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}"/>
      <text class="lp-tk" x="${L - 4}" y="${Y(t) + 3}" text-anchor="end">${fmt(t)}</text>`).join("")}
    ${ticks(x0, x1).map((t) => `<text class="lp-tk" x="${X(t)}" y="${H - B + 12}" text-anchor="middle">${fmt(t)}</text>`).join("")}
    ${extra}
    <path class="lp-curve" d="${path}"/>
    <text class="lp-lab" x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle">${escapeHtml(P.xlabel || "x")}</text>
    <text class="lp-lab" transform="translate(10 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${escapeHtml(P.ylabel || "")}</text>
  </svg>
  <div class="lp-cap">${mdInline(P.caption || "theory, from the circuit's current parameters")}</div>`;
  renderMath(box.querySelector(".lp-cap"));
}

// ---------------------------------------------------------------------------
// canvas spotlight: dim everything but the slide's parts, ring + label them
// ---------------------------------------------------------------------------
function learnLayer() {
  let g = document.getElementById("layer-learn");
  if (!g) {
    g = document.createElementNS(svg.namespaceURI, "g");
    g.id = "layer-learn";
    g.style.pointerEvents = "none";
    el("viewport").appendChild(g);
  }
  return g;
}
function clearSpotlight() {
  svg.classList.remove("spotlight");
  learnLayer().innerHTML = "";
}

// world-space bounding box of an instance's drawn group (rotation-proof)
function instBox(id) {
  const g = el("layer-comps").querySelector(`g[data-id="${CSS.escape(id)}"]`);
  if (!g) return null;
  const r = g.getBoundingClientRect(), s = svg.getBoundingClientRect();
  return { x: (r.left - s.left - view.x) / view.k, y: (r.top - s.top - view.y) / view.k,
           w: r.width / view.k, h: r.height / view.k };
}

window.learnAfterRender = function learnAfterRender() {
  // also keep a live theory plot in step with inspector edits
  if (lesson) schedulePlot();
  const editing = !lesson && window.pfEditor?.active();
  if (editing) window.pfEditor.afterRender();    // pick mode may toggle focus first
  const ed = editing ? window.pfEditor.focusInfo() : null;
  if (!(lesson && onLessonTab()) && !(ed && ed.onTab)) { clearSpotlight(); return; }
  const focus = normFocus(ed ? ed.focus : lesson.doc.slides[lesson.slide].focus);
  const ids = Object.keys(focus).filter((id) => state.instances[id]);
  const layer = learnLayer();
  layer.innerHTML = "";
  svg.classList.toggle("spotlight", ids.length > 0);
  el("layer-comps").querySelectorAll("g[data-id]").forEach((g) =>
    g.classList.toggle("spot", ids.includes(g.dataset.id)));
  const placed = [];   // callout rects so far: later ones dodge earlier ones
  const hits = (r) => placed.some((q) => r.x < q.x + q.w + 6 && q.x < r.x + r.w + 6 &&
                                         r.y < q.y + q.h + 4 && q.y < r.y + r.h + 4);
  for (const id of ids) {
    const b = instBox(id);
    if (!b) continue;
    const P = 8;
    let html = `<rect class="spot-ring" x="${b.x - P}" y="${b.y - P}" width="${b.w + 2 * P}"
      height="${b.h + 2 * P}" rx="10"/>`;
    const text = focus[id];
    if (text) {
      const w = Math.min(260, 14 + text.length * 6.3);
      const lx = b.x + b.w / 2 - w / 2;
      // above the part, else below it, else stacked further up until clear
      const tries = [b.y - P - 26, b.y + b.h + P + 6];
      for (let k = 1; k < 8; k++) tries.push(b.y - P - 26 - 24 * k);
      const ly = tries.find((y) => !hits({ x: lx, y, w, h: 20 })) ?? tries[0];
      placed.push({ x: lx, y: ly, w, h: 20 });
      html += `<g class="spot-tag"><rect x="${lx}" y="${ly}" width="${w}" height="20" rx="10"/>
        <text x="${lx + w / 2}" y="${ly + 14}" text-anchor="middle">${escapeHtml(text)}</text></g>`;
    }
    layer.insertAdjacentHTML("beforeend", html);
  }
};

// pan/zoom so the spotlit parts sit in the middle of the canvas
function frameIds(ids) {
  render();
  const boxes = ids.map(instBox).filter(Boolean);
  if (!boxes.length) return;
  const x0 = Math.min(...boxes.map((b) => b.x)) - 60, y0 = Math.min(...boxes.map((b) => b.y)) - 70;
  const x1 = Math.max(...boxes.map((b) => b.x + b.w)) + 60, y1 = Math.max(...boxes.map((b) => b.y + b.h)) + 50;
  const r = svg.getBoundingClientRect();
  if (r.width < 60 || r.height < 60) return;
  // never zoom in past 1.3x (a single small part would fill the screen) and
  // keep at least the whole-circuit zoom, so context stays visible
  const k = Math.min(1.3, Math.max(0.3, Math.min(r.width / (x1 - x0), r.height / (y1 - y0)) * 0.9));
  view.k = Math.min(k, Math.max(view.k, 0.3) * 1.6);
  view.x = r.width / 2 - (x0 + x1) / 2 * view.k;
  view.y = r.height / 2 - (y0 + y1) / 2 * view.k;
  render();
}

// ---------------------------------------------------------------------------
// a small markdown subset: ### headings, - lists, > callouts, paragraphs,
// **bold** *em* `code` [link](url); $…$ / $$…$$ left for KaTeX.
// ---------------------------------------------------------------------------
function mdInline(s) {
  const math = [];
  let t = String(s || "").replace(/\$\$[\s\S]+?\$\$|\$[^$\n]+?\$/g, (m) => `\u0000${math.push(m) - 1}\u0000`);
  t = escapeHtml(t)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/(^|[^*])\*([^*\s][^*]*?)\*/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  return t.replace(/\u0000(\d+)\u0000/g, (_, i) => escapeHtml(math[+i]));
}
function md(src) {
  return String(src).trim().split(/\n\s*\n/).map((block) => {
    const lines = block.split("\n");
    if (lines.every((l) => /^\s*[-*] /.test(l))) {
      return `<ul>${lines.map((l) => `<li>${mdInline(l.replace(/^\s*[-*] /, ""))}</li>`).join("")}</ul>`;
    }
    if (lines.every((l) => /^\s*\d+\. /.test(l))) {
      return `<ol>${lines.map((l) => `<li>${mdInline(l.replace(/^\s*\d+\. /, ""))}</li>`).join("")}</ol>`;
    }
    if (/^### /.test(block)) return `<h4>${mdInline(block.slice(4))}</h4>`;
    if (lines.every((l) => /^> ?/.test(l))) {
      return `<blockquote>${mdInline(lines.map((l) => l.replace(/^> ?/, "")).join(" "))}</blockquote>`;
    }
    if (/^\$\$[\s\S]*\$\$$/.test(block.trim())) return `<div class="ls-eq">${escapeHtml(block.trim())}</div>`;
    return `<p>${mdInline(lines.join(" "))}</p>`;
  }).join("");
}

// ---------------------------------------------------------------------------
// keys: ← / → (and PageUp / PageDown, for presentation clickers) page slides
// ---------------------------------------------------------------------------
// capture phase on window, ahead of app.js: Escape here must not also stop a run
window.addEventListener("keydown", (ev) => {
  if (!lesson || lesson.saving || railPanel !== "learn" || document.querySelector("dialog[open]")) return;
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" && document.activeElement.type !== "range") return;
  if (tag === "SELECT" || tag === "TEXTAREA") return;
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
  if (ev.key === "ArrowRight" || ev.key === "PageDown") {
    if (tag === "INPUT") return;                      // a focused slider owns arrows
    ev.preventDefault(); goSlide(lesson.slide + 1);
  } else if (ev.key === "ArrowLeft" || ev.key === "PageUp") {
    if (tag === "INPUT") return;
    ev.preventDefault(); goSlide(lesson.slide - 1);
  } else if (ev.key === "Escape" && document.body.classList.contains("present")) {
    ev.stopImmediatePropagation();
    togglePresent();
  }
}, true);

// the lesson editor (learn-editor.js) builds on these
window.pfLearn = {
  get INDEX() { return INDEX; }, get EXAMPLES() { return EXAMPLES; },
  get canSave() { return canSave; }, get lesson() { return lesson; },
  playLesson, exitLesson, renderLearn, openTestbench, reloadIndex: loadIndexes,
  md, mdInline, measure, paramValue, describeCheck, normFocus, frameIds, railShow,
  STAT_LABEL,
};

loadIndexes();
})();
