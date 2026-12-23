// The full-screen stage that guided experiments share: chapters with sliders,
// questions, goals and messages on the left, the lab's own plots on the right.

const LAB_OSR = 32;                      // waveform samples per UI in every lab

// Round down, so a value just short of its target never reads as meeting it.
const labFloor = (x, digits) => (Math.floor(x * 10 ** digits + 1e-9) / 10 ** digits).toFixed(digits);
const labPct = x => labFloor(Math.max(0, x) * 100, 0) + "%";
const labMean = a => a.reduce((s, x) => s + x, 0) / a.length;
const labText = s => s.replace(/\s+/g, " ").trim();

// Fold a record into a two-UI eye with its sampling instant in the middle.
// Overlaps add up, so the paths most symbols take glow brightest.
// `eyes` marks openings at that instant: [{ top, bottom, open, cut, label }].
// `back` is a picture to stretch over the canvas first.
function labDrawEye(canvas, v, phase, [lo, hi], rgb, eyes = [], glow = .13, back) {
  const ratio = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
  if (!W || !H) return;
  if (canvas.width !== Math.round(W * ratio)) canvas.width = Math.round(W * ratio);
  if (canvas.height !== Math.round(H * ratio)) canvas.height = Math.round(H * ratio);
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, W, H);
  if (back) g.drawImage(back, 0, 0, W, H);
  const y = a => H - (a - lo) / (hi - lo) * H;
  g.globalCompositeOperation = "lighter";
  g.strokeStyle = `rgba(${rgb},${glow})`;
  g.lineWidth = 1.4;
  for (let c = LAB_OSR + phase; c + LAB_OSR < v.length; c += LAB_OSR) {
    g.beginPath();
    for (let i = Math.ceil(c - LAB_OSR); i <= c + LAB_OSR; i++) g.lineTo((i - c + LAB_OSR) / (2 * LAB_OSR) * W, y(v[i]));
    g.stroke();
  }
  g.globalCompositeOperation = "source-over";
  g.font = "600 14px -apple-system, 'Segoe UI', sans-serif";
  g.textBaseline = "middle";
  g.lineWidth = 2;
  for (const eye of eyes) {
    const open = eye.open >= .01, x = W / 2, color = open ? "#4ade80" : "#f87171";
    const a = open ? y(eye.top) : y(eye.cut) - 12, b = open ? y(eye.bottom) : y(eye.cut) + 12;
    g.strokeStyle = color;
    g.beginPath();
    g.moveTo(x, a); g.lineTo(x, b);
    for (const end of [a, b]) { g.moveTo(x - 7, end); g.lineTo(x + 7, end); }
    g.stroke();
    const label = open ? eye.label ?? labPct(eye.open) + " open" : "Closed";
    if (!label) continue;
    g.fillStyle = "#12121ad9";
    g.fillRect(x + 12, (a + b) / 2 - 11, g.measureText(label).width + 12, 22);
    g.fillStyle = color;
    g.fillText(label, x + 18, (a + b) / 2);
  }
}

// lab = {
//   id, title, about              dialog id, heading, "What this includes" text
//   knobs: { name: { label, values, show(v) } }      values [false, true] make a switch, which needs no show.
//                                  hidden: true for one that the figures set, through data-go
//   chapters: [{ name, start: {knob: value}, knobs: [names], text, ask,
//                answers: [[label, reply(state), right]], goal(state) -> [met, message],
//                spec(state) -> [[ok, what, got]], math(state) -> HTML with TeX in $ or $$,
//                derive     where the equations come from, in the same form, below them,
//                edit: true to offer the editor here as in the last chapter }]
//   stage, extra                  HTML of the plots, and of a block above the buttons
//   run(values) -> result         measured design; the same object for the same values
//   draw(state, q)                redraw everything after a change or a resize
//   edit(state)                   open the current design in the editor. Leave it out if there is none
// }
// state = { now, values, chapter, last, met, solved, answered, base, tried, found, revealed }      solved stays true once the goal was met
function labStage(lab) {
  const typeset = (at, html) => {
    at.innerHTML = html;
    renderMathInElement(at, { throwOnError: false, delimiters: [{ left: "$$", right: "$$", display: true }, { left: "$", right: "$", display: false }] });
  };
  const { chapters, knobs } = lab, last = chapters.length - 1, isSwitch = k => k.values[0] === false;
  const box = document.createElement("dialog");
  box.id = lab.id;
  box.className = "lab-stage";
  box.setAttribute("aria-labelledby", lab.id + "-title");
  box.innerHTML = `
    <header><h2 id="${lab.id}-title">${lab.title}</h2><nav aria-label="Chapters"></nav>
      <button class="rl-close">Close</button></header>
    <div class="rl-body">
      <section class="rl-side">
        <h3></h3><p class="rl-text"></p><p class="rl-ask"></p><div class="rl-answers"></div>
        ${Object.entries(knobs).map(([name, k]) => `<label class="rl-knob" data-knob="${name}">${isSwitch(k)
          ? `<span>${k.label}<input type="checkbox" role="switch"></span>`
          : `<span>${k.label}<output></output></span><input type="range" min="0" max="${k.values.length - 1}">`}</label>`).join("")}
        <ul class="rl-spec"></ul><p class="rl-say" role="status"></p>${lab.extra || ""}
        <div class="rl-go"><button class="rl-next">Next</button><button class="rl-edit">Open this design in the editor</button></div>
        <div class="rl-math"><div class="rl-now"></div><details class="rl-derive" open><summary>Derivation</summary><div></div></details></div>
        <details><summary>What this includes</summary><p>${lab.about}</p></details>
      </section>
      <section class="rl-stage">${lab.stage}</section>
    </div>`;
  document.body.append(box);
  const q = s => box.querySelector(s), knob = name => q(`[data-knob="${name}"]`);
  let s = null, done = new Set(), reply = null, fresh = false, frame = 0, moved = {};

  function go(values) {
    fresh = false;
    s.values = { ...s.values, ...values };
    s.now = lab.run(s.values);
    s.base ||= s.now;
    s.found.add(s.now);
    s.tried.add(s.now);
    update();
  }
  function update() {
    const c = chapters[s.chapter], [met, message] = c.goal(s);
    s.met = met;
    if (met) done.add(s.chapter);
    s.solved = done.has(s.chapter);
    if (met && s.last) s.revealed = true;
    for (const [i, b] of [...q("nav").children].entries()) {
      b.classList.toggle("on", i === s.chapter);
      b.classList.toggle("done", done.has(i));
      if (i === s.chapter) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current");
    }
    for (const [name, k] of Object.entries(knobs)) {
      const input = knob(name).querySelector("input");
      if (isSwitch(k)) { input.checked = s.values[name]; continue; }
      knob(name).querySelector("output").textContent = k.show(s.values[name]);
      input.value = k.values.indexOf(s.values[name]);
    }
    q(".rl-spec").innerHTML = (c.spec?.(s) || []).map(([ok, what, got]) =>
      `<li class="${ok ? "ok" : ""}"><span>${ok ? "✓" : "✗"} ${what}</span><b>${got}</b></li>`).join("");
    q(".rl-math").hidden = !c.math;
    if (c.math) typeset(q(".rl-now"), c.math(s));
    q(".rl-say").textContent = labText(fresh && !met && reply(s) || message || reply?.(s) || "");
    q(".rl-say").classList.toggle("met", met);
    q(".rl-next").hidden = s.last || !done.has(s.chapter);
    q(".rl-edit").hidden = !lab.edit || !(s.last || c.edit);
    lab.draw(s, q);
  }
  function enter(i) {
    cancelAnimationFrame(frame);
    moved = {};
    const c = chapters[i];
    Object.assign(s, { chapter: i, last: i === last, tried: new Set(), answered: false });
    reply = null;
    q("h3").textContent = c.name;
    q(".rl-derive").hidden = !c.derive;
    typeset(q(".rl-derive div"), c.derive || "");
    q(".rl-text").textContent = labText(c.text);
    q(".rl-ask").textContent = c.ask;
    for (const pane of box.querySelectorAll(".rl-body, .rl-side, .rl-math, .rl-stage")) pane.scrollTop = 0;
    for (const name of Object.keys(knobs)) knob(name).hidden = knobs[name].hidden || !c.knobs.includes(name);
    q(".rl-answers").replaceChildren(...(c.answers || []).map(([label, answer, right]) => {
      const b = document.createElement("button");
      b.textContent = label;
      b.onclick = () => {
        b.classList.add(right ? "right" : "wrong");
        s.answered ||= !!right;
        fresh = true;                      // an answer just given comes before the message about the settings
        reply = answer;                    // read again after every change, so it always fits the run on screen
        update();
      };
      return b;
    }));
    go(c.start);
  }

  chapters.forEach((c, i) => {
    const b = document.createElement("button");
    b.textContent = `${i + 1}. ${c.name}`;
    b.onclick = () => enter(i);
    q("nav").append(b);
  });
  for (const [name, k] of Object.entries(knobs)) {
    knob(name).querySelector("input").oninput = e => {
      const value = isSwitch(k) ? e.target.checked : k.values[e.target.value];
      moved[name] = value;
      cancelAnimationFrame(frame);       // a fast drag only solves its latest position
      frame = requestAnimationFrame(() => { const values = moved; moved = {}; go(values); });
    };
  }
  q(".rl-next").onclick = () => enter(s.chapter + 1);
  q(".rl-close").onclick = () => box.close();
  q(".rl-edit").onclick = () => { box.close(); lab.edit(s); };
  new ResizeObserver(() => { if (box.open && s) lab.draw(s, q); }).observe(q(".rl-stage"));

  return {
    q, go, state: () => s,
    open() {
      s = { values: {}, found: new Set(), revealed: false };
      done = new Set();
      box.showModal();
      enter(0);
    },
  };
}
