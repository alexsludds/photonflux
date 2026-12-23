// Plots, transforms and error rates shared by the guided experiments that draw
// different figures in every chapter. Needs lab-stage.js.

// ---------------- numbers ----------------
function labRandom(seed) {               // mulberry32, uniform in [0, 1)
  return () => {
    seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function labNormals(n, seed) {           // Box-Muller
  const rand = labRandom(seed), out = new Float64Array(n);
  for (let k = 0; k < n; k += 2) {
    const r = Math.sqrt(-2 * Math.log(1 - rand())), a = 2 * Math.PI * rand();
    out[k] = r * Math.cos(a);
    if (k + 1 < n) out[k + 1] = r * Math.sin(a);
  }
  return out;
}
const labRms = a => { let s = 0; for (const x of a) s += x * x; return Math.sqrt(s / a.length); };
const labDb = x => 10 * Math.log10(x);
const labRange = (lo, hi, n) => Array.from({ length: n }, (_, i) => lo + (hi - lo) * i / (n - 1));
const labLogRange = (lo, hi, n) => labRange(Math.log(lo), Math.log(hi), n).map(Math.exp);
// Results by their settings, so that the same design is always the same object.
// `keep` drops all but the last few, for large results.
const labMemo = (fn, keep = Infinity) => {
  const seen = new Map();
  return o => {
    const key = JSON.stringify(Object.entries(o).sort()), out = seen.has(key) ? seen.get(key) : fn(o);
    seen.delete(key);
    seen.set(key, out);
    if (seen.size > keep) seen.delete(seen.keys().next().value);
    return out;
  };
};
// Give `r` a field that is worked out when it is first read.
const labLazy = (r, name, make) => { let v; Object.defineProperty(r, name, { get: () => v ??= make() }); };
// The x where f crosses zero between a and b, by bisection.
function labRoot(f, a, b, turns = 50) {
  const up = f(b) > 0;
  for (let i = 0; i < turns; i++) { const m = (a + b) / 2; if (f(m) > 0 === up) b = m; else a = m; }
  return (a + b) / 2;
}

// In-place complex FFT, length a power of two. `back` is the inverse, with its 1/n.
function labFft(re, im, back) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = (back ? 1 : -1) * Math.sin(2 * Math.PI * i / n); }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1, hop = n / len;
    for (let i = 0; i < n; i += len) for (let k = 0; k < half; k++) {
      const a = i + k, b = a + half, c = cos[k * hop], s = sin[k * hop];
      const x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c;
      re[b] = re[a] - x; im[b] = im[a] - y;
      re[a] += x; im[a] += y;
    }
  }
  if (back) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

// Complex numbers as [re, im], for the few places where speed does not matter.
const labCx = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1]], sub: (a, b) => [a[0] - b[0], a[1] - b[1]],
  mul: (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]],
  div: (a, b) => { const d = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]; },
  exp: a => { const m = Math.exp(a[0]); return [m * Math.cos(a[1]), m * Math.sin(a[1])]; },
  sqrt: a => { const m = Math.hypot(...a), r = Math.sqrt((m + a[0]) / 2); return [r, (a[1] < 0 ? -1 : 1) * Math.sqrt(Math.max(0, (m - a[0]) / 2))]; },
  abs: a => Math.hypot(a[0], a[1]),
};

// Distribution of the intersymbol interference (ISI) that `cursors` add to a PAM4
// sample, on a grid of `n` bins over +-span. Symbols are +-1 and +-1/3. Each cursor
// convolves in four equally likely shifts, split between the two nearest bins.
function labIsi(cursors, span, n = 401) {
  const step = 2 * span / (n - 1);
  let p = new Float64Array(n);
  p[(n - 1) / 2] = 1;
  for (const c of cursors) {
    if (Math.abs(c) < step * .02) continue;
    const q = new Float64Array(n);
    for (const a of [-1, -1 / 3, 1 / 3, 1]) {
      const by = a * c / step, j = Math.floor(by), f = by - j;
      for (let i = 0; i < n; i++) if (p[i] > 1e-15) {
        const at = Math.min(n - 2, Math.max(0, i + j));
        q[at] += p[i] * (1 - f) / 4;
        q[at + 1] += p[i] * f / 4;
      }
    }
    p = q;
  }
  return { p, step, span };
}
// PAM4 bit error rate with Gray coding: exact ISI plus Gaussian noise, the main
// cursor `h0`, and thresholds midway between the levels.
function labPam4Ber(h0, cursors, sigma) {
  if (h0 <= 0) return .5;
  const reach = Math.max(h0, cursors.reduce((s, c) => s + Math.abs(c), 0)) * 1.05, { p, step, span } = labIsi(cursors, reach);
  let s = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > 1e-15) s += p[i] * eqTail((h0 / 3 - (i * step - span)) / sigma);
  return Math.min(.5, .75 * s);          // two sides, 3/4 of them have a neighbour, half of the bits
}

// ---------------- text ----------------
const labTex = (x, digits = 1) => {
  if (!x) return "0";
  const [m, e] = x.toExponential(digits).split("e");
  return `${m}\\times10^{${+e}}`;
};
const labSup = e => String(e).replace("-", "⁻").replace(/\d/g, d => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
const labErr = b => {                    // an error rate for people: 2.4×10⁻⁴
  if (b < 1e-15) return "under 10⁻¹⁵";
  const [m, e] = b.toExponential(1).split("e");
  return `${m}×10${labSup(+e)}`;
};
const labSign = (x, digits = 0) => (x < 0 && +x.toFixed(digits) ? "−" : "") + Math.abs(x).toFixed(digits);
const labTens = (...powers) => powers.map(e => [10 ** e, e ? "10" + labSup(e) : "1"]);    // ticks for a logarithmic axis

// ---------------- plots ----------------
// Round tick values that cover lo..hi.
function labTicks(lo, hi, count = 5) {
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].find(m => m * mag >= raw * .999) * mag;
  const out = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9; k++) out.push(+(k * step).toPrecision(12));
  return out;
}

let labClips = 0;
// Draw one plot into an <svg>. Colours are the names in lab-stage.css: a, b, c, d, ok, bad, ref, ink.
//   x, y     { from, to, log, ticks: [value or [value, text]], name, show(value) }
//   lines    [{ at: [[x, y]], k, dash, wide, thin }]      breaks where y is not finite
//   stems    [{ at, k, base }]    dots [{ x, y, k, r, text }]
//   marks    [{ x or y, k, text }]                        a dashed line across the plot
//   bands    [{ x: [a, b] or y: [a, b], k, o }]           shading, `o` its opacity
//   notes    [{ x, y, text, k, anchor }]
function labPlot(svg, { x, y, lines = [], stems = [], dots = [], marks = [], bands = [], notes = [] }) {
  const W = Math.max(300, svg.clientWidth), H = Math.max(180, svg.clientHeight), box = { l: 56, r: W - 14, t: 16, b: H - 42 }, id = "lk-clip-" + labClips++;
  const scale = (a, from, to) => {
    const [lo, hi] = a.log ? [Math.log(a.from), Math.log(a.to)] : [a.from, a.to];
    return v => from + ((a.log ? Math.log(Math.max(v, 1e-300)) : v) - lo) / (hi - lo) * (to - from);
  };
  const X = scale(x, box.l, box.r), Y = scale(y, box.b, box.t), n1 = v => v.toFixed(1);
  const auto = a => a.ticks || (a.log ? labRange(Math.ceil(Math.log10(a.from) - 1e-9), Math.floor(Math.log10(a.to) + 1e-9),
    Math.floor(Math.log10(a.to) + 1e-9) - Math.ceil(Math.log10(a.from) - 1e-9) + 1).map(e => 10 ** Math.round(e)) : labTicks(a.from, a.to));
  const text = a => auto(a).map(t => Array.isArray(t) ? t : [t, a.show ? a.show(t) : a.log ? (t >= .01 && t < 1e4 ? String(+t.toPrecision(3)) : "10" + labSup(Math.round(Math.log10(t)))) : labSign(t, 9).replace(/\.?0+$/, "")]);
  const path = at => {
    let d = "", on = false;
    for (const [u, v] of at) {
      if (!Number.isFinite(v) || !Number.isFinite(u)) { on = false; continue; }
      d += (on ? "L" : "M") + n1(X(u)) + " " + n1(Math.max(-500, Math.min(H + 500, Y(v))));
      on = true;
    }
    return d;
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = `<clipPath id="${id}"><rect x="${box.l}" y="${box.t}" width="${box.r - box.l}" height="${box.b - box.t}"/></clipPath>
    ${text(y).map(([v, s]) => `<path class="lk-grid" d="M${box.l} ${n1(Y(v))}H${box.r}"/><text x="${box.l - 7}" y="${n1(Y(v) + 4)}" text-anchor="end">${s}</text>`).join("")}
    ${text(x).map(([v, s]) => `<text x="${n1(X(v))}" y="${box.b + 16}" text-anchor="middle">${s}</text>`).join("")}
    <text x="${(box.l + box.r) / 2}" y="${H - 6}" text-anchor="middle">${x.name}</text>
    <text transform="translate(12 ${(box.t + box.b) / 2}) rotate(-90)" text-anchor="middle">${y.name}</text>
    <g clip-path="url(#${id})">
    ${bands.map(b => { const [a, c] = b.x ? b.x.map(X) : [box.l, box.r], [e, f] = b.y ? b.y.map(Y) : [box.b, box.t];
      return `<rect class="lk-band lk-${b.k}" x="${n1(Math.min(a, c))}" y="${n1(Math.min(e, f))}" width="${n1(Math.abs(c - a))}" height="${n1(Math.abs(f - e))}"${b.o === undefined ? "" : ` style="opacity:${b.o.toFixed(2)}"`}/>`; }).join("")}
    ${marks.map(m => `<path class="lk-mark lk-${m.k || "ref"}" d="${m.x !== undefined ? `M${n1(X(m.x))} ${box.t}V${box.b}` : `M${box.l} ${n1(Y(m.y))}H${box.r}`}"/>`).join("")}
    ${lines.map(l => `<path class="lk-line lk-${l.k}${l.dash ? " lk-dash" : ""}${l.wide ? " lk-wide" : ""}${l.thin ? " lk-thin" : ""}" d="${path(l.at)}"/>`).join("")}
    ${stems.map(s => s.at.map(([u, v]) => `<path class="lk-stem lk-${s.k}" d="M${n1(X(u))} ${n1(Y(s.base ?? 0))}V${n1(Y(v))}"/>`).join("")).join("")}
    ${dots.map(d => `<circle class="lk-dot lk-${d.k}" cx="${n1(X(d.x))}" cy="${n1(clamp(Y(d.y), box.t + 4, box.b - 4))}" r="${d.r || 4}"/>`).join("")}</g>
    <path class="rl-axis" d="M${box.l} ${box.t}V${box.b}H${box.r}"/>
    ${marks.filter(m => m.text).map(m => { const u = m.x !== undefined ? X(m.x) : box.r - 4, flip = u > (box.l + box.r) / 2;
      return `<text class="lk-t-${m.k || "ref"}" x="${n1(m.x !== undefined ? u + (flip ? -5 : 5) : u)}" y="${n1(m.x !== undefined ? box.t + 11 : Y(m.y) - 5)}" text-anchor="${flip ? "end" : "start"}">${m.text}</text>`; }).join("")}
    ${dots.filter(d => d.text).map(d => { const u = X(d.x), flip = u > (box.l + box.r) / 2;
      return `<text class="lk-t-${d.k}" x="${n1(u + (flip ? -9 : 9))}" y="${n1(clamp(Y(d.y) - 7, box.t + 10, box.b - 6))}" text-anchor="${flip ? "end" : "start"}">${d.text}</text>`; }).join("")}
    ${notes.map(t => `<text class="lk-t-${t.k || "ref"}" x="${n1(X(t.x))}" y="${n1(Y(t.y))}" text-anchor="${t.anchor || "middle"}">${t.text}</text>`).join("")}`;
}

// A canvas at the screen's resolution. Returns null while it is hidden.
function labCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
  if (!W || !H) return null;
  canvas.width = Math.round(W * ratio);
  canvas.height = Math.round(H * ratio);
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { g, W, H };
}
const LAB_INKS = { a: "110,203,245", b: "255,178,36", c: "243,154,199", d: "185,167,255", ok: "74,222,128", bad: "248,113,113", ink: "255,255,255", ref: "138,138,163" };   // on the dark scope

// Points on the complex plane, +-span, over a grid of the ideal ones.
// sets: [{ at: [[i, q]], k, alpha, size }]
function labCloud(canvas, sets, { span, ideal = [], cuts = [] }) {
  const c = labCanvas(canvas);
  if (!c) return;
  const { g, W, H } = c, S = Math.min(W, H) / 2 / span, X = v => W / 2 + v * S, Y = v => H / 2 - v * S;
  g.strokeStyle = "rgba(138,138,163,.35)";
  for (const v of cuts) { g.beginPath(); g.moveTo(X(v), Y(-span)); g.lineTo(X(v), Y(span)); g.moveTo(X(-span), Y(v)); g.lineTo(X(span), Y(v)); g.stroke(); }
  for (const { at, k, alpha = .35, size = 2 } of sets) {
    g.fillStyle = `rgba(${LAB_INKS[k]},${alpha})`;
    for (const [i, q] of at) g.fillRect(X(i) - size / 2, Y(q) - size / 2, size, size);
  }
  g.strokeStyle = "#fff";
  g.lineWidth = 1.2;
  for (const [i, q] of ideal) { g.beginPath(); g.moveTo(X(i) - 4, Y(q)); g.lineTo(X(i) + 4, Y(q)); g.moveTo(X(i), Y(q) - 4); g.lineTo(X(i), Y(q) + 4); g.stroke(); }
}

// Optional teaching aids for boards with live assumptions. A reference belongs
// to one experiment, since even the meaning of a metric can change by chapter.
function labLesson(lab, stage) {
  const { q } = stage;
  q(".rl-ask").insertAdjacentHTML("beforebegin", `
    <div class="lk-predict"><b>Predict</b> <span></span>
      <div></div><p role="status"></p>
    </div>`);
  q(".rl-say").insertAdjacentHTML("afterend", `
    <div class="lk-hints"><button></button><ol aria-live="polite"></ol></div>
    <div class="lk-takeaway"><b>Takeaway</b> <span></span></div>`);
  q(".rl-stats").insertAdjacentHTML("beforebegin", `
    <div class="lk-context">
      <div><b>Assumptions</b> <span></span></div>
      <div class="lk-tools"><button>Pin reference</button><button hidden>Restore</button><button hidden>Clear</button></div>
      <small hidden></small>
    </div>`);
  const [pin, restore, clear] = q(".lk-tools").children;
  const predict = q(".lk-predict"), hint = q(".lk-hints button"), list = q(".lk-hints ol");
  let session, trial, previous, baseline, reference;
  function pinDesign(s) {
    reference = s && { values: s.values, stats: new Map(lab.stats(s)) };
    pin.textContent = s ? "Replace reference" : "Pin reference";
    restore.hidden = clear.hidden = q(".lk-context small").hidden = !s;
    if (s) q(".lk-context small").textContent = "Pinned · " + lab.chapters[s.chapter].knobs.map(name => {
      const k = lab.knobs[name], value = s.values[name];
      return k.label + " " + (k.show ? k.show(value) : value ? "on" : "off");
    }).join(" · ");
  }
  pin.onclick = () => { pinDesign(stage.state()); compare(); };
  clear.onclick = () => { pinDesign(null); compare(); };
  restore.onclick = () => stage.go(reference.values);
  function compare() {
    for (const cell of q(".rl-stats").children) {
      cell.querySelector(".lk-pinned")?.remove();
      const value = reference?.stats.get(cell.firstElementChild.textContent);
      if (value == null) continue;
      const dd = document.createElement("dd");
      dd.className = "lk-pinned";
      dd.textContent = "Pinned " + value;
      cell.append(dd);
    }
  }
  function start(c) {
    pinDesign(null);
    const nav = q("nav");
    if (nav.scrollWidth > nav.clientWidth) q("nav .on").scrollIntoView({ block: "nearest", inline: "nearest" });
    const [question, correct, other] = c.predict;
    predict.querySelector("span").textContent = question;
    const feedback = predict.querySelector("p"), choices = predict.querySelector("div");
    feedback.textContent = "";
    choices.replaceChildren();
    const answers = [correct, other];
    if (Math.random() < .5) answers.reverse();
    for (const answer of answers) {
      const b = document.createElement("button");
      b.textContent = answer;
      b.onclick = () => {
        for (const option of choices.children) option.setAttribute("aria-pressed", String(option === b));
        feedback.textContent = answer === correct ? "Yes. Test that prediction below." : "Check your reasoning. " + c.hints[0];
      };
      choices.append(b);
    }
    list.replaceChildren();
    hint.hidden = false;
    hint.textContent = "Show a hint";
    hint.onclick = () => {
      const item = document.createElement("li");
      item.textContent = c.hints[list.children.length];
      list.append(item);
      hint.textContent = list.children.length === 1 ? "Show the relation" : "Show a starting value";
      hint.hidden = list.children.length === c.hints.length;
    };
    q(".lk-takeaway span").textContent = c.takeaway;
  }
  return s => {
    const parts = lab.assumptions(s).split(" · ");
    if (trial !== s.tried) {
      baseline = session === s ? previous : null;
      session = s;
      trial = s.tried;
      start(lab.chapters[s.chapter]);
    }
    previous = parts;
    const context = q(".lk-context span");
    context.replaceChildren();
    for (const part of parts) {
      if (context.childNodes.length) context.append(" · ");
      if (baseline && !baseline.includes(part)) {
        const change = document.createElement("strong");
        change.title = "Changed since the previous chapter";
        change.textContent = part;
        context.append(change);
      } else context.append(part);
    }
    q(".lk-hints").hidden = s.met;
    q(".lk-takeaway").hidden = !s.met;
    if (reference) compare();
  };
}

// ---------------- the board ----------------
// A labStage whose plots change with the chapter. On top of labStage's fields:
//   chapters[].beside     two figures side by side instead of stacked
//   chapters[].figs   [{ name, legend: [[k, label]], wide, canvas, draw(element, state) }]
//   stats(state)      [[name, value, note]], up to four
// Part of a figure can set knobs when clicked: give it data-go, the settings as JSON, and data-at, a name that
// finds it again after the redraw.
function labBoard(lab) {
  let shown = null, lesson;
  const stage = labStage({
    ...lab,
    stage: '<dl class="rl-stats"></dl><div class="lk-figs"></div>',
    draw(s, q) {
      const c = lab.chapters[s.chapter], host = q(".lk-figs");
      q(".rl-stats").innerHTML = lab.stats(s).map(([name, value, note]) => `<div><dt>${name}</dt><dd>${value}</dd><dd class="was">${note || ""}</dd></div>`).join("");
      lesson?.(s);
      if (shown !== c) {
        shown = c;
        host.dataset.count = c.figs.length;
        host.classList.toggle("beside", !!c.beside);   // two figures side by side, not one above the other
        host.replaceChildren(...c.figs.map(f => {
          const fig = document.createElement("figure");
          fig.className = (f.wide ? "wide " : "") + (f.canvas ? "scope" : "");
          fig.innerHTML = `<figcaption><b>${f.name}</b>${(f.legend || []).map(([k, t]) => ` <i class="lk-key lk-${k}">${t}</i>`).join("")}</figcaption>
            <div>${f.canvas ? "<canvas></canvas>" : '<svg role="img"></svg>'}</div>`;
          const art = fig.querySelector("svg, canvas");
          art.setAttribute("aria-label", f.name);
          return fig;
        }));
      }
      c.figs.forEach((f, i) => f.draw(host.children[i].querySelector("svg, canvas"), s));
    },
  });
  // The equations get a column of their own, in view while a slider moves.
  stage.q(".rl-body").classList.add("lk-body");
  stage.q(".rl-stage").before(stage.q(".rl-math"));
  const press = e => {
    const part = e.target.closest("[data-go]");
    if (!part || e.type === "keydown" && e.key !== "Enter" && e.key !== " ") return;
    e.preventDefault();
    const { at } = part.dataset;
    stage.go(JSON.parse(part.dataset.go));
    stage.q(`.lk-figs [data-at="${at}"]`)?.focus();
  };
  stage.q(".lk-figs").onclick = stage.q(".lk-figs").onkeydown = press;
  if (lab.assumptions) lesson = labLesson(lab, stage);
  return stage;
}
