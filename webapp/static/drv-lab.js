// "Twice the supply": a full-screen lab on a stacked-cascode driver in SKY130 that gives a
// ring modulator 3.6 V from transistors made for 1.8 V.
//
// Every setting runs a transient of the output stage and its predrivers, 64 bits long, from
// charge-conserving BSIM4 tables. tests/test_drv_lab.py holds it to the circuit solver.
// Needs lab-stage.js, lab-kit.js, mrm-lab.js (mrRing), fet-lab.js and amp-lab.js (amUnit).

const DR = { baud: 16e9, bits: 64, skip: 4, edge: 20e-12, cl: 34e-15, pn: 3, modelMax: 1.95, core: FET_VDD, ring: { kb: .07, kd: 0, radius: 7.5 } };
const DR_UI = 1 / DR.baud, DR_BITS = (() => { const r = labRandom(3); return Array.from({ length: DR.bits }, () => r() < .5 ? 0 : 1); })();
// The data as a voltage on 32 samples per bit, `late` bits after the reference.
const drWave = (lo, hi, late) => Float64Array.from({ length: DR.bits * LAB_OSR }, (_, i) => {
  const t = i / LAB_OSR - late, k = Math.floor(t), f = Math.min(1, (t - k) / (DR.edge * DR.baud)), a = DR_BITS[(k + DR.bits) % DR.bits], b = DR_BITS[(k - 1 + DR.bits) % DR.bits];
  return lo + (hi - lo) * (b + (a - b) * f);
});

// The circuit. Nodes: gl, gh (gates of the outer transistors), mn, mp (between the stacked ones), out.
//   stack    two transistors each way, or a plain inverter
//   vh       supply      vc   how far the cascode gates move away from equal shares, toward the output
//   w, kc    width of the lower NFET [um], and the cascodes' width against the outer ones; PFETs are 3 times wider
//   fan      driver width over predriver width       late   delay of the upper path [bits]
function drCircuit({ stack, vh, vc, w, kc, fan }) {
  const p = DR.pn, small = w / fan, low = stack ? DR.core : vh, base = stack ? vh - DR.core : 0, inv = (kind, d, g, s, width) => ({ kind, w: width, d, g, s, b: s });
  const source = { vn: DR.core + vc, vp: vh - DR.core - vc, vh, v1: low, vl: base, gnd: 0 };
  if (!stack) return { low, base, source, free: ["gl", "out"], fets: [inv("n", "gl", "il", "gnd", small), inv("p", "gl", "il", "vh", p * small), inv("n", "out", "gl", "gnd", w), inv("p", "out", "gl", "vh", p * w)] };
  return { low, base, source, free: ["gl", "gh", "mn", "mp", "out"], fets: [
    inv("n", "gl", "il", "gnd", small), inv("p", "gl", "il", "v1", p * small), inv("n", "gh", "ih", "vl", p * small), inv("p", "gh", "ih", "vh", p * p * small),
    inv("n", "mn", "gl", "gnd", w), { kind: "n", w: w * kc, d: "out", g: "vn", s: "mn", b: "gnd" }, inv("p", "mp", "gh", "vh", p * w), { kind: "p", w: p * w * kc, d: "out", g: "vp", s: "mp", b: "vh" }] };
}
const DR_LOAD = [{ c: DR.cl, a: "out", b: "gnd" }];
// Voltages while the output rests high (1) or low (0).
const drRest = labMemo(({ stack, vh, vc, w, kc, fan, bit }) => {
  const c = drCircuit({ stack, vh, vc, w, kc, fan }), up = !!bit;
  const r = fetTransient({ free: c.free, source: { ...c.source, il: up ? c.low : 0, ih: up ? vh : c.base }, fets: c.fets, parts: DR_LOAD, start: { gl: up ? 0 : c.low, gh: up ? c.base : vh, mn: up ? 1 : 0, mp: up ? vh : vh - 1, out: up ? vh : 0 }, h: 1e-12, steps: 1 });
  return Object.fromEntries(Object.entries(r.v).map(([k, v]) => [k, v[0]]));
});
const drRun = labMemo(o => {
  const c = drCircuit(o), n = DR.bits * LAB_OSR, h = DR_UI / LAB_OSR, from = DR.skip * LAB_OSR;
  const r = fetTransient({ free: c.free, source: { ...c.source, il: drWave(0, c.low, 0), ih: drWave(c.base, o.vh, o.late) }, fets: c.fets, parts: DR_LOAD, start: { gl: c.low / 2, gh: o.vh - c.low / 2, mn: .5, mp: o.vh - .5, out: o.vh / 2 }, h, steps: n });
  const v = { ...r.v }, zero = new Float64Array(n);
  if (!o.stack) Object.assign(v, { mn: v.out, mp: v.out, gh: v.gl });
  const across = (a, b) => v[a].map((x, i) => x - v[b][i]), worst = a => { let m = 0; for (let i = from; i < n; i++) m = Math.max(m, Math.abs(a[i])); return m; };
  // Drain-source voltage of each transistor, bottom to top, and separate gate-source and gate-drain peaks of the output devices.
  const vds = o.stack ? [across("mn", "gnd"), across("out", "mn"), across("mp", "out"), across("vh", "mp")] : [across("out", "gnd"), zero, zero, across("vh", "out")];
  const peaks = vds.map(worst), output = c.fets.slice(o.stack ? -4 : -2);
  const gatePeak = terminal => Math.max(...output.map(m => worst(across(m.g, m[terminal]))));
  const gs = gatePeak("s"), gd = gatePeak("d"), gate = Math.max(gs, gd);
  let over = 0;
  for (let i = from; i < n; i++) if (vds.some(a => Math.abs(a[i]) > DR.modelMax)) over++;
  let eye = -9, low = 0, phase = 0;
  for (let p = 0; p < 2 * LAB_OSR; p++) {
    let one = 9, two = -9;
    for (let k = DR.skip; k < DR.bits - 3; k++) { const x = v.out[k * LAB_OSR + p]; if (DR_BITS[k]) one = Math.min(one, x); else two = Math.max(two, x); }
    if (one - two > eye) { eye = one - two; low = two; phase = p; }
  }
  const work = k => { const f = r.flow(k); let s = 0; for (let i = from; i < n; i++) s += f[i] * v[k][i]; return s * h / (DR.bits - DR.skip); };
  const main = o.stack ? work("vh") + work("v1") + work("vl") : work("vh"), eyeV = Math.max(0, eye);
  return { o, good: r.good, v, vds, peaks, gs, gd, gate, peak: Math.max(...peaks), stress: Math.max(gate, ...peaks), over: over / (n - from), eye: eyeV, low, phase, joule: main, light: drLight(eyeV), rest: o.stack ? [drRest({ stack: true, vh: o.vh, vc: o.vc, w: o.w, kc: o.kc, fan: o.fan, bit: 0 }), drRest({ stack: true, vh: o.vh, vc: o.vc, w: o.w, kc: o.kc, fan: o.fan, bit: 1 })] : null };
}, 120);
// What a ring makes of a voltage swing: the difference in transmission, at the best laser wavelength.
const drRing = labMemo(() => mrRing(DR.ring));
const drLight = volts => {
  const ring = drRing({}), move = volts * MR_RING.dl_dv_pm;
  let best = { oma: 0, lock: 0 };
  for (let lock = 0; lock <= 300; lock += 2) { const a = ring.through(lock), b = ring.through(lock - move), oma = Math.abs(b - a); if (oma > best.oma) best = { oma, lock, a, b, move }; }
  return best;
};

// ---------------- the lab ----------------
const drSkew = late => `${labSign(late * DR_UI * 1e12, 2)} ps`;
const DR_KNOBS = {
  one: { label: "Supply", values: labRange(1.5, 3.6, 22).map(v => +v.toFixed(1)), show: v => `${v.toFixed(1)} V` },
  vh: { label: "Supply", values: labRange(2.4, 3.6, 13).map(v => +v.toFixed(1)), show: v => `${v.toFixed(1)} V` },
  bit: { label: "Output rests high", values: [false, true] },
  vc: { label: "Cascode gates, toward output", values: labRange(-.2, .6, 17).map(v => +v.toFixed(2)), show: v => `${labSign(v * 1e3)} mV` },
  w: { label: "Driver width", values: [5, 7.5, 10, 15, 20, 30, 40, 60], show: v => `${v} µm` },
  kc: { label: "Cascode over outer width", values: [.5, .75, 1, 1.25, 1.5, 2, 3], show: v => `${v}×` },
  fan: { label: "Driver over predriver", values: [1.5, 2, 3, 4, 5, 6, 8, 10], show: v => `${v}×` },
  late: { label: "Upper path arrives late by", values: labRange(-.4, .4, 9).map(v => +v.toFixed(1)), show: drSkew },
};
const drGo = o => drRun(o.stack ? o : { ...o, vh: o.one });
const DR_START = { stack: true, one: 1.8, vh: 3.6, bit: false, vc: 0, w: 20, kc: 1, fan: 3, late: 0 };
const DR_LAST = { oma: .58, vds: 2.3, gate: 2.2, joule: 400e-15 };
const drV = (x, d = 2) => `${labSign(x, d)} V`, drFj = x => `${Math.round(x * 1e15)} fJ`, DR_NAMES = ["M1", "M2", "M3", "M4"];
const drWorst = r => DR_NAMES[r.peaks.indexOf(Math.max(...r.peaks))];
// Drain-source voltages at rest, bottom to top.
const drShares = (r, bit) => { const v = r.rest[bit ? 1 : 0]; return [v.mn, v.out - v.mn, v.mp - v.out, r.o.vh - v.mp].map(x => Math.max(0, x)); };
const drRestWorst = r => Math.max(...drShares(r, 0), ...drShares(r, 1));

const drDcGate = (r, bit) => {
  const v = r.rest[+bit], g = [v.gl, v.vn, v.vp, v.gh];
  const delta = nodes => nodes.map((x, i) => Math.abs(g[i] - x));
  return { gs: delta([0, v.mn, v.mp, r.o.vh]), gd: delta([v.mn, v.out, v.out, v.mp]) };
};

const DR_BY_V = { from: 0, to: 3.8, name: "Volts" };
const drFigEye = { name: "Eye at the ring", canvas: true,
  draw(canvas, { now: r }) {
    const v = r.v.out.subarray(DR.skip * LAB_OSR), mid = r.o.vh / 2;
    labDrawEye(canvas, v, r.phase % LAB_OSR, [-.3, r.o.vh + .3], LAB_INKS.a, [{ top: r.low + r.eye, bottom: r.low, open: r.eye / r.o.vh, cut: mid, label: drV(r.eye) }], .16);
  } };
// A few bits of any of the nodes.
const DR_SPAN = [18, 27];
const drTrace = a => { const p = []; for (let i = DR_SPAN[0] * LAB_OSR; i <= DR_SPAN[1] * LAB_OSR; i++) p.push([i / LAB_OSR - DR_SPAN[0], a[i]]); return p; }, DR_BY_BIT = { from: 0, to: DR_SPAN[1] - DR_SPAN[0], name: "Time (bits of 62.5 ps)" };
const drFigNodes = { name: "Output, and the nodes inside the stack", wide: true, legend: [["a", "output"], ["c", "between M1 and M2"], ["d", "between M3 and M4"]],
  draw(svg, { now: r }) { labPlot(svg, { x: DR_BY_BIT, y: { from: -.2, to: 3.9, name: "Volts" }, lines: [...r.o.stack ? [{ at: drTrace(r.v.mn), k: "c" }, { at: drTrace(r.v.mp), k: "d" }] : [], { at: drTrace(r.v.out), k: "a", wide: true }] }); } };
const drFigGates = { name: "Gates of M1 and M4", wide: true, legend: [["c", "lower path, M1"], ["d", "upper path, M4"], ["a", "output"]],
  draw(svg, { now: r }) { labPlot(svg, { x: DR_BY_BIT, y: { from: -.3, to: 3.9, name: "Volts" }, lines: [{ at: drTrace(r.v.out), k: "a", thin: true }, { at: drTrace(r.v.gl), k: "c", wide: true }, { at: drTrace(r.v.gh), k: "d", wide: true }] }); } };
const drFigStress = { name: "Drain-source voltage of the cascodes", wide: true, legend: [["a", "M2"], ["b", "M3"], ["bad", "1.95 V model bound"]],
  draw(svg, { now: r }) { labPlot(svg, { x: DR_BY_BIT, y: { from: 0, to: 3.6, name: "Volts" }, marks: [{ y: DR.modelMax, k: "bad", text: "1.95 V" }], lines: [{ at: drTrace(r.vds[1]), k: "a", wide: true }, { at: drTrace(r.vds[2]), k: "b", wide: true }] }); } };
const drFigPeaks = { name: "Peak |VDS| by device", legend: [["a", "while switching"], ["ink", "at rest"], ["bad", "1.95 V model bound"]],
  draw(svg, { now: r }) {
    const one = !r.o.stack, spots = one ? [[1, r.peaks[0], r.o.vh, "NFET"], [2, r.peaks[3], r.o.vh, "PFET"]] : DR_NAMES.map((n, i) => [i + 1, r.peaks[i], Math.max(drShares(r, 0)[i], drShares(r, 1)[i]), n]);
    labPlot(svg, { x: { from: .4, to: spots.length + .6, ticks: spots.map(s => [s[0], s[3]]), name: "" }, y: DR_BY_V, marks: [{ y: DR.modelMax, k: "bad", text: "1.95 V" }],
      bands: spots.map(s => ({ x: [s[0] - .28, s[0] + .28], y: [0, s[1]], k: s[1] > DR.modelMax ? "bad" : "a", o: .35 })), dots: spots.map(s => ({ x: s[0], y: s[2], k: "ink", r: 4 })), notes: spots.map(s => ({ x: s[0], y: s[1] + .08, text: s[1].toFixed(2), k: s[1] > DR.modelMax ? "bad" : "a" })) });
  } };
const drFigShares = { name: "DC |VDS| by device", legend: [["a", "output low"], ["b", "output high"], ["bad", "1.95 V model bound"]],
  draw(svg, { now: r }) {
    const low = drShares(r, 0), high = drShares(r, 1);
    labPlot(svg, { x: { from: .4, to: 4.6, ticks: DR_NAMES.map((n, i) => [i + 1, n]), name: "" }, y: { from: 0, to: 2.8, name: "Volts" }, marks: [{ y: DR.modelMax, k: "bad", text: "1.95 V" }],
      bands: DR_NAMES.flatMap((n, i) => [{ x: [i + .7, i + .98], y: [0, low[i]], k: low[i] > DR.modelMax ? "bad" : "a", o: r.o.bit ? .15 : .45 }, { x: [i + 1.02, i + 1.3], y: [0, high[i]], k: high[i] > DR.modelMax ? "bad" : "b", o: r.o.bit ? .45 : .15 }]) });
  } };
const drFigStack = { name: "DC terminal voltages, magnitudes in V",
  draw(svg, { now: r }) {
    const { line, fet, gnd, rail, dot, text } = fetArt, v = r.rest[r.o.bit ? 1 : 0], x = 170, on = [!r.o.bit, !r.o.bit, r.o.bit, r.o.bit], y = [198, 142, 72, 16], d = [], k = i => on[i] ? "ok" : "ref";
    const gate = [v.gl, v.vn, v.vp, v.gh], vds = drShares(r, r.o.bit), { gs, gd } = drDcGate(r, r.o.bit);
    for (let i = 0; i < 4; i++) {
      d.push(fet(x, y[i], k(i), i > 1), text(x - 40, y[i] + 29, `Gate ${gate[i].toFixed(2)} V`, "ref", "end"), text(x + 12, y[i] + 28, DR_NAMES[i], k(i)));
      for (const [j, label, value] of [[0, "VDS", vds[i]], [1, "VGS", gs[i]], [2, "VGD", gd[i]]])
        d.push(text(x + 43, y[i] + 13 + 14 * j, `${label}  ${value.toFixed(2)}`, value > DR.modelMax ? "bad" : "ref"));
    }
    d.push(rail(x, 12), line([x, 12], [x, 16]), text(x + 16, 13, `${r.o.vh.toFixed(1)} V`), line([x, 66], [x, 72]), line([x, 122], [x, 142]), line([x, 192], [x, 198]), gnd(x, 250), line([x, 248], [x, 250]));
    d.push(dot(x, 132), line([x, 132], [x + 100, 132]), text(x + 104, 136, `${v.out.toFixed(2)} V`, "a"), text(x - 8, 197, `${v.mn.toFixed(2)} V`, "c", "end"), text(x - 8, 71, `${v.mp.toFixed(2)} V`, "d", "end"));
    fetDraw(svg, d, "0 0 340 264");
  } };
const drFigOne = { name: "The circuit", wide: true,
  draw(svg, { now: r }) {
    const { line, fet, cap, gnd, rail, dot, text } = fetArt, d = [], x = 250, mid = 92, v = `${r.o.vh.toFixed(1)} V`;
    d.push(text(12, mid + 4, "16 Gb/s", "b"), line([62, mid], [90, mid]), `<path class="fa-p lk-ink" d="M90 ${mid - 20}v40L126 ${mid}zM126 ${mid}a4 4 0 1 0 8 0a4 4 0 1 0 -8 0"/>`, text(108, mid + 36, "predriver", "ref", "middle"));
    d.push(line([134, mid], [190, mid]), dot(190, mid), line([190, 55], [190, 129]), line([190, 55], [x - 34, 55]), line([190, 129], [x - 34, 129]), fet(x, 30, "d", true), fet(x, 104, "a"), rail(x, 24), line([x, 24], [x, 30]), text(x + 16, 28, `supply, ${v}`), line([x, 80], [x, 104]), gnd(x, 154));
    d.push(text(x + 10, 60, `PFET, ${3 * r.o.w} µm`, "d"), text(x + 10, 134, `NFET, ${r.o.w} µm`, "a"), dot(x, mid), line([x, mid], [430, mid]), dot(372, mid), cap(372, mid), gnd(372, mid + 34), text(386, mid + 22, "34 fF"));
    d.push(`<circle class="fa-p lk-ok" cx="456" cy="${mid}" r="26"/>`, `<path class="fa-p lk-b" d="M420 ${mid - 32}h130m-6 -5l6 5l-6 5"/>`, text(456, mid + 4, "ring", "ok", "middle"), text(420, mid - 40, "laser", "b"), text(550, mid - 40, "modulated", "b", "end"));
    fetDraw(svg, d, "0 0 570 170");
  } };
const drFigRing = { name: "What the ring makes of it", legend: [["b", "one"], ["d", "zero"], ["ok", "laser"]],
  draw(svg, { now: r }) {
    const ring = drRing({}), L = r.light, at = by => labRange(-150, 300, 181).map(pm => [pm, ring.through(pm - by)]);
    labPlot(svg, { x: { from: -150, to: 300, name: "Laser detuning (pm)" }, y: { from: 0, to: 1.05, name: "Light passed" }, marks: [{ x: L.lock, k: "ok", text: `${L.lock} pm` }], lines: [{ at: at(0), k: "d", wide: true }, { at: at(L.move || 0), k: "b", wide: true }], dots: L.oma ? [{ x: L.lock, y: L.a, k: "ink", r: 5 }, { x: L.lock, y: L.b, k: "ink", r: 5 }] : [],
      notes: [{ x: 288, anchor: "end", y: .12, text: `ΔT = ${L.oma.toFixed(2)}`, k: "ok" }] });
  } };
const drFigOma = { name: "Light against swing", legend: [["ok", "the ring"], ["ink", "now"]],
  draw(svg, { now: r }) { labPlot(svg, { x: { from: 0, to: 3.8, name: "Swing (V)" }, y: { from: 0, to: 1, name: "Modulated share of the light" }, lines: [{ at: labRange(.1, 3.8, 38).map(v => [v, drLight(v).oma]), k: "ok" }], dots: [{ x: r.eye, y: r.light.oma, k: "ink", r: 6 }] }); } };
const drFigCost = { name: "Eye against energy", legend: [["a", "tried"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now;
    labPlot(svg, { x: { from: 50, to: 1500, log: true, ticks: [50, 100, 200, 500, 1000], name: "Energy per bit (fJ)" }, y: { from: 0, to: 3.8, name: "Eye (V)" }, dots: [...[...s.tried].map(q => ({ x: q.joule * 1e15, y: q.eye, k: "a", r: 3 })), { x: r.joule * 1e15, y: r.eye, k: "ink", r: 6 }] });
  } };

const DR_CHAPTERS = [
  {
    name: "One inverter", start: { ...DR_START, stack: false }, knobs: ["one"],
    predict: ["When an inverter holds its output high, which device sees the supply across its drain and source?", "The off NFET", "The conducting PFET"],
    hints: ["Follow the path from the high output to ground.", "At rest |VDS,off| ≈ VDD. The resonance shift is 45 pm per volt of eye opening.", "Compare 1.8 V with 2.7 V and read the laser marker."],
    takeaway: "More swing separates the two resonances. The off transistor bears the full supply, so check stress alongside modulation.",
    text: `A ring modulator turns voltage into light: a few volts shift its resonance past the laser. The inverter uses 1.8 V devices. Simulate a 16 Gb/s waveform into the
      34 fF of a ring and its pad. Turn up the supply and watch the light.`,
    math: ({ now: r }) => String.raw`<p>The resonance moves by 45 pm per volt and is about 210 pm wide, so</p>
      $$\Delta\lambda=45\ \tfrac{\text{pm}}{\text{V}}\cdot${r.eye.toFixed(2)}\ \text{V}=${(45 * r.eye).toFixed(0)}\ \text{pm}$$
      <p>The off device sees the supply across its drain and source. The SKY130 1.8 V SPICE models specify a validity range up to</p>
      $$|V_{DS}|,\,|V_{GS}|\le1.95\ \text{V}$$
      <p>Outside this range the calculation is illustrative. A lifetime prediction needs foundry aging data. Here we optimize sampling time for the electrical eye, then tune the laser for maximum static transmission difference ΔT. The ring has no optical dynamics in this model.</p>`,
    ask: "Raise the supply until 60% of the light is modulated. Then read the voltage across the transistors.",
    goal({ now: r }) { const ok = r.light.oma >= .6; return [ok, ok ? `${Math.round(r.light.oma * 100)}% at ${r.o.vh.toFixed(1)} V, and ${drV(r.peak)} across one device. This exceeds the 1.95 V model range.` : `${Math.round(r.light.oma * 100)}% of the light. ${r.stress > DR.modelMax ? "Already outside the model range." : ""}`]; },
    figs: [drFigOne, drFigEye, drFigRing, drFigPeaks, drFigOma],
  },
  {
    name: "Share the voltage", start: { ...DR_START }, knobs: ["bit", "vc"],
    predict: ["With the output high, what happens to M2’s |VDS| if its gate bias rises?", "It falls", "It rises"],
    hints: ["M2 charges the M1–M2 junction until it barely conducts.", "Vmid ≈ VG2 − VT, so VDS2 ≈ VDDH − Vmid.", "Try +250 mV and inspect both output states."],
    takeaway: "Sharing DC drain voltage can increase gate stress in the opposite state. Inspect every terminal pair.",
    text: `Stack two transistors each way, and each one holds only a part. The outer two, M1 and M4, switch. The inner two, the cascodes M2 and M3, have fixed gates and only pass the current on.
      Check DC drain sharing first. Red VGS and VGD labels flag gate differences over 1.95 V for comparison. The gate checks are separate from this exercise.`,
    math: ({ now: r }) => String.raw`<p>With the output high and M1 off, M2 charges the node below it until it turns itself off:</p>
      $$V_{mid}\approx V_{G2}-V_{T}$$
      <p>so the gate voltage of M2 decides who holds how much:</p>
      $$\begin{aligned}V_{DS1}&=V_{G2}-V_T&&=${drShares(r, 1)[0].toFixed(2)}\ \text{V}\\V_{DS2}&=V_{DDH}-V_{G2}+V_T&&=${drShares(r, 1)[1].toFixed(2)}\ \text{V}\end{aligned}$$
      <p>Equal shares need the gate a threshold above the middle:</p>
      $$V_{G2}=\tfrac12V_{DDH}+V_T$$
      <p>$V_T$ is only about 0.3 V here, because a transistor that leaks away its last nanoamps sits far below its usual threshold.</p>`,
    ask: "View both output states. Keep all four DC |VDS| values at or below 1.95 V in both states.",
    goal(s) {
      const r = s.now, seen = new Set([...s.tried].map(q => !!q.o.bit)), fine = drRestWorst(r) <= DR.modelMax, ok = fine && seen.size > 1;
      return [ok, ok ? `Worst DC |VDS| is ${drV(drRestWorst(r))}. But M2 sees |VGS| = ${drV(drDcGate(r, 0).gs[1])} with the output low. Sharing the drain voltage leaves a gate stress problem.` : fine ? "Good for both, by the bars. Look at the circuit in the other state too." : `${drV(drRestWorst(r))} across one of them. Shift some of it to its neighbour.`];
    },
    figs: [drFigStack, drFigShares],
  },
  {
    name: "Between the levels", start: { ...DR_START, vc: .25 }, knobs: ["w"],
    predict: ["Will doubling the driver width halve the peak across M2?", "No, the internal node can still fall first", "Yes, twice the width halves the voltage"],
    hints: ["Compare the internal and output traces during a falling edge.", "The slope is I/C. VDS2 is the difference between the output and the M1–M2 junction.", "Compare 10 µm and 60 µm at the same bias."],
    takeaway: "A lightly loaded internal node can outrun the output. Peak stress depends on the transient difference between the two.",
    text: "Now send data through the same stack. DC drain sharing passed. Check the same |VDS| during an edge. The bars show the worst that each transistor sees while the output moves.",
    math: ({ now: r }) => String.raw`<p>A one is on the output and M1 turns on. Two nodes have to fall, and they do not fall together:</p>
      $$\frac{dV}{dt}=\frac{I}{C}$$
      <p>The middle node has little capacitance and falls at once. The output has the ring, and waits. For that moment M2 holds almost everything:</p>
      $$V_{DS2}\approx V_{DDH}-V_{mid}\to${r.peaks[1].toFixed(2)}\ \text{V}$$
      <p>It is also when M2 carries its full current. High field and high current together are what makes hot carriers.</p>
      <p>There is a second effect. At rest the middle node reaches its level only by leakage, which takes nanoseconds. A bit lasts 62 ps.</p>`,
    ask: "Try another width. Which event causes the peak across M2?",
    answers: [["The supply rings", () => "The supply is ideal here. Compare the moving nodes on M2 instead."], ["The middle node falls before the output does", () => "Yes. M1 empties the small node first, and M2 has to hold the output's voltage alone.", true], ["Charge couples in from the gates", ({ now: r }) => `It adds a little. But ${(r.peaks[1] - DR.modelMax).toFixed(1)} V too much is far more than the predriver's edge can couple in.`]],
    goal(s) { const r = s.now, ok = s.answered && s.tried.size > 1; return [ok, ok ? `${drV(r.peak)} across ${drWorst(r)}, whatever the size. A stronger driver moves both nodes faster, so the order stays the same. A DC check never shows this.` : s.answered ? "Now try another width. Does it change?" : ""]; },
    figs: [drFigNodes, drFigStress, drFigPeaks, drFigEye],
  },
  {
    name: "Hold the middle up", start: { ...DR_START, w: 30, vc: 0 }, knobs: ["kc", "vc"],
    predict: ["At fixed current, how does a wider M2 affect its source voltage?", "Raises it", "Lowers it"],
    hints: ["A wider device conducts the same current with less gate drive.", "Vmid ≈ VG2 − VT − Vov2. Raising VG2 also raises VGD2 when the output is low.", "Start with +200 mV and a 1.5× cascode."],
    takeaway: "A wider cascode reduces required overdrive but loads the output. Check the eye and both gate differences after changing it.",
    text: "The middle node must not fall so far. It stops where M2 can carry what M1 pulls. A wider M2 needs less gate drive for that current, and a higher gate lifts the node directly. Both have a price.",
    math: ({ now: r }) => String.raw`<p>While both conduct, M2 carries the current of M1:</p>
      $$V_{mid}=V_{G2}-V_T-V_{ov2},\qquad V_{ov2}\propto\frac{1}{W_2}$$
      <p>(for a transistor at velocity saturation). So $V_{mid}$ rises with $W_2$ and with $V_{G2}$.</p>
      <p>The width costs speed: the drains of M2 and M3 hang on the output, next to the ring's 34 fF.</p>
      <p>The gate voltage costs margin elsewhere. With the output low, M2 has the full $V_{G2}$ from gate to drain:</p>
      $$V_{GD2}=V_{G2}=${(1.8 + r.o.vc).toFixed(2)}\ \text{V}$$`,
    ask: "Get every drain-source voltage to 2.9 V or less and both |VGS| and |VGD| to 2.25 V or less. Keep at least 3.2 V of eye opening. These are exercise targets.",
    goal({ now: r }) { const ok = r.peak <= 2.9 && r.gate <= 2.25 && r.eye >= 3.2; return [ok, ok ? `${drV(r.peak)} across ${drWorst(r)}, ${drV(r.gate)} at the gates, and an eye of ${drV(r.eye)}. Better, but well above 1.95 V. Whether a peak this short is acceptable depends on aging data that a simulator does not have.` : r.gate > 2.25 ? `The largest gate difference is ${drV(r.gate)}.` : r.peak > 2.9 ? `${drV(r.peak)} across ${drWorst(r)}.` : `The eye is down to ${drV(r.eye)}. The cascodes load their own output.`]; },
    figs: [drFigStress, drFigPeaks, drFigEye],
  },
  {
    name: "How strong", start: { ...DR_START, w: 60, fan: 2 }, knobs: ["w", "fan"],
    predict: ["If driver width doubles, will the switching time keep halving?", "It approaches a floor", "It keeps halving"],
    hints: ["The driver charges its own drain capacitance as well as the ring.", "t ≈ (Cring + cd W) VDDH / (id W). Energy also includes the predrivers.", "Try 15 µm at a fan-out of 3."],
    takeaway: "Once transistor capacitance dominates, more width mostly increases switching energy.",
    text: "A wide driver charges the ring quickly. It also has to charge itself, and something has to charge its gates. Look for the size where the light stops paying for the power.",
    math: ({ now: r }) => String.raw`<p>For independent equiprobable bits, one in four transitions from low to high, so each bit costs on average</p>
      $$E\approx\tfrac14\left(C_{ring}+c_dW\right)V_{DDH}^2+E_{gates}$$
      <p>The ring alone would take ${(DR.cl * r.o.vh ** 2 / 4 * 1e15).toFixed(0)} fJ. You spend ${(r.joule * 1e15).toFixed(0)} fJ.</p>
      <p>The edge takes about</p>
      $$t\approx\frac{(C_{ring}+c_dW)\,V_{DDH}}{i_dW}$$
      <p>Once $c_dW$ exceeds the ring, more width no longer buys speed. The same holds for the predriver: fan-out $f$ slows its edge in proportion to $f$, and a fan-out near 3 to 4 is the usual compromise.</p>`,
    ask: "Get an eye of 3 V for 350 fJ per bit or less.",
    goal({ now: r }) { const ok = r.eye >= 3 && r.joule <= 350e-15; return [ok, ok ? `${drV(r.eye)} for ${drFj(r.joule)}. The ring takes only ${Math.round(DR.cl * r.o.vh ** 2 / 4 / r.joule * 100)}% of it. The rest includes transistor charging and overlap current, which is why a smaller ring helps less than you would hope.` : r.eye < 3 ? `Cheap, but the eye is ${drV(r.eye)}.` : `${drV(r.eye)} for ${drFj(r.joule)}.`]; },
    figs: [drFigCost, drFigEye, drFigNodes],
  },
  {
    name: "Two paths, one edge", start: { ...DR_START, w: 20, late: .4 }, knobs: ["late"],
    predict: ["Does identical bit rate guarantee equal margin for positive and negative skew?", "No, the two paths can differ", "Yes, the bit period fixes both margins"],
    hints: ["One ordering causes overlap on a given edge. The other can leave both devices off.", "Skew = fraction of a bit × 62.5 ps. Find where the eye crosses 3.3 V on each side.", "Step from −18.75 to −12.50 ps and from +12.50 to +6.25 ps."],
    takeaway: "Timing margin is an interval. Use adjacent passing and failing samples to bound both edges.",
    text: `M1 needs its data between 0 and 1.8 V, M4 needs the same data between 1.8 and 3.6 V. A level shifter makes the second copy, and it takes time. If the copies do not arrive together, the two halves of the driver
      disagree.`,
    math: ({ now: r }) => String.raw`<p>With a delay $\Delta t$ between the paths, there is a time on every edge when M1 and M4 are both on, or both off:</p>
      <p><b>Both on</b>: current runs straight from supply to ground, and the output sits in between.<br><b>Both off</b>: the output waits.</p>
      <p>Either way the eye loses width first and then height. The skew now is ${drSkew(r.o.late)} out of a bit of 62.5 ps.</p>
      <p>A common level shifter is a capacitor into a small latch. It couples the edge across with almost no delay, and the latch keeps the level.</p>`,
    ask: "Find the skew window for an eye ≥ 3.3 V. On each side, try adjacent passing and failing settings. Finish inside the window.",
    goal({ now: r, tried }) {
      const samples = new Map([...tried].map(q => [q.o.late, q.eye])), values = DR_KNOBS.late.values;
      const edge = direction => values.find((t, i) => samples.get(t) >= 3.3 && samples.get(values[i + direction]) < 3.3);
      const early = edge(-1), late = edge(1), ok = early !== undefined && late !== undefined && r.eye >= 3.3;
      const show = t => t === undefined ? "unmeasured" : drSkew(t);
      return [ok, `Eye ${drV(r.eye)}. Earliest pass ${show(early)}, latest pass ${show(late)}. ${ok ? "These are sampled limits. Each true crossing lies within one 6.25 ps step." : early === undefined || late === undefined ? "Look for the missing crossing." : "Return to a passing skew."}`];
    },
    figs: [drFigGates, drFigEye, drFigRing],
  },
  {
    name: "Your driver", start: { ...DR_START, w: 40, fan: 2 }, knobs: ["vh", "vc", "kc", "w", "fan"],
    predict: ["Which change directly lowers both the capacitive energy and the voltage the stack must share?", "Lower the supply", "Increase driver width"],
    hints: ["Find the smallest swing that still meets the optical target.", "Energy scales roughly as VDDH². Recheck peak |VDS|, |VGS| and |VGD| at that supply.", "Try 2.8 V, +200 mV and a 20 µm driver at fan-out 3."],
    takeaway: "Supply, width and gate bias trade modulation against energy and stress. A numerical pass still needs device reliability validation.",
    text: "Build the driver for a real ring. The supply is yours too: 3.6 V was only a round number, and past some swing the ring gives little more light. Assume peak limits of 2.3 V for |VDS| and 2.2 V for both |VGS| and |VGD|. These hypothetical targets apply to the four output devices only. A passing design still needs model and reliability validation.",
    math: ({ now: r }) => String.raw`<p>Your driver:</p>
      $$\begin{array}{l|cc}&\text{NFET}&\text{PFET}\\\hline\text{outer, }\mu\text{m}&${r.o.w}&${3 * r.o.w}\\\text{cascode, }\mu\text{m}&${+(r.o.w * r.o.kc).toFixed(1)}&${+(3 * r.o.w * r.o.kc).toFixed(1)}\\\text{gate, V}&${(1.8 + r.o.vc).toFixed(2)}&${(r.o.vh - 1.8 - r.o.vc).toFixed(2)}\end{array}$$
      <p>At least one |VDS| exceeds 1.95 V for ${(r.over * 100).toFixed(0)}% of the time.</p>
      <p>The supply sets the light and most of the stress. The cascode gate and width share the rest of the stress out. Width and fan-out then buy back the speed.</p>`,
    ask: "Meet all four targets.",
    spec: ({ now: r }) => [
      [r.light.oma >= DR_LAST.oma, `${Math.round(DR_LAST.oma * 100)}% of the light modulated`, `${labFloor(r.light.oma * 100, 1)}%`],
      [r.peak <= DR_LAST.vds, `Drain-source peaks of ${DR_LAST.vds} V or less`, `${(Math.ceil(r.peak * 100 - 1e-6) / 100).toFixed(2)} V`],
      [r.gate <= DR_LAST.gate, `|VGS| and |VGD| peaks of ${DR_LAST.gate} V or less`, `${(Math.ceil(r.gate * 100 - 1e-6) / 100).toFixed(2)} V`],
      [r.joule <= DR_LAST.joule, `${DR_LAST.joule * 1e15} fJ per bit or less`, `${Math.ceil(r.joule * 1e15 - 1e-6)} fJ`],
    ],
    goal({ now: r }) {
      const ok = r.light.oma >= DR_LAST.oma && r.peak <= DR_LAST.vds && r.gate <= DR_LAST.gate && r.joule <= DR_LAST.joule;
      return [ok, ok ? `Done: ${drV(r.eye)} of eye for ${drFj(r.joule)} per bit, or ${(r.joule * DR.baud * 1e3).toFixed(1)} mW at 16 Gb/s. An ideal 1.8 V swing would have reached ${Math.round(drLight(1.8).oma * 100)}%. The editor opens the driver with its predrivers and the same 64 bits.`
        : r.light.oma < DR_LAST.oma ? "Too little light. More supply, or a faster edge." : r.peak > DR_LAST.vds ? `${drWorst(r)} sees too much. How much supply does the light really need?` : r.gate > DR_LAST.gate ? "The cascode gates are too far out." : "Too much energy. Something is wider than it needs to be."];
    },
    figs: [drFigEye, drFigPeaks, drFigRing, drFigCost],
  },
];

function drStats({ now: r, chapter }) {
  if (chapter === 1) {
    const { gs, gd } = drDcGate(r, r.o.bit);
    return [["DC |VDS|", drV(drRestWorst(r)), "worst across both states"], ["DC |VGS|", drV(Math.max(...gs)), "selected state"],
      ["DC |VGD|", drV(Math.max(...gd)), "selected state"], ["Output", drV(r.rest[+r.o.bit].out), "selected state"]];
  }
  return [["Eye", drV(r.eye), `${(r.eye / r.o.vh * 100).toFixed(0)}% of the supply`], ["Modulated light", `${labFloor(r.light.oma * 100, 0)}%`, "of the light in the waveguide"],
    ["Peak |VDS|", drV(r.peak), `|VGS| ${drV(r.gs)} · |VGD| ${drV(r.gd)}`], ["Energy", `${Math.round(r.joule * 1e15)} fJ/bit`, `${(r.joule * DR.baud * 1e3).toFixed(1)} mW, predrivers included`]];
}

// The driver, its predrivers and the same bits as a schematic.
const drDesign = r => ({ ...r.o });
function drPoints(lo, hi, late) {
  const n = DR.bits, at = b => lo + (hi - lo) * b, p = [[0, at(DR_BITS[late < 0 ? 0 : n - 1])]];
  for (let k = 0; k < n; k++) { const a = DR_BITS[(k + n - 1) % n], b = DR_BITS[k], t = (k + late) * DR_UI; if (a !== b && t >= 0) p.push([t + 1e-16, at(a)], [t + DR.edge, at(b)]); }
  return p.map(([t, v]) => `${+t.toPrecision(7)} ${+v.toFixed(4)}`).join("\n");
}
function drBuild(sch, d, analysis) {
  const t = fetSheet(), p = DR.pn, small = d.w / d.fan, half = d.vh - DR.core, up = { rot: 180, flip: true };
  const inv = (n, y, width, inPin, high, low) => {       // a predriver: PFET over NFET
    t.add("MP" + n, "sky130_pfet", 380, y, fetNfet(p * width), up).add("MN" + n, "sky130_nfet", 380, y + 120, fetNfet(width));
    t.wire(inPin, `MP${n},g`).wire(`MP${n},g`, `MN${n},g`).wire(`MP${n},d`, `MN${n},d`).wire(`MP${n},b`, `MP${n},s`).wire(`MN${n},b`, `MN${n},s`).wire(high, `MP${n},s`);
    if (low) t.wire(low, `MN${n},s`); else t.gnd(`MN${n},s`, 400, y + 220);
  };
  t.add("VDDH", "vdc", 800, 60, { V: d.vh }).gnd("VDDH,p2", 800, 150).add("VMID", "vdc", 60, 60, { V: +half.toFixed(4) }).gnd("VMID,p2", 60, 150).add("VDDL", "vdc", 60, 400, { V: DR.core }).gnd("VDDL,p2", 60, 490);
  t.add("VIH", "vpwl", 220, 190, { data: drPoints(half, d.vh, d.late) }).gnd("VIH,p2", 220, 280).add("VIL", "vpwl", 220, 540, { data: drPoints(0, DR.core, 0) }).gnd("VIL,p2", 220, 630);
  t.add("M4", "sky130_pfet", 600, 60, fetNfet(p * d.w), up).add("M3", "sky130_pfet", 600, 180, fetNfet(p * d.w * d.kc), up).add("M2", "sky130_nfet", 600, 320, fetNfet(d.w * d.kc)).add("M1", "sky130_nfet", 600, 440, fetNfet(d.w));
  t.wire("VDDH,p1", "M4,s").wire("M4,b", "M4,s").wire("M4,d", "M3,s").wire("M3,b", "M4,s").wire("M3,d", "M2,d").wire("M2,s", "M1,d").gnd("M1,s", 620, 540).wire("M1,b", "M1,s").wire("M2,b", "M1,s");
  inv("H", 60, p * small, "VIH,p1", "VDDH,p1", "VMID,p1");
  inv("L", 420, small, "VIL,p1", "VDDL,p1");
  t.wire("MPH,d", "M4,g").wire("MPL,d", "M1,g").add("VG3", "vdc", 500, 230, { V: +(half - d.vc).toFixed(4) }).wire("VG3,p1", "M3,g").gnd("VG3,p2", 500, 300).add("VG2", "vdc", 500, 370, { V: +(DR.core + d.vc).toFixed(4) }).wire("VG2,p1", "M2,g").gnd("VG2,p2", 500, 440);
  t.add("CR", "capacitor", 740, 300, { C: DR.cl }, { rot: 90 }).wire("M2,d", "CR,p1").gnd("CR,p2", 750, 380);
  t.probe("out", "M2,d").probe("mid_n", "M1,d").probe("mid_p", "M4,d").into(sch, analysis, { mode: "transient", t_stop: DR.bits * DR_UI, points: DR.bits * LAB_OSR });
}

function initDrvLab(openInEditor) {
  let stage = null;
  return async () => {
    await fetLoad();
    stage ||= labBoard({
      id: "drv-lab", title: "Twice the supply", chapters: DR_CHAPTERS, knobs: DR_KNOBS, stats: drStats, run: drGo,
      assumptions: ({ now: r, chapter }) => `SKY130 TT, 27 °C · ${drV(r.o.vh)} supply · ${r.o.w} µm NFET, PFET 3× · ${chapter === 1 ? "DC only" : "16 Gb/s, 64 bits · 34 fF · Best sample and static laser detuning"} · 1.95 V model bound on |VDS| and |VGS|`,
      about: `SKY130 nfet_01v8 and pfet_01v8 at the shortest length, typical corner at 27 °C, from tables of the PDK's BSIM4 currents and charges. The upper predriver's NFET sits in a deep n-well at the upper supply minus 1.8 V. Each setting is a transient of 64
        random bits at 16 Gb/s with 32 steps per bit, predrivers included and driven by ideal 20 ps edges. The ring and its pad are a fixed 34 fF. Its light is read from the static resonance of a 7.5 µm ring with 45 pm/V, at the laser wavelength
        with the most modulation, so the photon lifetime is left out. Peaks are across the transistor's terminals. Not included: gate leakage, breakdown, aging, wiring, supply inductance, the level shifter, and predriver stages before the last.
        Input skew is imposed at the predrivers. The 1.95 V reference comes from the SPICE model voltage ranges for SKY130 nfet_01v8 and pfet_01v8. No reliability signoff is implied.`,
      edit: ({ now }) => openInEditor(drDesign(now)),
    });
    stage.open();
  };
}
