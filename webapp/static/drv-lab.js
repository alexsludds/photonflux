// "Twice the supply": a full-screen lab on a stacked-cascode driver in SKY130 that gives a
// ring modulator 3.6 V from transistors made for 1.8 V.
//
// Every setting runs a transient of the output stage and its predrivers, 64 bits long, from
// charge-conserving BSIM4 tables. tests/test_drv_lab.py holds it to the circuit solver.
// Needs lab-stage.js, lab-kit.js, mrm-lab.js (mrRing), fet-lab.js and amp-lab.js (amUnit).

const DR = { baud: 16e9, bits: 64, skip: 4, edge: 20e-12, cl: 34e-15, pn: 3, rated: 1.95, core: FET_VDD, ring: { kb: .07, kd: 0, radius: 7.5 } };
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
  // Drain-source voltage of each transistor, bottom to top, and the largest gate-drain voltage.
  const vds = o.stack ? [across("mn", "gnd"), across("out", "mn"), across("mp", "out"), across("vh", "mp")] : [across("out", "gnd"), zero, zero, across("vh", "out")];
  const peaks = vds.map(worst), gate = Math.max(...(o.stack ? [across("out", "vn"), across("out", "vp"), across("vn", "mn"), across("mp", "vp"), across("gl", "mn"), across("gh", "mp")] : [across("gl", "out")]).map(worst));
  let over = 0;
  for (let i = from; i < n; i++) if (vds.some(a => a[i] > DR.rated)) over++;
  let eye = -9, low = 0, phase = 0;
  for (let p = 0; p < 2 * LAB_OSR; p++) {
    let one = 9, two = -9;
    for (let k = DR.skip; k < DR.bits - 3; k++) { const x = v.out[k * LAB_OSR + p]; if (DR_BITS[k]) one = Math.min(one, x); else two = Math.max(two, x); }
    if (one - two > eye) { eye = one - two; low = two; phase = p; }
  }
  const work = k => { const f = r.flow(k); let s = 0; for (let i = from; i < n; i++) s += f[i] * v[k][i]; return s * h / (DR.bits - DR.skip); };
  const main = o.stack ? work("vh") + work("v1") + work("vl") : work("vh"), eyeV = Math.max(0, eye);
  return { o, good: r.good, v, vds, peaks, gate, peak: Math.max(...peaks), stress: Math.max(gate, ...peaks), over: over / (n - from), eye: eyeV, low, phase, joule: main, light: drLight(eyeV), rest: o.stack ? [drRest({ stack: true, vh: o.vh, vc: o.vc, w: o.w, kc: o.kc, fan: o.fan, bit: 0 }), drRest({ stack: true, vh: o.vh, vc: o.vc, w: o.w, kc: o.kc, fan: o.fan, bit: 1 })] : null };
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
const DR_KNOBS = {
  one: { label: "Supply", values: labRange(1.5, 3.6, 22).map(v => +v.toFixed(1)), show: v => `${v.toFixed(1)} V` },
  vh: { label: "Supply", values: labRange(2.4, 3.6, 13).map(v => +v.toFixed(1)), show: v => `${v.toFixed(1)} V` },
  bit: { label: "Output rests high", values: [false, true] },
  vc: { label: "Cascode gates, toward output", values: labRange(-.2, .6, 17).map(v => +v.toFixed(2)), show: v => `${labSign(v * 1e3)} mV` },
  w: { label: "Driver width", values: [5, 7.5, 10, 15, 20, 30, 40, 60], show: v => `${v} µm` },
  kc: { label: "Cascode over outer width", values: [.5, .75, 1, 1.25, 1.5, 2, 3], show: v => `${v}×` },
  fan: { label: "Driver over predriver", values: [1.5, 2, 3, 4, 5, 6, 8, 10], show: v => `${v}×` },
  late: { label: "Upper path arrives late by", values: labRange(-.4, .4, 9).map(v => +v.toFixed(1)), show: v => `${labSign(v * DR_UI * 1e12, 0)} ps` },
};
const drGo = o => drRun(o.stack ? o : { ...o, vh: o.one });
const DR_START = { stack: true, one: 1.8, vh: 3.6, bit: false, vc: 0, w: 20, kc: 1, fan: 3, late: 0 };
const DR_LAST = { oma: .58, vds: 2.3, gate: 2.2, joule: 400e-15 };
const drV = (x, d = 2) => `${labSign(x, d)} V`, drFj = x => `${Math.round(x * 1e15)} fJ`, DR_NAMES = ["M1", "M2", "M3", "M4"];
const drWorst = r => DR_NAMES[r.peaks.indexOf(Math.max(...r.peaks))];
// Drain-source voltages at rest, bottom to top.
const drShares = (r, bit) => { const v = r.rest[bit ? 1 : 0]; return [v.mn, v.out - v.mn, v.mp - v.out, r.o.vh - v.mp].map(x => Math.max(0, x)); };
const drRestWorst = r => Math.max(...drShares(r, 0), ...drShares(r, 1));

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
const drFigStress = { name: "Drain-source voltage of the cascodes", wide: true, legend: [["a", "M2"], ["b", "M3"], ["bad", "rating"]],
  draw(svg, { now: r }) { labPlot(svg, { x: DR_BY_BIT, y: { from: 0, to: 3.6, name: "Volts" }, marks: [{ y: DR.rated, k: "bad", text: "1.95 V" }], lines: [{ at: drTrace(r.vds[1]), k: "a", wide: true }, { at: drTrace(r.vds[2]), k: "b", wide: true }] }); } };
const drFigPeaks = { name: "Worst voltage across each", legend: [["a", "while switching"], ["ink", "at rest"], ["bad", "rating"]],
  draw(svg, { now: r }) {
    const one = !r.o.stack, spots = one ? [[1, r.peaks[0], r.o.vh, "NFET"], [2, r.peaks[3], r.o.vh, "PFET"]] : DR_NAMES.map((n, i) => [i + 1, r.peaks[i], Math.max(drShares(r, 0)[i], drShares(r, 1)[i]), n]);
    labPlot(svg, { x: { from: .4, to: spots.length + .6, ticks: spots.map(s => [s[0], s[3]]), name: "" }, y: DR_BY_V, marks: [{ y: DR.rated, k: "bad", text: "1.95 V" }],
      bands: spots.map(s => ({ x: [s[0] - .28, s[0] + .28], y: [0, s[1]], k: s[1] > DR.rated ? "bad" : "a", o: .35 })), dots: spots.map(s => ({ x: s[0], y: s[2], k: "ink", r: 4 })), notes: spots.map(s => ({ x: s[0], y: s[1] + .08, text: s[1].toFixed(2), k: s[1] > DR.rated ? "bad" : "a" })) });
  } };
const drFigShares = { name: "Voltage across each, at rest", legend: [["a", "output low"], ["b", "output high"], ["bad", "rating"]],
  draw(svg, { now: r }) {
    const low = drShares(r, 0), high = drShares(r, 1);
    labPlot(svg, { x: { from: .4, to: 4.6, ticks: DR_NAMES.map((n, i) => [i + 1, n]), name: "" }, y: { from: 0, to: 2.8, name: "Volts" }, marks: [{ y: DR.rated, k: "bad", text: "1.95 V" }],
      bands: DR_NAMES.flatMap((n, i) => [{ x: [i + .7, i + .98], y: [0, low[i]], k: low[i] > DR.rated ? "bad" : "a", o: r.o.bit ? .15 : .45 }, { x: [i + 1.02, i + 1.3], y: [0, high[i]], k: high[i] > DR.rated ? "bad" : "b", o: r.o.bit ? .45 : .15 }]) });
  } };
const drFigStack = { name: "The stack at rest",
  draw(svg, { now: r }) {
    const { line, fet, gnd, rail, dot, text } = fetArt, v = r.rest[r.o.bit ? 1 : 0], x = 170, on = [!r.o.bit, !r.o.bit, r.o.bit, r.o.bit], y = [198, 142, 72, 16], d = [], k = i => on[i] ? "ok" : "ref";
    const gate = [v.gl, 1.8 + r.o.vc, r.o.vh - 1.8 - r.o.vc, v.gh], vds = drShares(r, r.o.bit);
    for (let i = 0; i < 4; i++) d.push(fet(x, y[i], k(i), i > 1), text(x - 40, y[i] + 29, `${gate[i].toFixed(2)} V`, "ref", "end"), text(x + 12, y[i] + 21, DR_NAMES[i], k(i)), text(x + 12, y[i] + 35, `${vds[i].toFixed(2)} V across`, vds[i] > DR.rated ? "bad" : "ref"));
    d.push(rail(x, 12), line([x, 12], [x, 16]), text(x + 16, 13, `${r.o.vh.toFixed(1)} V`), line([x, 66], [x, 72]), line([x, 122], [x, 142]), line([x, 192], [x, 198]), gnd(x, 250), line([x, 248], [x, 250]));
    d.push(dot(x, 132), line([x, 132], [x + 100, 132]), text(x + 104, 136, `${v.out.toFixed(2)} V`, "a"), text(x - 8, 197, `${v.mn.toFixed(2)} V`, "c", "end"), text(x - 8, 71, `${v.mp.toFixed(2)} V`, "d", "end"));
    fetDraw(svg, d, "0 0 340 264");
  } };
const drFigRing = { name: "What the ring makes of it", legend: [["b", "one"], ["d", "zero"], ["ok", "laser"]],
  draw(svg, { now: r }) {
    const ring = drRing({}), L = r.light, at = by => labRange(-150, 300, 181).map(pm => [pm, ring.through(pm - by)]);
    labPlot(svg, { x: { from: -150, to: 300, name: "Wavelength (pm)" }, y: { from: 0, to: 1.05, name: "Light passed" }, marks: [{ x: L.lock || 0, k: "ok" }], lines: [{ at: at(0), k: "d", wide: true }, { at: at(L.move || 0), k: "b", wide: true }], dots: L.oma ? [{ x: L.lock, y: L.a, k: "ink", r: 5 }, { x: L.lock, y: L.b, k: "ink", r: 5 }] : [],
      notes: [{ x: 225, y: .12, text: `modulation ${L.oma.toFixed(2)}`, k: "ok" }] });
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
    text: `A ring modulator turns voltage into light: a few volts shift its resonance past the laser. The gate of a digital inverter is made for 1.8 V. Every data bit here is a real transient at 16 Gb/s, into the
      34 fF of a ring and its pad. Turn up the supply and watch the light.`,
    math: ({ now: r }) => String.raw`<p>The resonance moves by 45 pm per volt and is about 210 pm wide, so</p>
      $$\Delta\lambda=45\ \tfrac{\text{pm}}{\text{V}}\cdot${r.eye.toFixed(2)}\ \text{V}=${(45 * r.eye).toFixed(0)}\ \text{pm}$$
      <p>But every transistor that is off holds the whole supply between its drain and source. The PDK rates these at</p>
      $$|V_{DS}|,\,|V_{GS}|\le1.95\ \text{V}$$
      <p>Above that, hot carriers damage the channel and the 4 nm gate oxide wears out. It does not fail at once. It fails in the field.</p>`,
    ask: "Raise the supply until 60% of the light is modulated. Then read the voltage across the transistors.",
    goal({ now: r }) { const ok = r.light.oma >= .6; return [ok, ok ? `${Math.round(r.light.oma * 100)}% at ${r.o.vh.toFixed(1)} V, and ${drV(r.peak)} across transistors that are rated for 1.95 V. The light wants a voltage that no single transistor here can hold.` : `${Math.round(r.light.oma * 100)}% of the light. ${r.stress > DR.rated ? "The rating is already exceeded." : ""}`]; },
    figs: [drFigEye, drFigRing, drFigPeaks, drFigOma],
  },
  {
    name: "Share the voltage", start: { ...DR_START }, knobs: ["bit", "vc"],
    text: `Stack two transistors each way, and each one holds only a part. The outer two, M1 and M4, switch. The inner two, the cascodes M2 and M3, have fixed gates and only pass the current on.
      Look at the resting voltages first.`,
    math: ({ now: r }) => String.raw`<p>With the output high and M1 off, M2 charges the node below it until it turns itself off:</p>
      $$V_{mid}\approx V_{G2}-V_{T}$$
      <p>so the gate voltage of M2 decides who holds how much:</p>
      $$\begin{aligned}V_{DS1}&=V_{G2}-V_T&&=${drShares(r, 1)[0].toFixed(2)}\ \text{V}\\V_{DS2}&=V_{DDH}-V_{G2}+V_T&&=${drShares(r, 1)[1].toFixed(2)}\ \text{V}\end{aligned}$$
      <p>Equal shares need the gate a threshold above the middle:</p>
      $$V_{G2}=\tfrac12V_{DDH}+V_T$$
      <p>$V_T$ is only about 0.3 V here, because a transistor that leaks away its last nanoamps sits far below its usual threshold.</p>`,
    ask: "Keep all four within 1.95 V, with the output low and with it high.",
    goal(s) {
      const r = s.now, seen = new Set([...s.tried].map(q => !!q.o.bit)), fine = drRestWorst(r) <= DR.rated, ok = fine && seen.size > 1;
      return [ok, ok ? `The worst is ${drV(drRestWorst(r))}. 3.6 V on the output, and every transistor inside its rating. On paper the problem is solved.` : fine ? "Good for both, by the bars. Look at the circuit in the other state too." : `${drV(drRestWorst(r))} across one of them. Shift some of it to its neighbour.`];
    },
    figs: [drFigStack, drFigShares],
  },
  {
    name: "Between the levels", start: { ...DR_START, vc: .25 }, knobs: ["w"],
    text: "Now send data through the same stack. The resting voltages are fine. The bars show the worst that each transistor sees while the output moves.",
    math: ({ now: r }) => String.raw`<p>A one is on the output and M1 turns on. Two nodes have to fall, and they do not fall together:</p>
      $$\frac{dV}{dt}=\frac{I}{C}$$
      <p>The middle node has little capacitance and falls at once. The output has the ring, and waits. For that moment M2 holds almost everything:</p>
      $$V_{DS2}\approx V_{DDH}-V_{mid}\to${r.peaks[1].toFixed(2)}\ \text{V}$$
      <p>It is also when M2 carries its full current. High field and high current together are what makes hot carriers.</p>
      <p>There is a second effect. At rest the middle node reaches its level only by leakage, which takes nanoseconds. A bit lasts 62 ps.</p>`,
    ask: "Make the driver stronger and weaker. Then say where the excess comes from.",
    answers: [["The supply rings", () => "There is no inductance in this circuit, and the output never exceeds the supply."], ["The middle node falls before the output does", () => "Yes. M1 empties the small node first, and M2 has to hold the output's voltage alone.", true], ["Charge couples in from the gates", ({ now: r }) => `It adds a little. But ${(r.peaks[1] - DR.rated).toFixed(1)} V too much is far more than the predriver's edge can couple in.`]],
    goal(s) { const r = s.now, ok = s.answered && s.tried.size > 1; return [ok, ok ? `${drV(r.peak)} across ${drWorst(r)}, whatever the size. A stronger driver moves both nodes faster, so the order stays the same. A DC check never shows this.` : s.answered ? "Now try another width. Does it change?" : ""]; },
    figs: [drFigNodes, drFigStress, drFigPeaks, drFigEye],
  },
  {
    name: "Hold the middle up", start: { ...DR_START, w: 30, vc: 0 }, knobs: ["kc", "vc"],
    text: "The middle node must not fall so far. It stops where M2 can carry what M1 pulls. A wider M2 needs less gate drive for that current, and a higher gate lifts the node directly. Both have a price.",
    math: ({ now: r }) => String.raw`<p>While both conduct, M2 carries the current of M1:</p>
      $$V_{mid}=V_{G2}-V_T-V_{ov2},\qquad V_{ov2}\propto\frac{1}{W_2}$$
      <p>(for a transistor at velocity saturation). So $V_{mid}$ rises with $W_2$ and with $V_{G2}$.</p>
      <p>The width costs speed: the drains of M2 and M3 hang on the output, next to the ring's 34 fF.</p>
      <p>The gate voltage costs margin elsewhere. With the output low, M2 has the full $V_{G2}$ from gate to drain:</p>
      $$V_{GD2}=V_{G2}=${(1.8 + r.o.vc).toFixed(2)}\ \text{V}$$`,
    ask: "Get every drain-source voltage to 2.9 V or less and every gate-drain voltage to 2.25 V or less. Keep an eye of 3.2 V.",
    goal({ now: r }) { const ok = r.peak <= 2.9 && r.gate <= 2.25 && r.eye >= 3.2; return [ok, ok ? `${drV(r.peak)} across ${drWorst(r)}, ${drV(r.gate)} at the gates, and an eye of ${drV(r.eye)}. Better, but well above 1.95 V. Whether a peak this short is acceptable depends on aging data that a simulator does not have.` : r.gate > 2.25 ? `Now a gate has ${drV(r.gate)} across its oxide.` : r.peak > 2.9 ? `${drV(r.peak)} across ${drWorst(r)}.` : `The eye is down to ${drV(r.eye)}. The cascodes load their own output.`]; },
    figs: [drFigStress, drFigPeaks, drFigEye],
  },
  {
    name: "How strong", start: { ...DR_START, w: 60, fan: 2 }, knobs: ["w", "fan"],
    text: "A wide driver charges the ring quickly. It also has to charge itself, and something has to charge its gates. Look for the size where the light stops paying for the power.",
    math: ({ now: r }) => String.raw`<p>One bit in four pulls the output up, so each bit costs on average</p>
      $$E\approx\tfrac14\left(C_{ring}+c_dW\right)V_{DDH}^2+E_{gates}$$
      <p>The ring alone would take ${(DR.cl * r.o.vh ** 2 / 4 * 1e15).toFixed(0)} fJ. You spend ${(r.joule * 1e15).toFixed(0)} fJ.</p>
      <p>The edge takes about</p>
      $$t\approx\frac{(C_{ring}+c_dW)\,V_{DDH}}{i_dW}$$
      <p>Once $c_dW$ exceeds the ring, more width no longer buys speed. The same holds for the predriver: fan-out $f$ slows its edge in proportion to $f$, and a fan-out near 3 to 4 is the usual compromise.</p>`,
    ask: "Get an eye of 3 V for 350 fJ per bit or less.",
    goal({ now: r }) { const ok = r.eye >= 3 && r.joule <= 350e-15; return [ok, ok ? `${drV(r.eye)} for ${drFj(r.joule)}. The ring takes only ${Math.round(DR.cl * r.o.vh ** 2 / 4 / r.joule * 100)}% of it. The rest charges transistors, which is why a smaller ring helps less than you would hope.` : r.eye < 3 ? `Cheap, but the eye is ${drV(r.eye)}.` : `${drV(r.eye)} for ${drFj(r.joule)}.`]; },
    figs: [drFigCost, drFigEye, drFigNodes],
  },
  {
    name: "Two paths, one edge", start: { ...DR_START, w: 20, late: .4 }, knobs: ["late"],
    text: `M1 needs its data between 0 and 1.8 V, M4 needs the same data between 1.8 and 3.6 V. A level shifter makes the second copy, and it takes time. If the copies do not arrive together, the two halves of the driver
      disagree.`,
    math: ({ now: r }) => String.raw`<p>With a delay $\Delta t$ between the paths, there is a time on every edge when M1 and M4 are both on, or both off:</p>
      <p><b>Both on</b>: current runs straight from supply to ground, and the output sits in between.<br><b>Both off</b>: the output waits.</p>
      <p>Either way the eye loses width first and then height. The skew now is ${labSign(r.o.late * DR_UI * 1e12, 0)} ps out of a bit of 62.5 ps.</p>
      <p>A common level shifter is a capacitor into a small latch. It couples the edge across with almost no delay, and the latch keeps the level.</p>`,
    ask: "How close must the two paths arrive to keep an eye of 3.3 V?",
    goal(s) { const r = s.now, ok = r.eye >= 3.3; return [ok, ok ? `${drV(r.eye)} at ${labSign(r.o.late * DR_UI * 1e12, 0)} ps. A few picoseconds is what you have. The two directions are not alike: an upper path that comes early hurts less than one that comes late.` : `${drV(r.eye)}.`]; },
    figs: [drFigGates, drFigEye, drFigRing],
  },
  {
    name: "What the light needs", start: { ...DR_START, vc: .2, late: 0 }, knobs: ["vh"],
    text: "3.6 V was a round number. The ring decides what is really needed, and its response is a resonance, not a straight line. Lower the supply and compare what you lose in light with what the transistors gain.",
    math: ({ now: r }) => String.raw`<p>The passed light near resonance is</p>
      $$T=1-\frac{1-T_0}{1+(2\delta/\Delta\lambda)^2}$$
      <p>When the swing already moves the resonance by most of its width, further volts only push along the flat part of the curve. Against 3.6 V you lose now</p>
      $$${(10 * Math.log10(drRun({ ...r.o, vh: 3.6 }).light.oma / Math.max(1e-3, r.light.oma))).toFixed(2)}\ \text{dB}$$
      <p>while the energy goes with $V^2$, and the worst drain-source voltage almost one to one with the supply.</p>`,
    ask: "Find the lowest supply that costs no more than 0.6 dB of modulated light.",
    goal(s) {
      const loss = q => 10 * Math.log10(drRun({ ...q.o, vh: 3.6 }).light.oma / Math.max(1e-3, q.light.oma)), r = s.now, l = loss(r), ok = l <= .6 && loss(drRun({ ...r.o, vh: +(r.o.vh - .1).toFixed(1) })) > .6;
      return [ok, ok ? `${r.o.vh.toFixed(1)} V: ${l.toFixed(2)} dB less light, ${Math.round((1 - r.joule / drRun({ ...r.o, vh: 3.6 }).joule) * 100)}% less energy, and the worst transistor is down to ${drV(r.peak)}. The best cure for stress is to ask for less voltage.` : l > .6 ? `${l.toFixed(2)} dB is too much.` : `${l.toFixed(2)} dB. There is room below.`];
    },
    figs: [drFigOma, drFigRing, drFigPeaks, drFigEye],
  },
  {
    name: "Your driver", start: { ...DR_START, w: 40, fan: 2 }, knobs: ["vh", "vc", "kc", "w", "fan"],
    text: "Build the driver for a real ring. This lab allows 2.3 V for the short peaks between drain and source. That number is an assumption, and your foundry's reliability team would have to confirm it.",
    math: ({ now: r }) => String.raw`<p>Your driver:</p>
      $$\begin{array}{l|cc}&\text{NFET}&\text{PFET}\\\hline\text{outer, }\mu\text{m}&${r.o.w}&${3 * r.o.w}\\\text{cascode, }\mu\text{m}&${+(r.o.w * r.o.kc).toFixed(1)}&${+(3 * r.o.w * r.o.kc).toFixed(1)}\\\text{gate, V}&${(1.8 + r.o.vc).toFixed(2)}&${(r.o.vh - 1.8 - r.o.vc).toFixed(2)}\end{array}$$
      <p>Above 1.95 V for ${(r.over * 100).toFixed(0)}% of the time.</p>
      <p>The supply sets the light and most of the stress. The cascode gate and width share the rest of the stress out. Width and fan-out then buy back the speed.</p>`,
    ask: "Meet all four targets.",
    spec: ({ now: r }) => [
      [r.light.oma >= DR_LAST.oma, `${Math.round(DR_LAST.oma * 100)}% of the light modulated`, `${labFloor(r.light.oma * 100, 1)}%`],
      [r.peak <= DR_LAST.vds, `Drain-source peaks of ${DR_LAST.vds} V or less`, `${(Math.ceil(r.peak * 100 - 1e-6) / 100).toFixed(2)} V`],
      [r.gate <= DR_LAST.gate, `Gate-drain peaks of ${DR_LAST.gate} V or less`, `${(Math.ceil(r.gate * 100 - 1e-6) / 100).toFixed(2)} V`],
      [r.joule <= DR_LAST.joule, `${DR_LAST.joule * 1e15} fJ per bit or less`, `${Math.ceil(r.joule * 1e15 - 1e-6)} fJ`],
    ],
    goal({ now: r }) {
      const ok = r.light.oma >= DR_LAST.oma && r.peak <= DR_LAST.vds && r.gate <= DR_LAST.gate && r.joule <= DR_LAST.joule;
      return [ok, ok ? `Done: ${drV(r.eye)} of eye for ${drFj(r.joule)} per bit, or ${(r.joule * DR.baud * 1e3).toFixed(1)} mW at 16 Gb/s. One inverter within its rating would have reached ${Math.round(drLight(1.89).oma * 100)}%. The editor opens the driver with its predrivers and the same 64 bits.`
        : r.light.oma < DR_LAST.oma ? "Too little light. More supply, or a faster edge." : r.peak > DR_LAST.vds ? `${drWorst(r)} sees too much. How much supply does the light really need?` : r.gate > DR_LAST.gate ? "The cascode gates are too far out." : "Too much energy. Something is wider than it needs to be."];
    },
    figs: [drFigEye, drFigPeaks, drFigRing, drFigCost],
  },
];

function drStats({ now: r }) {
  return [["Eye", drV(r.eye), `${(r.eye / r.o.vh * 100).toFixed(0)}% of the supply`], ["Modulated light", `${labFloor(r.light.oma * 100, 0)}%`, "of the light in the waveguide"],
    ["Worst drain-source voltage", drV(r.peak), "rated 1.95 V"], ["Energy", `${Math.round(r.joule * 1e15)} fJ/bit`, `${(r.joule * DR.baud * 1e3).toFixed(1)} mW, predrivers included`]];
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
      about: `SKY130 nfet_01v8 and pfet_01v8 at the shortest length, typical corner at 27 °C, from tables of the PDK's BSIM4 currents and charges. The upper predriver's NFET sits in a deep n-well at half supply. Each setting is a transient of 64
        random bits at 16 Gb/s with 32 steps per bit, predrivers included and driven by ideal 20 ps edges. The ring and its pad are a fixed 34 fF. Its light is read from the static resonance of a 7.5 µm ring with 45 pm/V, at the laser wavelength
        with the most modulation, so the photon lifetime is left out. Peaks are across the transistor's terminals. Not included: gate leakage, breakdown, aging, wiring, supply inductance, the level shifter, and predriver stages before the last.
        The level shifter's delay is ideal.`,
      edit: ({ now }) => openInEditor(drDesign(now)),
    });
    stage.open();
  };
}
