// "One transistor, three amplifiers": a full-screen lab on the common-source,
// common-gate and common-drain stages in SKY130, with degeneration and the cascode.
//
// Every stage uses the same NFET from fet-lab.js, biased at a chosen current. The
// small-signal circuit is solved in the browser; tests/test_amp_lab.py holds it to the
// circuit solver. Needs lab-stage.js, lab-kit.js and fet-lab.js.

const AM = { vdd: FET_VDD, vs: { cg: .3, cd: .6 }, mid: .3, room: .2 };   // source voltages, the cascode's middle node, least drain-source voltage [V]
const AM_NAMES = { cs: "Common source", deg: "Degenerated source", cg: "Common gate", cd: "Common drain", casc: "Cascode" };
const AM_FREQ = labLogRange(1e6, 1e11, 101);
const AM_GHZ = AM_FREQ.findIndex(f => Math.abs(f - 1e9) < 1);

// A gate voltage that makes `w` microns carry `amps`, and the device there. Null when no voltage does.
function amBias(w, amps, vds, vsb) {
  const f = v => fetBody(v, vds, vsb).id * w / amps;
  return f(FET_VDD) < 1 ? null : fetBody(labRoot(v => Math.log(f(v)), .1, FET_VDD, 36), vds, vsb);
}

// The stage's nodes: in, x (between a cascode's transistors), s (a source that moves) and out.
//   topo  cs, deg, cg, cd or casc      w [um]   amps   rd, re [Ohm]
//   rs, cp                             resistance and capacitance of the signal source
//   rl, cl                             load, coupled for signals only
const amCircuit = labMemo(({ topo, w, amps, rd, re, rs, cp, rl, cl }) => {
  const vs = topo === "deg" ? amps * re : AM.vs[topo] || 0, drain = topo === "cd" ? AM.vdd : AM.vdd - amps * rd;
  const vds = drain - vs - (topo === "casc" ? AM.mid : 0), starved = vds < AM.room, held = Math.max(.05, vds);
  const m = amBias(w, amps, topo === "casc" ? AM.mid : held, vs), top = topo === "casc" ? amBias(w, amps, held, AM.mid) : null;
  if (!m || (topo === "casc" && !top)) return null;
  const fets = {
    cs: [{ d: "out", g: "in", s: "0", m }], deg: [{ d: "out", g: "in", s: "s", m }], cg: [{ d: "out", g: "0", s: "in", m }], cd: [{ d: "0", g: "in", s: "out", m }],
    casc: [{ d: "x", g: "in", s: "0", m }, { d: "out", g: "0", s: "x", m: top }],
  }[topo].map(f => ({ w, ...f }));
  const parts = [{ r: rs, a: "in", b: "0", name: "source" }, { c: cp + 1e-18, a: "in", b: "0" }, { c: cl, a: "out", b: "0" }];
  if (topo !== "cd") parts.push({ r: rd, a: "out", b: "0" });
  if (topo === "deg") parts.push({ r: Math.max(re, .001), a: "s", b: "0" });
  if (rl) parts.push({ r: rl, a: "out", b: "0", quiet: true });
  const nodes = ["in", ...topo === "casc" ? ["x"] : [], ...topo === "deg" ? ["s"] : [], "out"];
  return { m, top, vs, vds, starved, vout: topo === "cd" ? vs : drain, vg: vs + m.vgs, net: fetAc({ nodes, parts, fets }) };
}, 400);

const amRun = labMemo(o => {
  const c = amCircuit(o), r = { o, c, name: AM_NAMES[o.topo] };
  if (!c) return { ...r, dead: true, starved: true, db: AM_FREQ.map(() => NaN), gain: 0, av: 0, bw: 0, zin: NaN, zout: NaN, zinAt: [] };
  const { net } = c, i = net.index("in"), out = net.index("out"), curve = [], zinAt = [], abs = (re, im) => Math.hypot(re, im);
  for (const f of AM_FREQ) {
    net.at(f, { in: 1 / o.rs });          // the source of 1 V behind rs, as a current
    curve.push(abs(net.re[out], net.im[out]));
    const y = labCx.sub(labCx.div([1 / o.rs, 0], [net.re[i], net.im[i]]), [1 / o.rs, 2 * Math.PI * f * o.cp]);
    zinAt.push(1 / Math.max(1e-9, abs(...y)));
  }
  net.at(AM_FREQ[0], { in: 1 / o.rs });
  const av = net.re[out] / net.re[i], parts = net.noise(1e8, "out"), all = Object.values(parts).reduce((a, x) => a + x, 0);
  net.at(AM_FREQ[0], { out: 1 });
  const zt = net.re[out], db = curve.map(x => 20 * Math.log10(x));
  return { ...r, starved: c.starved, db, gain: curve[0], av, bw: fetBandwidth(AM_FREQ, db), zin: zinAt[0], zinAt, zout: 1 / (1 / zt - (o.rl ? 1 / o.rl : 0)),
    nf: 10 * Math.log10(all / parts.source), gm: c.m.gm * o.w, gmb: c.m.gmb * o.w, ro: 1 / c.m.gds / o.w, cgs: -c.m.c[1][2] * o.w, cgd: -c.m.c[1][0] * o.w };
}, 400);

// Output against input for the common source with or without a source resistor, following the full device curves,
// and the harmonics that a sine of `swing` volts peak picks up.
const amCurve = labMemo(({ w, amps, rd, re, topo, swing }) => {
  const c = amCircuit({ ...AM_START, topo, w, amps, rd, re });
  if (!c) return null;
  const r = topo === "deg" ? re : 0, vout = v => {
    const i = labRoot(i => i - w * fetBody(c.vg + v - i * r, Math.max(0, AM.vdd - i * (rd + r)), i * r).id, 0, AM.vdd / (rd + r), 34);
    return AM.vdd - i * rd;
  };
  const N = 32, y = labRange(0, N - 1, N).map(k => vout(swing * Math.sin(2 * Math.PI * k / N)));
  const tone = h => { let a = 0, b = 0; y.forEach((v, k) => { a += v * Math.cos(2 * Math.PI * h * k / N); b += v * Math.sin(2 * Math.PI * h * k / N); }); return 2 / N * Math.hypot(a, b); };
  const h = [1, 2, 3, 4, 5].map(tone);
  return { at: labRange(-.25, .25, 41).map(v => [v * 1e3, vout(v)]), h, thd: Math.hypot(...h.slice(1)) / h[0], wave: y };
}, 60);
const AM_START = { topo: "cs", w: 40, amps: 1e-3, rd: 800, re: 200, rs: 1000, cp: 0, rl: 0, cl: 20e-15 };

// ---------------- the lab ----------------
const amUnit = (x, unit, digits = 3) => {   // 1.5 kΩ, 230 fF
  if (!Number.isFinite(x)) return "–";
  if (!x) return "0 " + unit;
  const e = Math.max(-5, Math.min(3, Math.floor(Math.log10(Math.abs(x) * 1.0001) / 3)));
  return `${+(x / 1000 ** e).toPrecision(digits)} ${["f", "p", "n", "µ", "m", "", "k", "M", "G"][e + 5]}${unit}`;
};
const amOhm = x => amUnit(x, "Ω"), amHz = x => x ? amUnit(x, "Hz") : "–", amTimes = x => Number.isFinite(x) ? `${labSign(x, 2)}×` : "–";
const amTexU = (x, unit) => {
  const [a, b] = amUnit(x, unit).split(" ");
  return b ? `${a}\\ ${b.includes("µ") ? "\\mu" : ""}${b.replace(/[Ωµ]/g, "") ? `\\text{${b.replace(/[Ωµ]/g, "")}}` : ""}${b.includes("Ω") ? "\\Omega" : ""}` : "\\text{–}";
};
// What the three jobs of the last chapter ask for.
const AM_JOBS = [
  { name: "Receive a 50 Ω cable", set: { rs: 50, cp: 0, rl: 0, cl: 20e-15 }, want: "|Zin| of 40 to 60 Ω and source-to-output gain ≥ 2 at 1 MHz", ok: r => r.zin >= 40 && r.zin <= 60 && r.gain >= 2 && !r.starved },
  { name: "Amplify a 10 kΩ sensor", set: { rs: 1e4, cp: 0, rl: 0, cl: 20e-15 }, want: "gain ≥ 5 at 1 MHz and −3 dB bandwidth ≥ 200 MHz", ok: r => r.gain >= 5 && r.bw >= 2e8 && !r.starved },
  { name: "Drive 300 Ω from 2 kΩ", set: { rs: 2000, cp: 0, rl: 300, cl: 2e-13 }, want: "gain ≥ 0.7 at 1 MHz and −3 dB bandwidth ≥ 1 GHz", ok: r => r.gain >= .7 && r.bw >= 1e9 && !r.starved },
];
const amDone = s => AM_JOBS.map((j, i) => [...s.tried].find(r => r.o.job === i && j.ok(r)));
const amGo = v => amRun(v.job < 0 ? v : { ...v, ...AM_JOBS[v.job].set });
const AM_KNOBS = {
  job: { label: "Job", values: [0, 1, 2], show: v => AM_JOBS[Math.max(0, v)].name },
  topo: { label: "Stage", values: ["cs", "cg", "cd", "deg", "casc"], show: v => AM_NAMES[v] },
  rd: { label: "Load resistor RD", values: [100, 200, 300, 400, 600, 800, 1000, 1200, 1500, 2000], show: amOhm },
  amps: { label: "Bias current", values: [.25e-3, .5e-3, 1e-3, 1.5e-3, 2e-3, 3e-3, 4e-3], show: v => amUnit(v, "A") },
  w: { label: "Transistor width", values: [20, 40, 100, 200], show: v => `${v} µm` },
  re: { label: "Resistor under the source, RE", values: [0, 25, 50, 100, 150, 200, 300], show: amOhm },
};
const AM_OPEN = { ...AM_START, job: -1, swing: .1 };

function amSheet(svg, { now: r }) {
  const { o } = r, { line, fet, res, cap, gnd, rail, sink, wave, dot, text } = fetArt, x = 178, cd = o.topo === "cd", cg = o.topo === "cg", casc = o.topo === "casc", d = [];
  const y = casc ? 98 : 60, foot = y + 50, high = casc ? 48 : y;
  d.push(fet(x, y, "a"));
  if (casc) d.push(fet(x, 48, "c"), line([x - 34, 73], [x - 44, 73]), text(x - 48, 77, "bias", "c", "end"), text(x + 9, 77, "passes it on", "c"), text(x + 9, 127, "makes the current", "a"));
  if (cd) d.push(line([x, y], [x, 12]), rail(x, 12)); else d.push(line([x, high], [x, 42]), res(x, 12), rail(x, 12), text(x + 12, 28, `RD ${amOhm(o.rd)}`));
  if (o.topo === "deg" && o.re) d.push(res(x, foot + 4), line([x, foot], [x, foot + 4]), gnd(x, foot + 34), text(x + 12, foot + 23, `RE ${amOhm(o.re)}`));
  else if (cg || cd) d.push(line([x, foot], [x, foot + 24]), sink(x, foot + 24), gnd(x, foot + 58), text(x + 17, foot + 46, amUnit(o.amps, "A")));
  else d.push(line([x, foot], [x, foot + 6]), gnd(x, foot + 6));
  const iy = cg ? foot + 14 : y + 25;
  d.push(line([82, iy], [cg ? x : x - 34, iy]), res(52, iy, false), line([52, iy], [30, iy], [30, iy + 6]), wave(30, iy + 6), gnd(30, iy + 40), text(67, iy - 12, `Rs ${amOhm(o.rs)}`, "ref", "middle"), text(cg ? 122 : 110, iy - 5, "in", "b"));
  if (cg) d.push(dot(x, iy), line([x - 34, y + 25], [x - 44, y + 25]), text(x - 48, y + 29, "bias", "ref", "end"));
  if (o.cp) d.push(dot(100, iy), cap(100, iy), gnd(100, iy + 34), text(113, iy + 21, amUnit(o.cp, "F")));
  const far = x + (casc ? 104 : 72), oy = cd ? foot + 10 : casc ? 45 : 48;
  d.push(dot(x, oy), line([x, oy], [far, oy]), text(x + 40, oy - 6, "out", "a"), cap(far, oy), gnd(far, oy + 34), text(far + 12, oy + 21, amUnit(o.cl, "F")));
  if (o.rl) d.push(line([far, oy], [x + 134, oy]), res(x + 134, oy + 2), line([x + 134, oy], [x + 134, oy + 2]), gnd(x + 134, oy + 32), text(x + 134, oy + 52, amOhm(o.rl), "ref", "middle"));
  if (r.c) d.push(text(165, 194, `gm ${amUnit(r.gm, "S")}   ·   ${r.starved ? "Low headroom" : `Output bias ${r.c.vout.toFixed(2)} V`}`, "ref", "middle"));
  fetDraw(svg, d, "0 0 330 200");
}
const AM_BY_F = { from: 1e6, to: 1e11, log: true, ticks: [[1e6, "1 MHz"], [1e7, "10 MHz"], [1e8, "100 MHz"], [1e9, "1 GHz"], [1e10, "10 GHz"], [9e10, ""]], name: "Frequency" };
const amFigSheet = { name: "The stage", draw: amSheet };
const amTrail = s => [...s.tried].filter(r => r !== s.now && !r.dead);
const amFigGain = { name: "Gain from the source to the output", wide: true, legend: [["a", "now"], ["ref", "tried before"]],
  draw(svg, s) {
    const r = s.now, fig = x => AM_FREQ.map((f, i) => [f, x.db[i]]);
    labPlot(svg, { x: AM_BY_F, y: { from: -40, to: 25, name: "Gain (dB)" }, marks: [{ y: 0 }, ...r.bw && r.bw < 9e10 ? [{ x: r.bw, k: "a", text: amHz(r.bw) }] : []],
      lines: [...amTrail(s).slice(-4).map(x => ({ at: fig(x), k: "ref", thin: true })), { at: fig(r), k: "a", wide: true }] });
  } };
const amFigZin = { name: "Input impedance magnitude", legend: [["b", "of the stage"], ["ref", "of the source"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: { ...AM_BY_F, ticks: [[1e6, "1 MHz"], [1e8, "100 MHz"], [1e10, "10 GHz"]] }, y: { from: 10, to: 1e7, log: true, ticks: [[10, "10"], [1e3, "1k"], [1e5, "100k"], [1e7, "10M"]], name: "|Zin| (Ω)" },
      marks: [{ y: r.o.rs, text: `Rs ${amOhm(r.o.rs)}` }], lines: [{ at: r.zinAt.map((z, i) => [AM_FREQ[i], z]), k: "b", wide: true }] });
  } };
// How a stage loads what comes before it, and what it presents to what comes after.
const amFigMap = { name: "What each stage presents to its neighbours", legend: [["a", "now"], ["ref", "tried"]],
  draw(svg, s) {
    const at = r => ({ x: Math.min(9e6, Math.max(12, r.zin)), y: Math.min(9e3, Math.max(12, r.zout)) }), seen = new Map(amTrail(s).filter(r => r.o.topo !== s.now.o.topo).map(r => [r.o.topo, r]));
    labPlot(svg, { x: { from: 10, to: 1e7, log: true, ticks: [[10, "10"], [1e3, "1k"], [1e5, "100k"], [1e7, "10M"]], name: "|Zin| at 1 MHz (Ω)" }, y: { from: 10, to: 1e4, log: true, ticks: [[10, "10"], [100, "100"], [1e3, "1k"], [1e4, "10k"]], name: "Output resistance (Ω)" },
      notes: [{ x: 14, y: 4.5e3, text: "current in, current out", anchor: "start" }, { x: 8e6, y: 4.5e3, text: "voltage in, current out", anchor: "end" }, { x: 8e6, y: 15, text: "voltage in, voltage out", anchor: "end" }],
      dots: [...[...seen.values()].map(r => ({ ...at(r), k: "ref", text: r.name })), ...s.now.dead ? [] : [{ ...at(s.now), k: "a", r: 6, text: s.now.name }]] });
  } };
const amFigRoom = { name: "Gain against RD", legend: [["a", "gain"], ["ref", "gm × RD"], ["bad", "no voltage left"]],
  draw(svg, s) {
    const r = s.now, v = labRange(100, 2000, 39), end = Math.min(2000, (AM.vdd - AM.room) / r.o.amps);
    labPlot(svg, { x: { from: 0, to: 2000, name: "RD (Ω)" }, y: { from: 0, to: 14, name: "Gain (V/V)" }, bands: [{ x: [end, 2000], k: "bad" }],
      lines: [{ at: v.map(rd => [rd, amRun(AM_START).gm * rd]), k: "ref", dash: true }, { at: s.met || s.tried.size > 3 ? v.map(rd => [rd, Math.abs(amRun({ ...r.o, rd }).av)]) : [], k: "a" }],
      dots: [...amTrail(s).map(x => ({ x: x.o.rd, y: Math.abs(x.av), k: "a", r: 3 })), { x: r.o.rd, y: Math.abs(r.av), k: "ink", r: 6 }] });
  } };
const amFigMiller = { name: "Capacitance that the source has to charge", legend: [["a", "Cgs"], ["bad", "Cgd"]],
  draw(svg, { now: r }) {
    let av = r.av;                       // to the drain of the lower transistor
    if (r.o.topo === "casc" && r.c) { const { net } = r.c; net.at(AM_FREQ[0], { in: 1 }); av = net.re[net.index("x")] / net.re[net.index("in")]; }
    const a = r.cgs * 1e15 || 0, c = r.cgd * 1e15 || 0, b = c * (1 - av) || 0, bar = (x, v, k, t) => [{ x: [x - .3, x + .3], y: [0, v], k }, { x, y: v + 4, text: t, k }];
    const bars = [bar(.7, a, "a", `${a.toFixed(0)} fF`), bar(1.6, c, "bad", `${c.toFixed(1)} fF`), bar(2.5, b, "bad", `${b.toFixed(0)} fF`)];
    labPlot(svg, { x: { from: 0, to: 3.2, ticks: [[.7, "Cgs"], [1.6, "Cgd"], [2.5, "Cgd as seen"]], name: `The lower drain moves ${labSign(av, 1)} times as far as the gate` }, y: { from: 0, to: 140, name: "Capacitance (fF)" }, bands: bars.map(x => x[0]), notes: bars.map(x => x[1]) });
  } };
const amFigCurve = { name: "Output against input", legend: [["a", "the stage"], ["ref", "a straight line"], ["ok", "the signal"]],
  draw(svg, { now: r }) {
    const { at } = amCurve(r.o), mid = at[20][1], slope = (at[21][1] - at[19][1]) / (at[21][0] - at[19][0]);
    labPlot(svg, { x: { from: -250, to: 250, name: "Input about its bias (mV)" }, y: { from: 0, to: 1.8, name: "Output (V)" }, bands: [{ x: [-r.o.swing * 1e3, r.o.swing * 1e3], k: "ok" }],
      lines: [{ at: [[-250, mid - 250 * slope], [250, mid + 250 * slope]], k: "ref", dash: true }, { at, k: "a", wide: true }] });
  } };
const amFigTones = { name: "What comes out besides the signal",
  draw(svg, { now: r }) {
    const { h } = amCurve(r.o), db = h.map(x => Math.max(-79, 20 * Math.log10(x / h[0])));
    labPlot(svg, { x: { from: .5, to: 5.5, ticks: [[1, "signal"], [2, "2nd"], [3, "3rd"], [4, "4th"], [5, "5th"]], name: "Harmonic" }, y: { from: -80, to: 5, name: "Level (dB)" }, marks: [{ y: -40, k: "ok", text: "1%" }],
      stems: [{ at: db.map((v, i) => [i + 1, v]), k: "a", base: -80 }], dots: db.map((y, i) => ({ x: i + 1, y, k: "a" })) });
  } };

const amMa = r => amTexU(r.gm, "S");
const amBad = r => r.dead ? "This transistor cannot carry that current at any gate voltage up to 1.8 V." : r.starved ? `RD drops ${(r.o.amps * r.o.rd).toFixed(2)} V, and the transistor has too little left to work with.` : "";
const AM_MOVES = {
  cs: String.raw`<p>Drive the gate and take the drain. A voltage goes in, a current comes out, and $R_D$ turns it into a voltage:</p>$$A_v\approx-g_mR_D$$`,
  cg: String.raw`<p>Drive the source and take the drain. At low frequency, nearly all the input signal current reaches the drain:</p>$$R_{in}\approx\frac1{g_m}$$`,
  cd: String.raw`<p>Drive the gate and take the source. The source follows the gate, and it can push hard:</p>$$A_v\approx1,\quad R_{out}\approx\frac1{g_m}$$`,
  deg: String.raw`<p>A resistor under the source lifts it when the current rises, which works against the input:</p>$$A_v\approx-\frac{g_mR_D}{1+g_mR_E}$$`,
  casc: String.raw`<p>A common source feeds a common gate. The lower one makes the current, the upper one passes it on:</p>$$A_v\approx-g_mR_D$$`,
};
const AM_CHAPTERS = [
  {
    name: "One device, three jobs", start: AM_OPEN, knobs: ["topo"],
    predict: ["If a gate draws no DC current, what happens to its input impedance as frequency rises?", "Its magnitude falls", "It stays infinite"],
    hints: ["Compare the two frequency readings for a gate input.", "A capacitor has |Z| = 1/(2πfC). The source terminal also has a conductive path.", "Try common source, gate and drain. Look for an input near 1/gm."],
    takeaway: "Connect the signal to the gate to sense voltage, or to the source to accept current. The common terminal stays at AC ground.",
    text: `A transistor has three terminals. Feed a signal into one, take it from another, hold the third still, and there are three useful amplifiers. All of them here use the same NFET at the same
      1 mA. Step through the first three stages and watch the drawing and the map.`,
    math: ({ now: r }) => String.raw`<p>Start with the gate-controlled part of the drain current. Hold the drain and body voltages fixed relative to the source:</p>
      $$i_d=g_m\,v_{gs},\quad g_m=${amMa(r)}$$${AM_MOVES[r.o.topo]}
      <p>Here $1/g_m=${amTexU(1 / r.gm, "Ω")}$. Look for it on the map: each stage puts that small resistance somewhere else, or hides it.</p>`,
    ask: "Try the first three stages. Which one takes in current instead of sensing a voltage?",
    answers: [["Common source", () => "Its input is a gate, which takes no steady current."], ["Common gate", ({ now }) => `Yes. Its input is the source terminal, which looks like about 1/gm.${now.o.topo === "cg" ? "" : " Select it to see."}`, true], ["Common drain", () => "Its input is a gate as well. The low resistance is at its output."]],
    goal(s) {
      const seen = new Set([...s.tried].map(r => r.o.topo)), ok = s.answered && ["cs", "cg", "cd"].every(t => seen.has(t));
      return [ok, ok ? "Common source: voltage in, current out. Common gate: current in, current out. Common drain: voltage in, voltage out. Compare the input impedance at 1 MHz and 1 GHz. Even an insulated gate has capacitance to charge." : ""];
    },
    figs: [amFigSheet, amFigMap, amFigGain],
  },
  {
    name: "Common source: make gain", start: { ...AM_OPEN, rd: 200 }, knobs: ["rd"],
    predict: ["At fixed current, what does doubling RD do to the output bias?", "Lowers it", "Raises it"],
    hints: ["Track where the supply voltage drops.", "VDS = VDD − ID·RD. Gain magnitude is about gm·RD while ro is large.", "Try 1 kΩ at 1 mA. Check the remaining VDS before increasing RD."],
    takeaway: "A larger drain resistance turns current into more voltage gain while consuming DC headroom.",
    text: "This is the only one of the three that has voltage gain and an input that takes no current. It is the default choice, and its first limit is the supply.",
    math: ({ now: r }) => String.raw`<p>The signal current flows in $R_D$ and in the transistor's own output resistance $r_o$:</p>
      $$A_v=-g_m(R_D\parallel r_o)=${labSign(r.av, 1)}$$
      <p>with $g_m=${amMa(r)}$ and $r_o=${amTexU(r.ro, "Ω")}$. A larger $R_D$ gives more gain, but the bias current flows in it as well:</p>
      $$V_{DS}=V_{DD}-I_DR_D=${labSign(AM.vdd - r.o.amps * r.o.rd, 2)}\ \text{V}$$
      <p>For a square law $g_m=2I_D/V_{ov}$. With half the supply across $R_D$,</p>
      $$|A_v|\approx\frac{V_{DD}}{V_{ov}}$$
      <p>For a fixed overdrive and the same voltage drop across the load, scaling current and width together leaves this gain estimate unchanged.</p>`,
    ask: "Reach a gain magnitude of 6.5 at 1 MHz while leaving at least 0.2 V across the transistor.",
    goal: ({ now: r, tried }) => {
      const ok = !r.starved && r.av <= -6.5;
      return [ok, ok ? `${amTimes(r.av)}. Keep increasing RD and eventually the transistor runs out of headroom. Real designs use a second transistor as the load. It carries the current and drops less voltage.` : amBad(r) || (tried.size > 1 ? `${amTimes(r.av)}.` : "")];
    },
    figs: [amFigSheet, amFigRoom, amFigGain],
  },
  {
    name: "Its price: Miller", start: { ...AM_OPEN, rs: 1e4, rd: 1000 }, knobs: ["rd"],
    predict: ["If the drain moved in phase with the gate, what would happen to Miller loading?", "It would decrease", "It would increase"],
    hints: ["Think about the voltage across each capacitor.", "The input sees Cgd multiplied by 1 − Av. An inverting gain makes this factor exceed one.", "Compare the bandwidth at 1 kΩ and 400 Ω with the same 10 kΩ source."],
    takeaway: "The drain moves opposite the gate, so a small Cgd can dominate the input charging time.",
    text: "Now the signal comes from 10 kΩ, as it would from another gain stage. The gain is still there, but only up to a frequency far below what the transistor can do.",
    math: ({ now: r }) => String.raw`<p>The source charges the gate through $R_s$. The far plate of $C_{gd}$ sits on the output, which moves the other way, $|A_v|$ times as far. This increases the charge that the source must supply to the gate plate:</p>
      $$C_M=C_{gd}\left(1-A_v\right)=${amTexU(r.cgd * (1 - r.av), "F")}$$
      <p>although $C_{gd}$ is only $${amTexU(r.cgd, "F")}$. Then</p>
      $$f_{3dB}\approx\frac1{2\pi R_s\left(C_{gs}+C_M\right)}=${amTexU(1 / (2 * Math.PI * r.o.rs * (r.cgs + r.cgd * (1 - r.av))), "Hz")}$$
      <p>The full circuit gives $${amTexU(r.bw, "Hz")}$. More gain means more $C_M$, so gain and bandwidth trade directly.</p>`,
    ask: "Which capacitance slows this stage most? Then raise the bandwidth by a third by giving up gain.",
    answers: [["The 20 fF load", () => "The output node has less than 1 kΩ, so it is ten times faster than what we see."], ["Cgs", ({ now }) => `It is ${amUnit(now.cgs, "F")}. Something larger sits in parallel.`], ["Cgd", () => "Yes. The output drives its far plate the wrong way, which multiplies the charge that the source has to deliver.", true]],
    goal(s) { const ok = s.answered && !s.now.starved && s.now.bw >= 1.33 * amRun({ ...s.now.o, rd: 1000 }).bw; return [ok, ok ? `${amHz(s.now.bw)}, with a gain of ${amTimes(s.now.av)} left. The cascode, four chapters on, keeps both.` : ""]; },
    figs: [amFigSheet, amFigMiller, amFigGain],
  },
  {
    name: "Common gate: take current", start: { ...AM_OPEN, rs: 1e4, cp: 3e-13 }, knobs: ["topo", "amps", "rd"],
    predict: ["With 300 fF across a current source, what helps the signal settle faster?", "Lower input resistance", "Higher input resistance"],
    hints: ["Give the photocurrent a path away from the capacitor.", "The input pole scales as 1/[(Rs ∥ Rin)Cp], with Rin ≈ 1/(gm + gmb) at the source terminal.", "Try common gate at 2 mA and RD = 400 Ω."],
    takeaway: "A low input impedance can preserve fast photocurrent pulses. RD then converts the current to voltage.",
    text: "A photodiode with its bond pad is a current source with 300 fF across it, drawn here as a voltage behind 10 kΩ. High input resistance is now the wrong answer: it leaves the current nowhere to go but into the capacitor.",
    math: ({ now: r }) => String.raw`<p>The current divides between the capacitor and the stage, with a corner at</p>
      $$f_{in}\approx\frac1{2\pi (R_{in}\parallel R_s)C_p}=${amTexU((1 / r.zin + 1 / r.o.rs) / (2 * Math.PI * r.o.cp), "Hz")}$$
      <p>A common gate has $R_{in}\approx1/(g_m+g_{mb})$. Now the input shows $${amTexU(r.zin, "Ω")}$.</p>
      <p>What reaches $R_D$ then makes</p>
      $$\left|\frac{v_{out}}{i_{in}}\right|=${amTexU(r.gain * r.o.rs, "Ω")}$$
      <p>For the common gate that is just about $R_D$. Its gate stands still, so nothing couples back through $C_{gd}$ and there is no Miller effect.</p>
      <p>The catch: the current is passed on and not multiplied, so $R_D$ adds its noise at full size. The noise figure is ${Number.isFinite(r.nf) ? r.nf.toFixed(1) : "–"} dB.</p>`,
    ask: "Reach 4.3 GHz of −3 dB bandwidth and at least 350 Ω of transimpedance at 1 MHz.",
    goal({ now: r }) {
      const ok = r.bw >= 4.3e9 && r.gain * r.o.rs >= 350 && !r.starved;
      return [ok, ok ? `${amHz(r.bw)}. The common source managed ${amHz(amRun({ ...AM_START, rs: 1e4, cp: 3e-13 }).bw)}. More bias current lowers 1/gm, and that is how this stage buys speed.` : amBad(r) || (r.o.topo !== "cg" ? "The 300 fF has only high resistances to discharge through. Which stage has a low input resistance?" : r.bw < 4.3e9 ? `${amHz(r.bw)}. It needs a lower 1/gm, or a faster output.` : "Too little output voltage.")];
    },
    figs: [amFigSheet, amFigZin, amFigGain],
  },
  {
    name: "Common drain: push hard", start: { ...AM_OPEN, rs: 2000, cp: 0, rl: 300, cl: 2e-13, w: 100, amps: .5e-3 }, knobs: ["topo", "amps"],
    predict: ["Can a stage with voltage gain below one increase the voltage delivered to a heavy load?", "Yes, by reducing output resistance", "No, it must amplify voltage"],
    hints: ["Compare the direct voltage divider with a buffered source.", "A follower presents roughly 1/(gm + gmb) to the load. Increase gm to reduce that resistance.", "Select common drain at 2 mA. Compare 1 MHz and 1 GHz separately."],
    takeaway: "A follower isolates a high-resistance source from a load. At its −3 dB frequency the amplitude is about 71% of its low-frequency value.",
    text: `A node with 2 kΩ of resistance has to drive 300 Ω and 200 fF. Wired straight across, 13% of the signal would survive. The stage in between does not have to add gain. It has to keep the load from
      being felt.`,
    math: ({ now: r }) => String.raw`<p>In a common drain, the source terminal follows the gate. If the load pulls it down, $v_{gs}$ grows and the transistor pushes back:</p>
      $$R_{out}\approx\frac1{g_m+g_{mb}}$$
      <p>This stage shows $${amTexU(r.zout, "Ω")}$. With the load,</p>
      $$A_v=\frac{g_mR_L}{1+(g_m+g_{mb})R_L}$$
      <p>Two things keep it below 1. The load takes a share, and the body stays at ground while the source moves. That body effect $g_{mb}$ costs about 10%, even without a load.</p>
      <p>$C_{gs}$ has nearly the same signal on both plates, so its charge hardly changes:</p>
      $$C_{in}\approx C_{gd}+C_{gs}(1-A_v)$$
      <p>This is Miller's effect working for us.</p>`,
    ask: "Deliver at least 75% of the signal at 1 MHz and reach a −3 dB bandwidth of at least 1 GHz.",
    goal({ now: r }) {
      const ok = r.gain >= .75 && r.bw >= 1e9;
      return [ok, ok ? `${Math.round(r.gain * 100)}% at 1 MHz and ${Math.round(100 * 10 ** (r.db[AM_GHZ] / 20))}% at 1 GHz. The −3 dB point is ${amHz(r.bw)}. The price is headroom: the output sits ${(r.c.vg - r.c.vs).toFixed(2)} V below the gate.` : amBad(r) || (r.o.topo === "cd" ? `${Math.round(r.gain * 100)}%. The output resistance is still ${amOhm(r.zout)}, against a load of 300 Ω.` : r.o.topo === "cg" ? "The 2 kΩ source cannot feed an input that takes current." : `Gain, but only up to ${amHz(r.bw)}. This stage would have to make the gain and drive the load at once.`)];
    },
    figs: [amFigSheet, amFigMap, amFigGain],
  },
  {
    name: "Degeneration: trade gain for accuracy", start: { ...AM_OPEN, topo: "deg", re: 0, rs: 200 }, knobs: ["re"],
    predict: ["When the source follows part of the gate signal, which voltage shrinks?", "Gate-to-source voltage", "The applied input voltage"],
    hints: ["A rising current raises the voltage across RE.", "The gate-to-source signal shrinks by roughly 1/(1 + gm·RE). Compare harmonics and gain.", "Try RE = 100 Ω and check both distortion and gain."],
    takeaway: "Degeneration trades voltage gain for linearity by reducing the signal across the nonlinear device.",
    text: "Back to the common source, with a 100 mV sine at its input. The transistor's curve is bent, so harmonics appear at the output. A resistor under the source straightens it.",
    math: ({ now: r }) => String.raw`<p>The current through $R_E$ lifts the source terminal against the input. This is feedback, with a loop gain of $g_mR_E=${(r.gm * r.o.re).toFixed(2)}$:</p>
      $$A_v\approx-\frac{g_mR_D}{1+g_mR_E}\ \to\ -\frac{R_D}{R_E}$$
      <p>As $R_E$ grows, the gain becomes a ratio of two resistors and forgets the transistor.</p>
      <p>The transistor itself sees only</p>
      $$v_{gs}=\frac{v_{in}}{1+g_mR_E}=${(100 / (1 + r.gm * r.o.re)).toFixed(0)}\ \text{mV}$$
      <p>of the 100 mV. Its curve is nearly straight over such a short piece, so distortion falls faster than gain.</p>`,
    ask: "Get distortion below 1% and keep the stage gain magnitude at or above 3.",
    goal({ now: r }) {
      const { thd } = amCurve(r.o), ok = thd < .01 && -r.av >= 3;
      return [ok, ok ? `${(thd * 100).toFixed(2)}% distortion at a gain of ${amTimes(r.av)}. The noise figure rose from ${amRun({ ...r.o, re: 0 }).nf.toFixed(1)} to ${r.nf.toFixed(1)} dB, because RE adds its noise right at the input.` : thd >= .01 ? `${(thd * 100).toFixed(1)}% distortion.` : `Clean, but the gain is down to ${amTimes(r.av)}.`];
    },
    figs: [amFigSheet, amFigCurve, amFigTones, amFigGain],
  },
  {
    name: "Cascode: combine two", start: { ...AM_OPEN, rs: 1e4 }, knobs: ["topo", "rd"],
    predict: ["Which node should move less to reduce Miller loading of the lower FET?", "The lower drain", "The final output"],
    hints: ["Separate the node producing current from the one producing output voltage.", "The common-gate input looks like 1/(gm + gmb), limiting the lower device’s gain.", "Compare the cascode with common source at RD = 800 Ω."],
    takeaway: "The cascode keeps the lower drain nearly still while the output swings. The upper device needs voltage headroom.",
    text: "The Miller effect needs a drain that swings. So let a common source make the current, and put a common gate on top to hold its drain still. One bias current feeds both.",
    math: ({ now: r }) => String.raw`<p>The lower drain now sees $1/g_{m2}$ instead of $R_D$, so its own gain is small:</p>
      $$A_1\approx-\frac{g_{m1}}{g_{m2}+g_{mb2}}\approx-1$$
      <p>$C_{gd}$ then counts about twice, and not ${(1 + Math.abs(r.gm * r.o.rd)).toFixed(0)} times. The resistance looking into the upper drain grows by the upper transistor's own gain:</p>
      $$R_{up}\approx r_{o1}\,g_{m2}\,r_{o2}$$
      <p>With a transistor as the load, that is what makes gains of hundreds possible.</p>
      <p>The price is headroom: the lower transistor keeps ${AM.mid} V of the 1.8 V for itself.</p>`,
    ask: "Get an inverting stage gain of at least 6 in magnitude at 1 MHz and a −3 dB bandwidth of at least 240 MHz from 10 kΩ.",
    goal({ now: r }) {
      const ok = r.av <= -6 && r.bw >= 2.4e8 && !r.starved;
      return [ok, ok ? `Gain ${amTimes(r.av)} at 1 MHz and bandwidth ${amHz(r.bw)}, against ${amHz(amRun({ ...r.o, topo: "cs" }).bw)} for one transistor with the same RD. Voltage to current, then current to current: each transistor does what it is good at.` : amBad(r) || `Gain ${amTimes(r.av)} at 1 MHz, bandwidth ${amHz(r.bw)}.`];
    },
    figs: [amFigSheet, amFigMiller, amFigGain],
  },
  {
    name: "Pick the stage", start: { ...AM_OPEN, job: 0 }, knobs: ["job", "topo", "amps", "w", "rd"],
    predict: ["Which input is preferable for sensing voltage from a 10 kΩ sensor?", "High impedance", "A 10 kΩ match"],
    hints: ["Distinguish cable termination, voltage sensing and heavy-load drive.", "For matching, Rin ≈ Rs. For voltage sensing, Rin ≫ Rs. For buffering, Rout ≪ RL.", "Try a 100 µm common gate at 2 mA for the cable, a cascode for the sensor and a follower for the 300 Ω load."],
    takeaway: "Choose a topology from the source and load impedances first. Then check gain and bandwidth separately.",
    text: "Three jobs, with three different signal sources and loads. Ask two questions each time: does the source need to be sensed, or does it need somewhere to send its current? And how hard does the load pull?",
    math: ({ now: r }) => String.raw`<p>With $1/g_m=${amTexU(1 / r.gm, "Ω")}$ now:</p>
      $$\begin{array}{l|ccc}\text{common}&|A_v|&R_{in}&R_{out}\\\hline\text{source}&g_mR_D&\infty&R_D\\\text{gate}&g_mR_D&1/g_m&R_D\\\text{drain}&\lesssim1&\infty&1/g_m\end{array}$$
      <p>These are unloaded, low-frequency approximations. An insulated gate draws no DC current, but its capacitance draws AC current. Compare the measured input impedance at 1 MHz and 1 GHz. The cascode reduces Miller multiplication.</p>
      <p>A source with a high resistance needs an $R_{in}$ far above it. A cable needs $R_{in}$ equal to its own, or it echoes. A heavy load needs $R_{out}$ far below it.</p>
      <p>This job wants ${AM_JOBS[Math.max(0, r.o.job)].want}.</p>`,
    ask: "Meet all three. A finished job stays finished while you work on the next.",
    spec: s => amDone(s).map((r, i) => [!!r, AM_JOBS[i].name, r ? r.name.toLowerCase() : AM_JOBS[i].want]),
    goal(s) {
      const done = amDone(s), r = s.now, job = AM_JOBS[Math.max(0, r.o.job)];
      if (done.every(Boolean)) return [true, `Done with ${done.map(x => x.name.toLowerCase()).join(", ")}. The editor opens the stage on screen.`];
      return [false, job.ok(r) ? "This one is done. Move to the next job." : amBad(r) || (s.tried.size > 1 ? `Zin ${amOhm(r.zin)}, gain ${amTimes(r.gain)} at 1 MHz, bandwidth ${amHz(r.bw)}. This job wants ${job.want}.` : "")];
    },
    figs: [amFigSheet, amFigMap, amFigGain],
  },
];

const amStats = ({ now: r, chapter }) => [
  [3, 4, 7].includes(chapter)
    ? ["Source to output at 1 MHz", r.dead ? "–" : amTimes(r.gain), r.dead ? "" : `Stage gain ${amTimes(r.av)}`]
    : ["Stage gain at 1 MHz", r.dead ? "–" : amTimes(r.av), r.dead ? "" : `Source to output ${amTimes(r.gain)}`],
  ["Bandwidth", amHz(r.bw), "where the gain is 3 dB down"],
  ["|Zin| at 1 MHz", amOhm(r.zin), `${amOhm(r.zinAt[AM_GHZ])} at 1 GHz`],
  chapter === 5 ? ["Distortion", r.dead ? "–" : `${(amCurve(r.o).thd * 100).toFixed(2)}%`, "of a 100 mV sine"] : ["Output resistance", amOhm(r.zout), `${(r.o.amps * AM.vdd * 1e3).toFixed(1)} mW from 1.8 V`],
];

// The stage as a schematic. The signal source rests at the input's own bias voltage, so Rs carries no bias current.
const amDesign = ({ o, c, name }) => ({ ...o, name, vg: c?.vg ?? .9, vs: c?.vs ?? 0, top: c?.top ? AM.mid + c.top.vgs : 0 });
function amBuild(sch, d, analysis) {
  const t = fetSheet(), cg = d.topo === "cg", cd = d.topo === "cd", casc = d.topo === "casc", input = cg ? "M1,s" : "M1,g", out = cd ? "M1,s" : casc ? "M2,d" : "M1,d";
  t.add("VIN", "vdc", 40, 360, { V: +(cg ? d.vs : d.vg).toFixed(5) }).add("RS", "resistor", 110, cg ? 410 : 320, { R: d.rs }).add("M1", "sky130_nfet", 300, 300, fetNfet(d.w)).wire("VIN,p1", "RS,p1").wire("RS,p2", input);
  t.gnd("VIN,p2", 40, 450).gnd("M1,b", 390, 340).add("VDD", "vdc", 560, 60, { V: AM.vdd }).gnd("VDD,p2", 560, 150);
  if (casc) t.add("M2", "sky130_nfet", 300, 200, fetNfet(d.w)).add("VB2", "vdc", 200, 230, { V: +d.top.toFixed(5) }).wire("M2,s", "M1,d").wire("M2,g", "VB2,p1").gnd("VB2,p2", 200, 310).gnd("M2,b", 390, 240);
  if (cd) t.wire("M1,d", "VDD,p1"); else t.add("RD", "resistor", 310, 110, { R: d.rd }, { rot: 90 }).wire("RD,p1", "VDD,p1").wire("RD,p2", out);
  if (cg) t.add("VG", "vdc", 220, 330, { V: +d.vg.toFixed(5) }).wire("VG,p1", "M1,g").gnd("VG,p2", 220, 500);
  if (cg || cd) t.add("IB", "idc", 320, 440, { I: d.amps }).wire("M1,s", "IB,p1").gnd("IB,p2", 320, 530);
  else if (d.topo === "deg" && d.re) t.add("RE", "resistor", 310, 430, { R: d.re }, { rot: 90 }).wire("M1,s", "RE,p1").gnd("RE,p2", 320, 500);
  else t.gnd("M1,s", 320, 400);
  const x = 470, y = cd ? 400 : 250;
  t.add("CL", "capacitor", x, y, { C: d.cl }, { rot: 90 }).wire(out, "CL,p1").gnd("CL,p2", x + 10, y + 70);
  if (d.rl) t.add("CC", "capacitor", 560, y - 30, { C: 1e-6 }).add("RL", "resistor", 640, y + 10, { R: d.rl }, { rot: 90 }).wire(out, "CC,p1").wire("CC,p2", "RL,p1").gnd("RL,p2", 650, y + 80);
  if (d.cp) t.add("CP", "capacitor", 190, 460, { C: d.cp }, { rot: 90 }).wire(input, "CP,p1").gnd("CP,p2", 200, 530);
  t.probe("in_v", "VIN,p1").probe("out_v", out).into(sch, analysis, { mode: "ac", f_start: 1e6, f_stop: 1e11, points: 101 });
}

function initAmpLab(openInEditor) {
  let stage = null;
  return async () => {
    await fetLoad();
    stage ||= labBoard({
      id: "amp-lab", title: "One transistor, three amplifiers", chapters: AM_CHAPTERS, knobs: AM_KNOBS, stats: amStats, run: amGo,
      assumptions: ({ now: { o } }) => `SKY130 TT, 27 °C · 1.8 V · L 0.15 µm · W ${o.w} µm · ID ${amUnit(o.amps, "A")} · Rs ${amOhm(o.rs)} · Cp ${amUnit(o.cp, "F")} · RL ${o.rl ? amOhm(o.rl) : "open"} · CL ${amUnit(o.cl, "F")} · Gain at 1 MHz · −3 dB bandwidth`,
      about: `One SKY130 nfet_01v8 of 0.15 µm length (two in the cascode) on a 1.8 V supply, described by tables of the PDK's own BSIM4 model at typical process and 27 °C. The lab finds the gate voltage for each bias
        current, then solves the small-signal circuit with every capacitance between gate, drain and source. Distortion follows the full device curves at low frequency. The body is at ground. Bias sources are ideal. The
        noise figure counts thermal noise of the channel, RD and RE at 100 MHz, without flicker noise. Wiring capacitance is left out.`,
      edit: ({ now }) => openInEditor(amDesign(now)),
    });
    stage.open();
  };
}
