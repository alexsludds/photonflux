// "Sizing by gm/ID": a full-screen lab that sizes a common-source amplifier with a
// transistor load in SKY130. It derives the equations of the transistor, checks them
// against the device, and then sizes from device tables.
//
// tests/test_gm_lab.py holds the finished amplifier to the circuit solver.
// Needs lab-stage.js, lab-kit.js, fet-lab.js and amp-lab.js (amUnit, amTexU).

const GM = { gbw: 5e9, cl: 100e-15, vds: FET_VDD / 2, noise: 1e8 };
const GM_FREQ = labLogRange(1e6, 1e11, 101);
const gmDevice = (kind, gmid, length, corner = "tt") => fetWithGmid({ kind, gmid, vds: GM.vds, length, corner });
const gmOverdrive = m => 2 / m.gmid;       // the least drain-source voltage, by the rule of thumb 2 / (gm/ID)

// ---------------- the equations ----------------
// Constants fitted to the tables with half of the supply from drain to source: K [A/V²], threshold [V], slope factor,
// channel length modulation [1/V] and velocity saturation [1/V]. One K serves both lengths.
const GM_UT = .02585;
const GM_LAW = { 1: { k: 220e-6, vt: .59, n: 1.4, lam: .05, th: 0 }, .15: { k: 220e-6, vt: .68, n: 1.55, lam: .4, th: 1 } };
const gmI0 = L => 2 * L.n ** 2 * L.k * GM_UT ** 2;
// The square law for a 1 µm long device, per micron of width.
const gmSquare = (vgs, vds) => { const L = GM_LAW[1], v = vgs - L.vt; return v <= 0 ? 0 : L.k * (vds < v ? v * vds - vds * vds / 2 : v * v / 2) * (1 + L.lam * vds); };
// Every region: ln²(1 + e^x) in place of the square, less what velocity saturation takes. Per micron of width.
function gmEkv(vgs, len) {
  const L = GM_LAW[len], u = 2 * L.n * GM_UT, v = u * Math.log1p(Math.exp((vgs - L.vt) / u));
  return { id: L.k / 2 / len * v * v / (1 + L.th * v) * (1 + L.lam * GM.vds), gmid: (1 - Math.exp(-v / u)) * (2 / v - L.th / (1 + L.th * v)) };
}
const gmInv = r => r.id / r.w / (gmI0(GM_LAW[1]) * (1 + GM_LAW[1].lam * GM.vds));    // inversion coefficient, 1 µm long

// The amplifier: an NFET at gm/ID = `gmid`, a PFET at `gp` as its load. `self` sizes it for its own
// output capacitance as well as for the load. Null when no width is enough.
const gmSize = labMemo(({ gmid, len, gp, lenp, self }) => {
  const n = gmDevice("n", gmid, len), p = gmDevice("p", gp, lenp), w = 2 * Math.PI * GM.gbw;
  const own = n.cdd / n.id + p.cdd / p.id;   // output capacitance per ampere
  const left = gmid - (self ? w * own : 0), amps = left > .02 * gmid ? w * GM.cl / left : null;
  return { n, p, own, amps };
});
const gmAmp = labMemo(o => {
  const { n, p, own, amps } = gmSize(o);
  const lo = gmOverdrive(n), hi = FET_VDD - gmOverdrive(p);
  const r = { o, n, p, own, amps, lo, hi, swing: 2 * Math.min(GM.vds - lo, hi - GM.vds) };
  if (!amps || amps > .02) return { ...r, amps: null };
  const w = amps / n.id, wp = amps / p.id, gm = n.gm * w, ro = 1 / (n.gds * w + p.gds * wp);
  const net = fetAc({ nodes: ["in", "out"], fets: [{ w, d: "out", g: "in", s: "0", m: n }], parts: [{ r: 1, a: "in", b: "0", quiet: true }, { r: 1 / (p.gds * wp), a: "out", b: "0", quiet: true }, { c: GM.cl + p.cdd * wp, a: "out", b: "0" }] });
  const db = GM_FREQ.map(f => { net.at(f, { in: 1 }); return 20 * Math.log10(Math.hypot(net.re[1] / net.re[0], net.im[1] / net.re[0])); });
  const i = db.findIndex(x => x < 0), gbw = i > 0 ? Math.exp(Math.log(GM_FREQ[i - 1]) + db[i - 1] / (db[i - 1] - db[i]) * Math.log(GM_FREQ[i] / GM_FREQ[i - 1])) : 0;
  const hiss = m => FET_KT4 * (m.gm + m.gds + m.gmb);
  return { ...r, w, wp, gm, ro, db, gbw, gain: gm * ro, self: own * amps, cin: n.cgg * w, noise: Math.sqrt(hiss(n) * w + hiss(p) * wp) / gm, noiseN: Math.sqrt(hiss(n) * w) / gm };
});

// One transistor on its own, for the chapters before the amplifier.
const gmOne = labMemo(({ vgs, len, w, amps, corner }) => {
  const m = amps ? fetCarrying("n", amps / w, GM.vds, len, corner) : fetAt("n", vgs, GM.vds, len, corner);
  return { m, w, id: m.id * w, gm: m.gm * w };
});
const gmRun = labMemo(o => {
  if (o.view === "curve") { const m = fetAt("n", o.vgs, o.vds, 1); return { o, m, w: 10, id: m.id * 10, gm: m.gm * 10 }; }
  if (o.view === "slope") return { o, ...gmOne({ len: 1, w: o.wide, amps: 100e-6 }) };
  if (o.view === "weak") return { o, ...gmOne({ vgs: o.vgs, len: 1, w: 10 }) };
  if (o.view === "bias") return { o, ...gmOne({ vgs: o.vgs, len: o.len, w: 10 }) };
  if (o.view === "size") return { o, ...gmOne({ len: o.len, w: o.w, amps: o.amps }) };
  if (o.view === "speed") { const m = gmDevice("n", o.gmid, o.len); return { o, m, w: 10, id: m.id * 10, gm: m.gm * 10 }; }
  if (o.view === "corner") return { o, ...gmCorner(o.corner, o.byCurrent), all: ["ss", "tt", "ff"].map(c => gmCorner(c, o.byCurrent)) };
  return gmAmp(o);
});
// The same transistor at a process corner, held at the typical gate voltage or at the typical current.
const GM_HELD = { amps: 250e-6, w: 25, len: .25 };
const gmCorner = (corner, byCurrent) => {
  const { m } = gmOne({ ...GM_HELD });
  return { corner, ...gmOne(byCurrent ? { ...GM_HELD, corner } : { len: GM_HELD.len, w: GM_HELD.w, vgs: m.vgs, corner }), typical: m.gm * GM_HELD.w };
};

// ---------------- the lab ----------------
const gmLen = v => `${v} µm`;
const GM_KNOBS = {
  vgs: { label: "Gate voltage", values: labRange(.3, 1.3, 51).map(v => +v.toFixed(2)), show: v => `${v.toFixed(2)} V` },
  vds: { label: "Drain voltage", values: labRange(.05, 1.8, 36).map(v => +v.toFixed(2)), show: v => `${v.toFixed(2)} V` },
  wide: { label: "Width", values: [5, 8, 10, 13, 16, 20, 25, 32, 40, 50, 65, 80, 100, 130, 160, 200], show: gmLen },
  amps: { label: "Drain current", values: [50, 65, 80, 100, 130, 160, 200, 250, 320, 400].map(x => x * 1e-6), show: v => amUnit(v, "A") },
  w: { label: "Width", values: [2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50], show: gmLen },
  gmid: { label: "Amplifier gm/ID", values: labRange(5, 22, 18), show: v => `${v} /V` },
  len: { label: "Amplifier length", values: [.15, .18, .25, .35, .5, .7, 1], show: gmLen },
  gp: { label: "Load gm/ID", values: labRange(4, 13, 10), show: v => `${v} /V` },
  lenp: { label: "Load length", values: [.15, .18, .25, .35, .5, .7, 1], show: gmLen },
  self: { label: "Include device capacitance in sizing", values: [false, true] },
  byCurrent: { label: "Hold the current", values: [false, true] },
  corner: { label: "Process corner", values: ["ss", "tt", "ff"], show: v => ({ ss: "slow", tt: "typical", ff: "fast" })[v] },
};
const GM_START = { view: "bias", vgs: 1.2, vds: 1.8, wide: 10, amps: 100e-6, w: 5, gmid: 18, len: .15, gp: 8, lenp: .15, self: true, byCurrent: false, corner: "tt" };
const GM_PART = .32;
const GM_LAST = { gain: 25, noise: 2.4e-9, swing: 1.35, amps: 320e-6 };
const gmV = (x, d = 1) => `${x.toFixed(d)} /V`, gmA = x => amUnit(x, "A"), gmNv = x => `${(x * 1e9).toFixed(2)} nV/√Hz`;

const GM_BY_V = { from: 0, to: 1.4, name: "Gate voltage (V)" }, GM_BY_GMID = { from: 5, to: 22, name: "gm/ID (1/V)" };
const gmGrid = labRange(.15, 1.4, 70);
const gmFigCurrent = { name: "Drain current at the selected width", legend: [["a", "BSIM4 tables"], ["ink", "now"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: GM_BY_V, y: { from: 1e-9, to: 1e-2, log: true, ticks: [[1e-9, "1 nA"], [1e-6, "1 µA"], [1e-3, "1 mA"]], name: "ID" }, lines: [{ at: gmGrid.map(v => [v, fetAt("n", v, GM.vds, r.o.len).id * r.w]), k: "a", wide: true }], dots: [{ x: r.m.vgs, y: r.id, k: "ink", r: 6 }] });
  } };
const gmFigEff = { name: "Transconductance per ampere", wide: true, legend: [["a", "BSIM4 tables"], ["ink", "now"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: GM_BY_V, y: { from: 0, to: 32, name: "gm/ID (1/V)" }, marks: [{ y: 15, k: "ok", text: "15" }],
      lines: [{ at: gmGrid.map(v => [v, fetAt("n", v, GM.vds, r.o.view === "corner" ? GM_HELD.len : r.o.len, r.o.corner).gmid]), k: "a", wide: true }], dots: [{ x: r.m.vgs, y: r.m.gmid, k: "ink", r: 6 }],
      notes: [{ x: .3, y: 28, text: "weak inversion" }, { x: .76, y: 22, text: "moderate", anchor: "start" }, { x: 1.2, y: 7, text: "strong inversion" }] });
  } };
const gmFigOutput = { name: "Current against drain voltage", wide: true, legend: [["a", "BSIM4 tables"], ["ref", "the equations"], ["ok", "VDS = Vov"], ["ink", "now"]],
  draw(svg, { now: r }) {
    const v = labRange(.05, 1.8, 71), L = GM_LAW[1], uA = 1e7, gates = [.8, .9, 1, 1.1, 1.2];      // 10 µm wide, in µA
    labPlot(svg, { x: { from: 0, to: 1.8, name: "Drain voltage (V)" }, y: { from: 0, to: 450, name: "ID (µA)" },
      lines: [...gates.map(g => ({ at: [[0, 0], ...v.map(d => [d, fetAt("n", g, d, 1).id * uA])], k: "a", thin: true })),
        { at: [[0, 0], ...v.map(d => [d, fetAt("n", r.m.vgs, d, 1).id * uA])], k: "a", wide: true }, { at: [[0, 0], ...v.map(d => [d, gmSquare(r.m.vgs, d) * uA])], k: "ref", dash: true },
        { at: labRange(0, .7, 30).map(d => [d, gmSquare(L.vt + d, d) * uA]), k: "ok", dash: true }],
      dots: [{ x: r.m.vds, y: r.id * 1e6, k: "ink", r: 6 }], notes: gates.map(g => ({ x: 1.5, y: fetAt("n", g, 1.5, 1).id * uA + 9, text: `VGS ${g.toFixed(1)} V` })) });
  } };
const gmFigTransfer = { name: "Current against gate voltage", wide: true, legend: [["a", "BSIM4 tables"], ["ref", "the equations"], ["ink", "now"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: GM_BY_V, y: { from: 0, to: 450, name: "ID (µA)" }, marks: [{ x: GM_LAW[1].vt, text: "VT" }],
      lines: [{ at: gmGrid.map(v => [v, fetAt("n", v, r.m.vds, 1).id * 1e7]), k: "a", wide: true }, { at: gmGrid.map(v => [v, gmSquare(v, r.m.vds) * 1e7]), k: "ref", dash: true }], dots: [{ x: r.m.vgs, y: r.id * 1e6, k: "ink", r: 6 }] });
  } };
const gmFigWide = { name: "gm from 100 µA", wide: true, legend: [["ref", "√(2K·W/L·ID)"], ["a", "tried on the device"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, w = labLogRange(5, 200, 40), L = GM_LAW[1];
    labPlot(svg, { x: { from: 5, to: 200, log: true, ticks: [5, 10, 20, 50, 100, 200], name: "Width (µm)" }, y: { from: 0, to: 3, name: "gm (mS)" }, marks: [{ y: 1.31, k: "ok", text: "twice the start" }],
      lines: [{ at: w.map(x => [x, 1e3 * Math.sqrt(2 * L.k * (1 + L.lam * GM.vds) * x * r.id)]), k: "ref", dash: true }, { at: s.tried.size > 3 || s.met ? w.map(x => [x, gmOne({ len: 1, w: x, amps: r.id }).gm * 1e3]) : [], k: "a" }],
      dots: [...[...s.tried].map(x => ({ x: x.w, y: x.gm * 1e3, k: "a", r: 3 })), { x: r.w, y: r.gm * 1e3, k: "ink", r: 6 }] });
  } };
const gmEffPlot = (svg, r, len, lines, notes) => labPlot(svg, { x: GM_BY_V, y: { from: 0, to: 32, name: "gm/ID (1/V)" },
  lines: [{ at: gmGrid.map(v => [v, fetAt("n", v, GM.vds, len).gmid]), k: "a", wide: true }, ...lines], dots: [{ x: r.m.vgs, y: r.m.gmid, k: "ink", r: 6 }], notes });
const gmSquareEff = len => ({ at: gmGrid.map(v => [v, v > GM_LAW[len].vt + .06 ? 2 / (v - GM_LAW[len].vt) : NaN]), k: "ref", dash: true });
const gmEkvEff = len => ({ at: gmGrid.map(v => [v, gmEkv(v, len).gmid]), k: "b", dash: true });
const gmFigSlope = { name: "gm/ID against gate voltage", wide: true, legend: [["a", "BSIM4 tables"], ["ref", "2/Vov"], ["ink", "now"]], draw(svg, { now: r }) { gmEffPlot(svg, r, 1, [gmSquareEff(1)]); } };
const gmFigEkv = { name: "gm/ID in every region", wide: true, legend: [["a", "BSIM4 tables"], ["ref", "2/Vov"], ["b", "one equation"], ["ink", "now"]],
  draw(svg, { now: r }) { gmEffPlot(svg, r, 1, [gmSquareEff(1), gmEkvEff(1)], [{ x: .3, y: 29.5, text: "weak inversion" }, { x: .8, y: 20, text: "moderate", anchor: "start" }, { x: 1.2, y: 6, text: "strong inversion" }]); } };
const gmFigShort = { name: "gm/ID of a 0.15 µm device", wide: true, legend: [["a", "BSIM4 tables"], ["ref", "2/Vov"], ["b", "full equation"], ["ink", "now"]],
  draw(svg, { now: r }) { gmEffPlot(svg, r, .15, [gmSquareEff(.15), gmEkvEff(.15)]); } };
const gmFigRegions = { name: "Current, 10 µm wide", wide: true, legend: [["a", "BSIM4 tables"], ["ref", "square law"], ["b", "one equation"], ["ink", "now"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: GM_BY_V, y: { from: 1e-10, to: 1e-2, log: true, ticks: [[1e-9, "1 nA"], [1e-6, "1 µA"], [1e-3, "1 mA"]], name: "ID" }, marks: [{ x: GM_LAW[1].vt, text: "VT" }],
      lines: [{ at: gmGrid.map(v => [v, fetAt("n", v, GM.vds, 1).id * 10]), k: "a", wide: true }, { at: gmGrid.map(v => [v, gmSquare(v, GM.vds) * 10 || NaN]), k: "ref", dash: true }, { at: gmGrid.map(v => [v, gmEkv(v, 1).id * 10]), k: "b", dash: true }],
      dots: [{ x: r.m.vgs, y: r.id, k: "ink", r: 6 }] });
  } };
const gmFigDensity = { name: "gm/ID against current per width", wide: true, legend: [["a", "0.15 µm, any width"], ["ref", "tried"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now;
    labPlot(svg, { x: { from: .1, to: 300, log: true, ticks: [.1, 1, 10, 100], name: "ID/W (µA per µm)" }, y: { from: 0, to: 26, name: "gm/ID (1/V)" }, marks: [{ y: 15, k: "ok", text: "15" }],
      lines: [{ at: s.tried.size > 2 || s.met ? labLogRange(.1, 300, 60).map(j => [j, fetCarrying("n", j * 1e-6, GM.vds, r.o.len).gmid]) : [], k: "a" }],
      dots: [...[...s.tried].map(x => ({ x: x.id / x.w * 1e6, y: x.m.gmid, k: "ref" })), { x: r.id / r.w * 1e6, y: r.m.gmid, k: "ink", r: 6 }] });
  } };
const gmFigPlane = { name: "Width and current", legend: [["ok", "gm/ID = 15"], ["b", "gm = 2 mS"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, j = gmDevice("n", 15, .15).id, widths = labLogRange(2, 60, 40);
    labPlot(svg, { x: { from: 2, to: 60, log: true, ticks: [2, 5, 10, 20, 50], name: "Width (µm)" }, y: { from: 40, to: 500, log: true, ticks: [50, 100, 200, 400], name: "Current (µA)" },
      lines: [{ at: widths.map(w => [w, w * j * 1e6]), k: "ok", dash: true }, { at: s.tried.size > 3 || s.met ? widths.map(w => [w, 1e6 * labRoot(i => gmOne({ len: .15, w, amps: i }).gm - 2e-3, 5e-5, 1e-3, 24)]) : [], k: "b" }],
      dots: [...[...s.tried].map(x => ({ x: x.w, y: x.id * 1e6, k: "ref", r: 3 })), { x: r.w, y: r.id * 1e6, k: "ink", r: 6 }] });
  } };
const GM_SWEEP = labRange(5, 22, 35);
const gmFigSpeed = { name: "Speed against efficiency", legend: [["b", "transit frequency"], ["ink", "now"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: GM_BY_GMID, y: { from: .1, to: 100, log: true, ticks: [.1, 1, 10, 100], name: "fT (GHz)" }, lines: [{ at: GM_SWEEP.map(g => [g, gmDevice("n", g, r.o.len).ft / 1e9]), k: "b", wide: true }], dots: [{ x: r.o.gmid, y: r.m.ft / 1e9, k: "ink", r: 6 }] });
  } };
const gmFigMerit = { name: "Their product", legend: [["a", "gm/ID × fT"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, f = m => m.ft / 1e9 * m.gmid;
    labPlot(svg, { x: GM_BY_GMID, y: { from: 0, to: 400, name: "GHz/V" }, lines: [{ at: s.tried.size > 4 || s.met ? GM_SWEEP.map(g => [g, f(gmDevice("n", g, r.o.len))]) : [], k: "a" }],
      dots: [...[...s.tried].map(x => ({ x: x.o.gmid, y: f(x.m), k: "a", r: 3 })), { x: r.o.gmid, y: f(r.m), k: "ink", r: 6 }] });
  } };
const gmFigSheet = { name: "Common source with a current-source load", wide: true,
  draw(svg, { now: r }) {
    const { line, fet, rail, dot, text, gnd, cap } = fetArt;
    const parts = [rail(162, 12), text(180, 16, "1.8 V"), fet(162, 12, "b", true),
      line([128, 37], [110, 37]), text(104, 41, "Fixed bias", "b", "end"),
      line([162, 62], [162, 92]), dot(162, 77), line([162, 77], [517, 77]),
      fet(162, 92, "a"), gnd(162, 142), line([128, 117], [110, 117]), text(104, 121, "Ideal input", "a", "end"),
      text(180, 41, "PFET load", "b"), text(180, 121, "NFET", "a"), text(370, 64, "Output at 0.9 V bias", "ref", "middle")];
    for (const [x, label, value, k] of [[316, "Cdd,p", r.p.cdd * r.wp, "b"], [416, "Cdd,n", r.n.cdd * r.w, "a"], [517, "CL", GM.cl, "ref"]]) {
      parts.push(dot(x, 77), cap(x, 77), gnd(x, 111), text(x + 15, 96, label, k), text(x, 140, amUnit(value, "F"), k, "middle"));
    }
    if (r.amps) parts.push(text(310, 22, `gm,n = ${amUnit(r.gm, "S")} · ID = ${gmA(r.amps)}`),
      text(310, 40, `gds,n = ${amUnit(r.n.gds * r.w, "S")} · gds,p = ${amUnit(r.p.gds * r.wp, "S")}`));
    else parts.push(text(310, 33, "No feasible sizing at this bias", "bad"));
    fetDraw(svg, parts, "0 0 600 160");
  } };
const gmFigBode = { name: "Gain of the finished amplifier", wide: true, legend: [["a", "every capacitance counted"], ["ok", "the target"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: AM_BY_F, y: { from: -20, to: 40, name: "Gain (dB)" }, marks: [{ y: 0 }, { x: GM.gbw, k: "ok", text: "5 GHz" }], lines: [{ at: r.amps ? r.db.map((v, i) => [GM_FREQ[i], v]) : [], k: "a", wide: true }], dots: r.amps ? [{ x: r.gbw, y: 0, k: "ink", r: 6, text: amUnit(r.gbw, "Hz") }] : [] });
  } };
const gmFigCaps = { name: "What the output has to charge", legend: [["a", "the load"], ["bad", "the transistors"]],
  draw(svg, { now: r }) {
    const own = r.amps ? r.self * 1e15 : 0;
    labPlot(svg, { x: { from: 0, to: 2.4, ticks: [[.6, "load"], [1.7, "transistors"]], name: "" }, y: { from: 0, to: 160, name: "Capacitance (fF)" }, bands: [{ x: [.25, .95], y: [0, 100], k: "a" }, { x: [1.35, 2.05], y: [0, Math.min(160, own)], k: "bad" }],
      notes: [{ x: .6, y: 104, text: "100 fF", k: "a" }, { x: 1.7, y: Math.min(148, own + 4), text: r.amps ? `${own.toFixed(0)} fF` : "No sizing", k: "bad" }] });
  } };
const gmFigCost = { name: "Current for 5 GHz into 100 fF", legend: [["ref", "load only"], ["a", "with its own capacitance"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, at = self => GM_SWEEP.map(gmid => [gmid, (gmSize({ ...r.o, gmid, self }).amps || NaN) * 1e6]);
    labPlot(svg, { x: GM_BY_GMID, y: { from: 0, to: 900, name: "Current (µA)" }, lines: [{ at: at(false), k: "ref", dash: true }, { at: s.tried.size > 4 || s.met || s.chapter > 7 ? at(true) : [], k: "a" }],
      dots: [...[...s.tried].filter(x => x.amps).map(x => ({ x: x.o.gmid, y: x.amps * 1e6, k: "a", r: 3 })), ...r.amps ? [{ x: r.o.gmid, y: r.amps * 1e6, k: "ink", r: 6 }] : []] });
  } };
const gmFigWidth = { name: "Width it takes", legend: [["b", "amplifier"], ["ink", "now"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: GM_BY_GMID, y: { from: 5, to: 2000, log: true, ticks: [10, 100, 1000], name: "Width (µm)" }, lines: [{ at: GM_SWEEP.map(gmid => { const x = gmSize({ ...r.o, gmid }); return [gmid, x.amps ? x.amps / x.n.id : NaN]; }), k: "b", wide: true }], dots: r.amps ? [{ x: r.o.gmid, y: r.w, k: "ink", r: 6 }] : [] });
  } };
const gmFigGain = { name: "Gain against current", legend: [["a", "each amplifier length"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, lens = GM_KNOBS.len.values;
    labPlot(svg, { x: { from: 150, to: 600, name: "Current (µA)" }, y: { from: 0, to: 70, name: "Gain (V/V)" }, marks: [{ y: GM_LAST.gain, k: "ok", text: `${GM_LAST.gain}` }],
      lines: [{ at: lens.map(len => gmAmp({ ...r.o, len })).filter(x => x.amps).map(x => [x.amps * 1e6, x.gain]), k: "a", thin: true }],
      dots: [...lens.map(len => gmAmp({ ...r.o, len })).filter(x => x.amps && x.amps < 6e-4).map(x => ({ x: x.amps * 1e6, y: x.gain, k: "a", r: 3, text: String(x.o.len) })), ...r.amps ? [{ x: r.amps * 1e6, y: r.gain, k: "ink", r: 6 }] : []] });
  } };
const gmFigShare = { name: "Input noise by load bias", legend: [["a", "amplifier alone"], ["bad", "with the load"], ["ink", "now"]],
  draw(svg, { now: r }) {
    const v = GM_KNOBS.gp.values.map(gp => gmAmp({ ...r.o, gp })).filter(x => x.amps);
    labPlot(svg, { x: { from: 4, to: 13, name: "Load gm/ID (1/V)" }, y: { from: 0, to: 4, name: "nV/√Hz" }, lines: [{ at: v.map(x => [x.o.gp, x.noiseN * 1e9]), k: "a" }, { at: v.map(x => [x.o.gp, x.noise * 1e9]), k: "bad", wide: true }], dots: r.amps ? [{ x: r.o.gp, y: r.noise * 1e9, k: "ink", r: 6 }] : [] });
  } };
const gmLoadPart = r => 1 - (r.noiseN / r.noise) ** 2;    // the load's share of the noise power
const gmFigLoad = { name: "The load's share of the noise", legend: [["bad", "PFET"], ["ok", "the target"], ["ink", "now"]],
  draw(svg, { now: r }) {
    const v = GM_KNOBS.gp.values.map(gp => gmAmp({ ...r.o, gp })).filter(x => x.amps);
    labPlot(svg, { x: { from: 4, to: 13, name: "Load gm/ID (1/V)" }, y: { from: 0, to: 60, name: "Share of the power (%)" }, marks: [{ y: GM_PART * 100, k: "ok" }], lines: [{ at: v.map(x => [x.o.gp, gmLoadPart(x) * 100]), k: "bad", wide: true }], dots: r.amps ? [{ x: r.o.gp, y: gmLoadPart(r) * 100, k: "ink", r: 6 }] : [] });
  } };
const gmFigSwing = { name: "Estimated swing around 0.9 V", legend: [["ok", "symmetric swing"], ["bad", "device headroom"]],
  draw(svg, { now: r }) {
    const { lo, hi, swing } = r;
    labPlot(svg, { x: { from: 0, to: 1, ticks: [], name: "" }, y: { from: 0, to: 1.8, name: "Output voltage (V)" }, bands: [{ y: [0, lo], k: "bad" }, { y: [GM.vds - swing / 2, GM.vds + swing / 2], k: "ok" }, { y: [hi, 1.8], k: "bad" }],
      notes: [{ x: .5, y: lo / 2 - .03, text: `amplifier ${(lo * 1e3).toFixed(0)} mV`, k: "bad" }, { x: .5, y: GM.vds, text: `${swing.toFixed(2)} Vpp`, k: "ok" }, { x: .5, y: (hi + 1.8) / 2 - .03, text: `load ${(gmOverdrive(r.p) * 1e3).toFixed(0)} mV`, k: "bad" }] });
  } };
const gmFigCorner = { name: "Transconductance across the corners", wide: true, legend: [["bad", "gate voltage held"], ["ok", "current held"], ["ref", "± 10%"]],
  draw(svg, { now: r }) {
    const at = held => ["ss", "tt", "ff"].map((c, i) => [i + (held ? .08 : -.08), gmCorner(c, held).gm * 1e3]), t = r.typical * 1e3, me = ["ss", "tt", "ff"].indexOf(r.o.corner);
    labPlot(svg, { x: { from: -.5, to: 2.5, ticks: [[0, "slow"], [1, "typical"], [2, "fast"]], name: "" }, y: { from: 0, to: 6, name: "gm (mS)" }, bands: [{ y: [t * .9, t * 1.1], k: "ref" }],
      lines: [{ at: at(false), k: "bad", dash: r.o.byCurrent, wide: !r.o.byCurrent }, { at: r.o.byCurrent ? at(true) : [], k: "ok", wide: true }], dots: [{ x: me + (r.o.byCurrent ? .08 : -.08), y: r.gm * 1e3, k: "ink", r: 6 }] });
  } };

const gmProduct = r => r.m.gmid * r.m.ft, gmBest = labMemo(({ len }) => Math.max(...GM_KNOBS.gmid.values.map(g => { const m = gmDevice("n", g, len); return m.gmid * m.ft; })));
const gmLeast = o => Math.min(...GM_KNOBS.gmid.values.map(gmid => gmSize({ ...o, gmid }).amps || Infinity));
const gmStuck = "Self-loading leaves too little drive for a practical 5 GHz design. Try a lower gm/ID or a shorter device.";
const GM_CHAPTERS = [
  {
    name: "From charge to current", start: { ...GM_START, view: "curve", vgs: .8, vds: 1.8 }, knobs: ["vgs", "vds"],
    predict: ["At fixed gate bias above threshold, where is ID least sensitive to drain voltage?", "In saturation", "Near zero drain voltage"],
    hints: ["Set the gate voltage for the target current before reducing drain voltage.", "The square law gives Vov ≈ √(2ID L/KW). Saturation starts at VDS ≈ Vov.", "At 200 µA the estimate is 0.43 V overdrive. Add 0.59 V for the gate bias, then try 0.45 V at the drain."],
    takeaway: "Gate overdrive sets both strong-inversion current and the approximate minimum drain voltage for saturation.",
    text: `Start with the equations. A gate and a channel are the two plates of a capacitor. The gate sets how much charge there is, and the drain pulls it along. Here is a long transistor, 10 µm wide and
      1 µm long, with its source and body grounded.`,
    math: ({ now: r }) => { const L = GM_LAW[1], ov = r.m.vgs - L.vt; return String.raw`<p>Where the channel sits at $V(x)$, the charge per area is what the gate has beyond threshold:</p>
      $$Q=C_{ox}\,(V_{GS}-V_T-V(x))$$
      <p>It drifts at $\mu\,dV/dx$. Charge times width times speed is the current:</p>
      $$I_D=\mu C_{ox}W\,(V_{GS}-V_T-V)\,\frac{dV}{dx}$$
      <p>$I_D$ is the same all along the channel. Integrate from source to drain, with $K=\mu C_{ox}$ and $V_{ov}=V_{GS}-V_T$:</p>
      $$I_D=K\frac WL\left(V_{ov}V_{DS}-\frac{V_{DS}^2}2\right)$$
      <p>This is the <b>triode</b> region. At $V_{DS}=V_{ov}$ the charge at the drain runs out, and the current stops growing. That is <b>saturation</b>:</p>
      $$I_D=\frac K2\frac WL\,V_{ov}^2\,(1+\lambda V_{DS})$$
      <p>The small $\lambda$ models channel shortening as the drain pulls harder. For a continuous fit the plot multiplies both regions by $1+\lambda V_{DS}$. A fit to this device gives $K=220\ \mu\text{A/V}^2$, $V_T=${L.vt}$ V and $\lambda=${L.lam}\ \text{V}^{-1}$. Now:</p>
      ${ov <= 0 ? `$$V_{ov}=${ov.toFixed(2)}\\ \\text{V}$$<p>Below threshold these equations give no current at all.</p>`
        : `$$V_{ov}=${ov.toFixed(2)}\\ \\text{V},\\quad I_D=${amTexU(gmSquare(r.m.vgs, r.m.vds) * 10, "A")}$$<p>from the ${r.m.vds < ov ? "triode" : "saturation"} equation. The device model says $${amTexU(r.id, "A")}$.</p>`}
      <p>A PFET obeys the same equations with every sign flipped and a smaller $\mu$.</p>`; },
    ask: "Carry 200 µA, within 5%, in saturation with as little drain voltage as possible. Work out both voltages first.",
    goal({ now: r, tried }) {
      const ov = r.m.vgs - GM_LAW[1].vt, right = Math.abs(r.id / 200e-6 - 1) <= .05, ok = right && r.m.vds >= ov && r.m.vds <= ov + .1;
      return [ok, ok ? `${gmA(r.id)} at an overdrive of ${ov.toFixed(2)} V. By hand: Vov = √(2 · 200 µA / (220 µA/V² · 10)) = 0.43 V, so VGS = 1.02 V, and VDS must be at least the same 0.43 V. Overdrive sets the current, and it is also the voltage you must give up.`
        : tried.size < 2 ? "" : !right ? `${gmA(r.id)}. ${r.id < 200e-6 ? "Too little." : "Too much."}` : r.m.vds < ov ? "In triode. Any change at the drain now changes the current." : `Saturated, but the drain has ${((r.m.vds - ov) * 1e3).toFixed(0)} mV more than it needs.`];
    },
    figs: [gmFigOutput, gmFigTransfer],
  },
  {
    name: "Slopes: gm and gds", start: { ...GM_START, view: "slope", wide: 10 }, knobs: ["wide"],
    predict: ["In the square law, what width increase doubles gm at fixed current?", "Fourfold", "Twofold"],
    hints: ["A wider device carries the same current at less overdrive.", "At constant ID and L, gm scales as √W. Compare that prediction with the device table.", "Start at 40 µm, then try the next width if the model falls short."],
    takeaway: "The square law predicts diminishing returns with width. Near threshold the measured gm grows even more slowly.",
    text: "An amplifier lives on small changes, so differentiate the current. The same gm comes out in three forms, and each answers a different question. The current is held at 100 µA here, and only the width moves.",
    math: ({ now: r }) => { const L = GM_LAW[1], ov = Math.sqrt(2 * r.id / (L.k * r.w * (1 + L.lam * GM.vds))); return String.raw`<p>In saturation, leaving out the small $\lambda$ term, the gate's slope is</p>
      $$g_m=\frac{\partial I_D}{\partial V_{GS}}=K\frac WL V_{ov}$$
      <p>Put $I_D=\frac K2\frac WLV_{ov}^2$ back in, to remove $V_{ov}$ or to remove $W/L$:</p>
      $$g_m=\sqrt{2K\tfrac WL I_D}=\frac{2I_D}{V_{ov}}$$
      <p>The drain's slope is an unwanted one. It limits the gain:</p>
      $$g_{ds}=\frac{\partial I_D}{\partial V_{DS}}\approx\lambda I_D,\quad \frac{g_m}{g_{ds}}\approx\frac2{\lambda V_{ov}}$$
      <p>Divide the last form of $g_m$ by the current:</p>
      $$\boxed{\frac{g_m}{I_D}=\frac2{V_{ov}}}$$
      <p>The ratio measures how much transconductance each ampere buys. Only in this square-law approximation is it exactly twice the reciprocal of overdrive. Now:</p>
      $$\begin{array}{l|cc}&\text{equation}&\text{device}\\\hline V_{GS}-V_T\ (\text{V})&${ov.toFixed(3)}&${(r.m.vgs - L.vt).toFixed(3)}\\g_m\ (\text{mS})&${(2e3 * r.id / ov).toFixed(2)}&${(r.gm * 1e3).toFixed(2)}\\g_m/I_D\ (\text{V}^{-1})&${(2 / ov).toFixed(1)}&${r.m.gmid.toFixed(1)}\end{array}$$`; },
    ask: "Double gm to at least 1.31 mS at the same current, in the least width. Which form of gm tells you the width?",
    goal({ now: r, tried }) {
      const ok = r.gm >= 1.31e-3 && r.w <= 50;
      return [ok, ok ? `The square root says 4 times the width, 40 µm. The real device needs ${r.w} µm. Its overdrive is down to ${((r.m.vgs - GM_LAW[1].vt) * 1e3).toFixed(0)} mV, and there the square law promises more gm than you get. The next chapter says why.`
        : tried.size < 2 ? "" : r.gm < 1.31e-3 ? `${(r.gm * 1e3).toFixed(2)} mS.${r.w === 40 ? " The equation promised twice the gm here, and the device falls short." : ""}` : `${(r.gm * 1e3).toFixed(2)} mS, but wider than it has to be.`];
    },
    figs: [gmFigWide, gmFigSlope],
  },
  {
    name: "Below threshold", start: { ...GM_START, view: "weak", vgs: .9 }, knobs: ["vgs"],
    predict: ["As gate bias falls below threshold, what happens to gm/ID?", "Approaches a finite ceiling", "Grows without limit"],
    hints: ["Compare the exponential current law to the square law.", "If ID is exponential, its derivative is proportional to ID. Find where ID equals the reference current for IC = 1.", "Try VGS near 0.62 V and read IC."],
    takeaway: "In weak inversion, gm/ID tends to 1/(nUT). The inversion coefficient locates the transition without a sharp threshold.",
    text: "As overdrive goes to zero, 2/Vov goes to infinity. No device does that. Near threshold a second kind of current takes over, and one more equation joins the two.",
    math: ({ now: r }) => { const L = GM_LAW[1], ic = gmInv(r), root = Math.sqrt(ic); return String.raw`<p>Below threshold the channel is a barrier. Carriers climb it by heat and diffuse across, so the current is exponential, as in a bipolar transistor. With $U_T=kT/q=25.9$ mV,</p>
      $$I_D\propto\frac WL\,e^{(V_{GS}-V_T)/nU_T}$$
      <p>The gate moves the barrier through a divider of oxide and depletion capacitance, $n=1+C_{dep}/C_{ox}\approx${L.n}$. Differentiate, and the current drops out:</p>
      $$\frac{g_m}{I_D}=\frac1{nU_T}=${(1 / (L.n * GM_UT)).toFixed(1)}\ \text{V}^{-1}$$
      <p>That is the ceiling. One expression holds on both sides (the EKV form, without $\lambda$):</p>
      $$I_D=I_0\frac WL\ln^2\!\left(1+e^{(V_{GS}-V_T)/2nU_T}\right)$$
      <p>with $I_0=2n^2KU_T^2=${(gmI0(L) * 1e6).toFixed(2)}\ \mu\text{A}$. Far above threshold it is the square law, far below the exponential. Measure the current in units of $I_0W/L$, the <b>inversion coefficient</b>:</p>
      $$IC=\frac{I_D}{I_0\,W/L}=${ic < .01 ? labTex(ic) : ic.toFixed(ic < 10 ? 2 : 0)}$$
      <p>and the voltages disappear altogether:</p>
      $$\boxed{\frac{g_m}{I_D}=\frac1{nU_T}\,\frac{1-e^{-\sqrt{IC}}}{\sqrt{IC}}}=${((1 - Math.exp(-root)) / root / (L.n * GM_UT)).toFixed(1)}\ \text{V}^{-1}$$
      <p>The device model says ${r.m.gmid.toFixed(1)}.</p>`; },
    ask: "Bias the transistor in the middle of moderate inversion: IC = 1, within 20%.",
    goal({ now: r, tried }) {
      const ic = gmInv(r), ok = Math.abs(ic - 1) <= .2;
      return [ok, ok ? `gm/ID is ${r.m.gmid.toFixed(0)}, about two thirds of the ceiling. Overdrive is only ${labSign((r.m.vgs - GM_LAW[1].vt) * 1e3)} mV here and says little. IC, or gm/ID itself, describes the bias in every region. That is why designers use gm/ID as the knob.`
        : tried.size < 2 ? "" : ic > 1 ? `IC is ${ic.toFixed(ic < 10 ? 1 : 0)}, ${ic > 10 ? "strong inversion" : "still on the strong side"}.` : `IC is ${ic < .01 ? "under 0.01" : ic.toFixed(2)}, ${ic < .1 ? "weak inversion" : "a little too weak"}.`];
    },
    figs: [gmFigRegions, gmFigEkv],
  },
  {
    name: "A short transistor", start: GM_START, knobs: ["vgs"],
    predict: ["At high overdrive, how does velocity saturation affect gm/ID relative to the square law?", "Reduces it", "Raises it"],
    hints: ["High electric fields limit how fast charge moves.", "The correction subtracts θ/(1 + θVov) from 2/Vov in strong inversion. Use the device curve near threshold.", "Approach 0.74 V from above while watching gm/ID."],
    takeaway: "A short device departs from the square law. Use measured or simulated device tables at the intended length and bias.",
    text: "Fast circuits use the shortest length, 0.15 µm. The same K still holds, but the field along the channel is almost seven times higher, and carriers stop getting faster. One more factor repairs the equation.",
    math: ({ now: r }) => String.raw`<p>Velocity levels off near $v_{sat}$, so strong inversion loses current as overdrive grows:</p>
      $$I_D=\frac K2\frac WL\,\frac{V_{ov}^2}{1+\theta V_{ov}},\quad\theta\approx\frac{\mu}{2v_{sat}L}$$
      <p>At high overdrive the current grows with $V_{ov}$ rather than its square, and $g_m$ stops growing. Differentiate:</p>
      $$\frac{g_m}{I_D}=\frac2{V_{ov}}-\frac{\theta}{1+\theta V_{ov}}$$
      <p>A fit gives $\theta=${GM_LAW[.15].th}\ \text{V}^{-1}$, and other constants moved too: $V_T=${GM_LAW[.15].vt}$ V, $n=${GM_LAW[.15].n}$, and $\lambda=${GM_LAW[.15].lam}\ \text{V}^{-1}$, eight times larger. Joined to weak inversion as before:</p>
      $$\begin{array}{l|c}&g_m/I_D\ (\text{V}^{-1})\\\hline 2/V_{ov}&${r.m.vgs > GM_LAW[.15].vt + .01 ? (2 / (r.m.vgs - GM_LAW[.15].vt)).toFixed(1) : "-"}\\\text{full equation}&${gmEkv(r.m.vgs, .15).gmid.toFixed(1)}\\\text{device}&${r.m.gmid.toFixed(1)}\end{array}$$
      <p>So the equations explain the shape. But every length, drain voltage and process corner needs its own constants, and the capacitances need more. From here on, read the numbers from tables, and use the equations to know what to expect.</p>`,
    ask: "Bias the transistor at a gm/ID of 15, within 0.55 /V.",
    goal: ({ now: r, tried }) => { const ok = Math.abs(r.m.gmid - 15) <= .55; return [ok, ok ? `${r.m.gmid.toFixed(1)} at ${r.m.vgs.toFixed(2)} V, only ${((r.m.vgs - GM_LAW[.15].vt) * 1e3).toFixed(0)} mV above threshold. This is moderate inversion, where 2/Vov is far off and many good analog designs sit.` : tried.size > 1 ? `${r.m.gmid.toFixed(1)}. ${r.m.gmid < 15 ? "Less gate voltage makes it more efficient." : "Too close to weak inversion."}` : ""]; },
    figs: [gmFigCurrent, gmFigShort],
  },
  {
    name: "Width drops out", start: { ...GM_START, view: "size", amps: 100e-6, w: 5 }, knobs: ["amps", "w"],
    predict: ["If ID and W both double at fixed length and drain voltage, what happens to gm/ID?", "It stays constant", "It doubles"],
    hints: ["Keep the current per micron fixed to preserve the inversion level.", "Compute ID = gm/(gm/ID), then use the density curve to get W = ID/(ID/W).", "Try 130 µA and 16 µm. Check the two tolerances independently."],
    takeaway: "Current density fixes gm/ID for a given device and bias. Scaling width and current together scales gm.",
    text: "Two of the same transistor side by side carry twice the current and have twice the gm. So gm/ID cannot depend on width or current alone, only on their ratio. Every width falls on one curve.",
    math: ({ now: r }) => String.raw`<p>Current, $g_m$ and every capacitance grow with $W$, so</p>
      $$\frac{g_m}{I_D}=f\!\left(\frac{I_D}W\right),\quad \frac{I_D}W=${(r.id / r.w * 1e6).toFixed(1)}\ \frac{\mu\text{A}}{\mu\text{m}}$$
      <p>That is the whole method, in three steps:</p>
      $$\begin{aligned}I_D&=\frac{g_m}{(g_m/I_D)}\\[4pt]W&=\frac{I_D}{(I_D/W)}\end{aligned}$$
      <p>Choose $g_m/I_D$, get the current from the $g_m$ you need, and read the current per width off the curve.</p>
      <p>Now $g_m=${(r.gm * 1e3).toFixed(2)}$ mS at $g_m/I_D=${r.m.gmid.toFixed(1)}$.</p>`,
    ask: "Make 2 mS at a gm/ID of 15. Both within 8%.",
    goal({ now: r, tried }) {
      const ok = Math.abs(r.gm / 2e-3 - 1) <= .08 && Math.abs(r.m.gmid / 15 - 1) <= .08;
      return [ok, ok ? `${gmA(r.id)} in ${r.w} µm. By hand: 2 mS / 15 = 133 µA, and at 15 the table gives ${(gmDevice("n", 15, .15).id * 1e6).toFixed(1)} µA per µm, so W = ${(133 / gmDevice("n", 15, .15).id / 1e6).toFixed(0)} µm. No iteration.` : tried.size > 1 ? `${(r.gm * 1e3).toFixed(2)} mS at ${r.m.gmid.toFixed(1)}. ${Math.abs(r.m.gmid / 15 - 1) > .08 ? (r.m.gmid < 15 ? "Too much current for this width." : "Too little current for this width.") : "Scale width and current together."}` : ""];
    },
    figs: [gmFigDensity, gmFigPlane, gmFigCurrent],
  },
  {
    name: "Speed costs efficiency", start: { ...GM_START, view: "speed", gmid: 20 }, knobs: ["gmid"],
    predict: ["Does the highest gm/ID also maximize transit frequency?", "No, capacitance per ampere rises", "Yes, gm/ID sets speed by itself"],
    hints: ["Follow the speed and efficiency curves as the bias weakens.", "Compare (gm/ID)·fT with fT ≈ gm/(2πCgg) across the bias range.", "Try gm/ID near 10 /V and compare the product on either side."],
    takeaway: "A useful compromise depends on the speed target. Maximizing gm/ID alone can leave too much gate capacitance.",
    text: "Then why not always sit in weak inversion? Because a transistor that carries little current per micron still has all the capacitance of that micron.",
    math: ({ now: r }) => String.raw`<p>The transit frequency says how fast a transistor can drive another one like itself:</p>
      $$f_T=\frac{g_m}{2\pi C_{gg}}=${amTexU(r.m.ft, "Hz")}$$
      <p>In the square law $g_m=\mu C_{ox}\frac WLV_{ov}$ and $C_{gg}\approx\frac23WLC_{ox}$, so</p>
      $$\frac{g_m}{I_D}=\frac2{V_{ov}},\quad f_T=\frac{3\mu V_{ov}}{4\pi L^2}$$
      <p>One falls as the other rises, and their product would be constant. Real devices do worse at both ends: weak inversion loses speed exponentially, and strong inversion runs into velocity saturation.</p>
      $$\frac{g_m}{I_D}f_T=${(gmProduct(r) / 1e9).toFixed(0)}\ \text{GHz/V}$$`,
    ask: "Find the gm/ID with the best product of the two.",
    goal({ now: r, tried }) { const ok = gmProduct(r) >= .985 * gmBest({ len: r.o.len }); return [ok, ok ? `The peak is near gm/ID = ${r.o.gmid}, at ${(r.m.ft / 1e9).toFixed(0)} GHz and ${r.m.vgs.toFixed(2)} V. A circuit that needs all the speed starts here. One that needs less moves to the right and saves current.` : tried.size > 1 ? `${(gmProduct(r) / 1e9).toFixed(0)} GHz/V.` : ""]; },
    figs: [gmFigSpeed, gmFigMerit, gmFigEff],
  },
  {
    name: "A first amplifier", start: { ...GM_START, view: "amp", gmid: 16, self: false }, knobs: ["gmid", "self"],
    predict: ["If sizing ignores both drain capacitances, where will unity gain occur?", "Below the 5 GHz target", "Above the 5 GHz target"],
    hints: ["Pin the load-only result and inspect the two drain contributions.", "Use gm = 2πfu(CL + Cdd,n + Cdd,p). Both devices grow as the required current rises.", "Keep gm/ID at 16 /V and enable device capacitance in sizing."],
    takeaway: "Extra width buys transconductance and adds capacitance. Include both effects when solving for current, then verify the AC crossing.",
    text: "Now size something. A common source with a PFET as its load must drive 100 fF with unity gain at 5 GHz. That fixes gm, gm/ID fixes the current, and the table fixes the widths.",
    math: ({ now: r }) => String.raw`<p>For high DC gain and a dominant output pole, unity gain occurs approximately where</p>
      $$g_m=2\pi f_u C$$
      <p>With only the load, $g_m=2\pi\cdot5\ \text{GHz}\cdot100\ \text{fF}=3.14$ mS.</p>
      <p>But the drains hang on the output too, and they grow with the current:</p>
      $$C=C_L+\underbrace{\left(\frac{C_{dd}}{I_D}\bigg|_n+\frac{C_{dd}}{I_D}\bigg|_p\right)}_{c}I_D$$
      <p>Solve both for the current:</p>
      $$I_D=\frac{2\pi f_uC_L}{g_m/I_D-2\pi f_u\,c}${r.amps ? `=${amTexU(r.amps, "A")}` : ""}$$
      <p>${r.o.self ? "Sizing now counts both drain capacitances." : "Sizing currently assumes only the 100 fF load. The AC simulation always includes both devices."}</p>`,
    ask: "Include both drain capacitances in sizing and reach at least 4.925 GHz (98.5% of target).",
    goal({ now: r }) { const ok = !!r.amps && r.gbw >= .985 * GM.gbw && r.o.self; return [ok, ok ? `${amUnit(r.gbw, "Hz")} with ${gmA(r.amps)}, in ${r.w.toFixed(0)} µm. The hand calculation gave ${gmA(gmSize({ ...r.o, self: false }).amps)}. The difference is the current that the amplifier needs to drive itself.` : !r.amps ? gmStuck : `${amUnit(r.gbw, "Hz")}. ${r.o.self ? "" : `The transistors themselves add ${(r.self * 1e15).toFixed(0)} fF to the output.`}`]; },
    figs: [gmFigSheet, gmFigCaps, gmFigCost, gmFigBode],
  },
  {
    name: "The cheapest bias", start: { ...GM_START, view: "amp", gmid: 8 }, knobs: ["gmid"],
    predict: ["At fixed bandwidth, will the highest available gm/ID minimize current?", "No, self-loading can dominate", "Yes, higher efficiency always wins"],
    hints: ["Follow the required width toward weak inversion.", "The denominator gm/ID − 2πfu·c must stay positive. The capacitance per ampere c rises sharply at low current density.", "Compare 12, 17 and 21 /V. Look for the lowest feasible current."],
    takeaway: "Choose a bias near the current minimum. A slightly stronger inversion level can save considerable input capacitance.",
    text: "Same target, and the sizing now counts everything. Move toward weak inversion to save current, and keep going.",
    math: ({ now: r }) => String.raw`<p>In the formula</p>
      $$I_D=\frac{2\pi f_uC_L}{g_m/I_D-2\pi f_u\,c}$$
      <p>$g_m/I_D$ rises slowly to the right. The capacitance per ampere $c$ explodes there, because</p>
      $$c=\frac{C_{dd}/W}{I_D/W}$$
      <p>and the current per width falls by decades. Now $g_m/I_D=${r.o.gmid}$, and the amplifier's own capacitance takes $${(2 * Math.PI * GM.gbw * r.own).toFixed(1)}$ of it.</p>
      <p>Required current diverges as the denominator approaches zero. The lab stops when less than 2% of the drive remains or current exceeds 20 mA.</p>`,
    ask: "Find the gm/ID that needs the least current.",
    goal({ now: r, tried }) { const ok = !!r.amps && r.amps <= 1.01 * gmLeast(r.o); return [ok, ok ? `${gmA(r.amps)} at gm/ID = ${r.o.gmid}, and ${r.w.toFixed(0)} µm wide. The optimum is flat. One or two units to the left cost a few percent of current and save half of the ${(r.cin * 1e15).toFixed(0)} fF that the stage before has to drive.` : !r.amps ? gmStuck : tried.size > 1 ? `${gmA(r.amps)}, ${r.w.toFixed(0)} µm.` : ""]; },
    figs: [gmFigSheet, gmFigCost, gmFigWidth, gmFigBode],
  },
  {
    name: "Length buys gain", start: { ...GM_START, view: "amp", gmid: 14 }, knobs: ["len", "lenp"],
    predict: ["Which device should you lengthen first for more gain at fixed gm?", "The one with larger gds", "The one with smaller gds"],
    hints: ["Both drains share the output voltage, so their currents add.", "The gain magnitude is gm,n/(gds,n + gds,p). Compare the conductances per ampere before changing length.", "Try 0.25 µm for each device and check the 280 µA limit."],
    takeaway: "Use length where it reduces the largest output conductance. Recheck the current required to drive the added capacitance.",
    text: "At the shortest length, the drain voltage reaches through to the channel, and the gain is poor. Longer transistors hold their current better. They are slower as well, so length is not free.",
    math: ({ now: r }) => String.raw`<p>One transistor alone has at most the intrinsic gain</p>
      $$\frac{g_m}{g_{ds}}=${(r.n.gm / r.n.gds).toFixed(0)}$$
      <p>which is independent of width at a fixed current density. The load has its own $g_{ds}$. Per ampere,</p>
      $$|A|=\frac{(g_m/I_D)_n}{(g_{ds}/I_D)_n+(g_{ds}/I_D)_p}${r.amps ? `=${r.gain.toFixed(0)}` : ""}$$
      $$\begin{aligned}(g_{ds}/I_D)_n&=${(r.n.gds / r.n.id).toFixed(2)}\ \text{V}^{-1}\\(g_{ds}/I_D)_p&=${(r.p.gds / r.p.id).toFixed(2)}\ \text{V}^{-1}\end{aligned}$$
      <p>Start with the larger term. Reducing the smaller one gives diminishing returns and usually adds capacitance.</p>`,
    ask: "Reach a gain of 25 with no more than 280 µA.",
    goal({ now: r }) { const ok = !!r.amps && r.gain >= 25 && r.amps <= 280e-6; return [ok, ok ? `Gain ${r.gain.toFixed(0)} with ${gmA(r.amps)}. The PFET was the weak one: at 0.15 µm its gm/gds is only ${(gmDevice("p", 8, .15).gm / gmDevice("p", 8, .15).gds).toFixed(0)}.` : !r.amps ? gmStuck : r.gain < 25 ? `Gain ${r.gain.toFixed(0)}. Compare the two gds terms: which transistor leaks more?` : `Gain ${r.gain.toFixed(0)}, but ${gmA(r.amps)} is too much.`]; },
    figs: [gmFigSheet, gmFigGain, gmFigCaps, gmFigBode],
  },
  {
    name: "The load wants the opposite", start: { ...GM_START, view: "amp", gmid: 14, len: .25, lenp: .25, gp: 10 }, knobs: ["gp"],
    predict: ["At fixed current, how does reducing load gm/ID affect its noise and headroom?", "Less noise, more headroom required", "Less noise, less headroom required"],
    hints: ["Move toward a quieter PFET until its saturation boundary constrains the output.", "Use 2/(gm/ID) to estimate each voltage margin. Double the smaller distance from 0.9 V to obtain symmetric Vpp.", "Compare load gm/ID of 5, 6 and 7 /V. Watch which target fails at each end."],
    takeaway: "A quieter load can constrain swing. The nearer saturation boundary limits a sine centered at the chosen bias.",
    text: "The load should only supply current. Its gm does nothing useful, because its gate stands still, but its noise arrives at the output all the same. So bias it for as little gm as you can afford.",
    math: ({ now: r }) => String.raw`<p>Both channels make noise in proportion to their $g_m$. Seen from the input,</p>
      $$\overline{v_n^2}\approx\frac{4kT\gamma}{g_{m,n}}\left(1+\frac{(g_m/I_D)_p}{(g_m/I_D)_n}\right)$$
      <p>The current is common to both, so it cancels in the ratio. Now</p>
      $$\frac{${r.o.gp}}{${r.o.gmid}}=${(r.o.gp / r.o.gmid).toFixed(2)},\quad v_n=${r.amps ? (r.noise * 1e9).toFixed(2) : "–"}\ \text{nV}/\sqrt{\text{Hz}}$$
      <p>Low $g_m/I_D$ means high overdrive, and that takes headroom. To stay saturated a transistor needs about</p>
      $$|V_{DS,p}|\gtrsim\frac{2}{(g_m/I_D)_p}=${(gmOverdrive(r.p) * 1e3).toFixed(0)}\ \text{mV}$$
      <p>By that estimate, the output can lie between $${r.lo.toFixed(2)}$ and $${r.hi.toFixed(2)}$ V. A sine centered at $V_Q=0.9$ V reaches the nearer limit first.</p>
      $$V_{pp}=2\min(V_Q-V_{min},V_{max}-V_Q)$$
      <p>At this bias the estimate is ${r.swing.toFixed(2)} Vpp.</p>`,
    ask: "Keep the load’s noise power share at or below 32% with at least 1.10 Vpp of symmetric swing.",
    goal({ now: r }) { const ok = !!r.amps && gmLoadPart(r) <= GM_PART && r.swing >= 1.1; return [ok, ok ? `${(gmLoadPart(r) * 100).toFixed(0)}% and ${r.swing.toFixed(2)} Vpp. Lower load gm/ID reduces its noise contribution but costs headroom.` : !r.amps ? gmStuck : gmLoadPart(r) > GM_PART ? `The load makes ${(gmLoadPart(r) * 100).toFixed(0)}% of the noise.` : `Quiet, but only ${r.swing.toFixed(2)} Vpp of swing.`]; },
    figs: [gmFigSheet, gmFigLoad, gmFigSwing, { ...gmFigCost, wide: true }],
  },
  {
    name: "Hold the current", start: { ...GM_START, view: "corner" }, knobs: ["corner", "byCurrent"],
    predict: ["If threshold shifts, which bias method should keep gm steadier here?", "Hold ID fixed", "Hold VGS fixed"],
    hints: ["Compare slow and fast devices at the same gate voltage first.", "At fixed VGS, ΔID/ID ≈ −(gm/ID)ΔVT. Fixing ID lets the gate voltage absorb the shift.", "Visit both slow and fast corners, then hold 250 µA and compare gm with the ±10% band."],
    takeaway: "For this device a current bias reduces process sensitivity by letting gate voltage track threshold.",
    text: "The wafer that comes back is not the typical one. Threshold and mobility shift from run to run. Take a 25 µm device that carries 250 µA when typical, and look at the slow and the fast corner.",
    math: ({ now: r }) => String.raw`<p>With the gate voltage held, a threshold shift changes the current, exponentially so near weak inversion:</p>
      $$\frac{\Delta I_D}{I_D}\approx-\frac{g_m}{I_D}\,\Delta V_T$$
      <p>At $g_m/I_D=${gmOne({ ...GM_HELD }).m.gmid.toFixed(0)}$ and 40 mV, that is more than half.</p>
      <p>Hold the current, and the gate voltage moves instead:</p>
      $$g_m=\frac{g_m}{I_D}\cdot I_D$$
      <p>$g_m/I_D$ depends only weakly on the process. Now:</p>
      $$\begin{aligned}V_{GS}&=${r.m.vgs.toFixed(3)}\ \text{V}\\I_D&=${amTexU(r.id, "A")}\\g_m&=${amTexU(r.gm, "S")}\end{aligned}$$`,
    ask: "Look at both extremes. Then keep gm within 10% of typical at every corner.",
    goal(s) {
      const seen = new Set([...s.tried].map(r => r.o.corner)), r = s.now, ok = r.o.byCurrent && seen.has("ss") && seen.has("ff") && r.all.every(x => Math.abs(x.gm / x.typical - 1) <= .1);
      return [ok, ok ? `gm stays between ${amUnit(Math.min(...r.all.map(x => x.gm)), "S")} and ${amUnit(Math.max(...r.all.map(x => x.gm)), "S")}. With a fixed gate voltage it ran from ${amUnit(gmCorner("ss").gm, "S")} to ${amUnit(gmCorner("ff").gm, "S")}. This is why bias travels across a chip as a current, and a diode-connected transistor turns it into the right voltage on the spot.`
        : r.o.byCurrent ? "Steady. Check the slow and the fast corner." : r.o.corner !== "tt" ? `${(Math.abs(r.gm / r.typical - 1) * 100).toFixed(0)}% ${r.gm < r.typical ? "less" : "more"} gm than typical.` : ""];
    },
    figs: [gmFigCorner, gmFigEff],
  },
  {
    name: "Your amplifier", start: { ...GM_START, view: "amp", gmid: 8, gp: 12 }, knobs: ["gmid", "len", "gp", "lenp"],
    predict: ["If only the PFET limits swing, can increasing its gm/ID help?", "Yes, it reduces required headroom", "No, only the NFET controls swing"],
    hints: ["Separate the gain, noise and headroom constraints before reducing current.", "At 0.9 V bias, 1.35 Vpp leaves 0.225 V at each rail. The 2/(gm/ID) estimate requires both ratios above 8.88 /V.", "Try lengths of 0.35 µm and a load gm/ID of 9 /V. Sweep the amplifier around 18 /V."],
    takeaway: "Size for speed, then check gain, thermal noise, symmetric swing and current together. A feasible bias must satisfy all four.",
    text: "Four choices fix the whole design: a gm/ID and a length for each transistor. Widths and current follow. Sizing targets 5 GHz into 100 fF. Check the simulated crossing and estimate symmetric swing around 0.9 V.",
    math: ({ now: r }) => r.amps ? String.raw`<p>What follows from your four numbers:</p>
      $$\begin{array}{l|cc}&\text{amplifier}&\text{load}\\\hline g_m/I_D&${r.o.gmid}&${r.o.gp}\\L\ (\mu\text{m})&${r.o.len}&${r.o.lenp}\\W\ (\mu\text{m})&${r.w.toFixed(1)}&${r.wp.toFixed(1)}\\|V_{GS}|\ (\text{V})&${r.n.vgs.toFixed(2)}&${r.p.vgs.toFixed(2)}\end{array}$$
      $$I_D=${amTexU(r.amps, "A")},\quad C_{in}=${amTexU(r.cin, "F")}$$
      <p>Gain wants length, and the load's length first. Noise wants $g_m/I_D$ high at the amplifier and low at the load. Swing wants both high. Current wants the amplifier near the flat minimum.</p>` : `<p>${gmStuck}</p>`,
    ask: "Meet all four targets.",
    spec: ({ now: r }) => [
      [!!r.amps && r.gain >= GM_LAST.gain, `Gain of ${GM_LAST.gain}`, r.amps ? labFloor(r.gain, 1) : "–"],
      [!!r.amps && r.noise <= GM_LAST.noise, `Noise of ${GM_LAST.noise * 1e9} nV/√Hz or less`, r.amps ? `${(Math.ceil(r.noise * 1e11) / 100).toFixed(2)}` : "–"],
      [!!r.amps && r.swing >= GM_LAST.swing, `Symmetric swing ≥ ${GM_LAST.swing} Vpp`, r.amps ? `${labFloor(r.swing, 2)} Vpp` : "–"],
      [!!r.amps && r.amps <= GM_LAST.amps, `${GM_LAST.amps * 1e6} µA or less`, r.amps ? `${Math.ceil(r.amps * 1e6)} µA` : "–"],
    ],
    goal({ now: r }) {
      const ok = !!r.amps && r.gain >= GM_LAST.gain && r.noise <= GM_LAST.noise && r.swing >= GM_LAST.swing && r.amps <= GM_LAST.amps;
      return [ok, ok ? `Done: ${gmA(r.amps)}, ${(r.amps * FET_VDD * 1e3).toFixed(2)} mW. The editor opens the amplifier with these widths, and its gain should cross 1 at ${amUnit(r.gbw, "Hz")}.` : !r.amps ? gmStuck : r.gain < GM_LAST.gain ? "More gain first. Whose gds is larger?" : r.noise > GM_LAST.noise ? "Too noisy. More gm in the amplifier, or less in the load." : r.swing < GM_LAST.swing ? "Too little swing. One of the two has too much overdrive." : "Too much current. Shorten what does not limit the gain, or move the amplifier's gm/ID."];
    },
    figs: [gmFigSheet, gmFigGain, gmFigShare, gmFigCost, gmFigSwing],
  },
];

function gmStats({ now: r, chapter }) {
  if (r.o.view === "curve") {
    const v = r.m.vgs - GM_LAW[1].vt;
    return [["Drain current", gmA(r.id), "10 µm wide, 1 µm long"], ["By the equation", gmA(gmSquare(r.m.vgs, r.m.vds) * 10), "square law"],
      ["Overdrive", `${labSign(v, 2)} V`, "gate voltage beyond threshold"], ["Region", v <= 0 ? "Off" : r.m.vds < v ? "Triode" : "Saturation", `drain at ${r.m.vds.toFixed(2)} V`]];
  }
  if (r.o.view !== "amp") return [
    ["gm/ID", gmV(r.m.gmid), `at a gate voltage of ${r.m.vgs.toFixed(2)} V`], ["gm", amUnit(r.gm, "S"), `${r.w} µm wide`],
    ["Drain current", gmA(r.id), `${amUnit(r.id / r.w, "A")} per µm`], ["Transit frequency", amUnit(r.m.ft, "Hz"), "gm over 2π times gate capacitance"]];
  if (chapter === 9 || chapter === 11) return [
    ["Gain", r.amps ? `${r.gain.toFixed(1)}×` : "–", "low frequency"],
    chapter === 9 ? ["Load noise share", r.amps ? `${(gmLoadPart(r) * 100).toFixed(1)}%` : "–", "of input noise power"] : ["Input noise", r.amps ? gmNv(r.noise) : "–", "thermal density"],
    ["Symmetric swing", r.amps ? `${r.swing.toFixed(2)} Vpp` : "–", "estimate at 0.9 V bias"],
    ["Current", r.amps ? gmA(r.amps) : "–", r.amps ? `Unity gain at ${amHz(r.gbw)}` : "outside sizing range"]];
  if (!r.amps) return [["Unity gain at", "–", "outside sizing range"], ["Current", "–", ""], ["Gain", "–", ""], ["Width", "–", ""]];
  return [["Unity gain at", amUnit(r.gbw, "Hz"), "into 100 fF, target 5 GHz"], ["Current", gmA(r.amps), `${(r.amps * FET_VDD * 1e3).toFixed(2)} mW from 1.8 V`],
    ["Gain", `${r.gain.toFixed(1)}×`, `${(20 * Math.log10(r.gain)).toFixed(1)} dB`], ["Width", `${r.w.toFixed(1)} µm`, `load ${r.wp.toFixed(1)} µm, input ${(r.cin * 1e15).toFixed(0)} fF`]];
}

// The amplifier as a schematic. A very large inductor sets the output to half the supply without touching the signal.
const gmDesign = r => ({ w: r.w, wp: r.wp, len: r.o.len, lenp: r.o.lenp, vn: r.n.vgs, vp: r.p.vgs, amps: r.amps });
function gmBuild(sch, d, analysis) {
  const t = fetSheet();
  t.add("VDD", "vdc", 80, 80, { V: FET_VDD }).gnd("VDD,p2", 80, 170).add("MP1", "sky130_pfet", 360, 90, fetNfet(d.wp, { l_um: d.lenp }), { rot: 180, flip: true }).add("MN1", "sky130_nfet", 360, 290, fetNfet(d.w, { l_um: d.len }));
  t.add("VBP", "vdc", 240, 130, { V: +(FET_VDD - d.vp).toFixed(5) }).wire("VBP,p1", "MP1,g").gnd("VBP,p2", 240, 220).wire("VDD,p1", "MP1,s").wire("MP1,b", "MP1,s").wire("MP1,d", "MN1,d").gnd("MN1,s", 380, 390).wire("MN1,b", "MN1,s");
  t.add("VIN", "vdc", 80, 330, { V: 0 }).gnd("VIN,p2", 80, 420).add("CIN", "capacitor", 160, 308, { C: 1 }).wire("VIN,p1", "CIN,p1").wire("CIN,p2", "MN1,g");
  t.add("LFB", "inductor", 290, 460, { L: 1000 }).add("VOS", "vdc", 520, 380, { V: +(GM.vds - d.vn).toFixed(5) }).wire("MN1,g", "LFB,p1").wire("LFB,p2", "VOS,p2").wire("VOS,p1", "MN1,d");
  t.add("CL", "capacitor", 600, 250, { C: GM.cl }, { rot: 90 }).wire("MN1,d", "CL,p1").gnd("CL,p2", 610, 330);
  t.probe("in_v", "VIN,p1").probe("out_v", "MN1,d").into(sch, analysis, { mode: "ac", f_start: 1e6, f_stop: 1e11, points: 101 });
}

function initGmLab(openInEditor) {
  let stage = null;
  return async () => {
    await fetLoad();
    stage ||= labBoard({
      id: "gm-lab", title: "Sizing by gm/ID", chapters: GM_CHAPTERS, knobs: GM_KNOBS, stats: gmStats, run: gmRun,
      assumptions: ({ now: r }) => {
        const o = r.o, process = `SKY130 ${o.corner.toUpperCase()}, 27 °C`;
        if (o.view === "amp") return `${process} · 1.8 V · Output bias 0.9 V · Ideal input · 100 fF · Thermal noise only · Sizing ${o.self ? "with Cdd" : "load only"} · AC includes Cdd`;
        const len = o.view === "corner" ? GM_HELD.len : ["curve", "slope", "weak"].includes(o.view) ? 1 : o.len;
        return `${process} · NFET · L ${len} µm · W ${r.w} µm · VDS ${r.m.vds.toFixed(2)} V · Body tied to source${o.view === "corner" ? o.byCurrent ? " · Fixed ID" : " · Fixed VGS" : ""}`;
      },
      about: `SKY130 nfet_01v8 and pfet_01v8 at 27 °C with half of the 1.8 V supply across each, from tables of the PDK's own BSIM4 model at seven lengths and three process corners. The constants in the equations are fits to those tables. Widths are multiples of a 5 µm finger,
        fractions allowed. The finished amplifier is solved with all of its device capacitances and an ideal voltage at its input, so its input capacitance is a cost for the stage before it. The noise is thermal
        channel noise, without flicker noise, which would favour longer devices. Overdrive uses the rule 2/(gm/ID). Drain junctions are the PDK model's defaults, so a real layout adds capacitance.`,
      edit: ({ now }) => openInEditor(gmDesign(now)),
    });
    stage.open();
  };
}
