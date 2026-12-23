// "Sizing by gm/ID": a full-screen lab that sizes a common-source amplifier with a
// transistor load in SKY130 from device tables, without a square law.
//
// tests/test_gm_lab.py holds the finished amplifier to the circuit solver.
// Needs lab-stage.js, lab-kit.js, fet-lab.js and amp-lab.js (amUnit, amTexU).

const GM = { gbw: 5e9, cl: 100e-15, vds: FET_VDD / 2, noise: 1e8 };
const GM_FREQ = labLogRange(1e6, 1e11, 101);
const gmDevice = (kind, gmid, length, corner = "tt") => fetWithGmid({ kind, gmid, vds: GM.vds, length, corner });
const gmOverdrive = m => 2 / m.gmid;       // the least drain-source voltage, by the rule of thumb 2 / (gm/ID)

// The amplifier: an NFET at gm/ID = `gmid`, a PFET at `gp` as its load. `self` sizes it for its own
// output capacitance as well as for the load. Null when no width is enough.
const gmSize = labMemo(({ gmid, len, gp, lenp, self }) => {
  const n = gmDevice("n", gmid, len), p = gmDevice("p", gp, lenp), w = 2 * Math.PI * GM.gbw;
  const own = n.cdd / n.id + p.cdd / p.id;   // output capacitance per ampere
  const left = gmid - (self ? w * own : 0), amps = left > .02 * gmid ? w * GM.cl / left : null;
  return { n, p, own, amps };
});
const gmAmp = labMemo(o => {
  const { n, p, own, amps } = gmSize(o), r = { o, n, p, own, amps };
  if (!amps || amps > .02) return { ...r, amps: null };
  const w = amps / n.id, wp = amps / p.id, gm = n.gm * w, ro = 1 / (n.gds * w + p.gds * wp);
  const net = fetAc({ nodes: ["in", "out"], fets: [{ w, d: "out", g: "in", s: "0", m: n }], parts: [{ r: 1, a: "in", b: "0", quiet: true }, { r: 1 / (p.gds * wp), a: "out", b: "0", quiet: true }, { c: GM.cl + p.cdd * wp, a: "out", b: "0" }] });
  const db = GM_FREQ.map(f => { net.at(f, { in: 1 }); return 20 * Math.log10(Math.hypot(net.re[1] / net.re[0], net.im[1] / net.re[0])); });
  const i = db.findIndex(x => x < 0), gbw = i > 0 ? Math.exp(Math.log(GM_FREQ[i - 1]) + db[i - 1] / (db[i - 1] - db[i]) * Math.log(GM_FREQ[i] / GM_FREQ[i - 1])) : 0;
  const hiss = m => FET_KT4 * (m.gm + m.gds + m.gmb);
  return { ...r, w, wp, gm, ro, db, gbw, gain: gm * ro, self: own * amps, cin: n.cgg * w, noise: Math.sqrt(hiss(n) * w + hiss(p) * wp) / gm, noiseN: Math.sqrt(hiss(n) * w) / gm, swing: FET_VDD - gmOverdrive(n) - gmOverdrive(p) };
});

// One transistor on its own, for the chapters before the amplifier.
const gmOne = labMemo(({ vgs, len, w, amps, corner }) => {
  const m = amps ? fetCarrying("n", amps / w, GM.vds, len, corner) : fetAt("n", vgs, GM.vds, len, corner);
  return { m, w, id: m.id * w, gm: m.gm * w };
});
const gmRun = labMemo(o => {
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
  amps: { label: "Drain current", values: [50, 65, 80, 100, 130, 160, 200, 250, 320, 400].map(x => x * 1e-6), show: v => amUnit(v, "A") },
  w: { label: "Width", values: [2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50], show: gmLen },
  gmid: { label: "Amplifier gm/ID", values: labRange(5, 22, 18), show: v => `${v} /V` },
  len: { label: "Amplifier length", values: [.15, .18, .25, .35, .5, .7, 1], show: gmLen },
  gp: { label: "Load gm/ID", values: labRange(4, 13, 10), show: v => `${v} /V` },
  lenp: { label: "Load length", values: [.15, .18, .25, .35, .5, .7, 1], show: gmLen },
  self: { label: "Count the transistors' own capacitance", values: [false, true] },
  byCurrent: { label: "Hold the current, not the voltage", values: [false, true] },
  corner: { label: "Process corner", values: ["ss", "tt", "ff"], show: v => ({ ss: "slow", tt: "typical", ff: "fast" })[v] },
};
const GM_START = { view: "bias", vgs: 1.2, amps: 100e-6, w: 5, gmid: 18, len: .15, gp: 8, lenp: .15, self: true, byCurrent: false, corner: "tt" };
const GM_PART = .32;
const GM_LAST = { gain: 25, noise: 2.4e-9, swing: 1.35, amps: 320e-6 };
const gmV = (x, d = 1) => `${x.toFixed(d)} /V`, gmA = x => amUnit(x, "A"), gmNv = x => `${(x * 1e9).toFixed(2)} nV/√Hz`;

const GM_BY_V = { from: 0, to: 1.4, name: "Gate voltage (V)" }, GM_BY_GMID = { from: 5, to: 22, name: "gm/ID (1/V)" };
const gmGrid = labRange(.15, 1.4, 70);
const gmFigCurrent = { name: "Drain current, 10 µm wide", legend: [["a", "BSIM4 tables"], ["ink", "now"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: GM_BY_V, y: { from: 1e-9, to: 1e-2, log: true, ticks: [[1e-9, "1 nA"], [1e-6, "1 µA"], [1e-3, "1 mA"]], name: "ID" }, lines: [{ at: gmGrid.map(v => [v, fetAt("n", v, GM.vds, r.o.len).id * 10]), k: "a", wide: true }], dots: [{ x: r.m.vgs, y: r.id, k: "ink", r: 6 }] });
  } };
const gmFigEff = { name: "Transconductance per ampere", wide: true, legend: [["a", "BSIM4 tables"], ["ref", "square law, 2/(VGS − VT)"], ["ink", "now"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: GM_BY_V, y: { from: 0, to: 32, name: "gm/ID (1/V)" }, marks: [{ y: 15, k: "ok", text: "15" }],
      lines: [{ at: gmGrid.map(v => [v, v > .69 ? 2 / (v - .63) : NaN]), k: "ref", dash: true }, { at: gmGrid.map(v => [v, fetAt("n", v, GM.vds, r.o.len).gmid]), k: "a", wide: true }], dots: [{ x: r.m.vgs, y: r.m.gmid, k: "ink", r: 6 }],
      notes: [{ x: .3, y: 28, text: "weak inversion" }, { x: .76, y: 22, text: "moderate", anchor: "start" }, { x: 1.2, y: 7, text: "strong inversion" }] });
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
const gmFigBode = { name: "Gain of the finished amplifier", wide: true, legend: [["a", "every capacitance counted"], ["ok", "the target"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: AM_BY_F, y: { from: -20, to: 40, name: "Gain (dB)" }, marks: [{ y: 0 }, { x: GM.gbw, k: "ok", text: "5 GHz" }], lines: [{ at: r.amps ? r.db.map((v, i) => [GM_FREQ[i], v]) : [], k: "a", wide: true }], dots: r.amps ? [{ x: r.gbw, y: 0, k: "ink", r: 6, text: amUnit(r.gbw, "Hz") }] : [] });
  } };
const gmFigCaps = { name: "What the output has to charge", legend: [["a", "the load"], ["bad", "the transistors"]],
  draw(svg, { now: r }) {
    const own = r.amps ? r.self * 1e15 : 0;
    labPlot(svg, { x: { from: 0, to: 2.4, ticks: [[.6, "load"], [1.7, "transistors"]], name: "" }, y: { from: 0, to: 160, name: "Capacitance (fF)" }, bands: [{ x: [.25, .95], y: [0, 100], k: "a" }, { x: [1.35, 2.05], y: [0, Math.min(160, own)], k: "bad" }],
      notes: [{ x: .6, y: 104, text: "100 fF", k: "a" }, { x: 1.7, y: Math.min(148, own + 4), text: `${own.toFixed(0)} fF`, k: "bad" }] });
  } };
const gmFigCost = { name: "Current for 5 GHz into 100 fF", legend: [["ref", "load only"], ["a", "with its own capacitance"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, at = self => GM_SWEEP.map(gmid => [gmid, (gmSize({ ...r.o, gmid, self }).amps || NaN) * 1e6]);
    labPlot(svg, { x: GM_BY_GMID, y: { from: 0, to: 900, name: "Current (µA)" }, lines: [{ at: at(false), k: "ref", dash: true }, { at: s.tried.size > 4 || s.met || s.chapter > 4 ? at(true) : [], k: "a" }],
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
const gmFigSwing = { name: "Room for the output", legend: [["ok", "free to swing"], ["bad", "needed by a transistor"]],
  draw(svg, { now: r }) {
    const lo = gmOverdrive(r.n), hi = FET_VDD - gmOverdrive(r.p);
    labPlot(svg, { x: { from: 0, to: 1, ticks: [], name: "" }, y: { from: 0, to: 1.8, name: "Output voltage (V)" }, bands: [{ y: [0, lo], k: "bad" }, { y: [lo, hi], k: "ok" }, { y: [hi, 1.8], k: "bad" }],
      notes: [{ x: .5, y: lo / 2 - .03, text: `amplifier ${(lo * 1e3).toFixed(0)} mV`, k: "bad" }, { x: .5, y: (lo + hi) / 2, text: `${r.swing.toFixed(2)} V`, k: "ok" }, { x: .5, y: (hi + 1.8) / 2 - .03, text: `load ${(gmOverdrive(r.p) * 1e3).toFixed(0)} mV`, k: "bad" }] });
  } };
const gmFigCorner = { name: "Transconductance across the corners", wide: true, legend: [["bad", "gate voltage held"], ["ok", "current held"], ["ref", "± 10%"]],
  draw(svg, { now: r }) {
    const at = held => ["ss", "tt", "ff"].map((c, i) => [i + (held ? .08 : -.08), gmCorner(c, held).gm * 1e3]), t = r.typical * 1e3, me = ["ss", "tt", "ff"].indexOf(r.o.corner);
    labPlot(svg, { x: { from: -.5, to: 2.5, ticks: [[0, "slow"], [1, "typical"], [2, "fast"]], name: "" }, y: { from: 0, to: 6, name: "gm (mS)" }, bands: [{ y: [t * .9, t * 1.1], k: "ref" }],
      lines: [{ at: at(false), k: "bad", dash: r.o.byCurrent, wide: !r.o.byCurrent }, { at: r.o.byCurrent ? at(true) : [], k: "ok", wide: true }], dots: [{ x: me + (r.o.byCurrent ? .08 : -.08), y: r.gm * 1e3, k: "ink", r: 6 }] });
  } };

const gmProduct = r => r.m.gmid * r.m.ft, gmBest = labMemo(({ len }) => Math.max(...GM_KNOBS.gmid.values.map(g => { const m = gmDevice("n", g, len); return m.gmid * m.ft; })));
const gmLeast = o => Math.min(...GM_KNOBS.gmid.values.map(gmid => gmSize({ ...o, gmid }).amps || Infinity));
const gmStuck = "No width can do this. Every micron adds more capacitance than its gm can drive at 5 GHz.";
const GM_CHAPTERS = [
  {
    name: "Beyond the square law", start: GM_START, knobs: ["vgs"],
    text: `Textbooks size transistors with the square law. A 0.15 µm device follows it nowhere. Yet one number still says how well a transistor uses its current: gm per ampere. Move the gate voltage and
      watch it.`,
    math: ({ now: r }) => String.raw`<p>What you want from a transistor is $g_m$. What you pay is $I_D$. Their ratio now:</p>
      $$\frac{g_m}{I_D}=\frac{${(r.gm * 1e3).toPrecision(3)}\ \text{mS}}{${(r.id * 1e3).toPrecision(3)}\ \text{mA}}=${r.m.gmid.toFixed(1)}\ \text{V}^{-1}$$
      <p>The square law says it can grow without limit as the overdrive shrinks:</p>
      $$\frac{g_m}{I_D}=\frac2{V_{GS}-V_T}$$
      <p>In truth the channel turns into a barrier that carriers climb by heat, and the current becomes exponential. That sets a ceiling:</p>
      $$\frac{g_m}{I_D}\le\frac{q}{nkT}\approx\frac{38.7}{n}\ \text{V}^{-1}$$
      <p>This device tops out near 24, so $n\approx1.6$.</p>`,
    ask: "Bias the transistor at a gm/ID of 15, within half a unit.",
    goal: ({ now: r, tried }) => { const ok = Math.abs(r.m.gmid - 15) <= .55; return [ok, ok ? `${r.m.gmid.toFixed(1)} at ${r.m.vgs.toFixed(2)} V. This is moderate inversion, in between the two laws. Neither formula works here, and most good analog designs sit here. So read it from a table.` : tried.size > 1 ? `${r.m.gmid.toFixed(1)}. ${r.m.gmid < 15 ? "Less gate voltage makes it more efficient." : "Too close to weak inversion."}` : ""]; },
    figs: [gmFigCurrent, gmFigEff],
  },
  {
    name: "Width drops out", start: { ...GM_START, view: "size", amps: 100e-6, w: 5 }, knobs: ["amps", "w"],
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
    text: "Then why not always sit in weak inversion? Because a transistor that carries little current per micron still has all the capacitance of that micron.",
    math: ({ now: r }) => String.raw`<p>The transit frequency says how fast a transistor can drive another one like itself:</p>
      $$f_T=\frac{g_m}{2\pi C_{gg}}=${amTexU(r.m.ft, "Hz")}$$
      <p>For a square law, in terms of overdrive,</p>
      $$\frac{g_m}{I_D}=\frac2{V_{ov}},\quad f_T=\frac{3\mu V_{ov}}{4\pi L^2}$$
      <p>One falls as the other rises, and their product would be constant. Real devices do worse at both ends: weak inversion loses speed exponentially, and strong inversion runs into velocity saturation.</p>
      $$\frac{g_m}{I_D}f_T=${(gmProduct(r) / 1e9).toFixed(0)}\ \text{GHz/V}$$`,
    ask: "Find the gm/ID with the best product of the two.",
    goal({ now: r, tried }) { const ok = gmProduct(r) >= .985 * gmBest({ len: r.o.len }); return [ok, ok ? `The peak is near gm/ID = ${r.o.gmid}, at ${(r.m.ft / 1e9).toFixed(0)} GHz and ${r.m.vgs.toFixed(2)} V. A circuit that needs all the speed starts here. One that needs less moves to the right and saves current.` : tried.size > 1 ? `${(gmProduct(r) / 1e9).toFixed(0)} GHz/V.` : ""]; },
    figs: [gmFigSpeed, gmFigMerit, gmFigEff],
  },
  {
    name: "A first amplifier", start: { ...GM_START, view: "amp", gmid: 16, self: false }, knobs: ["gmid", "self"],
    text: "Now size something. A common source with a PFET as its load must drive 100 fF with unity gain at 5 GHz. That fixes gm, gm/ID fixes the current, and the table fixes the widths.",
    math: ({ now: r }) => String.raw`<p>The gain falls to 1 where</p>
      $$g_m=2\pi f_u C$$
      <p>With only the load, $g_m=2\pi\cdot5\ \text{GHz}\cdot100\ \text{fF}=3.14$ mS.</p>
      <p>But the drains hang on the output too, and they grow with the current:</p>
      $$C=C_L+\underbrace{\left(\frac{C_{dd}}{I_D}\bigg|_n+\frac{C_{dd}}{I_D}\bigg|_p\right)}_{c}I_D$$
      <p>Solve both for the current:</p>
      $$I_D=\frac{2\pi f_uC_L}{g_m/I_D-2\pi f_u\,c}${r.amps ? `=${amTexU(r.amps, "A")}` : ""}$$
      <p>${r.o.self ? "Both terms are counted now." : "The second term is switched off now."}</p>`,
    ask: "The hand calculation misses the target. Fix it at the same gm/ID, or find another way.",
    goal({ now: r }) { const ok = !!r.amps && r.gbw >= .985 * GM.gbw && r.o.self; return [ok, ok ? `${amUnit(r.gbw, "Hz")} with ${gmA(r.amps)}, in ${r.w.toFixed(0)} µm. The hand calculation gave ${gmA(gmSize({ ...r.o, self: false }).amps)}. The difference is the current that the amplifier needs to drive itself.` : !r.amps ? gmStuck : `${amUnit(r.gbw, "Hz")}. ${r.o.self ? "" : `The transistors themselves add ${(r.self * 1e15).toFixed(0)} fF to the output.`}`]; },
    figs: [gmFigCaps, gmFigCost, gmFigBode],
  },
  {
    name: "The cheapest bias", start: { ...GM_START, view: "amp", gmid: 8 }, knobs: ["gmid"],
    text: "Same target, and the sizing now counts everything. Move toward weak inversion to save current, and keep going.",
    math: ({ now: r }) => String.raw`<p>In the formula</p>
      $$I_D=\frac{2\pi f_uC_L}{g_m/I_D-2\pi f_u\,c}$$
      <p>$g_m/I_D$ rises slowly to the right. The capacitance per ampere $c$ explodes there, because</p>
      $$c=\frac{C_{dd}/W}{I_D/W}$$
      <p>and the current per width falls by decades. Now $g_m/I_D=${r.o.gmid}$, and the amplifier's own capacitance takes $${(2 * Math.PI * GM.gbw * r.own).toFixed(1)}$ of it.</p>
      <p>Where the two meet, the current is infinite: ${r.amps ? "there is still room" : "that has happened here"}.</p>`,
    ask: "Find the gm/ID that needs the least current.",
    goal({ now: r, tried }) { const ok = !!r.amps && r.amps <= 1.01 * gmLeast(r.o); return [ok, ok ? `${gmA(r.amps)} at gm/ID = ${r.o.gmid}, and ${r.w.toFixed(0)} µm wide. The optimum is flat. One or two units to the left cost a few percent of current and save half of the ${(r.cin * 1e15).toFixed(0)} fF that the stage before has to drive.` : !r.amps ? gmStuck : tried.size > 1 ? `${gmA(r.amps)}, ${r.w.toFixed(0)} µm.` : ""]; },
    figs: [gmFigCost, gmFigWidth, gmFigBode],
  },
  {
    name: "Length buys gain", start: { ...GM_START, view: "amp", gmid: 14 }, knobs: ["len", "lenp"],
    text: "At the shortest length, the drain voltage reaches through to the channel, and the gain is poor. Longer transistors hold their current better. They are slower as well, so length is not free.",
    math: ({ now: r }) => String.raw`<p>One transistor alone has at most the intrinsic gain</p>
      $$\frac{g_m}{g_{ds}}=${(r.n.gm / r.n.gds).toFixed(0)}$$
      <p>which width and current cannot change. The load has its own $g_{ds}$. Per ampere,</p>
      $$|A|=\frac{(g_m/I_D)_n}{(g_{ds}/I_D)_n+(g_{ds}/I_D)_p}${r.amps ? `=${r.gain.toFixed(0)}` : ""}$$
      $$\begin{aligned}(g_{ds}/I_D)_n&=${(r.n.gds / r.n.id).toFixed(2)}\ \text{V}^{-1}\\(g_{ds}/I_D)_p&=${(r.p.gds / r.p.id).toFixed(2)}\ \text{V}^{-1}\end{aligned}$$
      <p>The larger one decides. Lengthening the other does nothing but add capacitance.</p>`,
    ask: "Reach a gain of 25 with no more than 280 µA.",
    goal({ now: r }) { const ok = !!r.amps && r.gain >= 25 && r.amps <= 280e-6; return [ok, ok ? `Gain ${r.gain.toFixed(0)} with ${gmA(r.amps)}. The PFET was the weak one: at 0.15 µm its gm/gds is only ${(gmDevice("p", 8, .15).gm / gmDevice("p", 8, .15).gds).toFixed(0)}.` : !r.amps ? gmStuck : r.gain < 25 ? `Gain ${r.gain.toFixed(0)}. Compare the two gds terms: which transistor leaks more?` : `Gain ${r.gain.toFixed(0)}, but ${gmA(r.amps)} is too much.`]; },
    figs: [gmFigGain, gmFigCaps, gmFigBode],
  },
  {
    name: "The load wants the opposite", start: { ...GM_START, view: "amp", gmid: 14, len: .25, lenp: .25, gp: 10 }, knobs: ["gp"],
    text: "The load should only supply current. Its gm does nothing useful, because its gate stands still, but its noise arrives at the output all the same. So bias it for as little gm as you can afford.",
    math: ({ now: r }) => String.raw`<p>Both channels make noise in proportion to their $g_m$. Seen from the input,</p>
      $$\overline{v_n^2}\approx\frac{4kT\gamma}{g_{m,n}}\left(1+\frac{(g_m/I_D)_p}{(g_m/I_D)_n}\right)$$
      <p>The current is common to both, so it cancels in the ratio. Now</p>
      $$\frac{${r.o.gp}}{${r.o.gmid}}=${(r.o.gp / r.o.gmid).toFixed(2)},\quad v_n=${r.amps ? (r.noise * 1e9).toFixed(2) : "–"}\ \text{nV}/\sqrt{\text{Hz}}$$
      <p>Low $g_m/I_D$ means high overdrive, and that takes headroom. To stay saturated a transistor needs about</p>
      $$V_{DS}\gtrsim\frac{2}{g_m/I_D}=${(gmOverdrive(r.p) * 1e3).toFixed(0)}\ \text{mV}$$`,
    ask: "Keep the load's share of the noise power to 32%, and leave the output 1.3 V of swing.",
    goal({ now: r }) { const ok = !!r.amps && gmLoadPart(r) <= GM_PART && r.swing >= 1.3; return [ok, ok ? `${(gmLoadPart(r) * 100).toFixed(0)}% and ${r.swing.toFixed(2)} V. The amplifier wants a high gm/ID, the current source a low one. That holds for every current mirror you will draw.` : !r.amps ? gmStuck : gmLoadPart(r) > GM_PART ? `The load makes ${(gmLoadPart(r) * 100).toFixed(0)}% of the noise.` : `Quiet, but only ${r.swing.toFixed(2)} V of swing.`]; },
    figs: [gmFigLoad, gmFigSwing, { ...gmFigCost, wide: true }],
  },
  {
    name: "Hold the current", start: { ...GM_START, view: "corner" }, knobs: ["corner", "byCurrent"],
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
    text: "Four choices fix the whole design: a gm/ID and a length for each transistor. Widths and current follow. Unity gain stays at 5 GHz into 100 fF.",
    math: ({ now: r }) => r.amps ? String.raw`<p>What follows from your four numbers:</p>
      $$\begin{array}{l|cc}&\text{amplifier}&\text{load}\\\hline g_m/I_D&${r.o.gmid}&${r.o.gp}\\L\ (\mu\text{m})&${r.o.len}&${r.o.lenp}\\W\ (\mu\text{m})&${r.w.toFixed(1)}&${r.wp.toFixed(1)}\\|V_{GS}|\ (\text{V})&${r.n.vgs.toFixed(2)}&${r.p.vgs.toFixed(2)}\end{array}$$
      $$I_D=${amTexU(r.amps, "A")},\quad C_{in}=${amTexU(r.cin, "F")}$$
      <p>Gain wants length, and the load's length first. Noise wants $g_m/I_D$ high at the amplifier and low at the load. Swing wants both high. Current wants the amplifier near the flat minimum.</p>` : `<p>${gmStuck}</p>`,
    ask: "Meet all four targets.",
    spec: ({ now: r }) => [
      [!!r.amps && r.gain >= GM_LAST.gain, `Gain of ${GM_LAST.gain}`, r.amps ? labFloor(r.gain, 1) : "–"],
      [!!r.amps && r.noise <= GM_LAST.noise, `Noise of ${GM_LAST.noise * 1e9} nV/√Hz or less`, r.amps ? `${(Math.ceil(r.noise * 1e11) / 100).toFixed(2)}` : "–"],
      [!!r.amps && r.swing >= GM_LAST.swing, `Swing of ${GM_LAST.swing} V`, r.amps ? `${labFloor(r.swing, 2)} V` : "–"],
      [!!r.amps && r.amps <= GM_LAST.amps, `${GM_LAST.amps * 1e6} µA or less`, r.amps ? `${Math.ceil(r.amps * 1e6)} µA` : "–"],
    ],
    goal({ now: r }) {
      const ok = !!r.amps && r.gain >= GM_LAST.gain && r.noise <= GM_LAST.noise && r.swing >= GM_LAST.swing && r.amps <= GM_LAST.amps;
      return [ok, ok ? `Done: ${gmA(r.amps)}, ${(r.amps * FET_VDD * 1e3).toFixed(2)} mW. The editor opens the amplifier with these widths, and its gain should cross 1 at ${amUnit(r.gbw, "Hz")}.` : !r.amps ? gmStuck : r.gain < GM_LAST.gain ? "More gain first. Whose gds is larger?" : r.noise > GM_LAST.noise ? "Too noisy. More gm in the amplifier, or less in the load." : r.swing < GM_LAST.swing ? "Too little swing. One of the two has too much overdrive." : "Too much current. Shorten what does not limit the gain, or move the amplifier's gm/ID."];
    },
    figs: [gmFigGain, gmFigShare, gmFigCost, gmFigSwing],
  },
];

function gmStats({ now: r }) {
  if (r.o.view !== "amp") return [
    ["gm/ID", gmV(r.m.gmid), `at a gate voltage of ${r.m.vgs.toFixed(2)} V`], ["gm", amUnit(r.gm, "S"), `${r.w} µm wide`],
    ["Drain current", gmA(r.id), `${amUnit(r.id / r.w, "A")} per µm`], ["Transit frequency", amUnit(r.m.ft, "Hz"), "gm over 2π times gate capacitance"]];
  if (!r.amps) return [["Unity gain at", "–", "no width works"], ["Current", "–", ""], ["Gain", "–", ""], ["Width", "–", ""]];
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
      about: `SKY130 nfet_01v8 and pfet_01v8 at 27 °C with half of the 1.8 V supply across each, from tables of the PDK's own BSIM4 model at seven lengths and three process corners. Widths are multiples of a 5 µm finger,
        fractions allowed. The finished amplifier is solved with all of its device capacitances and an ideal voltage at its input, so its input capacitance is a cost for the stage before it. The noise is thermal
        channel noise, without flicker noise, which would favour longer devices. Overdrive uses the rule 2/(gm/ID). Drain junctions are the PDK model's defaults, so a real layout adds capacitance.`,
      edit: ({ now }) => openInEditor(gmDesign(now)),
    });
    stage.open();
  };
}
