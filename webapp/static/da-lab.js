// "Transistors on a wave": a full-screen lab on the distributed amplifier in SKY130, a row of
// NFETs whose capacitances become part of two transmission lines.
//
// Every design is solved in the browser as a linear circuit with BSIM4 capacitances, gate and
// coil resistance. tests/test_da_lab.py holds it to the circuit solver.
// The last chapter drives a ring modulator with it, large signals included, as a transient.
// Needs lab-stage.js, lab-kit.js, mrm-lab.js (MR_RING), fet-lab.js and amp-lab.js (amUnit, amTexU).

const DA = { z: 50, vds: 1.2, mid: .45, vdd: 1.8, finger: 134, coil: 8e9, spot: 20e9 };   // ohms per 5 um gate finger, ohms per henry of coil
const DA_F = Float64Array.from(labRange(.5e9, 60e9, 120)), DA_SPOT = DA_F.findIndex(f => f >= DA.spot - 1e6);
const DA_DEEP = labRange(1.5, 60, 40);
const daBias = labMemo(({ vgs, casc }) => {
  const m = fetBody(vgs, casc ? DA.mid : DA.vds, 0);
  if (!casc) return { m };
  const vds = DA.vdd - .35 - DA.mid, v = labRoot(x => fetBody(x, vds, DA.mid).id - m.id, .2, 1.8, 36);
  return { m, top: fetBody(v, vds, DA.mid), vtop: v + DA.mid };
});
const daMag = (net, i) => Math.hypot(net.re[i], net.im[i]), daDb = x => 20 * Math.log10(Math.max(x, 1e-9));

// The amplifier: `n` cells of `w` microns on two lines, or with n = 0 one transistor of `w` microns
// between the same four 50 ohm resistors.
//   lift   gate-line inductance against C Z^2         pad   capacitor added to each drain, against the one that makes the lines equal
//   casc   a second transistor on top of each cell
//   ideal  no coil or gate resistance
function daNet({ n, w, vgs, casc, pad = 1, lift = 1, ideal = false }) {
  const { m, top } = daBias({ vgs, casc }), z = DA.z, cg = m.cgg * w, cd = (casc ? top.c[0][0] : m.c[0][0]) * w, extra = Math.max(0, cg - cd) * pad, rg = ideal ? .01 : DA.finger / (w / 5), coil = ideal ? 0 : DA.coil;
  const nodes = ["gi"], parts = [{ r: z, a: "gi", b: "0", name: "source" }], fets = [], lg = cg * z * z * lift, ld = (cd + extra) * z * z;
  const cell = k => {
    parts.push({ r: rg, a: "g" + k, b: "q" + k, name: "gate resistance" }, { c: extra + 1e-18, a: "d" + k, b: "0" });
    if (casc) fets.push({ w, d: "x" + k, g: "q" + k, s: "0", m }, { w, d: "d" + k, g: "0", s: "x" + k, m: top }); else fets.push({ w, d: "d" + k, g: "q" + k, s: "0", m });
    nodes.push("g" + k, "q" + k, ...(casc ? ["x" + k] : []), "d" + k);
  };
  if (!n) {
    parts.push({ r: z, a: "gi", b: "0", name: "gate end" }, { r: rg, a: "gi", b: "q1", name: "gate resistance" }, { r: z, a: "do", b: "0", name: "drain end" }, { r: z, a: "do", b: "0", name: "load" });
    fets.push({ w, d: "do", g: "q1", s: "0", m });
    nodes.push("q1", "do");
  } else {
    parts.push({ r: z, a: "d0", b: "0", name: "drain end" });
    nodes.push("d0");
    for (let k = 1; k <= n; k++) {
      const half = k === 1 ? .5 : 1;     // half a coil at each end
      cell(k);
      parts.push({ l: lg * half, rs: lg * half * coil, a: k === 1 ? "gi" : "g" + (k - 1), b: "g" + k }, { l: ld * half, rs: ld * half * coil, a: "d" + (k - 1), b: "d" + k });
    }
    nodes.push("ge", "do");
    parts.push({ l: lg / 2, rs: lg / 2 * coil, a: "g" + n, b: "ge" }, { r: z, a: "ge", b: "0", name: "gate end" }, { l: ld / 2, rs: ld / 2 * coil, a: "d" + n, b: "do" }, { r: z, a: "do", b: "0", name: "load" });
  }
  return { net: fetAc({ nodes, parts, fets }), m, top, cg, cd, extra, lg, ld, rg };
}
const daRun = labMemo(o => {
  const c = daNet(o), { net, m } = c, gi = net.index("gi"), out = net.index("do"), z = DA.z, r = { o, ...c, s21: [], s11: [], s22: [], s12: [], phase: [] };
  for (const f of DA_F) {
    net.at(f, { gi: 2 / z });
    r.s21.push(daDb(daMag(net, out)));
    r.s11.push(daDb(Math.hypot(net.re[gi] - 1, net.im[gi])));
    r.phase.push(Math.atan2(net.im[out], net.re[out]));
    net.at(f, { do: 2 / z });
    r.s22.push(daDb(Math.hypot(net.re[out] - 1, net.im[out])));
    r.s12.push(daDb(daMag(net, gi)));
  }
  r.gain = r.s21[0];
  r.bw = fetBandwidth(DA_F, r.s21);
  r.peak = Math.max(...r.s21) - r.gain;
  r.at20 = r.s21[DA_SPOT];
  const last = DA_F.findIndex(f => f > .9 * r.bw), upto = last < 0 ? DA_F.length : Math.max(1, last), worst = a => Math.max(...a.slice(0, upto));
  r.back = worst(r.s11); r.backOut = worst(r.s22);
  r.gm = m.gm * o.w; r.amps = m.id * o.w * Math.max(1, o.n); r.watts = r.amps * (o.casc ? DA.vdd : DA.vds); r.wide = o.w * Math.max(1, o.n);
  r.fc = 1 / (Math.PI * Math.sqrt(c.lg * c.cg));
  labLazy(r, "nf", () => Array.from(DA_F, f => {        // noise from everything but the load, against the source's own
    const by = net.noise(f, "do"), parts = { "gate end": 0, transistors: 0, other: 0 };
    for (const k in by) if (k !== "load" && k !== "source") parts[k in parts ? k : "other"] += by[k] / by.source;
    return { ...parts, f: 10 * Math.log10(1 + parts["gate end"] + parts.transistors + parts.other) };
  }));
  // At one frequency: the voltage on every gate, and what every transistor adds to the output.
  r.cells = i => {
    const n = Math.max(1, o.n), f = DA_F[i], v = [], add = [];
    net.at(f, { gi: 2 / z });
    for (let k = 1; k <= n; k++) { const q = net.index("q" + k); v.push([net.re[q], net.im[q]]); }
    net.back(f, "do");
    for (let k = 1; k <= n; k++) {
      const d = net.index(o.n ? (o.casc ? "x" : "d") + k : "do");
      add.push(labCx.mul([net.re[d], net.im[d]], [-r.gm * v[k - 1][0], -r.gm * v[k - 1][1]]));
    }
    return { v, add };
  };
  return r;
});

// ---------------- driving a ring ----------------
// The same NFETs as a driver, DC coupled: gates between .5 and 1 V from a 50 ohm source, a drain resistor
// `rd` to the 1.8 V supply, and at the far end of the drain line only the ring, a lumped capacitor.
//   cells   0 is one transistor. 1 adds the coils DV_PEAK to its gate and drain resistor, about the best for 300 fF.
//           More are cells on two lines. The total width follows from `rd`, for a swing of 1 V
//   ring    its capacitance with pads [fF]. Every driver reaches it through the same coil, R^2 C / 2
const DV = { baud: 40e9, bits: 64, skip: 6, lo: .5, hi: 1, swing: 1, vdd: 1.8, rise: .3 };
const DV_PEAK = { gate: .6, drain: .6 };  // coils against (25 ohm)^2 Cgate and R^2 Cring
const DV_UI = 1 / DV.baud, DV_MID = (DV.lo + DV.hi) / 2, DV_BITS = (() => { const r = labRandom(5); return Array.from({ length: DV.bits }, () => r() < .5 ? 0 : 1); })();
const dvSource = b => DV_MID + (DV.hi - DV.lo) * (2 * b - 1);     // before its 50 ohms, so twice the gates' swing
const DV_WAVE = Float64Array.from({ length: DV.bits * LAB_OSR }, (_, i) => {
  const k = Math.floor(i / LAB_OSR), f = Math.min(1, (i / LAB_OSR - k) / DV.rise), a = DV_BITS[k], b = DV_BITS[(k + DV.bits - 1) % DV.bits];
  return dvSource(b + (a - b) * f);
});
const dvRest = (w, rd, vg) => { const o = new Float64Array(16); return labRoot(v => { fetLarge("n", vg, v, 0, o); return v + o[0] * w * rd - DV.vdd; }, 0, DV.vdd); };
const dvWidth = labMemo(({ rd }) => labRoot(w => dvRest(w, rd, DV.lo) - dvRest(w, rd, DV.hi) - DV.swing, 10, 3000));
function dvNet({ cells, rd, ring }) {
  const n = cells > 1 ? cells : 0, peak = cells === 1, z = DA.z, wide = dvWidth({ rd }), w = wide / Math.max(1, n), m = fetBody(DV_MID, DV.vdd - DV.swing / 2, 0), cg = m.cgg * w, cd = m.c[0][0] * w, rg = DA.finger / (w / 5);
  // Equal delays on lines of unequal impedance: L C is the same, L / C is not.
  const extra = n ? Math.max(0, cg * z / rd - cd) : 0, lg = n ? cg * z * z : 0, ld = n ? (cd + extra) * rd * rd : 0, last = rd * rd * ring * 1e-15 / 2;
  const nodes = ["gi", ...peak ? ["gc", "dc"] : [], "d0"], parts = [{ r: z, a: "in", b: "gi" }, { r: rd, a: peak ? "dc" : "d0", b: "vdd" }], fets = [], coil = (l, a, b) => parts.push({ l, rs: l * DA.coil, a, b });
  const fet = (k, d, g) => { parts.push({ r: rg, a: g, b: "q" + k }); fets.push({ kind: "n", w, d, g: "q" + k, s: "gnd", b: "gnd" }); };
  for (let k = 1; k <= n; k++) {
    nodes.push("g" + k, "q" + k, "d" + k);
    coil(k === 1 ? lg / 2 : lg, k === 1 ? "gi" : "g" + (k - 1), "g" + k);
    coil(k === 1 ? ld / 2 : ld, "d" + (k - 1), "d" + k);
    fet(k, "d" + k, "g" + k);
    parts.push({ c: extra, a: "d" + k, b: "gnd" });
  }
  if (n) { nodes.push("ge"); coil(lg / 2, "g" + n, "ge"); } else { nodes.push("q1"); fet(1, "d0", peak ? "gc" : "gi"); }
  const gateCoil = DV_PEAK.gate * (z / 2) ** 2 * cg, drainCoil = DV_PEAK.drain * rd * rd * ring * 1e-15;
  if (peak) { coil(gateCoil, "gi", "gc"); coil(drainCoil, "dc", "d0"); }
  nodes.push("do");
  parts.push({ r: z, a: n ? "ge" : "gi", b: "bias" }, { c: ring * 1e-15, a: "do", b: "gnd" });
  coil(last, "d" + n, "do");
  const all = parts.filter(p => p.l).map(p => p.l);
  return { nodes, parts, fets, n, peak, gateCoil, drainCoil, w, wide, m, cg, cd, extra, lg, ld, last, rg, coils: all.length, henry: all.reduce((a, b) => a + b) };
}
const dvRun = labMemo(o => {
  const { nodes, parts, fets, ...c } = dvNet(o), h = DV_UI / LAB_OSR, start = Object.fromEntries(nodes.map(k => [k, /^[gq]/.test(k) ? DV_MID : DV.vdd - DV.swing / 2]));
  const sim = fetTransient({ free: nodes, source: { in: DV_WAVE, bias: DV_MID, vdd: DV.vdd, gnd: 0 }, fets, parts, start, h, steps: DV_WAVE.length }), v = sim.v.do;
  let eye = -9, low = 0, phase = 0;
  for (let p = 0; p < 3 * LAB_OSR; p++) {          // a one pulls the output low
    let up = 9, down = -9;
    for (let k = DV.skip; k < DV.bits - 3; k++) { const x = v[k * LAB_OSR + p]; if (DV_BITS[k]) down = Math.max(down, x); else up = Math.min(up, x); }
    if (up - down > eye) { eye = up - down; low = down; phase = p; }
  }
  const amps = [DV.lo, DV.hi].map(g => (DV.vdd - dvRest(c.wide, o.rd, g)) / o.rd);
  return { o, drive: true, good: sim.good, ...c, v, eye: Math.max(0, eye), low, phase, watts: DV.vdd * (amps[0] + amps[1]) / 2, delay: c.n * Math.sqrt(c.lg * c.cg), tauGate: DA.z / 2 * c.m.cgg * c.wide, tauRing: o.rd * o.ring * 1e-15 };
}, 250);

// ---------------- the lab ----------------
const DA_TOTAL = 320;                    // microns, the big transistor that chapter 2 cuts up
const DA_KNOBS = {
  big: { label: "Transistor width", values: [20, 40, 80, 120, 160, 240, 320, 480, 640], show: v => `${v} µm` },
  cut: { label: "Cut into", values: [1, 2, 4, 5, 8, 10, 16], show: v => v === 1 ? "1 piece" : `${v} pieces` },
  n: { label: "Cells", values: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16], show: v => String(v) },
  w: { label: "Width of each", values: [20, 30, 40, 50, 60, 80], show: v => `${v} µm` },
  vgs: { label: "Gate bias", values: labRange(.7, 1.2, 11).map(v => +v.toFixed(2)), show: v => `${v.toFixed(2)} V` },
  pad: { label: "Drain capacitance trim, L follows", values: labRange(0, 2, 9), show: v => `${v}×` },
  lift: { label: "Gate-line inductance", values: [.6, .8, 1, 1.2, 1.4, 1.6], show: v => `${v}×` },
  casc: { label: "Cascode cells", values: [false, true] },
  cells: { label: "Driver", values: [0, 1, 2, 4, 6, 8], show: v => v > 1 ? `${v} cells on lines` : v ? "One, with peaking coils" : "One transistor" },
  rd: { label: "Drain resistor, width follows", values: [20, 25, 30, 35, 40, 50, 60, 75, 100], show: v => `${v} Ω` },
  ring: { label: "Ring and pads", values: [100, 200, 300, 400], show: v => `${v} fF` },
};
const DA_START = { view: "line", big: 80, cut: 1, n: 8, w: 40, vgs: .95, pad: 1, lift: 1, casc: false };
const daGo = o => {
  if (o.view === "drive") return dvRun({ cells: o.cells, rd: o.rd, ring: o.ring });
  const base = { vgs: o.vgs, casc: o.casc, pad: o.pad, lift: o.lift };
  return o.view === "lump" ? daRun({ ...base, n: 0, w: o.big, casc: false }) : o.view === "cut" ? daRun({ ...base, n: o.cut, w: DA_TOTAL / o.cut }) : daRun({ ...base, n: o.n, w: o.w });
};
const daLump = (w, vgs = .95) => daRun({ n: 0, w, vgs, casc: false, pad: 1, lift: 1 });
const DA_LAST = { gain: 9, bw: 28e9, watts: 25e-3, back: -12 }, DA_FREE = 7;       // targets, and the chapter that has them
const daGhz = x => x >= DA_F.at(-1) ? "over 60 GHz" : `${(x / 1e9).toFixed(1)} GHz`, daNum = (x, d = 1) => labSign(x, d), daSay = x => `${daNum(x)} dB`, daMw = x => `${(x * 1e3).toFixed(1)} mW`;
const daProduct = r => 10 ** (r.gain / 20) * r.bw;
const DA_NOISY = DA_F.findIndex(f => f >= 10e9 - 1e6), DA_40 = DA_F.findIndex(f => f >= 40e9 - 1e6);

const DA_BY_F = { from: 0, to: 60, name: "Frequency (GHz)" }, daLine = a => Array.from(a, (v, i) => [DA_F[i] / 1e9, v]);
const daFigGain = { name: "Gain, S21", legend: [["a", "now"], ["ref", "one 320 µm transistor"], ["ink", "3 dB down"]],
  draw(svg, { now: r }) {
    const ref = daLump(320);
    labPlot(svg, { x: DA_BY_F, y: { from: -10, to: 16, name: "dB" }, marks: [{ y: 0 }], lines: [{ at: r === ref ? [] : daLine(ref.s21), k: "ref", dash: true }, { at: daLine(r.s21), k: "a", wide: true }], dots: r.bw < DA_F.at(-1) ? [{ x: r.bw / 1e9, y: r.gain - 3, k: "ink", r: 6, text: daGhz(r.bw) }] : [] });
  } };
const daFigGainWide = { ...daFigGain, wide: true };
const daFigMatch = { name: "Reflections in the shaded test band", legend: [["b", "input, S11"], ["d", "output, S22"]],
  draw(svg, { now: r, chapter }) {
    const limit = chapter === 5 ? -18 : chapter === DA_FREE ? DA_LAST.back : null;
    labPlot(svg, { x: DA_BY_F, y: { from: -40, to: 0, name: "dB" },
      bands: [{ x: [.5, .9 * r.bw / 1e9], k: "ok", o: .08 }],
      marks: limit === null ? [] : [{ y: limit, k: "ok", text: `${labSign(limit)} dB` }], lines: [{ at: daLine(r.s11), k: "b", wide: true }, { at: daLine(r.s22), k: "d", wide: true }] }); } };
const daFigBack = { name: "From output back to input, S12", legend: [["bad", "now"]],
  draw(svg, { now: r }) { labPlot(svg, { x: DA_BY_F, y: { from: -80, to: 0, name: "dB" }, lines: [{ at: daLine(r.s12), k: "bad", wide: true }] }); } };
const daFigTrade = { name: "Gain and bandwidth", legend: [["ref", "one transistor, 0.95 V gate bias"], ["a", "tried"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, lone = labLogRange(100, 640, 24).map(w => daLump(Math.round(w)));
    labPlot(svg, { x: { from: 2, to: 70, log: true, ticks: [2, 5, 10, 20, 50], name: "Bandwidth (GHz)" }, y: { from: -4, to: 16, name: "Gain (dB)" }, lines: [{ at: s.chapter || s.tried.size > 2 || s.met ? lone.map(q => [q.bw / 1e9, q.gain]) : [], k: "ref", wide: true }],
      dots: [...[...s.tried].map(q => ({ x: q.bw / 1e9, y: q.gain, k: "a", r: 3 })), { x: r.bw / 1e9, y: r.gain, k: "ink", r: 6 }], ...s.chapter === DA_FREE ? { bands: [{ x: [DA_LAST.bw / 1e9, 70], y: [DA_LAST.gain, 16], k: "ok" }] } : {} });
  } };
// What each transistor adds to the output wave, head to tail, turned so that the sum points right.
const daFigSum = { name: "Contributions to the output at 20 GHz", legend: [["a", "gm of each transistor"], ["b", "past them, through Cgd"], ["ok", "the sum"]],
  draw(svg, { now: r }) {
    const { add } = r.cells(DA_SPOT), size = 10 ** (r.at20 / 20), t = r.phase[DA_SPOT], c = Math.cos(-t), d = Math.sin(-t), path = [[0, 0]];
    for (const [a, b] of add) { const [x, y] = path.at(-1); path.push([x + a * c - b * d, y + a * d + b * c]); }
    const end = path.at(-1);
    labPlot(svg, { x: { from: -.4, to: 3, name: "In phase with the output" }, y: { from: -1.1, to: 1.1, name: "Across" }, marks: [{ y: 0 }], lines: [{ at: [[0, 0], [size, 0]], k: "ok", wide: true }, { at: path, k: "a", wide: true }, { at: [end, [size, 0]], k: "b", dash: true }], dots: [...path.map(p => ({ x: p[0], y: p[1], k: "a", r: 3 })), { x: size, y: 0, k: "ok", r: 5 }] });
  } };
const daFigGates = { name: "Signal on each gate at 40 GHz", legend: [["b", "of the wave that came in"]],
  draw(svg, { now: r }) {
    const { v } = r.cells(DA_40);
    labPlot(svg, { x: { from: .3, to: v.length + .7, ticks: v.map((_, i) => [i + 1, String(i + 1)]), name: "Cell" }, y: { from: 0, to: 1.2, name: "Voltage" }, bands: v.map((a, i) => ({ x: [i + .65, i + 1.35], y: [0, Math.hypot(...a)], k: "b", o: .5 })) });
  } };
const daFigCells = { name: "Gain at 40 GHz by number of cells", legend: [["a", "tried"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, all = DA_KNOBS.n.values.map(n => daRun({ ...r.o, n }));
    labPlot(svg, { x: { from: 0, to: 17, name: "Cells" }, y: { from: -10, to: 8, name: "dB" }, marks: [{ y: 0 }], lines: [{ at: s.met || s.tried.size > 4 ? all.map(q => [q.o.n, q.s21[DA_40]]) : [], k: "a" }], dots: [...[...s.tried].map(q => ({ x: q.o.n, y: q.s21[DA_40], k: "a", r: 4 })), { x: r.o.n, y: r.s21[DA_40], k: "ink", r: 6 }] });
  } };
const daFigChain = { name: "The same cells, in a chain or on a line", wide: true, legend: [["bad", "one after another"], ["ok", "on the line"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, one = daLump(r.o.w).gain, all = DA_KNOBS.n.values.map(n => daRun({ ...r.o, n }));
    labPlot(svg, { x: { from: 0, to: 17, name: "Cells" }, y: { from: -80, to: 20, name: "Gain at low frequency (dB)" }, marks: [{ y: 0 }], lines: [{ at: all.map(q => [q.o.n, one * q.o.n]), k: "bad", wide: true }, { at: s.met || s.tried.size > 2 ? all.map(q => [q.o.n, q.gain]) : [], k: "ok", wide: true }], dots: [{ x: r.o.n, y: r.gain, k: "ink", r: 6 }, { x: r.o.n, y: one * r.o.n, k: "bad", r: 5 }] });
  } };
const daFigNoise = { name: "Noise added, against the source's own", legend: [["b", "resistor at the gate line's end"], ["bad", "transistors"], ["ref", "everything else"]],
  draw(svg, { now: r }) { const line = k => daLine(r.nf.map(q => q[k])); labPlot(svg, { x: { from: 0, to: 40, name: "Frequency (GHz)" }, y: { from: 0, to: 2.5, name: "Times the source" }, lines: [{ at: line("other"), k: "ref" }, { at: line("transistors"), k: "bad", wide: true }, { at: line("gate end"), k: "b", wide: true }] }); } };
const daFigNf = { name: "Noise figure", legend: [["a", "now"], ["ref", "one 320 µm transistor"]],
  draw(svg, { now: r }) { labPlot(svg, { x: { from: 0, to: 40, name: "Frequency (GHz)" }, y: { from: 0, to: 10, name: "dB" }, marks: [{ y: 3.6, k: "ok", text: "3.6 dB" }], lines: [{ at: daLine(daLump(320).nf.map(q => q.f)), k: "ref", dash: true }, { at: daLine(r.nf.map(q => q.f)), k: "a", wide: true }], dots: [{ x: 10, y: r.nf[DA_NOISY].f, k: "ink", r: 6 }] }); } };
// The circuit, with at most four of its cells drawn.
const daSheet = (r, d) => {
  const { line, fet, coil, res, cap, gnd, dot, wave, text } = fetArt, o = r.drive ? { ...r.o, n: r.n, w: r.w } : r.o, m = Math.min(4, o.n), top = 36, low = o.casc ? 204 : 152, X = k => 170 + k * 100, gap = o.n > m ? 74 : 0, end = X(m - 1) + gap;
  d.push(wave(18, low), gnd(18, low + 34), line([18, low], [26, low]), res(26, low, false), text(46, low - 14, "source, 50 Ω", "b", "middle"), line([66, low], [76, low]), coil(76, low), line([126, low], [X(0) - 34, low]));
  d.push(line([X(0), top], [130, top]), coil(80, top), line([80, top], [40, top]), res(40, top), ...r.drive ? [line([32, top + 40], [48, top + 40]), text(54, top + 44, "1.8 V", "ref"), text(50, top + 26, `${o.rd} Ω`, "a")] : [gnd(40, top + 40), text(50, top + 26, "50 Ω", "ref")]);
  for (let k = 0; k < m; k++) {
    const x = X(k), q = o.casc ? 122 : 72;
    d.push(line([x, 72], [x, top]), dot(x, top), fet(x, q, "a"), line([x - 34, q + 25], [x - 34, low]), dot(x - 34, low), gnd(x, q + 50), text(x + 6, q + 30, `${+o.w.toFixed(1)} µm`, "a"));
    if (o.casc) d.push(fet(x, 72, "d"), line([x - 34, 97], [x - 42, 97], [x - 42, 104]), gnd(x - 42, 104));
    if (r.extra > 1e-17) d.push(cap(x + 18, top), gnd(x + 18, top + 34));
    if (k < m - 1) d.push(line([x, top], [x + 32, top]), coil(x + 32, top), line([x + 82, top], [x + 100, top]), line([x - 34, low], [x - 9, low]), coil(x - 9, low), line([x + 41, low], [x + 66, low]));
  }
  const last = X(m - 1);
  if (gap) d.push(line([last, top], [last + 34, top]), line([last - 34, low], [last, low]), text(last + 80, 104, `${o.n - m} more`, "ink", "middle"), text(last + 54, top + 4, "· · ·", "ink", "middle"), text(last + 20, low + 4, "· · ·", "ink", "middle"));
  d.push(line([end, top], [end + 32, top]), coil(end + 32, top), line([end + 82, top], [end + 104, top]), dot(end + 104, top), ...r.drive ? [cap(end + 104, top), gnd(end + 104, top + 34), text(end + 118, top + 22, `ring, ${o.ring} fF`, "ok")] : [res(end + 104, top), gnd(end + 104, top + 40), text(end + 116, top + 26, "load, 50 Ω", "a")], text(end + 112, top - 6, "out", "a"));
  d.push(line([end - 34, low], [end - 9, low]), coil(end - 9, low), line([end + 41, low], [end + 66, low]), res(end + 66, low), gnd(end + 66, low + 40), text(end + 78, low + 26, "50 Ω", "ref"));
  d.push(text(20, 14, `Drain · L = ${amUnit(r.ld, "H")} · C = ${amUnit(r.cd + r.extra, "F")} (+${amUnit(r.extra, "F")} trim)`, "a"),
    text(86, low + 24, `Gate · L = ${amUnit(r.lg, "H")} · C = ${amUnit(r.cg, "F")}`, "b"));
  d.unshift('<g class="fa-big">');
  d.push("</g>");
  return `0 0 ${Math.max(490, end + 200)} ${low + 50}`;
};
const daFigSheet = { name: "The circuit: two lines and a row of transistors", wide: true, draw(svg, { now: r }) { const d = [], box = daSheet(r, d); fetDraw(svg, d, box); } };
const daFigPlan = { name: "Distributed reference, 8 × 40 µm at 0.95 V", wide: true, draw(svg) { const d = [], box = daSheet(daRun({ n: 8, w: 40, vgs: .95, casc: false, pad: 1, lift: 1 }), d); fetDraw(svg, d, box); } };
const daFigOne = { name: "The circuit now: one transistor",
  draw(svg, { now: r }) {
    const { line, fet, res, gnd, dot, wave, text } = fetArt, d = [], x = 214, low = 105, top = 46;
    d.push(wave(20, low), gnd(20, low + 34), line([20, low], [36, low]), res(36, low, false), text(56, low - 14, "source, 50 Ω", "b", "middle"), line([76, low], [x - 34, low]), dot(126, low), res(126, low), gnd(126, low + 40), text(138, low + 26, "50 Ω", "ref"));
    d.push(fet(x, 80, "a"), gnd(x, 130), text(x + 10, 110, `${r.o.w} µm`, "a"), line([x, 80], [x, top], [x + 110, top]), dot(x + 50, top), res(x + 50, top), gnd(x + 50, top + 40), text(x + 40, top + 26, "50 Ω", "ref", "end"));
    d.push(dot(x + 110, top), res(x + 110, top), gnd(x + 110, top + 40), text(x + 122, top + 26, "load, 50 Ω", "a"), text(x + 118, top - 6, "out", "a"));
    fetDraw(svg, d, "0 0 400 170");
  } };

// ---------------- figures of the driver ----------------
const dvOne = r => dvRun({ ...r.o, cells: 0 }), dvBest = (cells, ring) => DA_KNOBS.rd.values.map(rd => dvRun({ cells, rd, ring })).filter(r => r.watts <= DV_LAST.watts).reduce((a, b) => b.eye > a.eye ? b : a);
const dvV = x => `${labFloor(x, 2)} V`;
const DV_LAST = { eye: .62, watts: 28e-3, coils: 10, ring: 300 };
const dvFigSheet = { name: "The driver and its ring", wide: true,
  draw(svg, { now: r }) {
    const d = [];
    if (r.n) { const box = daSheet(r, d); fetDraw(svg, d, box); return; }
    const { line, fet, coil, res, cap, gnd, dot, wave, text } = fetArt, x = 280, up = r.peak ? 50 : 0, low = 137 + up, top = 70 + up;
    d.push('<g class="fa-big">', wave(20, low), gnd(20, low + 34), line([20, low], [36, low]), res(36, low, false), text(56, low - 14, "source, 50 Ω", "b", "middle"), line([76, low], [172, low]), r.peak ? coil(172, low) : line([172, low], [222, low]), line([222, low], [x - 34, low]), dot(150, low), res(150, low), gnd(150, low + 40), text(162, low + 26, "50 Ω", "ref"));
    d.push(fet(x, low - 25, "a"), gnd(x, low + 25), text(x + 10, low + 4, `${Math.round(r.wide)} µm, gate ${amUnit(r.cg, "F")}`, "a"), line([x, low - 25], [x, top]), dot(x, top), res(x, top - up - 40), line([x - 8, top - up - 40], [x + 8, top - up - 40]), text(x + 14, top - up - 36, "1.8 V", "ref"), text(x + 14, top - up - 14, `${r.o.rd} Ω`, "a"));
    if (r.peak) d.push(`<g transform="rotate(90 ${x} ${top - 50})">${coil(x, top - 50)}</g>`);
    d.push(line([x, top], [x + 50, top]), coil(x + 50, top), line([x + 100, top], [x + 150, top]), dot(x + 150, top), cap(x + 150, top), gnd(x + 150, top + 34), text(x + 164, top + 22, `ring, ${r.o.ring} fF`, "ok"), "</g>");
    fetDraw(svg, d, `0 0 560 ${192 + up}`);
  } };
const dvEye = (canvas, r, rgb) => labDrawEye(canvas, r.v.subarray(DV.skip * LAB_OSR), r.phase % LAB_OSR, [.55, 2], rgb, [{ top: r.low + r.eye, bottom: r.low, open: r.eye, cut: DV.vdd - DV.swing / 2, label: dvV(r.eye) }], .2);
const dvFigOne = { name: "One transistor, same resistor and power", canvas: true, draw(canvas, { now: r }) { dvEye(canvas, dvOne(r), LAB_INKS.d); } };
const dvFigNow = { name: "Your driver", canvas: true, draw(canvas, { now: r }) { dvEye(canvas, r, LAB_INKS.a); } };
const dvInk = r => r.n ? "a" : r.peak ? "c" : "d", DV_KEYS = [["d", "one transistor"], ["c", "with peaking"]];
const dvFigDrain = { name: "Eye by drain resistor", legend: [...DV_KEYS, ["a", "on lines"]],
  draw(svg, s) {
    const r = s.now, { ring } = r.o, line = cells => DA_KNOBS.rd.values.map(rd => [rd, dvRun({ cells, rd, ring }).eye]), tried = [...s.tried].filter(q => q.o.ring === ring);
    labPlot(svg, { x: { from: 18, to: 110, log: true, ticks: [20, 30, 40, 60, 100], name: "Drain resistor (Ω), more power to the left" }, y: { from: 0, to: 1, name: "Eye at 40 Gb/s (V)" }, marks: [{ y: DV_LAST.eye, k: "ok", text: `${DV_LAST.eye} V` }],
      lines: [{ at: s.solved || tried.filter(q => !q.o.cells).length > 2 ? line(0) : [], k: "d", wide: true }, { at: s.solved ? line(1) : [], k: "c", wide: true }, { at: s.solved && r.n ? line(r.n) : [], k: "a", wide: true }],
      dots: [...tried.map(q => ({ x: q.o.rd, y: q.eye, k: dvInk(q), r: 4 })), { x: r.o.rd, y: r.eye, k: "ink", r: 6 }] });
  } };
const dvFigRing = { name: `Best eye within ${DV_LAST.watts * 1e3} mW`, legend: [...DV_KEYS, ["a", "4 cells"]],
  draw(svg, s) {
    const r = s.now, line = cells => DA_KNOBS.ring.values.map(ring => [ring, dvBest(cells, ring).eye]);
    labPlot(svg, { x: { from: 60, to: 440, ticks: DA_KNOBS.ring.values, name: "Ring and pads (fF), each with its best resistor" }, y: { from: 0, to: 1, name: "Eye at 40 Gb/s (V)" }, lines: s.solved ? [{ at: line(0), k: "d", wide: true }, { at: line(1), k: "c", wide: true }, { at: line(4), k: "a", wide: true }] : [], dots: [{ x: r.o.ring, y: r.eye, k: "ink", r: 6 }],
      notes: s.solved ? [] : [{ x: 250, y: .9, text: "The curves appear when you meet the targets", k: "ref" }] });
  } };

const DA_CHAPTERS = [
  {
    name: "One big transistor", start: { ...DA_START, view: "lump" }, knobs: ["big"],
    predict: ["At fixed bias, what happens to input bandwidth when the transistor gets wider?", "It falls", "It rises"],
    hints: ["The source must charge a larger gate.", "Cgate ∝ W and f3dB ≈ 1/(2π · 25 Ω · Cgate). Gain scales roughly with gm.", "Compare 160 and 320 µm at the same gate bias."],
    takeaway: "A single wide transistor buys gain with input capacitance. More current at the same bias does little for the gain–bandwidth product.",
    text: `Aim for 9 dB of low-frequency gain between 50 Ω ports with the widest possible bandwidth. The top circuit previews a distributed amplifier. Start with the single transistor below it. The two matching resistors stay fixed as you change width.`,
    math: ({ now: r }) => String.raw`<p>The load and its matching resistor leave 25 Ω for the drain:</p>
      $$|S_{21}|\approx g_m\frac{Z_0}{2}=${amTexU(r.gm, "S")}\cdot25\ \Omega=${(r.gm * 25).toFixed(2)}$$
      <p>and the gate has to be charged through 25 Ω as well:</p>
      $$f_{3dB}\lesssim\frac{1}{2\pi\,\frac{Z_0}{2}\,C_g}$$
      <p>Both $g_m$ and $C_g$ grow with the width, so it cancels out of the product:</p>
      $$|S_{21}|\cdot f_{3dB}\lesssim\frac{g_m}{2\pi C_g}=f_T$$
      <p>$f_T$ is ${(r.m.gm / 2 / Math.PI / r.m.cgg / 1e9).toFixed(0)} GHz here. You have ${(daProduct(r) / 1e9).toFixed(0)} GHz, because the Miller effect and the gate's own resistance take their share.</p>`,
    ask: "Reach a gain of 8.5 dB. Then look at what is left of the bandwidth.",
    goal(s) { const r = s.now, ok = r.gain >= 8.5; return [ok, ok ? `${daSay(r.gain)}, and only ${daGhz(r.bw)}. Every width sits on the same curve. ${daMw(r.watts)} buys gain or speed, never both.` : `${daSay(r.gain)} with ${daGhz(r.bw)}.`]; },
    figs: [daFigPlan, daFigOne, daFigTrade, daFigGain, daFigMatch],
  },
  {
    name: "Hide the capacitor", start: { ...DA_START, view: "cut", cut: 1 }, knobs: ["cut"],
    predict: ["If you split the width into twice as many matched cells, what happens to the ideal line cutoff?", "It doubles", "It stays fixed"],
    hints: ["Total gate charge stays similar, but the capacitance per section falls.", "At fixed Z₀, L = CZ₀² and fc = 1/(πZ₀C).", "Compare four and eight cells at 320 µm total width."],
    takeaway: "A matched ladder spreads charging over propagation time. Its cutoff rises as sections get smaller, until other losses dominate.",
    text: `A coaxial cable is full of capacitance, and yet it carries tens of gigahertz. Its inductance hides the capacitance: together they are a wave with 50 Ω. So cut the big transistor into pieces, put a coil between them, and let
      the gates be the capacitance of a cable. Same total width, same current.`,
    math: ({ now: r }) => String.raw`<p>A ladder of coils and capacitors looks like a resistor,</p>
      $$Z_0=\sqrt{\frac{L}{C}}\ \Rightarrow\ L=CZ_0^2=${amTexU(r.lg, "H")}$$
      <p>up to its cutoff, where neighbouring pieces stop acting as one line:</p>
      $$f_c=\frac{1}{\pi\sqrt{LC}}=\frac{1}{\pi Z_0C}=${(r.fc / 1e9).toFixed(0)}\ \text{GHz}$$
      <p>Halve each piece and $f_c$ doubles. Coil values are per cell, with half coils at both ends. The gate capacitance is all still there, ${amTexU(r.cg * r.o.n, "F")} of it. It no longer adds up to one time constant. It adds up to a <b>delay</b> instead:</p>
      $$t=n\sqrt{LC}=${(r.o.n * r.cg * DA.z * 1e12).toFixed(0)}\ \text{ps}$$`,
    ask: "Cut until the bandwidth reaches 25 GHz.",
    goal(s) { const r = s.now, ok = r.bw >= 25e9; return [ok, ok ? `${daGhz(r.bw)} instead of ${daGhz(daLump(320).bw)}, with the same ${DA_TOTAL} µm, the same ${daMw(r.watts)} and the same gain. ${r.o.n > 5 ? "Finer cuts no longer help: something other than the cutoff sets the limit now." : "Try finer cuts too. They stop helping, although the cutoff keeps rising."}` : `${daGhz(r.bw)}. The cutoff of this line is ${(r.fc / 1e9).toFixed(0)} GHz.`]; },
    figs: [daFigSheet, daFigGainWide, { ...daFigMatch, wide: true }],
  },
  {
    name: "Arrive together", start: { ...DA_START, pad: 0 }, knobs: ["pad"],
    predict: ["If the drain line is too fast, which change slows it while preserving its nominal impedance?", "Increase both L and C proportionally", "Increase C alone"],
    hints: ["Check the direction of the phasor steps as the two line delays approach equality.", "Z₀ = √(L/C) and τ = √(LC). Equal delay per cell makes paths from different cells equally long in time.", "Start at 0.5× trim and try 1×."],
    takeaway: "Phase alignment can recover bandwidth even with more capacitance. Here the inductors change with the capacitors.",
    text: `There are two lines. The input wave runs along the gates and starts each transistor in turn. Every drain then launches a wave of its own on the drain line. For coherent addition both waves need the same delay per cell. The drain starts with less capacitance. Each trim step changes both drain capacitance and inductance to preserve the nominal 50 Ω impedance.`,
    math: ({ now: r }) => String.raw`<p>A trim of 1× adds the difference between gate and drain capacitance. With total drain capacitance $C_d$ per cell,</p>
      $$C_d=${amTexU(r.cd + r.extra, "F")},\quad L_d=Z_0^2 C_d=${amTexU(r.ld, "H")}$$
      <p>Cell $k$ starts $k\tau_g$ late, and its output has $(n-k)\tau_d$ still to go. The sum at the output:</p>
      $$S_{21}\propto\sum_{k=1}^{n}e^{-j\omega[k\tau_g+(n-k)\tau_d]}$$
      <p>With $\tau_g=\tau_d$ the exponent does not depend on $k$, and all $n$ terms point the same way. Now</p>
      $$\begin{aligned}\tau_g&=${(Math.sqrt(r.lg * r.cg) * 1e12).toFixed(2)}\ \text{ps}\\\tau_d&=${(Math.sqrt(r.ld * (r.cd + r.extra)) * 1e12).toFixed(2)}\ \text{ps}\end{aligned}$$
      <p>Waves also leave toward the other end of the drain line. There they do not add, and a resistor absorbs what is left.</p>`,
    ask: "Tune the drain line for at least 27 GHz of bandwidth. Watch the 20 GHz phasors.",
    goal(s) { const r = s.now, ok = r.bw >= 27e9; return [ok, ok ? `${daGhz(r.bw)}. Adding ${amUnit(r.extra * r.o.n, "F")} across the drains and retuning the coils made the amplifier ${(r.bw / daRun({ ...r.o, pad: 0 }).bw).toFixed(1)} times faster. On a line, timing matters more than capacitance.` : s.tried.size > 1 ? `${daGhz(r.bw)}. The arrows ${r.o.pad > 1 ? "turn the other way now: the drain line is too slow." : "still turn away from each other."}` : ""]; },
    figs: [daFigSheet, daFigGainWide, { ...daFigSum, wide: true }],
  },
  {
    name: "Add, do not multiply", start: { ...DA_START, n: 2 }, knobs: ["n"],
    predict: ["What happens to ideal low-frequency voltage gain when the number of identical matched cells doubles?", "It roughly doubles", "It squares"],
    hints: ["Each cell launches a contribution into the same output line.", "For coherent currents, |S21| ≈ n gm Z₀/2. Doubling amplitude adds about 6 dB.", "Start with five cells, then compare eight."],
    takeaway: "Cells contribute in parallel through traveling waves. Their currents add coherently at low frequency, while line loss limits the useful bandwidth.",
    text: "One 40 µm cell between 50 Ω terminations has a gain below one. Amplifiers in a chain multiply their gains, so a chain of such cells only gets worse. On the line, their currents add.",
    math: ({ now: r }) => String.raw`<p>One cell alone:</p>
      $$g_m\frac{Z_0}{2}=${(r.gm * 25).toFixed(2)}\quad(${daNum(daLump(r.o.w).gain)}\ \text{dB})$$
      <p>In a chain and on the line:</p>
      $$\begin{aligned}\text{chain}&=\left(g_m\tfrac{Z_0}{2}\right)^n=${labTex((r.gm * 25) ** r.o.n)}\\\text{line}&=n\,g_m\tfrac{Z_0}{2}=${(r.o.n * r.gm * 25).toFixed(2)}\end{aligned}$$
      <p>So the line works even where a single transistor has less than unity gain. That is why it was invented: in 1936 for vacuum tubes, and since then for every technology that is asked to exceed itself.</p>`,
    ask: "Reach at least 8.5 dB of low-frequency gain and 20 GHz of bandwidth.",
    goal(s) { const r = s.now, ok = r.gain >= 8.5 && r.bw >= 20e9; return [ok, ok ? `${r.o.n} cells: ${daSay(r.gain)} up to ${daGhz(r.bw)}. In a chain they would lose ${Math.round(-daLump(r.o.w).gain * r.o.n)} dB.` : r.gain >= 8.5 ? `${daSay(r.gain)}, but the bandwidth is down to ${daGhz(r.bw)}. Fewer will do.` : `${daSay(r.gain)}.`]; },
    figs: [daFigSheet, daFigChain, daFigGainWide],
  },
  {
    name: "The last one starves", start: { ...DA_START, n: 16 }, knobs: ["n"],
    predict: ["At 40 GHz, can another identical cell reduce gain?", "Yes, line loss can outweigh its contribution", "No, another cell always adds gain"],
    hints: ["Look at the wave amplitude at the last gate.", "Gate loss per cell grows approximately as f² Cg² Rg Z₀. An extra drain section also attenuates earlier contributions.", "Compare 12 cells with eight at 40 GHz."],
    takeaway: "The best cell count depends on frequency. A weakly driven final gate can cost more in line loss than it contributes.",
    text: "If the currents add, why not use a hundred cells? Look at 40 GHz, and at how much of the input wave is left when it reaches the last gate.",
    math: ({ now: r }) => String.raw`<p>Every gate has a resistance in its polysilicon, ${r.rg.toFixed(1)} Ω here, and takes a bite from the wave:</p>
      $$\alpha_g\approx\tfrac12\,\omega^2C_g^2\,R_g\,Z_0=${(.5 * (2 * Math.PI * 40e9 * r.cg) ** 2 * r.rg * DA.z).toFixed(2)}$$
      <p>in each cell at 40 GHz. The drain line loses $\alpha_d$ per cell. Beyond</p>
      $$n_{opt}=\frac{\ln(\alpha_g/\alpha_d)}{\alpha_g-\alpha_d}$$
      <p>a further cell gets less signal than its drain costs the others.</p>
      <p>$\alpha_g$ grows with $f^2$, so the best number depends on where you want the gain. It also explains chapter 2: cutting finer leaves the total loss as it was.</p>`,
    ask: "Find the number of cells with the most gain at 40 GHz.",
    goal(s) { const r = s.now, best = Math.max(...DA_KNOBS.n.values.map(n => daRun({ ...r.o, n }).s21[DA_40])), ok = r.s21[DA_40] >= best - .02; return [ok, ok ? `${r.o.n} cells, ${daSay(r.s21[DA_40])}. Twice as many give less there, for twice the current. At low frequency more would still help, so extra cells only tilt the response.` : s.tried.size > 1 ? `${daSay(r.s21[DA_40])} at 40 GHz.` : ""]; },
    figs: [daFigSheet, daFigGates, daFigCells, daFigGainWide],
  },
  {
    name: "Keep the lines apart", start: { ...DA_START }, knobs: ["casc", "n"],
    predict: ["What happens to output resistance when a cascode is added?", "It rises", "It falls"],
    hints: ["The upper device shields the lower drain from changes on the output line.", "Output loading scales with n gds Z₀/2. The cascode’s internal pole scales with (gm₂ + gmb₂)/Cmid.", "Enable cascodes and compare eight and ten cells."],
    takeaway: "A cascode can improve isolation and matching. Check its internal pole and the extra supply power before choosing it.",
    text: "Gate-drain capacitance couples the lines, and each transistor loads the drain line. Add a second device above each cell to reduce both effects. Its gate has fixed DC bias and appears grounded for AC. This is the cascode from the first lab.",
    math: ({ now: r }) => String.raw`<p>The drain line sees $n$ output conductances in parallel. Below cutoff its 50 Ω holds only while</p>
      $$n\,g_{ds}\,\frac{Z_0}{2}\ll1:\qquad${(r.o.n * r.o.w * (r.o.casc ? r.m.gds * r.top.gds / (r.top.gm + r.top.gmb + r.top.gds) : r.m.gds) * 25).toFixed(2)}$$
      <p>The cascode divides $g_{ds}$ by the gain of the upper transistor.</p>
      <p>It also adds a node between the two. Its pole lies at</p>
      $$f\approx\frac{g_{m2}+g_{mb2}}{2\pi C_{mid}}$$
      <p>and in this process that is not far above the band. The supply rises from 1.2 to 1.8 V.</p>`,
    ask: "Keep S11 and S22 at or below −18 dB from 0.5 GHz through 90% of the bandwidth. Reach at least 9.5 dB of low-frequency gain.",
    goal(s) {
      const r = s.now, ok = r.back <= -18 && r.backOut <= -18 && r.gain >= 9.5, plain = daRun({ ...r.o, casc: false });
      return [ok, ok ? `S11 ${daSay(r.back)}, S22 ${daSay(r.backOut)}, and almost nothing leaks back from output to input. The plain cell had an S22 of ${daSay(plain.backOut)}. The price: ${daGhz(r.bw)} of bandwidth against ${daGhz(plain.bw)}. In faster processes the cascode usually wins outright. Here its middle node is too slow.` : !r.o.casc ? `S22 is ${daSay(r.backOut)}. Fewer cells help the match, but not the gain.` : r.gain < 9.5 ? `Clean, but only ${daSay(r.gain)}.` : `S11 ${daSay(r.back)}, S22 ${daSay(r.backOut)}.`];
    },
    figs: [daFigSheet, daFigGainWide, daFigMatch, daFigBack],
  },
  {
    name: "The forgotten half", start: { ...DA_START, n: 6, casc: false }, knobs: ["n"],
    predict: ["Does the gate termination drive the cells in the same order as the signal?", "It reaches them in reverse order", "It reaches them in the same order"],
    hints: ["Follow one noise wave from the far end of the gate line.", "For the reverse wave, consecutive paths differ by two cell delays. The ideal first null occurs near nβ = π.", "Compare six and ten cells at 10 GHz."],
    takeaway: "Noise from one termination reaches all cells coherently. Those contributions can cancel even while the forward signal adds.",
    text: "Matched terminations absorb reflections. They also cost signal power and add thermal noise. Each drain launches waves in both directions. And the resistor at the end of the gate line makes noise that the transistors amplify.",
    math: ({ now: r }) => String.raw`<p>The noise figure counts all noise against the source's own:</p>
      $$F=1+\underbrace{G_{end}}_{${r.nf[DA_NOISY]["gate end"].toFixed(2)}}+\underbrace{\frac{4\gamma}{n\,g_mZ_0}}_{${r.nf[DA_NOISY].transistors.toFixed(2)}}+\dots$$
      <p>at 10 GHz now. The noise of the end resistor travels <b>against</b> the signal. Its contributions reach the output with different delays:</p>
      $$G_{end}=\left(\frac{\sin n\beta}{n\sin\beta}\right)^2,\quad\beta=\omega\sqrt{LC}$$
      <p>At low frequency there is no delay, and it is as loud as the source: 3 dB at least. When the line is half a wavelength long, it cancels.</p>
      <p>At low frequency equal waves reach both ends of the drain line. At higher frequencies, the backward waves can partially cancel.</p>`,
    ask: "Why does the noise fall between 1 and 10 GHz? Then get the noise figure at 10 GHz to 3.6 dB or less.",
    answers: [["The transistors get quieter", () => "Their curve hardly moves down there. Another one drops to almost nothing."], ["The end resistor's noise runs backward and cancels", () => "Yes. It reaches the transistors in the wrong order, so their outputs no longer add up.", true], ["The coils filter it out", () => "Coils pass everything up to the cutoff, which is far above."]],
    goal(s) { const r = s.now, f = r.nf[DA_NOISY].f, ok = s.answered && f <= 3.6; return [ok, ok ? `${f.toFixed(1)} dB with ${r.o.n} cells. One wide transistor with the same matching resistors has ${daLump(320).nf[DA_NOISY].f.toFixed(1)} dB, because its resistor noise and its signal arrive together. Distance is what tells them apart.` : s.answered ? `${f.toFixed(1)} dB.` : ""]; },
    figs: [daFigSheet, daFigNoise, daFigNf, daFigGainWide],
  },
  {
    name: "What SKY130 can do", edit: true, start: { ...DA_START, n: 4, w: 40, vgs: 1.05 }, knobs: ["n", "w", "vgs", "pad", "lift"],
    predict: ["Does increasing only gate inductance leave the line impedance unchanged?", "No, it increases", "Yes, it stays at 50 Ω"],
    hints: ["Start near matched delay. Trade a little gate mismatch for improved response near the band edge.", "Zg ≈ √(Lg/Cg). Compare S11 and S22 over the shaded band while watching DC power n ID VDD.", "Start at six 60 µm cells and 0.9 V. Try 1.25× drain trim and 1.4× gate inductance."],
    takeaway: "Distributed gain trades bias power, matching and inductor area for bandwidth. Verify coil parasitics and coupling after layout.",
    text: "Everything is yours now. Compare against a single transistor swept from 100 to 640 µm at 0.95 V. The coils have series resistance, but no parasitic capacitance or mutual coupling. This is a circuit estimate before layout.",
    math: ({ now: r }) => String.raw`<p>Your amplifier:</p>
      $$\begin{array}{l|r}\text{gain}\times\text{bandwidth}&${(daProduct(r) / 1e9).toFixed(0)}\ \text{GHz}\\f_T\text{ at this bias}&${(r.m.gm / 2 / Math.PI / r.m.cgg / 1e9).toFixed(0)}\ \text{GHz}\\\text{delay}&${(r.o.n * Math.sqrt(r.lg * r.cg) * 1e12).toFixed(0)}\ \text{ps}\\\text{coils}&${2 * (r.o.n + 1)}\\\text{noise at 10 GHz}&${r.nf[DA_NOISY].f.toFixed(1)}\ \text{dB}\end{array}$$
      <p>What you paid for speed: area for the coils, a delay, power dissipated in the terminations, and the bias current of every cell.</p>
      <p>More gate inductance raises the impedance along the gate line, which lifts the top of the band. Less bias saves far more power than it costs gain.</p>`,
    ask: "Meet all four targets. Check both reflections in the shaded band from 0.5 GHz through 90% of your bandwidth.",
    spec: ({ now: r }) => [
      [r.gain >= DA_LAST.gain, `${DA_LAST.gain} dB of gain`, `${labSign(Math.floor(r.gain * 10 + 1e-9) / 10, 1)} dB`],
      [r.bw >= DA_LAST.bw, `${DA_LAST.bw / 1e9} GHz of bandwidth`, daGhz(Math.floor(r.bw / 1e8) * 1e8)],
      [r.watts <= DA_LAST.watts, `${DA_LAST.watts * 1e3} mW or less`, `${(Math.ceil(r.watts * 1e4 - 1e-6) / 10).toFixed(1)} mW`],
      [Math.max(r.back, r.backOut) <= DA_LAST.back, `Reflections of ${labSign(DA_LAST.back)} dB or less`, `${labSign(Math.ceil(Math.max(r.back, r.backOut) * 10 - 1e-6) / 10, 1)} dB`],
    ],
    goal({ now: r }) {
      const ok = r.gain >= DA_LAST.gain && r.bw >= DA_LAST.bw && r.watts <= DA_LAST.watts && Math.max(r.back, r.backOut) <= DA_LAST.back;
      return [ok, ok ? `Done: ${daSay(r.gain)} up to ${daGhz(r.bw)} for ${daMw(r.watts)}. The 320 µm reference at 0.95 V reaches ${daSay(daLump(320).gain)} with ${daGhz(daLump(320).bw)} of bandwidth. Gain times bandwidth is ${(daProduct(r) / 1e9).toFixed(0)} GHz, above the transistor's own ${(r.m.gm / 2 / Math.PI / r.m.cgg / 1e9).toFixed(0)} GHz. The editor opens the whole thing.`
        : r.gain < DA_LAST.gain ? "More total width, or more bias, for gain." : r.watts > DA_LAST.watts ? "Too much power. The gate bias is the strongest lever." : r.bw < DA_LAST.bw ? `${daGhz(r.bw)}. Check the timing of the two lines, and the impedance of the gate line.`
          : r.back > DA_LAST.back ? "S11 exceeds the limit. Adjust the gate inductance and watch the input reflection."
            : "S22 exceeds the limit. What does the capacitor at each drain do to the output reflection?"];
    },
    figs: [daFigSheet, daFigTrade, daFigMatch, daFigGainWide],
  },
  {
    name: "A ring at the end", start: { ...DA_START, view: "drive", cells: 0, rd: 50, ring: 300 }, knobs: ["cells", "rd", "ring"],
    predict: ["One transistor must keep a swing of 1 V. You halve its drain resistor. What happens to its gate capacitance?", "It doubles", "It halves"],
    hints: ["Half the resistance needs twice the current for the same swing, and so twice the width. Lines can hide that gate. They cannot hide the ring.", "One transistor has two time constants, 25 Ω · Cgate and R · Cring. Peaking coils sharpen both a little. The lines remove the first.", "Start with 4 cells and 35 Ω."],
    takeaway: "Lines hide the transistors, not the load. They win when a large load needs a wide gate, driven from 50 Ω. For a small ring, a few peaking coils do as well. A strong pre-driver right beside one transistor also removes the gate delay, for power of its own.",
    text: `To its driver a ring modulator is a capacitor: 300 fF here, with its pads. It sits in one place, so no line can hide it as it hid the gates. Give it 1 V at 40 Gb/s. The transistor width follows the resistor to keep that swing.`,
    math: ({ now: r }) => String.raw`<p>The swing needs a current, and the current needs a width:</p>
      $$I=\frac{1\ \text{V}}{R}=${amTexU(DV.swing / r.o.rd, "A")}\ \Rightarrow\ W=${r.wide.toFixed(0)}\ \mu\text{m}$$
      <p>One transistor of that width has two capacitors to charge, and a bit lasts 25 ps:</p>
      $$\begin{aligned}\tau_{gate}&\approx\tfrac{Z_0}{2}\,C_{gate}=${(r.tauGate * 1e12).toFixed(1)}\ \text{ps}\\\tau_{ring}&\approx R\,C_{ring}=${(r.tauRing * 1e12).toFixed(1)}\ \text{ps}\end{aligned}$$
      <p>$W\propto1/R$, so a smaller $R$ helps one and hurts the other. Their product stays the same.</p>
      <p>${r.n ? `On the lines the gate time constant has become a delay of ${(r.delay * 1e12).toFixed(0)} ps. The ring's is still there.` : r.peak ? "Peaking coils hold the current back from each capacitor's resistor for a moment, so the edges get steeper. Both time constants are still there." : "Coils can soften that. Lines remove one of the two."}</p>
      <p>The power follows from the resistor, not from the circuit:</p>
      $$P\approx V_{DD}\,\frac{1\ \text{V}}{2R}=${(r.watts * 1e3).toFixed(1)}\ \text{mW}$$`,
    ask: "Try several resistors with one transistor. Then try peaking coils, then lines, and meet all four targets.",
    spec: ({ now: r }) => [
      [r.eye >= DV_LAST.eye, `Eye of ${DV_LAST.eye} V at 40 Gb/s`, dvV(r.eye)],
      [r.o.ring >= DV_LAST.ring, `Ring of ${DV_LAST.ring} fF or more`, `${r.o.ring} fF`],
      [r.watts <= DV_LAST.watts, `${DV_LAST.watts * 1e3} mW or less`, `${(Math.ceil(r.watts * 1e4 - 1e-6) / 10).toFixed(1)} mW`],
      [r.coils <= DV_LAST.coils, `${DV_LAST.coils} coils or fewer`, String(r.coils)],
    ],
    goal(s) {
      const r = s.now, { ring } = r.o, ok = r.eye >= DV_LAST.eye && ring >= DV_LAST.ring && r.watts <= DV_LAST.watts && r.coils <= DV_LAST.coils, one = dvBest(0, ring);
      if (ok) {
        const small = dvBest(1, 100), peak = dvBest(1, ring);
        return [ok, `${dvV(r.eye)} into ${ring} fF. One transistor reaches ${dvV(one.eye)} within this power, and ${dvV(peak.eye)} with peaking coils. This driver has ${r.coils} coils against their 1 and 3, and ${(r.delay * 1e12).toFixed(0)} ps of delay.
          A smaller ring changes the answer: at 200 fF the peaked transistor draws level, and at 100 fF it wins, with ${dvV(small.eye)} for ${daMw(small.watts)}.`];
      }
      if (ring < DV_LAST.ring) return [ok, `${dvV(r.eye)}, into only ${ring} fF. One transistor with peaking coils can reach ${dvV(dvBest(1, ring).eye)} here. The target needs ${DV_LAST.ring} fF.`];
      if (r.peak) return [ok, `${dvV(r.eye)}. Peaking coils take one transistor to ${dvV(dvBest(1, ring).eye)} at best within ${DV_LAST.watts * 1e3} mW. Now hide its gate in a line.`];
      if (!r.n) return [ok, [...s.tried].filter(q => !q.o.cells && q.o.ring === ring).length < 3 ? `${dvV(r.eye)}. Try smaller and larger resistors.`
        : `The best one transistor does is ${dvV(one.eye)}, at ${one.o.rd} Ω. With less resistance its gate is too slow, with more the ring is. Now add peaking coils.`];
      const cutoff = 1 / (Math.PI * Math.sqrt(r.lg * r.cg));
      if (r.eye < DV_LAST.eye && cutoff < .6 * DV.baud) return [ok, `${dvV(r.eye)}. ${r.n} cells this wide are too coarse to act as a line: it cuts off at ${daGhz(cutoff)}. Use more cells, or a larger resistor for less width.`];
      if (r.watts > DV_LAST.watts) return [ok, `${dvV(r.eye)} for ${daMw(r.watts)}. A larger resistor needs less current.`];
      if (r.eye >= DV_LAST.eye) return [ok, `${dvV(r.eye)}, but ${r.coils} coils. Fewer cells will do.`];
      return [ok, ring > DV_LAST.ring ? `${dvV(r.eye)}. This ring is too large for the power target. Try ${DV_LAST.ring} fF.` : `${dvV(r.eye)}. The gates are hidden, but the ring still takes ${(r.tauRing * 1e12).toFixed(0)} ps to charge. Which resistor makes that shorter?`];
    },
    figs: [dvFigSheet, dvFigOne, dvFigNow, dvFigDrain, dvFigRing],
  },
];

function daStats({ now: r }) {
  if (r.drive) return [["Eye", dvV(r.eye), `moves the ring by ${Math.round(r.eye * MR_RING.dl_dv_pm)} pm`], ["Power", daMw(r.watts), "set by the resistor"],
    ["Transistor width", `${Math.round(r.wide)} µm`, `${amUnit(r.m.cgg * r.wide, "F")} of gate`], ["Coils", String(r.coils), `${amUnit(r.henry, "H")} in all`]];
  return [["Gain", daSay(r.gain), r.peak > .3 ? `peaks ${r.peak.toFixed(1)} dB higher` : "at low frequency"], ["Bandwidth", daGhz(r.bw), `gain times bandwidth ${r.bw >= DA_F.at(-1) ? "over " : ""}${(daProduct(r) / 1e9).toFixed(0)} GHz`],
    ["Power", daMw(r.watts), `${(r.amps * 1e3).toFixed(1)} mA through ${r.wide.toFixed(0)} µm`], ["Reflections", daSay(Math.max(r.back, r.backOut)), `worst S11 or S22 to ${daGhz(.9 * r.bw)}`]];
}

// The amplifier as a schematic. Bias arrives through very large coils and capacitors, which signals do not see.
const daDesign = r => r.drive ? { drive: r.o, n: r.n } : ({ n: r.o.n, w: r.o.w, vgs: r.o.vgs, casc: r.o.casc, vtop: r.vtop ?? daBias({ vgs: r.o.vgs, casc: r.o.casc }).vtop, lg: r.lg, ld: r.ld, extra: r.extra, rg: r.rg });
const daCoil = t => (id, l, x, y) => t.add(id, "inductor", x, y, { L: +l.toPrecision(6) }).add(id + "R", "resistor", x + 80, y, { R: +(l * DA.coil).toPrecision(5) }).wire(id + ",p2", id + "R,p1");
function daBuild(sch, d, analysis) {
  if (d.drive) { dvBuild(sch, d.drive, analysis); return; }
  const t = fetSheet(), step = 210, x0 = 330, top = 60, low = 470, X = k => x0 + (k - 1) * step, coil = daCoil(t);
  t.add("VIN", "vdc", 20, low + 30, { V: 0 }).gnd("VIN,p2", 20, low + 120).add("RS", "resistor", 70, low, { R: DA.z }).wire("VIN,p1", "RS,p1").add("CIN", "capacitor", 130, low, { C: 1e-6 }).wire("RS,p2", "CIN,p1");
  t.add("VG", "vdc", 130, low + 120, { V: d.vgs }).gnd("VG,p2", 130, low + 210).add("LG", "inductor", 190, low + 90, { L: 1e-3 }).wire("VG,p1", "LG,p1");
  t.add("VDD", "vdc", 20, top + 90, { V: d.casc ? DA.vdd - .35 : DA.vds }).gnd("VDD,p2", 20, top + 180).add("LD", "inductor", 80, top + 60, { L: 1e-3 }).wire("VDD,p1", "LD,p1").add("CD", "capacitor", 90, top, { C: 1e-6 }).add("RD", "resistor", 20, top, { R: DA.z }, { rot: 180 }).wire("RD,p1", "CD,p1").gnd("RD,p2", -40, top + 40);
  if (d.casc) t.add("VC", "vdc", 120, 260, { V: +d.vtop.toFixed(5) }).gnd("VC,p2", 120, 350);
  let gate = "CIN,p2", drain = "CD,p2";
  t.wire("LG,p2", gate).wire("LD,p2", drain);
  for (let k = 1; k <= d.n; k++) {
    const x = X(k), half = k === 1 ? .5 : 1, tap = "RG" + k;
    coil("LG" + k, d.lg * half, x - 140, low);
    coil("LD" + k, d.ld * half, x - 140, top);
    t.wire(gate, `LG${k},p1`).wire(drain, `LD${k},p1`).add(tap, "resistor", x - 50, 400, { R: +d.rg.toPrecision(5) }, { rot: 270 }).wire(`LG${k}R,p2`, tap + ",p1").add("M" + k, "sky130_nfet", x, 330, fetNfet(d.w)).wire(tap + ",p2", `M${k},g`).gnd(`M${k},s`, x + 20, 420).wire(`M${k},b`, `M${k},s`);
    if (d.casc) t.add("T" + k, "sky130_nfet", x, 220, fetNfet(d.w)).wire(`T${k},s`, `M${k},d`).wire(`T${k},b`, `M${k},s`).wire("VC,p1", `T${k},g`);
    drain = d.casc ? `T${k},d` : `M${k},d`;
    t.wire(`LD${k}R,p2`, drain);
    if (d.extra > 1e-17) t.add("CP" + k, "capacitor", x + 60, top + 60, { C: +d.extra.toPrecision(5) }, { rot: 90 }).wire(drain, `CP${k},p1`).gnd(`CP${k},p2`, x + 70, top + 140);
    drain = `LD${k}R,p2`; gate = `LG${k}R,p2`;
  }
  const e = X(d.n + 1);
  coil("LGE", d.lg / 2, e - 140, low);
  coil("LDE", d.ld / 2, e - 140, top);
  t.wire(gate, "LGE,p1").wire(drain, "LDE,p1").add("CGE", "capacitor", e + 20, low, { C: 1e-6 }).wire("LGER,p2", "CGE,p1").add("RGE", "resistor", e + 80, low + 50, { R: DA.z }, { rot: 90 }).wire("CGE,p2", "RGE,p1").gnd("RGE,p2", e + 90, low + 130);
  t.add("COUT", "capacitor", e + 20, top, { C: 1e-6 }).wire("LDER,p2", "COUT,p1").add("RL", "resistor", e + 80, top + 50, { R: DA.z }, { rot: 90 }).wire("COUT,p2", "RL,p1").gnd("RL,p2", e + 90, top + 130);
  t.probe("in_v", "VIN,p1").probe("out_v", "RL,p1").into(sch, analysis, { mode: "ac", f_start: 1e8, f_stop: 1e11, points: 121 });
}
// The ring driver as a schematic, with the lab's own bits.
function dvBuild(sch, o, analysis) {
  const c = dvNet(o), n = c.n, t = fetSheet(), top = 60, low = 470, X = k => 330 + (k - 1) * 210, e = X(Math.max(1, n) + 1), coil = daCoil(t), bits = [[0, dvSource(DV_BITS.at(-1))]];
  DV_BITS.forEach((b, k) => { const a = DV_BITS[(k + DV.bits - 1) % DV.bits]; if (a !== b) bits.push([k * DV_UI + 1e-16, dvSource(a)], [(k + DV.rise) * DV_UI, dvSource(b)]); });
  t.add("VIN", "vpwl", 20, low + 30, { data: bits.map(([x, v]) => `${+x.toPrecision(7)} ${+v.toFixed(4)}`).join("\n") }).gnd("VIN,p2", 20, low + 120).add("RS", "resistor", 70, low, { R: DA.z }).wire("VIN,p1", "RS,p1");
  t.add("VDD", "vdc", 20, top + 90, { V: DV.vdd }).gnd("VDD,p2", 20, top + 180).add("RD", "resistor", 70, top, { R: o.rd }).wire("VDD,p1", "RD,p1");
  let gate = "RS,p2", drain = "RD,p2";
  for (let k = 1; k <= Math.max(1, n); k++) {
    const x = X(k), g = "RG" + k, m = "M" + k;
    if (n) {
      coil("LG" + k, k === 1 ? c.lg / 2 : c.lg, x - 140, low);
      coil("LD" + k, k === 1 ? c.ld / 2 : c.ld, x - 140, top);
      t.wire(gate, `LG${k},p1`).wire(drain, `LD${k},p1`);
      gate = `LG${k}R,p2`; drain = `LD${k}R,p2`;
    }
    if (c.peak) {
      coil("LGP", c.gateCoil, x - 140, low - 90); coil("LDP", c.drainCoil, x - 140, top);
      t.wire(gate, "LGP,p1").wire(drain, "LDP,p1");
      drain = "LDPR,p2";
    }
    t.add(g, "resistor", x - 50, 400, { R: +c.rg.toPrecision(5) }, { rot: 270 }).add(m, "sky130_nfet", x, 330, fetNfet(c.w)).wire(c.peak ? "LGPR,p2" : gate, g + ",p1").wire(g + ",p2", m + ",g").wire(drain, m + ",d").gnd(m + ",s", x + 20, 420).wire(m + ",b", m + ",s");
    if (c.extra) t.add("CP" + k, "capacitor", x + 60, top + 60, { C: +c.extra.toPrecision(5) }, { rot: 90 }).wire(drain, `CP${k},p1`).gnd(`CP${k},p2`, x + 70, top + 140);
  }
  if (n) { coil("LGE", c.lg / 2, e - 140, low); t.wire(gate, "LGE,p1"); gate = "LGER,p2"; }
  t.add("RGE", "resistor", e + 40, low, { R: DA.z }).wire(gate, "RGE,p1").add("VB", "vdc", e + 110, low + 30, { V: DV_MID }).wire("RGE,p2", "VB,p1").gnd("VB,p2", e + 110, low + 120);
  coil("LR", c.last, e - 140, top);
  t.wire(drain, "LR,p1").add("CR", "capacitor", e + 40, top + 60, { C: o.ring * 1e-15 }, { rot: 90 }).wire("LRR,p2", "CR,p1").gnd("CR,p2", e + 50, top + 140);
  t.probe("ring_v", "CR,p1").probe("source_v", "VIN,p1").into(sch, analysis, { mode: "transient", t_stop: DV.bits * DV_UI, points: DV.bits * LAB_OSR });
}

function initDaLab(openInEditor) {
  let stage = null;
  return async () => {
    await fetLoad();
    stage ||= labBoard({
      id: "da-lab", title: "Transistors on a wave", chapters: DA_CHAPTERS, knobs: DA_KNOBS, stats: daStats, run: daGo,
      assumptions: ({ now: r }) => r.drive ? `SKY130 TT, 27 °C · 0.5 to 1.0 V at the gates, from 50 Ω · 1.8 V supply through ${r.o.rd} Ω · ${Math.round(r.wide)} µm in all · ${r.n ? "8 Ω/nH coils, no coupling or parasitic C" : `Lumped stage, ${r.coils === 1 ? "one coil" : r.coils + " coils"}`} · Large signal, 40 Gb/s` : `SKY130 TT, 27 °C · 50 Ω ports · ${r.o.vgs.toFixed(2)} V gate bias · ${r.o.casc ? "1.8 V cascode" : "1.2 V common source"} · ${r.wide} µm input width · ${r.o.n ? "8 Ω/nH coils, no coupling or parasitic C" : "Lumped stage"} · Small signal, 0.5–60 GHz`,
      about: `SKY130 nfet_01v8 at 0.15 µm, typical corner at 27 °C, at 1.2 V drain-source (cascodes: 0.45 V and 1 V, from 1.8 V), from tables of the PDK's BSIM4 model with all nine capacitances between gate, drain and source. Gates are 5 µm fingers contacted at both ends, 134 Ω each
        from 48.2 Ω per square of polysilicon. Coils lose 8 Ω per nanohenry, a Q of about 16 at 20 GHz. Series resistance is constant, so Q scales with frequency. Each line has half a coil at both ends. Bias enters through ideal chokes and blocking capacitors. Reflections are the
        worst up to 90% of the bandwidth. Not included: coil and pad capacitance, coupling between coils, wiring, large-signal compression, and the drop in the bias chokes. Real layouts lose a part of the bandwidth to these. The editor shows the
        voltage at the load for 1 V from the source, which reads 6 dB below S21. The last chapter is a transient of ${DV.bits} random bits with the same transistors, large signals included. The supply feeds the drains through the drain resistor. The ring is a fixed capacitor, without
        photon lifetime or series resistance, and every driver reaches it through the same coil. The peaked transistor adds one coil at its gate and one at its drain resistor, sized for the largest eye into 300 fF. Power counts the drain current only.
        The ranking depends on the 50 Ω source: from about 15 Ω, one plain transistor beats these lines, at the cost of a strong pre-driver. A chain of CMOS inverters, as in "Twice the supply", is such a pre-driver and is not simulated here.`,
      edit: ({ now }) => openInEditor(daDesign(now)),
    });
    stage.open();
  };
}
