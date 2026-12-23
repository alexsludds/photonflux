// "A driver inside the modulator": a full-screen lab on a distributed amplifier that shares one chip
// with a traveling-wave Mach-Zehnder modulator. A gate line runs down the middle between the arms.
// At every tap one NFET pulls on each arm's electrode, and the arms' junctions face opposite ways.
//
// Every design is solved in the browser as a linear ladder with BSIM4 capacitances; the light then
// follows the sine of the interferometer. tests/test_dm_lab.py holds it to the circuit solver.
// Needs lab-stage.js, lab-kit.js, eq-lab.js, mrm-lab.js, fet-lab.js, amp-lab.js (amUnit) and
// tw-lab.js (TW_PN, TW_MORE, twVpi, twSeries, twDoped, twTop, twOut, twOptLoss, twPattern, twScore, twFigEye).

const DM_UI = 1 / 53.125e9, DM_NYQ = .5 / DM_UI, DM_TAPS = 5;
const DM = {
  vds: 1.2, vgs: 1.2, emf: 1.2, most: 1.95,   // bias of every NFET, swing of the gate source behind its resistor, and the PDK's limit on drain-source voltage [V]
  finger: 67, tr: 8e-12,                      // ohms of a 5 um gate finger contacted at both ends; edges of the drive [s]
  ng: 2.2, z0: 75, nrf: 2.4, end: 45,         // index of the bare gate line; the bare electrodes; every matched resistor [Ohm]
  step: .2, top: 120e9,                       // longest section of line [mm], highest frequency solved for waveforms
};
const DM_F = Float64Array.from(labRange(.5e9, 60e9, 120)), DM_AT = DM_F.findIndex(f => f >= DM_NYQ - .5e9);
const dmDb = x => 20 * Math.log10(Math.max(x, 1e-9));
// The junction at a doping of `dope` 1e17 per cm3 on each side, against TW_PN, which stands for 4e17. The depletion
// width goes as 1 / sqrt(N), so capacitance and phase shift per volt both go as sqrt(N). Loss and series resistance
// are twDoped and twSeries.
const dmDense = o => Math.sqrt(o.dope / 4);
const dmVpi = o => twVpi(o) / dmDense(o);
const dmCj = o => dmDense(o) * TW_PN.cj0_ff_um * 1e-9 / Math.sqrt(1 + o.bias / TW_PN.vbi);     // F/m at the bias
// Microns of each tap, per arm. A taper of 1 falls linearly from the head to almost nothing at the tail.
function dmWidths({ n, w, taper }) {
  const by = Array.from({ length: n }, (_, k) => n > 1 ? Math.max(.05, 1 + taper * (1 - 2 * k / (n - 1))) : 1), all = by.reduce((s, x) => s + x);
  return by.map(x => x / all * w);
}
// Bare impedance of the electrode after each tap. It falls by a factor of `steer` from the first piece to the last.
const dmSteps = ({ n, steer, zd }) => Array.from({ length: n }, (_, k) => zd * steer ** (n > 1 ? .5 - k / (n - 1) : 0));

// The ladder. The arms mirror each other, so it holds one arm and half of the gate line, which has
// twice the impedance. Tap k sits at the start of the k-th of n equal pieces of modulator.
function dmNet(o) {
  const { n, w, len, zg, zd, rh } = o, m = fetBody(DM.vgs, DM.vds, 0), ws = dmWidths(o);
  const S = Math.ceil(len / n / DM.step - 1e-9), dz = len * 1e-3 / n / S, neper = TW_PN.rf_loss_dB_cm * 100 / 8.685889638;
  const line = (z, index) => ({ l: z * index / TW_C * dz, c: index / z / TW_C * dz, r: 2 * neper * z * dz });
  const cj = dmCj(o) * dz, rj = twSeries(o) / dz, gate = line(zg, DM.ng), G = line(2 * zg, DM.ng), steps = dmSteps(o);
  const loaded = (z, index, load) => { const l = z * index / TW_C, c = index / z / TW_C + load; return { z: Math.sqrt(l / c), index: TW_C * Math.sqrt(l * c) }; };
  const taps = w * m.c[0][0] / len * 1e3, drain = z => loaded(z, DM.nrf, cj / dz + taps), dline = drain(zd), local = steps.map(z => drain(z).z);
  const rt = Math.round(DM.end * local.at(-1) / loaded(DM.z0, DM.nrf, dmCj({ ...o, dope: 4 }) + taps).z);      // matched to the tail
  const nodes = [], fets = [], cells = [], parts = [{ r: 2 * DM.end, a: "g0", b: "0" }, { r: rh, a: "d0", b: "0" }];
  for (let k = 0, i = 0; k < n; k++) {
    const D = line(steps[k], DM.nrf);
    let g = "g" + k, d = "d" + k;
    nodes.push(g, "q" + k, d);
    parts.push({ r: DM.finger / (ws[k] / 5), a: g, b: "q" + k });
    fets.push({ w: ws[k], d, g: "q" + k, s: "0", m });
    for (let j = 0; j < S; j++, i++) {
      const half = j ? 1 : .5, h = "h" + i, v = "v" + i, u = "u" + i;
      if (k < n - 1) { nodes.push(h); parts.push({ l: G.l * half, rs: G.r * half, a: g, b: h }, { c: G.c, a: h, b: "0" }); g = h; }
      nodes.push(v, u);
      parts.push({ l: D.l * half, rs: D.r * half, a: d, b: v }, { c: D.c, a: v, b: "0" }, { r: rj, a: v, b: u }, { c: cj, a: u, b: "0" });
      cells.push({ u, z: (i + .5) * dz });
      d = v;
    }
    if (k < n - 1) parts.push({ l: G.l / 2, rs: G.r / 2, a: g, b: "g" + (k + 1) }, { l: D.l / 2, rs: D.r / 2, a: d, b: "d" + (k + 1) });
    else { nodes.push("de"); parts.push({ r: 2 * DM.end, a: g, b: "0" }, { l: D.l / 2, rs: D.r / 2, a: d, b: "de" }, { r: rt, a: "de", b: "0" }); }
  }
  return { net: fetAc({ nodes, parts, fets }), m, ws, cells, S, gate, gline: loaded(zg, DM.ng, 2 * w * m.cgg / len * 1e3), dline, taps, steps, local, rt };
}
const dmSlip = (f, z) => 2 * Math.PI * f * TW_PN.n_group / TW_C * z;     // phase of the light's own delay
// What the light sees: the junction voltages, each at the time it passes, averaged. NFETs invert, so the sign turns.
const dmEye = (c, f) => c.cells.map(({ u, z }) => { const t = dmSlip(f, z); return [u, -Math.cos(t) / c.cells.length, -Math.sin(t) / c.cells.length]; });
const dmRead = ({ net }, node) => { const i = net.index(node); return [net.re[i], net.im[i]]; };
// Seen by the light, per volt of the gate source's EMF.
function dmResponse(c, f) {
  c.net.back(f, dmEye(c, f));
  return dmRead(c, "g0").map(x => x / 2 / DM.end);
}
// One period of `drive` [V of EMF] over `span` seconds, through `gain(f)`, which returns a list of transfers.
function dmPass(drive, span, gain) {
  const n = drive.length, x = Float64Array.from(drive), y = new Float64Array(n);
  labFft(x, y);
  const outs = [];
  for (let k = 0; k <= Math.min(n / 2 - 1, DM.top * span); k++) gain(Math.max(1e6, k / span)).forEach(([a, b], j) => {
    const [re, im] = outs[j] ||= [new Float64Array(n), new Float64Array(n)], p = x[k] * a - y[k] * b, q = x[k] * b + y[k] * a;
    re[k] = p; im[k] = q;
    if (k) { re[n - k] = p; im[n - k] = -q; }
  });
  return outs.map(([re, im]) => { labFft(re, im, true); return re; });
}
const dmTurn = o => 2 * Math.PI / dmVpi(o);   // phase between the arms per volt that the light sees on each
// Drive levels of -1..1 that put the four light levels at even distances, and those levels [W].
function dmLevels(o, dc) {
  const swing = dc * DM.emf / 2 * dmTurn(o), top = twTop(o), low = twOut(o, -swing), high = twOut(o, swing);
  const inner = [1, 2].map(k => Math.asin(2 * (low + (high - low) * k / 3) / top - 1) / swing);
  return { swing, drive: [-1, ...inner, 1], light: [0, 1, 2, 3].map(k => low + (high - low) * k / 3) };
}

const dmRun = labMemo(o => {
  const c = dmNet(o), db = Array.from(DM_F, f => dmDb(labCx.abs(dmResponse(c, f)))), dc = labCx.abs(dmResponse(c, 1e6)), levels = dmLevels(o, dc), [low, , , high] = levels.light;
  const amps = c.m.id * o.w, vdd = DM.vds + amps / (1 / o.rh + 1 / c.rt);      // the supply feeds each arm through both of its resistors
  const upto = DM_F.findIndex(f => f >= 40e9 - 1e6);
  const r = { o, c, db, dc, levels, amps, vdd, watts: 2 * amps * vdd, bw: fetBandwidth(DM_F, db),
    nyq: db[DM_AT] - dmDb(dc), worst: Math.min(...db.slice(0, upto + 1)) - dmDb(dc), er: labDb(high / low), oma: high - low, omaDbm: labDb((high - low) * 1e3) };
  // At one frequency: what each tap adds to what the light sees, and the junction voltage along the way.
  r.at = f => {
    const drops = [], gates = [], seen = [], gm = c.m.gm, { net } = c;
    net.at(f, { g0: 1 / 2 / DM.end });
    for (let k = 0; k < o.n; k++) gates.push(dmRead(c, "q" + k));
    for (const { u, z } of c.cells) seen.push([z * 1e3, labCx.abs(dmRead(c, u))]);
    net.back(f, dmEye(c, f));
    for (let k = 0; k < o.n; k++) drops.push(labCx.mul(labCx.mul(gates[k], dmRead(c, "d" + k)), [-gm * c.ws[k], 0]));
    return { add: drops, seen };
  };
  labLazy(r, "edge", () => {              // a rising edge of the drive, as the light sees it [V per volt]
    const n = 1024, span = 960e-12, x = Float64Array.from({ length: n }, (_, i) => { const t = i / n * span, e = u => .5 - .5 * Math.cos(Math.PI * Math.min(1, Math.max(0, u / DM.tr))); return e(t - 100e-12) - e(t - 580e-12); });
    const [v] = dmPass(x, span, f => [dmResponse(c, f)]);
    return Array.from(v.subarray(0, 420), (y, i) => [(i / n * span - 100e-12) * 1e12, y]);
  });
  labLazy(r, "eye", () => {
    const drive = twPattern(MR_BITS, levels.drive).map(v => v * DM.emf / 2), taps = Array.from({ length: o.n }, (_, k) => "d" + k).concat("de");
    const [v, ...drains] = dmPass(drive, MR_BITS.length * DM_UI, f => {
      const h = dmResponse(c, f);
      c.net.at(f, { g0: 1 / 2 / DM.end });
      return [h, ...taps.map(k => dmRead(c, k))];
    });
    const y = mrFilter(v.map(x => twOut(o, x * dmTurn(o)))), s = twScore(y, r.oma, DM_TAPS, twAhead(DM_TAPS));
    const peaks = drains.map(d => d.reduce((a, b) => Math.max(a, b))), peak = Math.max(...peaks);
    return { y, ...s, net: r.omaDbm - s.tdecq, peak: DM.vds + peak, at: peaks.indexOf(peak) };      // `at` counts taps from 0; n is the far end
  });
  return r;
}, 300);

// ---------------- the lab ----------------
const DM_KNOBS = {
  n: { label: "Taps along the modulator", values: [1, 2, 3, 4, 5, 6, 8, 10, 12, 16], show: v => String(v) },
  w: { label: "Transistor width per arm", values: [40, 60, 80, 100, 120, 160, 200, 240, 280, 320], show: v => `${v} µm` },
  zg: { label: "Bare gate line impedance", values: [40, 50, 60, 70, 80, 90, 100, 110, 120], show: v => `${v} Ω` },
  rh: { label: "Resistor at the electrodes' head", values: [8, 10, 12, 15, 20, 25, 30, 45], show: v => `${v} Ω` },
  taper: { label: "Width moved to the head", values: labRange(-1, 1, 9), show: v => v ? `${labSign(v * 100)}%` : "even" },
  steer: { label: "Electrode impedance, head over tail", values: [1, 1.5, 2, 2.5, 3, 3.5, 4], show: v => v > 1 ? `${v}×` : "constant" },
  dope: { label: "Junction doping, per cm³", values: [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8], show: v => `${v} × 10¹⁷` },
  zd: { label: "Bare electrode impedance", values: [60, 75, 90, 105, 120, 140], show: v => `${v} Ω` },
  len: { label: "Modulator length", values: [1.5, 2, 2.5, 3, 3.5, 4], show: v => `${v} mm` },
};
const DM_START = { n: 1, w: 200, taper: 0, len: 3, zg: 70, rh: 45, steer: 1, zd: DM.z0, bias: 1, dope: 4, laser: 16, lock: 0 };
const DM_ER = 3.5;                       // least extinction ratio that the lab accepts [dB]
const DM_SPEC = { net: .8, tdecq: 1.4, watts: .16 };
const dmGhz = x => x >= DM_F.at(-1) ? "over 60 GHz" : `${labFloor(x / 1e9, 1)} GHz`, dmSay = (x, d = 1) => `${labSign(x, d)} dB`, dmMw = x => `${(x * 1e3).toFixed(0)} mW`;
const dmPasses = r => r.eye.net >= DM_SPEC.net && r.eye.tdecq <= DM_SPEC.tdecq && r.er >= DM_ER && r.watts <= DM_SPEC.watts && r.eye.peak <= DM.most;

const DM_BY_F = { from: 0, to: 60, name: "Frequency (GHz)" }, dmCurve = r => [[0, dmDb(r.dc)], ...r.db.map((v, i) => [DM_F[i] / 1e9, v])];
// `other` gives the design to compare with.
const dmFigResponse = (other, name) => ({ name: "What the light sees, per volt of drive", legend: [["a", "now"], ...other ? [["ref", name]] : []],
  draw(svg, s) {
    const ref = other && dmRun({ ...s.now.o, ...other });
    labPlot(svg, { x: DM_BY_F, y: { from: -24, to: 3, name: "dB" }, marks: [{ x: DM_NYQ / 1e9, text: "Nyquist" }],
      lines: [...ref && ref !== s.now ? [{ at: dmCurve(ref), k: "ref", dash: true }] : [], { at: dmCurve(s.now), k: "a", wide: true }], dots: [{ x: DM_NYQ / 1e9, y: s.now.db[DM_AT], k: "ink", r: 5 }] });
  } });
// The chip from above, light from left to right. A box is a transistor, its height its width in microns.
const dmFigChip = { name: "The chip from above", wide: true, legend: [["d", "light"], ["a", "electrodes, taper exaggerated"], ["b", "gate line"], ["ink", "transistors, in µm"]],
  draw(svg, { now: { o, c } }) {
    const { line, res, gnd, dot, text } = fetArt, L = 110, W = 440, R = L + W, mid = 128, arms = [[40, -1], [216, 1]], most = Math.max(...c.ws), d = [];
    const path = (k, p, wide) => `<path class="fa-p lk-${k}" style="stroke-width:${wide}" d="${p}"/>`;
    d.push(path("d", `M10 ${mid}H34C60 ${mid} 60 ${arms[0][0]} 92 ${arms[0][0]}H${R + 18}C${R + 50} ${arms[0][0]} ${R + 50} ${mid} ${R + 76} ${mid}H${R + 100}`, 2), path("d", `M34 ${mid}C60 ${mid} 60 ${arms[1][0]} 92 ${arms[1][0]}H${R + 18}C${R + 50} ${arms[1][0]} ${R + 50} ${mid} ${R + 76} ${mid}`, 2));
    d.push(path("b", `M${L - 16} ${mid}H${o.n > 1 ? L + W * (o.n - 1) / o.n : L}`, 4), text(L - 18, mid - 9, "in", "b", "end"), text(o.n > 1 ? L + W * (o.n - 1) / o.n + 14 : L + 14, mid + 5, `${DM.end} Ω`, "b"));
    for (const [y, side] of arms) {
      const e = y - side * 12, tip = e - side * 4;
      d.push(...c.steps.map((z, k) => { const h = Math.min(22, 6 * (DM.z0 / z) ** 1.8); return `<rect class="lk-a" style="fill:var(--k);stroke:none" x="${(L + W * k / o.n).toFixed(1)}" y="${(e - h / 2).toFixed(1)}" width="${(W / o.n + .5).toFixed(1)}" height="${h.toFixed(1)}"/>`; }), text(L - 6, e + (side < 0 ? 16 : -8), `${o.rh} Ω`, "a", "end"), text(R + 6, e + (side < 0 ? 16 : -8), `${c.rt} Ω`, "ref"));
      c.ws.forEach((w, k) => {
        const x = L + W * k / o.n + 5, h = 6 + 34 * w / most, at = (tip + mid) / 2;
        d.push(line([x, tip], [x, mid]), `<rect class="fa-box" x="${x - 5}" y="${(at - h / 2).toFixed(1)}" width="10" height="${h.toFixed(1)}"/>`);
        if (side < 0) d.push(text(x + 9, at + 4, `${+w.toFixed(w < 10 ? 1 : 0)}`, "ink"));
      });
    }
    fetDraw(svg, ['<g class="fa-big">', ...d, "</g>"], "0 26 660 204");
  } };
const dmFigAlong = (other, name) => ({ name: "Junction voltage along the way, at Nyquist", legend: [["a", "now"], ["ref", name]],
  draw(svg, { now: r }) {
    const ref = dmRun({ ...r.o, ...other });
    labPlot(svg, { x: { from: 0, to: r.o.len, name: "Position (mm)" }, y: { from: 0, to: 1, name: "Per volt of drive" },
      lines: [...ref === r ? [] : [{ at: ref.at(DM_NYQ).seen, k: "ref", dash: true }], { at: r.at(DM_NYQ).seen, k: "a", wide: true }] });
  } });
// What each tap adds to what the light sees, head to tail, turned so that the first arrow points right.
const dmFigArrows = { name: "Each tap's push on the light, at Nyquist", wide: true, legend: [["a", "one step per tap"], ["ok", "the sum"], ["ref", "gate line in step with the light"]],
  draw(svg, { now: r }) {
    const walk = q => { const { add } = q.at(DM_NYQ), size = labCx.abs(add[0]), turn = [add[0][0] / size, -add[0][1] / size], path = [[0, 0]]; for (const a of add) path.push(labCx.add(path.at(-1), labCx.mul(a, turn))); return path; };
    const path = walk(r), ref = walk(dmRun({ ...r.o, zg: 100 }));
    labPlot(svg, { x: { from: -.02, to: .5, name: "In step with the first tap (V per volt of drive)" }, y: { from: -.2, to: .2, name: "Out of step" }, marks: [{ y: 0 }],
      lines: [{ at: ref, k: "ref", dash: true }, { at: [[0, 0], path.at(-1)], k: "ok", wide: true }, { at: path, k: "a", wide: true }], dots: path.map(([x, y]) => ({ x, y, k: "a", r: 3 })) });
  } };
const dmFigEdge = { name: "A step of the drive, as the light sees it", wide: true, legend: [["a", "now"], ["ref", "45 Ω at the head"]],
  draw(svg, { now: r }) {
    const ref = dmRun({ ...r.o, rh: 45 });
    labPlot(svg, { x: { from: -20, to: 160, name: "Time (ps)" }, y: { from: -.05, to: 1.05, name: "Per volt of drive" }, bands: [{ x: [0, DM_UI * 1e12], k: "ok" }], notes: [{ x: 9.4, y: .96, text: "1 symbol", k: "ok" }],
      lines: [...ref === r ? [] : [{ at: ref.edge, k: "ref", dash: true }], { at: r.edge, k: "a", wide: true }] });
  } };
const dmFigTrade = { name: "Extinction ratio and bandwidth", legend: [["ref", "every width at the front"], ["ink", "now"], ["ok", "goal"]],
  draw(svg, s) {
    const all = DM_KNOBS.w.values.map(w => dmRun({ ...s.now.o, w }));
    labPlot(svg, { x: { from: 0, to: 40, name: "Bandwidth (GHz)" }, y: { from: 0, to: 10, name: "Extinction ratio (dB)" }, marks: [{ y: DM_ER, k: "ok" }], lines: [{ at: s.met || s.tried.size > 2 ? all.map(q => [q.bw / 1e9, q.er]) : [], k: "ref" }],
      dots: [...[...s.tried].map(q => ({ x: q.bw / 1e9, y: q.er, k: "a", r: 3 })), { x: s.now.bw / 1e9, y: s.now.er, k: "ink", r: 6 }] });
  } };
const dmFigTaps = { name: "Lowest response up to 40 GHz, by number of taps", legend: [["a", "tried"], ["ink", "now"], ["ok", "goal"]],
  draw(svg, s) {
    const all = DM_KNOBS.n.values.map(n => dmRun({ ...s.now.o, n }));
    labPlot(svg, { x: { from: 0, to: 17, name: "Taps" }, y: { from: -22, to: -4, name: "dB below low frequency" }, marks: [{ y: -10, k: "ok" }], lines: [{ at: s.met ? all.map(q => [q.o.n, q.worst]) : [], k: "a" }],
      dots: [...[...s.tried].map(q => ({ x: q.o.n, y: q.worst, k: "a", r: 4 })), { x: s.now.o.n, y: s.now.worst, k: "ink", r: 6 }] });
  } };
const dmFigByRh = { name: "What the head resistor changes", legend: [["b", "low frequency"], ["a", "Nyquist"], ["ok", "3 dB apart"]],
  draw(svg, s) {
    const all = DM_KNOBS.rh.values.map(rh => dmRun({ ...s.now.o, rh })), show = s.met || s.tried.size > 2, both = [["b", q => dmDb(q.dc)], ["a", q => q.db[DM_AT]]];
    labPlot(svg, { x: { from: 5, to: 48, name: "Head resistor (Ω)" }, y: { from: -10, to: 1, name: "dB" }, lines: show ? [...both.map(([k, of]) => ({ at: all.map(q => [q.o.rh, of(q)]), k, wide: true })), { at: all.map(q => [q.o.rh, dmDb(q.dc) - 3]), k: "ok", dash: true }] : [],
      dots: both.flatMap(([k, of]) => [...s.tried].map(q => ({ x: q.o.rh, y: of(q), k, r: q === s.now ? 6 : 4 }))) });
  } };
const dmFigTaper = { name: "TDECQ by taper", legend: [["a", "tried"], ["ink", "now"], ["ok", "goal"]],
  draw(svg, s) {
    const all = s.met ? DM_KNOBS.taper.values.map(taper => dmRun({ ...s.now.o, taper })) : [], cap = q => Math.min(3.4, q.eye.tdecq);
    labPlot(svg, { x: { from: -105, to: 105, name: "Width moved to the head (%)" }, y: { from: 0, to: 3.5, name: "TDECQ (dB)" }, marks: [{ y: 1, k: "ok" }], lines: [{ at: all.filter(q => Number.isFinite(q.eye.tdecq)).map(q => [q.o.taper * 100, q.eye.tdecq]), k: "a" }],
      dots: [...[...s.tried].map(q => ({ x: q.o.taper * 100, y: cap(q), k: "a", r: 4 })), { x: s.now.o.taper * 100, y: cap(s.now), k: "ink", r: 6 }] });
  } };
const dmFigSteps = { name: "Impedance of the electrode along the way", wide: true, legend: [["a", "now, with the junctions"], ["ok", "to send all current forward"]],
  draw(svg, { now: { o, c } }) {
    const stairs = a => a.flatMap((z, k) => [[k * o.len / o.n, z], [(k + 1) * o.len / o.n, z]]);
    labPlot(svg, { x: { from: 0, to: o.len, name: "Position (mm)" }, y: { from: 0, to: 120, name: "Ω" }, lines: [{ at: stairs(dmIdeal(c)), k: "ok", dash: true }, { at: stairs(c.local), k: "a", wide: true }] });
  } };
const dmFigSteer = { name: "Swing against TDECQ", legend: [["ref", "constant electrode, every head resistor"], ["ink", "now"], ["ok", "goal"]],
  draw(svg, s) {
    const all = DM_KNOBS.rh.values.map(rh => dmRun({ ...s.now.o, steer: 1, rh })), at = q => Math.min(2.95, q.eye.tdecq);
    labPlot(svg, { x: { from: 0, to: 3, name: "TDECQ (dB)" }, y: { from: 2, to: 6.5, name: "Extinction ratio (dB)" }, bands: [{ x: [0, DM_STEER.tdecq], y: [DM_STEER.er, 6.5], k: "ok" }], lines: [{ at: all.map(q => [q.eye.tdecq, q.er]), k: "ref" }],
      dots: [...[...s.tried].map(q => ({ x: at(q), y: q.er, k: "a", r: 3 })), { x: at(s.now), y: s.now.er, k: "ink", r: 6 }] });
  } };
// OMA is the light that gets through times the modulation efficiency, the share of it that the swing moves. Both are in dB here.
const dmFigDoped = { name: "What doping costs and buys", legend: [["a", "light that gets through"], ["b", "modulation efficiency (relOMA)"], ["ok", "both together"]],
  draw(svg, s) {
    const light = q => -twOptLoss(q.o) * q.o.len / 10, share = q => labDb(Math.sin(q.levels.swing)), all = s.met || s.tried.size > 2 ? DM_KNOBS.dope.values.map(dope => dmRun({ ...s.now.o, dope })) : [];
    const kinds = [["a", light], ["b", share], ["ok", q => light(q) + share(q)]];
    labPlot(svg, { x: { from: 0, to: 8.5, name: "Doping (10¹⁷ per cm³)" }, y: { from: -10, to: 0, name: "dB" }, lines: kinds.map(([k, of]) => ({ at: all.map(q => [q.o.dope, of(q)]), k, wide: k === "ok" })),
      dots: kinds.map(([k, of]) => ({ x: s.now.o.dope, y: of(s.now), k, r: 6 })) });
  } };
const DM_DOPE = { net: 1.2, zd: 105 };
const dmFigNet = { name: "OMA − TDECQ, by doping", legend: [["ref", `${DM.z0} Ω electrode`], ["a", `${DM_DOPE.zd} Ω electrode`], ["ink", "now"], ["ok", "goal"]],
  draw(svg, s) {
    const at = q => Math.max(-1.45, Number.isFinite(q.eye.net) ? q.eye.net : -9), by = zd => s.met ? [1, 2, 3, 4, 6, 8].map(dope => dmRun({ ...s.now.o, dope, zd })).map(q => [q.o.dope, at(q)]) : [];
    labPlot(svg, { x: { from: 0, to: 8.5, name: "Doping (10¹⁷ per cm³)" }, y: { from: -1.5, to: 2, name: "dBm" }, marks: [{ y: DM_DOPE.net, k: "ok" }], lines: [{ at: by(DM.z0), k: "ref" }, { at: by(DM_DOPE.zd), k: "a" }],
      dots: [...[...s.tried].map(q => ({ x: q.o.dope, y: at(q), k: q.o.zd > DM.z0 ? "a" : "ref", r: 4 })), { x: s.now.o.dope, y: at(s.now), k: "ink", r: 6 }] });
  } };
const dmFigTried = { name: "Everything tried", legend: [["ref", "tried"], ["ink", "now"], ["ok", "target"]],
  draw(svg, { now: r, tried }) {
    labPlot(svg, { x: { from: -.5, to: 5, name: "TDECQ (dB)" }, y: { from: -5, to: 4, name: "OMA (dBm)" }, lines: [{ at: [[-.5, DM_SPEC.net - .5], [DM_SPEC.tdecq, DM_SPEC.tdecq + DM_SPEC.net], [DM_SPEC.tdecq, 4]], k: "ok", dash: true }],
      dots: [...tried].filter(q => Number.isFinite(q.eye.tdecq)).map(q => ({ x: Math.min(4.9, q.eye.tdecq), y: Math.max(-4.9, q.omaDbm), k: q === r ? "ink" : dmPasses(q) ? "ok" : "ref", r: q === r ? 6 : 4 })) });
  } };
// Each piece's impedance if the voltage is to stay level while the taps add current: it falls as the sum of the widths grows.
const dmIdeal = ({ ws, rt }) => { const all = ws.reduce((s, x) => s + x); let sum = 0; return ws.map(w => rt * all / (sum += w)); };
// A line loaded by the junction alone, at the speed of the light, has less than this impedance.
const dmZmax = o => TW_PN.n_group / TW_C / dmCj(o);
const DM_STEER = { tdecq: 1.25, er: 4.2 };
const dmTdecq = r => Number.isFinite(r.eye.tdecq) ? `${r.eye.tdecq.toFixed(2)} dB` : "none, the eye is closed";

const DM_CHAPTERS = [
  {
    name: "All at the front", start: { ...DM_START, w: 40 }, knobs: ["w"],
    predict: ["Wider transistors pull more current. What happens to the bandwidth?", "It falls, because their gates are heavier", "It rises, because they are stronger"],
    hints: ["Watch the bandwidth while the extinction ratio grows.", "Swing and gate capacitance are both proportional to the width.", "Try 120 µm."],
    takeaway: "One pair of transistors trades swing for speed through its gate capacitance. Sharing a chip with the modulator does not remove that trade.",
    text: `A Mach-Zehnder modulator splits light into two arms and turns their phases in opposite directions. Each arm has an electrode, a transmission line that the voltage travels along beside the light. Usually a separate driver chip feeds it.
      Here the driver is on the same chip: one NFET pulls on each arm. Both gates share one input, and the junctions of the two arms face opposite ways, so the same voltage advances one arm and delays the other.`,
    math: ({ now: r }) => String.raw`<p>The current of the transistor sees the resistors at both ends of the electrode:</p>
      $$\begin{aligned}\frac{V_\text{arm}}{V_\text{gate}}&\approx g_m\,(R_H\parallel R_T)\\&=${amTexU(r.c.m.gm * r.o.w, "S")}\cdot${(1 / (1 / r.o.rh + 1 / DM.end)).toFixed(1)}\ \Omega=${(r.c.m.gm * r.o.w / (1 / r.o.rh + 1 / DM.end)).toFixed(2)}\end{aligned}$$
      <p>But the input has to charge both gates, through its own resistor and the matching one:</p>
      $$f_\text{gate}=\frac{1}{2\pi\,\frac{R}{2}\,2C_g}=${(1e-9 / (2 * Math.PI * DM.end * r.c.m.cgg * r.o.w)).toFixed(0)}\ \text{GHz}$$
      <p>$g_m$ and $C_g$ both grow with the width. The gate-drain capacitance, multiplied by the gain, and the loss of the electrode lower the bandwidth further.</p>`,
    ask: `PAM4 at 53 GBd needs response up to 26.6 GHz, the Nyquist frequency. Reach an extinction ratio of ${DM_ER} dB, then read the bandwidth.`,
    goal(s) { const r = s.now, ok = r.er >= DM_ER; return [ok, ok ? `${labFloor(r.er, 1)} dB, with ${dmGhz(r.bw)} of bandwidth. The pair is strong enough and too slow.` : s.tried.size > 1 ? `${labFloor(r.er, 1)} dB so far, at ${dmGhz(r.bw)}.` : ""]; },
    figs: [dmFigChip, dmFigTrade, dmFigResponse()],
  },
  {
    name: "Down the middle", start: { ...DM_START }, knobs: ["n"],
    predict: ["The same width is spread over many small pairs. What becomes of the gate capacitance?", "It becomes part of a transmission line", "It gets smaller"],
    hints: ["Two or three taps leave a deep loss below 40 GHz. Look at where it moves.", "A gate line with a few heavy taps is a ladder of coils and capacitors. It passes nothing above its cutoff, which rises with the number of taps.", "Try five or six taps."],
    takeaway: "Many small taps turn the gate capacitance into a line and refill the electrode as it loses power. Space them well below half a wavelength, or the gate line stops passing the signal.",
    text: `Cut the pair into smaller ones and spread them along the modulator. A gate line runs down the middle between the arms, and at every tap one small transistor pulls on each electrode. This is a distributed amplifier whose output line is the modulator.
      The total width stays at 200 µm per arm.`,
    math: ({ now: r }) => String.raw`<p>The gates now load a line instead of one node. Per millimetre they add</p>
      $$C'_\text{gates}=\frac{2WC_g}{L}=${amTexU(2 * r.o.w * r.c.m.cgg / r.o.len, "F")}$$
      <p>and the wire's inductance hides them, as in any cable.</p>
      <p>But lumps on a line make a ladder, and a ladder has a cutoff. With taps $L/n=${(r.o.len / r.o.n).toFixed(2)}$ mm apart and a gate wave of index $n_\text{gate}$ it lies near</p>
      $$f_c\approx\frac{c}{\pi\,n_\text{gate}\,L/n}=${(TW_C / (Math.PI * r.c.gline.index * r.o.len * 1e-3 / r.o.n) / 1e9).toFixed(0)}\ \text{GHz}$$
      <p>Above it the late taps get no signal. More and smaller taps push it out of the band.</p>`,
    ask: "The response falls too far. Keep it within 10 dB of low frequency all the way to 40 GHz.",
    goal(s) {
      const r = s.now, ok = r.worst >= -10;
      return [ok, ok ? `${dmSay(r.worst)} at worst with ${r.o.n} taps. At Nyquist the light sees ${(r.db[DM_AT] - dmRun({ ...r.o, n: 1 }).db[DM_AT]).toFixed(1)} dB more than with one pair, from the same transistors. In the last plot, the voltage used to fade along the way. Now every tap refills it. But the low frequencies stand out, and the 3 dB bandwidth is only ${dmGhz(r.bw)}. Hold that thought.`
        : r.o.n > 1 ? `${dmSay(r.worst)} at worst. The taps are ${(r.o.len / r.o.n).toFixed(2)} mm apart.` : ""];
    },
    figs: [dmFigChip, dmFigResponse({ n: 1 }, "all at the front"), dmFigTaps, { ...dmFigAlong({ n: 1 }, "all at the front"), wide: true }],
  },
  {
    name: "Keep pace with light", start: { ...DM_START, n: 8, zg: 40 }, knobs: ["zg"],
    predict: ["The gate wave runs ahead of the light. What happens to the late taps?", "They push too early and add less", "Nothing, they only add noise"],
    hints: ["The steps should all point the same way.", "The index of a line is c√(L′C′). A narrower gate wire has a higher impedance and more inductance.", "Try 90 Ω."],
    takeaway: "Gate wave, electrode and light need one speed. The transistors' own capacitance supplies most of the slowing.",
    text: `Three waves now travel side by side: the drive on the gate line, the voltage on the electrodes, and the light. The light has a group index of 4: it travels at a quarter of c. The junctions already slow the electrodes to about that. The gate line is still too fast. A narrower wire has
      more inductance, which slows it.`,
    math: ({ now: r }) => String.raw`<p>The bare wire of impedance $Z$ and index 2.2, plus the gates:</p>
      $$n_\text{gate}=c\sqrt{L'\left(C'+C'_\text{gates}\right)}=${r.c.gline.index.toFixed(2)}$$
      $$Z_g=\sqrt{\frac{L'}{C'+C'_\text{gates}}}=${r.c.gline.z.toFixed(0)}\ \Omega$$
      <p>The gates bring ${(100 / (1 + DM.ng / r.o.zg / TW_C / (2 * r.o.w * r.c.m.cgg / r.o.len * 1e3))).toFixed(0)}% of that capacitance. The tap at position $z$ is out of step with the light, from the speed difference alone, by</p>
      $$\theta=\frac{2\pi f}{c}\,(4-n_\text{gate})\,z=${(360 * DM_NYQ / TW_C * (4 - r.c.gline.index) * r.o.len * (r.o.n - 1) / r.o.n * 1e-3).toFixed(0)}^\circ$$
      <p>for the last tap at Nyquist. The electrode has an index of ${r.c.dline.index.toFixed(2)}.</p>`,
    ask: "Bring the gate line's index within 0.15 of the light's.",
    goal(s) {
      const r = s.now, off = r.c.gline.index - 4, ok = Math.abs(off) < .15;
      return [ok, ok ? `An index of ${r.c.gline.index.toFixed(2)}. The steps line up, and the light sees ${(r.db[DM_AT] - dmRun(DM_CHAPTERS[2].start).db[DM_AT]).toFixed(1)} dB more at Nyquist than at the start. A distributed amplifier on its own needs coils for this. Here the length of the modulator provides the inductance.`
        : s.tried.size > 1 ? `${r.c.gline.index.toFixed(2)}, too ${off < 0 ? "fast" : "slow"}.` : ""];
    },
    figs: [dmFigChip, dmFigArrows, { ...dmFigResponse({ zg: 40 }, "40 Ω gate line"), wide: true }],
  },
  {
    name: "Half runs backward", start: { ...DM_START, n: 8, zg: 90 }, knobs: ["rh"],
    predict: ["Where does the current of a tap in the middle of the electrode go?", "Half toward the head, half toward the tail", "All of it follows the light"],
    hints: ["Compare the two curves of the last plot. Which one does the resistor move?", "A resistor below the line's impedance reflects a wave upside down.", "Try 15 Ω."],
    takeaway: "Continuous taps lose the backward half of their current at high frequency. A low resistor at the head removes the same share at low frequency. That equalizes the driver without spending power.",
    text: `So why do the low frequencies stand out? A tap sits in the middle of a line, so its current splits: half runs with the light, half runs back toward the head. Look at the step: a quick rise, and then a slow climb that lasts for several symbols. That climb closes the eye.`,
    math: ({ now: r }) => {
      const g = (r.o.rh - r.c.dline.z) / (r.o.rh + r.c.dline.z);
      return String.raw`<p>At low frequency the electrode is just a wire, and all of the current $I$ counts:</p>
      $$V_\text{low}=I\,(R_H\parallel R_T)$$
      <p>At high frequency the light only keeps pace with the forward half. It builds up from 0 at the head to $\tfrac{Z}{2}I$ at the tail, so on average the light sees</p>
      $$V_\text{high}=\frac{Z}{4}\,I$$
      <p>and with $R_H=R_T=Z$ that is 6 dB less. The two are equal when</p>
      $$R_H\parallel R_T=\frac Z4\ \Rightarrow\ R_H=\frac Z3=${(r.c.dline.z / 3).toFixed(0)}\ \Omega$$
      <p>In terms of waves: the backward half reaches the head and returns with</p>
      $$\Gamma=\frac{R_H-Z}{R_H+Z}=${g.toFixed(2)}$$
      <p>${g < -.1 ? "upside down. This echo cancels the slow climb." : "so nothing cancels the slow climb."}</p>`;
    },
    ask: `First answer: what is the slow climb? Then bring the response at Nyquist within 3 dB of low frequency, and keep ${DM_ER} dB of extinction ratio.`,
    answers: [
      ["The gates charging", () => "They are part of a line now, and a line delays an edge without slowing it that much."],
      ["The waves that run backward against the light", () => "Yes. The light meets them one after another, for as long as they need to leave the electrode.", true],
      ["The loss of the electrode", () => "Loss rounds the edge. It does not leave half of the step for later."],
    ],
    goal(s) {
      const r = s.now, flat = r.nyq >= -3, ok = s.answered && flat && r.er >= DM_ER, ref = dmRun({ ...r.o, rh: 45 });
      return [ok, ok ? `${dmSay(r.nyq)} at Nyquist, and the bandwidth went from ${dmGhz(ref.bw)} to ${dmGhz(r.bw)}. In absolute terms Nyquist moved by only ${dmSay(r.db[DM_AT] - ref.db[DM_AT])}: the resistor took swing from the low frequencies and left the high ones alone. That is what an equalizer does. It even lowers the supply, from ${ref.vdd.toFixed(2)} to ${r.vdd.toFixed(2)} V, because the bias current flows through it.`
        : !s.answered ? "" : !flat ? `${dmSay(r.nyq)} at Nyquist.` : `Flat, but the extinction ratio is down to ${labFloor(r.er, 1)} dB. A little more resistance.`];
    },
    figs: [dmFigChip, dmFigEdge, dmFigResponse({ rh: 45 }, "45 Ω"), dmFigByRh],
  },
  {
    name: "Where the width goes", start: { ...DM_START, n: 8, zg: 90, rh: 15 }, knobs: ["taper"],
    predict: ["Which tap can push the light along the whole modulator?", "The first one", "The last one"],
    hints: ["A tap's forward wave rides with the light over the rest of the modulator, and only there.", "At high frequency a tap counts by the share of the modulator still ahead, 1 − z/L. At low frequency all count the same.", "Try 50%."],
    takeaway: "Tap widths are weights. Moving width to the head lifts the high frequencies and leaves the low ones alone, for the same current.",
    text: `So far all taps were equal. But the first tap launches a wave that accompanies the light over the whole modulator, and the last tap has almost nothing left to push. Move width from one end to the other, with the same total and the same current. Now the light also passes a receiver and a 5-tap equalizer (FFE).
      TDECQ says how much noise margin the eye has lost, in dB. Less is better.`,
    math: ({ now: r }) => {
      const share = .5 + r.o.taper / 6;
      return String.raw`<p>Let $i(z)$ be the current per length. Low and high frequencies weigh it differently:</p>
      $$V_\text{low}=(R_H\parallel R_T)\int_0^L i\,dz$$
      $$V_\text{high}=\frac Z2\int_0^L i\left(1-\frac zL\right)dz$$
      <p>With a linear taper $t=${labSign(r.o.taper, 2).replace("−", "-")}$, from $(1+t)$ at the head to $(1-t)$ at the tail,</p>
      $$V_\text{high}=\frac Z2\,I\left(\frac12+\frac t6\right)=${share.toFixed(2)}\,\frac Z2\,I$$
      <p>Against equal taps, without losses, that is</p>
      $$20\log_{10}\left(1+\frac t3\right)=${dmDb(1 + r.o.taper / 3).toFixed(1)}\ \text{dB}$$
      <p>and $V_\text{low}$ does not change. Taken to the extreme, all width at the head, this is chapter 1 again, with its heavy gate.</p>`;
    },
    ask: "Bring TDECQ to 1 dB or less.",
    goal(s) {
      const r = s.now, ok = r.eye.tdecq <= 1, even = dmRun({ ...r.o, taper: 0 });
      return [ok, ok ? `${dmTdecq(r)}, against ${dmTdecq(even)} with equal taps. The extinction ratio is the same ${labFloor(r.er, 1)} dB and so is the power. Light at Nyquist sees ${(r.db[DM_AT] - even.db[DM_AT]).toFixed(1)} dB more.` : s.tried.size > 1 ? `TDECQ: ${dmTdecq(r)}.` : ""];
    },
    figs: [dmFigChip, dmFigTaper, { ...twFigEye(), name: "Eye before the FFE" }, { ...dmFigAlong({ taper: 0 }, "equal taps"), wide: true }],
  },
  {
    name: "Taper the line too", start: { ...DM_START, n: 8, zg: 90, rh: 15, taper: .75 }, knobs: ["steer", "rh"],
    predict: ["A tap sits between a high-impedance and a low-impedance piece of line. Where does most of its current go?", "Into the low impedance", "Into the high impedance"],
    hints: ["The head resistor removes low-frequency swing. Look for a way to need less of that.", "A tap's current divides between the two sides as between two resistors: the lower one takes more.", "Try 3× and 25 Ω."],
    takeaway: "An electrode that widens toward the tail sends more of each tap's current along with the light, so the head resistor has less to cancel. The junction's capacitance limits how far you can taper.",
    text: `The head resistor cancels the backward half by giving up swing. It is better not to send it backward at all. Make the electrode narrow at the head and wide at the tail, so that its impedance falls along the way. Each tap then sees a lower impedance ahead than behind. This is the classic tapered drain line of
      distributed amplifiers.`,
    math: ({ now: { o, c } }) => String.raw`<p>With impedance $Z_{k-1}$ behind a tap and $Z_k$ ahead, the share of its current that goes forward is</p>
      $$\frac{Z_{k-1}}{Z_{k-1}+Z_k}=${(c.local[3] / (c.local[3] + c.local[4])).toFixed(2)}$$
      <p>in the middle. The step also reflects part of the wave from earlier taps, upside down. That cancels what the tap sends backward, completely if</p>
      $$Z_k=R_T\,\frac{I}{i_1+\dots+i_k}$$
      <p>Then no resistor is needed at the head, and all of the current counts at every frequency, $V=I\,R_T$. This is the dashed line in the plot. The junctions keep the real electrode below it at the head. Their capacitance is always there, so a line at the speed of the light stays under</p>
      $$Z<\frac{n}{c\,C_j'}=${dmZmax(o).toFixed(0)}\ \Omega$$`,
    ask: `Reach ${DM_STEER.er} dB of extinction ratio with a TDECQ of ${DM_STEER.tdecq} dB or less. The head resistor alone can't do both.`,
    goal(s) {
      const r = s.now, ok = r.er >= DM_STEER.er && r.eye.tdecq <= DM_STEER.tdecq, flat = dmRun({ ...r.o, steer: 1 });
      return [ok, ok ? `${labFloor(r.er, 1)} dB and ${dmTdecq(r)}. A constant electrode with the same ${r.o.rh} Ω has a TDECQ of ${dmTdecq(flat)}. This one falls from ${r.c.local[0].toFixed(0)} to ${r.c.local.at(-1).toFixed(0)} Ω. The drains peak lower too, at ${r.eye.peak.toFixed(2)} V instead of ${flat.eye.peak.toFixed(2)}.`
        : s.tried.size < 2 ? "" : r.er < DM_STEER.er ? `${labFloor(r.er, 1)} dB of extinction ratio, with a TDECQ of ${dmTdecq(r)}. A higher head resistor brings swing back.` : `Enough swing, but a TDECQ of ${dmTdecq(r)}. ${r.o.steer < 4 ? "Taper the electrode more." : "Lower the head resistor."}`];
    },
    figs: [dmFigChip, dmFigSteps, dmFigSteer, dmFigResponse({ steer: 1 }, "constant electrode")],
  },
  {
    name: "Effect of doping", start: { ...DM_START, n: 8, w: 240, zg: 90, rh: 20, taper: .5, steer: 3 }, knobs: ["dope", "zd"],
    predict: ["You halve the doping of the junctions. What gets better?", "The light's loss and the capacitance", "The phase shift per volt"],
    hints: ["Move the doping first. One curve of the second plot rises while the other falls.", "A lighter junction loads the electrode less, so the electrode can have a higher impedance. The same current then makes more volts.", "Try 3 × 10¹⁷ and 105 Ω."],
    takeaway: "Lighter doping trades phase shift per volt for light and for capacitance. On its own it gains little. It adds to the gain of a higher electrode impedance, which turns the missing capacitance into volts.",
    text: `So far the junctions were given: 4 × 10¹⁷ dopants per cm³ on each side. Now choose the doping. With fewer dopants the depleted region is wider. That lowers the capacitance, but the same volts also move fewer carriers, so the light's phase turns less. In return, fewer carriers absorb light.
      The second slider sets the impedance of the electrodes before the junctions load them. Their taper stays 3×.`,
    math: ({ now: { o, c } }) => String.raw`<p>The depleted region gets wider as $1/\sqrt N$. For $N=${o.dope}\times10^{17}$ per cm³:</p>
      $$\begin{array}{l|l|r}C_j'&\propto\sqrt N&${(dmCj(o) * 1e12).toFixed(0)}\ \text{fF/mm}\\V_\pi&\propto1/\sqrt N&${dmVpi(o).toFixed(1)}\ \text{V}\\\text{loss}&${TW_MORE.loss_db}+${TW_MORE.absorb}N&${twOptLoss(o).toFixed(1)}\ \text{dB/cm}\\R_j&\propto1/N&${(twSeries(o) * 1e3).toFixed(1)}\ \Omega\,\text{mm}\end{array}$$
      <p>From the last chapter, an electrode that keeps pace with the light has at most</p>
      $$Z<\frac{n}{c\,C_j'}=${dmZmax(o).toFixed(0)}\ \Omega\ \propto\ \frac1{\sqrt N}$$
      <p>A higher impedance is possible, but makes the electrode slower than the light. The volts follow $Z$, and the phase per volt follows $\sqrt N$. Their product does not depend on $N$: the higher impedance could return all of the lost phase, and the saved light would be free.</p>
      <p>The transistors spoil that. Their drains add ${(c.taps * 1e12).toFixed(0)} fF/mm, which no doping removes. The loaded electrode has ${c.dline.z.toFixed(0)} Ω and an index of ${c.dline.index.toFixed(2)}.</p>`,
    ask: `Bring OMA − TDECQ to ${DM_DOPE.net} dBm, and keep ${DM_ER} dB of extinction ratio. Start with the doping alone.`,
    goal(s) {
      const r = s.now, ok = r.eye.net >= DM_DOPE.net && r.er >= DM_ER, old = dmRun({ ...r.o, dope: 4, zd: DM.z0 }), alone = dmRun({ ...r.o, zd: DM.z0 }), line = dmRun({ ...r.o, dope: 4 }), net = q => Number.isFinite(q.eye.net) ? `${labSign(q.eye.net, 2)} dBm` : "a closed eye";
      return [ok, ok ? `${net(r)}, against ${net(old)} before. The doping alone would give ${net(alone)}, and the electrode alone ${net(line)}. The electrode now has ${r.c.dline.z.toFixed(0)} Ω with its load, instead of ${old.c.dline.z.toFixed(0)}. The extinction ratio is ${labFloor(r.er, 1)} dB, from ${labFloor(old.er, 1)}. The price is drains that peak at ${r.eye.peak.toFixed(2)} V instead of ${old.eye.peak.toFixed(2)}${r.eye.peak > DM.most ? `. That is above their limit of ${DM.most} V, which the next chapter enforces` : ""}.`
        : s.tried.size < 2 ? "" : r.er < DM_ER ? `${net(r)}, with only ${labFloor(r.er, 1)} dB of extinction ratio. The volts turn the phase too little.${r.o.zd < DM_DOPE.zd ? " A higher electrode impedance makes more of them." : " Add doping."}`
          : `${net(r)}. ${r.o.dope >= 4 ? "The light loses " + (twOptLoss(r.o) * r.o.len / 10).toFixed(1) + " dB on its way. Lighter doping saves some of it." : r.o.zd < DM_DOPE.zd ? "The lighter junction leaves room for a higher electrode impedance." : "Close. Move the doping by one step."}`];
    },
    figs: [dmFigChip, dmFigDoped, dmFigNet, dmFigResponse({ dope: 4, zd: DM.z0 }, "4 × 10¹⁷ and 75 Ω"), { ...twFigEye(), name: "Eye after the transmitter" }],
  },
  {
    name: "Your transmitter", start: { ...DM_START, n: 5, w: 160, len: 2, zg: 70, rh: 25 }, knobs: ["n", "w", "taper", "len", "zg", "steer", "zd", "rh", "dope"],
    predict: ["You shorten the modulator. What happens to the gate line?", "It slows down, because the gates sit closer together", "It keeps its speed"],
    hints: ["Start with the lessons: gate line in step, low head resistor, width toward the head, electrode wider toward the tail, doping lighter.", "OMA grows with width and length. TDECQ pays for both. Watch the gate line's index when either changes.", "Try 8 taps, 240 µm, 50% to the head, 3 mm, 90 Ω, an electrode of 105 Ω with a taper of 3×, 20 Ω at its head, and 3 × 10¹⁷."],
    takeaway: "Driver and modulator are one structure. Length sets the junction, the gate line's speed and the spacing of the taps all at once.",
    text: "Everything is yours. Each choice touches both halves: a longer modulator needs less voltage, but it also spreads the gates out and speeds up their line. More width adds swing, and slows the gate line down. Less doping saves light, and asks the electrodes for more volts.",
    math: ({ now: r }) => String.raw`<p>Your transmitter:</p>
      $$\begin{array}{l|r}\text{gate line}&${r.c.gline.z.toFixed(0)}\ \Omega,\ n=${r.c.gline.index.toFixed(2)}\\\text{electrode}&${r.o.steer > 1 ? `${r.c.local[0].toFixed(0)}\\text{ to }${r.c.local.at(-1).toFixed(0)}` : r.c.local[0].toFixed(0)}\ \Omega\\\text{light}&n=${TW_PN.n_group.toFixed(2)}\\V_\pi&${dmVpi(r.o).toFixed(1)}\ \text{V}\\\text{current per arm}&${(r.amps * 1e3).toFixed(0)}\ \text{mA}\\\text{supply}&${r.vdd.toFixed(2)}\ \text{V}\\\text{energy per bit}&${(r.watts / 106.25e9 * 1e12).toFixed(2)}\ \text{pJ}\end{array}$$
      <p>The supply feeds the transistors through the resistors at both ends of each electrode, so</p>
      $$V_{DD}=${DM.vds}\ \text{V}+I\,(R_H\parallel R_T)$$
      <p>The drain voltage must stay below ${DM.most} V. ${r.eye.at < r.o.n ? `Here it peaks at tap ${r.eye.at + 1} of ${r.o.n}` : "Here it peaks at the far end of the electrode"}, at ${r.eye.peak.toFixed(2)} V.</p>`,
    ask: "Meet all five targets.",
    spec: ({ now: r }) => [
      [r.eye.net >= DM_SPEC.net, `OMA − TDECQ of ${DM_SPEC.net} dBm or more`, Number.isFinite(r.eye.net) ? labSign(Math.floor(r.eye.net * 100 + 1e-9) / 100, 2) : "none"],
      [r.eye.tdecq <= DM_SPEC.tdecq, `TDECQ of ${DM_SPEC.tdecq} dB or less`, Number.isFinite(r.eye.tdecq) ? (Math.ceil(r.eye.tdecq * 100 - 1e-9) / 100).toFixed(2) : "none"],
      [r.er >= DM_ER, `Extinction ratio of ${DM_ER} dB or more`, labFloor(r.er, 2)],
      [r.watts <= DM_SPEC.watts, `${DM_SPEC.watts * 1e3} mW or less`, `${Math.ceil(r.watts * 1e3 - 1e-9)} mW`],
      [r.eye.peak <= DM.most, `Drain voltage of ${DM.most} V or less`, `${(Math.ceil(r.eye.peak * 100 - 1e-9) / 100).toFixed(2)} V`],
    ],
    goal({ now: r }) {
      const ok = dmPasses(r), off = r.c.gline.index - 4;
      return [ok, ok ? `Done: ${r.o.n} taps and ${2 * r.o.w} µm of transistor drive ${r.o.len} mm of modulator for ${dmMw(r.watts)}, or ${(r.watts / 106.25e9 * 1e12).toFixed(1)} pJ per bit. The same transistors at the front would have a TDECQ of ${dmTdecq(dmRun({ ...r.o, n: 1 }))}. Open it in the editor to solve every transistor.`
        : r.eye.peak > DM.most ? "The drains swing too far. Use less width, or a lower electrode impedance." : r.watts > DM_SPEC.watts ? "Too much power. Current follows the width, and the supply follows the head resistor."
          : r.er < DM_ER ? `Too little swing. ${r.o.len < DM_KNOBS.len.values.at(-1) ? "A longer modulator turns the phase further with the same volts." : "Add doping or width, or some resistance at the head."}` : r.eye.tdecq > DM_SPEC.tdecq ? r.o.n < 5 ? "The gate line cuts off too early. Use more taps." : Math.abs(off) > .3 ? `The gate line has an index of ${r.c.gline.index.toFixed(2)}. Bring it back to the light's 4.` : "The eye is too slow. Flatten the response with the head resistor and the taper."
            : "Clean, but too little light moves. Try a lighter doping with a higher electrode impedance, or add width."];
    },
    figs: [dmFigChip, dmFigResponse(), dmFigTried, { ...twFigEye(), name: "Eye before the FFE" }, twFigEye(true)],
  },
];

function dmStats(s) {
  const r = s.now;
  return [["Bandwidth", dmGhz(r.bw), "of what the light sees"], ["At Nyquist", dmSay(r.nyq), `against low frequency; ${dmSay(r.db[DM_AT])} in absolute terms`], ["Extinction ratio", `${labFloor(r.er, 1)} dB`, `OMA ${labSign(r.omaDbm, 1)} dBm`],
    s.chapter < 4 ? ["Power", dmMw(r.watts), `${(r.amps * 1e3).toFixed(0)} mA per arm from ${r.vdd.toFixed(2)} V`] : ["TDECQ", Number.isFinite(r.eye.tdecq) ? `${r.eye.tdecq.toFixed(2)} dB` : "none", `OMA − TDECQ ${Number.isFinite(r.eye.net) ? labSign(r.eye.net, 2) + " dBm" : "none"}`]];
}

// ---------------- the design as a schematic ----------------
// Example 65 is DM_BEST in this form.
const DM_BEST = { ...DM_START, n: 8, w: 240, taper: .5, zg: 90, steer: 3, rh: 20, dope: 3, zd: 105 };
const dmDesign = r => {
  const { o, c } = r;
  return { n: o.n, peak: r.eye.at, len: o.len, rh: o.rh, bias: o.bias, laser: o.laser, S: c.S, ws: c.ws, steps: c.steps, rt: c.rt, gate: c.gate, vdd: r.vdd, vpil: TW_PN.vpil_vcm / dmDense(o), cj0: TW_PN.cj0_ff_um * dmDense(o), loss: twDoped(o), rs: twSeries(o) * 1e3, shifts: r.levels.drive.slice(1, 3).map((v, k) => v / 2 + .5 - (k + 1) / 3) };
};
function dmBuild(sch, d, analysis) {
  const t = fetSheet(), pitch = 360, x0 = 420, X = k => x0 + k * pitch, sig = x => +x.toPrecision(6), mid = 400;
  t.add("VIN", "prbs", 60, mid + 20, { mode: "pam4", sequence: "prbs", order: 7, v0: DM.vgs - DM.emf / 2, v1: DM.vgs + DM.emf / 2, tr: DM.tr, level1_shift: sig(d.shifts[0]), level2_shift: sig(d.shifts[1]) }).gnd("VIN,p2", 60, mid + 110).add("RS", "resistor", 160, mid, { R: DM.end }).wire("VIN,p1", "RS,p1");
  t.add("VG", "vdc", X(d.n) + 60, mid + 40, { V: DM.vgs }).gnd("VG,p2", X(d.n) + 60, mid + 130).add("RG", "resistor", X(d.n) - 60, mid, { R: DM.end });
  t.add("VDD", "vdc", 60, 60, { V: sig(d.vdd) }).gnd("VDD,p2", 60, 150);
  t.add("VA", "vdc", 60, 200, { V: sig(DM.vds + d.bias) }).gnd("VA,p2", 60, 290).add("VB", "vdc", 60, 700, { V: sig(DM.vds - d.bias) }).gnd("VB,p2", 60, 790);
  const arms = { A: { y: 160, s: -1 }, B: { y: 640, s: 1 } };
  for (const a of "AB") t.add("RH" + a, "resistor", 240, arms[a].y - 40, { R: d.rh }).add("RT" + a, "resistor", X(d.n) - 40, arms[a].y - 40, { R: d.rt }).wire("VDD,p1", `RH${a},p1`).wire("VDD,p1", `RT${a},p2`);
  let gate = "RS,p2", ends = {};
  for (let k = 0; k < d.n; k++) {
    for (const a of "AB") {
      const id = a + (k + 1), y = arms[a].y;
      t.add("PN" + id, "pn_phase_shifter_tw", X(k), y, { length_m: sig(d.len * 1e-3 / d.n), vpil_vcm: sig(d.vpil), vref: TW_PN.vref, vbi: TW_PN.vbi, loss_dB_cm: d.loss, dloss_dB_cm: TW_PN.dloss_dB_cm, cj0_ff_um: sig(d.cj0), rs_ohm_mm: d.rs, rleak: 1e9, z0_ohm: sig(d.steps[k]), n_rf: DM.nrf, rf_loss_dB_cm: TW_PN.rf_loss_dB_cm, polarity: arms[a].s, n_sections: d.S, neff: 2.4, n_group: TW_PN.n_group, center_wavelength_nm: 1310, wavelength_nm: 1310, transit: "delayed" });
      const drain = `PN${id},e_in`;
      t.wire(`V${a},p1`, `PN${id},ref`).wire(k ? `PN${a}${k},e_out` : `RH${a},p2`, drain);
      if (k) t.wire(`PN${a}${k},p2`, `PN${id},p1`);
      t.add("M" + id, "sky130_nfet", X(k), a === "A" ? 270 : 500, fetNfet(d.ws[k])).add("R" + id, "resistor", X(k) - 70, a === "A" ? 320 : 550, { R: sig(DM.finger / (d.ws[k] / 5)) });
      t.wire(`R${id},p2`, `M${id},g`).wire(`M${id},d`, drain).gnd(`M${id},s`, X(k) + 20, a === "A" ? 350 : 580).wire(`M${id},b`, `M${id},s`).wire(gate, `R${id},p1`);
      ends[a] = `PN${id}`;
    }
    if (k === d.n - 1) { t.wire(gate, "RG,p1").wire("RG,p2", "VG,p1"); break; }
    for (let j = 0; j <= d.S; j++) {
      const id = `${k + 1}_${j + 1}`, half = j && j < d.S ? 1 : .5;
      t.add("LG" + id, "inductor", X(k) + 20 + j * 120, mid, { L: sig(d.gate.l * half) }).add("RG" + id, "resistor", X(k) + 80 + j * 120, mid, { R: sig(d.gate.r * half) }).wire(gate, `LG${id},p1`).wire(`LG${id},p2`, `RG${id},p1`);
      gate = `RG${id},p2`;
      if (j < d.S) t.add("CG" + id, "capacitor", X(k) + 120 + j * 120, mid + 20, { C: sig(d.gate.c) }).wire(gate, `CG${id},p1`).gnd(`CG${id},p2`, X(k) + 120 + j * 120, mid + 70);
    }
  }
  for (const a of "AB") t.wire(ends[a] + ",e_out", `RT${a},p1`);
  const e = X(d.n) + 200;
  t.add("LAS", "cw_laser", -160, 400, { power: d.laser * 1e-3, wavelength_nm: 1310 }).gnd("LAS,p2", -140, 460).add("DC1", "dir_coupler", -40, 400, { coupling: .5 }).add("OT1", "opt_term", -100, 480).wire("LAS,p1", "DC1,p1").wire("DC1,p2", "OT1,p1");
  t.add("WGA", "waveguide", e, 180, { length_m: 2e-5, loss_dB_cm: 2, neff: 2.4, n_group: 4, center_wavelength_nm: 1310, wavelength_nm: 1310 }).add("WGB", "waveguide", e, 660, { length_m: 2e-5 + 1310e-9 / 2.4 / 4, loss_dB_cm: 2, neff: 2.4, n_group: 4, center_wavelength_nm: 1310, wavelength_nm: 1310 });
  t.wire("DC1,p3", "PNA1,p1").wire("DC1,p4", "PNB1,p1").wire(ends.A + ",p2", "WGA,p1").wire(ends.B + ",p2", "WGB,p1");
  t.add("DC2", "dir_coupler", e + 140, 400, { coupling: .5 }).wire("WGA,p2", "DC2,p1").wire("WGB,p2", "DC2,p2").add("OT2", "opt_term", e + 260, 340).wire("DC2,p3", "OT2,p1").add("ATT", "opt_atten", e + 260, 440, { atten_db: TW_MORE.fixed_db }).wire("DC2,p4", "ATT,p1").add("TP", "opt_term", e + 380, 440).wire("ATT,p2", "TP,p1");
  t.probe("ptx", "ATT,p2").probe("v_head", "PNA1,e_in").probe("v_tail", ends.A + ",e_out").probe("emf", "VIN,p1");
  if (d.peak < d.n) t.probe("v_peak", `PNA${d.peak + 1},e_in`);
  t.into(sch, analysis, { mode: "transient", t_stop: 254 * DM_UI, points: 254 * 40, dtmax: DM_UI / 32 });
  sch.globals = { baud: 1 / DM_UI };
}

function initDmLab(openInEditor) {
  let stage = null;
  return async () => {
    await fetLoad();
    stage ||= labBoard({
      id: "dm-lab", title: "A driver inside the modulator", chapters: DM_CHAPTERS, knobs: DM_KNOBS, stats: dmStats, run: dmRun,
      assumptions: ({ now: r }) => `SKY130 TT, 27 °C · ${DM.vgs} V gate and drain bias · ${DM.emf} V swing from a ${DM.end} Ω source · ${r.o.len} mm silicon modulator, ${r.o.bias} V reverse bias · 53.125 GBd PAM4 · Linear transistors`,
      about: `This is example 65. SKY130 has no photonics, and photonics platforms with transistors have faster ones: the lab joins SKY130 nfet_01v8 at 0.15 µm to the silicon phase shifter of “Co-designing a traveling-wave modulator” as if one process made both. The transistors come from tables of the PDK's BSIM4 model at ${DM.vgs} V on gate and drain,
        where their current is close to linear, and are treated as linear. The junction is that lab's at 4 × 10¹⁷ dopants per cm³. Its capacitance and phase shift per volt follow the square root of the doping and its series resistance the inverse. Its loss is ${TW_MORE.loss_db} dB/cm plus ${TW_MORE.absorb} dB/cm for every 10¹⁷. The built-in voltage and the loss that the bias removes stay the same. The electrodes are ${DM.z0} Ω lines before the junctions load them, unless a chapter lets you change that. A tapered one changes in steps from tap to tap, with the same bare index and loss at every width. The resistor at the tail matches the line there. All lines lose ${TW_PN.rf_loss_dB_cm} dB/cm in the metal. Gate fingers of 5 µm have ${DM.finger} Ω, contacted at both ends. The driver stage before the gate line is an ideal source of
        ${DM.emf} V behind ${DM.end} Ω, whose levels are set for evenly spaced light, and its power is not counted. The interferometer sits at quadrature, with ${DM_START.laser} mW of laser light and ${TW_MORE.fixed_db} dB of fixed loss. TDECQ uses a 5-tap FFE. Not included: wiring from the taps to the electrodes, coupling between the
        lines, noise, self-heating, process spread and the bias drop along the metal. That drop lowers the drains, so in example 65 they really peak 0.1 V below what the lab says.`,
      edit: ({ now }) => openInEditor(dmDesign(now)),
    });
    stage.open();
  };
}
