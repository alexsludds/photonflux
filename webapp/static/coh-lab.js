// "Two lasers and a thousand kilometers": a full-screen lab on carrier recovery and
// equalization-enhanced phase noise (EEPN) in a coherent 16-QAM link.
//
// Every number comes from a link simulated here: root-raised-cosine symbols, a random
// phase walk on each laser, the fiber's dispersion, noise, the filter that undoes the
// dispersion, and a blind phase search. The formulas are drawn beside it.
// tests/coh-lab.test.cjs compares the two, and tests/test_coh_lab.py runs the same light
// through the webapp's own receiver. Needs lab-stage.js, lab-kit.js and eq-lab.js.

const CO_C = 299792458, CO_LAMBDA = 1550e-9, CO_D = 17e-6;               // m, s/m^2
const CO_N = 16384, CO_ROLL = .1, CO_TURNS = 32, CO_PILOT = 32, CO_FEC = 2e-2;
const CO_POWER = 10;                                                     // of the points at +-1 and +-3
// Laser walks in steps of one, and the noise. Fixed, so that settings are compared on equal luck.
const coLuck = { data: labRandom(3), tx: labNormals(2 * CO_N, 11), lo: labNormals(2 * CO_N, 12), i: labNormals(2 * CO_N, 13), q: labNormals(2 * CO_N, 14) };
const coSent = [0, 1].map(() => Float64Array.from({ length: CO_N }, () => (2 * Math.floor(4 * coLuck.data()) - 3) / Math.sqrt(CO_POWER)));

const coBeta = km => -CO_D * CO_LAMBDA ** 2 / (2 * Math.PI * CO_C) * km * 1e3;      // beta2 times length [s^2]
// Symbols over which dispersion spreads one symbol.
const coSpread = (km, baud) => CO_D * km * 1e3 * CO_LAMBDA ** 2 / CO_C * baud ** 2;
// Variance that a local oscillator of width `lo` [Hz] gains in the dispersion filter.
const coEepn = (km, baud, lo) => Math.PI * CO_LAMBDA ** 2 * CO_D * km * 1e3 * lo * baud / (2 * CO_C);
// Root-raised-cosine response at `f` in units of the symbol rate.
function coPulse(f) {
  const a = Math.abs(f), lo = (1 - CO_ROLL) / 2, hi = (1 + CO_ROLL) / 2;
  return a <= lo ? 1 : a >= hi ? 0 : Math.cos(Math.PI / 2 * (a - lo) / CO_ROLL);
}
const coFreq = k => (k < CO_N ? k : k - 2 * CO_N) / CO_N;                // of bin k at two samples per symbol
function coTurn(re, im, phase, sign) {
  for (let k = 0; k < re.length; k++) {
    const c = Math.cos(phase[k]), s = sign * Math.sin(phase[k]), x = re[k];
    re[k] = x * c - im[k] * s;
    im[k] = x * s + im[k] * c;
  }
}
// Multiply a spectrum by the pulse shape and by exp(j sign beta w^2 / 2).
function coFilter(re, im, beta, baud, pulse) {
  for (let k = 0; k < re.length; k++) {
    const f = coFreq(k), g = pulse ? coPulse(f) : 1, a = beta / 2 * (2 * Math.PI * f * baud) ** 2, c = g * Math.cos(a), s = g * Math.sin(a), x = re[k];
    re[k] = x * c - im[k] * s;
    im[k] = x * s + im[k] * c;
  }
}
const coSentSpectrum = (() => {          // the symbols, repeated in frequency, times the pulse
  const re = new Float64Array(2 * CO_N), im = new Float64Array(2 * CO_N);
  for (let k = 0; k < CO_N; k++) { re[2 * k] = 2 * coSent[0][k]; im[2 * k] = 2 * coSent[1][k]; }
  labFft(re, im);
  coFilter(re, im, 0, 1, true);
  return [re, im];
})();
const coWalk = (steps, width, baud) => {
  const out = new Float64Array(steps.length), size = Math.sqrt(Math.PI * width / baud);     // two samples per symbol
  for (let k = 1; k < out.length; k++) out[k] = out[k - 1] + size * steps[k];
  return out;
};

// The link up to one complex sample per symbol. `phase` is what the lasers alone would do.
const coLight = labMemo(({ baud, km, tx, lo, snr, edc, offset }) => {
  const re = coSentSpectrum[0].slice(), im = coSentSpectrum[1].slice(), beta = coBeta(km), a = coWalk(coLuck.tx, tx, baud), b = coWalk(coLuck.lo, lo, baud);
  for (let k = 0; k < b.length; k++) b[k] -= Math.PI * offset * k / baud;
  if (tx && km) {
    labFft(re, im, true);
    coTurn(re, im, a, 1);
    labFft(re, im);
  }
  coFilter(re, im, -beta, baud);
  labFft(re, im, true);
  if (tx && !km) coTurn(re, im, a, 1);
  const noise = Math.sqrt(10 ** (-snr / 10));                            // half of it falls outside the receiver's filter
  for (let k = 0; k < re.length; k++) { re[k] += noise * coLuck.i[k]; im[k] += noise * coLuck.q[k]; }
  coTurn(re, im, b, -1);
  labFft(re, im);
  coFilter(re, im, edc ? beta : 0, baud, true);
  labFft(re, im, true);
  const at = Float64Array.from({ length: CO_N }, (_, k) => k), pick = v => at.map(k => v[2 * k]);
  return { re: pick(re), im: pick(im), phase: at.map(k => a[2 * k] - b[2 * k]) };
}, 4);

const coSlice = x => { const v = x * Math.sqrt(CO_POWER); return (v < -2 ? -3 : v < 0 ? -1 : v < 2 ? 1 : 3) / Math.sqrt(CO_POWER); };
// Squared distance to the constellation of every symbol at every test angle in a quarter turn.
const coCosts = labMemo(o => {
  const { re, im } = coLight(o), out = new Float32Array(CO_N * CO_TURNS);
  for (let a = 0; a < CO_TURNS; a++) {
    const c = Math.cos(a / CO_TURNS * Math.PI / 2), s = Math.sin(a / CO_TURNS * Math.PI / 2);
    for (let k = 0; k < CO_N; k++) {
      const x = re[k] * c + im[k] * s, y = im[k] * c - re[k] * s, dx = x - coSlice(x), dy = y - coSlice(y);
      out[k * CO_TURNS + a] = dx * dx + dy * dy;
    }
  }
  return out;
}, 2);
// Blind phase search over `win` symbols, then the quarter turns: kept continuous, or set by pilots.
function coFind(costs, light, win, pilots) {
  const T = CO_TURNS, half = win >> 1, sum = new Float64Array(T), out = new Float64Array(CO_N), quarter = Math.PI / 2;
  const add = (k, s) => { k = (k + CO_N) % CO_N * T; for (let a = 0; a < T; a++) sum[a] += s * costs[k + a]; };
  for (let k = -half; k < half; k++) add(k, 1);
  for (let k = 0, last = 0; k < CO_N; k++) {
    add(k + half, 1);
    if (k) add(k - half - 1, -1);
    let best = 0;
    for (let a = 1; a < T; a++) if (sum[a] < sum[best]) best = a;
    const l = sum[(best + T - 1) % T], r = sum[(best + 1) % T], bend = l + r - 2 * sum[best];
    const at = (best + (bend > 0 ? (l - r) / 2 / bend : 0)) / T * quarter;
    out[k] = last = at + quarter * Math.round((last - at) / quarter);
  }
  if (pilots) for (let k = 0; k < CO_N; k += CO_PILOT) {                 // four known symbols around each block
    let x = 0, y = 0;
    for (let j = k - CO_PILOT; j <= k + 2 * CO_PILOT; j += CO_PILOT) {
      const i = (j + CO_N) % CO_N, c = Math.cos(out[i]), s = Math.sin(out[i]), u = light.re[i] * c + light.im[i] * s, v = light.im[i] * c - light.re[i] * s;
      x += u * coSent[0][i] + v * coSent[1][i];
      y += v * coSent[0][i] - u * coSent[1][i];
    }
    const by = quarter * Math.round(Math.atan2(y, x) / quarter);
    for (let i = k; i < k + CO_PILOT; i++) out[i] += by;
  }
  return out;
}

const coRun = labMemo(o => {
  const { win, pilots, fix, search, ...link } = o, r = { o, link, spread: coSpread(o.km, o.baud) };
  labLazy(r, "light", () => coLight(link));
  // The phase that the receiver takes off each symbol.
  labLazy(r, "found", () => search ? coFind(coCosts(link), r.light, win, pilots) : Float64Array.from({ length: CO_N }, (_, k) => 2 * Math.PI * fix * k / o.baud));
  labLazy(r, "clean", () => {
    const edge = Math.ceil(r.spread / 2) + (search ? win : 0), n = CO_N - 2 * edge, x = new Float64Array(n), y = new Float64Array(n), { re, im } = r.light;
    let noise = 0, wrong = 0, count = 0;
    for (let j = 0; j < n; j++) {
      const k = j + edge, c = Math.cos(r.found[k]), s = Math.sin(r.found[k]), a = coSent[0][k], b = coSent[1][k];
      x[j] = re[k] * c + im[k] * s;
      y[j] = im[k] * c - re[k] * s;
      noise += (x[j] - a) ** 2 + (y[j] - b) ** 2;
      if (pilots && k % CO_PILOT === 0) continue;
      count += 4;
      for (const [u, v] of [[x[j], a], [y[j], b]]) {                     // Gray code: one bit per step, two where both change
        const d = Math.abs(coSlice(u) - v) * Math.sqrt(CO_POWER) / 2;
        wrong += d < .5 ? 0 : d > 1.5 && d < 2.5 ? 2 : 1;
      }
    }
    // the angle left over, and how far it is from the lasers' own
    const off = Float64Array.from({ length: n }, (_, j) => r.found[j + edge] - r.light.phase[j + edge]), quarter = Math.PI / 2;
    let slips = 0, turn = Math.round(off[0] / quarter);
    for (const d of off) { const t = Math.round(d / quarter); if (t !== turn && Math.abs(d - turn * quarter) > .75 * quarter) { slips++; turn = t; } }
    const wander = Math.sqrt(labMean(Array.from(off, d => (d - quarter * Math.round(d / quarter)) ** 2)));
    return { x, y, edge, snr: labDb(n / noise), ber: wrong / count, slips, wander, off };
  });
  return r;
}, 80);
const coTheory = snr => { const s = 10 ** (snr / 10); return .75 * eqTail(Math.sqrt(s / 5)) + .5 * eqTail(3 * Math.sqrt(s / 5)) - .25 * eqTail(5 * Math.sqrt(s / 5)); };

// Spectrum of the fourth power [dB], against frequency over four [MHz].
const coFourth = labMemo(o => {
  const { re, im } = coLight(o), x = new Float64Array(4 * CO_N), y = new Float64Array(4 * CO_N), at = [];
  for (let k = 0; k < CO_N; k++) { const a = re[k] ** 2 - im[k] ** 2, b = 2 * re[k] * im[k]; x[k] = a * a - b * b; y[k] = 2 * a * b; }
  labFft(x, y);
  for (let k = 0; k < CO_N; k++) { const f = k / 4 / CO_N * o.baud / 4e6; if (f > 101) break; at.push([f, x[k] ** 2 + y[k] ** 2]); }
  const top = Math.max(...at.map(a => a[1]));
  return at.map(([f, p]) => [f, labDb(p / top + 1e-9)]);
});
// Power of one pulse [dB] before and after the fiber, against time in symbols.
const coSmear = (km, baud) => {
  const n = 2 * CO_N, shape = beta => {
    const re = Float64Array.from({ length: n }, (_, k) => coPulse(coFreq(k)) ** 2), im = new Float64Array(n);
    coFilter(re, im, -beta, baud);
    labFft(re, im, true);
    return Array.from({ length: n }, (_, k) => [(k - CO_N) / 2, re[(k + CO_N) % n] ** 2 + im[(k + CO_N) % n] ** 2]);
  }, sent = shape(0), top = sent[CO_N][1], db = v => v.map(([x, p]) => [x, labDb(p / top + 1e-9)]);
  return { sent: db(sent), got: db(shape(coBeta(km))) };
};

// ---------------- the lab ----------------
const CO_DEG = 180 / Math.PI, CO_QUARTER = Math.PI / 2;
const coHz = f => !f ? "0" : f >= 1e6 ? `${+(f / 1e6).toPrecision(3)} MHz` : `${+(f / 1e3).toPrecision(3)} kHz`, coDb = v => `${labSign(v, 1)} dB`;
const CO_WIDTHS = [1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7];
const CO_KNOBS = {
  fix: { label: "Turn back by", values: labRange(0, 100, 101).map(Math.round), show: v => `${v} MHz` },
  tx: { label: "Linewidth of the transmit laser", values: CO_WIDTHS, show: coHz },
  lo: { label: "Linewidth of the local oscillator", values: CO_WIDTHS, show: coHz },
  win: { label: "Search window", values: [1, 5, 9, 17, 33, 65, 129, 257], show: v => v === 1 ? "1 symbol" : `${v} symbols` },
  snr: { label: "Signal-to-noise ratio of the link", values: [12, 13, 14, 15, 16, 18, 20, 25], show: v => `${v} dB` },
  pilots: { label: "Pilot symbols, one in 32", values: [false, true] },
  km: { label: "Fiber", values: [0, 20, 100, 250, 500, 1000, 1500, 2000], show: v => `${v} km` },
  edc: { label: "Undo the dispersion", values: [false, true] },
  baud: { label: "Symbol rate", values: [32e9, 64e9, 96e9, 128e9], show: v => `${v / 1e9} GBd` },
};
const CO_START = { baud: 64e9, km: 0, tx: 1e4, lo: 1e4, snr: 18, edc: true, offset: 0, win: 33, pilots: false, fix: 0, search: true };
const coPlay = o => coRun({ ...o, fix: o.fix * 1e6 });
// The angle error that a window of `win` symbols should leave: noise it averages, walk it cannot follow.
const coNoiseVar = (snr, win) => 1 / (2 * 10 ** (snr / 10) * win), coWalkVar = (width, baud, win) => 2 * Math.PI * width / baud * win / 12;
const coBestWin = ({ tx, lo, baud, snr }) => Math.sqrt(12 * coNoiseVar(snr, 1) / (2 * Math.PI * (tx + lo) / baud));
const coCap = o => -labDb(coEepn(o.km, o.baud, o.lo));

const coDots = (r, n = 4000) => { const { x, y } = r.clean, m = Math.min(n, x.length); return Array.from({ length: m }, (_, k) => [x[k], y[k]]); };
const coIdeal = [-3, -1, 1, 3].flatMap(a => [-3, -1, 1, 3].map(b => [a / Math.sqrt(CO_POWER), b / Math.sqrt(CO_POWER)]));
const coFigCloud = (name = "Constellation after recovery", of = r => r, k = "a") => ({ name, canvas: true,
  draw(canvas, { now }) { labCloud(canvas, [{ at: coDots(of(now)), k, alpha: .3 }], { span: 1.45, ideal: coIdeal, cuts: [-2, 0, 2].map(v => v / Math.sqrt(CO_POWER)) }); } });
const coFigAngle = { name: "Angle of the carrier", legend: [["b", "lasers"], ["a", "found by the receiver"]],
  draw(svg, { now: r }) {
    const { off, edge } = r.clean, at = labRange(0, off.length - 1, 900).map(Math.round), deg = at.map(k => r.light.phase[k + edge] * CO_DEG), found = at.map((k, i) => deg[i] + off[k] * CO_DEG);
    const lo = Math.min(...deg, ...found), hi = Math.max(...deg, ...found), pad = Math.max(20, (hi - lo) * .08);
    labPlot(svg, { x: { from: 0, to: off.length, name: "Symbol" }, y: { from: lo - pad, to: hi + pad, name: "Angle (degrees)" }, lines: [{ at: at.map((k, i) => [k, deg[i]]), k: "b", wide: true }, { at: at.map((k, i) => [k, found[i]]), k: "a" }] });
  } };

const coFigCap = { name: "Limit from the filter's noise", legend: [["b", "formula"], ["ok", "after the phase search"], ["ref", "the link alone"], ["ink", "now"]],
  draw(svg, { now: r }) {
    const v = CO_KNOBS.km.values.filter(k => k >= 100), quiet = { ...r.o, fix: 0, tx: 1e4, snr: 40, win: 33, pilots: false };
    labPlot(svg, { x: { from: 0, to: 2050, name: "Fiber (km)" }, y: { from: 5, to: 40, name: "SNR (dB)" }, marks: [{ y: r.o.snr }], lines: [{ at: labRange(40, 2000, 80).map(km => [km, coCap({ ...r.o, km })]), k: "b", wide: true }, { at: v.map(km => [km, coPlay({ ...quiet, km }).clean.snr]), k: "ok" }],
      dots: [{ x: r.o.km, y: r.clean.snr, k: "ink", r: 6 }] });
  } };

const CO_CHAPTERS = [
  {
    name: "A spinning grid", start: { ...CO_START, search: false, offset: 37.3e6 }, knobs: ["fix"],
    text: `A coherent receiver mixes the signal with its own laser, the local oscillator. That gives the full field, amplitude and angle. But two lasers never have the same frequency, and the
      difference spins the constellation.`,
    math: ({ now: r }) => String.raw`<p>The mixer outputs the product</p>
      $$r=E_s\,E_\text{LO}^{*}\;\Rightarrow\; r_k=s_k\,e^{\,j2\pi\Delta f\,kT}+n_k$$
      <p>One symbol lasts $T=${(1e12 / r.o.baud).toFixed(1)}\ \text{ps}$. At 37 MHz each symbol turns by only ${(360 * 37.3e6 / r.o.baud).toFixed(2)}°, but ${Math.round(CO_N * 37.3e6 / r.o.baud)} times around in ${CO_N.toLocaleString("en-US")} symbols.</p>
      <p>16-QAM looks the same after a quarter turn, so its fourth power keeps an average that is not zero:</p>
      $$\overline{s^4}=-0.68\,\overline{|s|^2}^{\,2}$$
      <p>and $r^4$ carries a tone at</p>
      $$4\,\Delta f$$
      <p>with the data gone.</p>`,
    ask: "Find the frequency difference in the spectrum and turn the grid back.",
    goal({ now: r, tried }) {
      const left = Math.abs(r.o.offset - r.o.fix) / 1e6;
      return [left < .5, left < .5 ? `Close enough. The last ${left.toFixed(1)} MHz still turn it by ${(360 * left * 1e6 * CO_N / r.o.baud).toFixed(0)}° over the record, slowly enough for the next stage to follow.` : tried.size > 1 ? `Still ${(left * 1e6 * CO_N / r.o.baud).toFixed(1)} turns.` : ""];
    },
    figs: [coFigCloud("Constellation"), { name: "Spectrum of the fourth power", legend: [["a", "received"], ["ink", "your correction"]],
      draw(svg, { now: r }) {
        const s = coFourth(r.link);
        labPlot(svg, { x: { from: 0, to: 100, name: "Frequency, divided by four (MHz)" }, y: { from: -40, to: 3, name: "Power (dB)" }, marks: [{ x: r.o.fix / 1e6, k: "ink", text: `${(r.o.fix / 1e6).toFixed(0)} MHz` }], lines: [{ at: s, k: "a" }] });
      } }],
    beside: true,
  },
  {
    name: "The phase walks", start: { ...CO_START, search: false, tx: 1e6, lo: 1e6 }, knobs: ["tx", "lo"],
    text: "Each laser's phase also takes a random walk, because every spontaneous photon nudges it a little. The receiver sees the sum of both walks, and no correction made in advance can remove it.",
    math({ now: r }) {
      const step = 2 * Math.PI * (r.o.tx + r.o.lo) / r.o.baud;
      return String.raw`<p>A laser of linewidth $\Delta\nu$ walks by</p>
        $$\overline{\left(\phi_{k+m}-\phi_k\right)^2}=2\pi\,\Delta\nu\,mT$$
        <p>and the two variances add:</p>
        $$\sigma_1^2=\frac{2\pi(\Delta\nu_\text{tx}+\Delta\nu_\text{LO})}{R_s}=${labTex(step)}$$
        $$\sigma_1=${(Math.sqrt(step) * CO_DEG).toFixed(2)}^\circ\ \text{per symbol}$$
        <p>The distance grows with the square root of time. After 1,000 symbols:</p>
        $$\sigma_{1000}=${(Math.sqrt(1000 * step) * CO_DEG).toFixed(0)}^\circ$$
        <p>An outer 16-QAM point leaves its cell after a turn of about 17°.</p>`;
    },
    ask: "Choose lasers that let the phase walk by less than 17° in 1,000 symbols, and no narrower than needed.",
    goal({ now: r, tried }) {
      const at = w => Math.sqrt(2 * Math.PI * w / r.o.baud * 1000) * CO_DEG, all = r.o.tx + r.o.lo, up = w => CO_WIDTHS[CO_WIDTHS.indexOf(w) + 1] || w, ok = at(all) < 17, best = ok && [up(r.o.tx) + r.o.lo, r.o.tx + up(r.o.lo)].every(w => at(w) >= 17);
      return [best, best ? `${at(all).toFixed(0)}°. Even with these lasers the grid has long turned away after ${CO_N.toLocaleString("en-US")} symbols, a quarter of a microsecond. A narrow laser buys time to measure the phase. It does not replace the measurement.` : tried.size > 1 ? `${at(all).toFixed(0)}°. ` + (ok ? "One of them can be wider." : "") : ""];
    },
    figs: [{ name: "Phase of the two lasers together", wide: true, legend: [["b", "this record"], ["ref", "one standard deviation"], ["ok", "17°"]],
      draw(svg, { now: r }) {
        const p = r.light.phase, w = 2 * Math.PI * (r.o.tx + r.o.lo) / r.o.baud, x = labRange(0, 8000, 900).map(Math.round), s = x.map(k => Math.sqrt(k * w) * CO_DEG), y = Math.max(30, ...x.map((k, i) => Math.max(1.3 * s[i], Math.abs(p[k] * CO_DEG) * 1.1)));
        labPlot(svg, { x: { from: 0, to: 8000, name: "Symbol" }, y: { from: -y, to: y, name: "Angle (degrees)" }, bands: [{ y: [-17, 17], k: "ok" }], marks: [{ x: 1000 }], lines: [{ at: x.map((k, i) => [k, s[i]]), k: "ref", dash: true }, { at: x.map((k, i) => [k, -s[i]]), k: "ref", dash: true }, { at: x.map(k => [k, p[k] * CO_DEG]), k: "b", wide: true }] });
      } }, { name: "First 1,000 symbols", canvas: true, draw(canvas, { now }) { labCloud(canvas, [{ at: coDots(now, 1000), k: "a", alpha: .55 }], { span: 1.45, ideal: coIdeal, cuts: [-2, 0, 2].map(v => v / Math.sqrt(CO_POWER)) }); } }, coFigCloud("4,000 symbols")],
  },
  {
    name: "Try every angle", start: { ...CO_START, tx: 1e4, lo: 1e4, snr: 14, win: 1 }, knobs: ["win"],
    text: "Blind phase search finds the angle without knowing the data. It turns a few symbols through 32 test angles and keeps the one that lands them closest to the grid.",
    math: ({ now: r }) => String.raw`<p>For each test angle $\varphi$, over a window of $W=${r.o.win}$:</p>
      $$d_k(\varphi)=\sum_{|m|\le W/2}\left|r_{k+m}e^{-j\varphi}-\hat s\right|^2$$
      <p>where $\hat s$ is the nearest grid point. The estimate is</p>
      $$\hat\varphi_k=\arg\min_\varphi d_k(\varphi)$$
      <p>One symbol cannot decide, because many angles put it near some point. The grid repeats every quarter turn, so only 0° to 90° is searched.</p>
      <p>Averaging noise over the window leaves at best</p>
      $$\sigma_\varphi=\sqrt{\frac{1}{2W\,\text{SNR}}}=${(Math.sqrt(coNoiseVar(r.o.snr, r.o.win)) * CO_DEG).toFixed(1)}^\circ$$
      <p>and this receiver reaches ${(r.clean.wander * CO_DEG).toFixed(1)}°.</p>`,
    ask: "Give the search enough symbols to bring the angle error below 1.5°.",
    goal: ({ now: r, tried }) => { const w = r.clean.wander * CO_DEG; return [w < 1.5, w < 1.5 ? `${w.toFixed(1)}°. All six searches now have one clear minimum in the right place. With few symbols some of them had a deeper one somewhere else.` : tried.size > 1 ? `${w.toFixed(1)}°.` : ""]; },
    figs: [{ name: "Distance to the grid, for six blocks", legend: [["a", "average distance"], ["ink", "angle chosen"], ["ok", "true angle"]],
      draw(svg, { now: r }) {
        const cost = coCosts(r.link), T = CO_TURNS, half = r.o.win >> 1, lines = [], dots = [];
        let top = 0;
        for (let b = 0; b < 6; b++) {
          const k = 1500 + 2300 * b, true_ = r.light.phase[k] / CO_QUARTER * T, sum = Array.from({ length: T }, (_, a) => { let s = 0; for (let m = -half; m <= half; m++) s += cost[(k + m) * T + a]; return s / r.o.win; });
          const place = a => ((a - true_ + 2.5 * T) % T - T / 2) / T * 90, best = sum.indexOf(Math.min(...sum));
          lines.push({ at: sum.map((s, a) => [place(a), s]).sort((p, q) => p[0] - q[0]), k: "a" });
          dots.push({ x: place(best), y: sum[best], k: "ink", r: 5 });
          top = Math.max(top, ...sum);
        }
        labPlot(svg, { x: { from: -45, to: 45, ticks: [-45, -30, -15, 0, 15, 30, 45], name: "Test angle minus true angle (degrees)" }, y: { from: 0, to: top * 1.1, name: "Distance" }, marks: [{ x: 0, k: "ok" }], lines, dots });
      } }, coFigCloud()],
    beside: true,
  },
  {
    name: "How long to listen", start: { ...CO_START, tx: 3e6, lo: 3e6, snr: 16, win: 257 }, knobs: ["win", "tx", "lo"],
    text: "More symbols average more noise. But during a long window the phase walks on, and the average describes a moment that has passed. These two lasers are cheap ones.",
    math({ now: r }) {
      const { win, snr, tx, lo, baud } = r.o, a = coNoiseVar(snr, win), b = coWalkVar(tx + lo, baud, win);
      return String.raw`<p>Two errors, one falling with $W$ and one rising:</p>
        $$\sigma_\varphi^2=\underbrace{\frac{1}{2W\,\text{SNR}}}_{\text{noise}}+\underbrace{\frac{2\pi\Delta\nu T}{12}\,W}_{\text{walk}}$$
        $$=(${(Math.sqrt(a) * CO_DEG).toFixed(1)}^\circ)^2+(${(Math.sqrt(b) * CO_DEG).toFixed(1)}^\circ)^2$$
        $$\sigma_\varphi=${(Math.sqrt(a + b) * CO_DEG).toFixed(1)}^\circ,\ \text{measured }${(r.clean.wander * CO_DEG).toFixed(1)}^\circ$$
        <p>The 12 is the spread of a walk about its own average. The sum is smallest at</p>
        $$W=\sqrt{\frac{6}{\text{SNR}\cdot2\pi\Delta\nu T}}=${coBestWin(r.o).toFixed(0)}$$
        <p>Only the product $\Delta\nu T$ matters. A faster link tolerates wider lasers.</p>`;
    },
    ask: "Keep both lasers at 3 MHz or wider. Find the window with the smallest angle error.",
    goal({ now: r, tried }) {
      const wide = r.o.tx >= 3e6 && r.o.lo >= 3e6, all = CO_KNOBS.win.values.map(win => coPlay({ ...r.o, fix: 0, win }).clean.wander), ok = r.clean.wander <= Math.min(...all) * 1.02;
      return [wide && ok, wide && ok ? `${r.o.win} symbols, ${(r.clean.wander * CO_DEG).toFixed(1)}°. The bottom is flat: twice or half the window hardly matters. A wrong factor of ten does.` : !wide ? "Those lasers cost too much." : tried.size > 1 ? `${(r.clean.wander * CO_DEG).toFixed(1)}°, ` + (r.o.win > coBestWin(r.o) ? "mostly from the walk." : "mostly from noise.") : ""];
    },
    figs: [{ name: "Angle error by window", legend: [["ink", "simulated"], ["a", "formula"], ["ref", "noise and walk alone"]],
      draw(svg, s) {
        const { o } = s.now, w = labLogRange(4, 320, 80), noise = x => Math.sqrt(coNoiseVar(o.snr, x)) * CO_DEG, walk = x => Math.sqrt(coWalkVar(o.tx + o.lo, o.baud, x)) * CO_DEG;
        const same = [...s.tried].filter(t => t.o.tx === o.tx && t.o.lo === o.lo);
        labPlot(svg, { x: { from: 4, to: 320, log: true, ticks: CO_KNOBS.win.values.slice(1), name: "Window (symbols)" }, y: { from: 0, to: 10, name: "Degrees, rms" }, lines: [{ at: w.map(x => [x, noise(x)]), k: "ref", dash: true }, { at: w.map(x => [x, walk(x)]), k: "ref", dash: true }, { at: w.map(x => [x, Math.hypot(noise(x), walk(x))]), k: "a", wide: true }],
          dots: [...same.map(t => ({ x: t.o.win, y: t.clean.wander * CO_DEG, k: "ink", r: 3 })), { x: o.win, y: s.now.clean.wander * CO_DEG, k: "ink", r: 6, text: `${(s.now.clean.wander * CO_DEG).toFixed(1)}°` }] });
      } }, { ...coFigAngle, name: "Angle of the carrier, first 2,000 symbols",
      draw(svg, { now: r }) {
        const k = labRange(0, 2000, 1000).map(Math.round), e = r.clean.edge, a = k.map(i => r.light.phase[i + e] * CO_DEG), b = k.map((i, j) => a[j] + r.clean.off[i] * CO_DEG), lo = Math.min(...a, ...b), hi = Math.max(...a, ...b);
        labPlot(svg, { x: { from: 0, to: 2000, name: "Symbol" }, y: { from: lo - 8, to: hi + 8, name: "Angle (degrees)" }, lines: [{ at: k.map((i, j) => [i, a[j]]), k: "b" }, { at: k.map((i, j) => [i, b[j]]), k: "a", wide: true }] });
      } }],
  },
  {
    name: "Slip a quarter turn", start: { ...CO_START, tx: 1e6, lo: 1e6, snr: 14, win: 9 }, knobs: ["win", "pilots"],
    text: "The grid looks the same after a quarter turn. If noise pushes the estimate far enough, it settles 90° away and stays there. From then on nearly every symbol is wrong, though the picture looks fine.",
    math: ({ now: r }) => String.raw`<p>The search returns an angle between 0° and 90°. The receiver picks the quarter turn closest to the last estimate:</p>
      $$\hat\varphi_k\leftarrow\hat\varphi_k+\frac{\pi}{2}\,\text{round}\frac{\hat\varphi_{k-1}-\hat\varphi_k}{\pi/2}$$
      <p>An error of more than 45° takes the wrong one, and nothing ever pulls it back.</p>
      <p>A pilot is a known symbol $p$. The angle of</p>
      $$\sum_{\text{4 pilots}} r\,p^{*}e^{-j\hat\varphi}$$
      <p>is close to 0°, 90°, 180° or 270°, and tells which. One pilot in 32 costs</p>
      $$\tfrac1{32}=3.1\%$$
      <p>of the symbols, and it limits a slip to about ${CO_PILOT} symbols.</p>
      <p>Slips in this record: ${r.clean.slips}.</p>`,
    ask: "Get below an error rate of 2×10⁻², and make sure that one slip cannot ruin the link.",
    goal({ now: r, tried }) {
      const ok = r.clean.ber < CO_FEC;
      return [ok && r.o.pilots, ok && r.o.pilots ? `${labErr(r.clean.ber)}. The window makes slips rare, and the pilots make them short. A real link needs both.` : ok ? `No slip in these ${CO_N.toLocaleString("en-US")} symbols. But they last a quarter of a microsecond, and a link runs for years.` : tried.size > 1 ? `${labErr(r.clean.ber)}, with ${r.clean.slips} slips. ` + (r.o.pilots ? "Each is short now, but there are too many." : "") : ""];
    },
    figs: [{ name: "Angle error", wide: true, legend: [["bad", "found minus true"], ["ref", "quarter turns"]],
      draw(svg, { now: r }) {
        const off = r.clean.off, at = [];
        for (let k = 0; k < off.length; k += 8) { let v = off[k]; for (let j = k; j < Math.min(off.length, k + 8); j++) if (Math.abs(off[j]) > Math.abs(v)) v = off[j]; at.push([k, v * CO_DEG]); }
        const lo = Math.min(-100, ...at.map(a => a[1])), hi = Math.max(100, ...at.map(a => a[1]));
        labPlot(svg, { x: { from: 0, to: off.length, name: "Symbol" }, y: { from: lo - 20, to: hi + 20, ticks: labRange(-10, 10, 21).map(q => q * 90).filter(q => q > lo - 20 && q < hi + 20), name: "Degrees" }, marks: labRange(-10, 10, 21).filter(q => q * 90 > lo - 20 && q * 90 < hi + 20).map(q => ({ y: q * 90 })), lines: [{ at, k: "bad" }] });
      } }, coFigCloud(), { name: "Bit errors along the record", legend: [["bad", "in each block of 128 symbols"]],
      draw(svg, { now: r }) {
        const { x, y, edge } = r.clean, at = [];
        for (let b = 0; b + 128 <= x.length; b += 128) {
          let e = 0;
          for (let j = b; j < b + 128; j++) e += (Math.abs(coSlice(x[j]) - coSent[0][j + edge]) > .1) + (Math.abs(coSlice(y[j]) - coSent[1][j + edge]) > .1);
          at.push([b, e / 512]);
        }
        labPlot(svg, { x: { from: 0, to: x.length, name: "Symbol" }, y: { from: 0, to: .5, name: "Error rate" }, marks: [{ y: CO_FEC, k: "ok" }], lines: [{ at, k: "bad" }] });
      } }],
  },
  {
    name: "Undo the fiber", start: { ...CO_START, edc: false }, knobs: ["km", "edc"],
    text: "Glass is dispersive: the edges of the signal's spectrum travel at different speeds. After a long fiber each symbol is smeared over hundreds of others. The receiver has the whole field, so it can undo that exactly.",
    math: ({ now: r }) => String.raw`<p>The fiber turns each frequency by its own angle:</p>
      $$H(\omega)=e^{-j\beta_2L\,\omega^2/2},\quad\beta_2=-\frac{D\lambda^2}{2\pi c}$$
      <p>Frequencies $\Delta\lambda$ apart drift apart by $D L\,\Delta\lambda$. Over the width of the signal, in symbols:</p>
      $$\frac{D L\lambda^2}{c}R_s^2=${r.spread.toFixed(0)}$$
      <p>The factor $|H|=1$, so nothing is lost. The receiver multiplies by</p>
      $$H^{-1}(\omega)=e^{+j\beta_2L\,\omega^2/2}$$
      <p>With no phase noise, that restores the signal perfectly at any length.</p>`,
    ask: "Carry the signal over 1,000 km or more.",
    goal: ({ now: r, tried }) => [r.o.km >= 1000 && r.clean.snr > 15, r.o.km >= 1000 && r.clean.snr > 15 ? `${coDb(r.clean.snr)}, as if the fiber were not there. The filter reaches across ${r.spread.toFixed(0)} symbols to do that. Remember that number: these lasers were nearly perfect.` : tried.size > 1 ? r.o.edc ? "That works. Now go further." : r.o.km ? `${r.o.km} km already smears each symbol over ${r.spread < 10 ? r.spread.toFixed(1) : r.spread.toFixed(0)} others.` : "" : ""],
    figs: [{ name: "One symbol on the way", wide: true, legend: [["ref", "sent"], ["b", "after the fiber"], ["a", "after the receiver's filter"]],
      draw(svg, { now: r }) {
        const s = coSmear(r.o.km, r.o.baud), w = Math.max(8, r.spread * .7), line = v => v.filter(([x]) => Math.abs(x) <= w);
        labPlot(svg, { x: { from: -w, to: w, name: "Time (symbols)" }, y: { from: -60, to: 3, name: "Power (dB)" }, lines: [{ at: line(s.sent), k: "ref" }, { at: line(s.got), k: "b", wide: true }, ...r.o.edc ? [{ at: line(s.sent), k: "a", dash: true }] : []] });
      } }, coFigCloud(), { name: "Delay across the spectrum", legend: [["b", "fiber"], ["a", "receiver's filter"], ["ok", "sum"]],
      draw(svg, { now: r }) {
        const f = labRange(-.55, .55, 40), y = Math.max(4, r.spread * .65), line = s => f.map(x => [x * r.o.baud / 1e9, s * r.spread * x]);
        labPlot(svg, { x: { from: -.55 * r.o.baud / 1e9, to: .55 * r.o.baud / 1e9, name: "Frequency (GHz)" }, y: { from: -y, to: y, name: "Delay (symbols)" }, lines: [{ at: line(-1), k: "b", wide: true }, ...r.o.edc ? [{ at: line(1), k: "a", wide: true }, { at: line(0), k: "ok" }] : []] });
      } }],
  },
  {
    name: "Which laser?", start: { ...CO_START, km: 0, tx: 1e4, lo: 1e6, snr: 20, pilots: true }, knobs: ["km"],
    text: "There are two lasers to buy. One has a linewidth of 1 MHz, the other 10 kHz. The search follows the sum of their walks, so without fiber it makes no difference which goes where.",
    math: ({ now: r }) => String.raw`<p>Follow the order in which things happen. $\mathcal D$ is the fiber:</p>
      $$r=\mathcal D^{-1}\Big[e^{-j\phi_\text{LO}}\;\mathcal D\big[e^{\,j\phi_\text{tx}}s\big]\Big]$$
      <p>The transmit laser's phase is inside both, and $\mathcal D^{-1}\mathcal D=1$ gives it back intact:</p>
      $$\phi_\text{LO}=0:\quad r=e^{\,j\phi_\text{tx}}s$$
      <p>The local oscillator joins between them. Its phase never saw the fiber, but it goes through the filter that undoes it:</p>
      $$\phi_\text{tx}=0:\quad r=\mathcal D^{-1}\big[e^{-j\phi_\text{LO}}\,\mathcal D\,s\big]\ne e^{-j\phi_\text{LO}}s$$
      <p>What cannot be written as a turn of $s$ is noise.</p>`,
    ask: "Set 1,000 km or more. Where does the wide laser belong?",
    answers: [
      ["At the transmitter", ({ now: r }) => r.o.km >= 1000 ? `Yes. There it costs ${(coPlay({ ...r.o, fix: 0, tx: 1e4, lo: 1e4 }).clean.snr - coPlay({ ...r.o, fix: 0, tx: 1e6, lo: 1e4 }).clean.snr).toFixed(1)} dB, and as the local oscillator ${(coPlay({ ...r.o, fix: 0, tx: 1e4, lo: 1e4 }).clean.snr - r.clean.snr).toFixed(1)} dB. Same lasers, same total linewidth.` : "Set the fiber to 1,000 km or more to see why.", true],
      ["At the receiver", () => "The picture on the right has it there. Compare the two."],
      ["Either way, only the sum counts", ({ now: r }) => r.o.km < 1000 ? "That is true now. Add fiber." : "The sum is equal in both pictures."],
    ],
    goal: s => [s.answered && s.now.o.km >= 1000, ""],
    figs: [coFigCloud("1 MHz at the transmitter", r => coPlay({ ...r.o, fix: 0, tx: 1e6, lo: 1e4 })), coFigCloud("1 MHz at the receiver", r => r, "b"), { name: "Signal-to-noise ratio after recovery", wide: true, legend: [["a", "wide laser transmits"], ["b", "wide laser receives"]],
      draw(svg, { now: r }) {
        const v = CO_KNOBS.km.values.filter(k => k !== 20), of = o => v.map(km => [km, coPlay({ ...r.o, fix: 0, ...o, km }).clean.snr]);
        labPlot(svg, { x: { from: 0, to: 2050, name: "Fiber (km)" }, y: { from: 8, to: 22, name: "SNR (dB)" }, marks: [{ x: r.o.km, k: "ink" }], lines: [{ at: of({ tx: 1e6, lo: 1e4 }), k: "a", wide: true }, { at: of({ tx: 1e4, lo: 1e6 }), k: "b", wide: true }] });
      } }],
  },
  {
    name: "Noise from the filter", start: { ...CO_START, km: 2000, tx: 1e4, lo: 1e7, snr: 20, pilots: true }, knobs: ["lo", "km"],
    text: "The receiver's filter collects each symbol from hundreds of samples, because its slices of spectrum arrived at different times. Each sample met the local oscillator at a different phase. The slices no longer add up cleanly.",
    math({ now: r }) {
      const both = -labDb(coEepn(r.o.km, r.o.baud, r.o.lo) + 10 ** (-r.o.snr / 10)), { snr, slips } = r.clean;
      return String.raw`<p>The edge slices meet the oscillator this far apart:</p>
        $$\tau=\frac{D L\lambda^2R_s}{c}=${(r.spread / r.o.baud * 1e9).toFixed(1)}\ \text{ns}$$
        <p>and it walks by $2\pi\Delta\nu_\text{LO}\tau$ in that time. Averaged over all slices, a quarter of it becomes noise:</p>
        $$\sigma^2=\frac{\pi\lambda^2 D L\,\Delta\nu_\text{LO}R_s}{2c}=${labTex(coEepn(r.o.km, r.o.baud, r.o.lo))}$$
        <p>This is equalization-enhanced phase noise. More light does not help, because it scales with the signal. With the link's own noise:</p>
        $$\begin{aligned}\text{SNR}&=\frac1{\sigma^2+\sigma_\text{link}^2}=${both.toFixed(1)}\ \text{dB}\\\text{measured}&=${snr.toFixed(1)}\ \text{dB}\end{aligned}$$
        ${slips ? `<p>The phase search lost the quarter turn ${slips} times here, and every slip costs extra.</p>` : snr > both + .2 ? "<p>The phase search earns a little back. Part of this noise turns neighboring symbols together, so it can be followed like any other turn.</p>" : ""}`;
    },
    ask: "At 2,000 km, take the widest local oscillator that costs less than 2 dB.",
    goal({ now: r, tried }) {
      const loss = lo => coPlay({ ...r.o, fix: 0, lo: 1e4 }).clean.snr - coPlay({ ...r.o, fix: 0, lo }).clean.snr, mine = loss(r.o.lo), next = CO_WIDTHS[CO_WIDTHS.indexOf(r.o.lo) + 1], ok = r.o.km === 2000 && mine < 2 && next && loss(next) >= 2;
      return [ok, ok ? `${coHz(r.o.lo)}, for ${mine.toFixed(1)} dB. The phase search alone would have been content with a laser ten times wider. Behind a long fiber the filter sets the requirement.` : r.o.km !== 2000 ? "Back to 2,000 km." : tried.size > 1 ? mine < 2 ? `Only ${Math.max(0, mine).toFixed(1)} dB. It can be wider.` : `It costs ${mine.toFixed(1)} dB.` : ""];
    },
    figs: [{ name: "One symbol, collected from many samples", wide: true, legend: [["b", "phase of the local oscillator"], ["a", "when each slice of the spectrum arrives"]],
      draw(svg, { now: r }) {
        const mid = CO_N / 2, w = Math.max(20, r.spread * .7), k = labRange(-w, w, 500), p = k.map(x => (r.light.phase[Math.round(mid + x)] - r.light.phase[mid]) * CO_DEG), y = Math.max(20, ...p.map(Math.abs)) * 1.15, slices = labRange(-.5, .5, 11);
        labPlot(svg, { x: { from: -w, to: w, name: "Time (symbols)" }, y: { from: -y, to: y, name: "Angle (degrees)" }, stems: [{ at: slices.map(f => [f * r.spread, (r.light.phase[Math.round(mid + f * r.spread)] - r.light.phase[mid]) * CO_DEG]), k: "a" }], lines: [{ at: k.map((x, i) => [x, p[i]]), k: "b", wide: true }] });
      } }, coFigCloud(), coFigCap],
  },
  {
    name: "Twice as fast", start: { ...CO_START, km: 2000, tx: 1e6, lo: 1e6, snr: 20, pilots: true }, knobs: ["baud", "km"],
    text: "Faster symbols leave the phase less time to walk between them, so tracking gets easier. But the spectrum gets wider too, and its edges arrive further apart.",
    math: ({ now: r }) => String.raw`<p>Tracking sees the walk per symbol:</p>
      $$2\pi\,\Delta\nu/R_s=${labTex(2 * Math.PI * (r.o.tx + r.o.lo) / r.o.baud)}$$
      <p>which falls with the symbol rate. The filter's noise goes the other way:</p>
      $$\sigma^2=\frac{\pi\lambda^2D}{2c}\;\Delta\nu_\text{LO}\cdot L\cdot R_s$$
      $$\frac1{\sigma^2}=${r.o.km ? coCap(r.o).toFixed(1) + "\\ \\text{dB}" : "\\infty"}$$
      <p>The smear in symbols even grows with the square,</p>
      $$\frac{DL\lambda^2}{c}R_s^2=${r.spread.toFixed(0)}$$
      <p>and that is how long the receiver's filter must be.</p>`,
    ask: "Double the symbol rate to 128 GBd. Then find the longest fiber that gives the signal quality you started with.",
    goal({ now: r, tried }) {
      const was = coPlay({ ...CO_CHAPTERS[8].start }).clean.snr, near = r.o.baud === 128e9 && r.o.km === 1000;
      return [near, near ? `Half the length: ${coDb(r.clean.snr)} now, ${coDb(was)} before. Linewidth, length and symbol rate enter only as a product. A laser that was good enough for 64 GBd is not for 128 GBd over the same cable.` : tried.size > 1 ? r.o.baud !== 128e9 ? "128 GBd is what the customer wants." : r.clean.snr < was - .5 ? `${coDb(r.clean.snr)}, down from ${coDb(was)}.` : "It can go further." : ""];
    },
    figs: [{ name: "What each effect leaves at this length", legend: [["a", "limit from tracking"], ["b", "limit from the filter"], ["ink", "now"]],
      draw(svg, { now: r }) {
        const f = labRange(16, 140, 60), track = b => { const w = Math.max(5, coBestWin({ ...r.o, baud: b })); return -labDb(coNoiseVar(r.o.snr, w) + coWalkVar(r.o.tx + r.o.lo, b, w)); };
        labPlot(svg, { x: { from: 16, to: 140, ticks: [32, 64, 96, 128], name: "Symbol rate (GBd)" }, y: { from: 8, to: 40, name: "SNR limit (dB)" }, marks: [{ x: r.o.baud / 1e9, k: "ink" }], lines: [{ at: f.map(b => [b, track(b * 1e9)]), k: "a", wide: true }, { at: f.map(b => [b, r.o.km ? coCap({ ...r.o, baud: b * 1e9 }) : NaN]), k: "b", wide: true }] });
      } }, coFigCloud()],
    beside: true,
  },
  {
    name: "Buy the lasers", start: { ...CO_START, km: 1500, baud: 96e9, tx: 1e4, lo: 1e4, snr: 15, win: 257, pilots: false }, knobs: ["tx", "lo", "win", "pilots"],
    text: "The last link: 96 GBd 16-QAM over 1,500 km, with a signal-to-noise ratio of 15 dB before any laser is counted. Linewidth is money, so buy no more than the link needs.",
    math({ now: r }) {
      const { o } = r, a = 10 ** (-o.snr / 10), b = coEepn(o.km, o.baud, o.lo), c = coNoiseVar(o.snr, o.win) + coWalkVar(o.tx + o.lo, o.baud, o.win);
      return String.raw`<p>Three noises, all relative to the signal:</p>
        $$\begin{aligned}\text{link}&:\;${labTex(a)}\\\text{filter}&:\;${labTex(b)}\\\text{angle error}&:\;${labTex(c)}\end{aligned}$$
        <p>They add up to at least</p>
        $$\text{SNR}=${(-labDb(a + b + c)).toFixed(1)}\ \text{dB}$$
        <p>and the simulation measures ${r.clean.snr.toFixed(1)} dB. For plain noise the error rate would be</p>
        $$\tfrac38\,\text{erfc}\sqrt{\tfrac{\text{SNR}}{10}}=${labTex(coTheory(r.clean.snr))}$$
        <p>Counted: ${labErr(r.clean.ber).replace("×10", " × 10")}. The filter's noise comes in bursts, so it can cost more errors than its power suggests.</p>`;
    },
    ask: "Meet all four.",
    spec: ({ now: r }) => coSpec(r),
    goal({ now: r }) {
      const s = coSpec(r), miss = s.findIndex(x => !x[0]);
      return miss < 0 ? [true, `Done, with ${coDb(r.clean.snr)}. The cheap laser transmits and the good one receives. The editor has the two lasers, the modulator and the receiver as a circuit.`]
        : [false, ["Look at the window, and at the local oscillator.", "The fiber gives this laser's phase back. It can be wider.", "There is room for a wider local oscillator.", "One slip would end this link."][miss]];
    },
    figs: [{ ...coFigAngle, wide: true }, coFigCloud(), coFigCap],
  },
];
const coSpec = r => [
  [r.clean.ber <= CO_FEC, "Error rate of 2×10⁻² or less", labErr(r.clean.ber)],
  [r.o.tx >= 3e6, "Transmit laser of 3 MHz or more", coHz(r.o.tx)],
  [r.o.lo >= 3e5, "Local oscillator of 300 kHz or more", coHz(r.o.lo)],
  [r.o.pilots, "Protected against slips", r.o.pilots ? "yes" : "no"],
];

function coStats({ now: r }) {
  const c = r.clean;
  return [
    ["Signal-to-noise", coDb(c.snr), `the link alone gives ${r.o.snr} dB`],
    ["Bit error rate", c.ber ? labErr(c.ber) : "none seen", "limit 2×10⁻²"],
    ["Angle error", r.o.search ? `${(c.wander * CO_DEG).toFixed(1)}°` : "not tracked", r.o.search ? "rms, against the lasers' own" : "the search comes later"],
    ["Cycle slips", r.o.search ? `${c.slips}` : "–", `in ${c.x.length.toLocaleString("en-US")} symbols`],
  ];
}

const coDesign = ({ o }) => ({ tx: o.tx, lo: o.lo, baud: o.baud });

function initCohLab(openInEditor) {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "coh-lab", title: "Two lasers and a thousand kilometers", chapters: CO_CHAPTERS, knobs: CO_KNOBS, stats: coStats, run: coPlay,
      about: `16-QAM in one polarization at ${CO_LAMBDA * 1e9} nm, with root-raised-cosine pulses (roll-off ${CO_ROLL}) and ${CO_D * 1e6} ps/nm/km of dispersion. Each setting simulates the same ${CO_N.toLocaleString("en-US")} symbols and the same luck, so error rates
        below about 10⁻⁴ are not measured. Symbols at the edges of the record, where the filter runs out of samples, are not counted. The fiber has no nonlinearity and no polarization effects, and its length does not change the noise of the link. The lasers
        have white frequency noise only. Real ones also drift slowly, which the search follows easily. The limit of 2×10⁻² is typical for soft-decision error correction.`,
      edit: ({ now }) => openInEditor(coDesign(now)),
    });
    stage.open();
  };
}
