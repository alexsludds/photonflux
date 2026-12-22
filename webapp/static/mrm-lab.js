// "Designing a ring transmitter": a full-screen lab on a 53 GBd PAM4 microring.
//
// The ring's field equation (models/optical_field/ring_mod.va) is linear in the
// field, so each sample is stepped exactly here, and every design is solved and
// scored in the browser in a few milliseconds. tests/test_mrm_lab.py holds the
// waveform to the circuit solver and the scores to stateye.
// Needs lab-stage.js and eq-lab.js (eqSolve, eqTail).

const MR_C = 299792458, MR_Q = 1.602177e-19;
// Ring and drive of example 46.
const MR_RING = { lambda_nm: 1310, n_g: 4, dl_dv_pm: 45, cj_ff_um: .5 };
const MR_DRIVE = { volts: 1.8, tr: 7e-12, ohms: 50, ui: 1 / 53.125e9 };
// Assumptions of this lab. Example 46 does not set them.
const MR_MORE = {
  loss_db_m: 7000,                       // at 7.5 um, bend loss included
  bend_db_m: 10000, bend_at: 4, bend_um: .7,   // bend loss: bend_db_m * exp(-(radius - bend_at) / bend_um)
  link_db: 9,                            // loss from ring to photodiode
  amps_w: .9,                            // photodiode responsivity
  noise_a: 18e-12,                       // receiver input noise [A/√Hz]
  rin: 10 ** -14.2,                      // laser intensity noise [1/Hz]
  heat_k_w: 4000 * .7, dl_dt_pm: 60,     // absorbed watts to kelvin at 7.5 um, as in example 58
};
const MR_SER = 4.8e-4, MR_QT = 3.4142;   // 802.3cd TDECQ target, and its argument of the normal tail
const MR_TAPS = 5, MR_PRE = 1;           // its reference FFE

// PAM4 de Bruijn sequence: every run of `n` symbols appears exactly once.
function mrPattern(n) {
  const a = Array(4 * n).fill(0), out = [];
  const step = (t, p) => {
    if (t > n) { if (n % p === 0) out.push(...a.slice(1, p + 1)); return; }
    a[t] = a[t - p];
    step(t + 1, p);
    for (let j = a[t - p] + 1; j < 4; j++) { a[t] = j; step(t + 1, t); }
  };
  step(1, 1);
  return Uint8Array.from(out);
}
const MR_BITS = mrPattern(4);

const mrLoss = r => {
  const bend = x => MR_MORE.bend_db_m * Math.exp(-(x - MR_MORE.bend_at) / MR_MORE.bend_um);
  return MR_MORE.loss_db_m - bend(7.5) + bend(r);
};
// Amplitude decay rates of the ring [1/s], and what follows from them.
function mrRing({ kb, kd, radius }) {
  const vg = MR_C / MR_RING.n_g, circ = 2 * Math.PI * radius * 1e-6, loss_db_m = mrLoss(radius);
  const loss = loss_db_m * Math.LN10 / 10 * vg / 2, bus = kb * vg / (2 * circ), drop = kd * vg / (2 * circ);
  const lam = MR_RING.lambda_nm * 1e-9, total = loss + bus + drop, w = pm => 2 * Math.PI * MR_C * pm * 1e-12 / lam ** 2;
  return {
    loss_db_m, loss, bus, drop, total, w,
    ghz: total / Math.PI / 1e9,          // linewidth
    fsr_nm: lam ** 2 / (MR_RING.n_g * circ) * 1e9,
    // shares of the bus power at a distance from resonance: passed, dropped and absorbed
    through: pm => (w(pm) ** 2 + (total - 2 * bus) ** 2) / (w(pm) ** 2 + total ** 2),
    dropped: pm => 4 * bus * drop / (w(pm) ** 2 + total ** 2),
    absorbed: pm => 4 * bus * loss / (w(pm) ** 2 + total ** 2),
  };
}

const mrTx = post => [1 / (1 + Math.abs(post)), post / (1 + Math.abs(post))];

// Where a drive level settles in a long run of one symbol. The transmit FFE holds runs back.
const mrSettled = post => { const [main, tap] = mrTx(post); return l => (main + tap) * (l - .5) + .5; };

// The four drive levels, as shares of the swing. With level correction (`even`), the
// transmitter watches the light and moves the inner two until its levels are evenly spaced.
function mrLevels(ring, { lock, post, even }) {
  if (!even) return [0, 1 / 3, 2 / 3, 1];
  const span = MR_RING.dl_dv_pm * MR_DRIVE.volts, settled = mrSettled(post), light = l => ring.through(lock - span * settled(l));
  const lo = light(0), hi = light(1);
  return [0, 1, 2, 3].map(n => {
    let a = 0, b = 1;                    // light rises with voltage on this side of the ring
    for (let i = 0; i < 40; i++) { const m = (a + b) / 2; if (light(m) < lo + (hi - lo) * n / 3) a = m; else b = m; }
    return n % 3 ? (a + b) / 2 : n / 3;
  });
}

// One period of light leaving the ring, as a share of the laser power. `lock` is
// the laser's distance from the resonance at 0 V [pm], negative on the blue side.
function mrWave(o, bits = MR_BITS) {
  const ring = mrRing(o), N = bits.length, S = LAB_OSR, h = MR_DRIVE.ui / S, levels = mrLevels(ring, o), [main, post] = mrTx(o.post);
  const sent = Float64Array.from(bits, (b, k) => main * (levels[b] - .5) + post * (levels[bits[(k + N - 1) % N]] - .5) + .5);
  const edge = Float64Array.from({ length: S }, (_, i) => {   // share of the new level near a symbol's start and end
    const u = ((i + .5) * h - (i < S / 2 ? 0 : MR_DRIVE.ui)) / MR_DRIVE.tr + .5;
    return .5 - .5 * Math.cos(Math.PI * Math.min(1, Math.max(0, u)));
  });
  const rc = MR_DRIVE.ohms * MR_RING.cj_ff_um * 1e-15 * 2 * Math.PI * o.radius, relax = 1 - Math.exp(-h / rc);
  const w0 = ring.w(o.lock), w1 = ring.w(MR_RING.dl_dv_pm * MR_DRIVE.volts), g = Math.exp(-ring.total * h);
  const out = new Float64Array(N * S), decay = ring.total, pump = 2 * ring.bus;
  let re = 0, im = 0, v = sent[N - 12], stored = 0;
  for (let k = -12; k < N; k++) {        // 12 symbols settle the field
    const a = sent[(k - 1 + N) % N], b = sent[(k + N) % N], c = sent[(k + 1 + N) % N];
    for (let i = 0; i < S; i++) {
      const to = i < S / 2 ? a + (b - a) * edge[i] : b + (c - b) * edge[i], v0 = v;
      v += relax * (to - v);
      const w = w0 - w1 * (v + v0) / 2;  // resonance less laser frequency [rad/s]
      const er = g * Math.cos(w * h), ei = g * Math.sin(w * h);
      // the field a obeys a' = (-decay + jw) a + j pump, exactly over one sample
      const m = pump / (decay * decay + w * w), x = er - 1, fr = m * (x * w + ei * decay), fi = m * (ei * w - x * decay);
      const r = er * re - ei * im + fr;
      im = er * im + ei * re + fi;
      re = r;
      if (k >= 0) { out[k * S + i] = (1 - im) ** 2 + re * re; stored += (re * re + im * im) / N / S; }
    }
  }
  // average shares of the laser power that the drop port and the ring's own loss take
  return { ring, levels, light: out, dropped: ring.drop / ring.bus * stored, absorbed: ring.loss / ring.bus * stored };
}

// 4th-order Bessel-Thomson receiver at half the baud rate, as photonflux/tdec.py applies it.
const mrFilter = (() => {
  // poles at a -3 dB point of 1 rad/s (scipy.signal.bessel, norm="mag")
  const poles = [[-1.3700678305514458, .41024971749375146], [-.9952087643503471, 1.2571057394546807]];
  const warp = 2 * LAB_OSR * Math.tan(Math.PI * .5 / LAB_OSR);      // cutoff, per UI
  const parts = poles.map(([re, im]) => {
    const w2 = (re * re + im * im) * warp * warp, a1 = -2 * re * warp, K = 2 * LAB_OSR, d = K * K + a1 * K + w2;
    return [w2 / d, 2 * (w2 - K * K) / d, (K * K - a1 * K + w2) / d];
  });
  return x => {
    let y = x;
    for (const [b, a1, a2] of parts) {
      const n = y.length, out = new Float64Array(n);
      let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
      x1 = x2 = y1 = y2 = y[n - 16 * LAB_OSR];
      for (let i = n - 16 * LAB_OSR; i < 2 * n; i++) {     // 16 symbols settle the filter
        const j = i % n, v = b * (y[j] + 2 * x1 + x2) - a1 * y1 - a2 * y2;
        x2 = x1; x1 = y[j]; y2 = y1; y1 = v;
        if (i >= n) out[j] = v;
      }
      y = out;
    }
    return y;
  };
})();
// Equivalent noise bandwidth of that receiver [Hz]: 1.046 times its -3 dB point.
const MR_NEB = 1.046 * .5 / MR_DRIVE.ui;

// Upper tail of the normal distribution, from a table (error below 1e-6).
const mrTail = (() => {
  const T = Float64Array.from({ length: 4100 }, (_, i) => eqTail(i / 512));
  return x => {
    const u = Math.abs(x) * 512, i = u | 0, p = i > 4095 ? 0 : T[i] + (T[i + 1] - T[i]) * (u - i);
    return x < 0 ? 1 - p : p;
  };
})();

// Where an ideal clock samples the eye: half a UI after the average crossing of
// the mean, counted in samples from the start of the symbol it belongs to.
function mrCentre(y) {
  const S = LAB_OSR, mean = labMean(y), n = y.length;
  let re = 0, im = 0;
  for (let i = 0; i < n; i++) {
    const a = y[i] - mean, b = y[i + 1 === n ? 0 : i + 1] - mean;
    if (a * b >= 0) continue;
    const turn = 2 * Math.PI * (i + a / (a - b)) / S;
    re += Math.cos(turn); im += Math.sin(turn);
  }
  return ((Math.atan2(im, re) / 2 / Math.PI + 1.5) % 1) * S;
}

// Least-squares 5-tap FFE for a filtered waveform, sampled at the centre of the
// eye or, without one, wherever it fits best.
// `noise` is the noise power each tap is charged for. The taps sum to 1,
// and are fitted 0.05 UI either side of the instant, where TDECQ reads the eye.
function mrFfe(y, bits, noise, { centre, taps = MR_TAPS } = {}) {
  const N = bits.length, S = LAB_OSR, pre = taps > 1 ? MR_PRE : 0, sides = [-.05 * S, .05 * S], mean = labMean(y);
  const u = Float64Array.from(bits, b => b / 3 - .5);
  const read = at => {                   // one sample per symbol, `at` samples after the pattern starts
    const c = new Float64Array(N), j = Math.floor(at), f = at - j, n = y.length;
    for (let k = 0, i = ((j % n) + n) % n; k < N; k++, i = (i + S) % n) c[k] = y[i] * (1 - f) + y[i + 1 === n ? 0 : i + 1] * f - mean;
    return c;
  };
  let best = null;
  for (let at = centre ?? S / 2; at < 2 * S; at += centre === undefined ? 1 : S) {
    const A = Array.from({ length: taps }, () => Array(taps).fill(0)), to = Array(taps).fill(0), sets = [];
    for (const side of sides) {
      const c = read(at + side), col = Array.from({ length: taps }, (_, j) => j - pre);
      sets.push(c);
      // the pattern repeats, so correlations depend on the lag alone
      const lag = m => { let s = 0; for (let k = 0; k < N; k++) s += c[k] * c[(k + m) % N]; return s / N / 2; };
      const R = Array.from({ length: taps }, (_, m) => lag(m));
      for (const i of col) {
        for (const j of col) A[i + pre][j + pre] += R[Math.abs(i - j)];
        let s = 0;
        for (let k = 0; k < N; k++) s += c[(k - i + N) % N] * u[k];
        to[i + pre] += s / N / 2;
      }
    }
    for (let i = 0; i < taps; i++) A[i][i] += noise;
    const w = eqSolve(A, to), gain = eqDot(w, to);
    if (!best || gain > best.gain) best = { gain, at, w };
  }
  const sum = best.w.reduce((a, b) => a + b, 0), w = best.w.map(x => x / sum);
  const out = new Float64Array(y.length), n = y.length;
  w.forEach((c, j) => { for (let i = 0, k = (n - (j - pre) * S) % n; i < n; i++, k = k + 1 === n ? 0 : k + 1) out[i] += c * y[k]; });
  return { at: best.at, w, pre, out, ceq: Math.hypot(...w) };
}

// Largest noise a receiver could add with symbol errors still at `MR_SER`, as
// IEEE 802.3 defines it for TDECQ: thresholds at the average and a third of the
// OMA either side, trimmed by up to 2% of the OMA, and the worse of two instants
// 0.1 UI apart. Zero when even a silent receiver misses the target.
function mrRoom({ out, at }, bits, oma) {
  const N = bits.length, S = LAB_OSR, avg = labMean(out), n = out.length;
  const near = [0, 1, 2].map(e => [...bits.keys()].filter(k => bits[k] === e || bits[k] === e + 1));
  const window = t => {                  // distance of each sample past the threshold it must not cross
    const j = Math.floor(t), f = t - j;
    return near.map((ks, e) => Float64Array.from(ks, k => {
      const i = ((k * S + j) % n + n) % n, v = out[i] * (1 - f) + out[(i + 1) % n] * f;
      return bits[k] === e ? avg + (e - 1) * oma / 3 - v : v - avg - (e - 1) * oma / 3;
    }));
  };
  const count = (d, e, s, trim) => {
    let sum = 0;
    const ks = near[e];
    for (let i = 0; i < ks.length; i++) sum += mrTail((d[i] + (bits[ks[i]] === e ? trim : -trim)) / s);
    return sum / N;
  };
  const trims = [-.02, -.01, 0, .01, .02].map(x => x * oma);
  const errors = (pair, s) => {          // the worse window, with the thresholds where that is least
    const [left, right] = pair.map(d => near.map((_, e) => trims.map(trim => count(d[e], e, s, trim))));
    let least = Infinity;
    for (let i = 0; i < 125; i++) {
      const a = i % 5, b = Math.floor(i / 5) % 5, c = Math.floor(i / 25);
      least = Math.min(least, Math.max(left[0][a] + left[1][b] + left[2][c], right[0][a] + right[1][b] + right[2][c]));
    }
    return least;
  };
  const least = oma * 1e-4;
  let room = least, mid = at;
  const move = to => {                   // take this instant if it allows more noise than the best so far
    const pair = [window(to - .05 * S), window(to + .05 * S)];
    if (errors(pair, room) > MR_SER) return false;
    let a = room, b = oma / 6 / MR_QT * 1.2;
    for (let i = 0; i < 12; i++) { const m = (a + b) / 2; if (errors(pair, m) > MR_SER) b = m; else a = m; }
    room = a; mid = to;
    return true;
  };
  move(at);
  for (const step of [2, .5]) for (const way of [step, -step]) while (Math.abs(mid + way - at) < 8 && move(mid + way));
  return room > least ? room : 0;
}

// What a TDECQ scope reads from the light: it knows nothing of the laser power.
function mrScope(o, bits = MR_BITS) {
  const wave = mrWave(o, bits), y = mrFilter(wave.light), { ring } = wave, span = MR_RING.dl_dv_pm * MR_DRIVE.volts;
  // the light that long runs of each symbol settle to
  const settled = mrSettled(o.post), rest = wave.levels.map(l => ring.through(o.lock - span * settled(l)));
  const oma = rest[3] - rest[0], eq = mrFfe(y, bits, (.02 * oma) ** 2, { centre: mrCentre(y) }), room = mrRoom(eq, bits, oma) / eq.ceq;
  const mid = (rest[0] + rest[3]) / 2, es = [(rest[1] - mid) / (rest[0] - mid), (rest[2] - mid) / (rest[3] - mid)];
  return { ...wave, y, rest, oma, er: 10 * Math.log10(rest[3] / rest[0]), eq, average: labMean(wave.light),
    rlm: Math.min(3 * es[0], 3 * es[1], 2 - 3 * es[0], 2 - 3 * es[1]),
    tdecq: room ? 10 * Math.log10(oma / 6 / MR_QT / room) : Infinity };
}

// What a receiver with thermal, shot and laser noise makes of `mw` of laser power.
// Its FFE is fitted to that noise, and its thresholds go where errors are fewest.
function mrReceive({ y, average }, mw, taps = MR_TAPS, bits = MR_BITS) {
  const M = MR_MORE, amps = mw * 1e-3 * 10 ** (-M.link_db / 10) * M.amps_w, N = bits.length, S = LAB_OSR, n = y.length;
  const power = i => MR_NEB * (M.noise_a ** 2 + 2 * MR_Q * i + M.rin * i * i);
  const eq = mrFfe(y, bits, power(amps * average) / amps ** 2, { taps });
  const value = k => eq.out[(k * S + eq.at) % n];
  const noise = Float64Array.from(bits, (_, k) => {
    let s = 0;
    eq.w.forEach((c, j) => { s += c * c * power(amps * y[((k - j + eq.pre) * S + eq.at + n) % n]); });
    return Math.sqrt(s) / amps;
  });
  let errors = 0;
  const means = [0, 1, 2, 3].map(l => { const v = [...bits.keys()].filter(k => bits[k] === l).map(value); return labMean(v); });
  const cuts = [0, 1, 2].map(e => {
    const near = [...bits.keys()].filter(k => bits[k] === e || bits[k] === e + 1).map(k => [value(k), noise[k], bits[k] === e ? 1 : -1]);
    const miss = cut => { let s = 0; for (const [v, sd, up] of near) s += mrTail(up * (cut - v) / sd); return s; };
    let a = means[e], b = means[e + 1];
    for (let i = 0; i < 14; i++) { const p = a + (b - a) * .382, q = a + (b - a) * .618; if (miss(p) < miss(q)) b = q; else a = p; }
    errors += miss((a + b) / 2);
    return (a + b) / 2;
  });
  return { eq, cuts, noise, ber: errors / N / 2 };   // Gray coding: one bit error per slip
}

// ---------------- designs ----------------
const MR_OFF = { lock: -40, kb: .08, kd: 0, radius: 7.5, mw: 2, post: 0, rx: 5, even: false };
const MR_LOCKS = Array.from({ length: 33 }, (_, i) => -5 * i);
const MR_FEC = 2.4e-4;                   // bit error rate that KP4 error correction can clean up
const MR_LIMITS = { rlm: .95, tdecq: 1.2, ber: MR_FEC, fsr: 9.16, drop: 45, mw: 1.75 };   // the last chapter's
const mrRuns = new Map(), mrScopes = new Map();

// Every score of a design. Waveforms are left out and drawn afresh by mrDraw.
function mrRun(values) {
  const { lock, kb, kd, radius, mw, post, rx, even } = values;
  const optics = [lock, kb, kd, radius, post, even].join(), key = [optics, mw, rx].join("|");
  if (mrRuns.has(key)) return mrRuns.get(key);
  const s = mrScope(values), { ring } = s;
  const kelvin = mw * 1e-3 * s.absorbed * MR_MORE.heat_k_w * 7.5 / radius;
  const oma = 10 * Math.log10(s.oma * mw);          // [dBm]
  const r = { lock, kb, kd, radius, mw, post, rx, even, rlm: s.rlm, tdecq: s.tdecq, swing: s.oma, oma, net: oma - s.tdecq, er: s.er, levels: s.levels,
    ghz: ring.ghz, fsr: ring.fsr_nm, loss: ring.loss_db_m, drop: 1000 * mw * s.dropped, kelvin, ber: mrReceive(s, mw, rx).ber };
  mrRuns.set(key, r);
  return r;
}

// Laser power at which this ring would run away with its own heat on the red side
// of the laser, where warming pulls it closer and it absorbs more [mW].
function mrRunaway({ lock, kb, kd, radius }) {
  const ring = mrRing({ kb, kd, radius }), span = MR_RING.dl_dv_pm * MR_DRIVE.volts;
  const mean = to => labMean([0, 1, 2, 3].map(l => ring.absorbed(to - span * l / 3)));
  return 1000 / (MR_MORE.dl_dt_pm * MR_MORE.heat_k_w * 7.5 / radius * (mean(lock + .5) - mean(lock - .5)));
}

const mrBest = (values, score) => MR_LOCKS.map(lock => mrRun({ ...values, lock })).reduce((a, b) => score(b) < score(a) ? b : a);
const mrRlm = r => labFloor(r.rlm, 2), mrPm = x => `${x ? "−" : ""}${Math.abs(x)} pm`;
const mrDb = x => x === Infinity ? "none" : (x < 0 ? "−" : "") + Math.abs(x).toFixed(2) + " dB";
const mrDbm = x => x === -Infinity ? "none" : mrDb(x) + "m";
const mrShare = x => +(100 * x).toFixed(2) + "%";
const mrSystem = r => r.fsr >= MR_LIMITS.fsr;
const mrPasses = r => r.rlm >= MR_LIMITS.rlm && r.tdecq <= MR_LIMITS.tdecq && r.ber <= MR_LIMITS.ber && r.drop >= MR_LIMITS.drop && mrSystem(r);
// The best design by each score alone, with the last chapter's ring size, drop port and laser.
const MR_FIT = { ...MR_OFF, radius: 7, kd: .003, mw: MR_LIMITS.mw };
const MR_PICKS = [
  ["RLM, uncorrected", { ...MR_FIT, kb: .2, lock: -85, post: -.3 }],
  ["TDECQ", { ...MR_FIT, kb: .15, lock: -160, post: -.3, even: true }],
  ["OMA − TDECQ", { ...MR_FIT, kb: .08, lock: -45 }],
  ["Bit error rate", { ...MR_FIT, kb: .07, lock: -40 }],
];

const MR_CHAPTERS = [
  {
    name: "Place the laser", start: { ...MR_OFF, kb: .06, lock: -5 }, knobs: ["lock"], hide: true,
    text: `A ring turns voltage into light: the drive slides its notch past the laser, and the four PAM4 symbols are the four dots.
      Three scores judge the result. RLM is 1 when the light levels are evenly spaced. TDECQ is what the eye loses against a perfect one of
      the same swing. The last score is what counts in the end: the bit error rate at the receiver. The sweep also shows the extinction ratio, OMA (the swing between the outer levels) and OMA minus TDECQ.`,
    ask: "Find the best laser detuning for each score.",
    spec: s => [
      ["Best RLM", r => -r.rlm, mrRlm], ["Lowest bit error rate", r => r.ber, r => eqBer(r.ber)], ["Lowest TDECQ", r => r.tdecq, r => mrDb(r.tdecq)],
    ].map(([what, score, show]) => {
      const best = mrBest(s.values, score);
      return [s.tried.has(best), what + (s.tried.has(best) ? `, at ${mrPm(best.lock)}` : ""), show(s.tried.has(best) ? best : s.now)];
    }),
    goal(s) {
      const [rlm, ber, tdecq] = [r => -r.rlm, r => r.ber, r => r.tdecq].map(f => mrBest(s.values, f));
      if ([rlm, ber, tdecq].every(r => s.tried.has(r))) return [true, `Three scores, three places. RLM only wants even steps, and it gets them with the dots
        centred on the steepest part of the curve. The bit error rate also depends on swing and speed. TDECQ is measured against the swing,
        so it flatters a tiny, clean eye: ${mrDb(tdecq.tdecq)} at ${mrPm(tdecq.lock)}, where the bit error rate is ${eqBer(tdecq.ber)}.
        OMA minus TDECQ, which standards also limit, puts the swing back in. It peaks at ${mrPm(mrBest(s.values, r => -r.net).lock)}, right by the lowest bit error rate.`];
      if (!s.tried.has(rlm)) return [false, "RLM is best when the dots straddle the steepest part of the curve evenly."];
      if (!s.tried.has(ber)) return [false, "Now the bit error rate. Look close to where RLM was best."];
      return [false, "Now TDECQ. Keep going, and watch the swing."];
    },
  },
  {
    name: "Size the coupling", start: { ...MR_OFF, kb: .06, lock: -20 }, knobs: ["kb", "lock"],
    text: `The gap to the bus waveguide sets how much light crosses into the ring on each pass. Weak coupling gives a narrow notch and
      a big swing, but light lingers and smears one symbol into the next. Strong coupling is fast, and the same voltage barely moves the light.`,
    ask: "Get the bit error rate down to 4.5×10⁻⁵. Each coupling has its own best detuning.",
    goal({ now: r }) {
      const wide = mrRun({ ...r, kb: .15, lock: -65 });
      if (r.ber <= 4.5e-5) return [true, `${eqBer(r.ber)}, with a ${r.ghz.toFixed(0)} GHz linewidth. The laser had to move as well: the knobs do not
        separate. TDECQ would rather go on to 15%, where it reads ${mrDb(wide.tdecq)}. That ring is faster, but its swing is
        ${(wide.swing / r.swing * 100).toFixed(0)}% of this one, and its bit error rate ${eqBer(wide.ber)}.`];
      const best = mrBest(r, x => x.ber);
      return [false, best.ber > 4.5e-5 ? (r.kb < .08 ? `The ${r.ghz.toFixed(0)} GHz linewidth is too slow for this data, wherever the laser sits.`
        : `The notch is now so wide that the drive only moves the light by ${(r.swing * 100).toFixed(0)}%.`)
        : "This coupling can do it. Move the laser."];
    },
  },
  {
    name: "Fit the system", start: { ...MR_OFF, radius: 10 }, knobs: ["radius", "kb", "kd", "lock"],
    text: `A real ring shares its waveguide and its chip. Its resonances repeat, and eight wavelengths 200 GHz apart must fit between two of them,
      which takes a small ring. But light leaks out of tight bends. The loop that holds the ring on the laser also needs light, from a second
      waveguide: the drop port. Whatever it takes, the signal loses.`,
    ask: "Meet all three. A smaller ring sees its coupling more often, so it needs less of it.",
    spec: ({ now: r }) => [
      [mrSystem(r), `Resonances ${MR_LIMITS.fsr} nm apart or more`, labFloor(r.fsr, 2) + " nm"],
      [r.drop >= 50, "50 µW or more at the drop port", r.drop.toFixed(0) + " µW"],
      [r.ber <= 5.5e-5, "Bit error rate of 5.5×10⁻⁵ or less", eqBer(r.ber)],
    ],
    goal({ now: r }) {
      if (mrSystem(r) && r.drop >= 50 && r.ber <= 5.5e-5) return [true, `Done, and it cost little: without either demand the best was ${eqBer(mrRun(MR_OFF).ber)}.
        In a small ring the coupling counts more often per second, so size and coupling trade off almost freely, until bends leak.`];
      if (!mrSystem(r)) return [false, "Shrink the ring until eight channels fit."];
      if (r.loss > 9000) return [false, `Bends this tight raise the loss to ${(r.loss / 100).toFixed(0)} dB/cm.`];
      if (r.drop < 50) return [false, "The lock loop is short of light. Open the drop port."];
      return [false, r.kd > .005 ? "The drop port takes more than it needs." : "Close. Retune the bus coupling and the laser for this ring."];
    },
  },
  {
    name: "Turn up the laser", start: { ...MR_FIT, lock: -40, mw: 1 }, knobs: ["mw"],
    text: `The ring only shapes light, so more laser power means a bigger swing at the receiver, against the same receiver noise. Try it
      and watch all three scores.`,
    ask: "Which of RLM, TDECQ and bit error rate does a stronger laser improve? Then find the least power that gives a bit error rate of 2.4×10⁻⁴, what the standard's error correction can clean up.",
    answers: [
      ["All three", () => "Look at RLM and TDECQ again as you move the slider."],
      ["Only the bit error rate", () => `Yes. RLM and TDECQ compare the light with itself, so they cannot tell a bright link from a dark one. OMA can: it grows with the laser.`, true],
      ["TDECQ and the bit error rate", () => "TDECQ is a ratio to the swing. When both double, it stays put."],
    ],
    goal(s) {
      const r = s.now, least = mrLeast(r);
      if (!s.answered || r.ber > MR_FEC) return [false, s.answered ? `Right: only the bit error rate. Now ${eqBer(r.ber)}. Keep going.` : ""];
      if (r.mw > least) return [false, `${eqBer(r.ber)} is lower than you need. Lasers dominate the power bill, so back off.`];
      return [true, `${r.mw} mW. The light also warms this ring by about ${r.kelvin.toFixed(1)} K, which the lock loop has to take back out of the heater. That is
        why this lab stays on the blue side of the notch. On the red side the scores are the same, but there a warming ring moves toward the laser
        and absorbs more, and this one would run away above about ${mrRunaway(r).toFixed(1)} mW.`];
    },
  },
  {
    name: "Transmit FFE", start: { ...MR_OFF, kb: .06, lock: -30, rx: 1 }, knobs: ["post", "rx"],
    text: `Back to the narrow ring, which smears. A feed-forward equalizer (FFE) in the driver holds back repeated symbols so that changes stand
      out. The driver's peak voltage is fixed, so holding back costs swing. This receiver has no equalizer of its own, yet.`,
    ask: "Get the bit error rate down to 7.7×10⁻⁴ with the tap. Then give the receiver a 5-tap FFE and see whether you still want yours.",
    spec(s) {
      const tried = [...s.tried];
      return [
        [tried.some(r => r.rx === 1 && r.ber <= 7.7e-4), "Plain receiver: 7.7×10⁻⁴ or less", eqBer(Math.min(...tried.filter(r => r.rx === 1).map(r => r.ber)))],
        [tried.some(r => r.rx > 1 && r.post) && tried.some(r => r.rx > 1 && !r.post), "Receive FFE: try the tap on and off",
          tried.some(r => r.rx > 1) ? eqBer(Math.min(...tried.filter(r => r.rx > 1).map(r => r.ber))) : "–"],
      ];
    },
    goal(s) {
      const r = s.now, [plain, both] = this.spec(s).map(x => x[0]), off = mrRun({ ...r, post: 0 });
      if (plain && both) {
        const on = r.rx > 1 && r.post ? r : [...s.tried].filter(x => x.rx > 1 && x.post).at(-1), none = mrRun({ ...on, post: 0 });
        return [true, `Without a receive FFE, the tap removes smear nobody else would. With one, the receiver removes it and keeps the full swing: a tap of
          −${(-on.post).toFixed(2)} takes the bit error rate from ${eqBer(none.ber)} to ${eqBer(on.ber)}. TDECQ still calls it an improvement,
          ${mrDb(none.tdecq)} to ${mrDb(on.tdecq)}, because it measures against the smaller swing.
          OMA minus TDECQ sees the loss: ${mrDbm(none.net)} to ${mrDbm(on.net)}.`];
      }
      if (!plain) return [false, r.rx > 1 ? "Take the receive FFE away again first." : r.post ? `${eqBer(r.ber)}, from ${eqBer(off.ber)} without the tap.` : ""];
      return [false, r.rx === 1 ? "That works. Now give the receiver an FFE." : r.post ? "Now turn the tap off." : "Now turn the tap on."];
    },
  },
  {
    name: "Even levels", start: { ...MR_OFF }, knobs: ["even", "lock"],
    text: `The ring's curve is not straight, so equal voltage steps make unequal steps of light. With level correction on, the SerDes watches
      the light leaving the ring and moves its two inner voltages until the levels are evenly spaced. RLM is then 1, wherever the laser sits.`,
    ask: "Get the bit error rate down to 3.7×10⁻⁵ with an RLM of 0.95 or more.",
    spec: ({ now: r }) => [
      [r.rlm >= .95, "RLM of 0.95 or more", mrRlm(r)],
      [r.ber <= 3.7e-5, "Bit error rate of 3.7×10⁻⁵ or less", eqBer(r.ber)],
    ],
    goal({ now: r }) {
      const stay = mrRun({ ...MR_OFF, even: true });
      if (r.rlm >= .95 && r.ber <= 3.7e-5) return [true, `The correction alone would not have done it: at ${mrPm(MR_OFF.lock)} a perfect RLM means ${eqBer(stay.ber)}, worse
        than the ${eqBer(mrRun(MR_OFF).ber)} you started with. It pays off by letting the laser move in, where the ring swings harder.
        The lowest eye is still the smallest: RLM looks at settled levels, and at full speed the ring smears the low ones more.`];
      if (!r.even) return [false, r.lock === MR_OFF.lock ? "" : "Switch the level correction on."];
      if (r.rlm >= .95 && r.lock <= MR_OFF.lock) return [false, `RLM is fixed, but the errors went the wrong way. The laser was placed for the uneven levels.`];
      return [false, r.rlm < .95 ? "RLM is still short." : `${eqBer(r.ber)}. Adjust the laser.`];
    },
  },
  {
    name: "Your design", start: { ...MR_OFF, mw: 2.5 }, knobs: ["kb", "kd", "radius", "lock", "mw", "post", "even"],
    text: "Everything at once, with a receiver that has a 5-tap FFE. The table shows what you would get by listening to one score only.",
    ask: "Meet every target with the least laser power.",
    spec: ({ now: r }) => [
      [r.rlm >= MR_LIMITS.rlm, `RLM of ${MR_LIMITS.rlm} or more`, mrRlm(r)],
      [r.tdecq <= MR_LIMITS.tdecq, `TDECQ of ${MR_LIMITS.tdecq} dB or less`, mrDb(r.tdecq)],
      [r.ber <= MR_LIMITS.ber, "Bit error rate of 2.4×10⁻⁴ or less", eqBer(r.ber)],
      [mrSystem(r), `Resonances ${MR_LIMITS.fsr} nm apart`, labFloor(r.fsr, 2) + " nm"],
      [r.drop >= MR_LIMITS.drop, `${MR_LIMITS.drop} µW at the drop port`, r.drop.toFixed(0) + " µW"],
      [mrPasses(r) && r.mw <= MR_LIMITS.mw, "Least laser power", r.mw + " mW"],
    ],
    goal({ now: r }) {
      if (mrPasses(r)) return r.mw <= MR_LIMITS.mw ? [true, `That is the least power that works here. No score got its own favourite, and
        ${r.post ? "your transmit FFE traded some swing for TDECQ" : "you did not need a transmit FFE, because the receiver has one"}.`]
        : [false, `Passes at ${r.mw} mW. Less will do.`];
      if (!mrSystem(r) || r.drop < MR_LIMITS.drop) return [false, "Start with what the system needs: channel spacing and light for the lock."];
      if (r.rlm < MR_LIMITS.rlm) return [false, "Switch the level correction on."];
      if (r.tdecq > MR_LIMITS.tdecq) return [false, "TDECQ wants less smear: a little more coupling, a laser further out, or a small transmit tap."];
      return [false, "The bit error rate wants swing: less coupling, a laser closer in, no transmit tap, or more light."];
    },
  },
];
const MR_POWERS = [.5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4];
const mrLeast = r => MR_POWERS.find(mw => mrRun({ ...r, mw }).ber <= MR_FEC);

// What the editor needs to build this design from example 46.
function mrDesign(r) {
  return { mw: r.mw, detune_pm: r.lock, kb: r.kb, kd: r.kd, radius: r.radius, loss_db_m: r.loss, post: r.post,
    shifts: [r.levels[1] - 1 / 3, r.levels[2] - 2 / 3] };
}

// ---------------- plots ----------------
const mrNoise = (() => {                 // one pattern of filtered receiver noise with an rms of 1
  let made = null;
  return () => {
    if (made) return made;
    let seed = 11;
    const rand = () => (seed = seed * 16807 % 2147483647) / 2147483647;
    const y = mrFilter(Float64Array.from({ length: MR_BITS.length * LAB_OSR }, () =>
      Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand())));
    const rms = Math.sqrt(labMean(Array.from(y, x => x * x)));
    return made = y.map(x => x / rms);
  };
})();

function mrDrawEyes(q, r) {
  const s = mrScope(r), { eq, cuts, noise } = mrReceive(s, r.mw, r.rx), S = LAB_OSR, n = s.y.length;
  labDrawEye(q(".mr-light canvas"), s.light, eq.at % S, [0, 1], "225,140,28", [], .1);
  // the receiver's noise passes through the same taps as the light
  const white = mrNoise(), rms = labMean(noise) / Math.hypot(...eq.w), out = Float64Array.from(eq.out);
  eq.w.forEach((c, j) => { for (let i = 0; i < n; i++) out[i] += c * rms * white[(i - (j - eq.pre) * S + n) % n]; });
  const top = Array(4).fill(-Infinity), bottom = Array(4).fill(Infinity);
  MR_BITS.forEach((b, k) => {
    const v = eq.out[(k * S + eq.at) % n];
    top[b] = Math.max(top[b], v); bottom[b] = Math.min(bottom[b], v);
  });
  const step = s.oma / 3, pad = .3 * s.oma;
  labDrawEye(q(".mr-decide canvas"), out, eq.at % S, [s.rest[0] - pad, s.rest[3] + pad], "80,165,215",
    cuts.map((cut, e) => ({ open: (bottom[e + 1] - top[e]) / step, top: bottom[e + 1], bottom: top[e], cut, label: labPct((bottom[e + 1] - top[e]) / step) })), .1);
}

// Light passed against distance from resonance, with a dot where each symbol settles.
function mrDrawRing(svg, r) {
  const X = pm => 44 + (pm + 250) / 350 * 400, Y = t => 270 - t * 242, ring = mrRing(r), span = MR_RING.dl_dv_pm * MR_DRIVE.volts;
  const curve = Array.from({ length: 176 }, (_, i) => -250 + 2 * i).map((pm, i) => (i ? "L" : "M") + X(pm).toFixed(1) + " " + Y(ring.through(pm)).toFixed(1)).join("");
  const dots = r.levels.map(l => r.lock - span * l);
  svg.innerHTML = `<path class="rl-axis" d="M44 28V270H444M40 28h4M40 149h4M40 270h4"/>
    ${[[1, "100%"], [.5, "50%"], [0, "0"]].map(([t, s]) => `<text x="36" y="${Y(t) + 4}" text-anchor="end">${s}</text>`).join("")}
    ${[-200, -100, 0].map(p => `<text x="${X(p)}" y="287" text-anchor="middle">${mrInt(p)}</text>`).join("")}
    <text x="244" y="304" text-anchor="middle">Laser detuning from the notch (pm)</text>
    ${dots.map(p => `<path class="mr-guide" d="M${X(p)} ${Y(ring.through(p))}H452"/>`).join("")}
    <path class="mr-curve" d="${curve}"/>
    ${dots.map((p, i) => `<circle class="mr-dot" cx="${X(p)}" cy="${Y(ring.through(p))}" r="5"/>
      <text x="458" y="${Y(ring.through(p)) + 4}">${i}</text>`).join("")}`;
}

// The scores against detuning, each with its best point marked. Runs that are not solved
// yet are left out. With `dotsOnly`, only what was tried shows, best points included.
const mrRows = mw => {
  const top = Math.round(10 * Math.log10(mw)) - 2, power = [[top - 8, top], [[top - 8, mrInt(top - 8)], [top, mrInt(top)]]];   // [dBm]
  return [
    ["RLM", r => r.rlm, [0, 1], [[0, "0"], [1, "1"]]],
    ["TDECQ (dB)", r => -r.tdecq, [-4, 1], [[-4, "4"], [0, "0"]]],
    ["Bit error rate", r => -Math.log10(r.ber), [1, 6], [[1, "10⁻¹"], [6, "10⁻⁶"]]],
    ["Extinction ratio (dB)", r => r.er, [0, 30], [[0, "0"], [30, "30"]]],
    ["OMA (dBm)", r => r.oma, ...power],
    ["OMA − TDECQ (dBm)", r => r.net, ...power],
  ];
};
const mrInt = x => x < 0 ? "−" + -x : String(x);
function mrDrawScores(svg, now, runs, dotsOnly) {
  svg.innerHTML = mrRows(now.mw).map(([name, get, [lo, hi], ticks], i) => {
    const x0 = i < 3 ? 50 : 410, base = 88 + i % 3 * 88, X = pm => x0 + (pm + 160) / 160 * 290;
    const Y = r => base - Math.min(Math.max((get(r) - lo) / (hi - lo), 0), 1) * 70;
    const top = (dotsOnly || runs.length === MR_LOCKS.length) && mrBest(now, r => -get(r)), held = now.even && name === "RLM", best = !held && runs.includes(top) && top;
    const right = best && best.lock < -50;           // which side of the marker has room for its label
    return `<path class="rl-axis" d="M${x0} ${base - 70}V${base}H${x0 + 290}"/><text x="${x0 + 6}" y="${base - 73}">${name}</text>
      ${ticks.map(([v, t]) => `<text x="${x0 - 6}" y="${base - (v - lo) / (hi - lo) * 70 + 4}" text-anchor="end">${t}</text>`).join("")}
      ${dotsOnly ? runs.map(r => `<circle class="mr-try" cx="${X(r.lock)}" cy="${Y(r)}" r="3"/>`).join("")
        : `<path class="mr-curve" d="${runs.map((r, j) => (j ? "L" : "M") + X(r.lock).toFixed(1) + " " + Y(r).toFixed(1)).join("")}"/>`}
      ${best ? `<path class="mr-best" d="M${X(best.lock)} ${Y(best)}V${base}"/><circle class="mr-best" cx="${X(best.lock)}" cy="${Y(best)}" r="7"/>
        <text class="mr-best" x="${X(best.lock) + (right ? 10 : -10)}" y="${base - 5}" text-anchor="${right ? "start" : "end"}">best at ${mrPm(best.lock)}</text>` : held ? `<text class="mr-best" x="${x0 + 10}" y="${base - 5}">held at 1 by level correction</text>` : ""}
      <circle class="mr-now" cx="${X(now.lock)}" cy="${Y(now)}" r="4"/>
      ${i % 3 < 2 ? "" : [-160, -120, -80, -40, 0].map(p => `<text x="${X(p)}" y="281" text-anchor="middle">${mrInt(p)}</text>`).join("") +
        `<text x="${x0 + 145}" y="298" text-anchor="middle">Laser detuning (pm)</text>`}`;
  }).join("");
}

function initMrmLab(openInEditor) {
  let stage = null, job = 0;

  function draw(s, q) {
    const r = s.now, hide = MR_CHAPTERS[s.chapter].hide && !s.met;
    const stat = (name, value, note) => `<div><dt>${name}</dt><dd>${value}</dd><dd class="was">${note}</dd></div>`;
    q(".rl-stats").innerHTML =
      stat("RLM", mrRlm(r), "1 is evenly spaced") +
      stat("TDECQ", mrDb(r.tdecq), r.tdecq === Infinity ? "too smeared to score" : "lost against a perfect eye") +
      stat("Bit error rate", eqBer(r.ber), "at the receiver, estimated") +
      stat("Extinction ratio", r.er.toFixed(1) + " dB", "between the outer levels") +
      stat("OMA", mrDbm(r.oma), "swing of the outer levels") +
      stat("OMA − TDECQ", mrDbm(r.net), "swing left after the penalty");
    mrDrawEyes(q, r);
    mrDrawRing(q(".mr-ring svg"), r);
    q(".mr-picks").hidden = !s.last;
    if (s.last) q(".mr-picks table").innerHTML = `<tr><th>Listening to</th><th>RLM</th><th>TDECQ</th><th>Bit error rate</th></tr>` +
      [...MR_PICKS.map(([name, o]) => [name, mrRun(o)]), ["You", r]].map(([name, x]) =>
        `<tr><td>${name}</td><td>${mrRlm(x)}</td><td>${mrDb(x.tdecq)}</td><td>${eqBer(x.ber)}</td></tr>`).join("");
    cancelAnimationFrame(job);
    const svg = q(".mr-scores svg");
    if (hide) return mrDrawScores(svg, r, [...s.tried], true);
    // solve the other detunings a few at a time, so the sliders stay quick
    const done = [];
    const fill = () => {
      const until = performance.now() + 12;
      while (done.length < MR_LOCKS.length && performance.now() < until) done.push(mrRun({ ...r, lock: MR_LOCKS[done.length] }));
      mrDrawScores(svg, r, done);
      if (done.length < MR_LOCKS.length) job = requestAnimationFrame(fill);
    };
    fill();
  }

  const steps = (n, by) => Array.from({ length: n }, (_, i) => +(i * by).toFixed(4));
  const knobs = {
    kb: { label: "Bus coupling", values: [.03, .04, .05, .06, .07, .08, .09, .1, .12, .15, .2], show: mrShare },
    kd: { label: "Drop coupling", values: [0, .001, .002, .003, .004, .005, .0075, .01, .015, .02], show: v => v ? mrShare(v) : "none" },
    radius: { label: "Ring radius", values: [4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10], show: v => `${v} µm` },
    lock: { label: "Laser detuning", values: MR_LOCKS.toReversed(), show: mrPm },
    mw: { label: "Laser power", values: MR_POWERS, show: v => `${v} mW` },
    post: { label: "Transmit FFE tap", values: steps(16, .02).map(x => -x || 0), show: v => v ? "−" + (-v).toFixed(2) : "off" },
    rx: { label: "Receiver", values: [1, 5], show: v => v > 1 ? "5-tap FFE" : "no equalizer" },
    even: { label: "Level correction", values: [false, true] },
  };
  return async () => {
    stage ||= labStage({
      id: "mrm-lab", title: "Designing a ring transmitter", chapters: MR_CHAPTERS, knobs, draw, run: mrRun,
      about: `This is example 46's ring and driver: 53 GBd PAM4 at ${MR_DRIVE.volts} V, a ${MR_RING.dl_dv_pm} pm/V ring and a 50 Ω driver, without jitter. Your browser solves
        the ring's field equation for a 256-symbol pattern that holds every run of four symbols. The light agrees with the circuit solver within 0.6% of its swing. TDECQ follows IEEE
        802.3cd, with its 5-tap reference equalizer, and agrees with the Eye tab within 0.1 dB. It can go below zero when that equalizer averages noise
        away, and the standard limits how far a transmitter may profit from that. RLM is that of the settled levels, and level correction is assumed to set them exactly. The bit error rate is estimated for a
        receiver behind ${MR_MORE.link_db} dB of loss, with ${MR_MORE.noise_a * 1e12} pA/√Hz of input noise, shot noise, ${(10 * Math.log10(MR_MORE.rin)).toFixed(0)} dB/Hz of laser noise and its own thresholds.
        That link, the bend loss (${Math.round((mrLoss(5) - mrLoss(7.5)) / 100)} dB/cm extra at 5 µm) and the heating are plausible values chosen for this lab, not measurements.
        Heat is worked out from the average light and the lock loop is assumed to cancel it. Two-photon absorption, which limits strong lasers, is left out.
        The editor opens the transmitter and scores RLM and TDECQ. It leaves out the receiver and the heat.`,
      extra: `<div class="eq-solo mr-picks" hidden><table></table></div>`,
      stage: `<dl class="rl-stats"></dl>
        <div class="rl-eyes">
          <figure class="mr-light"><figcaption>Light leaving the ring, against the laser's</figcaption><div><canvas></canvas></div></figure>
          <figure class="mr-decide"><figcaption>At the receiver's decision, with noise</figcaption><div><canvas></canvas></div></figure>
        </div>
        <div class="rl-plots">
          <figure class="mr-ring"><figcaption>Light passed by the ring <i class="k-dot">symbols 0 to 3</i></figcaption>
            <svg viewBox="0 0 490 310" role="img" aria-label="Light passed by the ring against laser detuning, with the four symbols"></svg></figure>
          <figure class="mr-scores"><figcaption>Detuning sweep, better is up <i class="k-now">now</i> <i class="k-best">best</i></figcaption>
            <svg viewBox="0 0 710 304" role="img" aria-label="RLM, TDECQ, bit error rate, extinction ratio, OMA and OMA minus TDECQ against laser detuning, with the best point of each"></svg></figure>
        </div>`,
      edit: ({ now }) => openInEditor(mrDesign(now)),
    });
    stage.open();
  };
}
