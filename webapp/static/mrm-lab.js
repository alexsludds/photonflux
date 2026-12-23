// "Designing a ring transmitter": a full-screen lab on a 53 GBd PAM4 microring.
//
// The ring's field equation (models/optical_field/ring_mod.va) is linear in the
// field, so each sample is stepped exactly here, and every design is solved and
// scored in the browser in milliseconds, or up to about two seconds where it first has to
// find four transmit taps. tests/test_mrm_lab.py holds the
// waveform to the circuit solver and the scores to stateye.
// Needs lab-stage.js and eq-lab.js (eqSolve, eqTail).

const MR_C = 299792458, MR_Q = 1.602177e-19;
// Ring and drive of example 46.
const MR_RING = { lambda_nm: 1310, n_g: 4, dl_dv_pm: 45, cj_ff_um: .5 };
const MR_GHZ = 27;                       // bandwidth of the driver into the ring; example 46's is 135 GHz
// A poor way to the ring: the driver's bond wire rings with its pad.
const MR_WIRE = { nh: .75, pad_ff: 80, ohms: 95 };
const MR_DRIVE = { volts: 1.8, tr: 7e-12, ui: 1 / 53.125e9 };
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
const MR_TAPS = 5, MR_PRE = 1, MR_MAIN = .8;   // its reference FFE, and the least its main tap may be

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

// Capacitance of the ring's junction [fF].
const mrJunction = radius => MR_RING.cj_ff_um * 2 * Math.PI * radius;
// What follows the driver, one sample of `h` seconds at a time: a single pole at `ghz`,
// or the bond wire with the pad and the ring's junction behind it. Exact while its input holds.
function mrDriver({ ghz = MR_GHZ, wire, radius }, h, v) {
  if (!wire) {
    const relax = 1 - Math.exp(-h * 2 * Math.PI * 1e9 * ghz);
    return to => v += relax * (to - v);
  }
  const L = MR_WIRE.nh * 1e-9, C = (MR_WIRE.pad_ff + mrJunction(radius)) * 1e-15, a = MR_WIRE.ohms / 2 / L, w = Math.sqrt(1 / L / C - a * a);
  const g = Math.exp(-a * h), c = g * Math.cos(w * h), s = g * Math.sin(w * h) / w;
  let slope = 0;
  return to => {
    const d = v - to, was = slope;
    slope = was * (c - a * s) - d * s / L / C;
    return v = to + d * (c + a * s) + was * s;
  };
}

// -3 dB bandwidth of the bond wire with its load [GHz].
function mrWireGhz(radius) {
  const L = MR_WIRE.nh * 1e-9, C = (MR_WIRE.pad_ff + mrJunction(radius)) * 1e-15, b = 1 - MR_WIRE.ohms ** 2 * C / L / 2;
  return Math.sqrt((b + Math.sqrt(b * b + 1)) / L / C) / 2 / Math.PI / 1e9;
}

// Transmit FFE: `taps` with `pre` of them ahead of the main one. The driver's peak voltage is
// fixed, so the taps' magnitudes add up to 1.
const MR_PLAIN = { taps: [1], pre: 0 };
const mrTx = (pre, taps) => { const peak = taps.reduce((a, c) => a + Math.abs(c), 0); return { pre, taps: taps.map(c => c / peak) }; };

// Where a drive level settles in a long run of one symbol. The transmit FFE holds runs back.
const mrSettled = ({ taps }) => { const share = taps.reduce((a, c) => a + c, 0); return l => share * (l - .5) + .5; };

// The four drive levels, as shares of the swing. With level correction (`even`), the
// transmitter watches the light and moves the inner two until its levels are evenly spaced.
function mrLevels(ring, { lock, tx, even }) {
  if (!even) return [0, 1 / 3, 2 / 3, 1];
  const span = MR_RING.dl_dv_pm * MR_DRIVE.volts, settled = mrSettled(tx), light = l => ring.through(lock - span * settled(l));
  const lo = light(0), hi = light(1);
  return [0, 1, 2, 3].map(n => {
    let a = 0, b = 1;                    // light rises with voltage on this side of the ring
    for (let i = 0; i < 40; i++) { const m = (a + b) / 2; if (light(m) < lo + (hi - lo) * n / 3) a = m; else b = m; }
    return n % 3 ? (a + b) / 2 : n / 3;
  });
}

// One period of light leaving the ring, as a share of the laser power. `lock` is
// the laser's distance from the resonance at 0 V [pm], negative on the blue side.
function mrWave({ tx = MR_PLAIN, ...o }, bits = MR_BITS) {
  const ring = mrRing(o), N = bits.length, S = LAB_OSR, h = MR_DRIVE.ui / S, levels = mrLevels(ring, { ...o, tx });
  const sent = Float64Array.from(bits, (_, k) => tx.taps.reduce((v, c, j) => v + c * (levels[bits[(k - j + tx.pre + N) % N]] - .5), .5));
  const edge = Float64Array.from({ length: S }, (_, i) => {   // share of the new level near a symbol's start and end
    const u = ((i + .5) * h - (i < S / 2 ? 0 : MR_DRIVE.ui)) / MR_DRIVE.tr + .5;
    return .5 - .5 * Math.cos(Math.PI * Math.min(1, Math.max(0, u)));
  });
  const w0 = ring.w(o.lock), w1 = ring.w(MR_RING.dl_dv_pm * MR_DRIVE.volts), g = Math.exp(-ring.total * h);
  const out = new Float64Array(N * S), drive = new Float64Array(N * S), decay = ring.total, pump = 2 * ring.bus;
  let re = 0, im = 0, v = sent[N - 12], stored = 0;
  const follow = mrDriver(o, h, v);
  for (let k = -12; k < N; k++) {        // 12 symbols settle the field
    const a = sent[(k - 1 + N) % N], b = sent[(k + N) % N], c = sent[(k + 1 + N) % N];
    for (let i = 0; i < S; i++) {
      const to = i < S / 2 ? a + (b - a) * edge[i] : b + (c - b) * edge[i], v0 = v;
      v = follow(to);
      const w = w0 - w1 * (v + v0) / 2;  // resonance less laser frequency [rad/s]
      const er = g * Math.cos(w * h), ei = g * Math.sin(w * h);
      // the field a obeys a' = (-decay + jw) a + j pump, exactly over one sample
      const m = pump / (decay * decay + w * w), x = er - 1, fr = m * (x * w + ei * decay), fi = m * (ei * w - x * decay);
      const r = er * re - ei * im + fr;
      im = er * im + ei * re + fi;
      re = r;
      if (k >= 0) { drive[k * S + i] = v; out[k * S + i] = (1 - im) ** 2 + re * re; stored += (re * re + im * im) / N / S; }
    }
  }
  // average shares of the laser power that the drop port and the ring's own loss take
  return { ring, levels, drive, light: out, dropped: ring.drop / ring.bus * stored, absorbed: ring.loss / ring.bus * stored };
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
// With `main`, that tap is held to the standard's floor and only `centre` is tried.
function mrFfe(y, bits, noise, { centre, main, taps = MR_TAPS, ahead = MR_PRE } = {}) {
  const N = bits.length, S = LAB_OSR, pre = main ?? ahead, sides = [-.05 * S, .05 * S], mean = labMean(y);
  const u = Float64Array.from(bits, b => b / 3 - .5);
  const read = at => {                   // one sample per symbol, `at` samples after the pattern starts
    const c = new Float64Array(N), j = Math.floor(at), f = at - j, n = y.length;
    for (let k = 0, i = ((j % n) + n) % n; k < N; k++, i = (i + S) % n) c[k] = y[i] * (1 - f) + y[i + 1 === n ? 0 : i + 1] * f - mean;
    return c;
  };
  let best = null;
  for (let at = centre ?? 0; at < 4 * S || !best; at += centre === undefined ? 1 : 4 * S) {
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
    const copy = () => A.map(row => row.slice());
    let w = eqSolve(copy(), to.slice());
    if (main !== undefined && w[main] < MR_MAIN * w.reduce((a, b) => a + b, 0)) {
      const c = Array.from({ length: taps }, (_, i) => (i === main) - MR_MAIN), v = eqSolve(copy(), c.slice()), l = eqDot(w, c) / eqDot(v, c);
      w = w.map((x, i) => x - l * v[i]);   // the best fit with the main tap right at its floor
    }
    // without an instant given, only fits whose largest tap is the main one count
    const gain = eqDot(w, to) - (centre === undefined && w.some((x, j) => j !== pre && Math.abs(x) >= w[pre]) ? 1 : 0);
    if (!best || gain > best.gain) best = { gain, at, w };
  }
  const sum = best.w.reduce((a, b) => a + b, 0), w = best.w.map(x => x / sum);
  const out = new Float64Array(y.length), n = y.length;
  w.forEach((c, j) => { for (let i = 0, k = (n - (j - pre) * S) % n; i < n; i++, k = k + 1 === n ? 0 : k + 1) out[i] += c * y[k]; });
  return { at: best.at, gain: best.gain, w, pre, out };
}

// The largest noise at the input of the reference equalizer that keeps symbol
// errors at `MR_SER`, as IEEE 802.3 defines it for TDECQ, with the taps that allow it.
// The five taps sum to 1. The largest is one of the first three and at least `MR_MAIN`:
// without that floor the equalizer turns into a low-pass filter that averages the noise
// away, and a transmitter earns a good score for a useless eye. Thresholds sit at the
// average and a third of the OMA either side, trimmed by up to 2% of the OMA, and the
// worse of two instants 0.1 UI apart counts. The room is zero if no taps meet the target.
// `near`, the result for a similar waveform, makes this much quicker.
function mrRoom(y, bits, oma, near) {
  const N = bits.length, S = LAB_OSR, n = y.length, avg = labMean(y), P = MR_TAPS;
  const read = t => {                    // one sample per symbol, `t` samples after the pattern starts
    const v = new Float64Array(N), j = Math.floor(t), f = t - j;
    for (let k = 0, i = ((j % n) + n) % n; k < N; k++, i = (i + S) % n) v[k] = y[i] * (1 - f) + y[i + 1 === n ? 0 : i + 1] * f;
    return v;
  };
  // each eye's symbols, and which side of the threshold they belong
  const eyes = [0, 1, 2].map(e => ({ cut: avg + (e - 1) * oma / 3,
    ks: [...bits.keys()].filter(k => bits[k] === e || bits[k] === e + 1), up: k => bits[k] === e ? 1 : -1 }));
  const trims = [-.02, -.01, 0, .01, .02].map(x => x * oma);
  // symbol errors at each side of the instant for equalized samples `v`, by eye and trim
  const slips = (v, s) => eyes.map(({ cut, ks, up }) => trims.map(trim => {
    let sum = 0;
    for (const k of ks) sum += mrTail(up(k) * (cut + trim - v[k]) / s);
    return sum / N;
  }));
  const worst = (sides, s) => {          // the worse side, with the thresholds where that is least
    const [left, right] = sides.map(v => slips(v, s));
    let least = Infinity;
    for (let i = 0; i < 125; i++) {
      const a = i % 5, b = Math.floor(i / 5) % 5, c = Math.floor(i / 25);
      least = Math.min(least, Math.max(left[0][a] + left[1][b] + left[2][c], right[0][a] + right[1][b] + right[2][c]));
    }
    return least;
  };
  const mix = (cols, w) => { const v = new Float64Array(N); w.forEach((c, j) => { for (let k = 0; k < N; k++) v[k] += c * cols[j][k]; }); return v; };

  let best = { room: 0, ceq: 1, w: [0, 1, 0, 0, 0] };
  // the best taps at one instant, by Newton's method on the errors of both sides
  const fit = (main, at, start, noise) => {
    const sides = [-.05 * S, .05 * S].map(d => Array.from({ length: P }, (_, j) => read(at + d - (j - main) * S)));
    const others = [0, 1, 2, 3, 4].filter(j => j !== main), slack = 1 - MR_MAIN;
    const fill = z => { const w = Array(P).fill(0); others.forEach((j, i) => { w[j] = z[i]; }); w[main] = 1 - z.reduce((a, b) => a + b, 0); return w; };
    const cost = (z, s) => { const w = fill(z), sd = s * Math.hypot(...w); let sum = 0;
      for (const cols of sides) for (const eye of slips(mix(cols, w), sd)) sum += Math.min(...eye); return sum; };
    let z = start.slice(), s = noise, c = cost(z, s);
    for (let turn = 0; turn < 12; turn++) {
      const w = fill(z), ceq = Math.hypot(...w), sd = s * ceq, H = Array.from({ length: 4 }, () => Array(4).fill(0)), g = Array(4).fill(0);
      const bend = others.map(j => (w[j] - w[main]) / ceq / ceq);    // how each tap raises the noise
      for (const cols of sides) {
        const v = mix(cols, w), found = slips(v, sd);
        eyes.forEach(({ cut, ks, up }, e) => {
          const edge = cut + trims[found[e].indexOf(Math.min(...found[e]))];
          for (const k of ks) {
            const u = up(k) * (edge - v[k]) / sd, p = Math.exp(-u * u / 2);
            if (p < 1e-9) continue;
            const d = others.map((j, i) => -up(k) * (cols[j][k] - cols[main][k]) / sd - u * bend[i]);
            for (let i = 0; i < 4; i++) { g[i] += p * d[i]; for (let j = 0; j < 4; j++) H[i][j] += p * Math.max(u, .3) * d[i] * d[j]; }
          }
        });
      }
      const size = H.reduce((a, row, i) => a + row[i], 0) * 1e-6;
      H.forEach((row, i) => { row[i] += size; });
      const step = eqSolve(H.map(row => row.slice()), g.slice()), all = eqSolve(H, Array(4).fill(1));
      const sum = v => v.reduce((a, b) => a + b, 0), over = sum(z) + sum(step) - slack;
      if (over > 0) all.forEach((x, i) => { step[i] -= x * over / sum(all); });   // stay on the main tap's floor
      let share = 1, next, now;
      do { next = z.map((x, i) => x + share * step[i]); now = cost(next, s); share /= 2; } while (now > c && share > .01);
      if (now > c) break;
      const settled = now > c * .999;
      z = next; c = now;
      if (settled) break;
    }
    const w = fill(z), ceq = Math.hypot(...w), out = sides.map(cols => mix(cols, w));
    if (w.some(x => Math.abs(x) > w[main] + 1e-9)) return { z, room: 0 };
    let a = oma * .003, b = oma / 6 / MR_QT * 1.2;
    if (worst(out, a) > MR_SER) return { z, room: 0 };
    for (let i = 0; i < 14; i++) { const m = (a + b) / 2; if (worst(out, m) > MR_SER) b = m; else a = m; }
    const room = a / ceq;
    if (room > best.room) best = { room, ceq, w, main, at };
    return { z, room };
  };
  if (near) {
    let { main, at } = near, r = fit(main, at, near.w.filter((_, j) => j !== main), near.room);
    if (r.room) for (const way of [1, -1]) {
      const next = fit(main, at + way, r.z, r.room);
      if (next.room > r.room) { r = next; at += way; break; }
    }
    return best;
  }
  // least squares finds the interval the symbol falls in and the first taps, for each place of the main tap
  const centre = mrCentre(y), noise = .05 * oma;
  const starts = [0, 1, 2].map(main => {
    const { at, w } = [0, S, 2 * S].map(late => mrFfe(y, bits, (.02 * oma) ** 2, { centre: centre + late, main })).reduce((a, b) => b.gain > a.gain ? b : a);
    // overshoot can close the eye at this instant while one nearby is open
    for (const off of [0, -4, 4, -8, 8]) {
      let r = { z: w.filter((_, j) => j !== main), room: 0 };
      for (const share of [2.5, 1.5, 1]) r = fit(main, at + off, r.z, share * noise);   // ease in from a noisier target
      if (r.room) return { main, at: at + off, ...fit(main, at + off, r.z, r.room) };
    }
    return { main, at, z: null, room: 0 };
  });
  // then move the instant, with the place that did best
  let { main, at, z, room } = starts.reduce((a, b) => b.room > a.room ? b : a);
  if (room) for (const hop of [4, 2, 1, .5]) for (const way of [hop, -hop]) for (let i = 0; i < 4; i++) {
    const r = fit(main, at + way, z, room);
    if (r.room <= room) break;
    ({ z, room } = r); at += way;
  }
  return best;
}

// The outer levels as 802.3 measures them: in the middle 2 UI of runs of 6 zeros and 7 threes,
// counted from the centre of the first symbol in the eye that `y` makes.
const MR_RUNS = Uint8Array.from({ length: 26 }, (_, k) => k % 13 < 6 ? 0 : 3);
function mrOuter(o, y, bits) {
  const S = LAB_OSR, n = y.length, centre = mrCentre(y), follows = at => bits.reduce((s, b, k) => s + (b - 1.5) * y[Math.round(k * S + at) % n], 0);
  const at = [centre, centre + S, centre + 2 * S].reduce((a, b) => follows(b) > follows(a) ? b : a);    // the light can be whole symbols late
  const runs = mrFilter(mrWave(o, MR_RUNS).light), mid = from => labMean(runs.subarray(Math.round(from * S + at), Math.round((from + 2) * S + at)));
  return [mid(1.5), mid(8)];
}

// What a TDECQ scope reads from the light: it knows nothing of the laser power.
function mrScope(o, bits = MR_BITS) {
  const wave = mrWave(o, bits), y = mrFilter(wave.light), { ring } = wave, span = MR_RING.dl_dv_pm * MR_DRIVE.volts;
  // the light that long runs of each symbol settle to
  const settled = mrSettled(o.tx || MR_PLAIN), rest = wave.levels.map(l => ring.through(o.lock - span * settled(l)));
  const [low, high] = mrOuter(o, y, bits), oma = high - low, average = labMean(wave.light);
  const mid = (rest[0] + rest[3]) / 2, es = [(rest[1] - mid) / (rest[0] - mid), (rest[2] - mid) / (rest[3] - mid)];
  let eq = null;
  return { ...wave, y, rest, oma, er: 10 * Math.log10(high / low), average,
    rlm: Math.min(3 * es[0], 3 * es[1], 2 - 3 * es[0], 2 - 3 * es[1]),
    get eq() { return eq ||= mrRoom(y, bits, oma, o.near); },    // slow, so only on request
    get tdecq() { return this.eq.room ? 10 * Math.log10(oma / 6 / MR_QT / this.eq.room) : Infinity; } };
}

// What a receiver with thermal, shot and laser noise makes of `mw` of laser power.
// Its FFE is fitted to that noise, and its thresholds go where errors are fewest.
function mrReceive({ y, average }, mw, { pre, post }, bits = MR_BITS) {
  const M = MR_MORE, amps = mw * 1e-3 * 10 ** (-M.link_db / 10) * M.amps_w, N = bits.length, S = LAB_OSR, n = y.length;
  const power = i => MR_NEB * (M.noise_a ** 2 + 2 * MR_Q * i + M.rin * i * i);
  const eq = mrFfe(y, bits, power(amps * average) / amps ** 2, { taps: pre + 1 + post, ahead: pre });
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

// The transmit taps that score best on a scope at the transmitter, which knows nothing of the
// receiver: the lowest TDECQ or, to `keep` the swing, the highest OMA minus TDECQ. It starts from
// fewer taps, or part of the way to those that would undo all ISI, and moves one tap or two at a
// time, for as long as it helps and in ever smaller steps. An extinction ratio that is high enough stays so.
const mrTrained = new Map();
function mrTrain({ txpre: pre, txpost, keep, lock, kb, kd, radius, even, ghz, wire }) {
  const key = [pre, txpost, keep, lock, kb, kd, radius, even, ghz, wire].join(), n = pre + 1 + txpost;
  if (n === 1) return MR_PLAIN;
  if (mrTrained.has(key)) return mrTrained.get(key);
  const o = { lock, kb, kd, radius, even, ghz, wire }, side = [...Array(n).keys()].filter(j => j !== pre), moves = [];
  for (const i of side) {
    moves.push({ [i]: 1 }, { [i]: -1 });
    for (const j of side) if (i !== j) moves.push({ [i]: 1, [j]: -1 }, { [i]: i < j ? 1 : -1, [j]: i < j ? 1 : -1 });
  }
  const bare = mrScope(o), floor = bare.er >= MR_LIMITS.er ? MR_LIMITS.er : 0;
  const score = (taps, near) => {
    const s = mrScope({ ...o, tx: mrTx(pre, taps), near });
    return { taps, eq: s.eq, value: s.er < floor ? -Infinity : (keep ? 10 * Math.log10(s.oma) : 0) - s.tdecq };
  };
  const from = tx => score(Array.from({ length: n }, (_, j) => (tx.taps[j - pre + tx.pre] || 0) / tx.taps[tx.pre]));
  const undo = mrFfe(bare.y, MR_BITS, (.01 * bare.oma) ** 2, { taps: n, ahead: pre }).w;
  const starts = [from(MR_PLAIN), ...[.3, .6].map(u => score(undo.map((c, i) => i === pre ? 1 : u * c / undo[pre])))];
  if (pre > 1 || txpost > 1) starts.push(from(mrTrain({ ...o, txpre: Math.min(pre, 1), txpost: Math.min(txpost, 1), keep })));
  let best = starts.reduce((a, b) => b.value > a.value ? b : a);
  for (const step of [.08, .04, .02, .01]) for (let more = true; more;) {
    more = false;
    for (const move of moves) for (;;) {
      const next = score(best.taps.map((c, i) => c + step * (move[i] || 0)), best.eq.room ? best.eq : undefined);
      if (!(next.value > best.value)) break;
      best = next; more = true;
    }
    if (!more && (step === .08 || step === .01)) {   // the quick search keeps the place of the scope's main tap, which may be out of date
      const again = score(best.taps);
      if (again.value > best.value + .005) { best = again; more = true; }
    }
  }
  const tx = mrTx(pre, best.taps);
  mrTrained.set(key, tx);
  return tx;
}

// ---------------- designs ----------------
const MR_OFF = { lock: -40, kb: .08, kd: 0, radius: 7.5, mw: 2.5, txpre: 0, txpost: 0, keep: true, rxpre: 1, rxpost: 3, even: false, ghz: MR_GHZ, wire: false };
// a poor transmitter: a driver on a bond wire, with a bare receiver
const MR_POOR = { ...MR_OFF, lock: -15, kb: .06, mw: 3, rxpre: 0, rxpost: 0, wire: true };
const MR_NET = -2.8;                     // the OMA − TDECQ that its taps can reach [dBm]
const MR_TDECQ = 3.4;                    // the most that 802.3cd allows a transmitter [dB]
const MR_LOCKS = Array.from({ length: 33 }, (_, i) => -5 * i);
const MR_FEC = 2.4e-4;                   // bit error rate that KP4 error correction can clean up
const MR_LIMITS = { rlm: .95, tdecq: 2, ber: MR_FEC, fsr: 9.16, drop: 50, mw: 2.25, er: 3.5 };   // the last chapter's; `er` holds in every sweep
const mrRuns = new Map(), mrPenalties = new Map();   // TDECQ by optics alone: laser power does not change it

// Every score of a design. Waveforms are left out and drawn afresh by mrDraw.
// `fixed` transmit taps take the place of trained ones.
function mrRun(values) {
  const { lock, kb, kd, radius, mw, txpre, txpost, keep, rxpre, rxpost, even, ghz, wire, fixed } = values;
  const key = [lock, kb, kd, radius, mw, txpre, txpost, keep, rxpre, rxpost, even, ghz, wire, fixed && fixed.taps].join();
  if (mrRuns.has(key)) return mrRuns.get(key);
  const tx = fixed || mrTrain(values), optics = [lock, kb, kd, radius, even, ghz, wire, ...tx.taps, tx.pre].join();
  const design = { ...values, tx }, s = mrScope(design), { ring } = s, got = mrReceive(s, mw, { pre: rxpre, post: rxpost });
  const kelvin = mw * 1e-3 * s.absorbed * MR_MORE.heat_k_w * 7.5 / radius;
  const oma = 10 * Math.log10(s.oma * mw);          // [dBm]
  const penalty = () => {                           // the slow score, worked out when someone looks
    if (!mrPenalties.has(optics)) mrPenalties.set(optics, mrScope(design).tdecq);
    return mrPenalties.get(optics);
  };
  const r = { lock, kb, kd, radius, mw, txpre, txpost, keep, rxpre, rxpost, even, ghz, wire, tx, rx: { pre: rxpre, taps: got.eq.w }, rlm: s.rlm, swing: s.oma, oma, er: s.er,
    get tdecq() { return penalty(); }, get net() { return oma - penalty(); }, levels: s.levels,
    width: ring.ghz, fsr: ring.fsr_nm, loss: ring.loss_db_m, drop: 1000 * mw * s.dropped, kelvin, ber: got.ber };
  mrRuns.set(key, r);
  return r;
}

// Laser power at which this ring would run away with its own heat, with the laser on the
// red side of the notch, where warming pulls the notch closer and it absorbs more [mW].
function mrRunaway({ lock, kb, kd, radius }) {
  const ring = mrRing({ kb, kd, radius }), span = MR_RING.dl_dv_pm * MR_DRIVE.volts;
  const mean = to => labMean([0, 1, 2, 3].map(l => ring.absorbed(to - span * l / 3)));
  return 1000 / (MR_MORE.dl_dt_pm * MR_MORE.heat_k_w * 7.5 / radius * (mean(lock + .5) - mean(lock - .5)));
}

// The best detuning by a score, among those with enough extinction ratio for a real transmitter.
const mrBest = (values, score) => {
  const runs = MR_LOCKS.map(lock => mrRun({ ...values, lock })), usable = runs.filter(r => r.er >= MR_LIMITS.er);
  return (usable.length ? usable : runs).reduce((a, b) => score(b) < score(a) ? b : a);
};
// The share of the drive that the transmit FFE's side taps take.
const mrSpent = r => 1 - r.tx.taps[r.tx.pre];
// Transmit taps from none, by way of the balanced ones, to those with the lowest TDECQ and beyond.
function mrPath(values) {
  const [none, some, most] = [[0, 0, true], [values.txpre, values.txpost, true], [values.txpre, values.txpost, false]]
    .map(([txpre, txpost, keep]) => mrTrain({ ...values, txpre, txpost, keep }));
  if (values.txpre + values.txpost === 0) return [none];
  const rel = tx => tx.taps.map(c => c / tx.taps[tx.pre]), a = rel(some), b = rel(most), at = f => mrTx(some.pre, a.map((_, j) => f(j)));
  const steps = n => Array.from({ length: n }, (_, i) => (i + 1) / n);
  return [at(j => +(j === some.pre)), ...steps(5).map(u => at(j => j === some.pre ? 1 : a[j] * u)), ...steps(5).map(u => at(j => a[j] + (b[j] - a[j]) * u)),
    ...[1.15, 1.3].map(u => at(j => j === some.pre ? 1 : b[j] * u))].sort((x, y) => y.taps[y.pre] - x.taps[x.pre]);
}
const mrRlm = r => labFloor(r.rlm, 2), mrPm = x => `${x ? "−" : ""}${Math.abs(x)} pm`;
const mrDb = x => x === Infinity ? "none" : (x < 0 ? "−" : "") + Math.abs(x).toFixed(2) + " dB";
const mrDbm = x => x === -Infinity ? "none" : mrDb(x) + "m";
const mrCount = ffe => ffe.taps.length - 1;          // taps besides the main one
const mrShare = x => +(100 * x).toFixed(2) + "%";
const mrSystem = r => r.fsr >= MR_LIMITS.fsr;
const mrPasses = r => r.rlm >= MR_LIMITS.rlm && r.tdecq <= MR_LIMITS.tdecq && r.ber <= MR_LIMITS.ber && r.drop >= MR_LIMITS.drop && mrSystem(r);
// The best design by each score alone, with the last chapter's ring size, drop port and laser.
const MR_FIT = { ...MR_OFF, radius: 7, kd: .003, mw: MR_LIMITS.mw };
const MR_PICKS = [
  ["RLM", { ...MR_FIT, lock: -35, even: true }],     // of all that reach 1, the one with the fewest errors
  ["TDECQ", { ...MR_FIT, kb: .09, lock: -15, even: true, txpre: 1, txpost: 1, keep: false }],
  ["OMA − TDECQ", { ...MR_FIT, lock: -50 }],
  ["Bit error rate", { ...MR_FIT, lock: -35, even: true }],
];

const MR_CHAPTERS = [
  {
    name: "The testbench", start: { ...MR_OFF, lock: -30, even: true }, knobs: [], figure: true,
    text: `Follow the signal. Symbols become a voltage, the voltage moves the ring's notch, and the ring turns that into light. From there the light takes two paths.
      A TDECQ scope, right at the transmitter, scores the light itself. The link and a real receiver turn it back into bits. The small eyes show the signal along the way.`,
    ask: "Now swap in a better receiver and leave the rest alone. Which score changes?",
    answers: [
      ["TDECQ", () => "The scope sits at the transmitter, and brings its own equalizer. The receiver is not on that path."],
      ["Bit error rate", () => `Yes, only that one. RLM, extinction ratio, OMA and TDECQ describe the light leaving the transmitter, so that it can be tested on its own and then work with any receiver.
        The bit error rate comes from the whole link. A design has to do well at both ends.`, true],
      ["RLM", () => "RLM compares the four levels of the light, before any receiver sees them."],
    ],
    goal: s => [s.answered, ""],
  },
  {
    name: "Place the laser", start: { ...MR_OFF, kb: .06, lock: -5 }, knobs: ["lock"], hide: true,
    text: `A ring turns voltage into light: the drive slides its notch past the laser, and the four PAM4 symbols are the four dots.
      Three scores judge the result. RLM is 1 when the light levels are evenly spaced. TDECQ is what the eye loses against a perfect one of
      the same swing. The last score is what counts in the end: the bit error rate at the receiver. The sweep also shows the extinction ratio, OMA (the swing between the outer levels) and OMA minus TDECQ.
      A transmitter needs an extinction ratio of ${MR_LIMITS.er} dB or more, so the shaded detunings do not count.`,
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
        so it keeps improving as the laser moves away and the eye gets smaller and cleaner. Only the extinction ratio stops it, at ${mrPm(tdecq.lock)}: ${mrDb(tdecq.tdecq)}, with a bit error rate of ${eqBer(tdecq.ber)}.
        OMA minus TDECQ, which standards also limit, puts the swing back in. It peaks at ${mrPm(mrBest(s.values, r => -r.net).lock)}, right by the lowest bit error rate.`];
      if (!s.tried.has(rlm)) return [false, "RLM is best when the dots straddle the steepest part of the curve evenly."];
      if (!s.tried.has(ber)) return [false, "Now the bit error rate. Look close to where RLM was best."];
      return [false, s.now.er < MR_LIMITS.er ? "The extinction ratio is too low out here. Come back a little." : "Now TDECQ. Keep going, and watch the extinction ratio."];
    },
  },
  {
    name: "Size the coupling", start: { ...MR_OFF, kb: .06, lock: -20 }, knobs: ["kb", "lock"],
    text: `The gap to the bus waveguide sets how much light crosses into the ring on each pass. Weak coupling gives a narrow notch and
      a big swing, but light lingers and causes intersymbol interference (ISI). Strong coupling is fast, and the same voltage barely moves the light.`,
    ask: "Get the bit error rate down to 3.5×10⁻⁵. Each coupling has its own best detuning.",
    goal({ now: r }) {
      const wide = mrRun({ ...r, kb: .15, lock: -60 });
      if (r.ber <= 3.5e-5) return [true, `${eqBer(r.ber)}, with a ${r.width.toFixed(0)} GHz linewidth. The laser had to move as well: the knobs do not
        separate. TDECQ would rather go on to 15%, where it reads ${mrDb(wide.tdecq)}. That ring is faster, but its swing is
        ${(wide.swing / r.swing * 100).toFixed(0)}% of this one, and its bit error rate ${eqBer(wide.ber)}.`];
      const best = mrBest(r, x => x.ber);
      return [false, best.ber > 3.5e-5 ? (r.kb < .08 ? `The ${r.width.toFixed(0)} GHz linewidth is too slow for this data, wherever the laser sits.`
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
      [r.drop >= MR_LIMITS.drop, `${MR_LIMITS.drop} µW or more at the drop port`, r.drop.toFixed(0) + " µW"],
      [r.ber <= 4e-5, "Bit error rate of 4.0×10⁻⁵ or less", eqBer(r.ber)],
    ],
    goal({ now: r }) {
      if (mrSystem(r) && r.drop >= MR_LIMITS.drop && r.ber <= 4e-5) return [true, `Done, and it cost little: without either demand the best was ${eqBer(mrBest(MR_OFF, x => x.ber).ber)}.
        In a small ring the coupling counts more often per second, so size and coupling trade off almost freely, until bends leak.`];
      if (!mrSystem(r)) return [false, "Shrink the ring until eight channels fit."];
      if (r.loss > 9000) return [false, `Bends this tight raise the loss to ${(r.loss / 100).toFixed(0)} dB/cm.`];
      if (r.drop < MR_LIMITS.drop) return [false, "The lock loop is short of light. Open the drop port."];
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
    name: "Rescue the Tx eye", edit: true, start: MR_POOR, knobs: ["txpre", "txpost", "keep"], bench: true,
    text: `A poor transmitter: its driver reaches the ring over a ${MR_WIRE.nh} nH bond wire, which rings with its pad and passes little above ${mrWireGhz(MR_POOR.radius).toFixed(0)} GHz.
      Every symbol runs into its neighbours on both sides, and this intersymbol interference (ISI) closes the eye. It has to pass on the TDECQ scope, whatever receiver it meets.
      A feed-forward equalizer (FFE) in the driver helps: post-cursor taps cancel what earlier symbols leave behind, pre-cursor taps what the next ones bring early.
      You choose how many taps, and the lab finds their values.`,
    ask: `Get TDECQ under the standard's ${MR_TDECQ} dB and OMA − TDECQ up to ${mrDbm(MR_NET)}. Then switch the balance off, to tune the same taps for TDECQ alone.`,
    spec: s => {
      const good = [...s.tried].find(r => r.tdecq <= MR_TDECQ && r.net >= MR_NET), r = good || s.now, alone = [...s.tried].filter(x => !x.keep && mrCount(x.tx));
      return [
        [r.tdecq <= MR_TDECQ, `TDECQ of ${MR_TDECQ} dB or less`, mrDb(r.tdecq)],
        [r.net >= MR_NET, `OMA − TDECQ of ${mrDbm(MR_NET)} or more`, mrDbm(r.net)],
        [alone.length > 0, "Tried for TDECQ alone", alone.length ? mrDbm(Math.max(...alone.map(x => x.net))) : "–"],
      ];
    },
    goal(s) {
      const r = s.now, [one, two, tried] = this.spec(s).map(x => x[0]), at = o => mrRun({ ...r, ...o }), bare = at({ txpre: 0, txpost: 0 });
      const best = keep => at({ txpre: 2, txpost: 2, keep }), share = x => `${Math.round(100 * mrSpent(x))}%`;   // slow to train, so only where they are quoted
      if (one && two && tried) { const even = best(true), greedy = best(false); return [true, `Balanced, the taps take ${share(even)} of the drive, and TDECQ falls by ${mrDb(bare.tdecq - even.tdecq)} for ${mrDb(bare.oma - even.oma)} of OMA.
        Tuned for TDECQ alone they take ${share(greedy)} and read a fine ${mrDb(greedy.tdecq)}, but with ${mrDb(even.oma - greedy.oma)} less OMA. That brings the extinction ratio down to its ${MR_LIMITS.er} dB limit, so all the drive
        goes to the first taps and the second ones stay at about zero. Keep the balance. Its eye is still not clean, and it does not have to be. The rest is the receiver's job.`]; }
      if (one && two) return [false, `Balanced, with TDECQ at ${mrDb(best(true).tdecq)}. The second taps are positive. They undo what the ringing and the first taps leave two symbols away, and they give some swing back. Now switch the balance off.`];
      if (!mrCount(r.tx)) return [false, `TDECQ is ${mrDb(r.tdecq)}, so this transmitter fails. Give the driver some taps.`];
      if (!r.keep) return [false, `TDECQ is ${mrDb(r.tdecq)}, but look at the swing. The driver's peak voltage is fixed, so drive spent on negative taps is taken from the signal: OMA fell by ${mrDb(bare.oma - r.oma)}, and OMA − TDECQ is ${mrDbm(r.net)}. Switch on the balance.`];
      if (!r.txpre || !r.txpost) return [false, `OMA − TDECQ is ${mrDbm(r.net)}. These taps only correct for ${r.txpre ? "the symbols that follow" : "the symbols that came before"}. The bond wire spreads each symbol both ways.`];
      return [false, `OMA − TDECQ is ${mrDbm(r.net)}, and there is more to gain. ISI also reaches ${r.txpre < 2 && r.txpost < 2 ? "two symbols away" : r.txpre < 2 ? "the symbol two places ahead" : "two symbols back"}, where the first taps do not.`];
    },
  },
  {
    name: "Leave the rest to the Rx", edit: true, start: { ...MR_POOR, txpre: 2, txpost: 2 }, knobs: ["rxpre", "rxpost", "keep"],
    text: `The same transmitter, with its balanced taps. On the right is now what a real receiver decides on, noise included. Without an equalizer of its own it still sees a lot of ISI.
      Its taps cost no optical swing. They only raise the noise a little, and they are fitted to the signal that arrives.`,
    ask: "Give the receiver taps until the bit error rate is 2.4×10⁻⁴ or less, what error correction can clean up. Then try the transmitter that was tuned for TDECQ alone.",
    spec: s => {
      const greedy = [...s.tried].filter(r => !r.keep && mrCount(r.rx)), least = Math.min(...[...s.tried].map(r => r.ber));
      return [
        [least <= MR_FEC, "Bit error rate of 2.4×10⁻⁴ or less", eqBer(least <= MR_FEC ? least : s.now.ber)],
        [greedy.length > 0, "Tried with the TDECQ-only transmitter", greedy.length ? eqBer(Math.min(...greedy.map(r => r.ber))) : "–"],
      ];
    },
    goal(s) {
      const r = s.now, [met, tried] = this.spec(s).map(x => x[0]);
      if (met && tried) {
        const at = o => mrRun({ ...this.start, rxpre: 1, rxpost: 3, ...o }), [even, greedy, bare] = [{}, { keep: false }, { txpre: 0, txpost: 0 }].map(at);
        return [true, `With the same 1 pre- and 3 post-cursor receive taps, the balanced transmitter gives ${eqBer(even.ber)}, and the one with the best TDECQ ${eqBer(greedy.ber)}, which is ${greedy.ber > MR_FEC ? "too high" : "worse"}. The receiver can remove ISI, but it
          cannot bring back swing. With no transmit taps it is ${eqBer(bare.ber)}, since that is more ISI than these taps can remove. So equalize the transmitter until OMA − TDECQ peaks, and leave the rest to the receiver.
          In the sweep, the bit error rate is best at nearly the same place.`];
      }
      if (met) return [false, `${eqBer(Math.min(...[...s.tried].map(x => x.ber)))}: the receiver finished the job. Now switch the balance off, and keep the receiver as it is.`];
      if (!mrCount(r.rx)) return [false, `${eqBer(r.ber)}. Give the receiver taps.`];
      return [false, r.keep ? `${eqBer(r.ber)}. More taps, on both sides.` : `${eqBer(r.ber)}. Switch the balance back on.`];
    },
  },
  {
    name: "Even levels", start: { ...MR_OFF }, knobs: ["even", "lock"],
    text: `Back to the ${MR_GHZ} GHz driver. The ring's curve is not straight, so equal voltage steps make unequal steps of light. With level correction on, the SerDes watches
      the light leaving the ring and moves its two inner voltages until the levels are evenly spaced. RLM is then 1, wherever the laser sits.`,
    ask: "Get the bit error rate down to 2.7×10⁻⁵ with an RLM of 0.95 or more.",
    spec: ({ now: r }) => [
      [r.rlm >= .95, "RLM of 0.95 or more", mrRlm(r)],
      [r.ber <= 2.7e-5, "Bit error rate of 2.7×10⁻⁵ or less", eqBer(r.ber)],
    ],
    goal({ now: r }) {
      const stay = mrRun({ ...MR_OFF, even: true });
      if (r.rlm >= .95 && r.ber <= 2.7e-5) return [true, `The correction alone would not have done it: at ${mrPm(MR_OFF.lock)} a perfect RLM means ${eqBer(stay.ber)}, worse
        than the ${eqBer(mrRun(MR_OFF).ber)} you started with. It pays off by letting the laser move in, where the ring swings harder.
        The lowest eye is still the smallest: RLM looks at settled levels, and at full speed the low ones suffer more ISI.`];
      if (!r.even) return [false, r.lock === MR_OFF.lock ? "" : "Switch the level correction on."];
      if (r.rlm >= .95 && r.lock <= MR_OFF.lock) return [false, `RLM is fixed, but the errors went the wrong way. The laser was placed for the uneven levels.`];
      return [false, r.rlm < .95 ? "RLM is still short." : `${eqBer(r.ber)}. Adjust the laser.`];
    },
  },
  {
    name: "Your design", start: { ...MR_OFF, mw: 3 }, knobs: ["kb", "kd", "radius", "lock", "mw", "even", "txpre", "txpost", "keep"],
    text: `Everything at once, with a receiver FFE of 1 pre-cursor, 1 main and 3 post-cursor taps. The buttons load the best design for one score at ${MR_LIMITS.mw} mW,
      among those that fit the channels, feed the lock loop and have ${MR_LIMITS.er} dB of extinction ratio. With level correction RLM is always 1, so its button loads the one of those with the fewest errors.`,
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
      if (mrPasses(r)) return r.mw <= MR_LIMITS.mw ? [true, `That is the least power that works here. ${mrSpent(r) > .02 ? "Your transmit taps left the rest of the ISI to the receiver."
        : `This transmitter does not need an FFE: at ${mrDb(r.tdecq)} of TDECQ, any side tap would cost more OMA than it wins back. The receiver does the equalizing.`}
        The button for TDECQ shows the other extreme: ${mrDb(mrRun(MR_PICKS[1][1]).tdecq)}, and a bit error rate of ${eqBer(mrRun(MR_PICKS[1][1]).ber)}.`]
        : [false, `Passes at ${r.mw} mW. Less will do.`];
      if (!mrSystem(r) || r.drop < MR_LIMITS.drop) return [false, "Start with what the system needs: channel spacing and light for the lock."];
      if (r.rlm < MR_LIMITS.rlm) return [false, "Switch the level correction on."];
      if (r.tdecq > MR_LIMITS.tdecq) return [false, "TDECQ wants less ISI: a little more coupling, or a laser further out."];
      return [false, "The bit error rate wants swing: less coupling, a laser closer in, or more light."];
    },
  },
];
const MR_POWERS = [.5, .75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3, 4];
const mrLeast = r => MR_POWERS.find(mw => mrRun({ ...r, mw }).ber <= MR_FEC);

// What the editor needs to build this design from example 46.
function mrDesign(r) {
  return { mw: r.mw, detune_pm: r.lock, kb: r.kb, kd: r.kd, radius: r.radius, loss_db_m: r.loss,
    ohms: r.wire ? MR_WIRE.ohms : 1e6 / (2 * Math.PI * r.ghz * mrJunction(r.radius)), wire: r.wire && MR_WIRE,   // with the junction, the driver's bandwidth
    ffe: [-2, -1, 1, 2].map(j => (r.tx.taps[r.tx.pre + j] || 0) / r.tx.taps[r.tx.pre]),   // against the main tap
    shifts: [r.levels[1] - 1 / 3, r.levels[2] - 2 / 3] };
}

// ---------------- plots ----------------
// The eye as probability: how often the signal passes each height at each instant, with its
// noise counted exactly instead of sampled. `sd(v)` is the noise at a height. One hue, brighter where likelier.
function mrDrawDensity(canvas, v, phase, [lo, hi], sd, eyes, soft) {
  const W = 320, H = 260, S = LAB_OSR, n = v.length, row = (hi - lo) / H, hits = new Float64Array(H), sum = new Float64Array(W * H);
  // the noise as a kernel for each height, whose weights add up to 1
  const kernels = Array.from({ length: H }, (_, i) => {
    const s = Math.max(sd(lo + (i + .5) * row) / row, .7), reach = Math.ceil(3.5 * s), k = Array.from({ length: 2 * reach + 1 }, (_, j) => Math.exp(-(((j - reach) / s) ** 2) / 2));
    const all = k.reduce((a, b) => a + b, 0);
    return { reach, k: k.map(x => x / all) };
  });
  for (let x = 0; x < W; x++) {
    hits.fill(0);
    for (let c = phase; c < n; c += S) {
      const at = (c - S + 2 * S * x / (W - 1) + n) % n, i = Math.floor(at), f = at - i;
      const h = (v[i] * (1 - f) + v[(i + 1) % n] * f - lo) / row - .5, j = Math.floor(h);
      if (j >= 0 && j < H - 1) { hits[j] += 1 - (h - j); hits[j + 1] += h - j; }
    }
    for (let i = 0; i < H; i++) if (hits[i]) {
      const { reach, k } = kernels[i];
      for (let j = Math.max(0, i - reach); j <= Math.min(H - 1, i + reach); j++) sum[j * W + x] += hits[i] * k[j - i + reach];
    }
  }
  const small = document.createElement("canvas"), top = sum.reduce((a, b) => Math.max(a, b), 0);
  small.width = W; small.height = H;
  const g = small.getContext("2d"), image = g.createImageData(W, H), stops = [[10, 14, 20], [20, 62, 104], [46, 124, 184], [104, 184, 226], [226, 244, 255]];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = (sum[y * W + x] / top) ** (soft ? .55 : 1) * 4, i = Math.min(3, Math.floor(u)), at = ((H - 1 - y) * W + x) * 4;
    for (let c = 0; c < 3; c++) image.data[at + c] = stops[i][c] + (stops[i + 1][c] - stops[i][c]) * (u - i);
    image.data[at + 3] = Math.min(1, u * 2) * 255;
  }
  g.putImageData(image, 0, 0);
  labDrawEye(canvas, [], 0, [lo, hi], "0,0,0", eyes, 0, small);
}

// The waveform on a TDECQ scope, after its reference FFE, and where that is read.
function mrScreen({ y, eq }) {
  if (!eq.room) return { at: mrCentre(y), out: y };
  const n = y.length, out = new Float64Array(n);
  eq.w.forEach((c, j) => { for (let i = 0; i < n; i++) out[i] += c * y[(i - (j - eq.main) * LAB_OSR + n) % n]; });
  return { at: eq.at, out };
}

function mrDrawEyes(q, r, bench) {
  const s = mrScope(r), S = LAB_OSR, N = MR_BITS.length, n = s.y.length;
  let at, out, cuts, noise;
  if (bench) {                           // a TDECQ scope adds hardly any noise
    ({ at, out } = mrScreen(s));
    cuts = [-1, 0, 1].map(e => labMean(s.y) + e * s.oma / 3);
    noise = () => .008 * s.oma;
  } else {
    const got = mrReceive(s, r.mw, { pre: r.rxpre, post: r.rxpost });
    ({ out, at } = got.eq);
    cuts = got.cuts;
    const level = [0, 1, 2, 3].map(l => labMean([...got.noise].filter((_, k) => MR_BITS[k] === l)));
    noise = v => { const u = Math.min(2.999, Math.max(0, (v - s.rest[0]) / s.oma * 3)), i = Math.floor(u); return level[i] + (level[i + 1] - level[i]) * (u - i); };
  }
  labDrawEye(q(".mr-light canvas"), s.light, ((Math.round(at) % S) + S) % S, [0, 1], "225,140,28", [], .1);
  const top = Array(4).fill(-Infinity), bottom = Array(4).fill(Infinity), mean = Array(4).fill(0);
  MR_BITS.forEach((b, k) => {
    const v = out[((Math.round(k * S + at) % n) + n) % n];
    mean[b] += v / N * 4;
    top[b] = Math.max(top[b], v); bottom[b] = Math.min(bottom[b], v);
  });
  const swing = mean[3] - mean[0], pad = (bench ? .3 : .24) * s.oma;
  mrDrawDensity(q(".mr-decide canvas"), out, ((at % S) + S) % S, [s.rest[0] - pad, s.rest[3] + pad], noise,
    cuts.map((cut, e) => {
      const open = (bottom[e + 1] - top[e]) / swing;
      return { open, top: bottom[e + 1], bottom: top[e], cut, label: labPct(open) + " of swing" };
    }), bench);
  q(".mr-decide figcaption").textContent = (bench ? "On the TDECQ scope, after its reference equalizer." : "At the receiver's decision, noise included.")
    + " Openings are without noise, as a share of the swing from level 0 to 3: 33% is perfect";
}

// The testbench as blocks: the signal's path, where each score is read, and the eyes on the way.
function mrDrawBench(svg, r) {
  const s = mrScope(r), got = mrReceive(s, r.mw, { pre: r.rxpre, post: r.rxpost }), S = LAB_OSR, n = s.light.length;
  const step = name => MR_CHAPTERS.findIndex(c => c.name === name) + 1;
  const box = (x, y, w, h, name, notes, tag) => `<rect class="mb-box${tag ? " mb-set" : ""}" x="${x}" y="${y}" width="${w}" height="${h}" rx="7"/>
    <text class="mb-name" x="${x + 12}" y="${y + 23}">${name}</text>${notes.map((t, i) => `<text x="${x + 12}" y="${y + 41 + 16 * i}">${t}</text>`).join("")}
    ${tag ? `<text class="mb-tag" x="${x + w - 10}" y="${y - 6}" text-anchor="end">step${String(tag).includes("and") ? "s" : ""} ${tag}</text>` : ""}`;
  const wire = (kind, d) => `<path class="mb-wire mb-${kind}" d="${d}" marker-end="url(#mb-${kind})"/>`;
  const eye = (kind, x, y, w, h, v, at, name) => {
    const lo = Math.min(...v), hi = Math.max(...v), Y = a => y + h - 8 - (a - lo) / (hi - lo) * (h - 16);
    let d = "";
    for (let k = 0; k < n; k += 2 * S) for (let i = 0; i <= 2 * S; i += 4)
      d += (i ? "L" : "M") + (x + i / 2 / S * w).toFixed(1) + " " + Y(v[(((Math.round(at) + k - S + i) % n) + n) % n]).toFixed(1);
    return `<rect class="mb-scope" x="${x}" y="${y}" width="${w}" height="${h}" rx="5"/><path class="mb-eye mb-${kind}" d="${d}"/><text x="${x}" y="${y + h + 16}">${name}</text>`;
  };
  const panel = (x, y, w, h, name) => `<rect class="mb-panel" x="${x}" y="${y}" width="${w}" height="${h}" rx="10"/><text class="mb-title" x="${x + 16}" y="${y + 26}">${name}</text>`;
  const score = (x, y, w, name, notes) => `<rect class="mb-score" x="${x}" y="${y}" width="${w}" height="74" rx="7"/><text class="mb-name" x="${x + 10}" y="${y + 22}">${name}</text>
    ${notes.map((t, i) => `<text x="${x + 10}" y="${y + 41 + 16 * i}">${t}</text>`).join("")}`;
  const screen = mrScreen(s);
  svg.innerHTML = `<defs>${["volt", "light", "loop"].map(k => `<marker id="mb-${k}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path class="mb-tip mb-${k}" d="M0 0L8 4L0 8z"/></marker>`).join("")}</defs>
    ${panel(0, 0, 446, 700, "Transmitter")}${panel(486, 0, 554, 336, "TDECQ scope, at the transmitter")}${panel(486, 364, 554, 336, "Link and receiver")}
    ${wire("volt", "M196 86H226")}${wire("volt", "M318 118V150")}${wire("volt", "M318 214V248")}${wire("volt", "M318 312V370")}
    ${wire("light", "M196 412H226")}${wire("light", "M410 412H466V146H502")}${wire("light", "M466 412V522H502")}<circle class="mb-node" cx="466" cy="412" r="4"/>
    ${wire("light", "M250 450V562H200")}${wire("loop", "M196 594H274V458")}${wire("loop", "M428 412V86H414")}
    ${box(16, 54, 180, 64, "PAM4 symbols", ["53 GBd, 2 bits each"])}
    ${box(230, 54, 180, 64, "Level correction", ["evens out the light"], step("Even levels"))}
    ${box(230, 154, 180, 60, "Transmit FFE", ["equalizes in advance"], step("Rescue the Tx eye"))}
    ${box(230, 252, 180, 60, "Driver", [`${MR_DRIVE.volts} V, ${r.ghz} GHz`])}
    ${eye("volt", 16, 214, 180, 116, s.drive, mrCentre(s.drive), "Voltage on the ring")}
    ${box(16, 374, 180, 76, "Laser", ["power, and distance", "from the notch"], `${step("Place the laser")} and ${step("Turn up the laser")}`)}
    ${box(230, 374, 180, 76, "Ring modulator", ["coupling and radius", "shape its notch"], `${step("Size the coupling")} and ${step("Fit the system")}`)}
    ${box(16, 544, 180, 76, "Lock loop", ["holds the ring on the", "laser, by its drop port"], step("Fit the system"))}
    ${eye("light", 290, 506, 138, 116, s.light, mrCentre(s.light), "Light leaving the ring")}
    ${box(506, 108, 144, 76, "Filter", [`${(.5e-9 / MR_DRIVE.ui).toFixed(1)} GHz, set by`, "the standard"])}${wire("volt", "M650 146H674")}
    ${box(678, 108, 144, 76, "Reference FFE", [`${MR_TAPS} taps, set by`, "the standard"])}${wire("volt", "M822 146H846")}
    ${eye("volt", 850, 88, 174, 116, screen.out, screen.at, "On the scope")}
    ${score(506, 246, 118, "RLM", ["how evenly the", "levels are spaced"])}${score(632, 246, 128, "Extinction ratio", ["level 3 divided", "by level 0"])}
    ${score(768, 246, 118, "OMA", ["swing from", "level 0 to 3"])}${score(894, 246, 130, "TDECQ", ["what the eye loses", "to a perfect one"])}
    ${box(506, 484, 108, 76, "Link", [`loses ${MR_MORE.link_db} dB`, "of the light"])}${wire("light", "M614 522H630")}
    ${box(634, 484, 116, 76, "Photodiode", ["and amplifier,", "add noise"])}${wire("volt", "M750 522H766")}
    ${box(770, 484, 116, 76, "Receive FFE", ["removes the", "ISI that is left"], step("Leave the rest to the Rx"))}${wire("volt", "M886 522H902")}
    ${eye("volt", 906, 464, 118, 116, got.eq.out, got.eq.at, "At the decision")}
    ${score(866, 612, 158, "Bit error rate", ["share of the bits that", "are decided wrong"])}`;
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

// The taps of both FFEs, in the order they reach the wire: pre-cursor taps, main tap, post-cursor taps.
function mrDrawTaps(svg, r, bench) {
  const X = j => 78 + j * 25;            // `j` symbols after the main tap
  const eq = bench && mrScope(r).eq;
  svg.innerHTML = [["Transmit FFE", r.tx, "in the driver"], bench ? ["Reference FFE", { pre: eq.main ?? 1, taps: eq.w }, "in the TDECQ scope"] : ["Receive FFE", r.rx, "after the photodiode"]].map(([name, { pre, taps }, where], row) => {
    const top = 6 + row * 118, base = top + 74, main = taps[pre], post = taps.length - 1 - pre, last = Math.max(post, 0);
    const Y = c => base - Math.max(-.5, Math.min(c / main, 1)) * 32;
    const group = (kind, from, to, text) => from > to ? "" : `<path class="mr-${kind}" d="M${X(from) - 10} ${top + 32}H${X(to) + 10}"/>`
      + `<text class="mr-${kind}" x="${kind === "pre" ? X(to) + 10 : X(from) - 10}" y="${top + 27}" text-anchor="${kind === "pre" ? "end" : "start"}">${text}</text>`;
    return `<text class="mr-name" x="0" y="${top + 8}">${name} <tspan>${where}${taps.length > 1 ? "" : ": off"}</tspan></text>
      ${group("pre", -pre, -1, `${pre} pre`)}${group("post", 1, last, `${post} post`)}
      <text class="mr-main" x="${X(0)}" y="${top + 27}" text-anchor="middle">main</text>
      <path class="rl-axis" d="M${X(-pre) - 12} ${base}H${X(last) + 12}"/>
      ${taps.map((c, i) => { const kind = i < pre ? "pre" : i > pre ? "post" : "main", x = X(i - pre);
        return `<path class="mr-tap mr-${kind}" d="M${x} ${base}V${Y(c)}"/><text x="${x}" y="${base + 26}" text-anchor="middle">${mrTap(c)}</text>`; }).join("")}`;
  }).join("");
}
const mrTap = c => { const t = Math.abs(c).toFixed(2); return +t ? (c < 0 ? "−" : "") + t.replace(/^0/, "") : "0"; };

// The scores against detuning, each with its best point marked. Runs that are not solved
// yet are left out. With `dotsOnly`, only what was tried shows, best points included.
const mrRows = mw => {
  const top = Math.round(10 * Math.log10(mw)) - 2, power = [[top - 8, top], [[top - 8, mrInt(top - 8)], [top, mrInt(top)]]];   // [dBm]
  return [
    ["RLM", r => r.rlm, [0, 1], [[0, "0"], [1, "1"]]],
    ["TDECQ (dB)", r => -r.tdecq, [-7, 1], [[-7, "7"], [0, "0"]]],
    ["Bit error rate", r => -Math.log10(r.ber), [1, 6], [[1, "10⁻¹"], [6, "10⁻⁶"]]],
    ["Extinction ratio (dB)", r => r.er, [0, 30], [[0, "0"], [30, "30"]]],
    ["OMA (dBm)", r => r.oma, ...power],
    ["OMA − TDECQ (dBm)", r => r.net, ...power],
  ];
};
const mrInt = x => x < 0 ? "−" + -x : String(x);
const MR_BY_LOCK = { at: r => r.lock, from: -160, to: 0, half: 2.5, ticks: [-160, -120, -80, -40, 0], text: mrInt, name: "Laser detuning (pm)", best: r => `best at ${mrPm(r.lock)}` };
const MR_BY_TAPS = { at: r => 100 * mrSpent(r), from: 0, to: 40, half: 0, ticks: [0, 10, 20, 30, 40], text: x => x + "%", name: "Drive spent on the transmit side taps", best: r => `best at ${Math.round(100 * mrSpent(r))}%` };
function mrDrawScores(svg, now, runs, { dotsOnly, all = MR_LOCKS.length, axis = MR_BY_LOCK, skip } = {}) {
  svg.innerHTML = mrRows(now.mw).map(([name, get, [lo, hi], ticks], i) => {
    if (name === skip) return "";
    const x0 = i < 3 ? 50 : 410, base = 88 + i % 3 * 88, X = x => x0 + (x - axis.from) / (axis.to - axis.from) * 290;
    const Y = r => base - Math.min(Math.max((get(r) - lo) / (hi - lo), 0), 1) * 70;
    const enough = r => r.er >= MR_LIMITS.er, byLock = axis === MR_BY_LOCK;
    const top = byLock ? (dotsOnly || runs.length === all) && mrBest(now, r => -get(r)) : runs.length === all && all > 1 && runs.filter(enough).reduce((a, b) => get(b) > get(a) ? b : a, runs[0]);
    const held = now.even && name === "RLM", best = !held && runs.includes(top) && top;
    const right = best && X(axis.at(best)) < x0 + 200;           // which side of the marker has room for its label
    // where the extinction ratio is too low: far detunings, or too much equalizing
    const low = dotsOnly ? [] : runs.filter(r => !enough(r)).map(axis.at), edge = low.length && (byLock ? [x0, X(Math.max(...low) + axis.half)] : [X(Math.min(...low)), x0 + 290]);
    return `${edge ? `<rect class="mr-low" x="${edge[0]}" y="${base - 70}" width="${edge[1] - edge[0]}" height="70"/>` : ""}<path class="rl-axis" d="M${x0} ${base - 70}V${base}H${x0 + 290}"/><text x="${x0 + 6}" y="${base - 73}">${name}</text>
      ${ticks.map(([v, t]) => `<text x="${x0 - 6}" y="${base - (v - lo) / (hi - lo) * 70 + 4}" text-anchor="end">${t}</text>`).join("")}
      ${dotsOnly ? runs.map(r => `<circle class="mr-try" cx="${X(axis.at(r))}" cy="${Y(r)}" r="3"/>`).join("")
        : `<path class="mr-curve" d="${runs.map((r, j) => (j ? "L" : "M") + X(axis.at(r)).toFixed(1) + " " + Y(r).toFixed(1)).join("")}"/>`}
      ${best ? `<path class="mr-best" d="M${X(axis.at(best))} ${Y(best)}V${base}"/><circle class="mr-best" cx="${X(axis.at(best))}" cy="${Y(best)}" r="7"/>
        <text class="mr-best" x="${X(axis.at(best)) + (right ? 10 : -10)}" y="${Y(best) > base - 20 ? Y(best) - 12 : base - 5}" text-anchor="${right ? "start" : "end"}">${axis.best(best)}</text>` : held ? `<text class="mr-best" x="${x0 + 10}" y="${base - 5}">held at 1 by level correction</text>` : ""}
      <circle class="mr-now" cx="${X(axis.at(now))}" cy="${Y(now)}" r="4"/>
      ${i % 3 < 2 && !(i === 1 && skip) ? "" : axis.ticks.map(p => `<text x="${X(p)}" y="${base + 17}" text-anchor="middle">${axis.text(p)}</text>`).join("") +
        `<text x="${x0 + 145}" y="${base + 34}" text-anchor="middle">${axis.name}</text>`}`;
  }).join("");
}

function initMrmLab(openInEditor) {
  let stage = null, job = 0, mine = null;

  function draw(s, q) {
    const r = s.now, c = MR_CHAPTERS[s.chapter];
    cancelAnimationFrame(job);
    q(".mr-bench").hidden = !c.figure;
    for (const part of [".rl-stats", ".rl-eyes", ".rl-plots"]) q(part).hidden = !!c.figure;
    if (c.figure) { q(".mr-taps").hidden = q(".mr-picks").hidden = true; return mrDrawBench(q(".mr-bench svg"), r); }
    const hide = c.hide && !s.met, tapsHere = !s.last && c.knobs.includes("keep");
    const stat = (name, value, note) => `<div><dt>${name}</dt><dd>${value}</dd><dd class="was">${note}</dd></div>`;
    q(".rl-stats").innerHTML =
      stat("RLM", mrRlm(r), "1 is evenly spaced") +
      stat("TDECQ", mrDb(r.tdecq), r.tdecq === Infinity ? "eye closed at the target error rate" : "lost against a perfect eye") +
      (c.bench ? "" : stat("Bit error rate", eqBer(r.ber), "at the receiver, estimated")) +
      stat("Extinction ratio", r.er.toFixed(1) + " dB", "between the outer levels") +
      stat("OMA", mrDbm(r.oma), "swing of the outer levels") +
      stat("OMA − TDECQ", mrDbm(r.net), "swing left after the penalty");
    mrDrawEyes(q, r, c.bench);
    mrDrawRing(q(".mr-ring svg"), r);
    // the taps take the ring's place where they are the subject, and sit beside the sliders at the end
    const taps = q(".mr-taps");
    if (tapsHere) q(".rl-plots").prepend(taps); else q(".rl-go").before(taps);
    taps.hidden = !tapsHere && !s.last;
    q(".mr-ring").hidden = tapsHere;
    q(".mr-sweep").textContent = tapsHere ? "Transmit FFE sweep, better is up" : `Detuning sweep${mrCount(r.tx) ? " with these transmit taps" : ""}, better is up`;
    mrDrawTaps(q(".mr-taps svg"), r, c.bench);
    q(".mr-picks").hidden = !s.last;
    if (s.last) {
      const rows = MR_PICKS.map(([name, o]) => [name, mrRun(o)]), loaded = rows.findIndex(([, x]) => x === r);
      if (loaded < 0) mine = r;            // what "Your design" brings back
      q(".mr-picks tbody").innerHTML = [...rows, ["Your design", mine || r]].map(([name, x], i) => `<tr class="${x === r ? "on" : ""}">
        <th><button data-pick="${i}" aria-pressed="${x === r}">${name}</button></th><td>${mrRlm(x)}</td><td>${mrDb(x.tdecq).replace(" dB", "")}</td><td>${mrDbm(x.net).replace(" dBm", "")}</td><td>${eqBer(x.ber)}</td></tr>`).join("");
    }
    const svg = q(".mr-scores svg");
    if (hide) return mrDrawScores(svg, r, [...s.tried], { dotsOnly: true });
    // solve the other designs a few at a time, so the sliders stay quick; training taps for each would be too slow
    const others = tapsHere ? mrPath(r).map(fixed => ({ ...r, fixed })) : MR_LOCKS.map(lock => ({ ...r, lock, fixed: r.tx }));
    const look = { all: others.length, ...tapsHere && { axis: MR_BY_TAPS }, ...c.bench && { skip: "Bit error rate" } }, done = [];
    const fill = () => {
      const until = performance.now() + 12;
      while (done.length < others.length && performance.now() < until) { const x = mrRun(others[done.length]); x.tdecq; done.push(x); }
      mrDrawScores(svg, r, done, look);
      if (done.length < others.length) job = requestAnimationFrame(fill);
    };
    fill();
  }

  const count = v => v ? String(v) : "none";
  const knobs = {
    kb: { label: "Bus coupling", values: [.03, .04, .05, .06, .07, .08, .09, .1, .12, .15, .2], show: mrShare },
    kd: { label: "Drop coupling", values: [0, .001, .002, .003, .004, .005, .0075, .01, .015, .02], show: v => v ? mrShare(v) : "none" },
    radius: { label: "Ring radius", values: [4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10], show: v => `${v} µm` },
    lock: { label: "Laser detuning", values: MR_LOCKS.toReversed(), show: mrPm },
    mw: { label: "Laser power", values: MR_POWERS, show: v => `${v} mW` },
    txpre: { label: "Transmit FFE: pre-cursor taps", values: [0, 1, 2], show: count },
    txpost: { label: "Transmit FFE: post-cursor taps", values: [0, 1, 2], show: count },
    rxpre: { label: "Receive FFE: pre-cursor taps", values: [0, 1, 2, 3], show: count },
    rxpost: { label: "Receive FFE: post-cursor taps", values: [0, 1, 2, 3, 4, 6, 8], show: count },
    keep: { label: "Balance TDECQ against OMA", values: [false, true] },
    even: { label: "Level correction", values: [false, true] },
  };
  return async () => {
    stage ||= labStage({
      id: "mrm-lab", title: "Designing a ring transmitter", chapters: MR_CHAPTERS, knobs, draw, run: mrRun,
      about: `This is example 46's ring: 53 GBd PAM4 at ${MR_DRIVE.volts} V and ${MR_RING.dl_dv_pm} pm/V, without jitter. The driver is slower than there, a single pole at ${MR_GHZ} GHz with the ring's junction as its load.
        The poor transmitter has ${MR_WIRE.ohms} Ω, a ${MR_WIRE.nh} nH bond wire and a ${MR_WIRE.pad_ff} fF pad instead. Your browser solves
        the ring's field equation for a 256-symbol pattern that holds every run of four symbols. The light agrees with the circuit solver within 0.6% of its swing. TDECQ follows IEEE
        802.3cd, with its 5-tap reference equalizer,
        whose largest tap must be at least ${MR_MAIN} and whose taps are chosen for the lowest TDECQ. The Eye tab agrees when its taps are set to TDECQ-optimal. It can still go a little below zero, when that equalizer averages noise
        away. RLM is that of the settled levels, and level correction is assumed to set them exactly. The bit error rate is estimated for a
        receiver behind ${MR_MORE.link_db} dB of loss, with ${MR_MORE.noise_a * 1e12} pA/√Hz of input noise, shot noise, ${(10 * Math.log10(MR_MORE.rin)).toFixed(0)} dB/Hz of laser noise and its own thresholds.
        That link, the bend loss (${Math.round((mrLoss(5) - mrLoss(7.5)) / 100)} dB/cm extra at 5 µm) and the heating are plausible values chosen for this lab, not measurements.
        Heat is worked out from the average light and the lock loop is assumed to cancel it. Two-photon absorption, which limits strong lasers, is left out.
        The transmit taps are tuned at the transmitter, for the lowest TDECQ or, balanced, for the highest OMA minus TDECQ, with an extinction ratio of ${MR_LIMITS.er} dB or more.
        The editor opens the transmitter and scores RLM and TDECQ. It leaves out the receiver and the heat.`,
      extra: `<figure class="mr-taps"><svg viewBox="0 0 300 232" role="img" aria-label="Pre-cursor, main and post-cursor taps of the transmit and receive FFE"></svg></figure>
        <div class="eq-solo mr-picks" hidden><table><thead><tr><th>Optimize for</th><th>RLM</th><th>TDECQ<br>dB</th><th>OMA − TDECQ<br>dBm</th><th>Bit error<br>rate</th></tr></thead><tbody></tbody></table></div>`,
      stage: `<figure class="mr-bench"><figcaption>The testbench <i class="k-volt">electrical</i> <i class="k-light">light</i> <i class="k-loop">feedback</i> <i class="k-set">yours to set, in the step shown</i></figcaption>
          <div><svg viewBox="-1 -1 1042 702" role="img" aria-label="Block diagram: a transmitter with driver, laser and ring feeds light to a TDECQ scope, which reads RLM, extinction ratio, OMA and TDECQ, and to a link and receiver, which gives the bit error rate"></svg></div></figure>
        <dl class="rl-stats"></dl>
        <div class="rl-eyes">
          <figure class="mr-light"><figcaption>Light leaving the ring, against the laser's</figcaption><div><canvas></canvas></div></figure>
          <figure class="mr-decide"><figcaption>At the receiver's decision. Openings are without noise, as a share of the swing from level 0 to 3: 33% is perfect</figcaption><div><canvas></canvas></div></figure>
        </div>
        <div class="rl-plots">
          <figure class="mr-ring"><figcaption>Light passed by the ring <i class="k-dot">symbols 0 to 3</i></figcaption>
            <svg viewBox="0 0 490 310" role="img" aria-label="Light passed by the ring against laser detuning, with the four symbols"></svg></figure>
          <figure class="mr-scores"><figcaption><span class="mr-sweep"></span> <i class="k-now">now</i> <i class="k-best">best</i> <i class="k-low">extinction ratio below ${MR_LIMITS.er} dB</i></figcaption>
            <svg viewBox="0 0 716 304" role="img" aria-label="RLM, TDECQ, bit error rate, extinction ratio, OMA and OMA minus TDECQ, swept, with the best point of each"></svg></figure>
        </div>`,
      edit: ({ now }) => openInEditor(mrDesign(now)),
    });
    stage.q(".rl-ask").after(stage.q(".mr-picks"));
    stage.q(".mr-picks").onclick = e => {
      const i = e.target.dataset.pick;
      if (i === undefined) return;
      const from = i < MR_PICKS.length ? MR_PICKS[i][1] : mine || stage.state().now;
      stage.go(Object.fromEntries(Object.keys(MR_OFF).map(k => [k, from[k]])));
      stage.q(`[data-pick="${i}"]`).focus();   // the row was drawn afresh
    };
    mine = null;
    stage.open();
  };
}
