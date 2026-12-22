// The ring locking lab: a self-heating ring held on its laser line by a heater.
//
// Bits take 19 ps and a control loop takes milliseconds, so the two are solved
// apart. llTable steps the ring_mod_thermal field equation (webapp/longrun.py)
// through PRBS7 at each distance between resonance and laser. The optics are
// linear in laser power and quick next to every temperature, so those averages
// are all that llSim needs to follow heat, drift and the controller.

// Ring and drive of example 58's hot ring, with the drive's 53.125 GBd edges.
const LL_RING = { radius_um: 7.5, n_g: 4, loss_db_m: 7000, kappa2: .1, dl_dv_pm: 45, dl_dt_pm: 60,
  heat_frac: .7, rth_k_w: 4000, tau_th_s: 1e-7, lambda_nm: 1309.98 };
const LL_DRIVE = { v0: 0, v1: 2, tr: 1.13e-11, ui: 1 / 53.125e9 };

// Assumptions of this lab. Neither example 58 nor a foundry sets them.
const LL_SLOW = {
  heater_k_mw: 4,                        // ring temperature per heater power [K/mW]
  heater_tau: 5e-6,                      // heater time constant [s]
  heater_max: 8,                         // [mW]
  cold_pm: -1300,                        // resonance minus laser with everything off [pm]
  neighbour_tau: 2e-5,                   // heat from next door arrives this slowly [s]
  noise: .004,                           // monitor noise per reading, of the laser power
  tick: 2e-6,                            // controller period [s]
};
const LL_GRID = { lo: -1400, step: 8, n: 451 };   // resonance minus laser [pm]
const LL_DT = 2e-8, LL_END = 5e-3, LL_BIN = 1e-5;   // [s]
const LL_SEARCH = .04;                   // heater step while searching for the ring [mW]
const LL_TRIM = { ticks: 10, swing: .2, gain: .06 };   // "both": dither of the held power, per mW of heater dither
const LL_CLIMB = .3;                     // OMA slope to heater correction, at unit gain [mW^2]

const llBits = (() => {                  // PRBS7
  const b = Array(7).fill(1);
  while (b.length < 127) b.push(b.at(-7) ^ b.at(-6));
  return b;
})();

// Through-port light over one PRBS7 period, as a share of the laser power, with
// the undriven resonance `pm` to the red of the laser.
function llWave(pm, ring = LL_RING, drive = LL_DRIVE) {
  const c = 299792458, vg = c / ring.n_g, N = LAB_OSR, h = drive.ui / N;
  const loss = ring.loss_db_m * Math.LN10 / 10 * vg / 2;
  const couple = ring.kappa2 * vg / (4 * Math.PI * ring.radius_um * 1e-6), decay = loss + couple;
  const lam = ring.lambda_nm * 1e-9, edge = t => .5 - .5 * Math.cos(Math.PI * Math.min(1, Math.max(0, t / drive.tr + .5)));
  // each sample maps the field a to e*a + f; it depends on three bits only
  const maps = Array.from({ length: 8 }, (_, code) => {
    const [a, b, d] = [code >> 2, code >> 1 & 1, code & 1].map(bit => bit ? drive.v1 : drive.v0);
    return Array.from({ length: N }, (_, i) => {
      const u = (i + .5) * h, v = b + (a - b) * (1 - edge(u)) + (d - b) * edge(u - drive.ui);
      const w = -2 * Math.PI * c * (1 / lam - 1 / (lam + (pm + ring.dl_dv_pm * v) * 1e-12));
      const g = Math.exp(-decay * h), er = g * Math.cos(w * h), ei = g * Math.sin(w * h);
      // f = (e - 1) / (-decay + jw) * 2j * couple
      const m = 2 * couple / (decay * decay + w * w), x = er - 1;
      return [er, ei, m * (x * w + ei * decay), m * (ei * w - x * decay)];
    });
  });
  const out = new Float64Array(127 * N);
  let re = 0, im = 0;
  for (let k = -12; k < 127; k++) {      // 12 bits settle the field
    const bit = i => llBits[(i + 127) % 127];
    const map = maps[bit(k - 1) << 2 | bit(k) << 1 | bit(k + 1)];
    for (let i = 0; i < N; i++) {
      const [er, ei, fr, fi] = map[i], r = er * re - ei * im + fr;
      im = er * im + ei * re + fi;
      re = r;
      if (k >= 0) out[k * N + i] = (1 - im) ** 2 + re * re;
    }
  }
  return out;
}

// Worst-case opening of that light at the best sampling phase, as a share of
// the laser power. Zero or below is closed.
function llEye(v) {
  const N = LAB_OSR;
  let best = null;
  for (let ph = 0; ph < 2 * N; ph++) {
    let lo0 = 9, lo1 = 9, hi0 = -9, hi1 = -9, sum0 = 0, sum1 = 0;
    for (let k = 0, i = ph; k < 127; k++, i += N) {
      const y = v[i < v.length ? i : i - v.length];
      if (llBits[k]) { if (y < lo1) lo1 = y; if (y > hi1) hi1 = y; sum1 += y; }
      else { if (y < lo0) lo0 = y; if (y > hi0) hi0 = y; sum0 += y; }
    }
    const swing = sum1 / 64 - sum0 / 63, [top, bottom] = swing > 0 ? [lo1, hi0] : [lo0, hi1];
    if (!best || top - bottom > best.gap) best = { gap: top - bottom, ph: ph % N, top, bottom, oma: Math.abs(swing) };
  }
  return best;
}

// Mean light, eye opening and OMA against the distance to the laser.
function llTable(ring = LL_RING, drive = LL_DRIVE) {
  const { lo, step, n } = LL_GRID, t = { mean: new Float64Array(n), gap: new Float64Array(n), oma: new Float64Array(n) };
  for (let i = 0; i < n; i++) {
    const v = llWave(lo + i * step, ring, drive), eye = llEye(v);
    t.mean[i] = labMean(v);
    t.gap[i] = Math.max(0, eye.gap);
    t.oma[i] = eye.oma;
  }
  // operate on the red side of the laser, where self-heating is self-correcting
  let at = Math.ceil(-lo / step);
  for (let i = at; i < n; i++) if (t.gap[i] > t.gap[at]) at = i;
  return { ...t, best: lo + at * step, bestGap: t.gap[at] };
}

function llAt(row, pm) {
  const u = Math.min(LL_GRID.n - 1.000001, Math.max(0, (pm - LL_GRID.lo) / LL_GRID.step)), i = Math.floor(u);
  return row[i] + (row[i + 1] - row[i]) * (u - i);
}

// Kelvin of self-heating with the resonance held at pm.
const llSelf = (t, pm, mw) => LL_RING.rth_k_w * LL_RING.heat_frac * mw * 1e-3 * (1 - llAt(t.mean, pm));
// Heater power that parks the resonance at pm.
const llHeater = (t, pm, mw) => ((pm - LL_SLOW.cold_pm) / LL_RING.dl_dt_pm - llSelf(t, pm, mw)) / LL_SLOW.heater_k_mw;

// Follow the ring for LL_END seconds. Options:
//   mw          laser power
//   mode        "fixed", "sweep" (heater down, then up), "level" (hold the
//               monitor's mean power), "dither" (climb the OMA) or "both"
//               (hold the power, and climb the OMA with the power held)
//   gain        loop gain [mW per full-scale error, each controller step]
//   dither      dither amplitude [mW]
//   cold        start with the heater at its maximum and search downwards
//   drift       kelvin of ambient warming, from 10% to 90% of the run
//   dim         share of the laser power lost at 40% of the run
//   neighbour   kelvin that arrive from next door at 70% of the run
function llSim(t, o) {
  const S = LL_SLOW, R = LL_RING, { mean: means, gap: gaps, oma: omas } = t, { lo, step, n } = LL_GRID;
  const steps = Math.round(LL_END / LL_DT), bins = Math.round(LL_END / LL_BIN), perBin = steps / bins;
  const perTick = Math.round(S.tick / LL_DT), full = o.mw, perK = R.dl_dt_pm, cold = S.cold_pm;
  const [pmOut, lowOut, eyeOut, heaterOut, monitorOut] = Array.from({ length: 5 }, () => new Float64Array(bins));
  const relaxSelf = 1 - Math.exp(-LL_DT / R.tau_th_s), relaxHeat = 1 - Math.exp(-LL_DT / S.heater_tau);
  const relaxNext = 1 - Math.exp(-LL_DT / S.neighbour_tau), perMw = R.rth_k_w * R.heat_frac * 1e-3;
  const { drift = 0, dim = 0, neighbour = 0, mode, gain, dither } = o, sweep = mode === "sweep";
  let target = llAt(means, t.best), wait = 0, settled = 0;
  let base = sweep || o.cold ? S.heater_max : llHeater(t, t.best, full), sent = base;
  let heat = base * S.heater_k_mw, next = 0, self = perMw * full;
  let locked = o.cold ? null : 0, dark = 0, side = 1, plus = null, minus = null, sum = 0, omaSum = 0, seed = o.seed || 12345;
  const uniform = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const noise = () => S.noise * Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
  const limit = (x, room = 0) => Math.min(S.heater_max - room, Math.max(room, x));
  // Hotter, cooler, hotter: how much more OMA the hot side had. The middle reading
  // is compared with the mean of its neighbours, so that a fading laser cancels.
  const climb = oma => {
    let slope = 0;
    if (side > 0) {
      if (minus !== null) slope = (plus + oma) / 2 - minus;
      plus = oma;
    } else minus = oma;
    side = -side;
    return slope;
  };
  // a long idle first, settling on the hot branch
  for (let i = 0; i < 4000; i++) self += .05 * (llSelf(t, cold + perK * (heat + self), full) - self);

  for (let i = 0; i < steps; i++) {
    const f = i / steps, light = 1 - dim * Math.min(1, Math.max(0, (f - .4) / .02));
    const pm = cold + perK * (heat + next + self + drift * Math.min(1, Math.max(0, (f - .1) / .8)));
    const u = Math.min(n - 1.000001, Math.max(0, (pm - lo) / step)), j = Math.floor(u), w = u - j;
    const mean = means[j] + (means[j + 1] - means[j]) * w;
    self += relaxSelf * (perMw * full * light * (1 - mean) - self);
    heat += relaxHeat * (sent * S.heater_k_mw - heat);
    next += relaxNext * ((f >= .7 ? neighbour : 0) - next);

    const b = Math.floor(i / perBin), eye = gaps[j] + (gaps[j + 1] - gaps[j]) * w;
    if (i % perBin === 0 || eye < eyeOut[b]) { eyeOut[b] = eye; lowOut[b] = pm; }   // the worst in each bin
    pmOut[b] += pm / perBin;
    heaterOut[b] += sent / perBin;
    monitorOut[b] += mean * light / perBin;
    sum += mean * light / perTick;
    omaSum += (omas[j] + (omas[j + 1] - omas[j]) * w) * light / perTick;

    if ((i + 1) % perTick) continue;
    const read = sum + noise(), oma = omaSum + noise();
    sum = omaSum = 0;
    if (sweep) base = S.heater_max * Math.abs(1 - 2 * (i + 1) / steps);
    else if (locked === null) {          // cool until the ring bites
      dark = Math.max(dark, read);
      if (read < (target + dark) / 2) locked = (i + 1) * LL_DT;
      else base = limit(base - LL_SEARCH);
    } else if (mode === "level") base = limit(base + gain * (target - read));
    else if (mode === "both") {
      base = limit(base + gain * (target + side * dither * LL_TRIM.swing - read));
      // the first half of each step lets the fast loop follow, the second is averaged
      if (++wait > LL_TRIM.ticks / 2) settled += oma / (LL_TRIM.ticks / 2);
      if (wait === LL_TRIM.ticks) {
        target = Math.min(.9, Math.max(.1, target + LL_TRIM.gain * climb(settled) / dither));
        wait = settled = 0;
      }
    }
    else if (mode === "dither") base = limit(base + gain * LL_CLIMB * climb(oma) / dither, dither);
    sent = mode === "dither" && locked !== null ? base + side * dither : base;
  }
  return { pm: pmOut, low: lowOut, eye: eyeOut.map(x => x / t.bestGap), heater: heaterOut, monitor: monitorOut, bins, locked, options: o };
}

// ---------------- the lab ----------------
let llOptics = null;                     // the optical averages, worked out once
const llRuns = new Map();                // settings -> measured run
const LL_SETTLE = 2e-4;                  // time to pull in after the ring is found [s]
const llMin = (a, from = 0) => { let at = from; for (let i = from; i < a.length; i++) if (a[i] < a[at]) at = i; return at; };

function llRun(values) {
  const key = JSON.stringify(Object.entries(values).sort());
  if (llRuns.has(key)) return llRuns.get(key);
  const r = llSim(llOptics, values);
  r.from = values.cold && r.locked !== null ? Math.ceil((r.locked + LL_SETTLE) / LL_BIN) : 0;
  r.worstAt = llMin(r.eye, r.from);
  r.endAt = llMin(r.eye, Math.round(r.bins * .95));
  r.worst = r.eye[r.worstAt];
  r.end = r.eye[r.endAt];
  // the biggest leap of the resonance while the heater warms in a sweep, which can straddle two bins
  r.leap = 0;
  if (values.mode === "sweep") for (let i = r.bins / 2 + 2; i < r.bins; i++) r.leap = Math.max(r.leap, r.pm[i] - r.pm[i - 2]);
  llRuns.set(key, r);
  return r;
}

const LL_OFF = { mw: 3, mode: "fixed", gain: .2, dither: .1, cold: false, drift: 0, dim: 0, neighbour: 0 };
const LL_ALL = { cold: true, drift: 5, dim: .3, neighbour: 2 };
const LL_SPEC = { worst: .74, end: .95 };
const LL_GAINS = [.01, .02, .05, .1, .2, .5, 1, 2, 5, 10], LL_WIGGLES = [.02, .05, .1, .2, .4, .8];
const llPasses = r => r.worst >= LL_SPEC.worst && r.end >= LL_SPEC.end;

// Advice for the last chapter: try the settings next door and name the one that
// comes closest to the spec, if any beats this one.
function llHint({ options: o }) {
  const short = v => { const r = llRun(v); return Math.max(0, LL_SPEC.worst - r.worst) + Math.max(0, LL_SPEC.end - r.end); };
  const near = [["more gain", "gain", LL_GAINS, 1], ["less gain", "gain", LL_GAINS, -1],
    ["a bigger wiggle", "dither", LL_WIGGLES, 1], ["a smaller wiggle", "dither", LL_WIGGLES, -1]]
    .filter(([, knob]) => knob === "gain" || o.mode !== "level")
    .map(([name, knob, values, by]) => [name, knob, values[values.indexOf(o[knob]) + by]])
    .filter(([, , value]) => value !== undefined)
    .map(([name, knob, value]) => [name, short({ ...o, [knob]: value })]);
  const [name, miss] = near.reduce((a, b) => b[1] < a[1] ? b : a);
  return miss < short(o) - .005 ? name : null;
}

const LL_CHAPTERS = [
  {
    name: "Let it drift", start: LL_OFF, knobs: ["drift"],
    text: `A microring only modulates light when its resonance sits next to the laser. A heater under
      the ring put it there. Now the chip around it warms up, and nobody adjusts the heater.`,
    ask: "Warm the chip until the eye shrinks to half its best.",
    goal: ({ now: r }) => r.end > .5
      ? [false, r.options.drift ? `${labPct(r.end)} of the best eye is left. Keep warming.` : ""]
      : [true, `${r.options.drift} K was enough. Chips in service see tens of kelvin, so a ring needs something that keeps adjusting its heater.`],
  },
  {
    name: "Find the ring", start: { ...LL_OFF, mode: "sweep" }, knobs: ["mw"],
    text: `First the controller has to find the resonance. Here the heater sweeps from hot to cold and
      back while a photodiode watches the average light passing the ring. The two directions disagree.
      Try less laser power.`,
    ask: "Why do the two sweeps differ?",
    answers: [
      ["The heater is slow to respond", () => `Not here. The heater settles in ${LL_SLOW.heater_tau * 1e6} µs and each sweep takes
        ${LL_END / 2 * 1e3} ms. Watch what the laser power does.`],
      ["The light itself heats the ring", ({ now: r }) => `Yes. Light the ring absorbs warms it, which moves the resonance, which changes how much
        it absorbs. At 3 mW a warming ring leaps ${llRun({ ...r.options, mw: 3 }).leap.toFixed(0)} pm in one go. On the red side of
        the laser this feedback steadies the ring instead, so the next steps work there.`, true],
      ["The photodiode is noisy", () => "Noise would look the same in both directions. Watch what the laser power does."],
    ],
    goal: s => [s.answered, ""],
  },
  {
    name: "Close the loop", start: { ...LL_OFF, mode: "level", gain: .01, drift: 10 }, knobs: ["gain"],
    text: `The controller now remembers how much light passed the ring when the eye was best, and nudges the
      heater to hold that level. The gain sets how hard it nudges. The chip warms by 10 K.`,
    ask: "Keep the eye above 98% of its best for the whole run. Then see what too much gain does.",
    goal(s) {
      const held = [...s.tried].some(r => r.worst >= .98), lost = [...s.tried].some(r => r.worst < .5);
      if (held && lost) return [true, `Both found. Every correction takes time to reach the ring. A controller that pushes too hard
        overshoots before it sees the effect, until it throws the ring off the laser.`];
      if (held) return [false, "It holds. Now keep raising the gain."];
      return [false, s.now.worst < .5 ? "It lost the ring. Back off." : `It falls to ${labPct(s.now.worst)}. The heater trails the drift.`];
    },
  },
  {
    name: "Dim the laser", start: { ...LL_OFF, mode: "level", dim: .4 }, knobs: ["gain"],
    text: `Same controller, no drift. This time the laser loses 40% of its power partway through, as lasers do
      when they age. The controller settles again, but at a smaller eye.`,
    ask: "Why does the eye not come back?",
    answers: [
      ["The gain is too low", ({ now: r }) => r.end < .5 ? "No. This much gain has thrown the ring off the laser. Turn it down and look again."
        : "Try it. More gain gets it to the same wrong place sooner, until it is enough to lose the ring."],
      ["It is holding the wrong level", () => `Yes. Less light is now the right answer, but the controller still wants the old amount. It
        slides the ring away from the laser until enough light gets past. A stored target cannot tell a dimmer laser from a drifting ring.`, true],
      ["The heater ran out of range", ({ now: r }) => r.end < .5 ? "Not until the gain got this high and threw the ring off. Turn it down and look again."
        : `It has room to spare: ${r.heater.at(-1).toFixed(1)} of ${LL_SLOW.heater_max} mW.`],
    ],
    goal: s => [s.answered, ""],
  },
  {
    name: "Chase the eye", start: { ...LL_OFF, mode: "dither", gain: .02, dither: .02, dim: .4 }, knobs: ["gain", "dither"],
    text: `So stop storing a target. Wiggle the heater a little, measure the modulation (OMA) on each side, and step
      toward the bigger one. That works at any laser power. A small wiggle drowns in noise and a big one shakes the eye.`,
    ask: "Finish the run with at least 95% of the best eye.",
    goal({ now: r }) {
      if (r.end < .95) return [false, `${labPct(r.end)} at the end.`];
      return [true, `Back to ${labPct(r.end)} with the laser still dim. But look at the dip to ${labPct(r.worst)} on the way: this
        controller is accurate and slow.`];
    },
  },
  {
    name: "Survive it all", start: { ...LL_OFF, ...LL_ALL, mode: "level" }, knobs: ["mode", "gain", "dither"],
    text: `Cold start, 5 K of warming, a laser that dims by 30%, then a neighbouring ring that switches on and adds
      2 K. The third controller does both jobs: a fast loop holds the light level while a slow wiggle keeps correcting which level to hold.`,
    ask: "Meet both targets.",
    spec: ({ now: r }) => [
      [r.worst >= LL_SPEC.worst, `Never below ${labPct(LL_SPEC.worst)}, from ${LL_SETTLE * 1e3} ms after lock`, labPct(r.worst)],
      [r.end >= LL_SPEC.end, `At least ${labPct(LL_SPEC.end)} at the end`, labPct(r.end)],
    ],
    goal({ now: r }) {
      if (llPasses(r)) return [true, "Held through all of it. The fast loop catches the shocks and the slow one removes the error it leaves."];
      const hint = llHint(r);
      if (hint) return [false, `Try ${hint}.`];
      if (r.end < .5) return [false, "It lost the ring. Use far less gain."];
      return [false, { level: "Settings next to this one do little or no better. This controller recovers quickly, but settles in the wrong place once the laser dims.",
        dither: "Settings next to this one do little or no better. This controller finds the right place, but too slowly for the shocks.",
        both: "Settings next to this one do little or no better. Try a different part of the range." }[r.options.mode]];
    },
  },
];

// Axes shared by the three plots. x runs 0..1 over the run.
const llX = u => 48 + u * 272, llLine = (a, Y, X = (_, i) => llX((i + .5) / a.length)) =>
  Array.from(a, (v, i) => (i ? "L" : "M") + X(v, i).toFixed(1) + " " + Y(v).toFixed(1)).join("");
const llTimes = () => [0, .2, .4, .6, .8, 1].map(u => `<text x="${llX(u)}" y="195" text-anchor="middle">${+(u * LL_END * 1e3).toFixed(1)}</text>`).join("") +
  '<text x="184" y="212" text-anchor="middle">Time (ms)</text>';
const llTicks = (Y, ticks) => ticks.map(([v, s]) => `<text x="42" y="${Y(v) + 4}" text-anchor="end">${s}</text>`).join("");
const LL_AXIS = '<path class="rl-axis" d="M48 28V178H320"/>';
// When something happens to the ring, as a share of the run.
function llEvents({ dim, neighbour, cold }, locked) {
  return [cold && locked && [locked / LL_END, "locked"], dim && [.4, "laser dims"], neighbour && [.7, "neighbour on"]].filter(Boolean)
    .map(([u, s], i) => `<path class="ll-event" d="M${llX(u)} 28V178"/><text x="${llX(u)}" y="${i % 2 ? 12 : 24}" text-anchor="middle">${s}</text>`).join("");
}

function llDrawPlace(svg, r) {
  const Y = pm => 103 - Math.max(-300, Math.min(300, pm)) / 300 * 75;
  svg.innerHTML = `${LL_AXIS}${llTicks(Y, [[300, "+300"], [0, "0"], [-300, "−300"]])}${llTimes()}
    <path class="rl-laser" d="M48 ${Y(0)}H320"/><path class="ll-best" d="M48 ${Y(llOptics.best)}H320"/>
    ${llEvents(r.options, r.locked)}<path class="ll-now" d="${llLine(r.pm, Y)}"/>`;
}
function llDrawEye(svg, r) {
  const Y = e => 178 - e * 146;
  svg.innerHTML = `${LL_AXIS}${llTicks(Y, [[1, "100%"], [.5, "50%"], [0, "0"]])}${llTimes()}
    ${llEvents(r.options, r.locked)}<path class="ll-light" d="${llLine(r.eye, Y)}"/>
    <circle class="ll-worst" cx="${llX((r.worstAt + .5) / r.bins)}" cy="${Y(r.worst)}" r="4.5"/>`;
}
function llDrawHeater(svg, r) {
  const top = LL_SLOW.heater_max, Y = h => 178 - h / top * 146;
  svg.innerHTML = `${LL_AXIS}${llTicks(Y, [[top, top], [top / 2, top / 2], [0, "0"]])}${llTimes()}
    ${llEvents(r.options, r.locked)}<path class="ll-heat" d="${llLine(r.heater, Y)}"/>`;
}
function llDrawSweep(svg, r) {
  const Y = m => 178 - m * 146, X = i => llX(r.heater[i] / LL_SLOW.heater_max), half = r.bins / 2;
  const trace = (from, to) => llLine(r.monitor.slice(from, to), Y, (_, i) => X(from + i));
  svg.innerHTML = `${LL_AXIS}${llTicks(Y, [[1, "100%"], [.5, "50%"], [0, "0"]])}
    ${[0, 2, 4, 6, 8].map(h => `<text x="${llX(h / 8)}" y="195" text-anchor="middle">${h}</text>`).join("")}
    <text x="184" y="212" text-anchor="middle">Heater power (mW)</text>
    <path class="ll-cool" d="${trace(0, half)}"/><path class="ll-heat" d="${trace(half, r.bins)}"/>`;
}

// What the editor needs to put example 58's hot ring where this run ended: the
// heater, the drift and the neighbour all fold into its cold resonance.
function llDesign(r) {
  const { mw, dim } = r.options, left = mw * (1 - dim), pm = r.pm.at(-1);
  return { mw: left, res_nm: LL_RING.lambda_nm + (pm - LL_RING.dl_dt_pm * llSelf(llOptics, pm, left)) / 1000 };
}

function initLockLab(openInEditor) {
  let stage = null;

  function draw(s, q) {
    const r = s.now, o = r.options, sweep = o.mode === "sweep";
    // a sweep passes every place, so its eyes and averages say nothing
    q(".rl-stats").hidden = q(".rl-eyes").hidden = q(".ll-eye").hidden = q(".ll-heater").hidden = sweep;
    q(".ll-sweep").hidden = !sweep;
    q(".rl-stage").classList.toggle("ll-sweeping", sweep);
    const stat = (name, value, note) => `<div><dt>${name}</dt><dd>${value}</dd><dd class="was">${note}</dd></div>`;
    const off = r.pm.at(-1);
    q(".rl-stats").innerHTML =
      stat("Worst eye", labPct(r.worst), o.cold ? `of the best, from ${LL_SETTLE * 1e3} ms after lock` : "of the best possible") +
      stat("Eye at the end", labPct(r.end), "worst of the last 5%") +
      stat("Resonance", `${off < 0 ? "−" : "+"}${Math.abs(off).toFixed(0)} pm`, `from the laser at the end, best is +${llOptics.best}`) +
      stat("Heater", r.heater.at(-1).toFixed(1) + " mW", "at the end");
    llDrawPlace(q(".ll-place svg"), r);
    if (sweep) return llDrawSweep(q(".ll-sweep svg"), r);
    llDrawEye(q(".ll-eye svg"), r);
    llDrawHeater(q(".ll-heater svg"), r);
    for (const [name, at] of [["worst", r.worstAt], ["end", r.endAt]]) {
      const lit = 1 - o.dim * Math.min(1, Math.max(0, ((at + .5) / r.bins - .4) / .02));
      const v = llWave(r.low[at]).map(x => x * o.mw * lit), e = llEye(v);
      labDrawEye(q(`.ll-${name} canvas`), v, e.ph, [0, 3.1], "225,140,28",
        [{ top: e.top, bottom: e.bottom, open: r.eye[at], cut: (e.top + e.bottom) / 2, label: labPct(r.eye[at]) + " of best" }]);
      q(`.ll-${name} figcaption`).textContent = `${name === "worst" ? "Eye at its worst" : "Eye at the end"}, ${((at + .5) * LL_BIN * 1e3).toFixed(1)} ms`;
    }
  }

  const knobs = {
    drift: { label: "Chip warms by", values: [0, 1, 2, 3, 4, 5, 6, 8, 10], show: v => `${v} K` },
    mw: { label: "Laser power", values: [.5, 1, 1.5, 2, 2.5, 3], show: v => `${v} mW` },
    mode: { label: "Controller", values: ["level", "dither", "both"], show: v => ({ level: "Hold the light", dither: "Chase the eye", both: "Both" })[v] },
    gain: { label: "Gain", values: LL_GAINS, show: v => `${v}` },
    dither: { label: "Wiggle", values: LL_WIGGLES, show: v => `±${v} mW` },
  };
  return async () => {
    llOptics ||= llTable();
    stage ||= labStage({
      id: "lock-lab", title: "Keeping a ring on its laser", chapters: LL_CHAPTERS, knobs, draw, run: llRun,
      about: `This is example 58's self-heating ring at 53 GBd, solved live in your browser. The optics are averaged over a PRBS7
        pattern at every distance from the laser, and those averages drive the temperatures and the controller. Eyes are the worst case over that
        pattern with no noise, receiver or equalizer, as a share of the best eye at the same laser power. The run is sped up: real
        chips drift over seconds, which is easier to follow. The heater (${LL_SLOW.heater_k_mw} K/mW, ${LL_SLOW.heater_tau * 1e6} µs), the monitor noise
        (${LL_SLOW.noise * 100}% of the laser power per reading), the neighbour's heat and the controller's ${LL_SLOW.tick * 1e6} µs period are plausible values chosen for
        this lab, not measurements. The monitor taps the light after the ring and costs no loss here. The data's slower wander, which
        example 58 shows, is left out. The wiggle of the combined controller moves the light level it holds, in proportion to the slider.
        The editor opens the ring where the run ended. It does not include the controller.`,
      stage: `<dl class="rl-stats"></dl>
        <div class="rl-eyes">
          <figure class="ll-worst"><figcaption></figcaption><div><canvas></canvas></div></figure>
          <figure class="ll-end"><figcaption></figcaption><div><canvas></canvas></div></figure>
        </div>
        <div class="rl-plots">
          <figure class="ll-place"><figcaption>Resonance from laser (pm) <i class="k-laser">laser</i> <i class="k-best">best eye</i></figcaption>
            <svg viewBox="0 0 334 218" role="img" aria-label="Distance from the resonance to the laser over time"></svg></figure>
          <figure class="ll-eye"><figcaption>Eye, of the best possible</figcaption>
            <svg viewBox="0 0 334 218" role="img" aria-label="Eye opening over time"></svg></figure>
          <figure class="ll-heater"><figcaption>Heater power (mW)</figcaption>
            <svg viewBox="0 0 334 218" role="img" aria-label="Heater power over time"></svg></figure>
          <figure class="ll-sweep"><figcaption>Light passing the ring <i class="k-cool">cooling</i> <i class="k-heat">warming</i></figcaption>
            <svg viewBox="0 0 334 218" role="img" aria-label="Average light passing the ring against heater power, in both directions"></svg></figure>
        </div>`,
      edit: ({ now }) => openInEditor(llDesign(now)),
    });
    stage.open();
  };
}
