// The 53 GBd ring challenge: a full-screen lab over a grid of saved solver runs
// (scripts/capture_ring_lab.py), so every eye redraws as the sliders move.

function rlUnpack(json) {
  const wave = ({ lo, hi, rows }) => rows.map(b64 => {
    const raw = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    return Float64Array.from(new Uint16Array(raw.buffer), q => lo + (hi - lo) * q / 4095);
  });
  const d = { ...json, vdrv: wave(json.vdrv), popt: wave(json.popt) };
  // resample to a whole number of points per UI, dropping the settling time
  const fold = v => {
    const n = Math.floor((v.length - 1) / d.samples_per_ui - d.settle_ui) * LAB_OSR;
    return Float64Array.from({ length: n }, (_, i) => {
      const at = (d.settle_ui + i / LAB_OSR) * d.samples_per_ui, j = Math.floor(at);
      return v[j] + (v[Math.min(j + 1, v.length - 1)] - v[j]) * (at - j);
    });
  };
  d.vdrv = d.vdrv.map(fold);
  d.popt = d.popt.map(fold);
  return d;
}

// Bits of the drive waveform, and the sampling phase that separates them best.
function rlBits(v) {
  let best = null;
  for (let ph = 0; ph < LAB_OSR; ph++) {
    const y = Array.from({ length: v.length / LAB_OSR }, (_, k) => v[k * LAB_OSR + ph]);
    const sorted = [...y].sort((a, b) => a - b), mid = (sorted[0] + sorted.at(-1)) / 2;
    // the widest gap in the middle half of the range splits the ones from the zeros
    let gap = 0, cut = mid;
    const reach = (sorted.at(-1) - sorted[0]) / 4;
    for (let i = 1; i < sorted.length; i++) {
      const c = (sorted[i] + sorted[i - 1]) / 2;
      if (sorted[i] - sorted[i - 1] > gap && Math.abs(c - mid) < reach) { gap = sorted[i] - sorted[i - 1]; cut = c; }
    }
    if (!best || gap > best.gap) best = { gap, bits: y.map(a => a > cut) };
  }
  return best.bits;
}

// Worst-case NRZ opening at the best sampling phase, given the bits that were
// sent: the gap between the lowest sample of the brighter bit and the highest
// of the darker one, as a fraction of the distance between their means. Zero or
// below means that no threshold separates them. `polarity` is -1 when a 1 is the
// darker bit. The waveform may trail the bits by up to one UI.
function rlEye(v, bits) {
  let best = null;
  for (let at = 0; at < 2 * LAB_OSR; at++) {
    const one = [], zero = [];
    for (let k = 0; k * LAB_OSR + at < v.length; k++) (bits[k] ? one : zero).push(v[k * LAB_OSR + at]);
    const polarity = labMean(one) >= labMean(zero) ? 1 : -1;
    const [up, down] = polarity > 0 ? [one, zero] : [zero, one];
    const top = Math.min(...up), bottom = Math.max(...down), hi = labMean(up), lo = labMean(down);
    if (!best || top - bottom > best.gap)
      best = { ph: at % LAB_OSR, polarity, gap: top - bottom, top, bottom, hi, lo, cut: (hi + lo) / 2,
        swing: hi - lo, open: (top - bottom) / (hi - lo) };
  }
  return best;
}

// Static through-port transmission of ring_mod.va at a detuning from resonance.
function rlRing(s) {
  const c = 2.99792458e8, circ = 2 * Math.PI * s.radius_um * 1e-6, vg = c / s.n_g;
  const loss = s.loss_db_m * Math.LN10 / 10 * vg / 2, couple = s.kappa2 * vg / (2 * circ);
  const w0 = 2 * Math.PI * c / (s.lambda_res_nm * 1e-9);
  return {
    fwhm_ghz: (loss + couple) / Math.PI / 1e9,
    through(pm) {
      const d = w0 * pm * 1e-3 / s.lambda_res_nm;
      return (d * d + (loss - couple) ** 2) / (d * d + (loss + couple) ** 2);
    },
  };
}

// Each chapter unlocks the knobs it is about. `goal` returns [met, message];
// messages quote the measured runs, so recapturing the grid keeps them true.
const RL_SPEC = { open: 0.55, swing: 0.35, er: 6 };
const rlPasses = r => r.open >= RL_SPEC.open && r.swing >= RL_SPEC.swing && r.er >= RL_SPEC.er;

const RL_CHAPTERS = [
  {
    name: "Find the bottleneck", start: { width: 7.5, pm: -30 }, knobs: [],
    text: `This is light leaving a microring, switched 53 billion times a second by an
      inverter in SKY130, an open 130 nm process. No threshold can reliably tell its ones from its zeros.`,
    ask: "What is holding the eye shut?",
    answers: [
      ["The ring stores light for too long", s => `Not this time. The ring's linewidth is
        ${rlData.ring.fwhm_ghz.toFixed(0)} GHz, which is quick enough for this data. Look earlier in the chain.`],
      ["The transistors are too weak", s => `Yes. The eye of the voltage reaching the ring is
        only ${labPct(s.now.drive.open)} open, before any light is involved.`, true],
      ["The laser is at the wrong wavelength", s => `The laser matters, and you will move it soon.
        But with this driver, no position gets past ${labPct(Math.max(...rlData.grid.filter(r => r.width === s.now.width)
          .map(r => r.open)))} open. Look earlier in the chain.`],
    ],
    goal: s => [s.answered, ""],
  },
  {
    name: "Turn up the drive", start: { width: 7.5, pm: -30 }, knobs: ["width"],
    text: `Wider transistors push more current into the ring's capacitance, so each edge finishes
      sooner. They also cost more energy on every bit.`,
    ask: "Widen the driver until the optical eye is at least 50% open.",
    goal(s) {
      const r = s.now, big = rlData.at(30, r.pm);
      return r.open < .5 ? [false, `${labPct(r.open)} open. Keep going.`] : [true, r.width === 30
        ? `${labPct(r.open)} open, at ${r.energy.toFixed(0)} fJ for every bit. Try backing off: how little drive gets you past 50%?`
        : `${labPct(r.open)} open for ${r.energy.toFixed(0)} fJ per bit. The widest driver reaches
          ${labPct(big.open)}, but uses ${(big.energy / r.energy).toFixed(1)}× the energy.`];
    },
  },
  {
    name: "Move the laser", start: { width: 20, pm: 40 }, knobs: ["pm"],
    text: `The drive voltage slides the ring's notch from side to side while the laser stays put. The
      light you get for a 0 and for a 1 is where the laser crosses each curve.`,
    ask: "This eye opens past 50% on either side of the notch. Find a laser position on each.",
    goal(s) {
      const hit = [1, -1].map(side => rlData.grid.some(r => r.width === s.now.width && s.tried.has(r)
        && r.open >= .5 && r.polarity === side));
      if (hit[0] && hit[1]) return [true, `Both found. On the red side the bits come out upside down: a high
        voltage now makes less light. A receiver can flip them back at no cost.`];
      if (hit[0] || hit[1]) return [false, `One found, on the ${hit[0] ? "blue" : "red"} side. Now cross the notch.`];
      return [false, s.now.open <= 0 ? `Closed. The closer together the two dots sit, the less a 0
        differs from a 1, however hard you drive.` : `${labPct(s.now.open)} open.`];
    },
  },
  {
    name: "Meet the spec", start: { width: 7.5, pm: -30 }, knobs: ["width", "pm"],
    text: "Now use both knobs. Every design you try is added to the map. You can also click the map to jump.",
    ask: "Meet all three targets with the least energy per bit.",
    spec: ({ now: r }) => [
      [r.open >= RL_SPEC.open, `Eye at least ${labPct(RL_SPEC.open)} open`, labPct(r.open)],
      [r.swing >= RL_SPEC.swing, `Swing of ${RL_SPEC.swing} mW or more`, labFloor(r.swing, 2)],
      [r.er >= RL_SPEC.er, `Extinction ratio of ${RL_SPEC.er} dB or more`, labFloor(r.er, 1)],
    ],
    goal(s) {
      const r = s.now, best = Math.min(...rlData.grid.filter(rlPasses).map(q => q.energy));
      if (!rlPasses(r)) return [false, ""];
      return r.energy > best ? [false, `Passes at ${r.energy.toFixed(0)} fJ per bit. A smaller driver can
        pass too, if the laser is in the right place.`]
        : [true, `That is the cheapest driver in this grid that passes: ${r.energy.toFixed(0)} fJ per bit.
          The widest one would use ${rlData.at(30, r.pm).energy.toFixed(0)} fJ. The full map is now open.`];
    },
  },
];

let rlData = null;                       // the unpacked grid, loaded once

async function rlLoad() {
  if (rlData) return rlData;
  const res = await fetch("/ring-lab.gz");
  if (!res.ok) throw new Error("its saved runs are missing");
  const text = await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).text();
  return rlData = rlGrid(rlUnpack(JSON.parse(text)));
}

// Measure every run up front. The driver waveform does not depend on the laser.
function rlGrid(d) {
  const bits = d.vdrv.map(rlBits), drives = d.vdrv.map((v, i) => rlEye(v, bits[i]));
  const grid = d.widths.flatMap((width, i) => d.detunings.map((pm, j) => {
    const light = d.popt[i * d.detunings.length + j], eye = rlEye(light, bits[i]);
    return { width, pm, light, eye, drive: { v: d.vdrv[i], ...drives[i] },
      open: eye.open, swing: eye.swing, er: 10 * Math.log10(eye.hi / eye.lo),
      energy: d.energy_fj[i][0] + d.energy_fj[i][1], polarity: eye.polarity };
  }));
  const parts = d.circuit.schematic.instances;
  return { ...d, grid, ring: rlRing(parts.RING1.settings), dl_dv: parts.RING1.settings.dl_dv_pm,
    vdd: parts.VDD1.settings.V,
    lightMax: d.popt.reduce((m, v) => v.reduce((a, b) => Math.max(a, b), m), 0),
    at: (width, pm) => grid.find(r => r.width === width && r.pm === pm) };
}

// Notch position for a 0 and a 1, and where the laser crosses each.
function rlDrawRing(svg, { now }) {
  const X = pm => 44 + (pm + 160) / 400 * 436, Y = t => 178 - t * 150;
  const { ring, dl_dv, vdd } = rlData, shift = [0, dl_dv * vdd];
  const curve = s => Array.from({ length: 201 }, (_, i) => -160 + 2 * i)
    .map((pm, i) => (i ? "L" : "M") + X(pm).toFixed(1) + " " + Y(ring.through(pm - s)).toFixed(1)).join("");
  const dots = shift.map(s => ring.through(now.pm - s));
  svg.innerHTML = `
    <path class="rl-axis" d="M44 28V178H480M40 28h4M40 103h4M40 178h4${[-100, 0, 100, 200].map(p => `M${X(p)} 178v4`).join("")}"/>
    ${[[1, "100%"], [.5, "50%"], [0, "0"]].map(([t, s]) => `<text x="36" y="${Y(t) + 4}" text-anchor="end">${s}</text>`).join("")}
    ${[-100, 0, 100, 200].map(p => `<text x="${X(p)}" y="195" text-anchor="middle">${p}</text>`).join("")}
    <text x="262" y="212" text-anchor="middle">Wavelength from the unbiased notch (pm)</text>
    <path class="rl-c0" d="${curve(shift[0])}"/><path class="rl-c1" d="${curve(shift[1])}"/>
    <path class="rl-laser" d="M${X(now.pm)} 20V178"/>
    <text class="rl-lit" x="${X(now.pm)}" y="14" text-anchor="middle">laser</text>
    <path class="rl-gap" d="M${X(now.pm)} ${Y(dots[0])}V${Y(dots[1])}"/>
    ${dots.map((t, i) => `<circle class="rl-d${i}" cx="${X(now.pm)}" cy="${Y(t)}" r="5"/>`).join("")}`;
}

function rlDrawMap(svg, s) {
  const lab = rlData;
  const cw = 436 / lab.detunings.length, ch = 150 / lab.widths.length;
  const cells = lab.grid.map(r => {
    const i = lab.widths.indexOf(r.width), j = lab.detunings.indexOf(r.pm);
    const x = 44 + j * cw, y = 178 - (i + 1) * ch, seen = s.found.has(r) || s.revealed;
    const open = Math.max(0, r.open);
    return `<g data-w="${r.width}" data-pm="${r.pm}"><title>${r.width} µm, ${r.pm} pm${seen
      ? `: ${labPct(open)} open, ${r.energy.toFixed(0)} fJ per bit` : ""}</title>
      <rect x="${x + 1}" y="${y + 1}" width="${cw - 2}" height="${ch - 2}" rx="2"
        class="${seen ? "seen" : ""}${r === s.now ? " now" : ""}"
        style="${seen ? `fill:color-mix(in srgb, var(--optical) ${Math.round(6 + 90 * open)}%, var(--raised))` : ""}"/>
      ${seen && s.last && rlPasses(r) ? `<circle cx="${x + cw / 2}" cy="${y + ch / 2}" r="3.2" class="rl-pass"/>` : ""}</g>`;
  });
  svg.innerHTML = cells.join("") +
    lab.widths.map((w, i) => `<text x="38" y="${178 - (i + .5) * ch + 4}" text-anchor="end">${w}</text>`).join("") +
    [-80, -40, 0, 40, 80, 120].map(p => `<text x="${44 + (lab.detunings.indexOf(p) + .5) * cw}" y="195" text-anchor="middle">${p}</text>`).join("") +
    `<text x="262" y="212" text-anchor="middle">Laser position (pm)</text><text x="44" y="16">Driver width (µm)</text>`;
}

function initRingLab(openInEditor) {
  let stage = null, shown = null, frame = 0;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const light = [0, 0];                  // optical axis [mW], set once the runs load

  function paint(q, w) {
    labDrawEye(q(".rl-drive canvas"), w.drive, w.dp, [-.8, 2.6], "80,165,215", w.run && [w.run.drive]);
    labDrawEye(q(".rl-light canvas"), w.light, w.lp, light, "225,140,28", w.run && [w.run.eye]);
  }
  // Glide between two solver runs. Only the end point is a simulated eye, so
  // measurements are drawn once it is reached.
  function morph(q, r) {
    cancelAnimationFrame(frame);
    const end = { drive: r.drive.v, light: r.light, dp: r.drive.ph, lp: r.eye.ph, run: r };
    const from = shown, t0 = performance.now();
    if (!from || calm.matches || from.run === r) return paint(q, shown = end);
    const turn = (a, b, f) => {
      const d = ((b - a + 1.5 * LAB_OSR) % LAB_OSR) - LAB_OSR / 2;   // the short way round
      return (a + d * f + LAB_OSR) % LAB_OSR;
    };
    const step = now => {
      const u = Math.min(1, Math.max(0, now - t0) / 240), f = u * u * (3 - 2 * u);
      const mix = (a, b) => a === b ? a : a.map((x, i) => x + (b[i] - x) * f);
      shown = u === 1 ? end : { drive: mix(from.drive, end.drive), light: mix(from.light, end.light),
        dp: turn(from.dp, end.dp, f), lp: turn(from.lp, end.lp, f) };
      paint(q, shown);
      if (u < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  }

  function draw(s, q) {
    const { now: r, base } = s;
    morph(q, r);
    q(".rl-drive").classList.toggle("quiz", s.chapter === 0 && !s.answered);
    q(".kp").hidden = !s.last;
    const stat = (name, value, was) => `<div><dt>${name}</dt><dd>${value}</dd>
      <dd class="was">${r === base ? "" : "started at " + was}</dd></div>`;
    q(".rl-stats").innerHTML =
      stat("Eye opening", labPct(r.open), labPct(base.open)) +
      stat("Optical swing", labFloor(r.swing, 2) + " mW", labFloor(base.swing, 2) + " mW") +
      stat("Extinction ratio", labFloor(r.er, 1) + " dB", labFloor(base.er, 1) + " dB") +
      stat("Driver energy", r.energy.toFixed(0) + " fJ/bit", base.energy.toFixed(0) + " fJ/bit");
    const ending = q(".rl-ending");
    ending.hidden = !(s.last && s.met);
    if (!ending.hidden) {
      const views = [...ending.querySelectorAll("figure")];
      [[base, "Where you started"], [r, "Where you finished"]].forEach(([run, name], i) => {
        labDrawEye(views[i].querySelector("canvas"), run.light, run.eye.ph, light, "225,140,28");
        views[i].querySelector("figcaption").textContent = `${name}: ${labPct(run.open)}`;
      });
    }
    rlDrawRing(q(".rl-ringplot svg"), s);
    rlDrawMap(q(".rl-map svg"), s);
  }

  return async () => {
    const data = await rlLoad();
    light[1] = data.lightMax * 1.04;
    shown = null;
    if (!stage) {
      stage = labStage({
        id: "ring-lab", title: "Can SKY130 drive a ring at 53 GBd?", chapters: RL_CHAPTERS, draw,
        about: `Every eye is a saved photonflux transient of example 45:
          BSIM4 SKY130 transistors at the typical corner, 1.8 V, a 1 mW laser and jittered random data. Openings are the
          worst case over 192 bits with no receiver filter or equalizer, so longer patterns would close them further.
          Energy covers the driver's supply and its gate charging. It leaves out the laser and ring tuning. The ring does
          not self-heat in this model.`,
        knobs: {
          width: { label: "Driver width", values: data.widths, show: v => `${v} µm` },
          pm: { label: "Laser position", values: data.detunings, show: v => `${v > 0 ? "+" : ""}${v} pm` },
        },
        extra: `<div class="rl-ending" hidden><figure><canvas></canvas><figcaption></figcaption></figure>
          <figure><canvas></canvas><figcaption></figcaption></figure></div>`,
        stage: `<dl class="rl-stats"></dl>
          <div class="rl-eyes">
            <figure class="rl-drive"><figcaption>Voltage on the ring</figcaption><div><canvas></canvas><p>Hidden until you answer</p></div></figure>
            <figure class="rl-light"><figcaption>Light leaving the ring</figcaption><div><canvas></canvas></div></figure>
          </div>
          <div class="rl-plots">
            <figure class="rl-ringplot"><figcaption>Ring transmission <i class="k0">at 0 V</i> <i class="k1">at ${data.vdd} V</i></figcaption>
              <svg viewBox="0 0 490 218" role="img" aria-label="Ring transmission at both drive voltages, with the laser position"></svg></figure>
            <figure class="rl-map"><figcaption>Eye opening of designs tried <i class="kp">meets the spec</i></figcaption>
              <svg viewBox="0 0 490 218" role="img" aria-label="Map of eye opening against driver width and laser position"></svg></figure>
          </div>`,
        run: ({ width, pm }) => data.at(width, pm),
        edit: ({ now }) => openInEditor([now.width, now.pm]),
      });
      stage.q(".rl-map svg").onclick = e => {
        const cell = e.target.closest("[data-w]");
        if (cell && stage.state().last) stage.go({ width: +cell.dataset.w, pm: +cell.dataset.pm });
      };
    }
    stage.open();
  };
}
