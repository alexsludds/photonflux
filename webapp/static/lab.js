// The guided experiments listed in the library and the Learn panel. Each opens a full-screen
// lab (ring-lab.js, eq-lab.js, ...) built on a Library example, which is the key here unless
// `example` names it. "Open this design in the editor" applies the chosen design to that
// example and solves it live.
const labCases = {
  "45_mrm_tdec_sky130": {
    title: "Can SKY130 drive a ring at 53 GBd?",
    help: "Find the bottleneck, size the driver and place the laser.",
    icon: "M0 9 H24 Q40 9 50 31 T78 53 H100 M0 53 H24 Q40 53 50 31 T78 9 H100 M0 9 H100 M0 53 H100",
    init: open => initRingLab(open),
    name: ([width, pm]) => `53 GBd ring, ${width} µm, ${pm} pm`,
    apply({ instances: i }, [width, pm]) {
      i.MN1.settings.w_um = width;
      i.MP1.settings.w_um = 2 * width;
      i.RING1.settings.lambda_nm = i.LAS1.settings.wavelength_nm = 1310 + pm / 1000;
    },
    async show() {
      $("eye-skip").value = "4%";        // the lab's 8 UI of settling
      await runSim();
      return ["eye", "popt"];
    },
  },
  "46_mrm_pam4_tdecq": {
    title: "Designing a ring transmitter",
    help: "Coupling, size, laser and equalizer pull RLM, TDECQ and errors apart. Find a design that satisfies them all.",
    icon: "M0 56 H100 M50 8 A20 20 0 1 1 49.9 8 M18 4 H82 M12 20 V44 M6 38 L12 44 L18 38 M88 44 V20 M82 26 L88 20 L94 26",
    init: open => initMrmLab(open),
    name: s => `PAM4 ring, ${s.radius} µm, ${s.detune_pm} pm`,
    apply({ instances: i }, s) {
      Object.assign(i.RING1.settings, { radius_um: s.radius, kappa2: s.kb, kappa2_drop: s.kd, loss_db_m: s.loss_db_m });
      i.RING1.settings.lambda_nm = i.LAS1.settings.wavelength_nm = i.RING1.settings.lambda_res_nm + s.detune_pm / 1000;
      i.LAS1.settings.power = s.mw / 1000;
      i.RD1.settings.R = s.ohms;
      Object.assign(i.PRBS1.settings, { ffe_pre2: s.ffe[0], ffe_pre: s.ffe[1], ffe_post: s.ffe[2], ffe_post2: s.ffe[3], level1_shift: s.shifts[0], level2_shift: s.shifts[1], rj_ui: 0, sj_ui: 0, dj_ui: 0 });
    },
    async show() { await runSim(); return ["eye", "popt"]; },
  },
  "13_ctle_copper_channel": {
    title: "Reopening a PAM4 electrical eye with equalization",
    help: "Try a transmit FFE, a CTLE, a receive FFE and a DFE, then combine them on a harder trace.",
    icon: "M0 6 H100 M0 23 H100 M0 40 H100 M0 57 H100 M0 6 H22 L78 57 H100 M0 57 H22 L78 6 H100 M22 23 L78 40 M22 40 L78 23",
    init: open => initEqLab(open),
    name: s => `PAM4 link, ${s.loss} dB trace`,
    apply(sch, s) {
      const i = sch.instances;
      Object.assign(i.PAT1.settings, { mode: "pam4", ffe_post: s.post, rj_ui: 0, sj_ui: 0, dj_ui: 0 });
      i.CH1.settings.loss_db = s.loss;
      i.EQ1.settings.peaking_db = s.peaking;
      // The link report reads its noise and equalizers from blocks in the path.
      // It adds white noise at the sampler, with the rms the CTLE lets through.
      // Its range is fixed because the automatic one can clip the longest runs.
      const blocks = [["ADC1", "rx_adc", { n_bits: 12, vfs: 2, noise_rms: s.noise_rms, eq_timing: 1 }]];
      if (s.ffe > 1) blocks.push(["RXFFE1", "rx_ffe", { n_taps: s.ffe }]);
      if (s.dfe) blocks.push(["RXDFE1", "rx_dfe", { n_taps: s.dfe }]);
      const load = sch.wires.find(w => w.from === "EQ1,out");
      let from = "EQ1,out", x = i.EQ1.x;
      sch.wires.splice(sch.wires.indexOf(load), 1);
      for (const [id, type, settings] of blocks) {
        i[id] = { type, x: x += 160, y: i.EQ1.y, rot: 0, settings };
        sch.wires.push({ from, to: id + ",inp" });
        from = id + ",out";
      }
      sch.wires.push({ from, to: load.to });
      for (const id of ["RT1", "GNDE"]) i[id].x += x - i.EQ1.x;
    },
    async show() { await runSim(); return ["link"]; },
  },
  mlsd: {
    example: "13_ctle_copper_channel",
    title: "Beyond the DFE with MLSD",
    help: "Push a link past its DFE, then rescue it with maximum-likelihood sequence detection (MLSD).",
    icon: "M4 8 L27 24 L50 40 L73 24 L96 56 M4 40 L27 56 L50 40 M27 24 L50 8 L73 24 M50 40 L73 56 L96 40",
    init: open => initMlsdLab(open),
    name: s => `PAM4 link, ${s.loss} dB trace, ${s.gbd} GBd`,
    apply(sch, s) {
      labCases["13_ctle_copper_channel"].apply(sch, s);
      sch.instances.PAT1.settings.ui = 1e-9 / s.gbd;
      sch.globals = { ...sch.globals, baud: s.gbd * 1e9 };
    },
    async show() {
      const shown = await labCases["13_ctle_copper_channel"].show();
      setHint("The editor has no MLSD block, so this shows the FFE, with the DFE if the design needs more.");
      return shown;
    },
  },
  "58_ring_thermal_wander": {
    title: "Keeping a ring on its laser",
    help: "Heat, drift and a dimming laser pull a ring away. Build the controller that holds it.",
    icon: "M0 14 H34 Q46 14 50 50 Q54 14 66 14 H100 M50 4 V60 M22 34 H40 M34 28 L40 34 L34 40 M78 34 H60 M66 28 L60 34 L66 40",
    init: open => initLockLab(open),
    name: ({ mw }) => `53 GBd ring, held at ${+mw.toFixed(2)} mW`,
    apply(sch, { mw, res_nm }) {
      const i = sch.instances, twin = ["LASC", "GNDC", "COLD", "GNDB", "TC"];
      i.LASH.settings.power = mw / 1000;
      i.HOT.settings.lambda_res_nm = res_nm;
      i.PAT1.settings.sequence = "prbs";
      for (const id of twin) delete i[id];
      sch.wires = sch.wires.filter(w => ![w.from, w.to].some(end => twin.includes(end.split(",")[0])));
      sch.probes = sch.probes.filter(p => !twin.includes(p.at.split(",")[0]));
    },
    async show() { await runSim(); return ["eye"]; },
  },
  ft: {
    example: "13_ctle_copper_channel",
    title: "Cancelling reflections with floating taps",
    help: "Two pads echo 21 symbols late. Reach the echo with three movable taps instead of a row of fixed ones.",
    icon: "M4 52 H96 M10 52 V14 M18 52 V30 M26 52 V42 M34 52 V47 M66 52 V44 M74 52 V60 M82 52 V46 M58 26 V20 H90 V26",
    init: open => initFtLab(open),
    name: s => `PAM4 link, pads ${s.gap} mm apart`,
    apply(sch, s, analysis) {
      labCases["13_ctle_copper_channel"].apply(sch, { loss: 0, post: 0, peaking: s.peaking, noise_rms: s.noise_rms, ffe: s.taps, dfe: 0 });
      const i = sch.instances;
      Object.assign(i.PAT1.settings, { ui: s.ui, v0: -2 * s.volts, v1: 2 * s.volts, tr: s.ui * .5 });
      Object.assign(i.EQ1.settings, { f_p1: s.pole, fp2_mult: 2 });
      i.CH1 = { ...i.CH1, type: "s2p_channel", settings: { file: s.file, z0: 50, n_poles: 60 } };
      Object.assign(analysis, { t_stop: 4096 * s.ui, points: 65536 });
      sch.globals = { ...sch.globals, baud: 1 / s.ui };
    },
    async show() {
      const shown = await labCases["13_ctle_copper_channel"].show();
      setHint("The editor has no floating taps, so this FFE has a tap at every delay up to the last echo.");
      return shown;
    },
  },
  cdr: {
    example: "50_ami_serdes_link",
    title: "Designing a clock recovery loop",
    help: "Find the lock point, track a slow crystal and survive the jitter mask, a thousand symbols late.",
    icon: "M4 44 H16 V20 H28 V44 H40 V20 H52 V44 H64 V20 H76 V44 H88 V20 H96 M22 56 V50 M46 56 V50 M70 56 V50 M14 8 H86 M78 2 L86 8 L78 14",
    init: open => initCdrLab(open),
    name: s => `PAM4 receiver, Kp ${s.kp}`,
    apply(sch, s, analysis) {
      const i = sch.instances;
      Object.assign(i.TX1.settings, { mode: "pam4", ui: s.ui, tr: s.ui / 2, ami_params: "", v0: -.4, v1: .4, rj_ui: 0, sj_ui: 0, dj_ui: 0 });
      Object.assign(i.CH1.settings, { loss_db: +s.loss.toFixed(2), f_nyq: .5 / s.ui });
      i.RX1.settings = { model: "pf_rx", noise_rms: .03,
        ami_params: `ctle_mode=1 ctle_peaking_db=${s.peak} ctle_fp1=${s.pole} dfe_ntaps=${s.dfe ? 1 : 0} cdr_mode=${s.before ? 3 : 2} cdr_kp=${s.kp} cdr_ki=${s.ki}` };
      Object.assign(analysis, { t_stop: 8192 * s.ui, points: 65536 });
      sch.globals = { ...sch.globals, baud: 1 / s.ui };
    },
    async show() { await runSim(); return ["link"]; },
  },
  "59_tw_mzm_pam4_106g": {
    title: "Co-designing a traveling-wave modulator",
    help: "Impedance, velocity, loss and termination of a 106 GBd electrode, then the lock point that trades OMA for extinction ratio.",
    icon: "M0 32 H12 Q22 32 26 14 H74 Q78 32 88 32 H100 M12 32 Q22 32 26 50 H74 Q78 32 88 32 M26 22 H74 M26 42 H74 M34 22 V42 M42 22 V42 M50 22 V42 M58 22 V42 M66 22 V42",
    init: open => initTwLab(open),
    name: d => `106 GBd modulator, ${+(d.length_m * 1e3).toFixed(2)} mm`,
    apply({ instances: i }, d) {
      for (const id of ["PN_A", "PN_B"])
        Object.assign(i[id].settings, { length_m: d.length_m, z0_ohm: d.z0_ohm, n_rf: d.n_rf, rs_ohm_mm: d.rs_ohm_mm, loss_dB_cm: d.loss_dB_cm });
      const [level1_shift, level2_shift] = d.shifts;
      Object.assign(i.PA.settings, { v0: d.bias - d.volts, v1: d.bias + d.volts, level1_shift, level2_shift });
      Object.assign(i.PB.settings, { v0: d.bias + d.volts, v1: d.bias - d.volts, level1_shift, level2_shift });
      i.LAS.settings.power = d.laser;
      const { length_m, neff, wavelength_nm } = i.WG_A.settings;             // a quarter wave longer is quadrature
      i.WG_B.settings.length_m = length_m + (90 + d.lock) / 360 * wavelength_nm * 1e-9 / neff;
      i.RSA.settings.R = i.RSB.settings.R = d.rsrc;
      i.RTA.settings.R = i.RTB.settings.R = d.rterm;
      i.VT.settings.V = d.bias;
    },
    async show() { await runSim(); return ["eye", "ptx"]; },
  },
  "60_mpi_two_connectors": {
    title: "Optical multipath interference",
    help: "Reflections 50 dB down still close a PAM4 eye. Find out why, and write the connector limit.",
    icon: "M0 32 H100 M28 14 V50 M72 14 V50 M66 24 H34 L42 18 M34 24 L42 30 M34 42 H94 L86 36 M94 42 L86 48",
    init: open => initMpiLab(open),
    name: d => `Two connectors at ${d.refl} dB, ${d.metres} m apart`,
    apply({ instances: i }, d, analysis) {
      const span = 4 * (MP_LAMBDA * 1e9) ** 2 * 1e-9 / (2 * MP_N * d.metres);       // four fringes [nm]
      i.C1.settings.R = i.C2.settings.R = +(10 ** (d.refl / 10)).toPrecision(4);
      i.FIB.settings.length_m = d.metres;
      Object.assign(analysis, { start: 1310 - span / 2, stop: 1310 + span / 2 });
    },
    async show() {
      await runSim();
      setHint("This is the still picture: how one pair moves the power as the laser drifts. The editor does not add up the pairs or count errors.");
      return ["plots"];
    },
  },
  "61_coherent_two_lasers": {
    title: "Two lasers and a thousand kilometers",
    help: "Recover a 16-QAM carrier, undo 2,000 km of dispersion, and learn which laser must be the good one.",
    icon: "M11 12 h6 M14 9 v6 M35 12 h6 M38 9 v6 M59 12 h6 M62 9 v6 M11 32 h6 M14 29 v6 M35 32 h6 M38 29 v6 M59 32 h6 M62 29 v6 M11 52 h6 M14 49 v6 M35 52 h6 M38 49 v6 M59 52 h6 M62 49 v6 M76 14 A26 26 0 0 1 80 48 M90 44 L80 48 L78 37",
    init: open => initCohLab(open),
    name: d => `${d.baud / 1e9} GBd 16-QAM, two lasers`,
    apply(sch, d, analysis) {
      sch.instances.LTX.settings.linewidth_hz = d.tx;
      sch.instances.LO.settings.linewidth_hz = d.lo;
      sch.globals = { ...sch.globals, baud: d.baud };
      analysis.t_stop = 4096 / d.baud;
      analysis.noise.bw = 4 * d.baud;
    },
    async show() {
      await runSim();
      setHint("The editor's fiber cannot hold this much dispersion, so this circuit leaves it out. It shows the lasers, the modulator and the receiver.");
      return ["link"];
    },
  },
  vl: {
    example: "33_vernier_dual_ring",
    title: "Vernier ring laser",
    help: "Tune it, make it hop, and use the rings to narrow its line from 100 kHz to 200 Hz.",
    icon: "M4 54 H96 M30 34 m-17 0 a17 17 0 1 0 34 0 a17 17 0 1 0 -34 0 M68 32 m-19 0 a19 19 0 1 0 38 0 a19 19 0 1 0 -38 0 M4 12 H96",
    init: open => initVlLab(open),
    name: d => `Rings of ${VL_R1} and ${d.r2} µm`,
    apply({ instances: i }, d, analysis) {
      for (const [ring, radius] of [["R1", VL_R1], ["R2", d.r2]]) {
        const half = Math.PI * radius * 1e-6, waves = Math.round(2 * half * 2.4 / VL_LAMBDA);
        for (const id of ["C1", "C2"]) i[ring + id].settings.coupling = d.kappa;
        // the index that puts a line at 1310 nm
        for (const id of ["WA", "WB"]) Object.assign(i[ring + id].settings, { length_m: half, neff: waves * VL_LAMBDA / 2 / half, n_group: VL_NG, loss_dB_cm: VL_LOSS / 100 });
      }
      for (const id of ["TT1", "TX1", "TT2", "TX2", "TD"]) i[id].settings.return_loss_db = 80;
      Object.assign(analysis, { start: 1298, stop: 1322, points: 12001 });
    },
    async show() {
      await runSim();
      setHint("This is the laser's mirror, both rings in a row, swept over their combs. Example 37 puts such a pair in a loop with gain and lets it lase, which takes minutes.");
      return ["plots"];
    },
  },
};

// The labs that size SKY130 transistors draw their own schematic, so any example will do to start from.
const labFets = (build, name, tab = "plots") => ({
  example: "22_common_source_amp", name,
  apply: (...sheet) => build()(...sheet),
  async show() { await runSim(); return [tab]; },
});
Object.assign(labCases, {
  amp: {
    ...labFets(() => amBuild, d => `${d.name}, ${amUnit(d.amps, "A")}`),
    title: "One transistor, three amplifiers",
    help: "Common source, gate and drain: what each one is for, what it costs, and why the cascode stacks two.",
    icon: "M4 34 H12 M16 22 V46 M20 20 V48 M20 24 H28 V10 M20 44 H28 V56 M38 52 H46 M46 22 V46 M50 20 V48 M50 24 H58 V10 M50 44 H58 V56 M58 52 H38 M68 34 H76 M80 22 V46 M84 20 V48 M84 24 H92 V10 M84 44 H92 V56 M92 50 H98",
    init: open => initAmpLab(open),
  },
  gm: {
    ...labFets(() => gmBuild, d => `5 GHz amplifier, ${amUnit(d.amps, "A")}`),
    title: "Sizing by gm/ID",
    help: "Size an amplifier for speed, gain, noise and swing from device tables, and find where weak inversion stops paying.",
    icon: "M6 56 H96 M6 56 V6 M8 14 C36 14 42 18 54 34 S78 52 94 53 M8 53 C30 53 40 50 52 34 S72 14 94 12 M53 28 V56",
    init: open => initGmLab(open),
  },
  tia: {
    ...labFets(() => tiBuild, d => `TIA, ${d.w} µm and ${amOhm(d.rf)}`),
    title: "A quiet receiver front end",
    help: "Trade noise, bandwidth and group delay in a transimpedance amplifier, then let an equalizer change the answer.",
    icon: "M34 14 L70 32 L34 50 Z M6 32 H34 M70 32 H96 M22 32 V6 H82 V32 M44 6 l3 -4 l5 8 l5 -8 l5 8 l3 -4 M14 32 V44 M8 44 H20 M8 49 H20 M14 49 V58",
    init: open => initTiaLab(open),
  },
  drv: {
    ...labFets(() => drBuild, d => `Stacked driver, ${d.vh.toFixed(1)} V`),
    title: "Twice the supply",
    help: "Stack transistors to drive a ring modulator beyond the 1.8 V they can hold, and find the stress that a DC check misses.",
    icon: "M50 2 V8 H40 V20 H50 V24 H40 V36 H50 V28 M34 8 V20 M34 24 V36 M50 32 H72 M50 36 V40 H40 V52 H50 V60 M34 40 V52 M44 60 H56 M10 14 H34 M10 46 H34 M84 32 m-12 0 a12 12 0 1 0 24 0 a12 12 0 1 0 -24 0",
    init: open => initDrvLab(open),
  },
  da: {
    ...labFets(() => daBuild, d => `Distributed amplifier, ${d.n} cells`),
    title: "Transistors on a wave",
    help: "Hide transistor capacitance in two transmission lines and triple the bandwidth of SKY130, then find what it costs.",
    icon: "M4 12 H14 q0 -7 5 -7 t5 7 q0 -7 5 -7 t5 7 H48 q0 -7 5 -7 t5 7 q0 -7 5 -7 t5 7 H96 M4 54 H14 q0 -7 5 -7 t5 7 q0 -7 5 -7 t5 7 H48 q0 -7 5 -7 t5 7 q0 -7 5 -7 t5 7 H96 M42 12 V26 H34 M34 22 V38 M30 22 V38 M30 30 H26 V54 M34 34 H42 V42 M78 12 V26 H70 M70 22 V38 M66 22 V38 M66 30 H62 V54 M70 34 H78 V42",
    init: open => initDaLab(open),
  },
});

function labDocument(doc, spec, design) {
  const d = structuredClone(doc);
  spec.apply(d.schematic, design, d.analysis);
  d.schematic.notes = [];                // they describe the unmodified example
  return d;
}

const labCard = (id) => `<button type="button" class="lab-card" data-lab="${id}">
  <svg viewBox="0 0 100 64" aria-hidden="true"><path d="${labCases[id].icon}"/></svg>
  <span><b>${labCases[id].title}</b><small>${labCases[id].help}</small></span></button>`;
let openLab = () => {};

function initLab() {
  async function openInEditor(id, design) {
    const spec = labCases[id], busy = () => {
      if ($("btn-run").hidden) setHint("Finish the current run before opening a design.", true);
      return $("btn-run").hidden;
    };
    try {
      if (busy()) return;
      const response = await fetch("/api/examples/" + (spec.example || id));
      if (!response.ok) throw new Error("Example unavailable");
      const doc = await response.json();
      if (busy()) return;
      newTab();
      const tab = tabs[activeTab];
      tab.title = spec.name(design);
      loadDocument(labDocument(doc, spec, design));
      renderTabStrip();
      autosave();
      zoomToFit();
      const [pane, trace] = await spec.show();
      if (tab !== tabs[activeTab] || !lastResult?.ok) return;
      // The default dock squashes the plots. Keep a height the user chose.
      if (!localStorage.getItem("photonflux_results_h")) $("results").style.height = "55%";
      setResultsTab(pane);
      if (trace) { $("eye-trace").value = trace; renderEye(); }
    } catch (e) { setHint("Lab: " + e.message, true); }
  }
  const openers = Object.fromEntries(Object.entries(labCases).map(([id, spec]) => {
    const open = spec.init(design => openInEditor(id, design));
    return [id, () => open().catch(e => setHint("Lab: " + e.message, true))];
  }));

  openLab = (id) => openers[id]();
}
