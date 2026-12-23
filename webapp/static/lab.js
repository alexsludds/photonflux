// The guided experiments at the top of the Learn panel. Each opens a full-screen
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
    apply({ instances: i, wires }, s) {
      Object.assign(i.RING1.settings, { radius_um: s.radius, kappa2: s.kb, kappa2_drop: s.kd, loss_db_m: s.loss_db_m });
      i.RING1.settings.lambda_nm = i.LAS1.settings.wavelength_nm = i.RING1.settings.lambda_res_nm + s.detune_pm / 1000;
      i.LAS1.settings.power = s.mw / 1000;
      i.RD1.settings.R = s.ohms;
      if (s.wire) {                      // between the driver and the ring, a bond wire and its pad
        i.LB1 = { type: "inductor", x: 230, y: 10, rot: 0, settings: { L: s.wire.nh * 1e-9 } };
        i.CP1 = { type: "capacitor", x: 320, y: 38, rot: 90, settings: { C: s.wire.pad_ff * 1e-15 } };
        i.GND4 = { type: "ground", x: 330, y: 90, rot: 0, settings: {} };
        wires.splice(wires.findIndex(w => w.from === "RD1,p2"), 1, ...[["RD1,p2", "LB1,p1"], ["LB1,p2", "RING1,vp"], ["LB1,p2", "CP1,p1"], ["CP1,p2", "GND4,p1"]].map(([from, to]) => ({ from, to })));
      }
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
    title: "Understanding MLSD",
    help: "Push a link past its DFE, then rescue it with maximum-likelihood sequence detection (MLSD).",
    icon: "M4 8 L27 24 L50 40 L73 24 L96 56 M4 40 L27 56 L50 40 M27 24 L50 8 L73 24 M50 40 L73 56 L96 40",
    init: open => initMlsdLab(open),
    name: s => `PAM4 link, ${s.loss} dB trace, ${s.gbd} GBd`,
    apply(sch, s, doc) {
      for (const [id, settings] of Object.entries(s.parts)) Object.assign(sch.instances[id].settings, settings);
      labCases["13_ctle_copper_channel"].apply(sch, s);
      sch.instances.PAT1.settings.ui = 1e-9 / s.gbd;
      sch.globals = { ...sch.globals, baud: s.gbd * 1e9 };
      Object.assign(doc.analysis, { t_stop: 2048e-9 / s.gbd, points: 2048 * 9 });   // the solver returns at most 20,000 points
    },
    async show() {
      const shown = await labCases["13_ctle_copper_channel"].show();
      setHint("The editor has no MLSD block, so this shows the FFE, with the DFE if the design needs more. The run starts from rest, and this trace takes hundreds of symbols to settle, so its bit error rate reads higher than the lab's.");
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
};

function labDocument(doc, spec, design) {
  const d = structuredClone(doc);
  spec.apply(d.schematic, design, d);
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
