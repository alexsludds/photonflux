// The guided experiments listed in the Library. Each opens a full-screen lab
// (ring-lab.js, eq-lab.js, lock-lab.js) built on a Library example.
// "Open this design in the editor" applies the chosen design to that example
// and solves it live.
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
  spec.apply(d.schematic, design);
  d.schematic.notes = [];                // they describe the unmodified example
  return d;
}

function initLab() {
  const featured = $("lab-list"), search = $("library-search");

  async function openInEditor(id, design) {
    const spec = labCases[id], busy = () => {
      if ($("btn-run").hidden) setHint("Finish the current run before opening a design.", true);
      return $("btn-run").hidden;
    };
    try {
      if (busy()) return;
      const response = await fetch("/api/examples/" + id);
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
      if (!localStorage.getItem("photonflux_results_h")) $("results").style.height = "55vh";
      setResultsTab(pane);
      if (trace) { $("eye-trace").value = trace; renderEye(); }
    } catch (e) { setHint("Lab: " + e.message, true); }
  }
  const openers = Object.fromEntries(Object.entries(labCases).map(([id, spec]) => {
    const open = spec.init(design => openInEditor(id, design));
    return [id, () => open().catch(e => setHint("Lab: " + e.message, true))];
  }));

  function showLabs() {
    const words = search.value.toLowerCase().trim().split(/\s+/);
    featured.replaceChildren();
    for (const [id, spec] of Object.entries(labCases)) {
      const text = `guided experiments ${id} ${spec.title} ${spec.help}`.toLowerCase();
      if (!words.every(word => text.includes(word))) continue;
      if (!featured.childElementCount) {
        const heading = document.createElement("div");
        heading.className = "lib-group";
        heading.textContent = "Guided experiments";
        featured.append(heading);
      }
      const b = document.createElement("button");
      b.className = "lab-card";
      b.title = spec.help;
      b.innerHTML = `<svg viewBox="0 0 100 64" aria-hidden="true"><path d="${spec.icon}"/></svg>
        <span class="lib-title">${spec.title}</span>`;
      b.onclick = openers[id];
      featured.append(b);
    }
  }
  search.addEventListener("input", showLabs);
  search.addEventListener("keydown", e => { if (e.key === "Escape") showLabs(); });
  showLabs();
}
