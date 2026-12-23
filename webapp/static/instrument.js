// Schematic measurements. Keep result payloads separate from editable geometry.
function instrumentNets(sch, result) {
  const parent = new Map(), signals = new Map();
  function root(p) {
    while (parent.has(p)) p = parent.get(p);
    return p;
  }
  for (const w of sch.wires) {
    const a = root(w.from), b = root(w.to);
    if (a !== b) parent.set(b, a);
  }
  const traces = result?.kind === "op" ? result.rows :
    result?.kind === "transient" ? result.traces : [];
  for (const p of sch.probes) {
    const tr = traces?.find(t => (t.probe || t.name) === p.name && ["V", "mW"].includes(t.unit));
    if (tr) signals.set(root(p.at), tr);
  }
  for (const [id, i] of Object.entries(sch.instances)) {
    if (i.type === "ground") signals.set(root(id + ",p1"), {value: 0, unit: "V"});
  }
  return p => signals.get(root(p));
}

// Through-port response at zero bias, as in models/optical_field/ring_mod.va.
function instrumentRing(p) {
  const c = 299792458, vg = c / p.n_g;
  const coupling = p.kappa2 * vg / (4 * Math.PI * p.radius_um * 1e-6);
  const drop = (p.kappa2_drop || 0) * vg / (4 * Math.PI * p.radius_um * 1e-6);
  const decay = coupling + drop + vg * p.loss_db_m * Math.LN10 / 20;
  const width = decay / Math.PI * p.lambda_res_nm ** 2 * 1e-6 / c; // FWHM in pm
  const floor = (1 - 2 * coupling / decay) ** 2;
  function transmission(pm) {
    const v = 2 * pm / width * p.lambda_res_nm / (p.lambda_res_nm + pm / 1000);
    return (floor + v * v) / (1 + v * v);
  }
  return {width, transmission};
}

// Fold the tail of a record at the document baud. A path break every two UIs
// prevents drawing a spurious diagonal across the eye.
function instrumentEye(t, values, ui) {
  if (!(ui > 0) || t.length < 8 || t.at(-1) - t[0] < 2 * ui) return "";
  let lo = Infinity, hi = -Infinity, start = t.length - 1;
  while (start > 0 && t.at(-1) - t[start] < 128 * ui && t.length - start < 8192) start--;
  for (let j = start; j < t.length; j++) {
    if (!Number.isFinite(values[j])) return "";
    lo = Math.min(lo, values[j]);
    hi = Math.max(hi, values[j]);
  }
  if (hi === lo) return "";
  const path = [];
  let prev = -Infinity;
  for (let j = start; j < t.length; j++) {
    const phase = t[j] / (2 * ui) + 0.25, cycle = Math.floor(phase);
    const x = 5 + (phase - cycle) * 98, y = 44 - (values[j] - lo) / (hi - lo) * 38;
    path.push((cycle === prev ? "L" : "M") + x.toFixed(1) + "," + y.toFixed(1));
    prev = cycle;
  }
  return path.some(s => s.startsWith("L")) ? path.join("") : "";
}

function initInstrument() {
  const layer = document.createElementNS(svg.namespaceURI, "g");
  layer.id = "instrument-overlay";
  $("viewport").append(layer);
  const controls = document.createElement("div");
  controls.id = "instrument";
  controls.innerHTML = `<select aria-label="Results shown on the schematic" title="Show results on the schematic">
    <option value="">No overlay</option><option value="light">Optical power</option>
    <option value="dc">DC operating point</option><option value="eyes">Probe eyes</option>
    <option value="time">Time playback</option><option value="penalty">Bottlenecks</option>
    </select><span hidden><button type="button" class="text-btn">Play</button>
    <input aria-label="Simulation sample" type="range" min="0" value="0"></span>
    <output></output>`;
  $("canvas-tools").append(controls);
  const mode = controls.querySelector("select"), note = controls.querySelector("output");
  const slider = controls.querySelector("input"), play = controls.querySelector("button");
  const penalties = new WeakMap(), eyes = new WeakMap(), means = new WeakMap();
  let timer, queued = false, previous, penaltyRows = [];
  function stop() { clearInterval(timer); timer = null; play.textContent = "Play"; }
  function params(i) {
    return {...Object.fromEntries((catEntry(i.type)?.params || []).map(p => [p.name, p.default])),
            ...i.settings};
  }
  function mean(tr, t) {
    if (!tr.values) return tr.value;
    if (!means.has(tr)) {
      let sum = 0;
      for (let i = 1; i < t.length; i++)
        sum += (tr.values[i] + tr.values[i - 1]) * (t[i] - t[i - 1]) / 2;
      means.set(tr, sum / (t.at(-1) - t[0]));
    }
    return means.get(tr);
  }
  function eye(tr, t) {
    const ui = globalUI();
    if (eyes.get(tr)?.ui !== ui) eyes.set(tr, {ui, d: instrumentEye(t, tr.values, ui)});
    return eyes.get(tr).d;
  }
  function draw(mode, res, net) {
    const used = [], t = res?.x, labels = [];
    function badge(x, y, text, color, d = "") {
      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
      const safe = String(text), w = Math.max(d ? 108 : 50, 12 + 7 * safe.length);
      const h = d ? 68 : 20;
      x -= w / 2;
      while (used.some(r => x < r.x + r.w && x + w > r.x && y < r.y + r.h && y + h > r.y)) y -= h + 2;
      used.push({x,y,w,h});
      labels.push(`<g transform="translate(${x} ${y})" color="var(--${color})">
        <rect width="${w}" height="${h}" rx="5" stroke="currentColor" fill="var(--canvas)"/>
        ${d ? `<path transform="translate(${(w-108)/2} 0)" d="${d}" fill="none" stroke="currentColor" stroke-width=".65" opacity=".75"/>` : ""}
        <text x="${w/2}" y="${h-6}" fill="currentColor" text-anchor="middle">${escapeHtml(safe)}</text></g>`);
    }
    const level = v => v > 0 ? (10 * Math.log10(v)).toFixed(2) + " dBm" : v === 0 ? "−∞ dBm" : "—";
    for (const p of state.probes) {
      const [id, pin] = p.at.split(","), pos = pinPos(state.instances[id], pin), tr = net(p.at);
      if (!pos || !tr || p.hide || !tr.name) continue;
      const [x,y] = pos, optical = tr.unit === "mW", color = optical ? "optical" : "electrical";
      if (mode === "light" && optical) badge(x, y-52, level(mean(tr,t)), color);
      if (mode === "dc" && !optical) badge(x, y-52, fmtQty(tr.value, "V"), color);
      if (mode === "time") {
        const v = tr.values[slider.value];
        badge(x, y-52, optical ? level(v) : fmtQty(v, "V"), color);
      }
      if (mode === "eyes") {
        const d = eye(tr,t);
        if (d) badge(x,y-98,p.name,color,d);
      }
    }
    for (const [id,i] of Object.entries(state.instances)) {
      const sym = S[i.type];
      if (!sym) continue;
      const x = i.x + sym.w/2, y = i.y + sym.h/2 + ((i.rot || 0) % 180 ? sym.w : sym.h)/2 + 30;
      if (mode === "penalty") {
        const rows = penaltyRows;
        const index = rows.findIndex(r => r.id === id);
        if (index >= 0) badge(x,y,`#${index+1} ${rows[index].label}`, index === 0 ? "err" : "optical");
      }
      const branch = res?.branches?.[id];
      if (mode === "dc" && branch) {
        badge(x,y,fmtQty(branch.voltage_v,"V")+" · "+fmtQty(branch.current_a,"A")+" · "+fmtQty(branch.power_w,"W"),"electrical");
      } else if (mode === "dc" && i.type === "resistor") {
        const v = net(id+",p1")?.value - net(id+",p2")?.value, r = params(i).R;
        if (Number.isFinite(v) && r > 0) badge(x,y,fmtQty(v/r,"A")+" · "+fmtQty(v*v/r,"W"),"electrical");
      }
      if (mode === "light" && i.type === "waveguide") {
        const p = params(i);
        badge(x,y,"IL "+(100*p.length_m*p.loss_dB_cm).toFixed(2)+" dB","optical");
      }
      if (mode === "light" && sym.pins.pin && sym.pins.pout) {
        const a = net(id+",pin"), b = net(id+",pout");
        if (a?.unit === "mW" && b?.unit === "mW") {
          const ratio = mean(a,t) / mean(b,t);
          if (ratio > 0) badge(x,y,"IL "+(10*Math.log10(ratio)).toFixed(2)+" dB","optical");
        }
      }
    }
    layer.innerHTML = labels.join("");
    return labels.length;
  }

  let inspected, inspectedKey;
  function inspector(res, net) {
    const i = selection?.kind === "inst" && sheet.instances[selection.id];
    const anchor = $("inspector-body").querySelector(".insp-btns");
    if (!i || !anchor) return;
    const key = JSON.stringify([selection.id,i.settings,globalUI()]);
    if ($("instrument-model") && inspected === res && key === inspectedKey) return;
    inspected = res;
    inspectedKey = key;
    const refs = {
      ring_mod: "ring_mod", ring_selfheat: "ring_selfheat", ring_mod_thermal: "ring_mod_thermal", phase_shifter: "phase_shifter",
      pn_phase_shifter: "pn_phase_shifter", pn_phase_shifter_tw: "pn_phase_shifter_tw",
      apd: "apd", fiber_nl: "fiber_nl", edfa: "edfa", tw_seg: "tw_laser",
    };
    const test = Object.hasOwn(refs, i.type) && refs[i.type];
    let card = $("instrument-model");
    if (!card) {
      card = document.createElement("div");
      card.id = "instrument-model";
      anchor.after(card);
    }
    let html = "";
    if (i.type === "ring_mod") {
      const p = params(i), {width, transmission} = instrumentRing(p);
      const pm = (p.lambda_nm - p.lambda_res_nm) * 1000;
      if (width > 0 && Number.isFinite(width + pm)) {
        const span = Math.max(2 * width, Math.abs(pm) * 1.1);
        const xy = v => `${110 + 102 * v/span},${62 - 54 * transmission(v)}`;
        const line = Array.from({length:201}, (_,j) => xy(span*(j-100)/100)).join(" ");
        html = `<strong>Through power · 0 V</strong>
          <svg viewBox="0 0 220 66" role="img" aria-label="Normalized Lorentzian transmission, dot at laser wavelength">
          <path d="M8 8V62H212 M110 8V62" stroke="var(--line-strong)" fill="none"/>
          <polyline points="${line}" stroke="var(--optical)" fill="none" stroke-width="1.6"/>
          <circle transform="translate(${xy(pm)})" r="3.5" fill="var(--ink)"/></svg>
          <div>±${span.toFixed(1)} pm · FWHM ${width.toFixed(1)} pm</div>
          <div>Laser ${Number(p.lambda_nm)} nm · Δλ ${pm.toFixed(1)} pm</div>
          <div>Single aligned mode · linear EO shift · 0 &lt; κ² &lt; 1</div>`;
        if (res?.kind === "transient") {
          const vp = net(selection.id+",vp"), vn = net(selection.id+",vn");
          if (vp && vn) {
            let low = Infinity, high = -Infinity;
            for (let j=0; j<res.x.length; j++) {
              const shift = p.dl_dv_pm * ((vp.values?.[j] ?? vp.value) - (vn.values?.[j] ?? vn.value));
              low = Math.min(low, shift); high = Math.max(high, shift);
            }
            html += `<div>Resonance shift ${low.toFixed(1)} to ${high.toFixed(1)} pm</div>`;
          }
          const out = net(selection.id+",pout");
          if (out?.values && eye(out,res.x)) html += `<svg viewBox="0 0 108 50" role="img" aria-label="Simulated through-port eye">
            <path d="${eye(out,res.x)}" stroke="var(--optical)" fill="none" stroke-width=".5"/></svg>Through eye · 2 UI<br>`;
        }
      }
    }
    for (const p of catEntry(i.type)?.params || []) {
      if (p.min == null && p.max == null) continue;
      html += `<div>${escapeHtml(p.name)} · ${p.min ?? "−∞"} to ${p.max ?? "∞"} ${escapeHtml(p.unit || "")}</div>`;
    }
    if (test) html += `<a target="_blank" rel="noopener" href="https://github.com/alexsludds/photonflux/blob/main/tests/test_${test}.py">Model checks ↗</a>`;
    html += ` <button type="button" class="link-btn">Model assumptions</button>`;
    card.innerHTML = html;
    card.querySelector("button").onclick = () => $("inspector-body").querySelector(".insp-doc")?.scrollIntoView({block:"nearest"});
  }

  function refresh() {
    queued = false;
    const m = mode.value, top = sheet === state;
    if (m === "penalty") {
      const saved = penalties.get(tabs[activeTab]);
      penaltyRows = saved && saved.key === designKey() ? saved.rows : [];
    }
    if (!m && selection?.kind !== "inst") {
      stop();
      previous = inspected = null;
      play.parentElement.hidden = true;
      layer.replaceChildren();
      note.textContent = "";
      return;
    }
    const stale = lastResult && window.pfStale?.();
    const res = top && !stale && lastResult?.ok && !lastResult.sweep_overlay ? lastResult : null;
    const net = instrumentNets(sheet, res);
    if (previous !== res) { stop(); slider.value = 0; previous = res; }
    inspector(res,net);
    const transient = res?.kind === "transient" && res.x?.length;
    const valid = m && top && (m === "penalty" || (m === "dc" ? res?.kind === "op" :
      transient || (m === "light" && res?.kind === "op")));
    play.parentElement.hidden = !(valid && m === "time");
    if (play.parentElement.hidden) stop();
    if (transient) slider.max = res.x.length - 1;
    if (!valid) {
      layer.replaceChildren();
      note.textContent = !m ? "" : !top ? "Open the top sheet" : stale ? "Inputs changed · rerun" :
        m === "dc" ? "Run a DC operating point" : m === "light" ? "Run DC or a transient" : "Run a single transient";
      return;
    }
    const n = draw(m,res,net);
    const hint = {
      penalty: n ? "Ranked by adverse change" : "Run sensitivity first",
      dc: n ? "p1 → p2 · negative power supplied" : "Probe electrical nets",
      light: n ? (transient ? "Time mean · IL in dB" : "DC · IL in dB") : "Probe optical nets",
      eyes: n ? "2 UI · normalized" : "Need varying probes and ≥2 UI",
      time: transient ? fmtQty(res.x[slider.value],"s") : "",
    };
    note.textContent = hint[m] + (res?.traces?.some(t => t.probe && t.probe !== t.name) ? " · first trace" : "");
  }
  function schedule() {
    if (!queued) { queued = true; queueMicrotask(refresh); }
  }
  const designKey = () => JSON.stringify(runPayload(collectAnalysis()));
  window.setInstrumentPenalties = rows => {
    penalties.set(tabs[activeTab], {rows, key: designKey()});
    if (rows.length) mode.value = "penalty";
    schedule();
  };
  mode.onchange = schedule;
  slider.oninput = schedule;
  play.onclick = () => {
    if (timer) { stop(); return; }
    if (+slider.value >= +slider.max) slider.value = 0;
    play.textContent = "Pause";
    timer = setInterval(() => {
      // Step through every sample so even a many-thousand-UI record can
      // be inspected at its native time resolution. Drag to skip ahead.
      slider.value = +slider.value + 1;
      if (+slider.value >= +slider.max) stop();
      schedule();
    }, 50);
  };
  const observer = new MutationObserver(schedule);
  observer.observe(layers.comps, {childList:true});
  observer.observe($("inspector-body"), {childList:true});
  window.addEventListener("pf-update",schedule);
  schedule();
}
