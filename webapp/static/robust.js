// Robustness studies use ordinary live transients. Keep scalars for every
// sample and only the worst waveform, as long links can be many MB per run.
function robustPlan(knobs, count, seed) {
  const nominal = knobs.map(k => k.value);
  const plan = [];
  for (const [i, k] of knobs.entries()) {
    for (const sign of [-1, 1]) {
      const values = nominal.slice();
      values[i] += sign * k.sigma;
      plan.push({ name: k.label + (sign < 0 ? " −σ" : " +σ"), values });
    }
  }
  // Park–Miller + Box–Muller. Positive seeds below the modulus keep u in (0,1).
  const uniform = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const normal = () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
  for (let i = 0; i < count; i++) {
    plan.push({ name: "MC " + (i + 1), values: knobs.map(k => k.value + k.sigma * normal()) });
  }
  return plan;
}

function robustFront(rows, sx, sy) {
  return rows.filter(p => !rows.some(q =>
    sx * (q.x - p.x) >= 0 && sy * (q.y - p.y) >= 0 && (q.x !== p.x || q.y !== p.y)))
    .sort((a, b) => a.x - b.x);
}

function robustMetrics(res) {
  const metrics = new Map();
  for (const t of res.traces || []) {
    let lo = Infinity, hi = -Infinity, sum = 0;
    for (const v of t.values) {
      if (!Number.isFinite(v)) { sum = NaN; break; }
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
      sum += v;
    }
    if (!Number.isFinite(sum) || !t.values.length) continue;
    const unit = t.unit ? ' (' + t.unit + ')' : '';
    metrics.set(t.name + " swing" + unit, hi - lo);
    metrics.set(t.name + " mean" + unit, sum / t.values.length);
    metrics.set(t.name + " peak" + unit, hi);
  }
  for (const s of res.scalars || []) metrics.set("fx · " + s.name + " " + s.unit, s.value);
  metrics.set("Counted BER", res.link?.counted?.ber);
  metrics.set("Q-fit BER estimate", res.link?.qfit?.ber_est);
  metrics.set("TDECQ (dB)", res.link?.tdecq?.tdecq_db);
  metrics.set("AMI counted BER", res.ami?.td?.counted?.ber);
  metrics.set("AMI statistical BER", res.ami?.stat?.ber);
  if (res.eyeScore) {
    const { name, unit, score } = res.eyeScore;
    metrics.set(name + " OMA (" + unit + ")", score.oma);
    metrics.set(name + " TDEC (dB)", score.tdec_db);
    metrics.set(name + " TDECQ (dB)", score.tdecq_db);
    metrics.set(name + " OMA − TDEC (dBm)", score.oma_tdec_dbm);
  }
  return new Map([...metrics].filter(([, value]) => Number.isFinite(value)));
}

function initRobust() {
  const dialog = document.createElement("dialog");
  dialog.id = "robust";
  dialog.className = "modal";
  dialog.setAttribute("aria-label", "Robustness study");
  document.body.append(dialog);
  dialog.onkeydown = event => event.stopPropagation();
  const cache = new WeakMap();
  const fmt = n => Number(n.toPrecision(5)).toString();
  const el = (parent, tag, text) => {
    const child = document.createElement(tag);
    if (text != null) child.textContent = text;
    if (tag === "button") child.className = "btn";
    parent.append(child);
    return child;
  };

  $("robust-run").onclick = () => {
    dialog.innerHTML = `
      <div class="modal-head"><h2 class="modal-title">Robustness study</h2>
        <button id="rb-close" class="icon-btn" title="Close" aria-label="Close">${icon("close")}</button></div>
      <div class="modal-body">
      <p id="rb-info">Reruns the transient with parameters moved off nominal. Each ±σ run varies one
        parameter; Monte Carlo varies them all, as independent Gaussians in component units, without
        clipping or process correlations.</p>
      <fieldset id="rb-form">
        <div id="rb-knobs"></div>
        <button id="rb-add" class="btn">+ Parameter</button>
        <label>Monte Carlo samples <input type="number" id="rb-n" min="0" max="500" value="10"></label>
        <label>Seed <input type="number" id="rb-seed" min="1" max="2147483646" value="42"></label>
        <label>Eye scoring <select id="rb-eye"><option value="">Off</option></select></label>
        <button id="rb-nominal" class="btn primary">Run nominal</button>
        <section hidden id="rb-goals">
          <p>Choose two objectives. Blank limits are report-only. Add scalar fx expressions before running nominal for custom metrics.</p>
          <div id="rb-x"></div><div id="rb-y"></div>
          <button id="rb-run" class="btn primary">Run study</button>
        </section>
      </fieldset>
      <button id="rb-stop" class="btn danger" hidden>Stop</button>
      <output id="rb-status" aria-live="polite"></output>
      <section id="rb-results"></section></div>`;
    const tab = tabs[activeTab];
    const form = $("rb-form"), status = $("rb-status"), results = $("rb-results");
    const stop = $("rb-stop"), close = $("rb-close");
    close.onclick = () => dialog.close();
    dialog.oncancel = ev => { if (!stop.hidden) ev.preventDefault(); };
    dialog.showModal();
    const analysis = flowDocFields().analysis;
    const payload = runPayload(analysis);
    const levels = $("eye-mod").value === "auto" ? eyeDefaults().mod : +$("eye-mod").value;
    const eye = { ui: globalUI(), levels, cfg: stateyeCfg(levels) };
    const key = JSON.stringify([payload, eye, $("eye-skip").value]);
    const unavailable = runAbort ? "Wait for the current run to finish."
      : analysis.mode !== "transient" || analysis.run_config?.sweep || analysis.noise || globalCorner() === "all"
        ? "Choose a transient analysis with a single corner, no parameter sweep and no multi-seed noise."
      : null;
    if (unavailable) { form.hidden = true; status.textContent = unavailable; return; }
    if (tab.flowOn) $("rb-info").append(" Uses the saved single analysis and current schematic. Apply optimized values first.");
    const params = [];
    for (const [id, inst] of Object.entries(state.instances)) {
      for (const p of catEntry(inst.type)?.params || []) {
        const value = inst.settings?.[p.name] ?? p.default;
        if (p.kind === "enum" || !Number.isFinite(value) || (p.name === "ui" && isPatternSrc(inst.type))) continue;
        params.push({ id, param: p.name, value, label: id + "." + p.name, unit: p.unit || "" });
      }
    }
    if (!params.length) { form.hidden = true; status.textContent = "Place a component with numeric settings first."; return; }
    const previous = cache.get(tab);
    const study = previous?.key === key ? { ...previous } : { key };
    const eyeSelect = $("rb-eye");
    for (const p of state.probes) eyeSelect.add(new Option("stateye · " + p.name, p.name));
    eyeSelect.value = study.eyeName || "";
    eyeSelect.onchange = () => {
      $("rb-goals").hidden = true;
      status.textContent = "Run nominal to update the metrics.";
    };
    if (previous && previous.key !== key) window.setInstrumentPenalties?.([]);
    const knobs = $("rb-knobs");
    const updateCount = () => {
      $("rb-run").textContent = "Run " + (2 * knobs.childElementCount + Number($("rb-n").value)) + " variations";
    };
    function addKnob(index, sigma) {
      const div = el(knobs, "div");
      const sel = el(div, "select");
      sel.setAttribute("aria-label", "Parameter");
      params.forEach((k, i) => sel.add(new Option(k.label, i)));
      sel.selectedIndex = index;
      const label = el(div, "span");
      const input = el(el(div, "label", "σ "), "input");
      input.type = "number"; input.step = "any";
      sel.onchange = () => {
        const k = params[sel.selectedIndex];
        label.textContent = "= " + k.value + " " + k.unit;
        input.value = k.value ? fmt(Math.abs(k.value) * 0.01) : "";
      };
      sel.onchange();
      if (sigma) input.value = sigma;
      el(div, "button", "Remove").onclick = () => { div.remove(); updateCount(); };
      updateCount();
    }
    $("rb-add").onclick = () => addKnob(0);
    $("rb-n").oninput = updateCount;
    $("rb-n").value = study.count ?? 10;
    $("rb-seed").value = study.seed ?? 42;
    if (study.knobs) study.knobs.forEach(k => addKnob(params.findIndex(p => p.label === k.label), k.sigma));
    else addKnob(Math.max(0, params.findIndex(p => p.param === "gain_ohm" || p.param === "w_um")));

    function goals() {
      $("rb-goals").hidden = false;
      for (const axis of ["x", "y"]) {
        const div = $("rb-" + axis), saved = study[axis];
        div.replaceChildren(axis === "x" ? "Primary " : "Secondary ");
        const sel = el(div, "select");
        for (const [name, value] of study.metrics) sel.add(new Option(name + " = " + fmt(value), name));
        const options = [...study.metrics.keys()];
        const primary = options.findLastIndex(name => name.includes(" swing"));
        sel.selectedIndex = axis === "x" ? Math.max(0, primary) : primary > 0 ? 0 : Math.min(sel.length - 1, 1);
        if (saved && study.metrics.has(saved.name)) sel.value = saved.name;
        const dir = el(div, "select");
        dir.add(new Option("Maximize ≥", 1)); dir.add(new Option("Minimize ≤", -1));
        dir.value = saved?.dir ?? (axis === "x" ? 1 : -1);
        const limit = el(div, "input");
        limit.type = "number"; limit.step = "any"; limit.placeholder = "Limit";
        limit.value = saved?.limit ?? "";
      }
    }
    function readGoal(axis) {
      const [sel, dir, limit] = $("rb-" + axis).children;
      if (!limit.validity.valid) throw Error("Enter a numeric limit.");
      return { name: sel.value, dir: +dir.value, limit: limit.value ? +limit.value : null };
    }

    async function simulate(values, signal) {
      const request = structuredClone(payload);
      values.forEach((v, i) => {
        const k = study.knobs[i];
        request.schematic.instances[k.id].settings[k.param] = v;
      });
      const response = await fetch("/api/run", { method: "POST", signal,
        headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) });
      const res = await response.json();
      if (!res.ok) throw Error(res.error || "Simulation failed.");
      if (eyeSelect.value) {
        const tr = res.traces.find(t => t.name === eyeSelect.value);
        if (!tr) throw Error("Eye probe unavailable.");
        const source = Object.values(request.schematic.instances).find(i => i.type === "prbs" || i.type === "ami_tx");
        const pattern = source ? { ...patternForEye(), ...source.settings } : null;
        const body = { ...eye, pattern, t: res.x, values: tr.values, unit: tr.unit, skip_s: eyeSkipSeconds(res.x) };
        const score = await (await fetch("/api/eyemeasure", { method: "POST", signal,
          headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
        if (!score.ok) throw Error(score.error || "Eye scoring failed.");
        res.eyeScore = { name: tr.name, unit: tr.unit, score };
      }
      return res;
    }
    async function run(nominal) {
      form.disabled = close.disabled = true;
      stop.hidden = false;
      const controller = new AbortController();
      stop.onclick = () => {
        controller.abort();
        fetch("/api/cancel", { method: "POST" }).catch(() => {});
      };
      try {
        if (nominal) {
          status.textContent = "Running nominal transient…";
          const metrics = robustMetrics(await simulate([], controller.signal));
          if (!metrics.size) throw Error("Add a probe to the schematic.");
          study.eyeName = eyeSelect.value;
          study.metrics = metrics;
          study.worst = null;
          results.replaceChildren();
          window.setInstrumentPenalties?.([]);
          goals();
          status.textContent = "Nominal complete. Values shown in the objective menus.";
        } else {
          const selected = [...knobs.children].map(div => {
            const sigma = +div.querySelector("input").value;
            if (!(sigma > 0)) throw Error("Each σ must be positive.");
            return { ...params[div.querySelector("select").selectedIndex], sigma };
          });
          if (!selected.length || new Set(selected.map(k => k.label)).size !== selected.length)
            throw Error("Select at least one parameter and avoid duplicates.");
          const count = +$("rb-n").value, seed = +$("rb-seed").value;
          if (!Number.isInteger(count) || count < 0 || count > 500 || !$("rb-n").value ||
              !Number.isInteger(seed) || seed < 1 || seed >= 2147483647) throw Error("Check sample count (0–500) and seed (1–2147483646).");
          const x = readGoal("x"), y = readGoal("y");
          Object.assign(study, { knobs: selected, count, seed, x, y, rows: [], worst: null });
          results.replaceChildren();
          window.setInstrumentPenalties?.([]);
          const plan = robustPlan(selected, count, seed);
          for (const point of plan) {
            status.textContent = "Live · " + point.name + " · " + (study.rows.length + 1) + " / " + plan.length;
            const res = await simulate(point.values, controller.signal);
            const metrics = robustMetrics(res);
            point.x = metrics.get(x.name); point.y = metrics.get(y.name);
            if (point.x == null || point.y == null) throw Error("Metric unavailable at " + point.name);
            point.failed = [x, y].filter((g, i) =>
              g.limit != null && g.dir * ((i ? point.y : point.x) - g.limit) < 0).map(g => g.name);
            point.pass = !point.failed.length;
            study.rows.push(point);
            if (!study.worst || x.dir * (point.x - study.worst.point.x) < 0) study.worst = { point, res };
          }
          study.baseline = study.metrics.get(x.name);
          draw();
          status.textContent = "Study complete.";
        }
        cache.set(tab, { ...study });
      } catch (err) {
        status.textContent = controller.signal.aborted ? "Stopped." : err.message;
      } finally {
        stop.hidden = true;
        form.disabled = close.disabled = false;
      }
    }
    $("rb-nominal").onclick = () => run(true);
    $("rb-run").onclick = () => run(false);
    if (study.metrics) goals();
    if (study.worst && study.rows.length === 2 * study.knobs.length + study.count) draw();

    function draw() {
      const { rows, x, y, worst, baseline } = study;
      const mc = rows.slice(study.knobs.length * 2), passes = mc.filter(p => p.pass).length;
      const specified = x.limit != null || y.limit != null;
      const front = robustFront(rows, x.dir, y.dir);
      const describe = g => g.name + (g.dir === 1 ? " ↑" : " ↓") + (g.limit == null ? "" : (g.dir === 1 ? " ≥ " : " ≤ ") + g.limit);
      el(results, "h3", "Last study · " + describe(x) + " × " + describe(y));
      if (mc.length && specified) el(results, "strong", "Sample yield " + passes + "/" + mc.length + " · " + fmt(100 * passes / mc.length) + "%");
      el(results, "p", "Worst primary · " + worst.point.name + " · " + fmt(worst.point.x) + " vs nominal " + fmt(baseline));
      el(results, "button", "Open worst eye in new tab").onclick = () => {
        const schematic = structuredClone(state);
        study.knobs.forEach((k, i) => {
          const inst = schematic.instances[k.id];
          (inst.settings ||= {})[k.param] = worst.point.values[i];
        });
        dialog.close();
        newTab();
        loadDocument({ schematic, analysis });
        tabs[activeTab].title = "Worst · " + worst.point.name;
        renderTabStrip(); autosave();
        lastResult = tabs[activeTab].lastResult = worst.res;
        showResults();
        rerenderResults(); renderLink(); setResultsTab("eye");
        window.recordExperiment?.("Live · robustness");
        const probe = schematic.probes.find(p => x.name.startsWith(p.name + " ")) || schematic.probes.find(p => p.name === study.eyeName);
        if (probe && !probe.hide) { $("eye-trace").value = probe.name; renderEye(); }
      };
      el(results, "button", "Download study").onclick = () => download("robustness.json",
        JSON.stringify({ payload, eye: study.eyeName ? { ...eye, probe: study.eyeName, skip: $("eye-skip").value } : null, seed: study.seed, knobs: study.knobs, x, y, nominal: Object.fromEntries(study.metrics), rows }, null, 2), "application/json");
      const ranked = study.knobs.map((k, i) => {
        const minus = rows[2 * i].x - baseline, plus = rows[2 * i + 1].x - baseline;
        return { ...k, minus, plus, loss: Math.max(0, -x.dir * minus, -x.dir * plus) };
      }).sort((a, b) => b.loss - a.loss);
      const penalties = new Map();
      el(results, "h4", "Sensitivity · change from nominal");
      const table = el(results, "table");
      const head = el(table, "tr");
      for (const col of ["Parameter", "σ", "Δ at −σ", "Δ at +σ", "Worst penalty"]) el(head, "th", col);
      for (const k of ranked) {
        const tr = el(table, "tr");
        el(tr, "td", k.label);
        for (const n of [k.sigma, k.minus, k.plus, k.loss]) el(tr, "td", fmt(n));
        if (k.loss && !penalties.has(k.id)) penalties.set(k.id, { id: k.id, label: "Penalty " + fmt(k.loss) });
      }
      window.setInstrumentPenalties?.([...penalties.values()]);
      el(results, "h4", "Sampled Pareto frontier · " + front.length + " nondominated points");
      const canvas = el(results, "canvas");
      canvas.width = 680; canvas.height = 200;
      const ctx = canvas.getContext("2d");
      const scale = (axis, start, end) => {
        const values = rows.map(p => p[axis]), lo = Math.min(...values), hi = Math.max(...values);
        return p => lo === hi ? (start + end) / 2 : start + (p[axis] - lo) / (hi - lo) * (end - start);
      };
      const X = scale("x", 86, 630), Y = scale("y", 160, 18);
      ctx.font = "12px monospace";
      ctx.fillStyle = cssVar("--ink-2");
      for (const axis of ["x", "y"]) {
        const values = rows.map(p => p[axis]);
        ctx.fillText(fmt(Math.min(...values)), axis === "x" ? 70 : 4, axis === "x" ? 188 : 160);
        ctx.fillText(fmt(Math.max(...values)), axis === "x" ? 595 : 4, axis === "x" ? 188 : 20);
      }
      ctx.strokeStyle = cssVar("--ink"); ctx.beginPath();
      for (const p of front) ctx.lineTo(X(p), Y(p));
      ctx.stroke();
      for (const p of rows) {
        ctx.beginPath(); ctx.arc(X(p), Y(p), 4, 0, 2 * Math.PI);
        ctx.fillStyle = cssVar(p.pass ? "--ok" : "--err"); ctx.fill();
        if (front.includes(p)) ctx.stroke();
      }
      el(results, "p", "Horizontal · " + x.name + "    /    Vertical · " + y.name + "    /    Line · frontier    /    Red · failed limit");
      const details = el(results, "details");
      el(details, "summary", "All samples and parameter values");
      const samples = el(details, "table");
      const titles = el(samples, "tr");
      for (const col of ["Run", x.name, y.name, "Limits", ...study.knobs.map(k => k.label)]) el(titles, "th", col);
      for (const p of rows) {
        const tr = el(samples, "tr");
        for (const v of [p.name, fmt(p.x), fmt(p.y), specified ? (p.pass ? "Pass" : "Failed " + p.failed.join(", ")) : "—", ...p.values.map(fmt)]) el(tr, "td", v);
      }
    }
  };
}
