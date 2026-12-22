// Run snapshots belong to the input document at submission, even if its tab
// changes while the solver is busy. Only the small index lives in memory.
(() => {
  const el = id => document.getElementById(id);
  let db, manifest, baseline, ready = false, frame, storageError = "";
  const history = new Map();
  const content = () => el("exp-content");
  const add = (parent, tag, text = "") => {
    const node = document.createElement(tag);
    node.textContent = text;
    parent.append(node);
    return node;
  };
  function button(parent, label, action) {
    const b = add(parent, "button", label);
    b.className = "btn";
    b.onclick = action;
    return b;
  }
  function open(title) {
    el("exp-heading").textContent = title;
    content().replaceChildren();
    if (!el("experiments").open) el("experiments").showModal();
    return content();
  }

  function storeRun(rec) {
    const { id, title, date, source, seconds, mode, signature } = rec;
    const evals = rec.flow?.steps.reduce((sum,s) => sum + (s.kind === "optimize" ? +s.iters || 0 : 0),0);
    const meta = { id, title, date, source, seconds, mode, signature, evals };
    history.set(id, { ...meta, rec });
    const expired = [...history.keys()].filter(k => k !== baseline?.id).slice(0, -12);
    for (const k of expired) history.delete(k);
    if (!db) return;
    const tx = db.transaction(["runs", "index"], "readwrite");
    tx.objectStore("runs").put(rec, id);
    tx.objectStore("index").put(meta, id);
    for (const k of expired) {
      tx.objectStore("runs").delete(k);
      tx.objectStore("index").delete(k);
    }
    tx.oncomplete = () => { delete history.get(id)?.rec; };
    tx.onabort = () => { storageError = "Storage full. New runs are session-only."; };
  }
  async function readRun(id) {
    if (history.get(id)?.rec) return history.get(id).rec;
    return new Promise(resolve => {
      const req = db.transaction("runs").objectStore("runs").get(id);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    });
  }
  function openHistory() {
    const req = indexedDB.open("photonflux-experiments", 1);
    req.onupgradeneeded = () => {
      req.result.createObjectStore("runs");
      req.result.createObjectStore("index");
    };
    req.onerror = () => { storageError = "History is available for this session only."; };
    req.onsuccess = () => {
      db = req.result;
      const query = db.transaction("index").objectStore("index").getAll();
      query.onsuccess = async () => {
        for (const item of query.result) history.set(item.id, item);
        const pin = localStorage.getItem("pf-baseline");
        if (history.has(pin)) baseline = await readRun(pin);
        updateExperimentBar();
      };
    };
  }

  function inputs() {
    const t = tabs[activeTab];
    return runPayload(t.flowOn ? { mode: "flow", flow: { ...t.flow, stateye: flowStateye() } } : collectAnalysis());
  }
  function key(payload) {
    const { mode, flow } = payload.analysis;
    return JSON.stringify([payload.schematic, mode === "flow" ? { mode, flow } : payload.analysis]);
  }
  window.pfStale = () => {
    const rec = tabs[activeTab]?.experiment;
    return !!rec && key(inputs()) !== rec.signature;
  };
  window.captureExperiment = payload => {
    const t = tabs[activeTab];
    return structuredClone({
      format: "photonflux-1", id: Date.now() + "-" + Math.random().toString(36).slice(2),
      date: new Date().toISOString(), title: tabTitle(t), schematic: state,
      analysis: t.flowOn ? t.flowSingle : payload.analysis,
      flow: t.flowOn ? payload.analysis.flow : null, payload,
      mode: payload.analysis.mode, signature: key(payload), manifest, eyeSkip: el("eye-skip").value,
      source: "Live"
    });
  };
  window.saveExperiment = (tab, rec, result, seconds) => {
    rec.seconds = seconds;
    if (result.kind === "flow") {
      if (rec.payload.analysis.start || rec.payload.analysis.only) rec.source += " · partial flow with reused steps";
      rec.flowResult = tab.flowResult;
      rec.flowView = tab.flowView;
    } else rec.result = result;
    tab.cached = false;
    tab.experiment = rec;
    storeRun(rec);
    updateExperimentBar();
  };
  window.recordEyeMeasurement = (rec, probe, settings, score) => {
    if (!rec || !history.has(rec.id)) return;
    (rec.eyeMeasurements ||= {})[probe] = {...settings, score};
    storeRun(rec);
  };
  window.recordExperiment = label => {
    if (!lastResult?.ok) return;
    const rec = captureExperiment(inputs());
    if (lastResult.eyeScore) rec.eyeMeasurements = { [lastResult.eyeScore.name]: lastResult.eyeScore };
    rec.source = label || rec.source;
    saveExperiment(tabs[activeTab], rec, lastResult, null);
  };
  const current = () => tabs[activeTab]?.experiment;
  const result = rec => rec?.result || rec?.flowResult?.steps.find(s => s.id === rec.flowView)?.result;
  const stamp = rec => rec.title + " · " + new Date(rec.date).toLocaleString();
  function pin(rec) {
    baseline = rec;
    try { localStorage.setItem("pf-baseline", rec?.id || ""); } catch {}
    updateExperimentBar();
  }
  function estimate(t) {
    const signature = key(inputs());
    const last = [...history.values()].reverse().find(m => m.seconds && m.source === "Live" &&
      m.signature === signature);
    if (last) return "Last run " + last.seconds + " s";
    if (!t.flowOn) return Object.values(state.instances).some(i => i.type.startsWith("sky130_")) ? "New SKY130 sizes can take minutes to compile" : "";
    const n = t.flow.steps.reduce((sum, s) => sum + (s.kind === "optimize" ? +s.iters || 0 : 0), 0);
    const similar = [...history.values()].reverse().find(m => m.mode === "flow" &&
      m.title === tabTitle(t) && m.source === "Live" && m.seconds && m.evals);
    if (similar && n) return n + " evaluations · ~" + flowDur(similar.seconds * n / similar.evals) + " based on prior flow";
    return n ? n + " optimizer evaluations · duration unknown" : "";
  }
  window.updateExperimentBar = () => {
    if (!ready || frame) return;
    frame = requestAnimationFrame(() => {
      frame = null;
      const rec = current(), stale = pfStale();
      el("pin-run").disabled = !rec;
      const pinned = !!baseline && baseline.id === rec?.id;
      el("pin-run").lastChild.textContent = pinned ? "Pinned" : "Pin";
      el("pin-run").classList.toggle("on", pinned);
      el("compare-run").disabled = !baseline || !rec;
      el("history-run").lastChild.textContent = "History" + (history.size ? " (" + history.size + ")" : "");
      el("share-run").disabled = !rec;
      const source = el("run-source");
      source.textContent = !rec ? "" : [stale && "Inputs changed since this run",
        tabs[activeTab].cached && "Restored", rec.source !== "Live" && rec.source].filter(Boolean).join(" · ");
      source.classList.toggle("stale", stale);
      el("run-estimate").textContent = estimate(tabs[activeTab]);
      window.dispatchEvent(new Event("pf-update"));
    });
  };

  function restore(rec) {
    el("experiments").close();
    newTab();
    loadDocument(structuredClone({schematic:rec.schematic,analysis:rec.analysis,flow:rec.flow}));
    const t = tabs[activeTab];
    t.title = rec.title;
    el("eye-skip").value = rec.eyeSkip ?? "10%";
    t.cached = true;
    t.experiment = rec;
    t.lastResult = lastResult = result(rec) || null;
    t.flowResult = rec.flowResult || null;
    t.flowView = rec.flowView || null;
    clearResults();
    if (t.flowResult) flowShowResult(t);
    else if (lastResult?.ok) { rerenderResults(); renderLink(); showLog(lastResult); }
    showResults();
    setResultsTab(t.flowResult ? "flow" : lastResult?.kind === "op" ? "op" : lastResult?.traces?.length ? "plots" : "log");
    renderTabStrip();
    autosave();
  }
  function showHistory() {
    const root = open("Experiment history");
    add(root, "p", storageError || "Last 12 successful runs on this device, plus your pinned baseline. Restore opens a new tab.");
    if (!history.size) add(root, "p", "Run a simulation to save the first experiment.");
    for (const meta of [...history.values()].reverse()) {
      const row = add(root, "section");
      const pinned = meta.id === baseline?.id;
      add(row, "strong", (pinned ? "★ " : "") + stamp(meta));
      add(row, "span", meta.mode + " · " + meta.source);
      const use = fn => async () => {
        const rec = await readRun(meta.id);
        if (rec) fn(rec);
        else add(row, "span", "Snapshot unavailable.");
      };
      button(row, pinned ? "Unpin" : "Pin", use(rec => { pin(pinned ? null : rec); showHistory(); }));
      button(row, "Restore", use(restore));
      button(row, "Export", use(share));
    }
  }

  function metrics(rec) {
    const r = result(rec) || {}, m = new Map();
    const put = (k,v) => { if (Number.isFinite(v)) m.set(k, v); };
    for (const s of [...(r.scalars || []), ...(r.rows || [])]) put(s.name + " " + s.unit, s.value);
    for (const tr of r.traces || []) {
      let lo = Infinity, hi = -Infinity;
      for (const v of tr.values) if (Number.isFinite(v)) { lo = Math.min(lo,v); hi = Math.max(hi,v); }
      put(tr.name + " peak-to-peak [" + tr.unit + "]", hi - lo);
    }
    for (const [id, b] of Object.entries(r.branches || {})) {
      put(id + " current [A]", b.current_a);
      put(id + " absorbed power [W]", b.power_w);
    }
    put("Statistical BER estimate", r.ami?.stat.ber);
    put("Q-fit BER estimate", r.link?.qfit?.ber_est ?? r.ami?.td.qfit_ber);
    const c = r.ami?.td.counted ?? r.link?.counted ?? r.coherent?.counted;
    if (c) { put("Bit errors", c.bit_errors); put("Bits counted", c.bits); }
    put("TDECQ [dB]", r.link?.tdecq?.tdecq_db);
    for (const [probe, entry] of Object.entries(rec.eyeMeasurements || {})) {
      put(probe + " TDECQ [dB]", entry.score.tdecq_db);
      put(probe + " TDEC [dB]", entry.score.tdec_db);
      put(probe + " OMA [" + entry.unit + "]", entry.score.oma);
      put(probe + " ER [dB]", entry.score.er_db);
      put(probe + " OMA − TDEC [dBm]", entry.score.oma_tdec_dbm);
    }
    if (r.optim) put(r.optim.objective, r.optim.best_obj);
    for (const s of rec.flowResult?.steps || []) {
      for (const [k, v] of Object.entries(s.outputs || {})) {
        const expr = rec.flow?.steps.find(step => step.id === s.id)?.outputs?.[k];
        put(s.id + " · " + k + (expr === "ami_ber" ? " (statistical estimate)" : expr === "ami_ber_counted" ? " (counted)" : ""), v);
      }
    }
    return m;
  }
  function settings(rec) {
    const values = new Map();
    function walk(path, obj) {
      if (obj && typeof obj === "object" && !Array.isArray(obj)) {
        for (const [k,v] of Object.entries(obj)) walk(path ? path + "." + k : k, v);
      } else values.set(path, Array.isArray(obj) ? JSON.stringify(obj) : obj);
    }
    const sch = rec.payload.schematic;
    for (const [id, inst] of Object.entries(sch.instances)) walk(id, { type: inst.type, ...inst.settings });
    walk("wires", sch.wires);
    walk("probes", sch.probes);
    walk("subcircuits", sch.subcircuits);
    walk("globals", sch.globals);
    walk("corner", sch.corner);
    walk("analysis", rec.payload.analysis);
    return values;
  }
  const fmt = n => typeof n === "number" ? String(+n.toPrecision(5)) : n ?? "—";
  function table(parent, a, b, diff = false) {
    const t = add(parent, "table"), header = add(t, "tr");
    for (const col of [diff ? "Changed input" : "Metric", "Baseline", "Current", "Δ"]) add(header, "th", col);
    for (const k of new Set([...a.keys(), ...b.keys()])) {
      const x = a.get(k), y = b.get(k);
      if (diff && x === y) continue;
      const row = add(t, "tr");
      for (const v of [k, x, y, Number.isFinite(x) && Number.isFinite(y) ? y-x : null]) add(row, "td", fmt(v));
    }
    if (t.rows.length === 1) t.remove();
  }
  window.compareExperiments = (a = baseline) => {
    const b = current();
    if (!a || !b) return;
    const root = open("Compare experiments");
    add(root, "p", "Baseline · " + stamp(a));
    add(root, "p", "Current · " + stamp(b) + (pfStale() ? " · inputs have changed since this run" : ""));
    plots(root, b, a);
    table(root, metrics(a), metrics(b));
    table(root, settings(a), settings(b), true);
  };

  // Preserve extrema when displaying long records. Draw each eye on the same
  // amplitude scale and use each experiment's own baud rate for the fold.
  function chart(series, eye, xlabel, range) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const node = (tag, attrs, text) => {
      const n = document.createElementNS(svg.namespaceURI, tag);
      for (const [k,v] of Object.entries(attrs)) n.setAttribute(k, v);
      if (text != null) n.textContent = text;
      svg.append(n);
    };
    svg.setAttribute("viewBox", "0 0 800 350");
    svg.setAttribute("font-family", "Helvetica, Arial, sans-serif");
    svg.setAttribute("font-size", "14");
    svg.setAttribute("fill", "#27344b");
    const [xmin,xmax,lo,hi] = range;
    const x = v => 92 + 676 * (v-xmin)/(xmax-xmin || 1);
    const y = v => 285 - 235 * (v-lo)/(hi-lo || 1);
    node("rect", {width:800,height:350,fill:"white"});
    for (let i=0;i<=4;i++) {
      const v = lo + (hi-lo)*i/4, u = xmin + (xmax-xmin)*i/4;
      node("path", {d:"M92 "+y(v)+"H768 M"+x(u)+" 50V285",stroke:"#dce2ec"});
      node("text", {x:82,y:y(v)+5,"text-anchor":"end"},fmt(v));
      node("text", {x:x(u),y:308,"text-anchor":"middle"},fmt(u));
    }
    node("text", {x:430,y:337,"text-anchor":"middle"}, eye ? "Time [UI]" : xlabel);
    node("text", {x:20,y:28,"font-weight":"bold"}, series[0].tr.name + " [" + series[0].tr.unit + "]");
    for (const {tr, xs, baud, color, label} of series) {
      node("text", {x:label === "Baseline" ? 546 : 666, y:28, fill:color},label);
      let d = "", prev = -Infinity;
      const step = eye ? 1 : Math.max(1, Math.ceil(xs.length / 3000));
      for (let i=0;i<xs.length;i+=step) {
        if (eye && xs[i]*baud > 320) break;
        let min = i, max = i;
        for (let j=i+1;j<Math.min(xs.length,i+step);j++) {
          if (tr.values[j] < tr.values[min]) min = j;
          if (tr.values[j] > tr.values[max]) max = j;
        }
        for (const k of min === max ? [min] : [Math.min(min,max),Math.max(min,max)]) {
          const u = eye ? (xs[k]*baud)%2 : xs[k], v = tr.values[k];
          if (!Number.isFinite(v)) { prev = Infinity; continue; }
          d += (!d || (eye && u < prev) ? "M" : "L") + x(u).toFixed(2) + " " + y(v).toFixed(2);
          prev = u;
        }
      }
      node("path", {d, fill:"none", stroke:color, "stroke-width":eye ? 1.1 : 1.7, opacity:eye ? 0.22 : 0.9});
    }
    return svg;
  }
  function plots(root, rec, base) {
    const r = result(rec), a = result(base);
    if (!r?.traces?.length || !r.x?.length) return;
    const controls = add(root, "section");
    const picker = add(controls, "select");
    picker.setAttribute("aria-label","Trace");
    r.traces.forEach((tr,i) => add(picker,"option", tr.name + " [" + tr.unit + "]").value = i);
    const eyes = add(controls, "input");
    eyes.type = "checkbox";
    eyes.id = "exp-eyes";
    eyes.disabled = r.kind !== "transient";
    add(controls, "label","Raw eyes · first 320 UI").htmlFor = eyes.id;
    const holder = add(root, "div");
    holder.className = "exp-charts";
    function draw() {
      holder.replaceChildren();
      const tr = r.traces[+picker.value];
      const overlay = a?.kind === r.kind && a.xlabel === r.xlabel &&
        a.traces?.find(t => t.name === tr.name && t.unit === tr.unit);
      const series = [{tr, xs:r.x, baud:rec.payload.schematic.globals.baud, label:"Current", color:"#12689b"}];
      if (overlay) series.unshift({tr:overlay,xs:a.x,baud:base.payload.schematic.globals.baud,label:"Baseline",color:"#c05216"});
      let lo = Infinity, hi = -Infinity, xmin = Infinity, xmax = -Infinity;
      for (const s of series) {
        for (const v of s.tr.values) if (Number.isFinite(v)) { lo = Math.min(lo,v); hi = Math.max(hi,v); }
        for (const u of s.xs) { xmin = Math.min(xmin,u); xmax = Math.max(xmax,u); }
      }
      if (!Number.isFinite(lo)) return;
      if (lo === hi) { lo -= 1; hi += 1; }
      const range = [eyes.checked ? 0 : xmin,eyes.checked ? 2 : xmax,lo,hi];
      for (const group of eyes.checked ? series.map(s => [s]) : [series]) {
        holder.append(chart(group,eyes.checked,r.xlabel || "x",range));
      }
      if (base && !overlay) add(holder,"p","No matching baseline trace on this axis.");
    }
    // Lead with the probe whose swing changed most relative to the baseline.
    if (base) {
      const ma = metrics(base), mb = metrics(rec);
      let best = 0;
      r.traces.forEach((tr,i) => {
        const k = tr.name + " peak-to-peak [" + tr.unit + "]";
        const delta = Math.abs(mb.get(k) - ma.get(k)) / (Math.abs(ma.get(k)) || 1);
        if (delta > best) { best = delta; picker.value = i; }
      });
    }
    picker.onchange = eyes.onchange = draw;
    button(controls, "Download SVG", () => {
      for (const svg of holder.querySelectorAll("svg")) {
        download("photonflux-" + (svg.textContent.includes("Baseline") ? "comparison" : "current") + ".svg",
          new XMLSerializer().serializeToString(svg), "image/svg+xml");
      }
    });
    draw();
  }

  async function makeLink(rec) {
    const json = new Blob([JSON.stringify(rec)]);
    if (json.size > 64000000) throw Error("Too large for a link. Send the experiment JSON instead.");
    const stream = json.stream().pipeThrough(new CompressionStream("gzip"));
    const bytes = new Uint8Array(await new Response(stream).arrayBuffer());
    if (bytes.length > 750000) throw Error("Too large for a link. Send the experiment JSON instead.");
    let raw = "";
    for (let i=0;i<bytes.length;i+=16384) raw += String.fromCharCode(...bytes.subarray(i,i+16384));
    return location.href.split("#")[0] + "#experiment=" + btoa(raw);
  }
  function share(rec) {
    const root = open("Share experiment");
    add(root,"strong",stamp(rec));
    add(root,"p","Includes the simulation inputs, results, plots as trace data and available model fingerprints. No upload. The recipient needs access to this app URL.");
    if (rec === current() && pfStale()) add(root,"p","This exports the last run. Rerun to include your edits.");
    const notes = add(root,"textarea");
    notes.placeholder = "Conclusions, assumptions or next steps…";
    notes.value = rec.notesText || "";
    const actions = add(root,"section");
    const option = add(root,"section");
    const include = add(option,"input");
    include.type = "checkbox";
    include.id = "exp-sources";
    add(option,"label","Include available Verilog-A source files for this design").htmlFor = include.id;
    const bundle = async () => {
      const bundle = {...rec,notesText:notes.value};
      delete bundle.signature;
      delete bundle.sources;
      if (!include.checked) return bundle;
      const types = new Set();
      function collect(sch) {
        for (const i of Object.values(sch.instances)) types.add(i.type);
        for (const sub of Object.values(sch.subcircuits || {})) collect(sub.schematic);
      }
      collect(rec.schematic);
      bundle.sources = {};
      for (const type of types) {
        const hash = rec.manifest?.model_sha256?.[type];
        if (!hash) continue;
        const file = await (await fetch("/api/veriloga?type=" + encodeURIComponent(type))).json();
        if (!file.ok) throw Error("Missing source for " + type);
        const digest = await crypto.subtle.digest("SHA-256",new TextEncoder().encode(file.source));
        if (Array.from(new Uint8Array(digest), n => n.toString(16).padStart(2,"0")).join("") !== hash)
          throw Error("Model changed since simulation: " + type);
        bundle.sources[type] = file;
      }
      return bundle;
    };
    button(actions,"Download experiment JSON",async () => {
      try { download("experiment.json",JSON.stringify(await bundle()),"application/json"); }
      catch (e) { msg.textContent = e.message; }
    });
    const msg = add(root,"p");
    button(actions,"Create link",async () => {
      try {
        const url = await makeLink(await bundle());
        msg.replaceChildren();
        const box = add(msg,"input");
        box.readOnly = true;
        box.value = url;
        box.select();
        button(msg,"Copy",async () => {
          try { await navigator.clipboard.writeText(url); msg.textContent = "Copied."; }
          catch { box.select(); }
        });
      } catch (e) { msg.textContent = e.message; }
    });
    plots(root,rec);
    const details = add(root,"details");
    add(details,"summary","Solver versions and Verilog-A fingerprints");
    add(details,"pre",JSON.stringify(rec.manifest || {},null,2));
  }
  window.previewExperiment = rec => {
    if (rec.format !== "photonflux-1" || !rec.schematic?.instances || !rec.payload?.schematic) throw Error("Invalid experiment");
    const root = open("Shared experiment");
    add(root,"strong",stamp(rec));
    add(root,"p",rec.notesText || "");
    if (rec.sources) add(root,"p","Bundled sources are for reference. Reruns use the locally installed models.");
    add(root,"p","Only open a circuit from a source you trust. Opening adds it to your local workspace.");
    button(root,"Open in new tab",() => {
      rec.id = Date.now() + "-import-" + Math.random().toString(36).slice(2);
      rec.source = "Imported";
      rec.signature = key(rec.payload);
      restore(rec);
      storeRun(rec);
    });
    plots(root,rec);
    const t = add(root,"table");
    for (const [k,v] of metrics(rec)) {
      const row = add(t,"tr");
      add(row,"td",k);
      add(row,"td",fmt(v));
    }
  };
  async function loadLink() {
    if (!location.hash.startsWith("#experiment=")) return;
    try {
      const raw = atob(location.hash.slice(12));
      const bytes = Uint8Array.from(raw, c => c.charCodeAt(0));
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
      const reader = stream.getReader(), chunks = [];
      let size = 0;
      while (true) {
        const {done,value} = await reader.read();
        if (done) break;
        if ((size += value.length) > 64000000) { await reader.cancel(); throw Error("Experiment too large"); }
        chunks.push(value);
      }
      previewExperiment(JSON.parse(await new Blob(chunks).text()));
      window.history.replaceState(null, "", location.pathname + location.search);
    } catch (e) { setHint("Could not read experiment link: " + e.message,true); }
  }
  window.initExperiments = () => {
    ready = true;
    try { openHistory(); } catch { storageError = "History is session-only."; }
    fetch("/api/manifest").then(r => r.json()).then(m => { manifest = m; }).catch(() => {});
    el("pin-run").onclick = () => pin(current()?.id === baseline?.id ? null : current());
    el("history-run").onclick = showHistory;
    el("compare-run").onclick = () => compareExperiments();
    el("share-run").onclick = () => share(current());
    el("exp-close").onclick = () => el("experiments").close();
    document.addEventListener("change", updateExperimentBar);
    window.addEventListener("hashchange",loadLink);
    loadLink();
    updateExperimentBar();
  };
})();
