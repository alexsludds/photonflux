// SKY130 transistors for the labs that size circuits: BSIM4, tabulated by
// scripts/capture_fet_tables.py into fet-lab.gz. Every value there is per micron of
// width, and the PFET's voltages and currents are flipped so that both read like an NFET.

let FET = null;                          // the tables, once loaded
const FET_VDD = 1.8, FET_KT4 = 4 * 1.380649e-23 * 300;
async function fetLoad() {
  if (FET) return;
  const res = await fetch("/fet-lab.gz");
  if (!res.ok) throw new Error("Transistor tables unavailable");
  FET = JSON.parse(await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).text());
}

// ---------------- small signals ----------------
// Index and fraction of x on a sorted grid, held at its ends.
function fetSpot(grid, x) {
  let lo = 0, hi = grid.length - 1;
  if (x <= grid[0]) return [0, 0];
  if (x >= grid[hi]) return [hi - 1, 1];
  while (hi - lo > 1) { const m = lo + hi >> 1; if (grid[m] <= x) lo = m; else hi = m; }
  return [lo, (x - grid[lo]) / (grid[hi] - grid[lo])];
}
// Everything about one micron of `kind` ("n" or "p") at a bias point, body at the source.
// Values that span decades below threshold are interpolated by their logarithm.
function fetAt(kind, vgs, vds, length = .15, corner = "tt") {
  const { small, lengths } = FET, t = small[kind][corner][lengths.indexOf(length)], n = small.vds.length;
  const [i, f] = fetSpot(small.vgs, vgs), [j, g] = fetSpot(small.vds, vds), out = { vgs, vds };
  for (const key of ["id", "gm", "gds", "gmb", "cgg", "cgd", "cdg", "cdd"]) {
    const a = t[key], p = i * n + j, corners = [a[p], a[p + 1], a[p + n], a[p + n + 1]];
    const log = key[0] !== "c" && corners.every(x => x > 0), u = log ? corners.map(Math.log) : corners;
    const v = (u[0] * (1 - g) + u[1] * g) * (1 - f) + (u[2] * (1 - g) + u[3] * g) * f;
    out[key] = log ? Math.exp(v) : v;
  }
  out.gmid = out.gm / out.id;
  out.ft = out.gm / (2 * Math.PI * out.cgg);
  return out;
}
// The gate voltage at which one micron carries `density` [A per micron], and what it does there.
const fetGate = (kind, density, vds, length, corner) => labRoot(v => Math.log(fetAt(kind, v, vds, length, corner).id / density), .05, FET_VDD, 40);
const fetCarrying = (kind, density, vds, length, corner) => fetAt(kind, fetGate(kind, density, vds, length, corner), vds, length, corner);
// The bias that gives a gm/ID [1/V]. It falls steadily with gate voltage above .15 V.
const fetWithGmid = labMemo(({ kind, gmid, vds, length, corner }) => fetAt(kind, labRoot(v => gmid - fetAt(kind, v, vds, length, corner).gmid, .15, FET_VDD, 40), vds, length, corner));

// ---------------- large signals ----------------
// One transistor of the shortest length, current and charges against three voltages.
// Fills `o` with id, qg, qd, qs and their derivatives by vgs, vds and vsb: o[4 q + 0..3].
function fetLarge(kind, vgs, vds, vsb, o) {
  const T = fetTables(), { t } = T[kind], [nb, ng, nd] = T.size;
  const xg = Math.min(ng - 1.000001, Math.max(0, (vgs - T.g0) / T.dg)), ig = xg | 0, fg = xg - ig;
  let id = 0, ib = 0;
  while (id < nd - 2 && T.d[id + 1] <= vds) id++;
  while (ib < nb - 2 && T.b[ib + 1] <= vsb) ib++;
  const hd = T.d[id + 1] - T.d[id], hb = T.b[ib + 1] - T.b[ib], fd = (vds - T.d[id]) / hd, fb = (vsb - T.b[ib]) / hb;
  const base = ((ib * ng + ig) * nd + id) * 4, sd = 4, sg = nd * 4, sb = ng * nd * 4;
  for (let q = 0; q < 4; q++) {
    const p = base + q;
    const a00 = t[p], a01 = t[p + sd], a10 = t[p + sg], a11 = t[p + sg + sd];
    const b00 = t[p + sb], b01 = t[p + sb + sd], b10 = t[p + sb + sg], b11 = t[p + sb + sg + sd];
    const c00 = a00 + (b00 - a00) * fb, c01 = a01 + (b01 - a01) * fb, c10 = a10 + (b10 - a10) * fb, c11 = a11 + (b11 - a11) * fb;
    const lo = c00 + (c01 - c00) * fd, hi = c10 + (c11 - c10) * fd;
    o[q * 4] = lo + (hi - lo) * fg;
    o[q * 4 + 1] = (hi - lo) / T.dg;
    o[q * 4 + 2] = ((c01 - c00) * (1 - fg) + (c11 - c10) * fg) / hd;
    o[q * 4 + 3] = (((b00 - a00) * (1 - fd) + (b01 - a01) * fd) * (1 - fg) + ((b10 - a10) * (1 - fd) + (b11 - a11) * fd) * fg) / hb;
  }
}
const fetTables = (() => {               // the four tables side by side, for speed
  let made = null;
  return () => {
    if (made) return made;
    const { vgs, vds, vsb } = FET.large, pack = k => {
      const { id, qg, qd, qs } = FET.large[k], t = new Float64Array(id.length * 4);
      for (let i = 0; i < id.length; i++) { t[4 * i] = id[i]; t[4 * i + 1] = qg[i]; t[4 * i + 2] = qd[i]; t[4 * i + 3] = qs[i]; }
      return { t };
    };
    return made = { n: pack("n"), p: pack("p"), size: [vsb.length, vgs.length, vds.length], g0: vgs[0], dg: vgs[1] - vgs[0], d: Float64Array.from(vds), b: Float64Array.from(vsb) };
  };
})();

// A transient of a small circuit with a fixed step, by the trapezoidal rule after one backward Euler step.
//   free    names of the nodes to solve; every other node is a source
//   source  { name: volts, or Float64Array of volts per step }
//   fets    [{ kind, w, d, g, s, b }]   w in microns
//   parts   [{ c or r, a, b }], or [{ l, rs, a, b }]: an inductor with its series resistance, which must not be zero
//   start   { node: volts }             a guess for the operating point
// Returns the voltages of all nodes, per step, and `flow(name)`, the current out of a source.
function fetTransient({ free, source, fets, parts = [], start = {}, h, steps }) {
  const names = [...free, ...Object.keys(source)], n = free.length, N = names.length, at = Object.fromEntries(names.map((k, i) => [k, i]));
  const wave = names.map(() => new Float64Array(steps)), given = names.map(k => source[k]), max = Math.max, abs = Math.abs;
  const V = new Float64Array(N), I = new Float64Array(N), Q = new Float64Array(N), G = new Float64Array(N * N), C = new Float64Array(N * N);
  const Q0 = new Float64Array(N), I0 = new Float64Array(N), J = new Float64Array(n * n), r = new Float64Array(n), o = new Float64Array(16);
  const F = fets.map(f => ({ ...f, d: at[f.d], g: at[f.g], s: at[f.s], b: at[f.b], sign: f.kind === "p" ? -1 : 1 })), P = parts.filter(p => p.l === undefined).map(p => ({ ...p, a: at[p.a], b: at[p.b] }));
  const coils = parts.filter(p => p.l !== undefined).map(p => ({ ...p, a: at[p.a], b: at[p.b], amps: 0, volts: 0, y: 0, kept: 0 }));   // a conductance y and a kept current per step
  const wind = (rate, lag) => { for (const c of coils) { c.y = 1 / (c.rs + rate * c.l); c.kept = c.y * (c.amps * (rate * c.l - (lag ? c.rs : 0)) + (lag ? c.volts : 0)); } };
  function load() {
    I.fill(0); Q.fill(0); G.fill(0); C.fill(0);
    for (const { kind, w, d: dd, g, s: ss, b, sign } of F) {
      const swap = sign * (V[dd] - V[ss]) < 0, d = swap ? ss : dd, s = swap ? dd : ss;
      fetLarge(kind, sign * (V[g] - V[s]), sign * (V[d] - V[s]), sign * (V[s] - V[b]), o);
      const id = o[0] * w * sign;
      I[d] += id; I[s] -= id;
      const q = [o[4] * w * sign, o[8] * w * sign, o[12] * w * sign], pins = [g, d, s];
      for (let k = 0; k < 3; k++) { Q[pins[k]] += q[k]; Q[b] -= q[k]; }
      for (let k = 0; k < 4; k++) {        // the signs of voltage and current cancel in every slope
        const a = o[k * 4 + 1] * w, e = o[k * 4 + 2] * w, u = o[k * 4 + 3] * w, M = k ? C : G, plus = (k ? pins[k - 1] : d) * N, minus = (k ? b : s) * N;
        M[plus + g] += a; M[plus + d] += e; M[plus + s] += u - a - e; M[plus + b] -= u;
        M[minus + g] -= a; M[minus + d] -= e; M[minus + s] -= u - a - e; M[minus + b] += u;
      }
    }
    for (const { r: R, c, a, b } of P) {
      const M = R ? G : C, x = R ? 1 / R : c, y = (V[a] - V[b]) * x, K = R ? I : Q;
      K[a] += y; K[b] -= y;
      M[a * N + a] += x; M[b * N + b] += x; M[a * N + b] -= x; M[b * N + a] -= x;
    }
    for (const { a, b, y, kept } of coils) {
      const amps = (V[a] - V[b]) * y + kept;
      I[a] += amps; I[b] -= amps;
      G[a * N + a] += y; G[b * N + b] += y; G[a * N + b] -= y; G[b * N + a] -= y;
    }
    for (let i = 0; i < n; i++) { I[i] += 1e-9 * V[i]; G[i * N + i] += 1e-9; }
  }
  // Newton on I + (Q - Q0) * rate + lag = 0
  function solve(rate, lag) {
    wind(rate, lag);
    for (let turn = 0; turn < 60; turn++) {
      load();
      for (let i = 0; i < n; i++) {
        r[i] = -(I[i] + (Q[i] - Q0[i]) * rate + (lag ? I0[i] : 0));
        for (let j = 0; j < n; j++) J[i * n + j] = G[i * N + j] + C[i * N + j] * rate;
      }
      for (let k = 0; k < n; k++) {
        let p = k;
        for (let i = k + 1; i < n; i++) if (abs(J[i * n + k]) > abs(J[p * n + k])) p = i;
        if (p !== k) { for (let j = k; j < n; j++) { const x = J[k * n + j]; J[k * n + j] = J[p * n + j]; J[p * n + j] = x; } const x = r[k]; r[k] = r[p]; r[p] = x; }
        for (let i = k + 1; i < n; i++) {
          const m = J[i * n + k] / J[k * n + k];
          if (m) { for (let j = k + 1; j < n; j++) J[i * n + j] -= m * J[k * n + j]; r[i] -= m * r[k]; }
        }
      }
      let worst = 0;
      for (let i = n - 1; i >= 0; i--) {
        for (let j = i + 1; j < n; j++) r[i] -= J[i * n + j] * r[j];
        r[i] /= J[i * n + i];
        worst = max(worst, abs(r[i]));
      }
      const cut = (worst > .3 ? .3 / worst : 1) * (turn > 15 ? .5 : 1);    // half steps settle a cycle between two cells of the tables
      for (let i = 0; i < n; i++) V[i] += r[i] * cut;
      if (worst < 1e-5) return true;
    }
    return false;
  }
  const settle = () => { for (const c of coils) { c.volts = V[c.a] - V[c.b]; c.amps = c.volts * c.y + c.kept; } };
  const flows = names.slice(n).map(() => new Float64Array(steps));
  let good = true;
  for (let i = 0; i < N; i++) V[i] = i < n ? start[names[i]] ?? .9 : given[i].length ? given[i][0] : given[i];
  good = solve(0) && good;
  load(); Q0.set(Q); I0.fill(0); settle();
  for (let k = 0; k < steps; k++) {
    if (k) {
      for (let i = n; i < N; i++) if (given[i].length) V[i] = given[i][k];
      const first = k === 1;
      good = solve(first ? 1 / h : 2 / h, !first) && good;
      load();
      for (let i = 0; i < N; i++) {
        const dq = first ? (Q[i] - Q0[i]) / h : (Q[i] - Q0[i]) * 2 / h - I0[i];   // charging current at this step
        if (i >= n) flows[i - n][k] = I[i] + dq;
        I0[i] = i < n ? I[i] : dq;
      }
      settle();
      for (let i = 0; i < N; i++) Q0[i] = Q[i];
    } else for (let i = n; i < N; i++) flows[i - n][k] = I[i];
    for (let i = 0; i < N; i++) wave[i][k] = V[i];
  }
  return { good, v: Object.fromEntries(names.map((k, i) => [k, wave[i]])), flow: k => flows[names.indexOf(k) - n] };
}

// The shortest NFET at a bias point with its body `vsb` below its source: current and conductances per
// micron, and the capacitances between drain, gate and source as c[row][column], body at ac ground.
function fetBody(vgs, vds, vsb = 0) {
  const T = FET.body, nd = T.vds.length, ng = T.vgs.length, [k, h] = fetSpot(T.vsb, vsb), [i, f] = fetSpot(T.vgs, vgs), [j, g] = fetSpot(T.vds, vds), out = { vgs, vds, vsb };
  const read = key => {
    const a = T[key], log = key[0] !== "c", u = [];
    for (const b of [k, k + 1]) for (const v of [i, i + 1]) for (const d of [j, j + 1]) u.push(a[(b * ng + v) * nd + d]);
    const use = log && u.every(x => x > 0), w = use ? u.map(Math.log) : u, mix = o => (w[o] * (1 - g) + w[o + 1] * g) * (1 - f) + (w[o + 2] * (1 - g) + w[o + 3] * g) * f;
    const v = mix(0) * (1 - h) + mix(4) * h;
    return use ? Math.exp(v) : v;
  };
  for (const key of ["id", "gm", "gds", "gmb"]) out[key] = read(key);
  out.c = ["d", "g", "s"].map(a => ["d", "g", "s"].map(b => read("c" + a + b)));
  out.cgg = out.c[1][1];
  out.gmid = out.gm / out.id;
  return out;
}

// Small-signal analysis of a linear circuit by nodal equations.
//   nodes   names, ordered so that connected ones are close together; any other name is ac ground
//   parts   [{ r or c, a, b }], or [{ l, rs, a, b }]: an inductor with its series resistance
//   fets    [{ w, d, g, s, m }]     m from fetBody or fetAt (then the source must be ac ground)
//   noisy   leave a resistor out of the noise with quiet: true
// `at(f, inject)` gives node voltages for currents { node: amps } into nodes; `back(f, node)` gives the
// transfer from a current into each node to the voltage of `node`, or to a sum [[node, re, im]] of voltages
// with those weights; both read by re[i], im[i], i = index(name).
function fetAc({ nodes, parts, fets = [] }) {
  const n = nodes.length, at = new Map(nodes.map((k, i) => [k, i])), of = k => at.has(k) ? at.get(k) : -1;
  const G = new Float64Array(n * n), C = new Float64Array(n * n), coils = [], sources = [];
  const add = (M, i, j, x) => { if (i >= 0 && j >= 0) M[i * n + j] += x; };
  const pair = (M, a, b, x) => { add(M, a, a, x); add(M, b, b, x); add(M, a, b, -x); add(M, b, a, -x); };
  for (const p of parts) {
    const a = of(p.a), b = of(p.b);
    if (p.l !== undefined) { coils.push([a, b, p.l, p.rs || 0]); if (p.rs) sources.push({ a, b, coil: coils.length - 1, name: "inductors" }); }
    else if (p.r !== undefined) { pair(G, a, b, 1 / p.r); if (!p.quiet) sources.push({ a, b, psd: FET_KT4 / p.r, name: p.name || "resistors" }); }
    else pair(C, a, b, p.c);
  }
  for (const { w, d: D, g: g_, s: S_, m, name } of fets) {
    const d = of(D), g = of(g_), s = of(S_), pins = [d, g, s];
    const c = m.c || [[m.cdd, -m.cdg, 0], [-m.cgd, m.cgg, 0], [0, 0, 0]];
    for (const [row, sign] of [[d, w], [s, -w]]) { add(G, row, g, sign * m.gm); add(G, row, d, sign * m.gds); add(G, row, s, -sign * (m.gm + m.gds + m.gmb)); }
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) add(C, pins[i], pins[j], w * c[i][j]);
    sources.push({ a: d, b: s, psd: FET_KT4 * w * (m.gm + m.gds + m.gmb), name: name || "transistors" });
  }
  let band = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (G[i * n + j] || C[i * n + j]) band = Math.max(band, Math.abs(i - j));
  for (const [a, b] of coils) if (a >= 0 && b >= 0) band = Math.max(band, Math.abs(a - b));
  const R = new Float64Array(n * n), X = new Float64Array(n * n), re = new Float64Array(n), im = new Float64Array(n);
  let ready = null;
  function factor(f) {                     // LU in place, without pivoting: every node has a path to ground
    if (ready === f) return;
    ready = f;
    const w = 2 * Math.PI * f;
    for (let i = 0; i < n; i++) for (let j = Math.max(0, i - band), end = Math.min(n, i + band + 1); j < end; j++) { const k = i * n + j; R[k] = G[k]; X[k] = w * C[k]; }
    for (const [a, b, l, rs] of coils) {
      const q = 1 / (rs * rs + w * w * l * l || 1e-18), x = rs * q, y = -w * l * q;
      pair(R, a, b, x); pair(X, a, b, y);
    }
    for (let k = 0; k < n; k++) {
      const pr = R[k * n + k], px = X[k * n + k], q = 1 / (pr * pr + px * px), end = Math.min(n, k + band + 1);
      for (let i = k + 1; i < end; i++) {
        const a = R[i * n + k], b = X[i * n + k];
        if (!a && !b) continue;
        const mr = (a * pr + b * px) * q, mx = (b * pr - a * px) * q;
        R[i * n + k] = mr; X[i * n + k] = mx;
        for (let j = k + 1; j < end; j++) { const c = R[k * n + j], d = X[k * n + j]; R[i * n + j] -= mr * c - mx * d; X[i * n + j] -= mr * d + mx * c; }
      }
    }
  }
  const divide = i => { const c = R[i * n + i], d = X[i * n + i], q = 1 / (c * c + d * d), x = re[i]; re[i] = (x * c + im[i] * d) * q; im[i] = (im[i] * c - x * d) * q; };
  const take = (i, k, j) => { re[i] -= R[k] * re[j] - X[k] * im[j]; im[i] -= R[k] * im[j] + X[k] * re[j]; };
  const out = { re, im, index: of };
  out.at = (f, inject) => {
    factor(f);
    re.fill(0); im.fill(0);
    for (const k in inject) re[of(k)] += inject[k];
    for (let i = 0; i < n; i++) for (let j = Math.max(0, i - band); j < i; j++) take(i, i * n + j, j);
    for (let i = n - 1; i >= 0; i--) { for (let j = i + 1; j < Math.min(n, i + band + 1); j++) take(i, i * n + j, j); divide(i); }
    return out;
  };
  out.back = (f, node) => {
    factor(f);
    re.fill(0); im.fill(0);
    if (typeof node === "string") re[of(node)] = 1; else for (const [k, a, b] of node) { re[of(k)] += a; im[of(k)] += b; }
    for (let i = 0; i < n; i++) { for (let j = Math.max(0, i - band); j < i; j++) take(i, j * n + i, j); divide(i); }
    for (let i = n - 1; i >= 0; i--) for (let j = i + 1; j < Math.min(n, i + band + 1); j++) take(i, j * n + i, j);
    return out;
  };
  // Noise at `node` [V^2/Hz], split by the names of its sources. Leaves `back` in re and im.
  out.noise = (f, node) => {
    out.back(f, node);
    const by = {}, w = 2 * Math.PI * f;
    for (const { a, b, psd, coil, name } of sources) {
      const x = (a < 0 ? 0 : re[a]) - (b < 0 ? 0 : re[b]), y = (a < 0 ? 0 : im[a]) - (b < 0 ? 0 : im[b]);
      const s = psd ?? FET_KT4 * coils[coil][3] / (coils[coil][3] ** 2 + (w * coils[coil][2]) ** 2);
      by[name] = (by[name] || 0) + s * (x * x + y * y);
    }
    return by;
  };
  return out;
}

// Where a curve [x, y dB] has fallen 3 dB below its start, by straight lines in log x.
function fetBandwidth(freq, db, drop = 3) {
  for (let i = 1; i < freq.length; i++) if (db[i] < db[0] - drop) {
    const t = (db[i - 1] - (db[0] - drop)) / (db[i - 1] - db[i]);
    return Math.exp(Math.log(freq[i - 1]) + t * Math.log(freq[i] / freq[i - 1]));
  }
  return freq.at(-1);
}

// ---------------- the design as a schematic ----------------
// Builds the sheet that the editor opens. Pins read "ID,pin"; `gnd` and `rail` hang a symbol of their own on a pin.
function fetSheet() {
  const instances = {}, wires = [], probes = [], colors = ["#6ecbf5", "#e6862c", "#68bf77", "#c47ad9", "#dc2626"];
  const sheet = {
    add(id, type, x, y, settings = {}, turn = {}) { instances[id] = { type, x, y, rot: 0, ...turn, settings }; return sheet; },
    wire(...pins) { for (let i = 1; i < pins.length; i++) wires.push({ from: pins[i - 1], to: pins[i] }); return sheet; },
    gnd(pin, x, y) { const id = "G" + (Object.keys(instances).length + 1); sheet.add(id, "ground", x, y); return sheet.wire(pin, id + ",p1"); },
    probe(name, at) { probes.push({ name, at, color: colors[probes.length % colors.length] }); return sheet; },
    into(sch, analysis, settings) {
      Object.assign(sch, { instances, wires, probes, notes: [] });
      delete sch.globals;
      for (const k of Object.keys(analysis)) delete analysis[k];
      Object.assign(analysis, settings);
    },
  };
  return sheet;
}
const fetNfet = (w, m = {}) => ({ w_um: 5, l_um: .15, m: +(w / 5).toPrecision(5), ...m });

// ---------------- small drawings of circuits ----------------
// Strokes on a 320 x 200 board. Each takes the place of its upper or left pin.
const fetArt = {
  line: (...p) => `<path class="fa-w" d="M${p.map(q => q.join(" ")).join("L")}"/>`,
  // gate on the left, drain up (or source up for a PFET)
  fet: (x, y, k = "a", p = false) => `<path class="fa-p lk-${k}" d="M${x - 34} ${y + 25}h${p ? 9 : 16}M${x - 18} ${y + 10}v30M${x - 11} ${y + 8}v34M${x - 11} ${y + 13}H${x}V${y}M${x - 11} ${y + 37}H${x}V${y + 50}"/>${p ? `<circle class="fa-p lk-${k}" cx="${x - 21.5}" cy="${y + 25}" r="3.5"/>` : `<path class="fa-p lk-${k}" d="M${x - 7} ${y + 33}l6 4l-6 4"/>`}`,
  res: (x, y, down = true) => down ? `<path class="fa-w" d="M${x} ${y}v6l6 3l-12 6l12 6l-12 6l12 6l-6 3v4"/>` : `<path class="fa-w" d="M${x} ${y}h6l3 -6l6 12l6 -12l6 12l6 -12l3 6h4"/>`,
  cap: (x, y) => `<path class="fa-w" d="M${x} ${y}v14M${x - 9} ${y + 14}h18M${x - 9} ${y + 20}h18M${x} ${y + 20}v14"/>`,
  coil: (x, y) => `<path class="fa-w" d="M${x} ${y}h4q0 -9 7 -9t7 9q0 -9 7 -9t7 9q0 -9 7 -9t7 9h4"/>`,
  gnd: (x, y) => `<path class="fa-w" d="M${x - 9} ${y}h18M${x - 5} ${y + 4}h10M${x - 2} ${y + 8}h4"/>`,
  rail: (x, y) => `<path class="fa-w" d="M${x - 11} ${y}h22"/>`,
  sink: (x, y) => `<circle class="fa-w" cx="${x}" cy="${y + 17}" r="11"/><path class="fa-w" d="M${x} ${y}v6M${x} ${y + 28}v6M${x} ${y + 11}v11m-4 -4l4 4l4 -4"/>`,
  wave: (x, y) => `<circle class="fa-w" cx="${x}" cy="${y + 17}" r="11"/><path class="fa-w" d="M${x} ${y}v6M${x} ${y + 28}v6M${x - 6} ${y + 17}q3 -7 6 0t6 0"/>`,
  dot: (x, y) => `<circle class="fa-dot" cx="${x}" cy="${y}" r="2.6"/>`,
  text: (x, y, s, k = "ref", anchor = "start") => `<text class="lk-t-${k}" x="${x}" y="${y}" text-anchor="${anchor}">${s}</text>`,
};
const fetDraw = (svg, parts, box = "0 0 320 200") => { svg.setAttribute("viewBox", box); svg.innerHTML = `<g class="fa">${parts.join("")}</g>`; };
