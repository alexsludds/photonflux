/* photonflux circuit engine: DC operating point, fixed-step BDF2 transient,
 * the transient's adjoint and small-signal solves of one circuit.
 *
 * Portable C with no dependency but libm. It is compiled with a set of
 * generated device kinds (see core.h) into a Python extension library, an
 * IBIS-AMI model or a WebAssembly module.
 *
 * The equations are f(y, t) + dq(y)/dt = 0. Their linear part is one sparse
 * matrix pair G, C; each device's nonlinear part touches few unknowns, which
 * the LU factorization eliminates last. A time step then costs one pass over
 * the linear factors, and per iteration only the devices and the tail. */
#include "core.h"

#define T double
#define MAG fabs
#define N(name) d_##name
#include "lu.h"
#undef T
#undef MAG
#undef N

#ifndef PF_NO_AC
typedef double _Complex cplx;
#define T cplx
#define MAG(x) (fabs(__real__(x)) + fabs(__imag__(x)))
#define N(name) z_##name
#include "lu.h"
#undef T
#undef MAG
#undef N
#endif

enum { ITERATIONS = 40 };
static const double TOL = 1e-5;       /* circulax's transient Newton tolerance */
static const double TIGHT = 1e-3;     /* converged: error in units of TOL */
static const double DAMP = 0.5;       /* most one iteration may change y */
static const double LEAK = 1e-9;      /* on the DC Newton matrix, not residual */

typedef struct {
  const pf_kind *k;
  int n;
  double *p, *c, *t;      /* t: per device, the time and its waveforms */
  const int32_t *u, *w;
} group;

typedef struct {          /* w(t), piecewise linear */
  int row, n, at;         /* row -1: only devices read it */
  double k0, k1, period, now;
  const double *t, *v;
} table;

typedef struct {          /* G + alpha C + leak + slopes, factored */
  double alpha, leak;
  int ready;              /* pivots chosen */
  char *kept;             /* pattern slots it uses */
  int *Ap, *Ai, *from;    /* compressed pattern, and each entry's slot */
  double *Ax;
  d_lu F;
  int *rp, *ep, *Np, *Ni; /* tail place of each nonlinear equation and slope */
  double *Nx, *s;         /* summed slopes; each device's own, as factored */
} matrix;

struct pf_circuit {
  int n, ng, nl, ntab;
  group *g;
  table *tab;
  const double *feed;
  int np, nn, nz, ne;     /* parameters; nonlinear equations, inputs, slopes */
  int *zi, *ri, *uf;      /* their unknowns and equations (n: ground) */
  int *Ap, *Ai;           /* pattern of everything, by columns */
  double *G, *C, *b;
  int *ls, *gs, *cs, *es, *ds;  /* slots: linear entries, stamps, slopes, diagonal */
  char *rtail, *ctail, *nls;
  int *Cp, *Ci;           /* the entries of C that are not zero */
  double *Cx;
  double *f, *q, *df, *dq;
  double *store;
  int32_t *ustore, *wstore;
  matrix dc, tr;
  /* transient */
  double t, t0, h, *y, *y1, *qc, *qc1, *qd, *qd1, *r, *w, *w2, rate;
  int64_t step;
  int64_t iterations, factored, chosen;
  /* adjoint */
  double *l1, *l2, *m, *v;
};

#define NEW(n, type) ((type *)calloc((size_t)(n) + 1, sizeof(type)))

/* ------------------------------------------------------------------------
   building */

static int slot_of(const pf_circuit *c, int i, int j) {
  int a = c->Ap[j], b = c->Ap[j + 1] - 1;
  while (a < b) {
    const int m = (a + b) / 2;
    if (c->Ai[m] < i) a = m + 1; else b = m;
  }
  return a;
}

static int by_value(const void *a, const void *b) {
  const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
  return (x > y) - (x < y);
}

pf_circuit *pf_new(const int32_t *ints, const double *reals) {
  pf_circuit *c = NEW(1, pf_circuit);
  const int n = c->n = ints[1], ng = c->ng = ints[2], nl = c->nl = ints[3];
  c->ntab = ints[4];
  c->g = NEW(ng, group);
  const int32_t *at = ints + 5;
  int nu = 0, nc = 0, nw = 0, stamps = 0, maxq = 0;
  for (int g = 0; g < ng; g++, at += 2) {
    const pf_kind *k = c->g[g].k = pf_kinds[at[0]];
    const int m = c->g[g].n = at[1];
    nu += m * k->nu; nc += m * k->nc; c->np += m * k->np; nw += m * k->nw;
    c->nn += m * k->nr; c->nz += m * k->nz; c->ne += m * k->ns;
    stamps += m * k->ng; maxq += m * k->nq;
  }
  /* own copies: the caller's arrays may go */
  c->ustore = NEW(nu + 2 * nl, int32_t);
  memcpy(c->ustore, at, (nu + 2 * nl) * sizeof(int32_t));
  c->store = NEW(c->np + nc, double);
  double *p = c->store, *k0 = p + c->np;
  const int32_t *u = c->ustore;
  for (int g = 0; g < ng; g++) {
    group *q = &c->g[g];
    q->p = p; q->c = k0; q->u = u;
    p += q->n * q->k->np; k0 += q->n * q->k->nc; u += q->n * q->k->nu;
  }
  const int32_t *lr = u, *lc = u + nl;
  at += nu + 2 * nl;

  /* pattern: linear entries, stamps, slopes and the diagonal */
  const int total = nl + stamps + maxq + c->ne + n;
  int64_t *all = NEW(total, int64_t);
  int m = 0;
#define ENTRY(i, j) do { \
    if ((i) >= 0 && (j) >= 0) all[m++] = (int64_t)(j) * n + (i); } while (0)
  for (int e = 0; e < nl; e++) ENTRY(lr[e], lc[e]);
  c->rtail = NEW(n, char);
  c->ctail = NEW(n, char);
  for (int g = 0; g < ng; g++) {
    const pf_kind *k = c->g[g].k;
    u = c->g[g].u;
    for (int d = 0; d < c->g[g].n; d++, u += k->nu) {
      for (int e = 0; e < k->ng; e++) ENTRY(u[k->g[2 * e]], u[k->g[2 * e + 1]]);
      for (int e = 0; e < k->nq; e++) ENTRY(u[k->q[2 * e]], u[k->q[2 * e + 1]]);
      for (int e = 0; e < k->ns; e++)
        ENTRY(u[k->r[k->s[2 * e]]], u[k->z[k->s[2 * e + 1]]]);
      for (int e = 0; e < k->nr; e++) if (u[k->r[e]] >= 0) c->rtail[u[k->r[e]]] = 1;
      for (int e = 0; e < k->nz; e++) if (u[k->z[e]] >= 0) c->ctail[u[k->z[e]]] = 1;
    }
  }
  for (int i = 0; i < n; i++) ENTRY(i, i);
#undef ENTRY
  qsort(all, m, sizeof *all, by_value);
  int nnz = 0;
  for (int e = 0; e < m; e++) if (!e || all[e] != all[e - 1]) all[nnz++] = all[e];
  c->Ap = NEW(n + 1, int);
  c->Ai = NEW(nnz, int);
  for (int e = 0; e < nnz; e++) { c->Ap[all[e] / n + 1]++; c->Ai[e] = all[e] % n; }
  for (int j = 0; j < n; j++) c->Ap[j + 1] += c->Ap[j];
  free(all);
  c->G = NEW(nnz, double);
  c->C = NEW(nnz, double);
  c->b = NEW(n, double);
  c->nls = NEW(nnz, char);

  /* where each entry goes (slot nnz: ground, never read) */
#define SLOT(i, j) ((i) >= 0 && (j) >= 0 ? slot_of(c, i, j) : nnz)
  c->ls = NEW(nl, int);
  c->gs = NEW(stamps, int);
  c->cs = NEW(maxq, int);
  c->es = NEW(c->ne, int);
  c->ds = NEW(n, int);
  c->zi = NEW(c->nz, int);
  c->ri = NEW(c->nn, int);
  for (int e = 0; e < nl; e++) c->ls[e] = SLOT(lr[e], lc[e]);
  for (int i = 0; i < n; i++) c->ds[i] = slot_of(c, i, i);
  int *gs = c->gs, *cs = c->cs, *es = c->es, *zi = c->zi, *ri = c->ri;
  for (int g = 0; g < ng; g++) {
    const pf_kind *k = c->g[g].k;
    u = c->g[g].u;
    for (int d = 0; d < c->g[g].n; d++, u += k->nu) {
      for (int e = 0; e < k->ng; e++) *gs++ = SLOT(u[k->g[2 * e]], u[k->g[2 * e + 1]]);
      for (int e = 0; e < k->nq; e++) *cs++ = SLOT(u[k->q[2 * e]], u[k->q[2 * e + 1]]);
      for (int e = 0; e < k->ns; e++) {
        const int s = SLOT(u[k->r[k->s[2 * e]]], u[k->z[k->s[2 * e + 1]]]);
        *es++ = s;
        if (s < nnz) c->nls[s] = 1;
      }
      for (int e = 0; e < k->nz; e++) *zi++ = u[k->z[e]] >= 0 ? u[k->z[e]] : n;
      for (int e = 0; e < k->nr; e++) *ri++ = u[k->r[e]] >= 0 ? u[k->r[e]] : n;
    }
  }
#undef SLOT
  /* tables: pointers into a copy of the reals */
  int points = 0;
  c->tab = NEW(c->ntab, table);
  for (int e = 0; e < c->ntab; e++) {
    c->tab[e].row = at[2 * e];
    c->tab[e].n = at[2 * e + 1];
    points += at[2 * e + 1];
  }
  c->wstore = NEW(nw, int32_t);
  memcpy(c->wstore, at + 2 * c->ntab, nw * sizeof(int32_t));
  const int32_t *reads = c->wstore;
  for (int g = 0; g < ng; g++) {
    group *q = &c->g[g];
    if (!q->k->nw) continue;
    q->w = reads;
    q->t = NEW(q->n * (1 + q->k->nw), double);
    reads += q->n * q->k->nw;
  }
  double *own = NEW(2 * points, double);
  const double *from = reals + c->np + 2 * nl + n;
  for (int e = 0; e < c->ntab; e++) {
    table *a = &c->tab[e];
    from += 3;
    memcpy(own, from, 2 * a->n * sizeof(double));
    a->t = own;
    a->v = own + a->n;
    own += 2 * a->n;
    from += 2 * a->n;
  }
  double **work[] = {&c->y, &c->y1, &c->qc, &c->qc1, &c->r, &c->w, &c->w2, &c->l1,
                     &c->l2, &c->m, &c->v};
  for (size_t e = 0; e < sizeof work / sizeof *work; e++) *work[e] = NEW(n + 1, double);
  double **dev[] = {&c->f, &c->q, &c->qd, &c->qd1};
  for (size_t e = 0; e < sizeof dev / sizeof *dev; e++) *dev[e] = NEW(c->nn, double);
  c->df = NEW(c->ne, double);
  c->dq = NEW(c->ne, double);
  c->Cp = NEW(n + 1, int);
  c->Ci = NEW(nnz, int);
  c->Cx = NEW(nnz, double);
  pf_params(c, reals);
  return c;
}

/* New parameter values (the reals of pf_new; table shapes are not re-read). */
void pf_params(pf_circuit *c, const double *R) {
  const int n = c->n, nnz = c->Ap[n];
  memcpy(c->store, R, c->np * sizeof(double));
  R += c->np;
  memset(c->G, 0, (nnz + 1) * sizeof(double));
  memset(c->C, 0, (nnz + 1) * sizeof(double));
  for (int e = 0; e < c->nl; e++) c->G[c->ls[e]] += R[e];
  for (int e = 0; e < c->nl; e++) c->C[c->ls[e]] += R[c->nl + e];
  R += 2 * c->nl;
  memcpy(c->b, R, n * sizeof(double));
  c->b[n] = 0.0;
  R += n;
  const int *gs = c->gs, *cs = c->cs;
  for (int g = 0; g < c->ng; g++) {
    const pf_kind *k = c->g[g].k;
    const double *p = c->g[g].p;
    double *kept = c->g[g].c, sg[k->ng + 1], sq[k->nq + 1], sb[k->nb + 1];
    const int32_t *u = c->g[g].u;
    for (int d = 0; d < c->g[g].n; d++, p += k->np, kept += k->nc, u += k->nu) {
      k->setup(p, kept);
      k->stamp(p, sg, sq, sb);
      for (int e = 0; e < k->ng; e++) c->G[*gs++] += sg[e];
      for (int e = 0; e < k->nq; e++) c->C[*cs++] += sq[e];
      for (int e = 0; e < k->nb; e++) if (u[k->b[e]] >= 0) c->b[u[k->b[e]]] += sb[e];
    }
  }
  int m = 0;
  for (int j = 0; j < n; j++) {
    c->Cp[j] = m;
    for (int p = c->Ap[j]; p < c->Ap[j + 1]; p++)
      if (c->C[p] != 0.0) { c->Ci[m] = c->Ai[p]; c->Cx[m++] = c->C[p]; }
  }
  c->Cp[n] = m;
  for (int e = 0; e < c->ntab; e++) {
    c->tab[e].k0 = R[0];
    c->tab[e].k1 = R[1];
    c->tab[e].period = R[2];
    R += 3 + 2 * c->tab[e].n;
  }
  c->dc.alpha = c->tr.alpha = -1.0;       /* factors are out of date */
}

static void matrix_free(matrix *M) {
  void *all[] = {M->kept, M->Ap, M->Ai, M->from, M->Ax, M->rp, M->ep, M->Np,
                 M->Ni, M->Nx, M->s};
  for (size_t i = 0; i < sizeof all / sizeof *all; i++) free(all[i]);
  d_lu_free(&M->F);
  memset(M, 0, sizeof *M);
}

void pf_free(pf_circuit *c) {
  if (!c) return;
  matrix_free(&c->dc);
  matrix_free(&c->tr);
  if (c->ntab) free((void *)c->tab[0].t);
  for (int g = 0; g < c->ng; g++) free(c->g[g].t);
  void *all[] = {c->g, c->tab, c->wstore, c->zi, c->ri, c->Ap, c->Ai, c->G, c->C, c->b, c->ls,
                 c->gs, c->cs, c->es, c->ds, c->rtail, c->ctail, c->nls, c->Cp,
                 c->Ci, c->Cx, c->f, c->q, c->df, c->dq, c->store, c->ustore,
                 c->y, c->y1, c->qc, c->qc1, c->qd, c->qd1, c->r, c->w, c->w2,
                 c->l1, c->l2, c->m, c->v};
  for (size_t i = 0; i < sizeof all / sizeof *all; i++) free(all[i]);
  free(c);
}

/* ------------------------------------------------------------------------
   evaluating */

static double look_up(table *a, double t) {
  const int n = a->n;
  int i = a->at;
  if (a->period > 0.0) t -= a->period * floor(t / a->period);
  if (n == 1 || t <= a->t[0]) return a->v[0];
  if (t >= a->t[n - 1]) return a->v[n - 1];
  if (!(a->t[i] <= t && t < a->t[i + 1])) {
    if (i + 2 < n && a->t[i + 1] <= t && t < a->t[i + 2]) i++;
    else {
      int lo = 0, hi = n - 1;                    /* t[lo] <= t < t[hi] */
      while (hi - lo > 1) {
        const int m = (lo + hi) / 2;
        if (a->t[m] <= t) lo = m; else hi = m;
      }
      i = lo;
    }
    a->at = i;
  }
  const double dt = a->t[i + 1] - a->t[i];
  return a->v[i] + (a->v[i + 1] - a->v[i]) * ((t - a->t[i]) / dt);
}

/* Set the time, and with it every waveform. ahead: which of the fed samples
   is current. */
static void at_time(pf_circuit *c, double t, int64_t ahead) {
  c->t = t;
  int fed = 0;
  for (int e = 0; e < c->ntab; e++) fed += c->tab[e].n == 0;
  const double *w = c->feed ? c->feed + ahead * fed : NULL;
  for (int e = 0; e < c->ntab; e++)
    c->tab[e].now = c->tab[e].n ? look_up(&c->tab[e], t) : w ? *w++ : 0.0;
  for (int g = 0; g < c->ng; g++) {
    const int32_t *from = c->g[g].w;
    if (!from) continue;
    double *to = c->g[g].t;
    for (int d = 0; d < c->g[g].n; d++) {
      *to++ = t;
      for (int e = 0; e < c->g[g].k->nw; e++) *to++ = c->tab[*from++].now;
    }
  }
}

/* r += the time-varying offsets of linear equations */
static void drive(pf_circuit *c, double *r) {
  for (int e = 0; e < c->ntab; e++) {
    const table *a = &c->tab[e];
    if (a->row >= 0) r[a->row] -= a->k0 + a->k1 * a->now;
  }
  for (int g = 0; g < c->ng; g++) {
    const pf_kind *k = c->g[g].k;
    if (!k->nt) continue;
    const double *kept = c->g[g].c, *t = k->nw ? c->g[g].t : &c->t;
    const int32_t *u = c->g[g].u;
    double b[k->nt];
    const int more = k->nw ? 1 + k->nw : 0;
    for (int d = 0; d < c->g[g].n; d++, kept += k->nc, u += k->nu, t += more) {
      k->drive(kept, t, b);
      for (int e = 0; e < k->nt; e++) if (u[k->t[e]] >= 0) r[u[k->t[e]]] += b[e];
    }
  }
}

/* The devices' currents and charges at y (y[n] = 0), and their slopes. */
static void devices(pf_circuit *c, const double *restrict y, int slopes) {
  const int *zi = c->zi;
  double *f = c->f, *q = c->q, *df = c->df, *dq = c->dq;
  for (int g = 0; g < c->ng; g++) {
    const pf_kind *k = c->g[g].k;
    if (!k->nr) continue;
    const double *kept = c->g[g].c, *t = k->nw ? c->g[g].t : &c->t;
    double u[k->nz + 1];
    const int more = k->nw ? 1 + k->nw : 0;
    for (int d = 0; d < c->g[g].n; d++, kept += k->nc, t += more) {
      for (int i = 0; i < k->nz; i++) u[i] = y[zi[i]];
      if (slopes) k->slope(u, kept, t, f, q, df, dq);
      else k->eval(u, kept, t, f, q);
      zi += k->nz; f += k->nr; q += k->nr; df += k->ns; dq += k->ns;
    }
  }
}

static void charges(const pf_circuit *c, const double *restrict y, double *restrict q) {
  memset(q, 0, (c->n + 1) * sizeof(double));
  for (int j = 0; j < c->n; j++)
    for (int p = c->Cp[j]; p < c->Cp[j + 1]; p++) q[c->Ci[p]] += c->Cx[p] * y[j];
}

/* ------------------------------------------------------------------------
   the matrix */

/* Add the slopes last evaluated and factor. fresh: the linear part changed.
   Returns 0 when no pivot order works. */
static int factor(pf_circuit *c, matrix *M, double alpha, double leak, int fresh) {
  const int n = c->n, nnz = c->Ap[n];
  c->factored++;
  if (fresh || M->alpha != alpha || M->leak != leak || !M->ready) {
    /* an entry that became nonzero or zero changes the pattern */
    int same = M->ready;
    if (!M->kept) M->kept = NEW(nnz, char);
    for (int j = 0; j < n; j++)
      for (int p = c->Ap[j]; p < c->Ap[j + 1]; p++) {
        const char keep = c->nls[p] || c->G[p] != 0.0 || (alpha && c->C[p] != 0.0)
                          || (leak && p == c->ds[j]);
        same &= keep == M->kept[p];
        M->kept[p] = keep;
      }
    M->alpha = alpha;
    M->leak = leak;
    if (!same) {
      M->ready = 0;
      free(M->Ap); free(M->Ai); free(M->from); free(M->Ax);
      M->Ap = NEW(n + 1, int);
      M->Ai = NEW(nnz, int);
      M->from = NEW(nnz, int);
      M->Ax = NEW(nnz, double);
      int m = 0;
      for (int j = 0; j < n; j++) {
        M->Ap[j] = m;
        for (int p = c->Ap[j]; p < c->Ap[j + 1]; p++)
          if (M->kept[p]) { M->Ai[m] = c->Ai[p]; M->from[m++] = p; }
      }
      M->Ap[n] = m;
    }
    fresh = 1;
  }
  if (!M->s) M->s = NEW(c->ne, double);
  for (int e = 0; e < c->ne; e++) M->s[e] = c->df[e] + alpha * c->dq[e];

  for (int attempt = 0; attempt < 2; attempt++) {
    const int m = M->Ap[n];
    if (fresh || attempt) {
      for (int p = 0; p < m; p++) M->Ax[p] = c->G[M->from[p]] + alpha * c->C[M->from[p]];
      if (leak) for (int p = 0, j = 0; p < m; p++) {
        while (p >= M->Ap[j + 1]) j++;
        if (M->Ai[p] == j) M->Ax[p] += leak;
      }
    }
    if (!M->ready || attempt) {               /* choose pivots, slopes included */
      c->chosen++;
      double *whole = NEW(nnz, double), *A = NEW(m, double), top = 1.0;
      for (int e = 0; e < c->ne; e++) whole[c->es[e]] += M->s[e];
      for (int p = 0; p < m; p++) top = fmax(top, fabs(M->Ax[p]));
      /* (an iterate far out in a device's exponential must not make the rest of
         the matrix look like nothing) */
      for (int p = 0; p < m; p++)
        A[p] = M->Ax[p] + fmin(fmax(whole[M->from[p]], -1e9 * top), 1e9 * top);
      d_lu_analyse(&M->F, n, M->Ap, M->Ai, A, c->rtail, c->ctail);
      free(whole);
      free(A);
      const d_lu *F = &M->F;
      free(M->rp); free(M->ep); free(M->Np); free(M->Ni); free(M->Nx);
      M->rp = NEW(c->nn, int);
      for (int e = 0; e < c->nn; e++) M->rp[e] = c->ri[e] < n ? F->ir[c->ri[e]] : n;
      /* the distinct places slopes add to, by tail column */
      const int tail = n - F->k1;
      int *slot = NEW(nnz, int);
      for (int p = 0; p <= nnz; p++) slot[p] = -1;
      M->Np = NEW(tail + 1, int);
      M->Ni = NEW(c->ne, int);
      int filled = 0;
      for (int k = 0; k < tail; k++) {
        const int j = F->pc[F->k1 + k];
        M->Np[k] = filled;
        for (int p = c->Ap[j]; p < c->Ap[j + 1]; p++)
          if (c->nls[p]) { slot[p] = filled; M->Ni[filled++] = F->ir[c->Ai[p]]; }
      }
      M->Np[tail] = filled;
      M->Nx = NEW(filled, double);
      M->ep = NEW(c->ne, int);
      for (int e = 0; e < c->ne; e++)
        M->ep[e] = c->es[e] < nnz ? slot[c->es[e]] : filled;
      free(slot);
      M->ready = 1;
      fresh = 1;
    }
    int ok = 1;
    if (fresh) ok = d_lu_head(&M->F, M->Ap, M->Ai, M->Ax);
    memset(M->Nx, 0, (M->Np[n - M->F.k1] + 1) * sizeof(double));
    for (int e = 0; e < c->ne; e++) M->Nx[M->ep[e]] += M->s[e];
    ok &= d_lu_tail(&M->F, M->Np, M->Ni, M->Nx);
    if (ok && (M->F.growth < 1e7 || attempt)) return 1;
  }
  return 0;
}

/* ------------------------------------------------------------------------
   DC */

/* Damped Newton from y at time t, with a shunt to ground at every unknown
   (gmin stepping; 0 for the circuit itself). Returns iterations, or -1. */
static int newton(pf_circuit *c, double *y, double t, int most, double tol,
                  double shunt) {
  const int n = c->n;
  double *r = c->r, *w = c->w;
  y[n] = 0.0;
  at_time(c, t, 0);
  for (int it = 0; it < most; it++) {
    for (int i = 0; i < n; i++) r[i] = c->b[i] + shunt * y[i];
    r[n] = 0.0;
    drive(c, r);
    for (int j = 0; j < n; j++)
      if (y[j] != 0.0)
        for (int p = c->Ap[j]; p < c->Ap[j + 1]; p++) r[c->Ai[p]] += c->G[p] * y[j];
    devices(c, y, 1);
    for (int e = 0; e < c->nn; e++) r[c->ri[e]] += c->f[e];
    if (!factor(c, &c->dc, 0.0, LEAK + shunt, 0)) return -1;
    const d_lu *F = &c->dc.F;
    for (int k = 0; k < n; k++) w[k] = -r[F->pr[k]];
    d_lower(F, 0, n, w);
    d_upper(F, F->k1, n, w);
    for (int k = F->k1; k < n; k++)
      for (int e = F->Up[k]; e < F->Um[k]; e++) w[F->Ui[e]] -= F->Ux[e] * w[k];
    d_upper(F, 0, F->k1, w);
    double big = 0.0, size = 1.0;
    for (int k = 0; k < n; k++) {
      if (!(fabs(w[k]) < INFINITY)) return -1;
      if (fabs(w[k]) > big) big = fabs(w[k]);
      if (fabs(y[k]) > size) size = fabs(y[k]);
    }
    const double damp = fmin(1.0, DAMP * size / (big + 1e-9));
    double err = 0.0;
    for (int k = 0; k < n; k++) {
      const int j = F->pc[k];
      const double d = damp * w[k];
      y[j] += d;
      const double e = fabs(d) / (tol * (1.0 + fabs(y[j])));
      if (e > err) err = e;
    }
    c->iterations++;
    /* the last update squares the error: tol means tol^2 */
    if (err < 1.0) return it + 1;
  }
  return -1;
}

/* Operating point at time t from the start in y (n + 1 entries). Returns the
   iterations taken, negative if gmin stepping was needed, 0 for no solution. */
int pf_dc(pf_circuit *c, double *y, double t, int most, double tol) {
  double *start = NEW(c->n, double);
  memcpy(start, y, c->n * sizeof(double));
  int its = newton(c, y, t, most, tol, 0.0), ok = its > 0;
  if (!ok) {
    memcpy(y, start, c->n * sizeof(double));
    double good = 0.0, factor_ = 10.0;
    double *last = NEW(c->n, double);
    memcpy(last, start, c->n * sizeof(double));
    for (double g = 1e-2; g > 1e-13;) {
      if (newton(c, y, t, most, tol, g) > 0) {
        memcpy(last, y, c->n * sizeof(double));
        good = g;
        g /= factor_;
        factor_ = fmin(10.0, factor_ * 2.0);
      } else {
        memcpy(y, last, c->n * sizeof(double));
        factor_ = sqrt(factor_);
        if (good == 0.0 || factor_ < 1.05) break;
        g = good / factor_;
      }
    }
    if (good > 0.0) ok = newton(c, y, t, most, tol, 0.0) > 0;
    free(last);
  }
  free(start);
  return ok ? (its > 0 ? its : -1) : 0;
}

/* ------------------------------------------------------------------------
   transient */

int pf_start(pf_circuit *c, const double *y0, double h) {
  const int n = c->n;
  memcpy(c->y, y0, n * sizeof(double));
  c->y[n] = 0.0;
  memcpy(c->y1, c->y, (n + 1) * sizeof(double));
  charges(c, c->y, c->qc);
  memcpy(c->qc1, c->qc, (n + 1) * sizeof(double));
  for (int e = 0; e < c->ntab; e++) c->tab[e].at = 0;
  at_time(c, 0.0, 0);
  devices(c, c->y, 1);
  memcpy(c->qd, c->q, c->nn * sizeof(double));
  memcpy(c->qd1, c->q, c->nn * sizeof(double));
  c->t0 = 0.0;
  c->h = h;
  c->step = 0;
  c->rate = 0.1;
  /* the first step is backward Euler: BDF2 needs one more past value */
  return factor(c, &c->tr, 1.0 / h, 0.0, 0);
}

/* The values of the fed waveforms, a row for each coming step; stays set. */
void pf_feed(pf_circuit *c, const double *w) { c->feed = w; }

/* One step. Returns 0 if its iteration does not converge. */
static int advance(pf_circuit *c, int64_t ahead) {
  const int n = c->n, first = c->step == 0;
  const double h = c->h, t = c->t0 + (c->step + 1) * h;
  const double a0 = (first ? 1.0 : 1.5) / h, a1 = (first ? -1.0 : -2.0) / h,
               a2 = first ? 0.0 : 0.5 / h;
  matrix *M = &c->tr;
  const d_lu *F = &M->F;
  double *restrict r = c->r, *restrict w = c->w, *restrict y = c->y1;
  at_time(c, t, ahead);
  if (c->step == 1) {
    devices(c, c->y, 1);
    if (!factor(c, M, a0, 0.0, 0)) return 0;
  }
  for (int i = 0; i < n; i++) r[i] = c->b[i] + a1 * c->qc[i] + a2 * c->qc1[i];
  r[n] = 0.0;
  drive(c, r);
  for (int k = 0; k < n; k++) w[k] = -r[F->pr[k]];
  d_lower(F, 0, F->k1, w);
  const int k1 = F->k1, tail = n - k1;
  double *restrict fixed = c->w2;
  memcpy(fixed, w + k1, tail * sizeof(double));

  /* y becomes the new solution; its tail starts from the extrapolation */
  for (int k = k1; k < n; k++) {
    const int j = F->pc[k];
    y[j] = 2.0 * c->y[j] - y[j];
  }
  y[n] = 0.0;
  double before = INFINITY, last = 0.0;
  int its = 0, refactored = 0, done = !tail;
  while (!done) {
    if (its == ITERATIONS) return 0;
    devices(c, y, 0);
    memcpy(w + k1, fixed, tail * sizeof(double));
    w[n] = 0.0;
    for (int e = 0; e < c->nn; e++)
      w[M->rp[e]] -= c->f[e] + a0 * c->q[e] + a1 * c->qd[e] + a2 * c->qd1[e];
    /* the factors hold the devices linearised: take that off again */
    const int *zi = c->zi, *rp = M->rp;
    const double *s = M->s;
    for (int g = 0; g < c->ng; g++) {
      const pf_kind *K = c->g[g].k;
      if (!K->nr) continue;
      const int32_t *at = K->s;
      for (int d = 0; d < c->g[g].n; d++, zi += K->nz, rp += K->nr, s += K->ns)
        for (int e = 0; e < K->ns; e++)
          w[rp[at[2 * e]]] += s[e] * y[zi[at[2 * e + 1]]];
    }
    d_lower(F, k1, n, w);
    d_upper(F, k1, n, w);
    double big = 0.0, err = 0.0;
    for (int k = k1; k < n; k++) {
      const double d = fabs(w[k] - y[F->pc[k]]);
      if (!(d < INFINITY)) { big = NAN; break; }
      if (d > big) big = d;
    }
    its++;
    c->iterations++;
    if (big != big && refactored) return 0;
    if (!refactored && !(big < DAMP * ITERATIONS)) {
      /* the start is out of the devices' range, or further from the solution
         than the iteration can go: start over from the last step */
      for (int k = k1; k < n; k++) y[F->pc[k]] = c->y[F->pc[k]];
    } else {
      const double damp = big > DAMP ? DAMP / big : 1.0;
      for (int k = k1; k < n; k++) {
        const int j = F->pc[k];
        const double d = (w[k] - y[j]) * damp;
        y[j] += d;
        const double e = fabs(d) / (TOL * (1.0 + fabs(y[j])));
        if (e > err) err = e;
      }
      /* What is left of the error after this update: err times the rate it
         shrinks at. That is seen from the second iteration on; before, go by
         earlier steps, but not after new slopes (they may be a kink's). */
      double rate = err / before;
      if (before < INFINITY) rate = c->rate = fmin(fmax(rate, 0.5 * c->rate), 0.9);
      else rate = refactored ? 1.0 : fmax(c->rate, 0.1);
      if (damp == 1.0 && err * rate < TIGHT) { done = 1; last = err; break; }
      const int slow = err > 0.25 * before || its == 6 || refactored;
      before = err;
      if (!slow) continue;
    }
    devices(c, y, 1);
    if (!factor(c, M, a0, 0.0, 0)) return 0;
    if (F->k1 != k1) return 0;                   /* (the same pattern: never) */
    refactored = 1;
    before = INFINITY;
    /* new pivots: the right-hand side changes places */
    for (int k = 0; k < n; k++) w[k] = -r[F->pr[k]];
    d_lower(F, 0, k1, w);
    memcpy(fixed, w + k1, tail * sizeof(double));
  }
  /* the linear rest follows */
  for (int k = k1; k < n; k++) {
    const double v = tail ? w[k] = y[F->pc[k]] : 0.0;
    for (int e = F->Up[k]; e < F->Um[k]; e++) w[F->Ui[e]] -= F->Ux[e] * v;
  }
  d_upper(F, 0, k1, w);
  for (int k = 0; k < k1; k++) y[F->pc[k]] = w[k];
  c->y1 = c->y;
  c->y = y;
  double *s = c->qc1; c->qc1 = c->qc; c->qc = s;
  charges(c, y, c->qc);
  /* (the charges of the solution, not of the iterate before it: an error in
     them would stay in the following steps) */
  s = c->qd1; c->qd1 = c->qd; c->qd = s;
  if (last > TIGHT) devices(c, y, 0);
  memcpy(c->qd, c->q, c->nn * sizeof(double));
  c->step++;
  return 1;
}

/* Up to count steps, saving the unknowns ``save`` (null: all) after each.
   Returns how many were taken. */
int pf_run(pf_circuit *c, int count, const int32_t *save, int nsave, double *out) {
  int i = 0;
  for (; i < count; i++) {
    if (!advance(c, i)) break;
    if (!save) { memcpy(out, c->y, c->n * sizeof(double)); out += c->n; }
    else for (int e = 0; e < nsave; e++) *out++ = c->y[save[e]];
  }
  return i;
}

/* Take the step that did not converge in ever smaller ones, each a backward
   Euler step from the last solution, then go on as before. The fed waveforms
   go from ``before`` to their current value. Returns 0 if that fails too. */
int pf_rescue(pf_circuit *c, const double *before) {
  const int n = c->n;
  const double h = c->h, t0 = c->t0 + c->step * h;
  const double *now = c->feed;
  int fed = 0, ok = 0;
  for (int e = 0; e < c->ntab; e++) fed += c->tab[e].n == 0;
  double *start = NEW(n, double), *w = NEW(fed, double);
  memcpy(start, c->y, n * sizeof(double));
  c->feed = now ? w : NULL;
  for (int parts = 4; parts <= 256 && !ok; parts *= 4) {
    memcpy(c->y, start, n * sizeof(double));
    ok = 1;
    for (int i = 0; i < parts && ok; i++) {
      double *from = NEW(n, double);
      memcpy(from, c->y, n * sizeof(double));
      for (int e = 0; now && e < fed; e++) w[e] = before[e] + (now[e] - before[e]) * i / parts;
      const double at = t0 + i * h / parts;
      ok = pf_start(c, from, h / parts);
      c->t0 = at;
      for (int e = 0; now && e < fed; e++) w[e] = before[e] + (now[e] - before[e]) * (i + 1) / parts;
      ok = ok && advance(c, 0);
      free(from);
    }
  }
  if (ok) {
    memcpy(start, c->y, n * sizeof(double));
    c->feed = now;
    ok = pf_start(c, start, h);
    c->t0 = t0 + h;
  }
  c->feed = now;
  free(start);
  free(w);
  return ok;
}

/* The unknowns ``save`` after the last step. */
void pf_last(const pf_circuit *c, const int32_t *save, int nsave, double *out) {
  for (int e = 0; e < nsave; e++) out[e] = c->y[save[e]];
}

void pf_state(const pf_circuit *c, double *y, int64_t *counts) {
  memcpy(y, c->y, c->n * sizeof(double));
  const int64_t all[] = {c->step, c->iterations, c->factored, c->chosen,
                         c->n - c->tr.F.k1, c->tr.F.n ? c->tr.F.Lp[c->n] + c->tr.F.Up[c->n] : 0};
  memcpy(counts, all, sizeof all);
}

/* ------------------------------------------------------------------------
   the transient's adjoint: gradients of a function L of the steps' unknowns

   With F_n = f(y_n, t_n) + (a0 q(y_n) + a1 q(y_n-1) + a2 q(y_n-2)) = 0 for each
   step and f(y_0, 0) = 0 for the operating point, dL/dp is the sum over steps
   of l_n . df/dp + m_n . dq/dp, where the l solve

       J_n' l_n = -dL/dy_n - C_n' (a1 l_n+1 + a2 l_n+2),   J_n = G_n + a0 C_n

   backwards in time, and m_n = a0 l_n + a1 l_n+1 + a2 l_n+2. */

void pf_back(pf_circuit *c, double h) {
  c->h = h;
  memset(c->l1, 0, (c->n + 1) * sizeof(double));
  memset(c->l2, 0, (c->n + 1) * sizeof(double));
}

static void spread_table(const table *a, double t, double by, double *gt) {
  /* gt: the gradient by k0, k1, then by each value */
  gt[0] -= by;
  gt[1] -= by * a->now;
  if (a->n == 0) return;
  by *= -a->k1;
  if (a->n == 1 || t <= a->t[0]) gt[2] += by;
  else if (t >= a->t[a->n - 1]) gt[1 + a->n] += by;
  else {
    const double x = (t - a->t[a->at]) / (a->t[a->at + 1] - a->t[a->at]);
    gt[2 + a->at] += by * (1.0 - x);
    gt[3 + a->at] += by * x;
  }
}

/* Take the adjoint back over the ``count`` steps ending at step ``last``.
   y: the unknowns after each of them; g: dL/dy of the unknowns ``save`` at
   each. Adds to gp (each device's parameters, as in pf_new) and gt (each
   table's k0, k1 and values). Step 0 is the operating point: its y is the DC
   solution. Returns 0 if a matrix is singular. */
int pf_backward(pf_circuit *c, int64_t last, int count, const double *y,
                const int32_t *save, int nsave, const double *g, double *gp,
                double *gt) {
  const int n = c->n;
  double *l = c->v, *m = c->m, *r = c->r;
  double *at = NEW(n, double);
  int ok = 1;
  for (int i = count - 1; i >= 0 && ok; i--) {
    const int64_t step = last - (count - 1 - i);
    const double t = step * c->h;
    /* the coefficients this step's charge has in its own and later steps */
    const double a0 = step == 0 ? 0.0 : (step == 1 ? 1.0 : 1.5) / c->h;
    const double a1 = (step == 0 ? -1.0 : -2.0) / c->h, a2 = 0.5 / c->h;
    memcpy(at, y + (size_t)i * n, n * sizeof(double));
    at[n] = 0.0;
    at_time(c, t, 0);
    devices(c, at, 1);
    if (!(ok = factor(c, step ? &c->tr : &c->dc, a0, step ? 0.0 : 1e-12, 0))) break;
    for (int j = 0; j <= n; j++) m[j] = a1 * c->l1[j] + a2 * c->l2[j];
    m[n] = 0.0;
    for (int j = 0; j < n; j++) {
      double s = 0.0;
      for (int p = c->Cp[j]; p < c->Cp[j + 1]; p++) s += c->Cx[p] * m[c->Ci[p]];
      r[j] = -s;
    }
    r[n] = 0.0;
    const int *zi = c->zi, *ri = c->ri;
    const double *dq = c->dq;
    for (int k = 0; k < c->ng; k++) {
      const pf_kind *K = c->g[k].k;
      if (!K->nr) continue;
      for (int d = 0; d < c->g[k].n; d++, zi += K->nz, ri += K->nr, dq += K->ns)
        for (int e = 0; e < K->ns; e++)
          r[zi[K->s[2 * e + 1]]] -= dq[e] * m[ri[K->s[2 * e]]];
    }
    for (int e = 0; e < nsave; e++) r[save[e]] -= g[(size_t)i * nsave + e];
    d_lu_transposed(&(step ? &c->tr : &c->dc)->F, r, c->w, l);
    l[n] = 0.0;
    for (int j = 0; j < n; j++) m[j] += a0 * l[j];
    double *out = gp;
    for (int k = 0; k < c->ng; k++) {
      const pf_kind *K = c->g[k].k;
      const int32_t *u = c->g[k].u;
      const double *kept = c->g[k].c, *now = K->nw ? c->g[k].t : &c->t;
      const int more = K->nw ? 1 + K->nw : 0;
      if (!K->grad) { out += (size_t)c->g[k].n * K->np; continue; }
      double v[K->nu + 1], lf[K->nu + 1], lq[K->nu + 1];
      for (int d = 0; d < c->g[k].n;
           d++, u += K->nu, kept += K->nc, out += K->np, now += more) {
        for (int e = 0; e < K->nu; e++) {
          const int j = u[e] >= 0 ? u[e] : n;
          v[e] = at[j]; lf[e] = l[j]; lq[e] = m[j];
        }
        K->grad(v, kept, now, lf, lq, out);
      }
    }
    for (int k = 0; k < c->ntab; k++) {
      if (c->tab[k].row >= 0) spread_table(&c->tab[k], t, l[c->tab[k].row], gt);
      gt += 2 + c->tab[k].n;
    }
    for (int k = 0; k < c->ntab; k++) gt -= 2 + c->tab[k].n;
    double *swap = c->l2; c->l2 = c->l1; c->l1 = l; l = swap;
    c->v = l;
  }
  free(at);
  return ok;
}

/* ------------------------------------------------------------------------
   small signal */

/* The linearisation at y: conductances and capacitances on the pattern
   (Ap, Ai), returned with its number of entries when they are null. */
int pf_linear(pf_circuit *c, const double *y, int32_t *Ap, int32_t *Ai, double *G,
              double *C) {
  const int n = c->n, nnz = c->Ap[n];
  if (!Ap) return nnz;
  double *at = NEW(n, double);
  memcpy(at, y, n * sizeof(double));
  at_time(c, 0.0, 0);
  devices(c, at, 1);
  free(at);
  memcpy(Ap, c->Ap, (n + 1) * sizeof(int32_t));
  memcpy(Ai, c->Ai, nnz * sizeof(int32_t));
  memcpy(G, c->G, nnz * sizeof(double));
  memcpy(C, c->C, nnz * sizeof(double));
  for (int e = 0; e < c->ne; e++)
    if (c->es[e] < nnz) { G[c->es[e]] += c->df[e]; C[c->es[e]] += c->dq[e]; }
  return nnz;
}

#ifndef PF_NO_AC
/* Solve (G + 2 pi i f C) x = b, or its transpose, for each of nf frequencies
   and nb right-hand sides (re, im pairs; b is the same at every frequency).
   Returns the frequencies solved. */
int pf_ac(int n, const int32_t *Ap, const int32_t *Ai, const double *G,
          const double *C, int nf, const double *f, int nb, const double *b,
          int transposed, double *out) {
  const int nnz = Ap[n];
  cplx *A = NEW(nnz, cplx), *g = NEW(n, cplx), *w = NEW(n, cplx), *v = NEW(n, cplx);
  char *none = NEW(n, char);
  z_lu F;
  memset(&F, 0, sizeof F);
  int done = 0, ready = 0;
  for (; done < nf; done++) {
    const double o = 2.0 * 3.141592653589793 * f[done];
    for (int p = 0; p < nnz; p++) { __real__ A[p] = G[p]; __imag__ A[p] = o * C[p]; }
    int ok = 0;
    for (int attempt = 0; attempt < 2 && !ok; attempt++) {
      if (!ready || attempt) z_lu_analyse(&F, n, Ap, Ai, A, none, none);
      ready = 1;
      ok = z_lu_head(&F, Ap, Ai, A) && z_lu_tail(&F, NULL, NULL, NULL)
           && (F.growth < 1e6 || attempt);
    }
    if (!ok) break;
    for (int e = 0; e < nb; e++) {
      const double *from = b + (size_t)2 * n * e;
      for (int i = 0; i < n; i++) { __real__ g[i] = from[2 * i]; __imag__ g[i] = from[2 * i + 1]; }
      if (transposed) z_lu_transposed(&F, g, w, v);
      else {
        for (int k = 0; k < n; k++) w[k] = g[F.pr[k]];
        z_lower(&F, 0, n, w);
        for (int k = n - 1; k >= 0; k--) {
          const cplx t = w[k] *= F.Ud[k];
          for (int p = F.Up[k]; p < F.Up[k + 1]; p++) w[F.Ui[p]] -= F.Ux[p] * t;
          v[F.pc[k]] = t;
        }
      }
      for (int i = 0; i < n; i++) { *out++ = __real__ v[i]; *out++ = __imag__ v[i]; }
    }
  }
  z_lu_free(&F);
  free(A); free(g); free(w); free(v); free(none);
  return done;
}
#endif
