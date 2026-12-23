/* Sparse LU with a fixed pivot order, for one scalar type.
 *
 * Included with T (the scalar), MAG (its magnitude) and N(name) (a name
 * suffix) defined. Pivots are chosen once by Markowitz cost under a threshold;
 * later matrices of the same pattern are only refactored.
 *
 * Rows and columns flagged as "tail" are eliminated last. A circuit's linear
 * part then sits in the first k1 pivots and is factored once; when the
 * devices' slopes change, only the tail is (N(lu_tail)). */

typedef struct {
  int n, k1;
  int *pr, *pc, *ir;        /* pivot k: row pr[k], column pc[k]; ir = inverse of pr */
  int *Lp, *Li, *Up, *Um, *Ui;   /* columns; U rows below k1 end at Um[k] */
  T *Lx, *Ux, *Ud;          /* Ud: reciprocal pivots */
  T *Sl, *Su, *Sd;          /* tail columns after eliminating the first k1 */
  double *scale;            /* row scales, to judge a pivot */
  char *flt;                /* an undetermined unknown, held at zero */
  T *x;                     /* work column */
  double growth, head;      /* largest scaled multiplier of the last refactor,
                               and of its first k1 columns */
} N(lu);

typedef struct { int n, cap; int *j; T *x; } N(row);

static void N(push)(N(row) *r, int j, T x) {
  if (r->n == r->cap) {
    r->cap = r->cap ? 2 * r->cap : 8;
    r->j = realloc(r->j, r->cap * sizeof *r->j);
    r->x = realloc(r->x, r->cap * sizeof *r->x);
  }
  r->j[r->n] = j;
  r->x[r->n++] = x;
}

static void N(lu_free)(N(lu) *F) {
  void *all[] = {F->pr, F->pc, F->ir, F->Lp, F->Li, F->Up, F->Um, F->Ui, F->Lx,
                 F->Ux, F->Ud, F->Sl, F->Su, F->Sd, F->scale, F->flt, F->x};
  for (size_t i = 0; i < sizeof all / sizeof *all; i++) free(all[i]);
  memset(F, 0, sizeof *F);
}

/* Choose the pivots of A (by columns; every pattern entry present, zero or
   not) and the pattern of its factors. */
static void N(lu_analyse)(N(lu) *F, int n, const int *Ap, const int *Ai,
                          const T *Ax, const char *rtail, const char *ctail) {
  N(lu_free)(F);
  F->n = n;
  const size_t m = n + 1;
  double *r = malloc(m * sizeof *r), *c = malloc(m * sizeof *c);
  double *big = malloc(m * sizeof *big);
  for (int i = 0; i < n; i++) r[i] = c[i] = 1.0;
  /* states can be scaled 1e12 apart from voltages */
  for (int pass = 0; pass < 8; pass++) {
    memset(big, 0, m * sizeof *big);
    for (int j = 0; j < n; j++) {
      double most = 0.0;
      for (int p = Ap[j]; p < Ap[j + 1]; p++) {
        const double a = MAG(Ax[p]) * r[Ai[p]] * c[j];
        if (a > most) most = a;
        if (a > big[Ai[p]]) big[Ai[p]] = a;
      }
      if (most > 0.0) c[j] /= sqrt(most);
    }
    for (int i = 0; i < n; i++) if (big[i] > 0.0) r[i] /= sqrt(big[i]);
  }
  N(row) *R = calloc(m, sizeof *R);             /* active rows */
  int **where = calloc(m, sizeof *where);       /* rows of each column */
  int *wn = calloc(m, sizeof *wn), *wcap = calloc(m, sizeof *wcap);
  int *live = calloc(m, sizeof *live);          /* active entries of a column */
  char *rd = calloc(m, 1), *cd = calloc(m, 1);
  int *mark = malloc(m * sizeof *mark);
  for (int i = 0; i < n; i++) mark[i] = -1;
#define ADDROW(j, i) do { \
    if (wn[j] == wcap[j]) { \
      wcap[j] = wcap[j] ? 2 * wcap[j] : 8; \
      where[j] = realloc(where[j], wcap[j] * sizeof(int)); \
    } \
    where[j][wn[j]++] = (i); live[j]++; \
  } while (0)
  for (int j = 0; j < n; j++)
    for (int p = Ap[j]; p < Ap[j + 1]; p++) {
      N(push)(&R[Ai[p]], j, Ax[p] * (r[Ai[p]] * c[j]));
      ADDROW(j, Ai[p]);
    }
  F->pr = malloc(m * sizeof(int));
  F->pc = malloc(m * sizeof(int));
  F->ir = malloc(m * sizeof(int));
  F->flt = calloc(m, 1);
  N(row) *Lc = calloc(m, sizeof *Lc), *Ur = calloc(m, sizeof *Ur);
  int k = 0, tail = 0;
  while (k < n) {
    int bi = -1, bj = -1;
    double bcost = INFINITY, bmag = 0.0;
    /* the sparsest few columns first; all of them if those offer no pivot */
    for (int pass = 0; pass < 2 && bi < 0; pass++) {
      int least[6], nl = 0;
      if (pass == 0) {
        for (int j = 0; j < n; j++) {
          if (cd[j] || (!tail && ctail[j])) continue;
          if (nl == 6 && live[j] >= live[least[5]]) continue;
          int a = nl < 6 ? nl++ : 5;
          for (; a > 0 && live[j] < live[least[a - 1]]; a--) least[a] = least[a - 1];
          least[a] = j;
        }
      }
      const int cols = pass == 0 ? nl : n;
      for (int q = 0; q < cols; q++) {
        const int j = pass == 0 ? least[q] : q;
        if (cd[j] || (!tail && ctail[j])) continue;
        double most = 0.0;
        int w = 0;
        for (int p = 0; p < wn[j]; p++) {       /* (drop finished rows) */
          const int i = where[j][p];
          if (rd[i]) continue;
          where[j][w++] = i;
          for (int e = 0; e < R[i].n; e++)
            if (R[i].j[e] == j) {
              const double a = MAG(R[i].x[e]);
              big[i] = a;
              if (a > most) most = a;
              break;
            }
        }
        wn[j] = w;
        if (most < 1e-13) continue;
        for (int p = 0; p < w; p++) {
          const int i = where[j][p];
          if (big[i] < 0.03 * most || big[i] == 0.0 || (!tail && rtail[i])) continue;
          const double cost = (double)(R[i].n - 1) * (w - 1);
          if (cost < bcost || (cost == bcost && big[i] > bmag)) {
            bcost = cost; bmag = big[i]; bi = i; bj = j;
          }
        }
      }
    }
    if (bi < 0) {
      if (!tail) { tail = 1; F->k1 = k; continue; }
      break;
    }
    /* eliminate */
    F->pr[k] = bi;
    F->pc[k] = bj;
    rd[bi] = cd[bj] = 1;
    T pivot = 0.0;
    for (int e = 0; e < R[bi].n; e++) if (R[bi].j[e] == bj) pivot = R[bi].x[e];
    for (int e = 0; e < R[bi].n; e++) {
      const int j = R[bi].j[e];
      if (j == bj) continue;
      live[j]--;
      N(push)(&Ur[k], j, 0.0);
    }
    for (int p = 0; p < wn[bj]; p++) {
      const int i = where[bj][p];
      if (rd[i]) continue;
      N(row) *t = &R[i];
      T f = 0.0;
      for (int e = 0; e < t->n; e++) {
        if (t->j[e] == bj) {
          f = t->x[e] / pivot;
          t->n--;
          t->j[e] = t->j[t->n];
          t->x[e] = t->x[t->n];
          break;
        }
      }
      for (int e = 0; e < t->n; e++) mark[t->j[e]] = e;
      for (int e = 0; e < R[bi].n; e++) {
        const int j = R[bi].j[e];
        if (j == bj) continue;
        if (mark[j] >= 0) t->x[mark[j]] -= f * R[bi].x[e];
        else { N(push)(t, j, -f * R[bi].x[e]); ADDROW(j, i); }
      }
      for (int e = 0; e < t->n; e++) mark[t->j[e]] = -1;
      N(push)(&Lc[k], i, 0.0);
    }
    k++;
  }
#undef ADDROW
  if (!tail) F->k1 = k;
  /* what is left has no usable pivot: unknowns nothing determines */
  for (int i = 0, j = 0; k < n; k++) {
    while (rd[i]) i++;
    while (cd[j]) j++;
    F->pr[k] = i++;
    F->pc[k] = j++;
    F->flt[k] = 1;
  }
  int *ic = mark;
  for (int q = 0; q < n; q++) { F->ir[F->pr[q]] = q; ic[F->pc[q]] = q; }
  F->Lp = calloc(m + 1, sizeof(int));
  F->Up = calloc(m + 1, sizeof(int));
  F->Um = calloc(m + 1, sizeof(int));
  for (int q = 0; q < n; q++) {
    F->Lp[q + 1] = F->Lp[q] + Lc[q].n;
    for (int e = 0; e < Ur[q].n; e++) F->Up[ic[Ur[q].j[e]] + 1]++;
  }
  for (int q = 0; q < n; q++) F->Up[q + 1] += F->Up[q];
  const size_t nl = F->Lp[n] + 1, nu = F->Up[n] + 1;
  F->Li = malloc(nl * sizeof(int));
  F->Ui = malloc(nu * sizeof(int));
  F->Lx = calloc(nl, sizeof(T));
  F->Ux = calloc(nu, sizeof(T));
  F->Sl = calloc(nl, sizeof(T));
  F->Su = calloc(nu, sizeof(T));
  F->Ud = calloc(m, sizeof(T));
  F->Sd = calloc(m, sizeof(T));
  F->x = calloc(m, sizeof(T));
  F->scale = r;
  int *next = wn;
  memcpy(next, F->Up, n * sizeof(int));
  for (int q = 0; q < n; q++) {                 /* rows ascending in a column */
    for (int e = 0; e < Ur[q].n; e++) F->Ui[next[ic[Ur[q].j[e]]]++] = q;
    for (int e = 0; e < Lc[q].n; e++) F->Li[F->Lp[q] + e] = F->ir[Lc[q].j[e]];
  }
  for (int q = 0; q < n; q++) {
    int e = F->Up[q];
    while (e < F->Up[q + 1] && F->Ui[e] < F->k1) e++;
    F->Um[q] = e;
  }
  for (int i = 0; i < n; i++) {
    free(R[i].j); free(R[i].x); free(Lc[i].j); free(Lc[i].x);
    free(Ur[i].j); free(Ur[i].x); free(where[i]);
  }
  free(R); free(Lc); free(Ur); free(where); free(wn); free(wcap); free(live);
  free(rd); free(cd); free(mark); free(c); free(big);
}

/* Clear what was scattered into the work column outside the pattern. Only an
   undetermined unknown has such entries, all zero when the pivots were chosen;
   one that no longer is means choosing them again. */
static inline int N(leftover)(N(lu) *F, int i) {
  const double a = MAG(F->x[i]) * F->scale[F->pr[i]];
  F->x[i] = 0.0;
  return a < 1e-10;
}

/* Finish column k held in x: its U entries from row ``from`` on, its pivot and
   multipliers. Returns 0 when the pivot is no longer usable. */
static inline int N(column)(N(lu) *F, int k, int from) {
  T *restrict x = F->x;
  for (int e = from; e < F->Up[k + 1]; e++) {
    const int j = F->Ui[e];
    const T u = x[j];
    F->Ux[e] = u;
    x[j] = 0.0;
    if (u != 0.0)
      for (int l = F->Lp[j]; l < F->Lp[j + 1]; l++) x[F->Li[l]] -= F->Lx[l] * u;
  }
  const T d = x[k];
  x[k] = 0.0;
  const double size = MAG(d) * F->scale[F->pr[k]];
  if (F->flt[k]) {
    int ok = size < 1e-10;                     /* (else it is determined now) */
    F->Ud[k] = 0.0;
    for (int l = F->Lp[k]; l < F->Lp[k + 1]; l++) ok &= N(leftover)(F, F->Li[l]);
    return ok;
  }
  const T inverse = 1.0 / d;
  double most = 0.0;
  F->Ud[k] = inverse;
  for (int l = F->Lp[k]; l < F->Lp[k + 1]; l++) {
    const int i = F->Li[l];
    const double a = MAG(x[i]) * F->scale[F->pr[i]];
    if (a > most) most = a;
    F->Lx[l] = x[i] * inverse;
    x[i] = 0.0;
  }
  if (most > F->growth * size) F->growth = most / size;
  return size > 0.0 && size < INFINITY;
}

/* Factor the first k1 columns, and reduce the tail columns by them. */
static int N(lu_head)(N(lu) *F, const int *Ap, const int *Ai, const T *Ax) {
  T *restrict x = F->x;
  int ok = 1;
  F->growth = 0.0;
  for (int k = 0; k < F->n; k++) {
    const int j = F->pc[k];
    for (int p = Ap[j]; p < Ap[j + 1]; p++) x[F->ir[Ai[p]]] = Ax[p];
    if (k < F->k1) { ok &= N(column)(F, k, F->Up[k]); continue; }
    for (int e = F->Up[k]; e < F->Um[k]; e++) {
      const int i = F->Ui[e];
      const T u = x[i];
      F->Ux[e] = u;
      x[i] = 0.0;
      if (u != 0.0)
        for (int l = F->Lp[i]; l < F->Lp[i + 1]; l++) x[F->Li[l]] -= F->Lx[l] * u;
    }
#define TAKE(to, i) do { to = x[i]; x[i] = 0.0; } while (0)
    for (int e = F->Um[k]; e < F->Up[k + 1]; e++) TAKE(F->Su[e], F->Ui[e]);
    for (int l = F->Lp[k]; l < F->Lp[k + 1]; l++) TAKE(F->Sl[l], F->Li[l]);
    TAKE(F->Sd[k], k);
#undef TAKE
    for (int p = Ap[j]; p < Ap[j + 1]; p++) ok &= N(leftover)(F, F->ir[Ai[p]]);
  }
  F->head = F->growth;
  return ok;
}

/* Factor the tail, with the values Nx (columns Np, tail positions Ni) added to
   what the head left there. */
static int N(lu_tail)(N(lu) *F, const int *Np, const int *Ni, const T *Nx) {
  T *restrict x = F->x;
  int ok = 1;
  F->growth = F->head;
  for (int k = F->k1; k < F->n; k++) {
    for (int e = F->Um[k]; e < F->Up[k + 1]; e++) x[F->Ui[e]] = F->Su[e];
    for (int l = F->Lp[k]; l < F->Lp[k + 1]; l++) x[F->Li[l]] = F->Sl[l];
    x[k] = F->Sd[k];
    const int a = Np ? Np[k - F->k1] : 0, b = Np ? Np[k - F->k1 + 1] : 0;
    for (int p = a; p < b; p++) x[Ni[p]] += Nx[p];
    ok &= N(column)(F, k, F->Um[k]);
    for (int p = a; p < b; p++) ok &= N(leftover)(F, Ni[p]);
  }
  return ok;
}

/* L and U solves over pivots [a, b), w in pivot order. */
static inline void N(lower)(const N(lu) *F, int a, int b, T *restrict w) {
  for (int k = a; k < b; k++) {
    const T t = w[k];
    if (t != 0.0)
      for (int l = F->Lp[k]; l < F->Lp[k + 1]; l++) w[F->Li[l]] -= F->Lx[l] * t;
  }
}

static inline void N(upper)(const N(lu) *F, int a, int b, T *restrict w) {
  for (int k = b - 1; k >= a; k--) {
    const T t = w[k] *= F->Ud[k];
    const int first = a >= F->k1 ? F->Um[k] : F->Up[k];
    if (t != 0.0)
      for (int e = first; e < F->Up[k + 1]; e++) w[F->Ui[e]] -= F->Ux[e] * t;
  }
}

/* A' v = g. w is work space; g and v are in the matrix's own order. */
static void N(lu_transposed)(const N(lu) *F, const T *g, T *restrict w, T *v) {
  for (int k = 0; k < F->n; k++) {
    T t = g[F->pc[k]];
    for (int e = F->Up[k]; e < F->Up[k + 1]; e++) t -= F->Ux[e] * w[F->Ui[e]];
    w[k] = t * F->Ud[k];
  }
  for (int k = F->n - 1; k >= 0; k--) {
    T t = w[k];
    for (int l = F->Lp[k]; l < F->Lp[k + 1]; l++) t -= F->Lx[l] * w[F->Li[l]];
    w[k] = t;
    v[F->pr[k]] = t;
  }
}
