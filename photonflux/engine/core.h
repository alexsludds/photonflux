/* photonflux circuit engine: what generated device kinds and callers share. */
#ifndef PF_CORE_H
#define PF_CORE_H
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* One kind of device, written by photonflux.engine.kinds. A device has nu real
   unknowns u and as many equations f(u, t) + dq(u)/dt = 0. What is linear in u
   is given once as stamps; the rest is f and q of nr equations in nz unknowns.
   "c" are values kept from the parameters p; t is the time, followed by the
   device's nw waveform values. */
typedef struct {
  const char *name;
  int32_t np, nc, nu, nz, nr, nw;
  int32_t ng, nq, nb, nt, ns;    /* entries of g, q, b, t, s below */
  const int32_t *z, *r;          /* the nonlinear part's unknowns, equations */
  const int32_t *g, *q;          /* linear stamps: (equation, unknown) pairs */
  const int32_t *b, *t;          /* equations with a constant, a driven offset */
  const int32_t *s;              /* slopes: (index into r, index into z) pairs */
  void (*setup)(const double *p, double *c);
  void (*stamp)(const double *p, double *g, double *q, double *b);
  void (*drive)(const double *c, const double *t, double *b);
  void (*eval)(const double *u, const double *c, const double *t, double *f,
               double *q);
  void (*slope)(const double *u, const double *c, const double *t, double *f,
                double *q, double *df, double *dq);
  /* gp += lf . df/dp + lq . dq/dp, u: all nu unknowns; or null */
  void (*grad)(const double *u, const double *c, const double *t,
               const double *lf, const double *lq, double *gp);
} pf_kind;

extern const pf_kind *const pf_kinds[];
extern const int32_t pf_kind_count;

typedef struct pf_circuit pf_circuit;

/* ints: 0, unknowns, groups, linear entries, tables; (kind, devices) of each
   group; every device's unknowns (-1: ground); rows then columns of the linear
   entries; (equation, points) of each table; the nw tables each device reads.
   reals: every device's parameters; G then C of the linear entries; the offset
   of each equation; per table k0, k1, period, times, values.
   A table is a waveform w(t), interpolated, repeating if it has a period; one
   with no points takes w from pf_feed. It drives its equation, unless that is
   -1, with -(k0 + k1 w(t)).
   pf_feed: a row for each step ahead, of the values of those tables. The array
   is read by the calls that follow, so it must live until the next pf_feed. */
pf_circuit *pf_new(const int32_t *ints, const double *reals);
void pf_free(pf_circuit *c);
void pf_params(pf_circuit *c, const double *reals);
int pf_dc(pf_circuit *c, double *y, double t, int most, double tol);
int pf_start(pf_circuit *c, const double *y0, double t0, double h);
void pf_feed(pf_circuit *c, const double *w);
int pf_rescue(pf_circuit *c, const double *before);
int pf_run(pf_circuit *c, int count, const int32_t *save, int nsave, double *out);
void pf_last(const pf_circuit *c, const int32_t *save, int nsave, double *out);
void pf_state(const pf_circuit *c, double *y, int64_t *counts);
void pf_back(pf_circuit *c, double t0, double h);
int pf_backward(pf_circuit *c, int64_t last, int count, const double *y,
                const int32_t *save, int nsave, const double *g, double *gp,
                double *gw);
int pf_linear(pf_circuit *c, const double *y, int32_t *Ap, int32_t *Ai, double *G,
              double *C);
int pf_ac(int n, const int32_t *Ap, const int32_t *Ai, const double *G,
          const double *C, int nf, const double *f, int nb, const double *b,
          int transposed, double *out);
#endif
