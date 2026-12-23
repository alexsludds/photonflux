/* An IBIS-AMI model that simulates a photonflux circuit.
 *
 * Compiled with core.c, the circuit's device kinds and its data (the pf_ami
 * structure at the end of the generated file, see photonflux/ami_export.py).
 *
 * AMI_GetWave steps the circuit itself, nonlinearities included: the tool's
 * waveform drives it in place of the source that was chosen for the export.
 * AMI_Init returns the impulse response of the closest linear model, taken
 * from the circuit's response to a rising and a falling step of the full
 * swing, so that statistical analysis sees the outer levels it really has. */
#include "ami.h"

#include <stdio.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

enum { BLOCK = 256 };              /* samples simulated at a time */

typedef struct {
  pf_circuit *c;
  double *reals, *y, *feed, *out;  /* y: the operating point at mid level */
  double ts, centre, gain, last;
  int m, failed, rescued;          /* m: time steps per sample */
  double level[2];
  char text[256], msg[256];
} model;

/* The number after "(name " in the parameter string, or fallback. */
static double setting(const char *s, const char *name, double fallback) {
  const size_t n = strlen(name);
  while (s && (s = strchr(s, '('))) {
    s++;
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
    if (strncmp(s, name, n)) continue;
    const char *v = s + n;
    if (*v != ' ' && *v != '\t' && *v != '\n' && *v != '\r') continue;
    char *end;
    const double x = strtod(v, &end);
    return end == v ? fallback : x;
  }
  return fallback;
}

static double output(const double *y, int stride) {
  double v = 0.0;
  for (int e = 0; e < pf_ami.nout; e++)
    v += pf_ami.weight[e] * y[stride ? pf_ami.out[e] : e];
  return v;
}

/* Take ``count`` samples of the input x to the circuit's output y. */
static int simulate(model *M, const double *x, double *y, long count) {
  const int m = M->m;
  for (long at = 0; at < count; at += BLOCK) {
    const int n = count - at < BLOCK ? (int)(count - at) : BLOCK, steps = n * m;
    double before = M->last;
    for (int i = 0; i < n; i++) {
      const double to = x[at + i];
      for (int j = 1; j <= m; j++)
        M->feed[i * m + j - 1] = M->last + (to - M->last) * j / m;
      M->last = to;
    }
    for (int done = 0; done < steps;) {
      pf_feed(M->c, M->feed + done);
      if (done) before = M->feed[done - 1];
      const int took = pf_run(M->c, steps - done, pf_ami.out, pf_ami.nout,
                              M->out + (size_t)done * pf_ami.nout);
      done += took;
      if (done == steps) break;
      /* a step did not converge: take it in smaller ones */
      pf_feed(M->c, M->feed + done);
      if (done) before = M->feed[done - 1];
      if (!pf_rescue(M->c, &before)) return 0;
      M->rescued++;
      pf_last(M->c, pf_ami.out, pf_ami.nout, M->out + (size_t)done * pf_ami.nout);
      done++;
    }
    for (int i = 0; i < n; i++)
      y[at + i] = M->gain * (output(M->out + (size_t)((i + 1) * m - 1) * pf_ami.nout, 0)
                             - M->centre);
  }
  return 1;
}

static int begin(model *M) {
  M->last = 0.0;
  M->feed[0] = 0.0;
  pf_feed(M->c, M->feed);
  return pf_start(M->c, M->y, M->ts / M->m);
}

/* The response to a unit sample, of the linear model at this swing (peak). */
static int response(model *M, double swing, double *p, long n) {
  double *x = malloc(n * sizeof *x), *q = malloc(n * sizeof *q);
  int ok = x && q;
  for (int sign = 1; ok && sign >= -1; sign -= 2) {
    for (long i = 0; i < n; i++) x[i] = sign * swing;
    ok = begin(M) && simulate(M, x, q, n);
    for (long i = 0; ok && i < n; i++)
      p[i] = (sign > 0 ? 0.0 : p[i]) + sign * q[i] / (2.0 * swing);
  }
  for (long i = n - 1; ok && i > 0; i--) p[i] -= p[i - 1];
  free(x);
  free(q);
  return ok;
}

static void forget(model *M) {
  if (!M) return;
  pf_free(M->c);
  free(M->reals);
  free(M->y);
  free(M->feed);
  free(M->out);
  free(M);
}

EXPORT long AMI_Init(double *matrix, long rows, long aggressors, double ts, double ui,
                     char *in, char **out, void **memory, char **message) {
  static char lost[] = "out of memory";
  (void)ui;
  model *M = calloc(1, sizeof *M);
  if (memory) *memory = M;
  if (message) *message = M ? M->msg : lost;
  if (!M) return 0;
  if (out) *out = M->text;
  if (!(ts > 0.0)) { snprintf(M->msg, sizeof M->msg, "no sample interval"); return 0; }
  M->ts = ts;
  M->m = (int)ceil(ts / pf_ami.dt * (1.0 - 1e-9));
  if (M->m < 1) M->m = 1;
  M->reals = malloc(pf_ami.nreals * sizeof(double));
  M->y = calloc(pf_ami.ints[1] + 1, sizeof(double));
  M->feed = calloc((size_t)BLOCK * M->m, sizeof(double));
  M->out = malloc((size_t)BLOCK * M->m * (pf_ami.nout + 1) * sizeof(double));
  if (!M->reals || !M->y || !M->feed || !M->out) {
    snprintf(M->msg, sizeof M->msg, "%s", lost);
    return 0;
  }
  memcpy(M->reals, pf_ami.reals, pf_ami.nreals * sizeof(double));
  for (int e = 0; e < pf_ami.nparams; e++) {
    const pf_ami_param *a = &pf_ami.params[e];
    const double v = setting(in, a->name, NAN);
    if (v == v) M->reals[a->at] = v * a->scale;
  }
  /* the input as the circuit sees it: offset + gain v, over the source's own */
  const double g = setting(in, "in_gain", 1.0), o = setting(in, "in_offset", 0.0);
  double *k = M->reals + pf_ami.fed;
  k[0] += o;
  k[1] *= g;
  M->gain = setting(in, "out_gain", pf_ami.gain);
  M->c = pf_new(pf_ami.ints, M->reals);

  /* operating point at mid level, and the output levels of the two rails */
  const int n = pf_ami.ints[1];
  double *y = calloc(n + 1, sizeof *y);
  memcpy(M->y, pf_ami.start, n * sizeof(double));
  pf_feed(M->c, M->feed);
  if (!y || !pf_dc(M->c, M->y, 0.0, 300, 1e-9)) {
    snprintf(M->msg, sizeof M->msg, "no operating point with these parameters");
    free(y);
    return 0;
  }
  int rails = 1;
  for (int e = 0; e < 2; e++) {
    memcpy(y, M->y, n * sizeof(double));
    M->feed[0] = e ? 0.5 : -0.5;
    rails &= pf_dc(M->c, y, 0.0, 300, 1e-9) != 0;
    M->level[e] = output(y, 1);
  }
  M->feed[0] = 0.0;
  free(y);
  M->centre = rails ? 0.5 * (M->level[0] + M->level[1]) : output(M->y, 1);

  double *p = matrix && rows > 0 ? malloc(rows * sizeof *p) : NULL;
  if (p) {
    /* swing: what is left of +-0.5 V after the channel ahead of a receiver */
    double dc = 0.0;
    for (long i = 0; i < rows; i++) dc += matrix[i] * ts;
    dc = fabs(dc);
    const double swing = pf_ami.first ? 0.5 : 0.5 * fmin(1.0, fmax(0.02, dc));
    if (!response(M, swing, p, rows)) {
      snprintf(M->msg, sizeof M->msg, "the circuit did not converge");
      free(p);
      return 0;
    }
    double most = 0.0;
    for (long i = 0; i < rows; i++) most = fmax(most, fabs(p[i]));
    long len = rows;
    while (len > 1 && fabs(p[len - 1]) < 1e-9 * most) len--;
    double *h = malloc(rows * sizeof *h);
    for (long a = 0; h && a <= aggressors; a++) {
      double *col = matrix + a * rows;
      memcpy(h, col, rows * sizeof *h);
      for (long i = 0; i < rows; i++) {
        double s = 0.0;
        for (long j = i < len ? 0 : i - len + 1; j <= i; j++) s += h[j] * p[i - j];
        col[i] = s;
      }
    }
    free(h);
    free(p);
  }
  if (!begin(M)) {
    snprintf(M->msg, sizeof M->msg, "the circuit's matrix is singular");
    return 0;
  }
  snprintf(M->text, sizeof M->text, "(%s (out_low %.6g) (out_high %.6g))", pf_ami.name,
           M->gain * (M->level[0] - M->centre), M->gain * (M->level[1] - M->centre));
  snprintf(M->msg, sizeof M->msg, "photonflux: %d unknowns, %d time step%s per sample",
           n, M->m, M->m > 1 ? "s" : "");
  return 1;
}

EXPORT long AMI_GetWave(double *wave, long size, double *clocks, char **out,
                        void *memory) {
  model *M = memory;
  if (!M || M->failed) return 0;
  if (out) *out = M->text;
  if (clocks) clocks[0] = -1.0;        /* no clock recovery: the tool's own */
  if (simulate(M, wave, wave, size)) return 1;
  M->failed = 1;
  snprintf(M->text, sizeof M->text, "(%s (error \"a time step did not converge\"))",
           pf_ami.name);
  return 0;
}

EXPORT long AMI_Close(void *memory) {
  forget(memory);
  return 1;
}
