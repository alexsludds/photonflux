/* An IBIS-AMI model that simulates a photonflux circuit.
 *
 * Compiled with core.c, the circuit's device kinds and its data (the pf_ami
 * structure at the end of the generated file, see photonflux/ami_export.py).
 *
 * AMI_GetWave steps the circuit itself, nonlinearities included: the tool's
 * waveform drives it in place of the source that was chosen for the export. The
 * circuit starts settled at the waveform's first value.
 * AMI_Init returns the impulse response of the linear model closest to it.
 * The circuit goes from one settled level to the other and back, along the
 * edge the channel gives the signal; what random data then does differently is
 * put on the first cursors by least squares. Linear circuits come out exact.
 *
 * The same library is also the transmitter a redriver needs behind that
 * receiver, under the name <name>_out: it passes on what it is given. */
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
  int m, begun, failed, passes;    /* m: time steps per sample; passes: <name>_out */
  double level[2], sum;            /* sum: of the outputs simulated */
  char text[256], msg[256];
} model;

static int blank(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

/* What follows "(name " in the parameter string; null if it is not there. */
static const char *entry(const char *s, const char *name) {
  const size_t n = strlen(name);
  while (s && (s = strchr(s, '('))) {
    for (s++; blank(*s); s++) {}
    if (strncmp(s, name, n) || !blank(s[n])) continue;
    for (s += n; blank(*s) || *s == '"'; s++) {}
    return s;
  }
  return NULL;
}

/* The number there, or fallback. (Not by strtod: a tool that has set its locale
   to one with decimal commas would have it stop at the point.) */
static double setting(const char *s, const char *name, double fallback) {
  double x = 0.0;
  int digits = 0, power = 0, e = 0;
  if (!(s = entry(s, name))) return fallback;
  const int minus = *s == '-';
  if (*s == '-' || *s == '+') s++;
  for (int point = 0; (*s >= '0' && *s <= '9') || (*s == '.' && !point); s++) {
    if (*s == '.') { point = 1; continue; }
    if (x < 1e17) { x = 10.0 * x + (*s - '0'); power -= point; }
    else power += !point;
    digits++;
  }
  if (!digits) return fallback;
  if (*s == 'e' || *s == 'E') {
    const int down = s[1] == '-';
    for (s += 1 + (s[1] == '-' || s[1] == '+'); *s >= '0' && *s <= '9'; s++)
      if (e < 1000) e = 10 * e + (*s - '0');
    if (down) e = -e;
  }
  power += e;
  /* (powers of ten up to 22 are exact) */
  while (power > 0 && x < INFINITY) {
    const int by = power < 22 ? power : 22;
    x *= pow(10.0, by);
    power -= by;
  }
  while (power < 0 && x > 0.0) {
    const int by = power > -22 ? -power : 22;
    x /= pow(10.0, by);
    power += by;
  }
  return minus ? -x : x;
}

/* The number x with six digits, whatever the locale. */
static void print(char to[32], double x) {
  int e = 0;
  if (!(fabs(x) < INFINITY)) x = 0.0;
  if (x != 0.0) {
    e = (int)floor(log10(fabs(x)));
    if (fabs(x) * pow(10.0, -e) + 5e-6 >= 10.0) e++;
  }
  const long m = lround(fabs(x) * pow(10.0, -e) * 1e5);
  snprintf(to, 32, "%s%ld.%05lde%d", x < 0.0 ? "-" : "", m / 100000, m % 100000, e);
}

/* Is this the parameter string of <name>_out? */
static int passes_on(const char *s) {
  const size_t n = strlen(pf_ami.name);
  if (!s || !(s = strchr(s, '('))) return 0;
  for (s++; blank(*s); s++) {}
  return !strncmp(s, pf_ami.name, n) && !strncmp(s + n, "_out", 4)
         && (blank(s[n + 4]) || s[n + 4] == ')' || s[n + 4] == '(');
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
      pf_last(M->c, pf_ami.out, pf_ami.nout, M->out + (size_t)done * pf_ami.nout);
      done++;
    }
    for (int i = 0; i < n; i++) {
      const double v = output(M->out + (size_t)((i + 1) * m - 1) * pf_ami.nout, 0);
      M->sum += v;
      y[at + i] = M->gain * (v - M->centre);
    }
  }
  return 1;
}

/* Start settled at the input ``level``: at 0, from the operating point M->y.
   Some circuits never stand still (carriers of several wavelengths beat, other
   sources have patterns): with ``warm``, those run for a while first. value: the
   output there, averaged over the second half of it. */
static int begin(model *M, double level, int warm, double *value) {
  const int n = pf_ami.ints[1];
  double *y = malloc((n + 1) * sizeof *y);
  M->last = M->feed[0] = level;
  pf_feed(M->c, M->feed);
  int ok = y != NULL;
  if (ok) {
    memcpy(y, M->y, n * sizeof(double));
    ok = (level == 0.0 || pf_dc(M->c, y, 0.0, 300, 1e-9)) && pf_start(M->c, y, 0.0, M->ts / M->m);
    if (value) *value = output(y, 1);
  }
  free(y);
  if (ok && warm && pf_ami.warm > 0.0) {
    double x[BLOCK];
    const long blocks = (long)ceil(pf_ami.warm / M->ts / BLOCK);
    for (int half = 0; half < 2 && ok; half++) {
      M->sum = 0.0;
      for (long k = 0; k < blocks && ok; k++) {
        for (int i = 0; i < BLOCK; i++) x[i] = level;
        ok = simulate(M, x, x, BLOCK);
      }
    }
    if (value) *value = M->sum / ((double)blocks * BLOCK);
  }
  return ok;
}

/* The response, less its past value, to one sample more of the edge e (from 0
   to 1) as the input swings by it between -swing/2 and swing/2; per volt of
   swing, the average of rising and falling. */
static int response(model *M, double swing, const double *e, double *p, long n) {
  double *x = malloc(n * sizeof *x), *q = malloc(n * sizeof *q);
  int ok = x && q;
  double from = 0.0;
  for (long i = 0; i < n; i++) p[i] = 0.0;
  for (int sign = 1; ok && sign >= -1; sign -= 2) {
    double v = 0.0;
    ok = begin(M, -0.5 * sign * swing, 1, &v);
    from += sign * M->gain * (v - M->centre) / (2.0 * swing);
    for (long i = 0; ok && i < n; i++) x[i] = sign * swing * ((e ? e[i] : 1.0) - 0.5);
    ok = ok && simulate(M, x, q, n);
    for (long i = 0; ok && i < n; i++) p[i] += sign * q[i] / (2.0 * swing);
  }
  for (long i = n - 1; ok && i > 0; i--) p[i] -= p[i - 1];
  p[0] -= from;
  free(x);
  free(q);
  return ok;
}

/* The Fourier transform of n complex values (n a power of two), in place. */
static void fourier(double *a, long n, int sign) {
  for (long i = 1, j = 0; i < n; i++) {
    long bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j)
      for (int k = 0; k < 2; k++) {
        const double t = a[2 * i + k];
        a[2 * i + k] = a[2 * j + k];
        a[2 * j + k] = t;
      }
  }
  for (long half = 1; half < n; half *= 2)
    for (long k = 0; k < half; k++) {
      const double turn = sign * 3.141592653589793 * k / half, c = cos(turn), s = sin(turn);
      for (long i = k; i < n; i += 2 * half) {
        double *u = a + 2 * i, *v = u + 2 * half;
        const double x = c * v[0] - s * v[1], y = c * v[1] + s * v[0];
        v[0] = u[0] - x; v[1] = u[1] - y;
        u[0] += x; u[1] += y;
      }
    }
}

/* Filter the ``cols`` impulse responses of ``rows`` samples at m with p. */
static int filter(double *m, long rows, long cols, const double *p) {
  long n = 2;
  while (n < 2 * rows) n *= 2;
  double *f = calloc(2 * n, sizeof *f), *a = malloc(2 * n * sizeof *a);
  const int ok = f && a;
  if (ok) {
    for (long i = 0; i < rows; i++) f[2 * i] = p[i] / n;
    fourier(f, n, -1);
  }
  for (; ok && cols > 0; cols -= 2, m += 2 * rows) {    /* two real ones at a time */
    double *other = cols > 1 ? m + rows : NULL;
    memset(a, 0, 2 * n * sizeof *a);
    for (long i = 0; i < rows; i++) { a[2 * i] = m[i]; a[2 * i + 1] = other ? other[i] : 0.0; }
    fourier(a, n, -1);
    for (long i = 0; i < n; i++) {
      const double x = a[2 * i], y = a[2 * i + 1];
      a[2 * i] = x * f[2 * i] - y * f[2 * i + 1];
      a[2 * i + 1] = x * f[2 * i + 1] + y * f[2 * i];
    }
    fourier(a, n, 1);
    for (long i = 0; i < rows; i++) { m[i] = a[2 * i]; if (other) other[i] = a[2 * i + 1]; }
  }
  free(f);
  free(a);
  return ok;
}

/* out += the symbols a on the pulse response p */
static void superpose(const double *a, long symbols, int ui, const double *p, long rows,
                      double sign, double *out) {
  const long n = symbols * ui;
  for (long k = 0; k < symbols; k++) {
    const long most = n - k * ui < rows ? n - k * ui : rows;
    double *to = out + k * ui;
    for (long i = 0; i < most; i++) to[i] += sign * a[k] * p[i];
  }
}

/* Correct the linear model h of the way from an ideal input to the output (per
   sample) by what it misses of the circuit's answer to random data. e is the
   edge that arrives when the ideal input goes from 0 to 1, ui the samples per
   symbol. */
static int correct(model *M, const double *e, double *h, long rows, int ui, int pam4) {
  enum { CURSORS = 64, SYMBOLS = 768 };
  double *q = malloc(rows * sizeof *q), most = 0.0, sum = 0.0;
  if (!q) return 0;
  /* the pulse response of h, and its first cursor */
  for (long i = 0; i < rows; i++) q[i] = sum += h[i];
  for (long i = rows - 1; i >= ui; i--) q[i] -= q[i - ui];
  for (long i = 0; i < rows; i++) most = fmax(most, fabs(q[i]));
  long at = 0;
  while (at < rows && fabs(q[at]) < 0.01 * most) at++;
  at = at / ui;
  /* (the answer comes that much later than the data) */
  const long symbols = at + SYMBOLS, n = symbols * ui;
  double *p = malloc(rows * sizeof *p), *x = calloc(n, sizeof *x), *y = malloc(n * sizeof *y);
  double *a = malloc(symbols * sizeof *a), *R = calloc(CURSORS * CURSORS, sizeof *R);
  double *d = calloc((size_t)CURSORS * ui, sizeof *d);
  int ok = p && x && y && a && R && d;
  if (ok) {
    uint32_t state = 0x2545F491u;
    for (long k = 0; k < symbols; k++) {
      state ^= state << 13; state ^= state >> 17; state ^= state << 5;
      a[k] = pam4 ? (double)((state >> 9) & 3) / 3.0 - 0.5 : (double)((state >> 9) & 1) - 0.5;
    }
    for (long i = 0; i < rows; i++) p[i] = (e ? e[i] : 1.0) - (i < ui ? 0.0 : e ? e[i - ui] : 1.0);
    superpose(a, symbols, ui, p, rows, 1.0, x);
    ok = begin(M, 0.0, 1, NULL) && simulate(M, x, y, n);
  }
  if (ok && pf_ami.warm > 0.0) {    /* less what the other patterns alone do */
    for (long i = 0; i < n; i++) x[i] = 0.0;
    ok = begin(M, 0.0, 1, NULL) && simulate(M, x, x, n);
    for (long i = 0; i < n; i++) y[i] -= x[i];
  }
  if (ok) {
    double mean = 0.0;
    superpose(a, symbols, ui, q, rows, -1.0, y);
    for (long i = at * ui; i < n; i++) mean += y[i] / (n - at * ui);
    for (long i = 0; i < n; i++) y[i] -= mean;
    const int count = rows / ui - at < CURSORS ? (int)(rows / ui - at) : CURSORS;
    /* least squares, the same matrix at every phase */
    double *b = d;
    for (int i = 0; i < count; i++, b += ui)
      for (long k = at + i; k < symbols; k++) {
        const double s = a[k - at - i];
        for (int j = 0; j <= i; j++) R[i * CURSORS + j] += s * a[k - at - j];
        for (int j = 0; j < ui; j++) b[j] += s * y[k * ui + j];
      }
    for (int i = 0; i < count; i++) R[i * CURSORS + i] *= 1.02;
    for (int i = 0; i < count; i++) {                /* Cholesky */
      double *r = R + i * CURSORS;
      for (int j = 0; j <= i; j++) {
        const double *q = R + j * CURSORS;            /* (row j) */
        double s = r[j];
        for (int k = 0; k < j; k++) s -= r[k] * q[k];
        r[j] = j < i ? s / q[j] : sqrt(fmax(s, 1e-9));
      }
      for (int j = 0; j < ui; j++) {
        double s = d[i * ui + j];
        for (int k = 0; k < i; k++) s -= r[k] * d[k * ui + j];
        d[i * ui + j] = s / r[i];
      }
    }
    for (int i = count - 1; i >= 0; i--)
      for (int j = 0; j < ui; j++) {
        double s = d[i * ui + j];
        for (int k = i + 1; k < count; k++) s -= R[k * CURSORS + i] * d[k * ui + j];
        d[i * ui + j] = s / R[i * CURSORS + i];
      }
    /* a constant input has a constant output: the same sum at every phase */
    double size[CURSORS], all = 0.0, level = 0.0;
    for (int i = 0; i < count; i++) {
      size[i] = 0.0;
      for (int j = 0; j < ui; j++) { size[i] += fabs(d[i * ui + j]); level += d[i * ui + j] / ui; }
      all += size[i];
    }
    for (int j = 0; j < ui && all > 0.0; j++) {
      double off = -level;
      for (int i = 0; i < count; i++) off += d[i * ui + j];
      for (int i = 0; i < count; i++) d[i * ui + j] -= off * size[i] / all;
    }
    /* pulse to step to impulse response */
    for (int i = 1; i < count; i++)
      for (int j = 0; j < ui; j++) d[i * ui + j] += d[(i - 1) * ui + j];
    for (long i = 0; i < (long)count * ui; i++) h[at * ui + i] += d[i] - (i ? d[i - 1] : 0.0);
  }
  free(q); free(p); free(x); free(y); free(a); free(R); free(d);
  return ok;
}

/* AMI_Init's part: the circuit's linear model applied to the impulse matrix. */
static int linear(model *M, double *matrix, long rows, long aggressors, double ui, int pam4) {
  double *p = malloc(rows * sizeof *p), *e = malloc(rows * sizeof *e);
  const double exact = ui > 0.0 && ui < 1e6 * M->ts ? ui / M->ts : 0.0;
  const int per = (int)(exact + 0.5), whole = per >= 4 && fabs(exact - per) < 1e-3 && rows >= 8 * per;
  int ok = p && e;
  if (ok && pf_ami.first)                    /* a transmitter: ideal edges in */
    ok = response(M, 1.0, NULL, p, rows) && (!whole || correct(M, NULL, p, rows, per, pam4))
         && filter(matrix, rows, aggressors + 1, p);
  else if (ok) {
    /* the edge that arrives, and its swing: what the channel leaves of 1 V */
    double sum = 0.0, peak = 0.0;
    for (long i = 0; i < rows; i++) {
      e[i] = sum += matrix[i] * M->ts;
      peak = fmax(peak, fabs(sum));
    }
    const double swing = fmin(1.0, fmax(0.02, peak));
    const int settles = fabs(sum) > 0.5 * peak;
    if (!settles || aggressors > 0)
      ok = response(M, settles ? 0.02 : swing, NULL, p, rows)
           && filter(matrix + (settles ? rows : 0), rows, aggressors + !settles, p);
    if (ok && settles) {
      for (long i = 0; i < rows; i++) e[i] /= sum;
      ok = response(M, swing, e, p, rows);
      for (long i = 0; i < rows; i++) { e[i] *= sum; p[i] *= sum; }
      ok = ok && (!whole || correct(M, e, p, rows, per, pam4));
      for (long i = 0; ok && i < rows; i++) matrix[i] = p[i] / M->ts;
    }
  }
  free(p);
  free(e);
  return ok;
}

static void forget(model *M) {
  if (!M) return;          /* (pf_free and free take null pointers) */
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
  model *M = calloc(1, sizeof *M);
  if (memory) *memory = M;
  if (message) *message = M ? M->msg : lost;
  if (!M) return 0;
  if (out) *out = M->text;
  if ((M->passes = passes_on(in))) {
    snprintf(M->text, sizeof M->text, "(%s_out)", pf_ami.name);
    return 1;
  }
  M->failed = 1;                       /* until all of this has worked */
  /* (the circuit's own allocations are many and small: see that there is room;
     volatile, or a compiler leaves out what is freed unused) */
  const size_t samples = rows > 0 ? (size_t)rows : 0;
  void *volatile room = malloc(((size_t)pf_ami.nreals * 64 + samples * 16) * sizeof(double)
                               + ((size_t)16 << 20));
  free(room);
  if (!room) { snprintf(M->msg, sizeof M->msg, "%s", lost); return 0; }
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
  memcpy(M->y, pf_ami.start, n * sizeof(double));
  pf_feed(M->c, M->feed);
  if (!pf_dc(M->c, M->y, 0.0, 300, 1e-9)) {
    snprintf(M->msg, sizeof M->msg, "no operating point with these parameters");
    return 0;
  }
  if (!begin(M, 0.0, 1, &M->centre)) {
    snprintf(M->msg, sizeof M->msg, "the circuit's matrix is singular");
    return 0;
  }
  if (begin(M, -0.5, 1, &M->level[0]) && begin(M, 0.5, 1, &M->level[1]))
    M->centre = 0.5 * (M->level[0] + M->level[1]);
  else M->level[0] = M->level[1] = M->centre;
  const char *pam4 = entry(in, "Modulation");
  if (matrix && rows > 0
      && !linear(M, matrix, rows, aggressors, ui, pam4 && !strncmp(pam4, "PAM4", 4))) {
    snprintf(M->msg, sizeof M->msg, "the circuit did not converge");
    return 0;
  }
  char low[32], high[32];
  print(low, M->gain * (M->level[0] - M->centre));
  print(high, M->gain * (M->level[1] - M->centre));
  snprintf(M->text, sizeof M->text, "(%s (out_low %s) (out_high %s))", pf_ami.name, low, high);
  M->failed = 0;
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
  if (M->passes || size < 1) return 1;
  if (!M->begun && !begin(M, wave[0], 0, NULL) && !begin(M, 0.0, 0, NULL)) size = -1;
  M->begun = 1;
  if (size > 0 && simulate(M, wave, wave, size)) return 1;
  M->failed = 1;
  snprintf(M->text, sizeof M->text, "(%s (error \"a time step did not converge\"))",
           pf_ami.name);
  return 0;
}

EXPORT long AMI_Close(void *memory) {
  forget(memory);
  return 1;
}
