/* What the generated file of an exported IBIS-AMI model defines. */
#ifndef PF_AMI_EXPORT_H
#define PF_AMI_EXPORT_H
#include "core.h"

typedef struct { const char *name; int32_t at; double scale; } pf_ami_param;

typedef struct {
  const char *name;               /* root of the parameter tree */
  const int32_t *ints;            /* the circuit, for pf_new */
  const double *reals;
  int32_t nreals;
  const double *start;            /* its operating point */
  int32_t nparams;
  const pf_ami_param *params;     /* reals[at] = scale * value */
  int32_t fed;                    /* place in reals of the input's k0, k1 */
  int32_t nout;                   /* output voltage: sum of weight * unknown */
  const int32_t *out;
  const double *weight;
  double dt, gain, warm;          /* longest time step; output polarity; how long
                                     a circuit that never stands still takes to
                                     settle, 0 for one that does */
  int32_t first;                  /* a transmitter: driven at full swing */
  int32_t busy;                   /* other sources have patterns of their own */
} pf_ami_model;

extern const pf_ami_model pf_ami;
#endif
