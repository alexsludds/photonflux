# Optimizing by gradient

The **Gradient** method of the Optimize panel and of a flow's Optimize step finds
the derivative of the objective by every parameter for about the price of one more
run, however many parameters there are. It takes up to 1,000; in a flow Bayesian
optimization and Nelder-Mead stop at 10, in the Optimize panel Nelder-Mead at 8.

## Using it

- **Name parameters by pattern.** `TX*.ffe_pre = -0.3 : 0.1` is one parameter for
  each instance that matches, and `RING*.kappa1 = -20% : 20%` a range around each
  one's start value. Variables of a flow work too.
- **Start from a design that works.** The search is local: it improves what it is
  given. With few parameters and no good start, put a Bayesian step first and let a
  gradient step refine its result.
- **Write the worst case as `min(a, b, ...)`** and limits as constraints. The search
  treats every argument, every constraint and the four level spacings within RLM
  separately, so it can follow the corner where two of them trade off.
- **The app's own solver has the last word.** Evaluations marked *check* are its runs:
  of the start and of the best design, whose numbers are the ones reported. A
  constraint it finds missed is tightened and the search goes on. The number of
  evaluations you allow includes these checks.

It works on DC, DC sweep and transient steps, and on the figures of merit `tdecq`,
`tdec`, `rlm`, `oma_dbm`, `er_db`, `il_db`, `rel_oma_db` and `opening`. It says so and
stops where it cannot help:

- PDK transistors, transient noise, AC steps, several corners at once, `bw_3db`;
- parameters that are fixed when a circuit is built: a fitted channel's length, the
  number of sections of a traveling-wave device, a source's symbol time or pattern;
- settings that take only certain values (an AMI transmitter's preset), and
  comparisons, `%` and `//` in an expression;
- an equalizer adapted by LMS or searched for the lowest TDECQ: MMSE and manual taps work;
- figures of merit in a circuit whose sources have different symbol times.

## Measured

On a 12-core M-series laptop with more or less other work running, which the times
depend on. *Found* is what the app's own solver says of the best design:

| Flow | Parameters | Objective at the start | Found | Evaluations | Time |
|---|---|---|---|---|---|
| Example 66, eight DR8 lanes: worst OMA − TDECQ | 104 | −4.65 dBm, seven RLM limits missed | +1.12 dBm, all met | 57 | 2.5 to 4.5 min |
| Example 48, 106 GBd ring: worst of four margins | 5 | −1.68 | −1.14 | 54 | 28 to 42 s |
| the same with Bayesian optimization | 5 | −1.68 | −1.55 | 50 | 99 s |
| Example 49, the same with traveling-wave arms | 8 | −2.43 | −1.06 | 77 | 4 to 5 min |

## How it works

1. **The circuit** is solved by the C engine (`photonflux/engine`), which then goes
   through the same time steps backwards (`photonflux/adjoint.py`). The derivatives are
   those of the discrete solution, so they match finite differences at any time step.
2. **Figures of merit** are computed by `photonflux/smooth.py` in a form that has
   derivatives: the reference receiver's filter, the equalizer (solved for, with its
   limits), the threshold trims and the noise a receiver may add. The levels are read
   at the instants stateye reads them, so OMA, extinction ratio and RLM agree with the
   app's to four digits. TDECQ and TDEC are computed from the samples and not from a
   histogram: they are mostly within 0.03 dB of the app's, and 0.1 to 0.2 dB off for some
   poor eyes (above 3 dB).
3. **The search** (`webapp/gradopt.py`) linearizes every figure and constraint that is
   close to deciding the score, and moves to the best point of that model within a
   trust region, with a curvature learnt from the last twelve moves.
4. **Rippling parameters.** Half a micron more of ring moves its resonance by a whole
   spacing, so the slope along the ring's length tells of the ripple alone. A few runs
   next to the start find such parameters. They are moved in larger steps, between
   descents along the others.

A record without the long runs of equal symbols that define OMA<sub>outer</sub> gives a
lower TDECQ than the full pattern: for example 48's link 2.0 dB from 1,000 UI against
2.6 dB from the full PRBS13Q. Use a source with `sequence = prbs+oma`, which writes the
runs every 512 UI, or finish the flow with an Evaluate step.

## In Python

The slope of the TDECQ of a ring modulator (example 46) by its coupling:

```python
import json
import sys

import numpy as np

sys.path.insert(0, "webapp")
import simulate
import wavesrc

from photonflux import smooth
from photonflux.adjoint import Adjoint
from photonflux.engine import from_circulax
from photonflux.tape import Var, gradient

doc = json.load(open("webapp/examples/46_mrm_pam4_tdecq.json"))
sch = simulate.with_global_ui(doc["schematic"])
source = sch["instances"]["PRBS1"]["settings"]
ui = float(source["ui"])
symbols = np.rint(3 * wavesrc._symbols(source, 500)).astype(int)       # 0 to 3
circuit, _, _ = simulate._get_circuit(sch, 500 * ui)           # or your own circulax circuit

engine = from_circulax(circuit)
run = Adjoint(engine, workers=4)
save, _ = engine.saved(["popt"])                     # the field's real and imaginary part
at = engine.where("RING1__ring.kappa2")              # "instance.parameter"
kappa = Var(engine.params[at])
y = run.transient({at: kappa}, {}, t1=500 * ui, steps=500 * 32, save=save)
power = y[1:, 0] ** 2 + y[1:, 1] ** 2
eye = smooth.measure(power, symbols, 32, levels=4, ref=smooth.reference(1 / ui, 4))
slope, = gradient(eye.tdecq, [kappa])                # dB per unit of kappa2
```

`photonflux.tape` records what is computed from `Var`s, and `gradient(value, vars)` goes
back through it. A whole transient is one such operation.
