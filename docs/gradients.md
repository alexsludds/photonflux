# Optimizing by gradient

The **Gradient** method of the Optimize panel and of a flow's Optimize step finds
the derivative of the objective by every parameter for about the price of one more
run, however many parameters there are. It takes up to 1,000; Bayesian optimization
and Nelder-Mead stop at 10.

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
- **Fixed lines in the results**: evaluations marked *check* are runs of the app's own
  solver. It runs the start and the best design, and its numbers are the ones
  reported. A constraint it finds missed is tightened and the search goes on.

It works on DC, DC sweep and transient steps, and on the figures of merit `tdecq`,
`tdec`, `rlm`, `oma_dbm`, `er_db`, `il_db` and `rel_oma_db`. It says so and stops where
it cannot help: PDK transistors, transient noise, AC, several corners at once, and
parameters that are fixed when a circuit is built (a fitted channel's length, the
number of sections of a traveling-wave device).

## Measured

On a 12-core M-series laptop, with other work running:

| Flow | Parameters | Objective at the start | Found | Evaluations | Time |
|---|---|---|---|---|---|
| Example 65, eight DR8 lanes: worst OMA − TDECQ | 104 | −4.65 dBm, seven RLM limits missed | +1.10 dBm, all met | 55 | 4 min |
| Example 48, 106 GBd ring: worst of four margins | 5 | −1.68 | −1.17 | 69 | 34 s |
| the same with Bayesian optimization | 5 | −1.68 | −1.55 | 50 | 99 s |
| Example 49, the same with traveling-wave arms | 8 | −2.43 | −1.13 | 80 | 4 min |

## How it works

1. **The circuit** is solved by the C engine (`photonflux/engine`), which then goes
   through the same time steps backwards (`photonflux/adjoint.py`). The derivatives are
   those of the discrete solution, so they match finite differences at any time step.
2. **Figures of merit** are computed by `photonflux/smooth.py` in a form that has
   derivatives: the reference receiver's filter, the equalizer (solved for, with its
   limits), the threshold trims and the noise a receiver may add. TDECQ is within
   0.08 dB of stateye's for PAM4, TDEC within 0.15 dB.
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
