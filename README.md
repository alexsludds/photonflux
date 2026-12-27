<div align="center">

# Photonflux

**Simulate photonic circuits and real transistors together.**

https://github.com/user-attachments/assets/380d78c1-164b-4188-b8e8-c00ac0030e2b

<sub>🔊 Sound on. Seagulls included.</sub>

### [▶ Try it in your browser](https://alexsludds.github.io/photonflux/) &nbsp;·&nbsp; [Download for Mac or Windows](https://github.com/alexsludds/photonflux/releases/latest)

<sub>The browser version has no SKY130 or other foundry transistors, IBIS-AMI models, Bayesian optimization or Verilog-A uploads.<br>
The desktop app has them all. [Full list](docs/browser.md#what-it-does-not-do)</sub>

</div>

## What it does

- **Optics and electronics in one solver.** Lasers, rings, modulators, fibers and
  photodiodes run in the same circuit as real SKY130 transistors, in DC, AC, noise
  and transient.
- **Eyes, TDECQ and BER.** Take a PAM4 link from bits to bit error rate, with
  equalizers, clock recovery and [IBIS-AMI models](docs/ibis-ami.md).
- **Optimize hundreds of parameters.** [Gradients through the circuit](docs/gradients.md)
  tune an 800G transmitter's 104 parameters in 57 runs.
- **From schematic to chip and back.** [Lay out the photonics](docs/layout.md) with
  gdsfactory, then simulate again with the layout's own lengths and parasitics.
- **22 guided labs.** Open a closed eye, lock a ring to its laser, or design a clock
  recovery loop, hands on.
- **Bring your own models.** Write a device in Verilog-A and drop it into a circuit.

## Ways to use it

| | Best for | Start here |
|---|---|---|
| **In your browser** | Trying it out, the labs. No foundry transistors or IBIS-AMI | [Open Photonflux](https://alexsludds.github.io/photonflux/). Nothing to install, and circuits stay on your computer. [Everything it leaves out](docs/browser.md#what-it-does-not-do) |
| **Desktop app** | Everything, including SKY130 | [Download](https://github.com/alexsludds/photonflux/releases/latest) for Mac (Apple Silicon, macOS 15 or newer) or Windows (x64). The apps are not signed, so [the first launch takes an extra click](desktop/README.md) |
| **Python library** | Scripts, sweeps, `jax.grad`, Linux | [Set it up](docs/guide.md#quick-start), then see the [examples](examples/README.md) |
| **Jupyter** | Working on a live schematic from a notebook | [Live bench notebook](examples/notebook_live_bench.ipynb), and [more](examples/notebooks/README.md) |
| **Command line** | Running saved flows in CI | `python -m photonflux flow testbench.json` |

```python
from photonflux import cx

laser = cx.cw_laser()
ring  = cx.va("ring_mod")                            # any Verilog-A model
nfet  = cx.sky130_fet("nfet_01v8", w=1.0, l=0.15)    # a real SKY130 transistor
```

The [guide](docs/guide.md) covers setup, architecture, transistor kits and writing models.

<div align="center">

## More seagulls

**The infomercial**

https://github.com/user-attachments/assets/6ac234fc-70ff-4ac1-83ed-86a92338be1a

**Gull Arcade**

https://github.com/user-attachments/assets/220186e5-491d-4c15-88a6-e711b801a306

</div>
