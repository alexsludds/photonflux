# The browser version

`webapp/browser/build.py` turns the web app into a static site: files that any host
can serve, with no server behind them. The same editor opens, and circuits are
simulated on the visitor's computer, including edited ones, flows and the gradient
optimizer.

```bash
pip install -e '.[eye,native]'            # and bin/openvaf-ir, see the README
python webapp/browser/build.py site       # 37 MB; downloads Pyodide once (24 MB)
python -m http.server -d site             # http://localhost:8000
```

## What it does not do

- **Foundry transistors** (SKY130 and the optional PDKs) and **IBIS-AMI models**: the
  examples that need them are listed as *Desktop app only*, and a circuit with one says
  so when it is run.
- **Bayesian optimization**: BoTorch does not run in a browser. Such a step searches by
  gradient instead and says so in the log.
- **Nonlinear fibers** with more than 10 segments: the model gets too large.
- **Verilog-A uploads**, IBIS-AMI exports and the notebook link need the desktop app or
  the server.

A PAM4 eye takes up to 0.5 GB of memory, and the 104-parameter flow of example 66 1.2 GB.

## Publishing it

The *Browser version* workflow builds the site for each pull request that touches the
app, runs every example in it, and keeps it as an artifact. To put it on GitHub Pages,
choose *GitHub Actions* as the source under Settings → Pages once, then run the workflow
by hand on `main`. Anyone with the address can then open it.

## How it works

1. **Python in a web worker.** `runtime.js` starts [Pyodide](https://pyodide.org), which
   runs the app's own `webapp` and `photonflux` packages. `page.js` stands in for
   `fetch`: the app's requests go to the worker, and answers that never change (parts,
   examples, Verilog-A sources) come from files written when the site is built.
2. **No JAX.** There is none for a browser, so `photonflux/nojax` stands in for the parts
   of JAX and circulax that device models are written with. Where JAX would trace a
   model, it writes down the same arithmetic as a graph. The Verilog-A models are lowered
   when the site is built.
3. **The C engine as WebAssembly.** The solver (`photonflux/engine`) is compiled once,
   into `core.wasm`. Device models are not known until a circuit is drawn, and a browser
   has no compiler, so `photonflux/engine/wasm.py` writes each one as a small WebAssembly
   module straight from its graph.
4. **stateye in NumPy.** `photonflux/_stateye_pure.py` replaces its three compiled
   modules, so TDECQ and TDEC are measured by the same code as in the app.

Answers agree with the app's to the solvers' tolerance (`tests/test_nojax.py`,
`tests/test_wasm.py`, `tests/test_stateye_pure.py`). Where the app adapts its time step,
the browser version halves a fixed one until the waveforms stop changing. A run where that
would take over four million steps is refused.

Python in a worker cannot be interrupted, so *Stop* ends the worker and starts another.
Uploaded files are kept in the browser's own storage and sent to each new one.
