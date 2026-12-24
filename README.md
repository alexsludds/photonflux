# Photonflux — Verilog-A photonics + SKY130 electronics

https://github.com/user-attachments/assets/0dac7b0e-1fee-4d63-bde9-962e2db27d65

<sub>🔊 Sound on. The 65-second trailer, VHS-tape vintage, seagulls included.</sub>

**[Download Photonflux for Mac](https://github.com/alexsludds/photonflux/releases/latest)**
(Apple Silicon, macOS 15 or newer)

Extract the ZIP and open **Photonflux.app**. Keep its window open while you
work. The editor opens in your default browser and simulations run on your
Mac. No Docker, Python installation, or account required. The app is not
signed: on first launch, dismiss the warning, then click **Open Anyway** in
System Settings → Privacy & Security. On Linux or Windows, use the
[Quick start](#quick-start), or build the `Dockerfile` locally.

Photonflux simulates **Verilog-A photonic compact models** together with **real
SKY130 PDK transistors** inside [circulax](https://github.com/gdsfactory/circulax)
(gdsfactory's differentiable JAX/Diffrax circuit simulator). Optics and
electronics live in **one JAX system** — Newton DC, Diffrax transient, AC, and
`jax.grad` run end-to-end through the photonics. Use it two ways: as a Python
library, or as a browser-based schematic editor + simulator.

```python
from photonflux import cx

LASER = cx.cw_laser()                                # CW: wavelength + power -> field E
MOD   = cx.mzm()                                     # field-convention MZM (twin of models/optical_power/mzm.va)
RING  = cx.va("ring_mod")                            # any models/*.va -> differentiable JAX component
NFET  = cx.sky130_fet("nfet_01v8", w=1.0, l=0.15)    # real SKY130 BSIM4 device (um, tt corner)
```

All four drop into circulax netlists as ordinary components.

**House conventions**

* Optical nodes carry the **coherent field** (complex `E`, power = `|E|²`).
* Lasers are **CW only** — parameterised by wavelength and power, emitting a
  constant field. All modulation happens in modulators (`cx.mzm()`, or ideal
  modulators like the `PulseModulator` in example 01); a laser is never
  modulated directly.

## Architecture

There is **one simulator: circulax**. Verilog-A models and PDK transistors
are compiled to OSDI, lowered to JAX by [`photonflux/cx.py`](photonflux/cx.py),
and everything user-facing — the examples, the web app, the tests — solves
through it. Photonflux uses `libngspice` to resolve BSIM4 model cards for
SKY130, GF180MCU and FreePDK45.

```mermaid
flowchart TD
  VA["models/*.va<br/>photonic device physics"] --> IR["bin/openvaf-ir<br/>Verilog-A → OSDI"]
  BSIM["BSIM4 / BSIM-CMG / PSP + PDK cards<br/>transistor physics"] --> IR
  NG["libngspice<br/>PDK card extraction only"] -. cards .-> CX
  IR --> CX["photonflux/cx.py — the core tool<br/>circulax bridge (JAX)<br/>cx.va · cx.sky130_fet · cx.cw_laser · cx.mzm<br/>Newton DC · Diffrax transient · AC · jax.grad"]
  CX --> EX["examples/<br/>standalone benches → out/*.png"]
  CX --> WEB["webapp/<br/>schematic editor + solver"]
  CX --> TST["tests/<br/>steady-state physics pins"]
  WEB --> DOC["Desktop app → local solver"]
```

## Quick start

```bash
# one-time environment (Python 3.12, native on Apple Silicon)
python3.12 -m venv .venv-circulax
# photonflux with circulax, bosdi and PyAMI; the `eye` extra is stateye, which
# scores TDECQ for testbench flows and the Eye tab (built from source, so it
# needs a C compiler)
.venv-circulax/bin/pip install -e '.[eye]'

# BoTorch (torch + GPyTorch) for the flow Optimize step's Bayesian method.
# On Linux install torch from the CPU index first, or pip pulls ~2.5 GB of CUDA:
#   .venv-circulax/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv-circulax/bin/pip install -e '.[bo]'

# SKY130 PDK (used for FET model-card extraction)
.venv-circulax/bin/pip install volare
.venv-circulax/bin/python -m volare enable --pdk sky130 <commit>   # -> ~/.volare/sky130A

# openvaf-ir — required for every circuit: bosdi lowers each Verilog-A model
# with it and the SKY130 FET path compiles BSIM4 with it. It is the cdaunt
# OpenVAF fork, which has no wheel. Build + install it as bin/openvaf-ir in one step:
scripts/build-openvaf.sh                             # needs Rust + LLVM 18-21

# verify the toolchain is complete before running anything
.venv-circulax/bin/python -m photonflux doctor       # openvaf-ir, PDK, libngspice, IBIS-AMI
.venv-circulax/bin/python -m photonflux ami build    # IBIS-AMI models (C compiler; Boost optional)

# run a standalone example, or the tests
.venv-circulax/bin/python examples/link_sky130.py    # -> out/link_sky130.png
.venv-circulax/bin/python -m pytest tests/           # circulax model-physics pins

# or build circuits in the browser (drag-drop schematic editor + plotting)
.venv-circulax/bin/python webapp/server.py           # -> http://localhost:8642
```

> **Every Verilog-A model needs `bin/openvaf-ir`.** bosdi lowers each `cx.va`
> model with it, and `cx.sky130_fet` compiles BSIM4 with it, so circuits fail
> with `FileNotFoundError: bin/openvaf-ir not found` until you run
> `scripts/build-openvaf.sh`. A checkout built before the switch to the cdaunt
> fork must rerun it: `python -m photonflux doctor` flags the old build. It is gitignored because it is a native,
> arch-specific binary the container rebuilds for Linux.

## Optional transistor PDKs

Install one kit by name or use `all` to run the [NMOS DC sweep](examples/pdk_sweep.py)
across all four kits. These devices work independently of the SKY130 installation.

```bash
.venv-circulax/bin/python -m photonflux pdk install gf180
.venv-circulax/bin/python -m photonflux pdk install all
.venv-circulax/bin/python -m photonflux pdk list
.venv-circulax/bin/python examples/pdk_sweep.py
```

The installer checks downloads against [pinned SHA-256 hashes](photonflux/pdk_sources.json)
and reuses matching files under `~/.photonflux/pdks`. Set `PHOTONFLUX_PDKS` in
both the installer and simulator environment to use a different directory.

| Kit | Model | Example circulax component |
| --- | --- | --- |
| GF180MCU | BSIM4 | `pdks.fet("gf180", "nfet_03v3", w=10, l=0.28)` |
| FreePDK45 (predictive) | BSIM4 | `pdks.fet("freepdk45", "nmos_vtg", w=1, l=0.05)` |
| IHP SG13G2 | PSP 103 | `pdks.fet("sg13g2", "sg13_lv_nmos", w=1, l=0.13, ng=1)` |
| ASAP7 (predictive) | BSIM-CMG 107 | `pdks.fet("asap7", "nmos_rvt", nfin=3)` |

Use `from photonflux import pdks`. Each component has ports `d, g, s, b`.
Widths and lengths are in µm. SG13G2 splits the total width across `ng`
fingers. ASAP7 uses a fin count and a fixed 20 nm instance length for the
reference sweep, overriding the card’s 21 nm default. The default corner is `tt`. Inspect
`pdks.PDKS["asap7"].devices` and `pdks.corners("asap7")` for device names,
default geometries and available corners.

## Browser app — `webapp/` ([webapp/README.md](webapp/README.md))

A single-file stdlib server + static frontend: drag photonic and electrical
components onto a schematic canvas, wire them (**amber = optical field, blue =
electrical**), edit parameters, attach probes, and simulate — solved by circulax
in-process and plotted live (optical probes as `|E|²` power, electrical as
volts).

- **Seven analyses:** Transient, Long pattern (1M symbols), DC operating point,
  AC (S-parameters), Noise (small-signal), Pulse / COM, and Optimize.
- **Testbench flows:** chain analyses into one pre-configured run — find a
  resonance, run a PAM4 eye at a detuning, optimize under constraints, then
  evaluate the best design over a full PRBS period against a spec (relOMA,
  OMA, IL, ER, TDECQ/TDEC, RLM via stateye). Steps share variables, the canvas
  is never edited until you Apply, and `python -m photonflux flow tb.json`
  runs a saved flow headless (exit 1 on a failed check).
- **Optimization of hundreds of parameters:** the gradient method goes back
  through the circuit's transient and the eye's figures of merit, so all
  derivatives together cost about one more run. Example 66 raises the worst lane
  of an 800G-DR8 transmitter over 104 parameters in 57 runs
  ([Optimizing by gradient](docs/gradients.md)).
- **A version without a server:** `python webapp/browser/build.py site` writes static
  files that simulate, edited circuits too, in the visitor's browser
  ([The browser version](docs/browser.md)).
- **Layouts:** the photonic part of a schematic as a gdsfactory layout, read back with
  its waveguide lengths, couplings, pads and wires, edited or not, and put into the
  schematic to simulate again ([From schematic to layout and back](docs/layout.md)).
- **Sweeps on any analysis** — turn on **Sweep** in the Simulate view: sweep one or two parameters over any plot-producing analysis and
  overlay the runs (shaded by step, or a distinct hue per run). The legacy fast
  DC-sweep and AC parameter-sweep paths are absorbed into it.
- **Optical spectra (OSA):** flag an optical probe and get a full
  Blackman–Harris FFT of its field beside the time-domain trace, on a shared
  wavelength axis; results export to CSV (time-domain **and** spectra).
- **IBIS-AMI Tx / Rx blocks:** drop vendor-style SerDes models (or
  photonflux's open-source `pf_tx` / `pf_rx`) around any channel,
  electrical or optical; the Link tab reports counted BER from the model's
  own recovered clock, the statistical eye, bathtubs and the adaptation
  trace (examples 50–54, [IBIS-AMI](#ibis-ami-serdes-models--examplesibis_ami)).
- **[Learn and Library](webapp/README.md#learn-library-and-writing-lessons)** provide
  interactive lessons, a lesson editor, and searchable reference testbenches.
  Open **Learn → Guided experiments** to drive a ring at 53 GBd with SKY130,
  design a PAM4 ring transmitter, reopen a PAM4 electrical eye with equalization,
  go beyond the DFE with sequence detection (MLSD), or keep a ring locked to its laser. Eight longer
  labs cover traveling-wave modulators, floating taps, clock recovery, multipath interference,
  coherent carrier recovery, dispersion in long fiber, Vernier lasers, and line
  codes with scrambling. Two labs cover forward error correction, from majority voting to
  selecting a code for a link. Another follows data from one
  GPU's memory to another's, through DMA, packets, PCS, FEC, PMA and PMD. [Compare runs, inspect
  the schematic and study yield](webapp/README.md#experiments).
- **Example circuits**, grouped: photonic links, lasers/modulators (SOA
  Fabry-Perot laser, Vernier tunable ring laser, TPA/FCA-limited high-Q ring,
  χ(3) four-wave mixing in a waveguide and resonantly enhanced inside a Kerr
  ring — all from the nonlinear VA models), SKY130 device studies, channels +
  equalization, passive photonics, WDM crosstalk, and analog/digital CMOS.

## IBIS-AMI SerDes models — `examples/ibis_ami/`

Photonflux runs **IBIS-AMI** transmitter and receiver models (the shared
libraries SerDes vendors ship), parsed by
[PyAMI](https://github.com/capn-freako/PyAMI), on its channels, including
circulax-simulated optics. Both IBIS flows are supported: statistical
(`AMI_Init`: BER contours, bathtubs, eye height/width at a target BER,
crosstalk, jitter) and time-domain (`AMI_GetWave`: the model's own CDR,
counted BER, every adapted tap vs time). For nonlinear optical links, a
data-aided linear fit plus a distortion term keeps the statistical flow
honest.

```python
from photonflux import ibisami, serdes

tx, rx = ibisami.load("pf_tx"), ibisami.load("pf_rx")   # or any vendor model
ch = serdes.backplane(0.7, ts=1/32e9/32, ui=1/32e9)
stat = serdes.statistical_link(tx, ch, rx, 1/32e9)      # stat.eye: contours, bathtubs
td = serdes.time_domain_link(tx, ch, rx, 1/32e9)        # td.counted, td.adaptation(...)
```

`python -m photonflux ami build | list | info` builds and lists the models:
photonflux's own BSD-3 `pf_tx` / `pf_rx` (FFE; CTLE, AGC, FFE, DFE,
bang-bang / Mueller-Muller CDR, NRZ / PAM4, cold-start LMS adaptation), the
public ibisami and SiSoft
reference models, and any vendor kit dropped into `examples/ibis_ami/vendor/`.
Linux-only (even 32-bit) vendor binaries run in a Docker container.

It also works the other way round: `python -m photonflux ami export link.json`
(or **Export as IBIS-AMI model…** in the app) writes a schematic, optics
included, as an IBIS-AMI receiver, transmitter or redriver for other
signal-integrity tools. The model simulates the circuit's own nonlinear
equations in dependency-free C, with libraries for Linux, Windows and macOS,
and is [checked against the app's transient](docs/ibis-ami.md#exporting-a-circuit-as-a-model). The
[examples README](examples/ibis_ami/README.md) catalogs the freely available
models and the six example studies; [docs/ibis-ami.md](docs/ibis-ami.md) has
the design notes.

## Desktop releases

[Desktop](.github/workflows/desktop.yml) builds and tests the Mac app on every
pull request that touches it. Releases are automatic: to ship one, bump the
version in `pyproject.toml` and `photonflux/__init__.py` in your PR. When it
merges, CI publishes `v<version>` once the packaged app passes its photonics,
SKY130 and IBIS-AMI simulations. Merges that keep the version publish nothing. See [desktop/README.md](desktop/README.md).

## Standalone examples — `examples/` ([examples/README.md](examples/README.md))

Each script's module docstring is the full write-up; the last seven also appear
as named examples 36–42 in the web app. One-line index:

| script | what it shows | output |
|---|---|---|
| `photodiode_tia.py` | CW laser → modulator → fibre → PD → TIA, with `jax.grad` through the DC solve | `out/photodiode_tia.png` |
| `link_cmos.py` | full CW + MZM link, transistor driver + CMOS-inverter TIA (no PDK) | `out/link_cmos.png` |
| `link_sky130.py` | the same link with **real SKY130 BSIM4 FETs** | `out/link_sky130.png` |
| `ring_mod_sky130.py` | Verilog-A microring modulator driven by a SKY130 inverter; DC tuning + optical eye | `out/ring_mod.png` |
| `mrm_pam4_tdecq.py` | **53.125 GBd PAM4 microring transmitter scored by TDECQ**: a Gray-coded PRBS-13Q drive steps `ring_mod.va` through four levels into a matched optical termination (`cx.terminator`); stateye (DerekK44's fork) scores TDECQ through the BT4 reference receiver, unequalized and through the lane rate's reference equalizer (`photonflux/ref_equalizer.py`, C_eq into TDECQ: 802.3cd 5-tap FFE at 53.125 GBd, 802.3dj 15-tap FFE + 1 DFE tap with `--baud 106.25e9`), S = 0. `--rlm` pre-distorts the levels for the ring's Lorentzian. Browser twin: example 46 (Eye tab -> stateye Measure, simulated and equalized eyes side by side). Needs `.[eye]` | `out/mrm_pam4_tdecq.png` |
| `mrm_tdec_sky130.py` | **53.125 GBd NRZ transmitter co-optimization for OMA − TDEC**, measured by [stateye](https://github.com/DerekK44/stateye) (design notes: `docs/stateye-integration-plan.md`): bus gap × laser lock point × SKY130 inverter (W_p, W_n, L), full-period PRBS-13 through a Bessel–Thomson reference receiver. Needs `pip install -e '.[eye]'` | `out/mrm_tdec_*.png` |
| `soa_fp_laser.py` | Fabry-Perot laser from an SOA between two mirrors — lasing emerges from the loop | `out/soa_fp_laser.png` |
| `soa_vernier_laser.py` | Vernier laser seeded by ASE noise, with a live one-FSR mode hop | `out/soa_vernier_laser.png` |
| `edfa_wdm.py` | **EDFA gain dynamics** (`models/optical_field/edfa.va`): drop 7 of 8 WDM channels and the surviving channel surges as the shared ms-lifetime erbium reservoir refills — settled gains, surge, and the recovery time constant (∝ `tau_c`) pinned to the analytic reservoir; a C-band gain-tilt spectrum + ASE/NF floor alongside | `out/edfa_wdm.png` |
| `raman_sbs.py` | **Raman + Brillouin scattering** (`models/optical_field/raman_amp.va`, `sbs_fiber.va`): the two-channel SRS power-transfer slope, the counter-pumped Raman-amp on/off gain vs pump, pump depletion, and the SBS threshold clamp with backward-Stokes growth — every scaling pinned to closed form | `out/raman_sbs.png` |
| `ring_tpa_q.py` | TPA + free-carrier absorption capping a high-Q ring | `out/ring_tpa_q.png` |
| `wg_fwm.py` | χ(3) four-wave mixing in a waveguide, pinned to every textbook scaling | `out/wg_fwm.png` |
| `ring_fwm.py` | four-wave mixing **inside** a Kerr ring resonator | `out/ring_fwm.png` |
| `ring_selfheat.py` | **thermo-optic bistability** of a self-heating microring (`models/optical_field/ring_selfheat.va`) — absorbed circulating power heats a high-Q ring and red-shifts its resonance (dn/dT>0); one transient ramps the laser wavelength up then down and the through-port traces a **hysteresis loop** (thermal-locking triangle to the red, sharp cold dip to the blue), pinned to the analytic three-root self-consistency | `out/ring_selfheat.png` |
| `eo_comb.py` | **electro-optic frequency comb** from a microring modulator built out of **sub-components** (directional coupler + EO phase shifter + cavity-mode loop, asserted identical to `models/optical_field/ring_mod.va`) — a strong RF tone sweeps the resonance across a slope-parked laser to grow a comb spaced by `f_RF`, pinned to an independent CMT integration; the comb is cavity-shaped and its bandwidth saturates at the photon-lifetime limit (browser twin: example 42) | `out/eo_comb.png` |

## How the SKY130 flow works

`cx.sky130_fet(device, w=..., l=..., corner="tt")`:

1. **Card extraction** — ngspice itself resolves the volare model library
   (`.lib` corner stitching, `{...}` card expressions, W/L bin selection); the
   fully-resolved BSIM4 card is read back with `showmod`. No hand-parsing of PDK
   files.
2. **Compilation** — the BSIM4.8 Verilog-A (cogenda VA-BSIM48 port, vendored in
   `vendor/BSIM4/`) is compiled to an OSDI binary by `bin/openvaf-ir`.
3. **Evaluation** — the OSDI binary runs natively inside circulax's
   Newton/transient loop (bosdi's OSDI↔JAX shim), with the card baked in and
   not-given parameters resolved by the VA's own `$param_given` ladder.

**Process corners.** `corner` is any of the PDK's five FET corners — `tt`,
`ss`, `ff`, `sf`, `fs` — and each is its own
card and OSDI descriptor. `photonflux.corners.aggregate` folds a per-corner
objective into a worst-case (or mean) score. In the browser, the top-bar
**Corner** menu sets it for every FET; `all` overlays the analysis at all five
corners, and Optimize then scores the worst corner. `mrm_tdec_sky130.py
--corners all [--relock]` runs the MRM co-optimization for worst-case
OMA − TDEC. `tests/test_corners.py` pins the drive ordering (ss < tt < ff).
Mind SKY130's skewed names, which read PMOS-first: `sf` is a *fast* NMOS
with a *slow* PMOS, `fs` the reverse.

Behaviour (pinned by `tests/test_cx.py`): the nfet is off at gmin, has a
monotone `Id(Vgs)` transfer, and a physical on-current at 1.8 V; the CMOS
inverter rails to both supplies and trips near mid-supply. (The card carries
`version=4.5` / BSIM4v5, so against true sky130 there is a documented 3–10 %
version-skew band versus the BSIM4.8 Verilog-A.)

`cx.va(name)` compiles any `models/*.va` through bosdi's Verilog-A → JAX
lowering into a fully differentiable component (DC exact to 1e-9, `jax.grad`
matches analytic sensitivities). Coherent VA models carry complex fields as
Ereal/Eimag node pairs; `cx.field_to_ri()` / `cx.ri_to_field()` adapt them to
circulax's single complex-field nodes. Everything is content-hash cached under
`models/__jax__/` (cards as JSON, emitted Python, OSDI binaries).

## Repo layout

```
photonflux/       Python package — the circulax bridge (the only simulator)
  cx.py           cx.va / cx.sky130_fet / cx.cw_laser / cx.mzm (+ emitted-code repairs)
  toolchain.py    openvaf-ir / VA-include / SKY130-PDK discovery + `doctor`
  _ngspice.py     ctypes binding to libngspice for BSIM4 card extraction
  pdks.py         optional PDK installer and transistor components
  signals.py      PRBS bit patterns (engine-agnostic stimulus)
  ibisami.py      IBIS-AMI models: PyAMI parsing, in-process / container execution
  ami_build.py    builds the IBIS-AMI models for this machine
  serdes.py       link engine: statistical eye, BER, bathtubs, GetWave flow
  engine/         the circuit solver as portable C, with device code generated
                  from the JAX models
  ami_export.py   writes a circuit out as an IBIS-AMI model
  adjoint.py, tape.py, smooth.py   derivatives of a transient, of numpy code
                  and of the eye's figures of merit
  layout/         schematic to photonic layout and back (gdsfactory, KLayout)
  cli.py          `python -m photonflux doctor` / `flow <testbench.json>` / `ami ...`
webapp/           browser schematic editor + stdlib simulation server
  server.py       serves the static UI and POST /api/run (single origin)
  static/         index.html + app.js + symbols.js + style.css (uPlot plotting)
  examples/       example circuits (JSON)
  catalog.py, simulate.py, warmup.py, ...
models/           Verilog-A model library (single source of truth)
  __jax__/        content-hash cache of lowered JAX + OSDI artifacts (regenerated)
  ibis_ami/       photonflux's IBIS-AMI models (pf_tx, pf_rx, C99) + ami_host
vendor/BSIM4/     cogenda BSIM4.8 Verilog-A (SKY130 device physics)
examples/         standalone circulax benches (see table above) + shared helpers
  ibis_ami/       IBIS-AMI studies + the public third-party kits (public/)
tests/            circulax model-physics pins (steady state); transient studies
                  live in examples/
include/          Verilog-A headers (discipline.h, constants.h)
bin/openvaf-ir    Verilog-A → OSDI compiler (arm64; rebuilt for Linux in the image)
Dockerfile        local Linux container build
desktop/               desktop launchers and release build
```

## Toolchain

Native arm64 for local dev; the container rebuilds the native pieces for Linux.

| component | role | source |
|---|---|---|
| `bin/openvaf-ir` | Verilog-A front end for bosdi (`--dump-json`) and Verilog-A → OSDI (BSIM4-correct) | [cdaunt/OpenVAF](https://github.com/cdaunt/OpenVAF) @ `89a1f79` |
| `libngspice` | SKY130, GF180MCU and FreePDK45 card extraction | Homebrew (apt in the container) |
| SKY130 PDK | CMOS transistors | volare (`~/.volare/sky130A`) |
| `.venv-circulax` | circulax 0.2.7 + bosdi 0.1.11 + JAX (pins in `pyproject.toml`) | pip |

### Rebuilding openvaf-ir

`scripts/build-openvaf.sh` does all of the below — fetch the pinned fork commit,
locate LLVM 18-21, build, and install `bin/openvaf-ir` (idempotent; `--force`
to rebuild). It needs Rust (https://rustup.rs) and LLVM 18-21
(`brew install llvm@20`). The manual recipe, if you want to run it by hand
(one macOS patch: skip the Windows-only UCRT import-lib step in
`openvaf/target/build.rs` by forcing `check = true`):

```bash
brew install llvm@20 ngspice libngspice

git clone https://github.com/cdaunt/OpenVAF && cd OpenVAF
git checkout 89a1f798c0768f30743ef7e9bf6cca6eebd24307
sed -i '' 's/let check = .*;/let check = true;/' openvaf/target/build.rs
LLVM_SYS_201_PREFIX=/opt/homebrew/opt/llvm@20 \
cargo build --release -p openvaf-driver --bin openvaf-r \
  --no-default-features --features llvm20
# install the produced binary as bin/openvaf-ir
```

(On macOS the fork links the `.osdi` dylibs through clang, which supplies the
SDK and `-lSystem`. The Linux binary for the container comes from
[`docker/openvaf-ir.Dockerfile`](docker/openvaf-ir.Dockerfile).)

## Writing a new photonic model

1. Create `models/<name>.va` — the module name is the component type name.
2. Choose the port convention: the **coherent-field** convention (complex `E`
   as Ereal/Eimag node pairs) for optical circuits, or the **power-domain**
   convention (a node voltage = optical power in W) for the simple lumped
   models (`laser_dml`, `photodiode`, `mzm`) — see `models/README.md`.
3. `cx.va("<name>")` from Python — compilation and caching are automatic.
4. Pin its steady-state physics with a test in `tests/` (see
   `tests/circuit_helpers.py`); put any transient study in `examples/`.

## Known circulax/bosdi gotchas

Documented in the `photonflux/cx.py` docstrings and pinned by tests; the short
list: bosdi's `va_component` does not take the delay-history argument circulax
passes since 0.2.4 (cx drops it; [gdsfactory/bosdi#34](https://github.com/gdsfactory/bosdi/pull/34)),
its VA front end reads `localparam`s and scale-suffixed defaults (`50p`) as 0 (cx
parses them itself), ngspice `showmod` reports `tnom` in Kelvin (cx converts), and with OSDI
devices in a complex-valued system use the fixed-step
`BDF2VectorizedTransientSolver` (circulax 0.2.1's adaptive retry path reports a
spurious divergence even though every individual step converges). Upstream
issues were filed on github.com/gdsfactory/bosdi (#5–#8).
