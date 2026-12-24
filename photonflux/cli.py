"""Command-line entry point: `python -m photonflux <cmd>` or `photonflux <cmd>`.

  doctor      check every toolchain prerequisite (openvaf-ir, VA includes,
              libngspice for PDK card extraction, SKY130 PDK)
  pdk         list or install optional transistor model files
  flow        run a testbench's flow (doc["flow"]) headless and report its
              checks; exits 1 when a check fails or a step errors, so saved
              testbenches double as regression tests
  ami         IBIS-AMI models: `build` the photonflux / public models for
              this machine, `list` every model and where it can run, `info`
              one model's parameters, `host-image` a Linux container host,
              `export` a schematic as a model
  layout      `draw` a testbench's photonic devices with gdsfactory, `read` a
              layout back: lengths, parasitics and what is joined to what
"""
from __future__ import annotations

import argparse
import sys


def cmd_doctor(_args) -> int:
    from .toolchain import doctor, doctor_report

    print(doctor_report())
    return 0 if all(c.ok for c in doctor() if not c.optional) else 1


def cmd_pdk(args) -> int:
    from . import pdks

    if args.pdk_cmd == "list":
        for name, kit in pdks.PDKS.items():
            status = "installed" if pdks.installed(name) else "not installed"
            print(f"{name:<12} {kit.title:<12} {status:<15} {pdks.pdk_dir(name)}")
        return 0
    names = pdks.PDKS if args.name == "all" else [args.name]
    for name in names:
        try:
            path = pdks.install(name)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Cannot install {name}: {exc}", file=sys.stderr)
            return 1
        print(f"Installed {name} in {path}")
    return 0


def _finite(obj):
    """JSON-safe copy: NaN / inf -> None (bare NaN is not valid JSON)."""
    import math

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def _fmt(v) -> str:
    return "—" if v is None else f"{v:.6g}"


def _webapp(command: str) -> bool:
    """Make the web app's modules importable; they read schematics."""
    from pathlib import Path

    webapp = Path(__file__).resolve().parents[1] / "webapp"
    if not (webapp / "flow.py").exists():
        print(f"photonflux {command} needs a source checkout (webapp/ next to "
              "the photonflux package)", file=sys.stderr)
        return False
    sys.path.insert(0, str(webapp))
    import jax

    jax.config.update("jax_enable_x64", True)
    return True


def cmd_flow(args) -> int:
    """Run a saved testbench's flow in-process through the webapp engine."""
    import json
    from pathlib import Path

    if not _webapp("flow"):
        return 2
    import simulate
    from progress import PROGRESS, printer

    if not args.quiet:    # live log on stderr: steps, evaluations, checks
        PROGRESS.flow_echo = printer(sys.stderr)
    doc = json.loads(Path(args.testbench).read_text())
    if not doc.get("flow"):
        print(f"{args.testbench}: no flow in this testbench", file=sys.stderr)
        return 2
    analysis = {"mode": "flow", "flow": doc["flow"]}
    if args.only:
        analysis["only"] = args.only
    res = simulate.run({"schematic": doc.get("schematic") or doc,
                        "analysis": analysis})
    if args.json:
        Path(args.json).write_text(json.dumps(_finite(res), allow_nan=False))
    if not res.get("ok"):
        print(f"flow failed: {res.get('error')}", file=sys.stderr)
        return 1
    fr = res["flow"]
    print(f"{doc.get('title') or args.testbench}: {doc['flow'].get('name', '')}")
    for i, s in enumerate(fr["steps"], 1):
        t = f"{s.get('time_s', 0):6.1f}s" if "time_s" in s else "       "
        print(f"  {i}. {s['title']:<34} {s['status']:<8} {t}"
              + (f"  {s['error']}" if s.get("error") else ""))
        for c in s.get("checks") or []:
            verdict = "pass" if c["ok"] else ("warn" if c.get("info") else "FAIL")
            print(f"       {verdict}  {c['expr']:<24} {_fmt(c.get('value'))}"
                  + ("  (optimizer constraint)" if c.get("info") else ""))
    print("  variables: " + ", ".join(f"{k}={_fmt(v)}"
                                      for k, v in fr["vars"].items()))
    print("PASS" if fr["passed"] else "FAIL")
    return 0 if fr["passed"] else 1


def _ami_export(args) -> int:
    """Write a testbench's schematic as an IBIS-AMI model."""
    import json
    from pathlib import Path

    if not _webapp("ami export"):
        return 2
    import amiexport
    import simulate

    doc = json.loads(Path(args.testbench).read_text())
    sch = simulate.with_global_ui(doc.get("schematic") or doc)
    try:
        have = amiexport.choices(sch)
    except ValueError as exc:
        print(f"Cannot export: {exc}", file=sys.stderr)
        return 1
    params = []
    for text in args.param:
        path, _, span = text.partition("=")
        inst, _, param = path.rpartition(".")
        low, _, high = span.partition(":")
        params.append({"instance": inst, "param": param, "min": low, "max": high})
    spec = {"name": args.name or Path(args.testbench).stem.lstrip("0123456789_") or "pf_link",
            "kind": args.kind, "params": params, "platforms": args.platform or None,
            "input": args.input or next(iter(have["sources"]), ""),
            "output": args.output or next(reversed(have["outputs"]), ""),
            "output_n": args.output_n}
    folder = Path(args.out or spec["name"])
    try:
        done, report = amiexport.export(sch, doc.get("analysis") or {}, spec, folder)
    except (simulate.NetlistError, ValueError, RuntimeError) as exc:
        print(f"Cannot export: {exc}\n  sources: {', '.join(have['sources'])}\n  probes: "
              f"{', '.join(have['outputs'])}", file=sys.stderr)
        return 1
    print((done.folder / "README.txt").read_text())
    print(f"written to {done.folder}")
    return 0 if done.libraries else 1


def cmd_ami(args) -> int:
    from . import ami_build, ibisami

    if args.ami_cmd == "export":
        return _ami_export(args)

    if args.ami_cmd == "build":
        steps = ami_build.build_all(force=args.force)
        return 0 if steps[0].ok else 1
    if args.ami_cmd == "list":
        docker = ibisami.docker_available()
        lib = ibisami.library()
        if not lib:
            print("no IBIS-AMI models built yet: python -m photonflux ami build")
            return 1
        w = max(len(e.name) for e in lib)
        for e in lib:
            how = ("in-process" if e.runs_here else
                   "container" + ("" if docker else " (no Docker daemon)")
                   if e.runs_in_container else "not on this machine")
            plats = ", ".join(map(str, e.platforms)) or "?"
            print(f"  {e.name:<{w}}  {e.kind}  {e.source:<10}  {plats:<24}  {how}")
        return 0
    if args.ami_cmd == "info":
        m = ibisami.load(args.name)
        print(m)
        print(f"  {m.params.description}")
        print(f"  GetWave_Exists {m.getwave_exists}, Init_Returns_Impulse "
              f"{m.init_returns_impulse}, Ignore_Bits {m.ignore_bits}")
        for r in m.params.rows():
            lim = r.get("list") or (f"[{r['min']}, {r['max']}]" if "min" in r else "")
            print(f"    {r['name']:<28} {r['value']!s:<14} {r['type']:<8} {lim!s:<22} "
                  f"{r['description'][:60]}")
        print(f"  AMI_parameters_in: {m.params.sexpr()}")
        return 0
    if args.ami_cmd == "host-image":
        plat = {"linux/amd64": ibisami.Platform("linux", "x86_64"),
                "linux/386": ibisami.Platform("linux", "x86"),
                "linux/arm64": ibisami.Platform("linux", "arm64")}[args.platform]
        print(ami_build.ensure_host_image(plat, quiet=False))
        return 0
    return 2


def cmd_layout(args) -> int:
    """Draw a testbench's photonic part, or measure a layout of it."""
    import json
    from pathlib import Path

    if not _webapp("layout"):
        return 2
    try:
        import layouts
        from photonflux.layout import LayoutError

        doc = json.loads(Path(args.testbench).read_text())
        sch = doc.get("schematic") or doc
        out = layouts.process(sch, Path(args.gds).read_bytes() if args.layout_cmd == "read" else None)
    except (ImportError, LayoutError, OSError, ValueError) as exc:
        print(f"layout {args.layout_cmd}: {exc}", file=sys.stderr)
        return 2
    if args.layout_cmd == "draw":
        path = Path(args.out or f"{Path(args.testbench).stem}.gds")
        path.write_bytes(out["gds"])
        print(f"wrote {path}")
    if args.after:
        after = {**doc, "schematic": out["schematic"]} if "schematic" in doc else out["schematic"]
        Path(args.after).write_text(json.dumps(after, indent=1))
        print(f"wrote {args.after}")
    r = out["report"]
    print(f"{r['size_um'][0]:g} x {r['size_um'][1]:g} um, {r['band']} band")
    for w in r["waveguides"]:
        drawn = f"{w['schematic_um']:.3f} um" if w["through"] else "direct"
        now = f"{w['length_um']:.3f} um" if w.get("length_um") is not None else "missing"
        print(f"  {w['from']} to {w['to']}: {now} ({drawn} in the schematic)")
    for n in r["nets"]:
        for b in n["branches"]:
            print(f"  {b['pin']}: {_fmt(b['ohm'])} Ohm, {_fmt(b['pH'])} pH, "
                  f"{_fmt(n['pad_fF'] + n['pin_fF'])} fF")
    for note in r["notes"]:
        print(f"  note: {note}")
    for p in r["problems"]:
        print(f"  PROBLEM: {p}")
    return 1 if r["problems"] else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="photonflux")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check toolchain prerequisites")
    pdk = sub.add_parser("pdk", help="optional transistor models")
    psub = pdk.add_subparsers(dest="pdk_cmd", required=True)
    psub.add_parser("list", help="show available PDKs and installation paths")
    install = psub.add_parser("install", help="download and verify model files")
    install.add_argument("name", help="PDK name from 'pdk list', or all")
    fp = sub.add_parser("flow", help="run a testbench flow and check it")
    fp.add_argument("testbench", help="testbench JSON with a flow")
    fp.add_argument("--only", metavar="STEP",
                    help="run one step (no prior variables: use for a first "
                         "step or a self-contained one)")
    fp.add_argument("--json", metavar="OUT", help="write the full result here")
    fp.add_argument("-q", "--quiet", action="store_true",
                    help="no live log on stderr while the flow runs")
    amp = sub.add_parser("ami", help="IBIS-AMI models (build / list / info / export)")
    asub = amp.add_subparsers(dest="ami_cmd", required=True)
    b = asub.add_parser("build", help="compile the IBIS-AMI models for this host")
    b.add_argument("--force", action="store_true", help="rebuild everything")
    asub.add_parser("list", help="every IBIS-AMI model found and where it runs")
    i = asub.add_parser("info", help="one model's parameters")
    i.add_argument("name", help="library name, e.g. pf_rx (see `ami list`)")
    e = asub.add_parser("export", help="write a schematic as an IBIS-AMI model")
    e.add_argument("testbench", help="testbench JSON saved by the web app")
    e.add_argument("--input", help="voltage source the tool's waveform replaces "
                   "(default: the first)")
    e.add_argument("--output", help="probe that is the model's output (default: the last)")
    e.add_argument("--output-n", help="probe to subtract, for a differential output")
    e.add_argument("--kind", choices=["rx", "tx", "redriver"], default="rx",
                   help="receiver, transmitter, or a redriver between two channels")
    e.add_argument("--name", help="model name (default: the testbench's)")
    e.add_argument("--out", metavar="DIR", help="folder to write (default: ./NAME)")
    e.add_argument("--param", action="append", default=[], metavar="INST.PARAM[=MIN:MAX]",
                   help="let the tool change this parameter; repeatable")
    e.add_argument("--platform", action="append", metavar="OS-ARCH",
                   help="build only for this one, e.g. linux-x86_64; repeatable "
                        "(default: all this machine can)")
    h = asub.add_parser("host-image", help="build the Docker host for Linux models")
    h.add_argument("platform", choices=["linux/amd64", "linux/386", "linux/arm64"])
    lay = sub.add_parser("layout", help="photonic layouts: draw one, or read one back")
    lsub = lay.add_subparsers(dest="layout_cmd", required=True)
    for name, about in (("draw", "lay out a testbench's photonic devices as GDS"),
                        ("read", "measure a layout and compare it with its testbench; "
                                 "exits 1 if they are not joined alike")):
        d = lsub.add_parser(name, help=about)
        d.add_argument("testbench", help="testbench JSON saved by the web app")
        if name == "read":
            d.add_argument("gds", help="GDS or OASIS file, edited or not")
        else:
            d.add_argument("-o", "--out", metavar="GDS", help="file to write (default: ./NAME.gds)")
        d.add_argument("--after", metavar="JSON",
                       help="write the testbench with the layout's lengths and parasitics here")
    args = ap.parse_args(argv)
    return {"doctor": cmd_doctor, "flow": cmd_flow, "ami": cmd_ami,
            "pdk": cmd_pdk, "layout": cmd_layout}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
