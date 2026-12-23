"""Build the web app as a static site that simulates in the visitor's browser.

    python webapp/browser/build.py site          # then: python -m http.server -d site

Needs ``pip install -e '.[eye]'``, ``bin/openvaf-ir`` (scripts/build-openvaf.sh)
and the ziglang package. Downloads Pyodide with NumPy and SciPy (24 MB, checked
against the hashes below) once, into ``build/pyodide``.

The site has the app's own files and:

* ``app.zip``: photonflux and webapp as they are, circulax's component files,
  stateye, and the Verilog-A models as the Python that bosdi makes of them;
* ``core.wasm``: the circuit engine;
* ``pyodide/``: Python, NumPy and SciPy for WebAssembly;
* ``api/``: the app's answers to requests that never change.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PYODIDE = "314.0.8"
# file: (URL, hash as npm and wheels give it)
DOWNLOADS = {
    f"pyodide-{PYODIDE}.tgz": (
        f"https://registry.npmjs.org/pyodide/-/pyodide-{PYODIDE}.tgz",
        "sha512-74Wq1kXOC+CCEzAfxuRAO701nAcCMLjf8NrwvWpu8S41dVMXwXmLQ05dYB+F4e46AdnGo0oq7YHSVUpHsoarLQ=="),
    "numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl": (
        f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/",
        "sha256-a292c1f5d7d8a2208cd5e94fc467604c131cabcd2fc14fed6eefde121e7fabdf"),
    "scipy-1.18.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl": (
        f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/",
        "sha256-17ee329a957863516d1bb6a6aaa0c60576fac027e9cd3d43de27f58b5b599b50"),
}
PYODIDE_FILES = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip",
                 "pyodide-lock.json")
SCRIPTS = ("page.js", "worker.js", "runtime.js", "engine.js")
# as the server sends it
CSP = "script-src 'self' 'unsafe-eval'; object-src 'none'; base-uri 'none'"
DESKTOP = "Desktop app only (transistors, IBIS-AMI)"
NEEDS_DESKTOP = re.compile(r'"type":\s*"(sky130_[np]fet|pdk_|ami_)')


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in DOWNLOADS.items():
        path = folder / name
        if not path.exists():
            print(f"downloading {name}")
            with urllib.request.urlopen(url + name if url.endswith("/") else url) as r:
                data = r.read()
            kind, _, value = expected.partition("-")
            found = hashlib.new(kind, data)
            if value not in (found.hexdigest(), base64.b64encode(found.digest()).decode()):
                sys.exit(f"{url}: not the file this was written for ({kind} differs)")
            path.write_bytes(data)


def copy_pyodide(downloads: Path, out: Path) -> None:
    out.mkdir()
    with tarfile.open(downloads / f"pyodide-{PYODIDE}.tgz") as tar:
        for name in PYODIDE_FILES:
            (out / name).write_bytes(tar.extractfile(f"package/{name}").read())
    for name in DOWNLOADS:
        if name.endswith(".whl"):
            shutil.copy(downloads / name, out)


def copy_page(out: Path) -> None:
    shutil.copytree(REPO / "webapp" / "static", out)
    for name in SCRIPTS:
        shutil.copy(HERE / name, out)
    page = (out / "index.html").read_text()
    # a site may live in a folder of its host
    page = re.sub(r'(src|href)="/(?!/)', r'\1="./', page)
    page = page.replace("<head>", f"""<head>
<meta http-equiv="Content-Security-Policy" content="{CSP}">""", 1)
    page = page.replace('<script src="./theme.js">',
                        '<script src="./page.js"></script>\n<script src="./theme.js">', 1)
    assert "page.js" in page, "index.html does not load theme.js as it did"
    (out / "index.html").write_text(page)
    (out / ".nojekyll").touch()


def write_answers(out: Path) -> None:
    """The replies of the app that page.js serves from files."""
    import host
    from catalog import CATALOG

    def save(name: str, path: str) -> None:
        status, text = host.answer("GET", path, "")
        if status == 200:
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            (out / name).write_text(text)

    save("components.json", "/api/components")
    save("examples.json", "/api/examples")
    save("manifest.json", "/api/manifest")
    manifest = json.loads((out / "manifest.json").read_text())
    for name in ("jax", "diffrax", "pyibis-ami"):        # not in the browser
        manifest["packages"].pop(name, None)
    manifest["packages"]["pyodide"] = PYODIDE
    (out / "manifest.json").write_text(json.dumps(manifest))
    for key in CATALOG:
        name = urllib.parse.quote(key, safe="")
        save(f"veriloga/{name}.json", f"/api/veriloga?type={name}")
    examples = json.loads((out / "examples.json").read_text())
    for e in examples:
        save(f"examples/{e['id']}.json", f"/api/examples/{e['id']}")
        if NEEDS_DESKTOP.search((out / f"examples/{e['id']}.json").read_text()):
            e["group"] = DESKTOP
    examples.sort(key=lambda e: e["group"] == DESKTOP)
    (out / "examples.json").write_text(json.dumps(examples))


def write_app(out: Path, lowered: Path) -> None:
    """The Python that runs in the browser."""
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "photonflux", "webapp", "models"], cwd=REPO, text=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        def add(path: Path, name: str) -> None:
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))      # the same every build
            z.writestr(info, path.read_bytes(), zipfile.ZIP_DEFLATED)

        for name in sorted(tracked.strip("\0").split("\0")):
            if name.endswith((".py", ".va")) or name == "photonflux/pdk_sources.json":
                add(REPO / name, name)
        for path in sorted(lowered.iterdir()):
            add(path, f"data/__jax__/{path.name}")
        for package, only in (("circulax", ("components/electronic.py", "components/photonic.py")),
                              ("stateye", None)):
            folder = Path(importlib.util.find_spec(package).origin).parent
            into = f"packages/{package}" + ("_components" if only else "")
            for path in sorted(folder.rglob("*.py")):
                part = path.relative_to(folder).as_posix()
                if only is None or part in only:
                    add(path, f"{into}/{path.name if only else part}")
            for path in metadata.distribution(package).files:
                if re.search(r"dist-info/.*licen[sc]e", str(path), re.I):
                    add(Path(path.locate()), f"{into}/{path.name}")


def build(out: Path, downloads: Path) -> None:
    from photonflux import cx
    from photonflux.engine.wasm import build_core

    if out.exists():
        if not (out / "core.wasm").exists() and any(out.iterdir()):
            sys.exit(f"{out} exists and is not a site this built")
        shutil.rmtree(out)
    download(downloads)
    copy_page(out)
    copy_pyodide(downloads, out / "pyodide")
    write_answers(out / "api")
    import catalog
    catalog.build_models()
    with tempfile.TemporaryDirectory() as tmp:
        cx.write_lowered(Path(tmp))
        write_app(out / "app.zip", Path(tmp))
    build_core(out / "core.wasm", [sys.executable, "-m", "ziglang"])
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{out}: {size / 1e6:.0f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--downloads", type=Path, default=REPO / "build" / "pyodide")
    args = ap.parse_args()
    # never the developer's own models and uploads
    with tempfile.TemporaryDirectory() as data:
        os.environ["PHOTONFLUX_DATA_DIR"] = data
        sys.path[:0] = [str(HERE), str(HERE.parent), str(REPO)]
        import server
        server._load_engine()
        build(args.out.resolve(), args.downloads.resolve())
