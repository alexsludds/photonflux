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
    f"pyodide-{PYODIDE}-LICENSE.txt": (
        f"https://raw.githubusercontent.com/pyodide/pyodide/{PYODIDE}/LICENSE",
        "sha256-1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5"),
    "scipy-1.18.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl": (
        f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/",
        "sha256-17ee329a957863516d1bb6a6aaa0c60576fac027e9cd3d43de27f58b5b599b50"),
}
PYODIDE_FILES = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip",
                 "pyodide-lock.json")
SCRIPTS = ("page.js", "worker.js", "runtime.js", "engine.js")
MARK = ".photonflux-site"       # in a folder this wrote, finished or not
LICENSES = """This site is Photonflux (https://github.com/alexsludds/photonflux) and contains:

Pyodide {pyodide}, Mozilla Public License 2.0 (Pyodide.txt). Its source is at
  https://github.com/pyodide/pyodide/tree/{pyodide}
Python and its standard library, PSF License (Python.txt)
NumPy and SciPy, BSD licenses: in their .whl files in pyodide/, which are ZIP archives
circulax and stateye: in app.zip, packages/
uPlot, Copyright (c) 2022 Leon Sorokin, and KaTeX, Copyright (c) 2013-2020 Khan Academy
and other contributors: MIT License, below
The fonts: SIL Open Font License 1.1, next to them in vendor/fonts/

The MIT License (MIT)

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
"""
# as the server sends it
CSP = "script-src 'self' 'unsafe-eval'; object-src 'none'; base-uri 'none'"
REPO_URL = "https://github.com/alexsludds/photonflux"
NOTICE = f"""    <p id="browser-note" class="note"><b>Browser version.</b> No SKY130 or other foundry
      transistors, IBIS-AMI models, Bayesian optimization or Verilog-A uploads.
      <a href="{REPO_URL}/releases/latest" target="_blank" rel="noopener">Get the desktop app</a> for those, or see
      <a href="{REPO_URL}/blob/main/docs/browser.md#what-it-does-not-do" target="_blank" rel="noopener">everything it leaves out</a>.</p>"""
DESKTOP = "Desktop app only (transistors, IBIS-AMI)"
NEEDS_DESKTOP = re.compile(r'"type":\s*"(sky130_[np]fet|pdk_|ami_)')


def _fetch(url: str) -> bytes:
    for last in (False, False, True):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError as exc:
            if last:
                sys.exit(f"cannot download {url}: {exc}")
            print(f"  {exc}; trying again", flush=True)
    raise AssertionError


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in DOWNLOADS.items():
        path = folder / name
        if not path.exists():
            print(f"downloading {name}", flush=True)
            data = _fetch(url + name if url.endswith("/") else url)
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
    licenses = out.parent / "licenses"
    licenses.mkdir()
    (licenses / "README.txt").write_text(LICENSES.format(pyodide=PYODIDE))
    shutil.copy(downloads / f"pyodide-{PYODIDE}-LICENSE.txt", licenses / "Pyodide.txt")
    shutil.copy(Path(os.__file__).with_name("LICENSE.txt"), licenses / "Python.txt")


def tracked(*folders: str) -> list[str]:
    """The files of these folders that git knows: nothing private gets into a site."""
    names = subprocess.check_output(["git", "ls-files", "-z", *folders], cwd=REPO, text=True)
    return sorted(n for n in names.strip("\0").split("\0") if (REPO / n).exists())


def copy_page(out: Path) -> None:
    for name in tracked("webapp/static"):
        to = out / Path(name).relative_to("webapp/static")
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / name, to)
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
    page, notices = re.subn(r'(<aside id="sidepanel">.*?)(\n  </aside>)', rf"\1\n{NOTICE}\2",
                            page, count=1, flags=re.S)
    assert notices, "index.html has no side panel to put the notice in"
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
    public = {Path(n).stem for n in tracked("webapp/examples")}
    examples = [e for e in json.loads((out / "examples.json").read_text()) if e["id"] in public]
    for e in examples:
        save(f"examples/{e['id']}.json", f"/api/examples/{e['id']}")
        if NEEDS_DESKTOP.search((out / f"examples/{e['id']}.json").read_text()):
            e["group"] = DESKTOP
    examples.sort(key=lambda e: e["group"] == DESKTOP)
    (out / "examples.json").write_text(json.dumps(examples))


def write_app(out: Path, lowered: Path) -> None:
    """The Python that runs in the browser."""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        def add(path: Path, name: str) -> None:
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))      # the same every build
            z.writestr(info, path.read_bytes(), zipfile.ZIP_DEFLATED)

        for name in tracked("photonflux", "webapp", "models"):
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
        if not (out / MARK).exists() and any(out.iterdir()):
            sys.exit(f"{out} exists and is not a site this built")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / MARK).touch()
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
        import amilink
        # (nor the names of IBIS-AMI models they have)
        amilink.model_names = lambda kind: [f"pf_{kind}"]
        import server
        server._load_engine()
        build(args.out.resolve(), args.downloads.resolve())
