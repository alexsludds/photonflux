"""Package a portable, offline desktop build from the repository root."""
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile

import compiler
import pdk

WINDOWS = sys.platform == "win32"
NAME = "Photonflux-" + ("windows-x64" if WINDOWS else "macos-arm64")


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def launcher(app):
    if WINDOWS:
        csc = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        run(csc, "/target:winexe", f"/out:{app / 'Photonflux.exe'}", "desktop/Photonflux.cs")
        return app

    contents = app / "Contents"
    script = contents / "MacOS/Photonflux"
    script.parent.mkdir(parents=True)
    script.write_text('''#!/bin/sh
cd "$(dirname "$0")/../Resources" || exit 1
exec runtime/bin/python3 -I -B -X utf8 launch.py
''')
    script.chmod(0o755)
    (contents / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleName": "Photonflux", "CFBundleExecutable": "Photonflux",
        "CFBundleIdentifier": "io.github.alexsludds.photonflux", "CFBundlePackageType": "APPL",
    }))
    return contents / "Resources"


def build(work):
    app = work / ("Photonflux" if WINDOWS else "Photonflux.app")
    app.mkdir()
    root = launcher(app)
    # Stage only tracked resources, never the developer's uploads or caches.
    files = subprocess.check_output(["git", "ls-files", "-z", "webapp", "models", "vendor",
                                     "include", "photonflux", "examples/ibis_ami/public"])
    for name in files.decode().strip("\0").split("\0"):
        if not Path(name).exists():
            continue
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(name, root / name)
    shutil.copy("desktop/launch.py", root)
    pdk.stage(root / "pdk")
    with tempfile.TemporaryDirectory() as tmp:
        compiler.build(Path(tmp), root / "bin")
    binary = root / "bin" / ("openvaf-ir.exe" if WINDOWS else "openvaf-ir")
    run(binary, "vendor/BSIM4/bsim4.va", "-o", root / "bin/bsim4.osdi")
    if not (root / "bin/bsim4.osdi").is_file():
        raise RuntimeError("OpenVAF did not produce the BSIM4 library")

    installs = work / "python"
    run("uv", "python", "install", "3.12.13", "--no-bin", "--install-dir", installs)
    runtime = root / "runtime"
    next(installs.glob("cpython-3.12.13-*")).rename(runtime)
    python = runtime / ("python.exe" if WINDOWS else "bin/python3")
    run("uv", "pip", "install", "--python", python, "--break-system-packages",
        "--link-mode", "copy", ".[eye,bo]")
    if WINDOWS:
        # Native wheels and the standalone compiler need the MSVC runtime on
        # machines without Visual Studio or the system-wide redistributable.
        redist = Path(os.environ["VCToolsRedistDir"]) / "x64"
        crt = next(redist.glob("Microsoft.VC*.CRT"))
        for dll in crt.glob("*.dll"):
            shutil.copy(dll, runtime)
            shutil.copy(dll, root / "bin")
    else:
        # bosdi 0.1.11's wheel searches the producer's Pixi environment for libc++.
        shim = next((runtime / "lib/python3.12/site-packages").glob("osdi_shim_nb*.so"))
        run("install_name_tool", "-change", "@rpath/libc++.1.dylib", "/usr/lib/libc++.1.dylib", shim)
        run("codesign", "--force", "--sign", "-", shim)
    run(python, "-B", "-X", "utf8", "-c",
        "from photonflux import ami_build; step = ami_build.build_photonflux(); assert step.ok, step",
        cwd=root, env=dict(os.environ, CC="gcc" if WINDOWS else "clang"))
    # Verify relocation, including paths containing spaces, outside the source tree.
    dest = work / "Release test"
    app.rename(dest)
    run(dest / python.relative_to(app), "-I", "-B", "-X", "utf8",
        dest / root.relative_to(app) / "launch.py", "--smoke", cwd=work)
    dest.rename(app)
    if WINDOWS:
        shutil.make_archive(NAME, "zip", work, app.name)
    else:
        run("ditto", "-c", "-k", "--keepParent", app, NAME + ".zip")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp).resolve())
