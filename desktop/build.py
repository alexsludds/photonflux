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
COMPILER = Path("desktop/compiler-bin").resolve()
# Homebrew's libngspice is built for the macOS of the build machine (the
# macos-15 runner); everything else here targets older releases. A local
# build on a newer Mac must raise this (MIN_MACOS=26.0) or it fails the check.
MIN_MACOS = os.environ.get("MIN_MACOS", "15.0")


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def launcher(app):
    if WINDOWS:
        csc = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        run(csc, "/target:winexe", f"/out:{app / 'Photonflux.exe'}",
            str(Path("desktop/Photonflux.cs").resolve()))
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
        "LSMinimumSystemVersion": MIN_MACOS,
    }))
    return contents / "Resources"


def check_mac_linkage(app):
    """Fail if a bundled Mach-O file loads anything from outside the app or
    macOS, or needs a newer macOS than MIN_MACOS. The CI runner has Homebrew,
    so such a dependency would pass the smoke test and fail on a user's Mac.
    Dependencies are resolved the way dyld does; wheels often keep their build
    machine's search paths, which are harmless when nothing is found there."""
    system = ("/usr/lib/", "/System/")
    exe_dir = next(app.rglob("runtime/bin/python3")).parent
    newest = tuple(map(int, MIN_MACOS.split(".")))
    bad = []
    for f in app.rglob("*"):
        if f.is_symlink() or not f.is_file() or not (
                f.suffix in (".dylib", ".so", ".osdi") or os.access(f, os.X_OK)):
            continue
        out = subprocess.run(["otool", "-l", f], capture_output=True, text=True).stdout
        deps, rpaths, cmd = [], [], None
        for line in out.splitlines():
            word = line.split()
            if word[:1] == ["cmd"]:
                cmd = word[1]
            elif word[:1] == ["name"] and cmd in ("LC_LOAD_DYLIB", "LC_REEXPORT_DYLIB"):
                deps.append(word[1])
            elif word[:1] == ["path"] and cmd == "LC_RPATH":
                rpaths.append(word[1])
            elif (word[:1] == ["minos"] and cmd == "LC_BUILD_VERSION" or
                  word[:1] == ["version"] and cmd == "LC_VERSION_MIN_MACOSX") and \
                    tuple(map(int, word[1].split("."))) > newest:
                bad.append(f"{f.relative_to(app)} needs macOS {word[1]}")

        def expand(p):
            return Path(p.replace("@loader_path", str(f.parent))
                        .replace("@executable_path", str(exe_dir)))

        for dep in deps:
            if dep.startswith(system):
                continue
            if dep.startswith("@rpath/"):
                found = [expand(r) / dep[7:] for r in rpaths]
                if any(c.exists() and app in c.resolve().parents for c in found):
                    continue
            elif dep.startswith("@") and app in expand(dep).resolve().parents \
                    and expand(dep).exists():
                continue
            bad.append(f"{f.relative_to(app)} -> {dep}")
    if bad:
        raise RuntimeError("Bundled libraries would not load on a user's Mac:\n" + "\n".join(bad))


def check_windows_imports(root):
    """The AMI libraries are built with the runner's MinGW, whose runtime DLLs
    are on PATH there but not on a user's PC."""
    allowed = ("kernel32.dll", "msvcrt.dll", "ucrtbase.dll", "api-ms-win-")
    bad = []
    for f in (root / "models/ibis_ami/build").rglob("*"):
        if f.suffix in (".dll", ".exe"):
            out = subprocess.run(["objdump", "-p", f], capture_output=True, text=True,
                                 check=True).stdout
            bad += [f"{f.name} -> {line.split()[-1]}" for line in out.splitlines()
                    if "DLL Name:" in line and not line.split()[-1].lower().startswith(allowed)]
    if bad:
        raise RuntimeError("AMI libraries need DLLs that are not bundled:\n" + "\n".join(bad))


def check_windows_paths(app):
    """Explorer cannot extract files whose full path exceeds 259 characters.
    Leave room for a folder like C:\\Users\\someone\\Downloads\\<ZIP name>."""
    longest = max((str(f.relative_to(app.parent)) for f in app.rglob("*")), key=len)
    if len(longest) > 190:
        raise RuntimeError(f"Path too long to extract ({len(longest)}): {longest}")


def clean_windows_env():
    """The environment of a PC without compilers, so the smoke test cannot pass
    thanks to something only the build machine has."""
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in ("PATH", "LIB", "LIBPATH", "INCLUDE", "CC", "CXX")}
    root = os.environ["SystemRoot"]
    return dict(env, PATH=os.pathsep.join([rf"{root}\System32", root]))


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
    # CI builds the compiler in a step of its own and keeps it between runs.
    if not COMPILER.is_dir():
        with tempfile.TemporaryDirectory() as tmp:
            compiler.build(Path(tmp), COMPILER)
    shutil.copytree(COMPILER, root / "bin")
    binary = root / "bin" / ("openvaf-ir.exe" if WINDOWS else "openvaf-ir")
    run(binary, "vendor/BSIM4/bsim4.va", "-o", root / "bin/bsim4.osdi",
        env=dict(os.environ, MACOSX_DEPLOYMENT_TARGET="13.0"))
    if not (root / "bin/bsim4.osdi").is_file():
        raise RuntimeError("OpenVAF did not produce the BSIM4 library")

    installs = work / "python"
    run("uv", "python", "install", "3.12.13", "--no-bin", "--install-dir", installs)
    runtime = root / "runtime"
    next(installs.glob("cpython-3.12.13-*")).rename(runtime)
    python = runtime / ("python.exe" if WINDOWS else "bin/python3")
    run("uv", "pip", "install", "--python", python, "--break-system-packages",
        "--link-mode", "copy", ".[eye,bo,layout]")
    site = runtime / ("Lib" if WINDOWS else "lib/python3.12") / "site-packages"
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
        shim = next(site.glob("osdi_shim_nb*.so"))
        run("install_name_tool", "-change", "@rpath/libc++.1.dylib", "/usr/lib/libc++.1.dylib", shim)
        run("codesign", "--force", "--sign", "-", shim)
        # KLayout's file format plugins look for its libraries in their own folder, not
        # in the one above. (It loads those first, which hides that.)
        for plugin in (site / "klayout/db_plugins").glob("*.dylib"):
            run("install_name_tool", "-add_rpath", "@loader_path/..", plugin)
            run("codesign", "--force", "--sign", "-", plugin)
    run(python, "-B", "-X", "utf8", "-c",
        "from photonflux import ami_build; step = ami_build.build_photonflux(); assert step.ok, step",
        cwd=root, env=dict(os.environ, CC="gcc" if WINDOWS else "clang",
                           MACOSX_DEPLOYMENT_TARGET="13.0"))
    # Python never writes bytecode here (-B, and the app may be read-only), and
    # a ZIP keeps file times only to 2 s, which would make timestamp-checked
    # .pyc files look stale. Hash-checked ones are always used.
    subprocess.run([python, "-m", "compileall", "-q", "-j", "0", "--invalidation-mode",
                    "unchecked-hash", runtime, root / "photonflux", root / "webapp"],
                   check=False, stdout=subprocess.DEVNULL)
    shutil.rmtree(site / "torch/include")      # C++ headers; the deepest paths
    if WINDOWS:
        check_windows_imports(root)
        check_windows_paths(app)
    else:
        check_mac_linkage(app)
        # Ad-hoc signature (no Developer ID): Apple Silicon expects a sealed bundle,
        # and the check after the smoke test proves running the app writes nothing
        # inside it.
        run("codesign", "--force", "--deep", "--sign", "-", app)
    # Verify relocation, including paths containing spaces, outside the source tree.
    dest = work / "Release test"
    app.rename(dest)
    run(dest / python.relative_to(app), "-I", "-B", "-X", "utf8",
        dest / root.relative_to(app) / "launch.py", "--smoke", cwd=work,
        env=clean_windows_env() if WINDOWS else None)
    dest.rename(app)
    if WINDOWS:
        shutil.make_archive(NAME, "zip", work, app.name)
    else:
        run("codesign", "--verify", "--deep", "--strict", app)
        run("ditto", "-c", "-k", "--norsrc", "--noextattr", "--keepParent", app, NAME + ".zip")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp).resolve())
