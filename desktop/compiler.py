"""Build the desktop OpenVAF front end. Usage: python desktop/compiler.py BINDIR."""

import hashlib
import json
import os
from pathlib import Path
import shutil
from subprocess import check_call, check_output
import sys
import tempfile

# Same fork and revision as scripts/build-openvaf.sh. The portable upstream
# releases use a different IR and cannot lower Photonflux's Verilog-A models.
REPO = "https://github.com/cdaunt/OpenVAF"
REV = "89a1f798c0768f30743ef7e9bf6cca6eebd24307"
WINDOWS = sys.platform == "win32"


def windows_llvm(work):
    # The LLVM installer omits static libraries and llvm-config.
    name = "clang+llvm-18.1.8-x86_64-pc-windows-msvc"
    url = f"https://github.com/llvm/llvm-project/releases/download/llvmorg-18.1.8/{name}.tar.xz"
    archive = work / "llvm.tar.xz"
    check_call(["curl.exe", "-fsSL", "--retry", "3", url, "-o", archive])
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "22c5907db053026cc2a8ff96d21c0f642a90d24d66c23c6d28ee7b1d572b82e8":
        raise RuntimeError("LLVM archive checksum mismatch")
    # Windows' own tar.exe hangs on this archive; 7-Zip unpacks it in two steps.
    check_call(["7z", "x", "-y", "-bso0", f"-o{work}", archive])
    archive.unlink()
    check_call(["7z", "x", "-y", "-bso0", f"-o{work}", work / "llvm.tar"])
    (work / "llvm.tar").unlink()
    return work / name


def windows_libxml2(work):
    """The static libxml2 that archive's LLVM was built against but does not
    include (llvm/utils/release/build_llvm_release.bat). Returns its folder."""
    src, out = work / "libxml2", work / "libxml2-build"
    fetch("https://github.com/GNOME/libxml2",
          "b48e77cf4f6fa0792c5f4b639707a2b0675e461b", src)              # v2.9.12
    off = ["ICONV", "LZMA", "ZLIB", "PYTHON", "PROGRAMS", "TESTS", "HTTP", "FTP"]
    check_call(["cmake", "-GNinja", "-S", src, "-B", out, "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_C_COMPILER=cl", "-DBUILD_SHARED_LIBS=OFF",
                *(f"-DLIBXML2_WITH_{name}=OFF" for name in off)])
    check_call(["cmake", "--build", out])
    return next(out.rglob("libxml2s.lib")).parent


def fetch(repo, rev, dest):
    check_call(["git", "init", "-q", dest])
    check_call(["git", "fetch", "-q", "--depth=1", repo, rev], cwd=dest)
    check_call(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dest)


def build(work, dest):
    src = work / "source"
    fetch(REPO, REV, src)

    manifest = src / "openvaf/mir_llvm/Cargo.toml"
    manifest.write_text(manifest.read_text().replace("prefer-dynamic", "force-static"))
    if WINDOWS:
        prefix = windows_llvm(work)
        extra = ["--", f"-Lnative={windows_libxml2(work)}"]
        major = 18
    else:
        major = 20
        if os.environ.get("GITHUB_ACTIONS"):
            check_call(["brew", "install", "llvm@20", "zstd"])
        prefix = Path(check_output(["brew", "--prefix", "llvm@20"], text=True).strip())
        # LLVM also links zstd. Supply only the archive to avoid a Homebrew
        # dylib reference that would break on a clean Mac.
        zstd = Path(check_output(["brew", "--prefix", "zstd"], text=True).strip())
        shutil.copy(zstd / "lib/libzstd.a", work)
        extra = ["--", f"-Lnative={work}"]

    env = os.environ.copy()
    env.pop("MSYSTEM", None)  # select the MSVC import libraries on Windows
    env["PATH"] = str(prefix / "bin") + os.pathsep + env["PATH"]
    env[f"LLVM_SYS_{major}1_PREFIX"] = str(prefix)
    env["CARGO_PROFILE_RELEASE_DEBUG"] = "false"
    check_call(["cargo", "rustc", "--release", "--locked", "-p", "openvaf-driver",
                "--bin", "openvaf-r", "--features", f"llvm{major}", *extra], cwd=src, env=env)

    suffix = ".exe" if WINDOWS else ""
    built = src / "target/release" / ("openvaf-r" + suffix)
    probe = work / "probe.va"
    probe.write_text('`include "disciplines.vams"\nmodule probe(a,b); inout a,b; '
                     'electrical a,b; analog I(a,b) <+ V(a,b); endmodule\n')
    ir = json.loads(check_output([built, "--dump-json", probe]))
    if ir[0]["schema_version"] != 1:
        raise RuntimeError("Unsupported OpenVAF IR schema")

    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(built, dest / ("openvaf-ir" + suffix))
    shutil.copy(src / "LICENSE", dest / "OpenVAF-LICENSE.txt")
    if WINDOWS:
        shutil.copy(work / "libxml2/Copyright", dest / "libxml2-LICENSE.txt")
    (dest / "OpenVAF-source.txt").write_text(
        f"{REPO}/tree/{REV}\nBuilt with static LLVM {major} by desktop/compiler.py.\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp), Path(sys.argv[1]).resolve())
