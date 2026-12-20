"""Build the desktop OpenVAF front end. Usage: python desktop/compiler.py BINDIR."""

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


def build(work, dest):
    src = work / "source"
    check_call(["git", "init", "-q", src])
    check_call(["git", "fetch", "-q", "--depth=1", REPO, REV], cwd=src)
    check_call(["git", "checkout", "-q", "FETCH_HEAD"], cwd=src)

    manifest = src / "openvaf/mir_llvm/Cargo.toml"
    manifest.write_text(manifest.read_text().replace("prefer-dynamic", "force-static"))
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
    env["PATH"] = str(prefix / "bin") + os.pathsep + env["PATH"]
    env[f"LLVM_SYS_{major}1_PREFIX"] = str(prefix)
    env["CARGO_PROFILE_RELEASE_DEBUG"] = "false"
    check_call(["cargo", "rustc", "--release", "--locked", "-p", "openvaf-driver",
                "--bin", "openvaf-r", "--features", f"llvm{major}", *extra], cwd=src, env=env)

    dest.mkdir(parents=True, exist_ok=True)
    binary = dest / "openvaf-ir"
    shutil.copy(src / "target/release/openvaf-r", binary)
    shutil.copy(src / "LICENSE", dest / "OpenVAF-LICENSE.txt")
    (dest / "OpenVAF-source.txt").write_text(
        f"{REPO}/tree/{REV}\nBuilt with static LLVM {major} by desktop/compiler.py.\n")
    probe = work / "probe.va"
    probe.write_text('`include "disciplines.vams"\nmodule probe(a,b); inout a,b; '
                     'electrical a,b; analog I(a,b) <+ V(a,b); endmodule\n')
    ir = json.loads(check_output([binary, "--dump-json", probe]))
    if ir[0]["schema_version"] != 1:
        raise RuntimeError("Unsupported OpenVAF IR schema")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp), Path(sys.argv[1]).resolve())
