"""Stage the SKY130 SPICE models and native ngspice library for the desktop app."""

import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

import zstandard

# Same open_pdks revision as Dockerfile. Only these two Volare archives are needed.
PDK = "https://github.com/efabless/volare/releases/download/sky130-c6d73a35f524070e85faff4a6a9eef49553ebc2b"


def download(url, sha256):
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Checksum mismatch for {url}")
    return data


def unpack(data, dest, prefix):
    with zstandard.ZstdDecompressor().stream_reader(data) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for member in archive:
                if member.isfile() and member.name.startswith(prefix):
                    archive.extract(member, dest, filter="data")


def stage(dest):
    dest.mkdir(parents=True, exist_ok=True)
    unpack(download(f"{PDK}/common.tar.zst",
                    "8a7f06212c6d9fa5a1da6145f559f48a903434a5c5b6cd5352363700b6cadb94"),
           dest, "sky130A/libs.tech/ngspice/")
    unpack(download(f"{PDK}/sky130_fd_pr.tar.zst",
                    "dcb49c7450dfb55c91ce315d258563895df1ed75d4a9090064aade8290030a87"),
           dest, "sky130A/libs.ref/sky130_fd_pr/spice/")
    (dest / "sky130A/LICENSE").write_bytes(download(
        "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    ))
    if sys.platform == "darwin":
        brew = Path(subprocess.check_output(["brew", "--prefix", "libngspice"], text=True).strip())
        lib = dest / "libngspice.dylib"
        shutil.copyfile((brew / "lib/libngspice.dylib").resolve(), lib)
        lib.chmod(0o755)
        subprocess.run(["install_name_tool", "-id", "@loader_path/libngspice.dylib", lib], check=True)
        subprocess.run(["codesign", "--force", "--sign", "-", lib], check=True)
        shutil.copy(brew / "COPYING", dest / "ngspice-COPYING")
    elif sys.platform == "win32":
        package = download(
            "https://conda.anaconda.org/conda-forge/win-64/ngspice-lib-41-h295a5eb_0.conda",
            "1a0a896aeb07690232080c45e0cc4e1a66545e21635692ebe2372040300c712d",
        )
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            for name in archive.namelist():
                if name.endswith(".tar.zst"):
                    unpack(archive.read(name), dest, ("Library/bin/ngspice.dll", "info/licenses/COPYING"))
        (dest / "Library/bin/ngspice.dll").replace(dest / "ngspice.dll")
        (dest / "info/licenses/COPYING").replace(dest / "ngspice-COPYING")
        redist = Path(os.environ["VCToolsRedistDir"]) / "x64"
        shutil.copy(next(redist.glob("Microsoft.VC*.OpenMP/vcomp140.dll")), dest)
    else:
        raise RuntimeError(f"Unsupported desktop target {sys.platform}")


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
