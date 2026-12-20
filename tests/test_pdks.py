"""Optional transistor kits. No downloads during tests."""
import hashlib

import numpy as np
import pytest

from photonflux import pdks


def test_install_checks_and_repairs_files(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTONFLUX_PDKS", str(tmp_path / "pdks"))
    source = tmp_path / "upstream"
    source.write_bytes(b"model")
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(pdks, "_sources", lambda _: [(source.as_uri(), "models/file", sha)])
    dest = pdks.install("gf180") / "models/file"
    assert pdks.installed("gf180")
    source.write_bytes(b"bad")
    pdks.install("gf180")  # intact download is reused
    dest.write_bytes(b"stale")
    assert not pdks.installed("gf180")
    with pytest.raises(RuntimeError, match="SHA-256"):
        pdks.install("gf180")
    assert dest.read_bytes() == b"stale"
    source.write_bytes(b"model")
    pdks.install("gf180")
    assert pdks.installed("gf180")


def test_device_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTONFLUX_PDKS", str(tmp_path))
    with pytest.raises(ValueError, match="positive integer"):
        pdks.fet("asap7", "nmos_rvt", nfin=1.5)
    with pytest.raises(TypeError, match="nfin"):
        pdks.fet("asap7", "nmos_rvt", w=1)
    with pytest.raises(ValueError, match="corner"):
        pdks.fet("freepdk45", "nmos_vtg", corner="fs")
    with pytest.raises(FileNotFoundError, match="pdk install sg13g2"):
        pdks.fet("sg13g2", "sg13_lv_nmos")


# ngspice TT on-current at |Vgs| = |Vds| = nominal supply, default geometry
# except for the explicit one-fin ASAP7 reference. Allow BSIM4 port differences.
@pytest.mark.parametrize("kit,device,geom,reference", [
    ("gf180", "nfet_03v3", {}, 5.08444e-3),
    ("gf180", "pfet_03v3", {}, 4.986842e-3),
    ("freepdk45", "nmos_vtg", {}, 1.14828e-3),
    ("freepdk45", "pmos_vtg", {}, 1.558188e-3),
    ("asap7", "nmos_rvt", {"nfin": 1}, 3.7802e-5),
    ("sg13g2", "sg13_lv_nmos", {}, 4.00526e-4),
])
def test_transfer_curve(kit, device, geom, reference):
    from photonflux import cx

    if not pdks.installed(kit) or not cx.openvaf_ir_path().exists():
        pytest.skip(f"requires {kit} and openvaf-ir")
    from examples.pdk_sweep import sweep

    _, current = sweep(kit, device, **geom)
    assert np.all(np.diff(current) >= -1e-11)
    assert abs(current[0]) < reference * 1e-3
    assert current[-1] == pytest.approx(reference, rel=0.02)
