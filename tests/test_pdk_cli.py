"""Optional PDK command-line interface, without network access."""

from photonflux import pdks
from photonflux.cli import main


def test_list_pdks(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PHOTONFLUX_PDKS", str(tmp_path))
    assert main(["pdk", "list"]) == 0
    output = capsys.readouterr().out
    for name in pdks.PDKS:
        assert str(tmp_path / name) in output
    assert output.count("not installed") == len(pdks.PDKS)


def test_install_one_or_all(monkeypatch, tmp_path, capsys):
    requested = []

    def install(name):
        requested.append(name)
        return tmp_path / name

    monkeypatch.setattr(pdks, "install", install)
    assert main(["pdk", "install", "asap7"]) == 0
    assert requested == ["asap7"]
    assert str(tmp_path / "asap7") in capsys.readouterr().out
    requested.clear()
    assert main(["pdk", "install", "all"]) == 0
    assert requested == list(pdks.PDKS)


def test_install_failed(monkeypatch, capsys):
    def install(name):
        raise RuntimeError("SHA-256 mismatch")

    monkeypatch.setattr(pdks, "install", install)
    assert main(["pdk", "install", "gf180"]) == 1
    assert "gf180: SHA-256 mismatch" in capsys.readouterr().err
