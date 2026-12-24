"""The engine's WebAssembly build, in node, against its native one."""
import importlib.util
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "webapp"), str(ROOT)]

import simulate  # noqa: E402

from photonflux import native  # noqa: E402
from photonflux.adjoint import Adjoint  # noqa: E402
from photonflux.engine import from_circulax, library  # noqa: E402
from photonflux.engine.wasm import WasmLibrary, build_core  # noqa: E402
from photonflux.tape import Var, gradient, value  # noqa: E402

pytestmark = [
    pytest.mark.skipif(native.compiler() is None, reason="no C compiler"),
    pytest.mark.skipif(shutil.which("node") is None, reason="no node"),
    pytest.mark.skipif(importlib.util.find_spec("ziglang") is None, reason="no ziglang")]


class Host:
    """The object that engine.js is in a browser, in a node process."""

    def __init__(self, core: Path):
        self.node = subprocess.Popen(
            ["node", str(ROOT / "tests" / "wasm-host.mjs"), str(core),
             str(ROOT / "webapp" / "browser" / "engine.js")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def add(self, *args):
        return self._ask("add", args)

    def call(self, name, *args):
        return self._ask("call", (name, *args))

    def _ask(self, method, args):
        arrays = [a for a in args if isinstance(a, np.ndarray)]
        head = json.dumps({"method": method, "args": [
            {"array": a.dtype.str[1:], "bytes": a.nbytes} if isinstance(a, np.ndarray) else a
            for a in args]}).encode()
        self.node.stdin.write(struct.pack("<I", len(head)) + head
                              + b"".join(a.tobytes() for a in arrays))
        self.node.stdin.flush()
        out = self.node.stdout
        reply = json.loads(out.read(struct.unpack("<I", out.read(4))[0]))
        for a in arrays:
            left = np.frombuffer(out.read(a.nbytes), a.dtype).reshape(a.shape)
            if a.flags.writeable:
                a[...] = left
        assert reply["error"] is None, reply["error"]
        return reply["value"]


@pytest.fixture(scope="module")
def wasm(tmp_path_factory):
    core = tmp_path_factory.mktemp("wasm") / "core.wasm"
    build_core(core, [sys.executable, "-m", "ziglang"])
    host = Host(core)
    yield WasmLibrary(host)
    host.node.kill()


def _example(prefix):
    doc = json.loads(next((ROOT / "webapp" / "examples").glob(f"{prefix}_*.json")).read_text())
    circuit, meta, _ = simulate._get_circuit(doc["schematic"])
    return circuit, meta, simulate.bdf2_step(doc["analysis"], meta)


def _both(wasm, run):
    """What ``run()`` gives on the native engine and on the other."""
    first = run()
    library.use(wasm)
    try:
        return first, run()
    finally:
        library.use(None)


# an MZM link; a ring with its PN junction; a traveling-wave modulator; logic
@pytest.mark.parametrize("prefix", ["02", "46", "59", "28"])
def test_transients_are_the_same(wasm, prefix):
    circuit, meta, dt = _example(prefix)
    ports = list(meta["probe_domains"])
    ts = np.linspace(0.0, 400 * dt, 201)

    def run():
        engine = from_circulax(circuit, tstep=dt, tstop=ts[-1])
        out = engine.transient(t1=ts[-1], dt=dt, ts=ts, ports=ports)
        assert out.ok
        return np.array([out.port(p) for p in ports])

    want, got = _both(wasm, run)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-8 * np.abs(want).max())


def test_derivatives_are_the_same(wasm):
    circuit, _, dt = _example("46")

    def run():
        engine = from_circulax(circuit)
        save, _ = engine.saved(["popt"])
        at = engine.where("RING1__ring.kappa2")
        kappa = Var(engine.params[at])
        y = Adjoint(engine).transient({at: kappa}, {}, t1=300 * dt, steps=300, save=save)
        power = y[:, 0] ** 2 + y[:, 1] ** 2
        slope, = gradient(power[-1], [kappa])
        return np.array([float(value(power)[-1]), float(slope)])

    want, got = _both(wasm, run)
    np.testing.assert_allclose(got, want, rtol=1e-7)
