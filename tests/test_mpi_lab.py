"""The multipath interference lab (webapp/static/mpi-lab.js) against the circuit solver."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import example, js, needs_node, solve

pytestmark = needs_node


@pytest.mark.parametrize("refl, metres", [(-26, 10), (-20, 2)])
def test_fringe_matches_the_circuit_solver(refl, metres):
    doc = js("mpi", 'labDocument(doc, labCases["60_mpi_two_connectors"], design)', doc=example("60_mpi_two_connectors"), design={"refl": refl, "metres": metres})
    got = solve(doc["schematic"], doc["analysis"])
    rho, delay = js("mpi", "[mpRho(refl, refl), mpDelay(metres)]", refl=refl, metres=metres)
    power = got["rx"] / got["rx"].mean() - 1
    assert np.ptp(power) / 2 == pytest.approx(2 * rho, rel=0.02)
    # four fringes of 1 / delay each
    hertz = 299792458 / (got["x"] * 1e-9)
    phase = 2 * np.pi * (hertz - hertz.mean()) * delay
    fit = np.linalg.lstsq(np.stack([np.cos(phase), np.sin(phase)], 1), power, rcond=None)[0]
    assert np.hypot(*fit) == pytest.approx(2 * rho, rel=0.02)
