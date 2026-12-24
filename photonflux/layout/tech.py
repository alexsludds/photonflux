"""What a layout is drawn in: gdsfactory's generic silicon photonics process.

Metal thicknesses and heights are the PDK's own layer stack. The waveguides are
220 nm silicon strips in oxide. Their indices, and how much light two of them
exchange at a gap, are from a vector finite-difference mode solver (EMpy, 10 nm
grid); it gives 2.451 and 4.18 for the C-band strip, as published.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

OXIDE = 3.9 * 8.854e-18         # F/um
ALUMINIUM = 2.8e-2              # Ohm um
BOX = 3.0                       # um of oxide under the silicon
# gdsfactory's generic layers
CORE, SLAB, HEATER, GERMANIUM = (1, 0), (3, 0), (47, 0), (5, 0)
METALS = {"M1": (41, 0), "M2": (45, 0), "M3": (49, 0)}
VIAS = {("M1", "M2"): (44, 0), ("M2", "M3"): (43, 0)}
N_CONTACT, P_CONTACT = (24, 0), (25, 0)
N_DOPING, P_DOPING = (20, 0), (21, 0)
DEVICE, PORTS, LABELS = (68, 0), (1, 10), (206, 0)
# what the picture of a layout shows, from the bottom up: (name, layers)
SHOWN = (("slab", [SLAB, (2, 0)]), ("n", [N_DOPING, (22, 0), N_CONTACT]),
         ("p", [P_DOPING, (23, 0), P_CONTACT]), ("silicon", [CORE]), ("germanium", [GERMANIUM]),
         ("heater", [HEATER]), *((name, [layer]) for name, layer in METALS.items()))
# all that is read from a file
READ = [DEVICE, PORTS, LABELS, *VIAS.values(), *(layer for _, layers in SHOWN for layer in layers)]


@dataclass(frozen=True)
class Band:
    """Strip waveguides for one wavelength band."""

    name: str
    wavelength: float           # um
    width: float                # um
    neff: float
    ng: float
    split: tuple                # ln(index difference of the pair's modes) = a + b gap + c gap^2
    radius: float = 10.0        # um, of a bend's corner
    loss: float = 2.0           # dB/cm
    bend_loss: float = 0.01     # dB for 90 degrees
    crossing_loss: float = 0.1  # dB

    def kappa(self, gap):
        """Field coupling [rad/um] of two parallel strips ``gap`` um apart."""
        a, b, c = self.split
        g = np.minimum(gap, 1.0)
        return np.where(np.asarray(gap) > 1.0, 0.0,
                        math.pi / self.wavelength * np.exp(a + b * g + c * g * g))


O_BAND = Band("O", 1.31, 0.42, 2.604, 4.30, (-2.1240, -12.1343, 1.7476))
C_BAND = Band("C", 1.55, 0.50, 2.451, 4.18, (-1.9504, -9.9653, 2.0450))


def band(wavelength_nm: float) -> Band:
    if 1240.0 <= wavelength_nm <= 1380.0:
        return O_BAND
    if 1480.0 <= wavelength_nm <= 1640.0:
        return C_BAND
    raise ValueError(f"{wavelength_nm:g} nm: layouts are drawn for the O band "
                     "(1240 to 1380 nm) and the C and L bands (1480 to 1640 nm)")


@dataclass(frozen=True)
class Metal:
    thickness: float            # um
    height: float               # um above the silicon substrate

    @property
    def sheet(self) -> float:
        """Ohm per square."""
        return ALUMINIUM / self.thickness

    def capacitance(self, area: float, edge: float) -> float:
        """[F] to the substrate, of ``area`` um^2 with ``edge`` um of outline
        (Sakurai and Tamaru, 1983)."""
        return OXIDE * (1.15 * area / self.height
                        + 1.40 * edge * (self.thickness / self.height) ** 0.222)

    def inductance(self, length: float, width: float) -> float:
        """[H] of a straight wire by itself (partial self-inductance)."""
        if length <= 0.0:
            return 0.0
        side = width + self.thickness
        return 2e-13 * length * (math.log(2.0 * length / side + 1.0) + 0.5
                                 + 0.2235 * side / max(length, side))


@functools.lru_cache(maxsize=1)
def metals() -> dict[str, Metal]:
    """The PDK's metal layers."""
    stack = pdk().layer_stack.layers
    return {f"M{k}": Metal(stack[f"metal{k}"].thickness, stack[f"metal{k}"].zmin + BOX)
            for k in (1, 2, 3)}


def pdk():
    """gdsfactory's generic PDK, active."""
    try:
        import gdsfactory as gf
    except ImportError as exc:
        raise ImportError("layouts need gdsfactory: pip install -e '.[layout]'") from exc
    gf.gpdk.PDK.activate()
    return gf.gpdk.PDK
