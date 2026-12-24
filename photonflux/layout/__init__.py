"""From a schematic to a photonic layout and back.

    gds, plan = make(schematic)              # draw it (gdsfactory)
    found = extract(gds, read(schematic))    # measure it, edited or not
    after, changes = annotate(schematic, read(schematic), found)

``after`` is the schematic with the lengths, couplings and wire parasitics of the
layout: simulate it like any other. See docs/layout.md.
"""
from .annotate import annotate
from .build import make
from .circuit import Chip, LayoutError, read
from .extract import Found, extract
from .view import polygons, report

__all__ = ["Chip", "Found", "LayoutError", "annotate", "extract", "make", "polygons", "read",
           "report"]
