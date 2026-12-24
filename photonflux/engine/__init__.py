"""A self-contained circuit engine in C.

The models are the same as everywhere else in photonflux: their equations are
traced from JAX, written out as C with their derivatives (:mod:`.kinds`), and
solved by a small sparse solver (``core.c``) that needs neither Python nor JAX.
That is what makes IBIS-AMI models of a schematic possible
(:mod:`photonflux.ami_export`).
"""
from .circuit import Circuit, EngineError, Run, Unsupported, from_circulax

__all__ = ["Circuit", "EngineError", "Run", "Unsupported", "from_circulax"]
