"""Sampled waveforms inside component models."""
from __future__ import annotations

import functools
from typing import Any

__all__ = ["lookup"]


@functools.cache
def _compiled() -> Any:
    import jax
    import jax.numpy as jnp

    # (the engine recognises the call by this name: see photonflux.engine.kinds)
    @jax.jit
    def pf_lookup(t, dt, bank, row):
        k = jnp.clip(jnp.asarray(row).astype(jnp.int32), 0, bank.shape[0] - 1)
        return jnp.interp(t, jnp.arange(bank.shape[1]) * dt,
                          jnp.take(bank, k, axis=0))

    return pf_lookup


def lookup(t: Any, dt: Any, bank: Any, row: Any = 0.0) -> Any:
    """Row ``row`` of ``bank``, samples ``dt`` apart from time 0, at time ``t``
    (linearly interpolated, held at the ends).

    ``row`` and ``dt`` depend on parameters only: the engine reads the one row a
    device uses once per time step, outside the model.
    """
    return _compiled()(t, dt, bank, row)
