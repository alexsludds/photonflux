"""Running photonflux without JAX.

:func:`install` registers small stand-ins for the parts of JAX, circulax and
bosdi that device models are written with. The models' own source then builds
the engine's scalar graph directly (:mod:`.arrays`) where JAX would trace it,
and circuits are solved by the engine (:mod:`.circuit`). This is how the web app
runs in a browser, where JAX does not exist.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

__all__ = ["active", "install"]

_COMPONENTS = ("electronic", "photonic")


def active() -> bool:
    """Whether the stand-ins are in use."""
    return getattr(sys.modules.get("jax"), "_photonflux", False)


def _module(name: str, **values: Any) -> ModuleType:
    module = ModuleType(name)
    module.__dict__.update(values)
    module.__path__ = []
    sys.modules[name] = module
    parent, _, leaf = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], leaf, module)
    return module


def install(components: Path) -> None:
    """Use the stand-ins from now on (before anything imports JAX).

    ``components`` is a folder with circulax's own ``electronic.py`` and
    ``photonic.py``.
    """
    from . import arrays
    from .circuit import compile_circuit
    from .components import (
        CircuitComponent, PhysicsReturn, Signals, States, component, fdomain_component,
        s_to_y, source, va_component,
    )

    if "jax" in sys.modules and not active():
        raise RuntimeError("JAX is already in use")
    _module("jax", _photonflux=True, jit=arrays.jit, Array=arrays.Traced,
            clear_caches=lambda: None, config=SimpleNamespace(update=lambda *setting: None))
    sys.modules["jax.numpy"] = sys.modules["jax"].numpy = arrays
    _module("jax.nn", sigmoid=arrays.sigmoid)
    _module("jax.tree_util", tree_map=arrays.tree_map)
    _module("jax.lax", scan=arrays.scan, stop_gradient=arrays.stop_gradient)
    _module("circulax", compile_circuit=compile_circuit)
    _module("circulax.components")
    _module("circulax.components.base_component", CircuitComponent=CircuitComponent,
            PhysicsReturn=PhysicsReturn, Signals=Signals, States=States,
            component=component, source=source)
    _module("circulax.s_transforms", s_to_y=s_to_y, fdomain_component=fdomain_component)
    _module("circulax.solvers")
    _module("circulax.solvers.ac_sweep", GROUND_STIFFNESS=1e9)
    _module("bosdi")
    _module("bosdi.circulax")
    _module("bosdi.circulax.va_component", va_component=va_component)
    for name in _COMPONENTS:
        full = f"circulax.components.{name}"
        spec = importlib.util.spec_from_file_location(full, Path(components) / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
        setattr(sys.modules["circulax.components"], name, module)
