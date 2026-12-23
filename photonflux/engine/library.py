"""Compiling the engine: C core + generated kinds -> a loaded library."""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..native import Unavailable, compiler

__all__ = ["Library", "core_files", "flags", "library", "run_compiler", "source", "use"]

HERE = Path(__file__).resolve().parent
_PARTS = ("core.h", "lu.h", "core.c", "ring.c", "ami.h", "ami.c")


@functools.cache
def _core(stamp: tuple) -> dict[str, str]:
    return {name: (HERE / name).read_text() for name in _PARTS}


def core_files() -> dict[str, str]:
    """The engine's hand-written C files by name."""
    return _core(tuple((HERE / n).stat().st_mtime_ns for n in _PARTS))


def source(kinds: list) -> str:
    """One C file with the kinds and their table; it includes core.h."""
    names = ", ".join(f"&{k.id}" for k in kinds) or "0"
    return ('#include "core.h"\n' + "\n".join(k.source for k in kinds)
            + f"\nconst pf_kind *const pf_kinds[] = {{{names}}};\n"
              f"const int32_t pf_kind_count = {len(kinds)};\n")


def flags(native: bool = True) -> list[str]:
    import platform

    arm = platform.machine() in ("arm64", "aarch64")
    tune = (["-mcpu=native" if arm else "-march=native"] if native else [])
    return ["-std=gnu11", "-O2", *tune, "-ffp-contract=fast", "-fno-math-errno",
            "-fno-trapping-math", "-w"]


def run_compiler(command: list[str]) -> None:
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False,
                              timeout=600)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Unavailable(str(e)) from e
    if done.returncode:
        raise Unavailable(f"{command[0]}: {done.stderr[-1500:]}")


def cache_dir() -> Path | None:
    from ..solvers import _machine_tag, enable_compile_cache

    base = enable_compile_cache()
    return Path(base) / "engine" / _machine_tag() if base else None


def _kept(name: str, make) -> Path:
    """``name`` from the cache, or made there (atomically: runs share it)."""
    folder = cache_dir()
    if folder is None:
        folder = _scratch()
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            out = Path(tmp) / name
            make(out)
            out.replace(path)
    return path


@functools.cache
def _scratch() -> Path:
    import atexit

    path = Path(tempfile.mkdtemp(prefix="photonflux-engine-"))
    atexit.register(shutil.rmtree, path, True)
    return path


def _key(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:24]


def _compile(text: str, name: str, extra: tuple[str, ...] = ()) -> Path:
    """An object file of one C text, cached on its content."""
    cc = compiler()
    if cc is None:
        raise Unavailable("no C compiler (install one, or pip install ziglang)")
    files = {k: v for k, v in core_files().items() if not k.startswith("ami")}
    options = [*flags(), "-fPIC", *extra]

    def make(out: Path) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for part, body in files.items():
                Path(tmp, part).write_text(body)
            main = Path(tmp, "main_.c")
            main.write_text(text)
            run_compiler([*cc, *options, "-c", str(main), "-o", str(out)])

    return _kept(f"{name}-{_key(text, *files.values(), *cc, *options)}.o", make)


_I, _D = ctypes.c_int, ctypes.c_double
_P = ctypes.c_void_p


def pointer(x: np.ndarray | None) -> ctypes.c_void_p | None:
    if x is None:
        return None
    if not x.flags.c_contiguous or x.dtype not in (np.float64, np.int64, np.int32):
        raise TypeError("the engine takes contiguous float64 and integer arrays")
    return x.ctypes.data_as(_P)                    # (keeps x alive)


class Library:
    """A compiled engine with its kinds."""

    signatures = {
        "pf_new": (_P, [_P, _P]), "pf_free": (None, [_P]),
        "pf_params": (None, [_P, _P]), "pf_dc": (_I, [_P, _P, _D, _I, _D]),
        "pf_start": (_I, [_P, _P, _D, _D]), "pf_feed": (None, [_P, _P]),
        "pf_run": (_I, [_P, _I, _P, _I, _P]), "pf_state": (None, [_P, _P, _P]),
        "pf_back": (None, [_P, _D, _D]),
        "pf_backward": (_I, [_P, ctypes.c_int64, _I, _P, _P, _I, _P, _P, _P]),
        "pf_linear": (_I, [_P] * 6),
        "pf_ac": (_I, [_I, _P, _P, _P, _P, _I, _P, _I, _P, _I, _P]),
        "pf_symbols": (None, [_I, _P, _P, _I, _P, _P]),
    }

    def __init__(self, path: Path, kinds: list) -> None:
        self.path, self.kinds = path, kinds
        self.index = {k.id: i for i, k in enumerate(kinds)}
        self.dll = ctypes.CDLL(str(path))
        for name, (result, args) in self.signatures.items():
            fn = getattr(self.dll, name)
            fn.restype, fn.argtypes = result, args

    def position(self, kind) -> int:
        """The kind's number in this library."""
        return self.index[kind.id]

    def call(self, name: str, *args):
        """Call a C function; arrays go by pointer and are updated in place."""
        return getattr(self.dll, name)(*(
            pointer(a) if a is None or isinstance(a, np.ndarray) else a for a in args))


_LOADED: dict[str, Library] = {}
_running = None


def use(engine) -> None:
    """Take a running engine (:class:`~photonflux.engine.wasm.WasmLibrary`) for
    every circuit from now on, instead of compiling one."""
    global _running
    _running = engine


def library(kinds: list) -> Library:
    """The engine compiled with these kinds (each compiled once and cached)."""
    if _running is not None:
        return _running.add(kinds)
    kinds = sorted({k.id: k for k in kinds}.values(), key=lambda k: k.id)
    text = source(kinds)
    key = _key(text, *(v for k, v in core_files().items() if not k.startswith("ami")))
    if key not in _LOADED:
        cc = compiler()
        parts = [_compile('#include "core.c"\n#include "ring.c"\n', "core"), _compile(text, "kinds")]

        def link(out: Path) -> None:
            run_compiler([*cc, "-shared", *map(str, parts), "-o", str(out), "-lm"])

        path = _kept(f"engine-{_key(key, *map(str, parts))}{os.extsep}so", link)
        _LOADED[key] = Library(path, kinds)
    return _LOADED[key]
