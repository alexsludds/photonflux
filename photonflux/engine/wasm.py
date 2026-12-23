"""The engine in WebAssembly, for a browser.

The C core is compiled once (:func:`build_core`, when the site is built). Device
kinds are not: which ones a circuit needs is known when it is drawn, and there is
no compiler in a browser. :func:`module` writes a kind's functions as a small
WebAssembly module straight from its graph, and :class:`WasmLibrary` hands it to
the running core.
"""
from __future__ import annotations

import struct
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..native import _COMPARE, _LOGIC, Unavailable
from .graph import _MAX, _MIN, _SELECT, _SIGN, _LOGISTIC, HELD, reads
from .library import HERE, Library, core_files, run_compiler

__all__ = ["WasmLibrary", "build_core", "module"]

# ---------------------------------------------------------------------------
# a kind as a WebAssembly module
# ---------------------------------------------------------------------------
_I32, _F64, _VOID = 0x7F, 0x7C, 0x40
_SQRT, _ABS, _NEG = b"\x9f", b"\x99", b"\x9a"
_BINARY = {"{} + {}": b"\xa0", "{} - {}": b"\xa1", "{} * {}": b"\xa2", "{} / {}": b"\xa3",
           _MIN: b"\xa4", _MAX: b"\xa5"}
_UNARY = {"fabs({})": _ABS, "-{}": _NEG, "ceil({})": b"\x9b", "floor({})": b"\x9c",
          "trunc({})": b"\x9d", "sqrt({})": _SQRT}
_ORDER = {"==": b"\x61", "!=": b"\x62", "<": b"\x63", ">": b"\x64", "<=": b"\x65",
          ">=": b"\x66"}
_AND, _OR, _XOR, _NOT = b"\x71", b"\x72", b"\x73", b"\x45"
_TO_F64, _CHOOSE, _END = b"\xb7", b"\x1b", b"\x0b"
_TESTS = {f"(double)({{}} {op} {{}})": code for op, code in _ORDER.items()}
_JOINS = {"(double)({} != 0.0 " + _LOGIC[k] + " {} != 0.0)": v
          for k, v in (("and", _AND), ("or", _OR), ("xor", _XOR))}
_PAIRS = {f"(double)({{}} {_COMPARE[k]} {{}} {join} {{}} {_COMPARE[k]} {{}})": (_ORDER[_COMPARE[k]], v)
          for k, join, v in (("eq", "&&", _AND), ("ne", "||", _OR))}
_IS, _IS_NOT, _FINITE = "(double)({} != 0.0)", "(double)({} == 0.0)", "isfinite({})"
_ROOT_OF_ONE, _HALF_LOG = "1.0 / sqrt({})", "0.5 * log({})"
# functions of the C library, which the core exports
MATH = {"exp": 1, "log": 1, "log1p": 1, "expm1": 1, "sin": 1, "cos": 1, "tan": 1, "asin": 1,
        "acos": 1, "atan": 1, "sinh": 1, "cosh": 1, "tanh": 1, "asinh": 1, "acosh": 1,
        "atanh": 1, "cbrt": 1, "erf": 1, "erfc": 1, "pow": 2, "atan2": 2, "fmod": 2}
_CALLS = {f"{name}({', '.join(['{}'] * n)})": name for name, n in MATH.items()}


def _unsigned(n: int) -> bytes:
    out = bytearray()
    while True:
        out.append(n & 0x7F | (0x80 if n > 0x7F else 0))
        n >>= 7
        if not n:
            return bytes(out)


def _signed(n: int) -> bytes:
    out = bytearray()
    while True:
        low, n = n & 0x7F, n >> 7
        done = n == (-1 if low & 0x40 else 0)
        out.append(low | (0 if done else 0x80))
        if done:
            return bytes(out)


def _number(x: float) -> bytes:
    return b"\x44" + struct.pack("<d", x)


def _get(i: int) -> bytes:
    return b"\x20" + _unsigned(i)


def _section(code: int, items: list[bytes]) -> bytes:
    body = _unsigned(len(items)) + b"".join(items)
    return bytes([code]) + _unsigned(len(body)) + body


def _text(s: str) -> bytes:
    return _unsigned(len(s)) + s.encode()


class _Function:
    """One C function of a kind: ``outputs`` maps the number of an argument (an
    array to write to) to the nodes that go there, ``places`` a node's text
    (``"u[3]"``) to the (argument, index) it is read from."""

    def __init__(self, kind: Any, params: int, outputs: dict[int, list[int]],
                 places: dict[int, tuple[int, int]], add: bool, calls: dict[str, int]) -> None:
        self.s, self.places, self.calls = kind.graph, places, calls
        self.count, self.locals = params, bytearray()
        self.held: dict[int, tuple[int, bool]] = {}      # node -> local, and is it a test
        self.code = bytearray()
        s = self.s
        targets = [a for nodes in outputs.values() for a in nodes]
        need = sorted(self._needed(targets))
        uses = Counter(b for a in need if a not in places for b in s.nodes[a][1:])
        uses.update(targets)
        uses.update(s.nodes[a][1] for a in need if s.nodes[a][0] == _SIGN)   # (written twice)
        depth: dict[int, int] = {}
        for a in need:              # what is used more than once is kept
            x = () if a in places else s.nodes[a][1:]
            depth[a] = 1 + max((depth[b] for b in x if b not in self.held), default=0)
            if (uses[a] > 1 or depth[a] > 100) and s.known(a) is None and s.nodes[a][0] != HELD:
                test = self._is_test(a)
                self.code += self._test(a) if test else self._value(a)
                self.held[a] = self._local(_I32 if test else _F64), test
                self.code += b"\x21" + _unsigned(self.held[a][0])
        for to, nodes in outputs.items():
            for i, a in enumerate(nodes):
                if add and s.known(a) == 0.0:
                    continue
                self.code += _get(to)
                if add:
                    self.code += self._load(to, i) + self._value(a) + b"\xa0"
                else:
                    self.code += self._value(a)
                self.code += b"\x39\x03" + _unsigned(8 * i)

    def _needed(self, targets: list[int]) -> set[int]:
        need, stack = set(), list(targets)
        while stack:
            a = stack.pop()
            if a not in need:
                need.add(a)
                if a not in self.places:
                    stack.extend(self.s.nodes[a][1:])
        return need

    def _local(self, kind: int) -> int:
        self.locals.append(kind)
        self.count += 1
        return self.count - 1

    def _load(self, at: int, i: int) -> bytes:
        return _get(at) + b"\x2b\x03" + _unsigned(8 * i)

    def _is_test(self, a: int) -> bool:
        head = self.s.nodes[a][0]
        return a not in self.places and (
            head in _TESTS or head in _JOINS or head in _PAIRS or head in (_IS, _IS_NOT, _FINITE))

    def _test(self, a: int) -> bytes:
        """Code for whether a value is not zero, as an i32."""
        if a in self.held:
            at, test = self.held[a]
            return _get(at) if test else _get(at) + _number(0.0) + _ORDER["!="]
        if not self._is_test(a):
            return self._value(a) + _number(0.0) + _ORDER["!="]
        head, *x = self.s.nodes[a]
        if head in _TESTS:
            return self._value(x[0]) + self._value(x[1]) + _TESTS[head]
        if head in _JOINS:
            return self._test(x[0]) + self._test(x[1]) + _JOINS[head]
        if head in _PAIRS:
            order, join = _PAIRS[head]
            return (self._value(x[0]) + self._value(x[1]) + order
                    + self._value(x[2]) + self._value(x[3]) + order + join)
        if head == _FINITE:
            return self._value(x[0]) + _ABS + _number(float("inf")) + _ORDER["<"]
        return self._test(x[0]) + (_NOT if head == _IS_NOT else b"")

    def _value(self, a: int) -> bytes:
        s, known = self.s, self.s.known(a)
        if known is not None:
            return _number(known)
        if a in self.held:
            at, test = self.held[a]
            return _get(at) + (_TO_F64 if test else b"")
        if a in self.places:
            return self._load(*self.places[a])
        if self._is_test(a):
            return self._test(a) + _TO_F64
        head, *x = s.nodes[a]
        if head == HELD:
            return self._value(x[0])
        if head in _BINARY:
            return self._value(x[0]) + self._value(x[1]) + _BINARY[head]
        if head in _UNARY:
            return self._value(x[0]) + _UNARY[head]
        if head == _SELECT:
            return self._value(x[1]) + self._value(x[2]) + self._test(x[0]) + _CHOOSE
        if head in _CALLS:
            return b"".join(map(self._value, x)) + self._call(_CALLS[head])
        if head == _SIGN:
            v = self._value(x[0])
            return (v + _number(0.0) + _ORDER[">"] + v + _number(0.0) + _ORDER["<"]
                    + b"\x6b" + _TO_F64)
        if head == _LOGISTIC:
            return (_number(1.0) + _number(1.0) + self._value(x[0]) + _NEG + self._call("exp")
                    + b"\xa0\xa3")
        if head == _ROOT_OF_ONE:
            return _number(1.0) + self._value(x[0]) + _SQRT + b"\xa3"
        if head == _HALF_LOG:
            return _number(0.5) + self._value(x[0]) + self._call("log") + b"\xa2"
        raise Unavailable(f"{head} in WebAssembly")

    def _call(self, name: str) -> bytes:
        return b"\x10" + _unsigned(self.calls.setdefault(name, len(self.calls)))

    def body(self) -> bytes:
        runs: list[list[int]] = []
        for kind in self.locals:
            if runs and runs[-1][1] == kind:
                runs[-1][0] += 1
            else:
                runs.append([1, kind])
        out = (_unsigned(len(runs)) + b"".join(_unsigned(n) + bytes([k]) for n, k in runs)
               + bytes(self.code) + _END)
        return _unsigned(len(out)) + out


def module(kind: Any) -> tuple[bytes, list[str]]:
    """A kind's functions as a WebAssembly module, which imports memory and
    mathematical functions from ``core``; and their names, in the order of
    ``pf_kind`` (empty where there is none)."""
    s, o = kind.graph, kind.out
    index = s.index

    def places(**arrays: tuple[int, list[int]]) -> dict[int, tuple[int, int]]:
        """Where nodes are read: name=(argument, node of each element)."""
        return {a: (at, i) for at, nodes in arrays.values() for i, a in enumerate(nodes)}

    def named(name: str, n: int) -> list[int]:
        """Those of the inputs ``name[0]`` ... that the graph has."""
        return [index.get((f"{name}[{i}]",), -1 - i) for i in range(n)]

    kept = sorted(kind.slot, key=kind.slot.get)
    p = named("p", kind.np)
    unknown = [a for a, _ in sorted(kind._u.items(), key=lambda e: e[1])]
    z = [unknown[i] for i in kind.z]
    t = named("t", 1 + kind.nw)
    at = {"c": (1, kept), "t": (2, t)}
    calls: dict[str, int] = {}
    wanted = {
        "setup": (2, {1: kept}, places(p=(0, p)), False),
        "stamp": (4, {1: o["stamp_g"], 2: o["stamp_q"], 3: o["stamp_b"]}, places(p=(0, p)), False),
        "drive": (3, {2: o["drive"]}, places(c=(0, kept), t=(1, t)), False) if kind.t else None,
        "eval": (5, {3: o["f"], 4: o["q"]}, places(u=(0, z), **at), False) if kind.r else None,
        "slope": (7, {3: o["f"], 4: o["q"], 5: o["df"], 6: o["dq"]},
                  places(u=(0, z), **at), False) if kind.r else None,
        "grad": (6, {5: o["grad"]},
                 places(u=(0, unknown), lf=(3, named("lf", kind.nu)),
                        lq=(4, named("lq", kind.nu)), **at), True) if kind.np else None,
    }
    functions = [(name, w[0], _Function(kind, *w, calls)) for name, w in wanted.items() if w]
    types = [b"\x60" + _unsigned(n) + bytes([_I32] * n) + b"\0" for n in range(8)]
    types += [b"\x60" + _unsigned(n) + bytes([_F64] * n) + b"\x01" + bytes([_F64])
              for n in (1, 2)]
    imports = [_text("core") + _text("memory") + b"\x02\x00\x00"]
    imports += [_text("core") + _text(name) + b"\0" + _unsigned(7 + MATH[name]) for name in calls]
    parts = [
        _section(1, types), _section(2, imports),
        _section(3, [_unsigned(n) for _, n, _ in functions]),
        _section(7, [_text(name) + b"\0" + _unsigned(len(calls) + i)
                     for i, (name, _, _) in enumerate(functions)]),
        _section(10, [f.body() for _, _, f in functions])]
    return (b"\0asm\x01\0\0\0" + b"".join(parts),
            [name if w else "" for name, w in wanted.items()])


# ---------------------------------------------------------------------------
# the running engine
# ---------------------------------------------------------------------------
class WasmLibrary:
    """:class:`~photonflux.engine.library.Library` for the engine that the
    JavaScript object ``host`` runs (``web/engine.js``)."""

    def __init__(self, host: Any) -> None:
        self.host = host
        self._at: dict[int, tuple[Any, int]] = {}

    def add(self, kinds: list) -> "WasmLibrary":
        for k in kinds:
            if id(k) not in self._at:
                self._at[id(k)] = k, self._load(k)       # (k too: its id stays its own)
        return self

    def position(self, kind: Any) -> int:
        return self._at[id(kind)][1]

    def _load(self, k: Any) -> int:
        code, names = module(k)
        tables = [k.z, k.r, [x for e in k.g for x in e], [x for e in k.c for x in e],
                  k.b, k.t, [x for e in k.s for x in e]]
        sizes = [k.np, k.nc, k.nu, len(k.z), len(k.r), k.nw, len(k.g), len(k.c), len(k.b),
                 len(k.t), len(k.s)]
        ints = np.array([*sizes, *map(len, tables), *(x for v in tables for x in v)], np.int32)
        return int(self.host.add(np.frombuffer(code, np.uint8), ints, ",".join(names)))

    def call(self, name: str, *args: Any) -> Any:
        for a in args:
            if isinstance(a, np.ndarray) and not a.flags.c_contiguous:
                raise TypeError("the engine takes contiguous arrays")
        # (a NumPy scalar would arrive as an array of one)
        return self.host.call(name, *(a.item() if isinstance(a, np.generic) else a
                                      for a in args))


# what the core exports beside the functions of Library.signatures
_EXTRA = """
#include <math.h>
#include <stdlib.h>
void *pf_kinds[%d];
int pf_kind_count = %d;
#define E(name) __attribute__((export_name(name)))
E("malloc") void *x_malloc(size_t n) { return malloc(n); }
E("free") void x_free(void *p) { free(p); }
E("kinds") void **x_kinds(void) { return pf_kinds; }
"""
MOST_KINDS = 4096


def build_core(out: Path, zig: list[str]) -> None:
    """Compile the C core to WebAssembly with zig's C compiler."""
    extra = _EXTRA % (MOST_KINDS, MOST_KINDS) + "\n".join(
        f'E("{f}") double x_{f}({", ".join(f"double {v}" for v in "ab"[:n])}) '
        f'{{ return {f}({", ".join("ab"[:n])}); }}' for f, n in MATH.items())
    flags = ["-target", "wasm32-wasi", "-std=gnu11", "-O3", "-msimd128", "-fno-math-errno",
             "-fno-trapping-math", "-ffp-contract=off", "-w"]
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in core_files().items():
            Path(tmp, name).write_text(text)
        Path(tmp, "extra.c").write_text(extra)
        objects = []
        for name in ("core.c", "ring.c", "extra.c"):     # (apart: the table is filled later)
            objects.append(str(Path(tmp, name + ".o")))
            run_compiler([*zig, "cc", *flags, "-c", str(Path(tmp, name)), "-o", objects[-1]])
        run_compiler([*zig, "cc", *flags[:2], *objects, "-o", str(out), "-mexec-model=reactor",
                      "-Wl,--export-table", "-Wl,--growable-table", "-Wl,-s",
                      *(f"-Wl,--export={name}" for name in Library.signatures)])
