"""circulax bridge: Verilog-A models and SKY130 PDK transistors as JAX components.

Two entry points, both returning circulax ``CircuitComponent`` classes built by
`bosdi <https://pypi.org/project/bosdi/>`_ (``pip install circulax[verilog-a]``)
from real Verilog-A:

  ``cx.va("photodiode")``
      any ``models/*.va`` compiled straight to a differentiable JAX component.
      Same physics as the ngspice/OSDI path, but ``jax.grad`` works through it.

  ``cx.sky130_fet("nfet_01v8", w=1.0, l=0.15)``
      a real SKY130 PDK transistor. The volare model card is resolved by
      ngspice itself (``.lib`` + bin selection + `{expression}` evaluation via
      ``showmod``); the BSIM4.8 Verilog-A is compiled to an OSDI binary by the
      cdaunt openvaf fork (``bin/openvaf-ir``) and evaluated natively inside
      circulax's Newton loop: the same physics ngspice would run, exact to the
      card. Not differentiable through the FET's own parameters (the photonics
      still are).

Everything is content-hash cached under ``models/__jax__/``.

Physics note: ngspice solves sky130 with its builtin BSIM4v5 (the cards say
``version=4.5``); this bridge feeds the same card to a BSIM4.8 implementation,
so small version-skew differences vs ngspice-with-sky130 are expected. The
unit tests pin the agreement envelope.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import toolchain, va_hier

__all__ = ["va", "sky130_fet", "sky130_card", "cw_laser", "mzm", "attenuator",
           "terminator",
           "field_to_ri", "ri_to_field",
           "directional_coupler", "ring_phase_shifter", "cavity_mode",
           "ring_cmt_rates", "ring_modulator", "RingModulatorParts"]

CACHE_DIR = toolchain.CACHE_DIR
BSIM4_VA = toolchain.REPO / "vendor" / "BSIM4" / "bsim4.va"


# ---------------------------------------------------------------------------
# generic .va -> circulax component
# ---------------------------------------------------------------------------

def va(
    name: str | Path,
    *,
    models_dir: str | Path | None = None,
    differentiable_params: tuple[str, ...] | None = None,
    static_params: dict[str, float] | None = None,
    class_name: str | None = None,
):
    """Compile ``models/<name>.va`` into a circulax component class (cached).

    ``differentiable_params=None`` (default) keeps *every* parameter a JAX
    leaf so ``jax.grad`` works through it; pass a tuple to restrict (faster),
    or ``()`` to fold all parameters as compile-time constants.
    """
    src = Path(name)
    if src.suffix != ".va":
        base = Path(models_dir) if models_dir else toolchain.MODELS_DIR
        stem = Path(name).name
        src = base / f"{stem}.va"
        if not src.exists():
            # models/ groups sources into convention subfolders
            # (optical_power/, optical_field/, util/); resolve by bare name,
            # never into the __jax__ cache (flattened sources live there).
            src = next(iter(sorted(p for p in base.glob(f"**/{stem}.va")
                                   if "__jax__" not in p.parts)), src)
    if not src.exists():
        raise FileNotFoundError(src)
    # hierarchical models (ring_mod.va instantiating its CMT sub-components)
    # are flattened source-level first: openvaf parses child instances but
    # silently drops their physics, so it must only ever see flat modules.
    search = Path(models_dir) if models_dir else toolchain.MODELS_DIR
    flat = va_hier.flatten_file(src, search, CACHE_DIR / "flat")
    if flat is not None:
        src = flat
    _check_va_support(src)
    cls = class_name or _camel(src.stem)
    return _lower_cached(src, cls, static_params or {}, differentiable_params)


# ---------------------------------------------------------------------------
# photonic sources & modulators (coherent-field convention)
# ---------------------------------------------------------------------------
#
# Policy: the only lasers in this environment are CW lasers — parameterised by
# wavelength and power, emitting a constant field E = sqrt(P)·e^{j·phase}.
# Modulation is done by modulators (MZM below), never inside the laser.
# Fields are baseband envelopes at the laser wavelength; ``wavelength_nm``
# does not change E itself but must match the ``wavelength_nm`` fed to the
# dispersive passives (circulax's OpticalWaveguide, Grating, ...).

_COMPONENT_CACHE: dict[str, Any] = {}


def cw_laser():
    """The CW laser: ``settings = {"wavelength_nm", "power", "phase",
    "ref_wavelength_nm"}``.

    Two-terminal field source (ports ``p1``/``p2``, ground ``p2``): enforces
    ``E = sqrt(power) * exp(j*phase)`` across its ports, like an ideal voltage
    source. ``power`` in watts, ``wavelength_nm`` in nanometres.

    Multi-carrier (WDM) support: fields are baseband envelopes. With a single
    carrier the envelope is at the laser wavelength and is constant. To carry
    several wavelengths on one shared node (a DWDM bus) they must live in a
    *common* baseband frame rotating at a reference optical frequency. Set
    ``ref_wavelength_nm`` to that shared reference and the laser emits its true
    tone in that frame,

        E(t) = sqrt(power) * exp(j*(2*pi*f_off*t + phase)),
        f_off = c*(1/wavelength - 1/ref_wavelength),

    so lasers at different wavelengths appear as distinct tones that coexist
    and beat on the bus. ``ref_wavelength_nm = 0`` (default) keeps the legacy
    single-carrier behaviour (constant field, no offset).

    Sign convention: the engineering carrier ``e^{+j*w0*t}`` that circulax's
    waveguides (``e^{-j*phi}``, delay ``e^{-j*w*tau}``) and the fibre models
    use, so a laser blue of the reference (higher optical frequency) sits at
    ``f_off > 0``. Every optical model follows it: a ring set to ``lambda_nm =
    ref_wavelength_nm`` with its resonance at ``wavelength`` sees this tone on
    resonance, and a fibre delays and disperses it with the right sign.
    """
    if "cw_laser" in _COMPONENT_CACHE:
        return _COMPONENT_CACHE["cw_laser"]
    import jax.numpy as jnp
    from circulax.components.base_component import Signals, States, source

    c0 = 299792458.0

    @source(ports=("p1", "p2"), states=("i_src",))
    def CWLaser(
        signals: Signals,
        s: States,
        t: float,
        wavelength_nm: float = 1310.0,
        power: float = 1e-3,
        phase: float = 0.0,
        ref_wavelength_nm: float = 0.0,
    ) -> tuple[dict, dict]:
        # baseband tone offset; when ref<=0 the reference collapses to the
        # laser's own wavelength -> w_off = 0 (legacy single-carrier). Select
        # the (never-zero) reference before dividing so the dry-run's plain
        # Python floats don't hit 1/0.
        ref_safe = jnp.where(ref_wavelength_nm > 0.0,
                             ref_wavelength_nm, wavelength_nm)
        w_off = 2.0 * jnp.pi * c0 * (1.0 / (wavelength_nm * 1e-9)
                                     - 1.0 / (ref_safe * 1e-9))
        field = jnp.sqrt(power) * jnp.exp(1j * (w_off * t + phase))
        constraint = (signals.p1 - signals.p2) - field
        return {"p1": s.i_src, "p2": -s.i_src, "i_src": constraint}, {}

    _COMPONENT_CACHE["cw_laser"] = CWLaser
    return CWLaser


def mzm():
    """Mach-Zehnder modulator, coherent-field twin of ``models/optical_power/mzm.va``.

    Optical 2-port (``pin``/``pout``, S-matrix element like circulax's
    OpticalWaveguide) with differential drive electrodes (``vp``/``vn``).
    Intensity transfer matches the VA model:

        T(V) = IL * (0.5 + 0.5*eta*cos(pi*(V + vbias)/vpi)),  eta = (ER-1)/(ER+1)

    and the field transmission is ``t = sqrt(T)``. ``cel`` puts the electrode
    capacitance on the drive so a transistor driver sees a real load. The
    drive voltage is read as the real part of the (complex-assembled)
    electrical nodes — non-holomorphic like the |E|^2 photodiode, which the
    real-2N solver differentiates correctly.
    """
    if "mzm" in _COMPONENT_CACHE:
        return _COMPONENT_CACHE["mzm"]
    import jax.numpy as jnp
    from circulax.components.base_component import Signals, States, component
    from circulax.s_transforms import s_to_y

    @component(ports=("pin", "pout", "vp", "vn"))
    def MZModulator(
        signals: Signals,
        s: States,
        vpi: float = 3.0,        # half-wave voltage [V]
        vbias: float = 0.0,      # built-in bias offset [V]
        il_db: float = 3.0,      # excess insertion loss [dB]
        er_db: float = 20.0,     # extinction ratio [dB]
        cel: float = 50e-15,     # electrode capacitance [F]
    ) -> tuple[dict, dict]:
        il = 10.0 ** (-il_db / 10.0)
        er = 10.0 ** (er_db / 10.0)
        eta = (er - 1.0) / (er + 1.0)
        vd = (signals.vp - signals.vn).real
        trans = il * (0.5 + 0.5 * eta * jnp.cos(jnp.pi * (vd + vbias) / vpi))
        t = jnp.sqrt(trans)

        S = jnp.array([[0.0 * t, t], [t, 0.0 * t]], dtype=jnp.complex128)
        Y = s_to_y(S)
        v_vec = jnp.array([signals.pin, signals.pout], dtype=jnp.complex128)
        i_vec = Y @ v_vec

        f = {"pin": i_vec[0], "pout": i_vec[1], "vp": 0.0, "vn": 0.0}
        q_el = cel * (signals.vp - signals.vn)
        q = {"vp": q_el, "vn": -q_el}
        return f, q

    _COMPONENT_CACHE["mzm"] = MZModulator
    return MZModulator


def attenuator():
    """Matched optical attenuator: ``settings = {"atten_db"}``.

    Reflectionless field 2-port (ports ``p1``/``p2``), S = [[0, a], [a, 0]]
    with a = 10^(-atten_db/20): optical power drops by ``atten_db`` in either
    direction.
    """
    if "attenuator" in _COMPONENT_CACHE:
        return _COMPONENT_CACHE["attenuator"]
    import jax.numpy as jnp
    from circulax.components.base_component import Signals, States, component
    from circulax.s_transforms import s_to_y

    @component(ports=("p1", "p2"))
    def OptAtten(signals: Signals, s: States,
                 atten_db: float = 3.0) -> tuple[dict, dict]:
        a = 10.0 ** (-jnp.abs(atten_db) / 20.0)
        S = jnp.array([[0j, a + 0j], [a + 0j, 0j]], dtype=jnp.complex128)
        v = jnp.array([signals.p1, signals.p2], dtype=jnp.complex128)
        iv = s_to_y(S) @ v
        return {"p1": iv[0], "p2": iv[1]}, {}

    _COMPONENT_CACHE["attenuator"] = OptAtten
    return OptAtten


def terminator():
    """Optical terminator with finite return loss: ``settings =
    {"return_loss_db"}``.

    One-port (``p1``) with S11 = r = 10^(-RL/20): nodal admittance
    Y = (1-r)/(1+r) (r = 0 is the matched absorber, i = E). Terminate every
    otherwise-open optical port -- an open port reflects like an open line.
    """
    if "terminator" in _COMPONENT_CACHE:
        return _COMPONENT_CACHE["terminator"]
    from circulax.components.base_component import Signals, States, component
    import jax.numpy as jnp

    @component(ports=("p1",))
    def OptTerm(signals: Signals, s: States,
                return_loss_db: float = 50.0) -> tuple[dict, dict]:
        r = 10.0 ** (-jnp.abs(return_loss_db) / 20.0)
        return {"p1": (1.0 - r) / (1.0 + r) * signals.p1}, {}

    _COMPONENT_CACHE["terminator"] = OptTerm
    return OptTerm


def field_to_ri():
    """Adapter: complex field node -> (re, im) real node pair.

    The repo's coherent Verilog-A models (``ring_mod.va``, ``soa.va``, ...)
    carry complex fields as Ereal/Eimag node *pairs*, while circulax's optical
    nodes are single complex unknowns. This tap enforces ``V(re) = Re(V(c))``
    and ``V(im) = Im(V(c))`` (drawing nothing from ``c``), so a VA model's
    re/im inputs can read a circulax field. Pair with :func:`ri_to_field` on
    the model's output side.
    """
    if "field_to_ri" in _COMPONENT_CACHE:
        return _COMPONENT_CACHE["field_to_ri"]
    from circulax.components.base_component import Signals, States, component

    @component(ports=("c", "re", "im"), states=("i_re", "i_im"))
    def FieldToRI(signals: Signals, s: States) -> tuple[dict, dict]:
        return {
            "c": 0.0,
            "re": s.i_re,
            "im": s.i_im,
            "i_re": signals.re - signals.c.real,
            "i_im": signals.im - signals.c.imag,
        }, {}

    _COMPONENT_CACHE["field_to_ri"] = FieldToRI
    return FieldToRI


def ri_to_field():
    """Adapter: (re, im) real node pair -> complex field node.

    Enforces ``V(c) = V(re) + j*V(im)`` (reading re/im at high impedance);
    the branch state supplies whatever current the complex-side load draws.
    Inverse of :func:`field_to_ri`.
    """
    if "ri_to_field" in _COMPONENT_CACHE:
        return _COMPONENT_CACHE["ri_to_field"]
    from circulax.components.base_component import Signals, States, component

    @component(ports=("re", "im", "c"), states=("i_c",))
    def RIToField(signals: Signals, s: States) -> tuple[dict, dict]:
        return {
            "re": 0.0,
            "im": 0.0,
            "c": s.i_c,
            "i_c": signals.c - (signals.re.real + 1j * signals.im.real),
        }, {}

    _COMPONENT_CACHE["ri_to_field"] = RIToField
    return RIToField


# ---------------------------------------------------------------------------
# microring modulator, as temporal coupled-mode sub-components
# ---------------------------------------------------------------------------
#
# ``models/optical_field/ring_mod.va`` is a monolithic coupled-mode-theory (CMT)
# ring: one block that solves
#
#     dA/dt = (-1/tau - j*delta(V)) A + j*kappa^2 s_in ,   s_out = s_in + j*A
#
# with ``1/tau = 1/tau_i + 1/tau_e`` and ``delta = w_laser - w_res`` (the
# engineering ``e^{+j*w*t}`` convention, see :func:`cw_laser`). The same
# physics factors into three coherent-field building blocks that share one
# internal complex node — the circulating cavity field ``A`` — whose
# Kirchhoff sum on that node reproduces the ODE exactly (verified to machine
# precision against ring_mod.va in ``tests/test_ring_decomposition.py`` and
# ``examples/eo_comb.py``):
#
#   * :func:`directional_coupler` — the bus<->ring point coupler: couples the
#     input into the cavity mode (external rate 1/tau_e) and taps the through
#     port ``s_out = s_in + j*A``;
#   * :func:`ring_phase_shifter` — the intracavity depletion phase shifter: the
#     electrode voltage sets the cavity detuning ``delta(V)`` (the electro-optic
#     drive). NB this is the *cavity-detuning* element, distinct from the
#     memoryless field-rotating ``models/optical_field/phase_shifter.va``;
#   * :func:`cavity_mode` — the ring loop itself: the circulating field's energy
#     storage (``d/dt``, i.e. the photon lifetime) plus its round-trip loss
#     (rate 1/tau_i).
#
# Why sub-components and not a literal coupler + waveguide feedback loop: the
# coherent-field primitives are memoryless (an optical S-matrix has no delay),
# so a physical loop would be algebraic and would model only the adiabatic,
# lifetime-free ring; localising the round trip into the cavity-mode storage
# element is what keeps the photon-lifetime dynamics. :func:`ring_modulator`
# wires the three into a drop-in coherent-field twin of ring_mod.va.
#
# ring_mod.va itself is assembled the same way in Verilog-A — a hierarchical
# module instantiating directional_coupler.va + ring_phase_shifter.va +
# ring_waveguide.va (flattened source-level by ``va_hier`` before lowering;
# tests/test_va_hier.py pins netlist-composed .va sub-components == the
# flattened ring).

_C0 = 299792458.0  # speed of light [m/s]


def directional_coupler():
    """Bus<->ring point coupler (coherent-field CMT sub-component).

    ``settings = {"inv_tau_e"}`` — the external (amplitude) decay rate
    ``1/tau_e = kappa2/(2*T_rt)`` set by the bus power coupling. Couples the
    bus input into the shared cavity node ``a`` and taps the through port:

        contributes  a/tau_e - j*kappa^2 s_in  to the cavity node ``a``,
        drives       s_out = s_in + j*a        on the through port.

    For a lossless point coupler energy conservation fixes ``kappa^2 =
    2/tau_e``, so the single rate ``inv_tau_e`` sets both the coupling loss and
    the drive/output strength. Ports: ``sin`` (bus input — an ideal tap that
    draws nothing), ``sout`` (through output, driven), ``a`` (shared cavity
    field, joined to the phase shifter and cavity mode).
    """
    if "directional_coupler" in _COMPONENT_CACHE:
        return _COMPONENT_CACHE["directional_coupler"]
    from circulax.components.base_component import Signals, States, component

    @component(ports=("sin", "sout", "a"), states=("i_out",))
    def DirectionalCoupler(
        signals: Signals, s: States, inv_tau_e: float = 1.0,
    ) -> tuple[dict, dict]:
        krate = 2.0 * inv_tau_e                      # kappa^2 (lossless coupler)
        return {
            "sin": 0.0,                              # ideal input tap
            "a": inv_tau_e * signals.a - 1j * krate * signals.sin,
            "sout": s.i_out,
            "i_out": signals.sout - (signals.sin + 1j * signals.a),
        }, {}

    _COMPONENT_CACHE["directional_coupler"] = DirectionalCoupler
    return DirectionalCoupler


def ring_phase_shifter():
    """Intracavity electro-optic phase shifter (cavity-detuning sub-component).

    ``settings = {"lambda_nm", "lambda_res_nm", "dl_dv_pm", "cj", "rleak"}``.
    The depletion electrode moves the resonance linearly,
    ``lambda_res(V) = lambda_res_nm + dl_dv_pm*V``, i.e. it sets the CMT
    detuning

        delta(V) = 2*pi*c*(1/lambda_nm - 1/lambda_res(V))

    and contributes ``+j*delta(V)*a`` to the shared cavity node ``a`` (so
    ``da/dt`` gains ``-j*delta*a``) — the same electro-optic map as
    ring_mod.va. Ports: ``a`` (shared cavity field),
    ``vp``/``vn`` (differential electrode). The electrode presents junction
    capacitance ``cj`` plus leakage ``rleak`` — the load a real driver sees.

    This is the ring's *cavity-detuning* phase shifter (it modulates the
    resonance of a stored mode); the standalone
    ``models/optical_field/phase_shifter.va`` is the memoryless field rotator
    ``E_out = e^{j*phi} E_in``. Both are "EO phase shifters"; only this one
    lives inside a cavity.
    """
    if "ring_phase_shifter" in _COMPONENT_CACHE:
        return _COMPONENT_CACHE["ring_phase_shifter"]
    import jax.numpy as jnp
    from circulax.components.base_component import Signals, States, component

    @component(ports=("a", "vp", "vn"))
    def RingPhaseShifter(
        signals: Signals, s: States,
        lambda_nm: float = 1310.0,
        lambda_res_nm: float = 1310.0,
        dl_dv_pm: float = 45.0,
        cj: float = 0.0,
        rleak: float = 1e8,
    ) -> tuple[dict, dict]:
        v = (signals.vp - signals.vn).real
        lam_res = lambda_res_nm * 1e-9 + dl_dv_pm * 1e-12 * v
        delta = 2.0 * jnp.pi * _C0 * (1.0 / (lambda_nm * 1e-9) - 1.0 / lam_res)
        # electrode load: junction capacitance (reactive q) + leakage (resistive
        # f) — matches ring_mod.va's electrical port. Harmless under an ideal
        # drive (the source fixes V), so it never perturbs the optical output.
        gleak = (signals.vp - signals.vn) / rleak
        f = {"a": 1j * delta * signals.a, "vp": gleak, "vn": -gleak}
        q_el = cj * (signals.vp - signals.vn)
        return f, {"vp": q_el, "vn": -q_el}

    _COMPONENT_CACHE["ring_phase_shifter"] = RingPhaseShifter
    return RingPhaseShifter


def cavity_mode():
    """Ring-loop cavity mode (energy storage + round-trip loss sub-component).

    ``settings = {"inv_tau_i"}`` — the intrinsic (amplitude) decay rate
    ``1/tau_i = alpha*v_g/2`` from the round-trip propagation loss. Contributes
    ``dA/dt + a/tau_i`` to the shared cavity node ``a``: the ``d/dt`` is the
    photon storage (the photon lifetime), ``a/tau_i`` the round-trip loss. This
    is the element that localises the round trip, so the ring keeps its
    photon-lifetime dynamics instead of collapsing to the adiabatic limit.
    Single port ``a`` (the shared cavity field).
    """
    if "cavity_mode" in _COMPONENT_CACHE:
        return _COMPONENT_CACHE["cavity_mode"]
    from circulax.components.base_component import Signals, States, component

    @component(ports=("a",))
    def CavityMode(
        signals: Signals, s: States, inv_tau_i: float = 1.0,
    ) -> tuple[dict, dict]:
        return {"a": inv_tau_i * signals.a}, {"a": signals.a}

    _COMPONENT_CACHE["cavity_mode"] = CavityMode
    return CavityMode


@dataclass
class RingModulatorParts:
    """A decomposed-microring netlist fragment, ready to stitch into a circuit.

    ``instances``/``connections``/``models`` are the ring-internal pieces (the
    coupler, intracavity phase shifter and cavity mode, joined on an internal
    cavity node). The terminal names ``sin``/``sout``/``vp``/``vn`` are the
    *external* nets the caller wires: bus input field, through-port output
    field, and the two electrode nodes. Merge the three dicts into the netlist
    and connect the four terminals, e.g.::

        ring = cx.ring_modulator(ring_settings)
        inst.update(ring.instances); mdl.update(ring.models)
        conn.update(ring.connections)
        conn["LAS,p1"] = ring.sin
        conn[ring.sout] = "TERM,c"
        conn["VDRV,p1"] = ring.vp
        conn["GND,p1"] = (ring.vn, ...)
    """

    instances: dict
    connections: dict
    models: dict
    sin: str
    sout: str
    vp: str
    vn: str


def ring_cmt_rates(
    *,
    radius_um: float = 7.5,
    n_g: float = 4.0,
    loss_db_m: float = 7000.0,
    kappa2: float = 0.10,
    kappa2_drop: float = 0.0,
    cj_ff_um: float = 0.5,
) -> dict[str, float]:
    """Device geometry -> CMT decay rates, exactly as ring_mod.va derives them.

    Returns ``{"inv_tau_e", "inv_tau_i", "cj"}``::

        circ = 2*pi*R,  v_g = c/n_g,  T_rt = circ/v_g
        1/tau_i = loss*ln(10)/10 * v_g/2      (round-trip loss)
                  + kappa2_drop/(2*T_rt)      (drop bus, if any)
        1/tau_e = kappa2/(2*T_rt)             (bus coupling)
        cj      = cj_ff_um * (2*pi*R[um]) fF  (junction capacitance)

    so a ring assembled by :func:`ring_modulator` reproduces the monolithic
    model driven by the same physical parameters.
    """
    import math

    circ = 2.0 * math.pi * radius_um * 1e-6
    v_g = _C0 / n_g
    t_rt = circ / v_g
    alpha = loss_db_m * math.log(10.0) / 10.0
    return {
        "inv_tau_e": kappa2 / (2.0 * t_rt),
        "inv_tau_i": alpha * v_g / 2.0 + kappa2_drop / (2.0 * t_rt),
        "cj": cj_ff_um * 1e-15 * 2.0 * math.pi * radius_um,
    }


def ring_modulator(settings: dict | None = None, *,
                   prefix: str = "RING") -> RingModulatorParts:
    """Microring modulator built from its coherent-field sub-components.

    A drop-in coherent-field twin of ``models/optical_field/ring_mod.va``: it
    accepts the *same* physical parameters and wires :func:`directional_coupler`
    + :func:`ring_phase_shifter` + :func:`cavity_mode` into a ring whose
    through-port field reproduces the monolithic model to machine precision
    (see ``tests/test_ring_decomposition.py``). ``settings`` mirrors
    ring_mod.va::

        lambda_nm, lambda_res_nm, radius_um, n_g, loss_db_m, kappa2,
        kappa2_drop, dl_dv_pm, cj_ff_um, rleak

    (``n_eff`` is accepted and ignored, exactly as in the aligned single-mode
    ring_mod.va — the thermal tuner fixes which cold mode is on the grid.)
    Returns a :class:`RingModulatorParts` fragment; connect its ``sin`` to the
    bus field, ``sout`` to the next stage, and ``vp``/``vn`` to the drive.
    Instances are namespaced by ``prefix`` so several rings can coexist.
    """
    p = dict(settings or {})
    rates = ring_cmt_rates(
        radius_um=p.get("radius_um", 7.5),
        n_g=p.get("n_g", 4.0),
        loss_db_m=p.get("loss_db_m", 7000.0),
        kappa2=p.get("kappa2", 0.10),
        kappa2_drop=p.get("kappa2_drop", 0.0),
        cj_ff_um=p.get("cj_ff_um", 0.5),
    )
    cpl, ps, cav = f"{prefix}_CPL", f"{prefix}_PS", f"{prefix}_CAV"
    return RingModulatorParts(
        instances={
            cpl: {"component": "ring_coupler",
                  "settings": {"inv_tau_e": rates["inv_tau_e"]}},
            ps: {"component": "ring_phaseshifter",
                 "settings": {"lambda_nm": p.get("lambda_nm", 1310.0),
                              "lambda_res_nm": p.get("lambda_res_nm", 1310.0),
                              "dl_dv_pm": p.get("dl_dv_pm", 45.0),
                              "cj": rates["cj"],
                              "rleak": p.get("rleak", 1e8)}},
            cav: {"component": "ring_cavity",
                  "settings": {"inv_tau_i": rates["inv_tau_i"]}},
        },
        # the coupler, phase shifter and cavity share one internal cavity node
        connections={f"{cpl},a": (f"{ps},a", f"{cav},a")},
        models={"ring_coupler": directional_coupler(),
                "ring_phaseshifter": ring_phase_shifter(),
                "ring_cavity": cavity_mode()},
        sin=f"{cpl},sin", sout=f"{cpl},sout", vp=f"{ps},vp", vn=f"{ps},vn",
    )


# ---------------------------------------------------------------------------
# SKY130 FETs
# ---------------------------------------------------------------------------

_SHOWMOD_RE = re.compile(r"^\s*([a-z0-9_]+)\s+(-?[0-9][0-9.eE+-]*)\s*$")


def parse_showmod(lines: list[str], device_ref: str) -> dict[str, float]:
    """``showmod <ref> : all`` output -> BSIM4 card dict.

    ngspice reports ``tnom`` in Kelvin; the Verilog-A parameter is Celsius, so
    it is converted here. Values carry showmod's 6 significant digits.
    """
    card: dict[str, float] = {}
    for line in lines:
        m = _SHOWMOD_RE.match(line)
        if not m:
            continue
        try:
            card[m.group(1)] = float(m.group(2))
        except ValueError:
            continue
    if "vth0" not in card or "toxe" not in card:
        raise RuntimeError(
            f"showmod extraction for {device_ref} came back without BSIM4 "
            f"params ({len(card)} values); transcript tail: {lines[-5:]}"
        )
    if "tnom" in card:
        card["tnom"] -= 273.15
    return card


def _showmod_card(netlist: str, device_ref: str, cache_name: str) -> dict[str, float]:
    """Load ``netlist``, ``showmod device_ref : all``, parse to a dict (cached)."""
    cache = CACHE_DIR / cache_name
    if cache.exists():
        return json.loads(cache.read_text())

    from ._ngspice import NgSpice

    ng = NgSpice.get()
    ng.load_netlist(netlist)
    ng.cmd("op")
    card = parse_showmod(ng.cmd(f"showmod {device_ref} : all", check=False),
                         device_ref)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(card, indent=0))
    return card


def sky130_card_cache(device: str, w: float, l: float,  # noqa: E741
                      corner: str = "tt") -> Path:
    """Cache file :func:`sky130_card` reads and writes for this geometry."""
    key = _hash(str(toolchain.sky130_lib()), device, corner, f"{w:.6g}", f"{l:.6g}")
    return CACHE_DIR / f"card_{device}_{corner}_{key}.json"


def sky130_card(device: str, w: float, l: float, corner: str = "tt") -> dict[str, float]:  # noqa: E741
    """The fully-resolved BSIM4 model card for a sky130 FET, as ngspice sees it.

    ``device`` is the short cell name (``nfet_01v8``, ``pfet_01v8``, ...);
    ``w``/``l`` are the sky130 subckt values in **um** and only matter for
    model-bin selection. ``corner`` is a SKY130 FET process corner (``tt``,
    ``ss``, ``ff``, ``sf``, ``fs``; see :mod:`photonflux.corners`). ngspice
    does all the heavy lifting: ``.lib`` stitching, ``{...}`` card
    expressions, and W/L bin selection; we read the result back with
    ``showmod``. Cached as JSON.
    """
    from .corners import check_corner

    check_corner(corner)
    return _showmod_card(
        f""".title sky130 card extraction
.lib {toolchain.sky130_lib().as_posix()} {corner}
Xm1 d g 0 0 sky130_fd_pr__{device} w={w} l={l}
Vd d 0 0
Vg g 0 0
.end
""",
        f"m.xm1.msky130_fd_pr__{device}",
        sky130_card_cache(device, w, l, corner).name,
    )


def sky130_fet(
    device: str,
    *,
    w: float,
    l: float,  # noqa: E741
    corner: str = "tt",
):
    """A real SKY130 transistor for circulax (cached).

    ``w``/``l`` in **um** (sky130 subckt convention). They select the model
    bin and become the instance geometry; per-instance overrides go through
    netlist ``settings`` in **meters** (``{"w": 2e-6}``) and must stay inside
    the same bin. Ports are ``("d", "g", "s", "b")``. ``corner`` selects the
    SKY130 process corner (``tt``/``ss``/``ff``/``sf``/``fs``, see
    :mod:`photonflux.corners`); each corner is its own card and descriptor.

    Returns an ``OsdiModelDescriptor`` — exact BSIM4.8 physics evaluated
    natively; pass it in ``models_map`` like any component.
    """
    card = sky130_card(device, w=w, l=l, corner=corner)
    return bsim4_component(card, pmos=device.startswith("p"), w=w, l=l)


def bsim4_component(card: dict[str, float], *, pmos: bool, w: float, l: float):  # noqa: E741
    """A BSIM4 model card at ``w``/``l`` (**um**) as a circulax component."""
    if not BSIM4_VA.exists():
        raise FileNotFoundError(
            f"{BSIM4_VA} not found — the BSIM4.8 Verilog-A source (cogenda "
            "VA-BSIM48 port) is vendored under vendor/BSIM4/"
        )
    params: dict[str, float] = {
        "type": -1.0 if pmos else 1.0,
        "w": w * 1e-6,
        "l": l * 1e-6,
        "nf": 1.0,
        "_ckt_gmin": 1e-12,
    }
    params.update(dict.fromkeys(
        ("ad", "as", "pd", "ps", "nrd", "nrs", "sa", "sb", "sd", "delvto"), 0.0
    ))
    # card values win; anything not given stays "not given" inside OSDI, which
    # runs the VA's own default resolution (exactly like ngspice's model setup)
    params.update({k: v for k, v in card.items() if not k.endswith("_max")})
    return osdi_device(_bsim4_osdi(), params, ("d", "g", "s", "b"))


def osdi_device(osdi_path: Path, params: dict[str, float], ports: tuple[str, ...]):
    """An OSDI compact model with ``params`` as its instance defaults (cached).

    Entries the model does not declare are dropped: simulator-side card keys
    such as ``version``, or ones ngspice reports but the Verilog-A lacks.
    """
    from bosdi.circulax.osdi_component import osdi_component

    cache_key = _hash(str(osdi_path), repr(ports), json.dumps(params, sort_keys=True))
    if cache_key in _OSDI_DESCRIPTORS:
        return _OSDI_DESCRIPTORS[cache_key]
    desc = osdi_component(osdi_path=str(osdi_path), ports=ports)
    known = {n.lower() for n in desc.param_names}
    desc.default_params = desc.make_instance(
        {"$mfactor": 1.0,  # one device in parallel
         **{k: v for k, v in params.items() if k.lower() in known}})
    _OSDI_DESCRIPTORS[cache_key] = desc
    return desc


_OSDI_DESCRIPTORS: dict[str, Any] = {}


def openvaf_ir_path() -> Path:
    """The cdaunt-fork openvaf binary (OSDI FET compilation, bosdi VA lowering).

    Override with ``PHOTONFLUX_OPENVAF_IR``. See ``toolchain.openvaf_ir_path``.
    """
    return toolchain.openvaf_ir_path()


def _require_openvaf(binary: Path) -> Path:
    if not binary.exists():
        raise FileNotFoundError(
            f"{binary} not found — Verilog-A models and SKY130 FETs need the "
            "cdaunt openvaf fork (github.com/cdaunt/OpenVAF). Build and "
            "install it in one step:\n"
            "    scripts/build-openvaf.sh\n"
            "then check the toolchain with `python -m photonflux doctor`. To "
            "use a binary elsewhere, set PHOTONFLUX_OPENVAF_IR to its path."
        )
    return binary


def _bsim4_osdi() -> Path:
    """Compile bsim4.va to OSDI with the fork binary (content-hash cached).
    The desktop app ships it prebuilt as bin/bsim4.osdi."""
    bundled = toolchain.REPO / "bin" / "bsim4.osdi"
    if bundled.is_file():
        return bundled
    return compile_osdi(BSIM4_VA)


def compile_osdi(va: Path, sources: tuple[Path, ...] = ()) -> Path:
    """Compile ``va`` to OSDI with the fork binary. The result is cached on the
    content of ``va`` and of ``sources``, the files it includes."""
    import subprocess
    from tempfile import TemporaryDirectory

    binary = _require_openvaf(openvaf_ir_path())
    key = _hash(va.read_text(), *(p.read_text() for p in sources),
                str(binary.stat().st_mtime_ns))
    out = CACHE_DIR / f"{va.stem}_{key}.osdi"
    if not out.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CACHE_DIR) as tmp:
            target = Path(tmp) / out.name
            proc = subprocess.run(
                [str(binary), str(va), "-o", str(target)],
                capture_output=True, text=True,
            )
            if proc.returncode or not target.exists():
                raise RuntimeError(
                    f"{binary.name} did not produce {out.name} (exit {proc.returncode}):\n"
                    f"{proc.stdout[-2000:]}{proc.stderr[-2000:]}"
                )
            target.replace(out)
    return out


# ---------------------------------------------------------------------------
# lowering + cache
# ---------------------------------------------------------------------------

def _camel(stem: str) -> str:
    return "".join(part.capitalize() for part in re.split(r"[^0-9a-zA-Z]+", stem) if part)


def _hash(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


_CODE_LINE_RE = re.compile(r"^\s*//.*$", re.M)


def _check_va_support(src: Path) -> None:
    """Fail fast (and clearly) on VA constructs the JAX lowering can't do.

    * ``absdelay()`` needs solver-side signal history that neither the bosdi
      lowering nor circulax's integrators provide — without this check it
      dies much later with a cryptic lowering error. Model transport delay as poles (mzm_tw's walk-off
      pole) or use the webapp's vector-fitted LTI blocks (channel/fiber_cd),
      which realise delay-like responses with state-space poles.
    * ``white_noise()``/``flicker_noise()`` parse, but openvaf's MIR keeps
      noise separate from the physics and bosdi drops it — the contribution
      silently vanishes. Warn so model authors know to use the webapp's
      transient-noise seeds / .noise analysis sources instead.
    """
    text = _CODE_LINE_RE.sub("", src.read_text())
    if re.search(r"\babsdelay\s*\(", text):
        raise NotImplementedError(
            f"{src.name}: absdelay() is not supported by the VA->JAX "
            "lowering (no signal history in the solvers). Approximate the "
            "delay with poles (see models/optical_power/mzm_tw.va) or use a vector-fitted "
            "LTI component (webapp channel / fiber_cd).")
    if re.search(r"\b(white_noise|flicker_noise)\s*\(", text):
        import warnings

        warnings.warn(
            f"{src.name}: white_noise()/flicker_noise() contributions are "
            "dropped by the VA->JAX lowering — declared noise will NOT "
            "appear in simulations. Use the webapp's transient noise seeds "
            "or the small-signal noise analysis sources instead.",
            stacklevel=3)


_VA_SCALE = {"T": 1e12, "G": 1e9, "M": 1e6, "K": 1e3, "k": 1e3,
             "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15,
             "a": 1e-18}
_VA_PARAM_RE = re.compile(
    r"^\s*(?:local)?param(?:eter)?\s+real\s+(\w+)\s*=\s*"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*"
    r"(T|G|M|K|k|m|u|n|p|f|a)?\s*(?:;|from)", re.M)


def _va_literal_defaults(va_text: str) -> dict[str, float]:
    """``(local)parameter real NAME = <literal>`` defaults, suffixes resolved.

    bosdi's ``parse_va_defaults`` misses two legal VA spellings — it
    drops ``localparam`` declarations entirely and reads scale-suffixed
    literals (``2n``, ``50p``, ``4m``) as 0.0. Either way the emitted
    component bakes a silent zero: a localparam can never be overridden at
    instantiation, so e.g. laser_rate's ``Nscl = 1e24`` normalisation became
    0.0 and froze the rate equations at N = S = 0. Only simple numeric
    literals are parsed here (expressions stay bosdi's problem); the result
    is merged over bosdi's defaults in :func:`_lower_cached`.
    """
    out: dict[str, float] = {}
    for m in _VA_PARAM_RE.finditer(va_text):
        name, num, suf = m.groups()
        out[name] = float(num) * (_VA_SCALE[suf] if suf else 1.0)
    return out


def _lower_cached(
    va_path: Path,
    class_name: str,
    static_params: dict[str, float],
    differentiable_params: tuple[str, ...] | None,
) -> Any:
    """bosdi compile+lower+emit with an on-disk source cache; returns the
    component class."""
    import os
    from importlib.metadata import version

    from . import nojax

    va_text = va_path.read_text()
    if nojax.active():                   # (no compiler there: made beforehand)
        cache = CACHE_DIR / lowered_name(va_text, class_name, static_params,
                                         differentiable_params)
        if not cache.exists() and cache not in _LOADED:
            raise NotImplementedError(
                f"{va_path.name}: Verilog-A is compiled on a computer; this copy "
                "of photonflux only has the models it was built with")
        return _load(cache, class_name)
    # bosdi's front end runs $OPENVAF_IR; point it at ours unless the user did
    binary = Path(os.environ.setdefault("OPENVAF_IR", str(openvaf_ir_path())))
    literal_defaults = _va_literal_defaults(va_text)
    key = _hash(
        va_text,
        class_name,
        json.dumps(static_params, sort_keys=True),
        repr(differentiable_params),
        json.dumps(literal_defaults, sort_keys=True),
        version("bosdi"),
        # the front end's MIR shapes the emitted code too
        str(binary.stat().st_mtime_ns) if binary.exists() else "",
    )
    cache = CACHE_DIR / f"{class_name.lower()}_{key}.py"
    _PORTABLE[cache] = lowered_name(va_text, class_name, static_params, differentiable_params)
    if cache in _LOADED:
        return _LOADED[cache]
    if not cache.exists():
        from bosdi.va import compile_va, emit_source, lower
        from bosdi.va.va_defaults import ParamSpec, parse_va_defaults

        _require_openvaf(binary)
        defaults = parse_va_defaults(va_text) | {
            name: ParamSpec(type_="float", default=str(value))
            for name, value in literal_defaults.items()}
        dev = lower(
            compile_va(str(va_path)).modules[0],
            va_defaults=defaults,
            static_params=static_params or None,
            differentiable_params=differentiable_params,
            class_name=class_name,
            # a dead branch's x/0 becomes 0, not the ~1e300 that turns into
            # inf/NaN in the Jacobian (JAX evaluates both sides of a where)
            safe_divide_mode="mask",
        )
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(emit_source([dev]))
    return _load(cache, class_name)


def lowered_name(va_text: str, class_name: str, static_params: dict[str, float],
                 differentiable_params: tuple[str, ...] | None) -> str:
    """The file a model's Python is looked up as where it cannot be compiled."""
    key = _hash(va_text, class_name, json.dumps(static_params, sort_keys=True),
                repr(differentiable_params))
    return f"{class_name.lower()}_{key}.py"


def write_lowered(folder: Path) -> None:
    """Save the models compiled so far for a copy of photonflux without the compiler."""
    folder.mkdir(parents=True, exist_ok=True)
    for cache, name in _PORTABLE.items():
        shutil.copy(cache, folder / name)


def _load(cache: Path, class_name: str) -> Any:
    """The component class in a file of emitted source."""
    from . import nojax

    if cache in _LOADED:
        return _LOADED[cache]
    src = cache.read_text()
    for old, new in _EMITTED_REWRITES:
        src = src.replace(old, new)
    # (without JAX the engine derives the Jacobian: the written-out one is unused)
    ns: dict[str, Any] = {"_pf_clip": _pf_clip,
                          "_pf_matrix": (lambda rows: None) if nojax.active() else _pf_matrix}
    exec(compile(src, str(cache), "exec"), ns)  # noqa: S102 — our own cached source
    cls = ns[class_name]
    # circulax >= 0.2.4 passes a delay history as a 4th argument that bosdi's
    # wrapper does not take; lowered Verilog-A has no delays, so drop it.
    physics = cls._fast_physics
    cls._fast_physics = staticmethod(
        lambda y, args, t, hist=None: physics(y, args, t))
    _LOADED[cache] = cls
    return cls


# Component classes by cache file: the file name carries the content hash of
# every lowering input, so a repeat cx.va() returns the same class instead of
# re-exec'ing the emitted source (~50 ms per model, and a new class each time).
_LOADED: dict[Path, Any] = {}
_PORTABLE: dict[Path, str] = {}         # their file names for write_lowered


# ---------------------------------------------------------------------------
# helpers substituted into bosdi's emitted source at load time
# ---------------------------------------------------------------------------

_EMITTED_REWRITES = (
    ("jnp.clip(", "_pf_clip("),
    ("j_resist = jnp.array(", "j_resist = _pf_matrix("),
    ("j_react = jnp.array(", "j_react = _pf_matrix("),
)


def _pf_clip(x: Any, lo: float, hi: float) -> Any:
    """bosdi's exp()-overflow guard for complex ``x``, which jnp.clip rejects
    and circulax's complex assembly passes: clips the real part only."""
    import jax.numpy as jnp

    clipped = jnp.clip(jnp.real(x), lo, hi)
    return clipped + 1j * jnp.imag(x) if jnp.iscomplexobj(x) else clipped


def _pf_matrix(rows: list[list[Any]]) -> Any:
    """``jnp.array(rows)`` for a device Jacobian that is mostly literal zeros.

    Traced entry by entry (21 x 21 = 441 for the Kerr ring), every literal
    becomes its own constant + conversion, which makes compiling a circuit
    several times slower. Keep the constants in one numpy array and scatter
    only the computed entries: the same matrix, element for element.
    """
    import jax.numpy as jnp
    import numpy as np

    base = np.zeros((len(rows), len(rows[0])))
    at, vals = [], []
    for i, row in enumerate(rows):
        for j, e in enumerate(row):
            if isinstance(e, (int, float)):
                base[i, j] = e
            else:
                at.append((i, j))
                vals.append(jnp.asarray(e))
    if not vals:
        return jnp.asarray(base)
    v = jnp.stack(vals)
    out = jnp.asarray(base, dtype=jnp.result_type(base.dtype, v.dtype))
    return out.at[tuple(np.transpose(at))].set(v)
