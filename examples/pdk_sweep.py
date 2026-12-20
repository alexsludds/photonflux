"""Run python -m examples.pdk_sweep after python -m photonflux pdk install all."""
import jax
import jax.numpy as jnp
import numpy as np
from circulax import compile_circuit
from circulax.components.electronic import Resistor, VoltageSource

from photonflux import pdks

jax.config.update("jax_enable_x64", True)


def sweep(pdk, device, corner="tt", **geometry):
    """Return |Vgs| and |Id| at nominal |Vds|, with source and bulk grounded."""
    spec = pdks.PDKS[pdk].devices[device]
    sign = 1 if spec.kind == "nfet" else -1
    gate = jnp.linspace(0, spec.vdd, 11)
    sense = 0.1  # ohms
    net = {
        "instances": {
            "GND": {"component": "ground"},
            "VD": {"component": "vsrc", "settings": {"V": sign * spec.vdd}},
            "VG": {"component": "vsrc", "settings": {"V": 0.0}},
            "RS": {"component": "res", "settings": {"R": sense}},
            "M1": {"component": "fet"},
        },
        "connections": {
            "GND,p1": ("VD,p2", "VG,p2", "M1,s", "M1,b"),
            "VD,p1": "RS,p1", "RS,p2": "M1,d", "VG,p1": "M1,g",
        },
        "ports": {"d": "M1,d", "vdd": "VD,p1"},
    }
    models = {"ground": lambda: 0, "vsrc": VoltageSource, "res": Resistor,
              "fet": pdks.fet(pdk, device, corner=corner, **geometry)}
    circuit = compile_circuit(net, models, backend="dense", max_steps=300)
    y = circuit.dc(params={"VG.V": sign * gate})
    drop = circuit.port(y, "vdd") - circuit.port(y, "d")
    return np.asarray(gate), np.asarray(sign * drop.real / sense)


if __name__ == "__main__":
    for kit, model in [("gf180", "nfet_03v3"), ("freepdk45", "nmos_vtg"),
                       ("asap7", "nmos_rvt"), ("sg13g2", "sg13_lv_nmos")]:
        vg, ids = sweep(kit, model)
        print(f"{kit} {model}  Vds ≈ {vg[-1]:g} V  {pdks.PDKS[kit].devices[model].geom}")
        print("Vgs (V)    Id (A)")
        for v, i in zip(vg, ids):
            print(f"{v:7.3f}    {i:.5e}")
