"""Archived mapping of the alumina benchmark inputs."""

import numpy as np

KEYS = ["material", "gap_mm", "freq_khz", "vpp_kv", "power_W"]
SPECIES = ("CH4", "CO2", "H2", "CO")


def chemical_inputs(model, surrogate, record, circuit):
    eps = model.D.MATERIAL_EPS_R[record.material]
    mapped = model.mapped_surrogate_inputs(
        circuit.vg_w_kv, circuit.duty, circuit.n_pulses, record.gap_mm, record.flow_sccm,
        circuit.power_w, eps, circuit.Cd, circuit.Cg,
        model.residence_time_s(record.gap_mm, record.flow_sccm),
    )
    base = surrogate.predict([[mapped[k] for k in model.SURROGATE_FEATURES]])[0][:7]
    physical = [
        np.log10(eps), circuit.Cd, circuit.Cg, record.vpp_kv, record.freq_khz,
        record.gap_mm, record.flow_sccm, circuit.Vb, circuit.Vs, circuit.kp,
        circuit.power_w, circuit.vg_w_kv, circuit.duty,
    ]
    return np.r_[physical, base], base
