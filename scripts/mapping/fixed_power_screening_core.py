"""Fixed-power circuit and outlet-composition calculations (v1.0.0)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "data/calibration"
CANDIDATES = PRIOR
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts/calibration/screening_prior"))

from calibrate_chemical_inputs import calibrated_chemical_inputs
from electrical_prior import TUBE_INNER_RADIUS, correct_terminal_wave, features, inverse
from fit_unified_chemical_residual import CHEMISTRY, DATA, RESIDUAL_TERMS, SPECIES, residual_prediction
from field_width_model import screening_width

PARAMETERS = ("vb_kv", "tau_p_us", "cd_scale")


def predictors():
    library = pd.read_csv(DATA / "simdb_2264.csv")
    library["R_time_s"] = CHEMISTRY.residence_time_s(library.d_gap_mm, library.Flow_sccm)
    surrogate = RandomForestRegressor(**CHEMISTRY.RF).fit(
        library[list(CHEMISTRY.SURROGATE_FEATURES)].to_numpy(),
        library[list(CHEMISTRY.SURROGATE_TARGETS)].to_numpy(),
    )
    response = pd.read_csv(PRIOR / "unified_residual_coefficients.csv").query("route == 'response_full'")
    circuit = pd.read_csv(PRIOR / "screening_coefficients.csv").query("family == 'capacitance_fit'")
    return library, surrogate, response, circuit


def apply_composition_correction(coeff, base, inputs):
    terms = list(RESIDUAL_TERMS[:4])
    b = coeff.pivot(index="term", columns="output", values="coefficient").loc[terms, list(SPECIES)]
    a = coeff.drop_duplicates("output").set_index("output").loc[list(SPECIES), "response_gain"]
    bounds = coeff.drop_duplicates("term").set_index("term").loc[terms]
    support = (bounds.train_min.to_numpy(), bounds.train_max.to_numpy())
    return residual_prediction(base, inputs, b.to_numpy(), support, list(range(len(terms))), a.to_numpy())


def evaluate(library, surrogate, coeff, rows, weighted_voltage, half_charge):
    first = coeff.iloc[0]
    mapped = calibrated_chemical_inputs(
        library, rows, weighted_voltage, half_charge,
        (first.k_voltage, first.width_intercept, first.width_slope),
        (first.charge_coord_min, first.charge_coord_max),
    )
    limit = mapped.copy()
    limit[:, 5] = screening_width(library, mapped[:, 1], mapped[:, 0], TUBE_INNER_RADIUS-mapped[:, 1])
    mapped_prediction = apply_composition_correction(coeff, surrogate.predict(mapped)[:, :4], mapped)
    limit_prediction = apply_composition_correction(coeff, surrogate.predict(limit)[:, :4], limit)
    return mapped, limit, mapped_prediction, limit_prediction


def held_material(library, surrogate, response, circuit):
    protocol = "lomo_Alumina"
    coeff = response.loc[response.protocol.eq(protocol)]
    archived = pd.read_csv(PRIOR / "unified_residual_predictions.csv").query(
        "protocol == @protocol and route == 'response_full'"
    )
    state = pd.read_csv(PRIOR / "screening_predictions.csv").query(
        "protocol == @protocol and family == 'capacitance_fit' and correction == 'epsilon_energy'"
    )
    state = state.set_index("record_id").loc[archived.record_id].reset_index()
    inputs = features(state)
    spec = circuit.loc[circuit.protocol.eq(protocol) & circuit.empirical.isna()]
    voltage, wave = inverse(inputs, "capacitance_fit", spec.iloc[0][list(PARAMETERS)].to_numpy(float))
    np.testing.assert_allclose(state.pred_vpp_kv, voltage, rtol=1e-7)
    np.testing.assert_allclose(wave["gas_power"], state.integral_power_w, rtol=1e-5)
    np.testing.assert_allclose(state.weighted_vg_kv, wave["weighted_vg_kv"], rtol=1e-7)
    mapped, upper, p_mapped, p_upper = evaluate(
        library, surrogate, coeff, state, wave["weighted_vg_kv"], wave["conducted_half_nc"],
    )
    legacy = pd.read_csv(CANDIDATES / "Fig3_alumina_holdout.csv").set_index("record_id")
    legacy = legacy.loc[state.record_id]
    for col, s in enumerate(SPECIES):
        np.testing.assert_allclose(archived[f"pred_{s}"], p_mapped[:, col], rtol=1e-7)
        np.testing.assert_allclose(archived[f"meas_{s}"], legacy[f"meas_{s}"], rtol=1e-7)
    result = state[["record_id", "material", "epsilon", "gap_mm", "freq_khz", "flow_sccm",
                    "integral_power_w"]].copy()
    result["within_28_to_42_w"] = result.integral_power_w.between(28, 42)
    result["measured_terminal_vpp_kv"] = state.vpp_kv
    result["measured_terminal_qpp_nc"] = state.qpp_nc
    result["pred_terminal_vpp_kv"] = voltage
    result["pred_terminal_qpp_nc"] = state.pred_qpp_nc
    result["power_weighted_gap_voltage_kv"] = wave["weighted_vg_kv"]
    result["half_cycle_conducted_charge_nc"] = wave["conducted_half_nc"]
    result["effective_voltage_kv"] = upper[:, 0]
    result["mapped_width_mm"], result["upper_width_mm"] = mapped[:, 5], upper[:, 5]
    for col, s in enumerate(SPECIES):
        result[f"measured_{s}"] = legacy[f"meas_{s}"].to_numpy()
        result[f"voltage_driven_{s}"] = legacy[f"forward_{s}"].to_numpy()
        result[f"mapped_width_{s}"], result[f"upper_width_{s}"] = p_mapped[:, col], p_upper[:, col]
    return result
