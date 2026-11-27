"""Recalculate the composition estimates using the published model and inputs (v1.0.0)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fixed_power_screening_core import (
    DATA, PARAMETERS, ROOT, SPECIES, apply_composition_correction, features,
    held_material, inverse, predictors,
)
from continued_width import continued_width
from historic_capacitance import historical_prior_nodes
from pzt_matched_power import field_shape, model_states, residual_sensitivity
from waveform_interface import predict_interface
from electrical_prior import TUBE_INNER_RADIUS

SOURCE = ROOT / "figures/source_data"
OUTPUTS = [f"pred_{species}" for species in SPECIES]


def alumina(library, forest, response, circuit, output):
    comparison = held_material(library, forest, response, circuit)
    frozen = pd.read_csv(SOURCE/"Fig2b_predictions.csv").set_index("record_id")
    assert set(comparison.record_id) == set(frozen.index) and len(comparison) == 69
    expected = frozen.loc[comparison.record_id]
    for prefix in ("measured", "voltage_driven"):
        columns = [f"{prefix}_{s}" for s in SPECIES]
        np.testing.assert_allclose(comparison[columns], expected[columns], rtol=1e-9, atol=1e-11)
    selected = circuit.loc[circuit.protocol.eq("lomo_Alumina") & circuit.empirical.isna()]
    parameters = selected.iloc[0][list(PARAMETERS)].to_numpy(float)
    _, wave = inverse(features(comparison), "capacitance_fit", parameters)
    comparison["power_w"] = comparison.integral_power_w
    comparison["weighted_gap_voltage_kv"] = wave["weighted_vg_kv"]
    comparison["duty_fraction"] = wave["duty"]
    ip = np.abs(wave["plasma_current"])
    active = ip > 1e-3 * np.maximum(ip.max(axis=1, keepdims=True), 1e-10)
    comparison["pulse_count_per_half_cycle"] = (active & ~np.roll(active, 1, axis=1)).sum(axis=1) / 2
    comparison["residence_time_s"] = expected.residence_time_s.to_numpy()
    columns = [f"unified_{s}" for s in SPECIES]
    c = response.loc[response.protocol.eq("lomo_Alumina")]
    _, _, _, _, _, corrected = predict_interface(library, forest, c, comparison,
        radius_mm=TUBE_INNER_RADIUS-comparison.gap_mm.to_numpy(), cd_pf=wave["cd_pf"], cg_pf=wave["cg_pf"])
    np.testing.assert_allclose(corrected, expected[columns], atol=1e-9, rtol=1e-9)
    comparison[columns] = corrected
    comparison.to_csv(output/"Fig2b_recalculated.csv", index=False)
    mae = {route: {s: float(100 * (comparison[f"{route}_{s}"]-comparison[f"measured_{s}"]).abs().mean())
                   for s in SPECIES} for route in ("voltage_driven", "unified")}
    np.testing.assert_allclose([mae['unified'][s] for s in SPECIES], [6.898885,7.986326,3.822483,4.737963], atol=1e-5)
    return mae


def high_permittivity(library, forest, coefficients, output):
    # Use the verified waveform solutions. See screen_35w.py for a fresh electrical solve.
    screen = pd.read_csv(SOURCE/"Fig3b_fixed35_waveform.csv")
    assert len(screen)==120 and screen.epsilon.gt(100).sum()==105 and screen.scenario.eq("median").all()
    np.testing.assert_allclose(screen.terminal_power_w, 35, atol=.01, rtol=0)
    inputs, raw, _, _, _, output_array = predict_interface(
        library, forest, coefficients, screen, radius_mm=4.,
        cd_pf=screen.cd_pf.to_numpy(), cg_pf=screen.cg_pf.to_numpy(),
    )
    np.testing.assert_allclose(output_array, screen[OUTPUTS], atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(inputs[:, 5], screen.field_width_mm, atol=1e-9)
    np.testing.assert_allclose(raw, screen.raw_effective_voltage_kv, atol=1e-9)
    screen[OUTPUTS] = output_array
    screen.to_csv(output/"Fig3_recalculated.csv", index=False)
    pzt = screen.loc[screen.epsilon.eq(3200) & screen.gap_mm.eq(12.5)].iloc[0]
    assert pzt.voltage_bound == "ceiling"
    return {"high_permittivity_nodes": 105, "max_power_error_w": float((screen.terminal_power_w-35).abs().max()),
            "pzt": {key: float(pzt[key]) for key in OUTPUTS}}


def conventional_extrapolation(library, forest, coefficients, circuit, output):
    rows = pd.read_csv(SOURCE/"Fig3a_fixed35_baseline.csv")
    assert len(rows)==315 and rows.integral_power_w.eq(35).all()
    master = pd.read_csv(DATA/"master_electrical_168.csv")
    cd, cg = historical_prior_nodes(rows, master)
    full = circuit.loc[circuit.protocol.eq("full") & circuit.empirical.isna()].iloc[0]
    _, wave = inverse(features(rows), "capacitance_fit", full[list(PARAMETERS)].to_numpy(float),
                      capacitances_pf=(cd, cg))
    np.testing.assert_allclose(wave["gas_power"],35,atol=.01,rtol=0)
    gap, flow = rows.gap_mm.to_numpy(), rows.flow_sccm.to_numpy()
    voltage = np.clip(coefficients.k_voltage.iloc[0]*wave["weighted_vg_kv"],.4,2.)
    width = continued_width(library,gap,voltage)
    residence = np.pi*((4.+gap)**2-4.**2)*100.*.06/flow
    variables = np.column_stack((voltage,gap,flow,rows.integral_power_w,np.full(len(rows),.5),width,residence))
    pred = apply_composition_correction(coefficients,forest.predict(variables)[:,:4],variables)
    np.testing.assert_allclose(pred,rows[OUTPUTS],atol=1e-9,rtol=1e-9)
    rows[OUTPUTS]=pred
    rows.to_csv(output/"FigS4_baseline_recalculated.csv", index=False)


def matched_power(library, forest, coefficients, circuit, output):
    states, _, pzt_pair, observed, prior = model_states(library, forest, coefficients, circuit)
    scan, summary, _, best = residual_sensitivity(*pzt_pair, observed, prior)
    expected = pd.read_csv(SOURCE/"pzt_residual_attenuation_summary.csv")
    np.testing.assert_allclose(summary.MAE_pp, expected.MAE_pp, atol=1e-7, rtol=1e-9)
    profile = pd.read_csv(SOURCE/"Fig5_fixed29_profiles.csv")
    for row in states.itertuples(index=False):
        x, field = field_shape(row.gap_mm, row.width_mm, row.effective_voltage_kv)
        reference = profile.loc[profile.case.eq(row.case)]
        np.testing.assert_allclose(x,reference.distance_mm,atol=1e-9)
        np.testing.assert_allclose(1000*field,reference.field_v_m,rtol=1e-8,atol=1e-6)
    scan.to_csv(output/"PZT_residual_scan_recalculated.csv", index=False)
    summary.to_csv(output/"PZT_residual_summary_recalculated.csv", index=False)
    return {"best_retained_fraction": best, "frozen_retained_fraction": prior,
            "minimum_composition_mae_pp": float(summary.MAE_pp.min())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    library, forest, response, circuit = predictors()
    coefficients = response.loc[response.protocol.eq("full")]
    record = {"held_out_alumina_mae_pp": alumina(library, forest, response, circuit, args.output),
              "screen_35w": high_permittivity(library, forest, coefficients, args.output),
              "matched_29w": matched_power(library, forest, coefficients, circuit, args.output)}
    conventional_extrapolation(library,forest,coefficients,circuit,args.output)
    data = json.dumps(record, indent=2)+"\n"
    (args.output/"mapping_summary.json").write_text(data)
    print(data)


if __name__ == "__main__":
    main()
