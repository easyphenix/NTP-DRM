"""Evaluate the existing chemistry stack with the fixed-power circuit candidate."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "waveform_inverse"))
sys.path.insert(0, str(ROOT.parent / "physics_circuit"))
from validate_inverse import CHEMISTRY, KEYS, RELEASE, SPECIES, chemical_inputs
from fit_circuit import coaxial_caps

DATA = RELEASE / "data/processed"
CIRCUIT_FAMILY = "capacitance_fit"
GAS_INPUTS = ("gas_power", "weighted_vg_kv", "duty", "pred_vpp_kv")
GROUP_KEYS = ["material", "gap_mm", "freq_khz", "nominal_Vpp_set_kV"]
TARGETS = CHEMISTRY.EXPERIMENT_TARGETS
STAT_ROUTES = ("envelope_stage1", "pulse_bridge_stage1", "pulse_bridge_stage2")


def design(model, rows, pulses):
    return pd.DataFrame(model.mapped_surrogate_inputs(
        rows.weighted_vg_kv, rows.duty, pulses, rows.gap_mm, rows.flow_sccm,
        rows.gas_power, rows.epsilon, rows.cd_pf, rows.cg_pf,
        model.residence_time_s(rows.gap_mm, rows.flow_sccm),
    ), index=rows.index)


def original_models(master, training_ids, calibration_ids, surrogate):
    training = master.loc[master.record_id.isin(training_ids)]
    assert len(training) == len(training_ids)
    electrical = CHEMISTRY.E
    original = CHEMISTRY.build_elec_table(training)
    circuit_fit = RandomForestRegressor(**CHEMISTRY.RF).fit(
        electrical.correction_features(original), electrical.correction_targets(original)
    )
    cases = master.set_index("record_id").loc[calibration_ids].reset_index()
    source = CHEMISTRY.build_elec_table(cases)
    fitted = electrical.predict_parameters(source, circuit_fit)
    states = CHEMISTRY.waveform_features(source, fitted)
    if "error" in states and states.error.notna().any():
        raise RuntimeError("Historical chemical residual calibration failed to reproduce.")
    x_train, base_train = zip(*[
        chemical_inputs(CHEMISTRY, surrogate, case, state)
        for case, state in zip(cases.itertuples(index=False), states.itertuples(index=False))
    ])
    target = cases[list(TARGETS)].to_numpy()
    residual = RandomForestRegressor(**CHEMISTRY.RF).fit(x_train, target - np.asarray(base_train))
    # Screening tests use the three archived gap levels. The geometric priors
    # at these levels are identical across source materials for Cg and Vb.
    geometric = ["theo_Cg_pF", "theo_Vb_V"]
    by_gap = training.groupby("gap_mm")[geometric]
    np.testing.assert_allclose(by_gap.min(), by_gap.max(), rtol=1e-9)
    per_epsilon = (training.theo_Cd_pF / training.material.map(
        CHEMISTRY.D.MATERIAL_EPS_R)).groupby(training.material).median()
    default = per_epsilon if "Alumina" not in per_epsilon else per_epsilon.drop(
        index="Quartz", errors="ignore")
    return circuit_fit, residual, (by_gap.first(), per_epsilon, float(default.median()))


def bridge_waveform_features(rows, circuit_model, constants):
    # New terminal amplitude and requested conditions only. No held waveform
    # or waveform-inverted parameter enters the auxiliary legacy solver.
    by_gap, per_epsilon, default = constants
    geometry = by_gap.loc[rows.gap_mm].to_numpy()
    table = pd.DataFrame({
        "record_id": rows.record_id.to_numpy(),
        "relative_permittivity": rows.epsilon.to_numpy(),
        "gap_mm": rows.gap_mm.to_numpy(),
        "frequency_khz": rows.freq_khz.to_numpy(),
        "measured_vpp_kv": rows.pred_vpp_kv.to_numpy(),
        "prior_dielectric_capacitance_pf": (rows.material.map(per_epsilon).fillna(default)
                                             * rows.epsilon).to_numpy(),
        "prior_gap_capacitance_pf": geometry[:, 0],
        "prior_breakdown_voltage_v": geometry[:, 1],
    })
    all_parameters = CHEMISTRY.E.predict_parameters(table, circuit_model)
    states = CHEMISTRY.waveform_features(table, all_parameters).set_index("record_id")
    states = states.reindex(rows.record_id).set_axis(rows.index)
    ok = states.duty.gt(0) & states.vg_w_kv.gt(0)
    if "error" in states:
        ok &= states.error.isna()
    return states, ok


def assemble_result(rows, inputs, estimate, route):
    table = rows[["record_id", "material", "gap_mm", "freq_khz", "flow_sccm", "protocol",
                  "integral_power_w", "pred_vpp_kv", *TARGETS]].copy()
    table["route"] = route
    for name, label in zip(SPECIES, TARGETS):
        table[f"meas_{name}"] = table.pop(label)
    for col in CHEMISTRY.SURROGATE_FEATURES:
        table[col] = inputs[col] if col in inputs else np.nan
    for col, name in enumerate(SPECIES):
        table[f"pred_{name}"] = estimate[:, col]
    return table


def protocol_run(protocol, rows, master, history, surrogate):
    direct = design(CHEMISTRY, rows, np.ones(len(rows), dtype=int))
    base = surrogate.predict(direct[list(CHEMISTRY.SURROGATE_FEATURES)].to_numpy())
    result = [assemble_result(rows, direct, base, "envelope_stage1").assign(
        pulse_count=1, n_legacy_electrical_calibration=0, n_chemical_residual_calibration=0)]

    if protocol.startswith("lomo_"):
        training = master.loc[master.material.ne(protocol.removeprefix("lomo_"))]
    else:
        held_groups = master.set_index("record_id").loc[rows.record_id, GROUP_KEYS].drop_duplicates()
        excluded = pd.MultiIndex.from_frame(master[GROUP_KEYS]).isin(
            pd.MultiIndex.from_frame(held_groups)
        )
        training = master.loc[~excluded]
    train_ids = set(training.record_id)
    assert train_ids.isdisjoint(rows.record_id)
    calibration = [record_id for record_id in history if record_id in train_ids]
    reference_electric, residual, constants = original_models(
        master, train_ids, calibration, surrogate,
    )
    lagged, ok = bridge_waveform_features(rows, reference_electric, constants)
    if not ok.any():
        return result
    supported_rows = rows.loc[ok].copy()
    lagged = lagged.loc[ok]
    mapped = design(CHEMISTRY, supported_rows, lagged.n_pulses)
    pred_stage1 = surrogate.predict(mapped[list(CHEMISTRY.SURROGATE_FEATURES)].to_numpy())
    # Keep the new gas power, weighted field, duty, capacitances and amplitude.
    # Only pulse count and the legacy Vb/Vs/kp descriptors come from the old kernel.
    xt = np.column_stack([
        np.log10(supported_rows.epsilon), supported_rows.cd_pf, supported_rows.cg_pf,
        supported_rows.pred_vpp_kv, supported_rows.freq_khz, supported_rows.gap_mm,
        supported_rows.flow_sccm, lagged.Vb, lagged.Vs, lagged.kp, supported_rows.gas_power,
        supported_rows.weighted_vg_kv, supported_rows.duty, pred_stage1[:, :7],
    ])
    pred_stage2 = pred_stage1[:, :7] + residual.predict(xt)
    for route, predicted in zip(STAT_ROUTES[1:], (pred_stage1, pred_stage2)):
        result.append(assemble_result(supported_rows, mapped, predicted, route).assign(
            pulse_count=lagged.n_pulses, n_legacy_electrical_calibration=len(training),
            n_chemical_residual_calibration=len(calibration)))
    return result


def run_group(group, master, history, surrogate):
    protocol, cases = group
    return protocol_run(protocol, cases, master, history, surrogate)


def old_benchmark(rows, actual):
    prior = pd.read_csv(RELEASE / "data/calibration/inverse_validation.csv")
    prior = prior.loc[prior.route.eq("cycle_integral") & prior.status.eq("power_within_5pct")]
    data = rows.loc[rows.protocol.eq("lomo_Alumina"), [
        "record_id", "material", "gap_mm", "freq_khz", "flow_sccm", "protocol",
        "integral_power_w", "pred_vpp_kv",
    ]].drop(columns="pred_vpp_kv")
    keep = ["record_id", "target_cycle_power_w", "pred_vpp_kv", "n_pulses",
            *[f"pred_{name}" for name in SPECIES]]
    combined = data.merge(prior[keep], on="record_id", validate="one_to_one")
    if not np.allclose(combined.integral_power_w, combined.target_cycle_power_w):
        raise ValueError("Archived inverse comparison used a different target power.")
    combined = combined.drop(columns="target_cycle_power_w").merge(actual, on="record_id")
    combined = combined.rename(columns={"n_pulses": "pulse_count", **{
        column: f"meas_{name}" for column, name in zip(TARGETS, SPECIES)
    }})
    combined["route"] = "original_integral_stage2"
    combined["n_legacy_electrical_calibration"] = 91
    combined["n_chemical_residual_calibration"] = 76
    return combined


def add_support(table, library):
    flags = []
    for col in CHEMISTRY.SURROGATE_FEATURES:
        if library[col].max() - library[col].min() < 1e-10:
            exceeded = (table[col] - library[col].min()).abs().gt(1e-9)
        else:
            exceeded = table[col].lt(library[col].min() - 1e-9) | table[col].gt(library[col].max() + 1e-9)
        table[f"outside_{col}"] = exceeded.where(table[col].notna(), np.nan)
        flags.append(f"outside_{col}")
    table["outside_any_sim_input"] = table[flags].eq(True).any(axis=1).where(
        table.V_eff_kV.notna(), np.nan
    )


def summarize(table):
    cohorts = {
        "grouped_cv": table.protocol.str.startswith("cv_"),
        "all_held_materials": table.protocol.str.startswith("lomo_"),
        "held_Quartz": table.protocol.eq("lomo_Quartz"),
        "held_PTFE": table.protocol.eq("lomo_PTFE"),
        "held_Alumina": table.protocol.eq("lomo_Alumina"),
        "held_Alumina_28_42W": table.protocol.eq("lomo_Alumina")
        & table.integral_power_w.between(28, 42),
    }
    rows = []
    for scope, case in cohorts.items():
        chosen = table[case]
        if scope not in ("held_Alumina", "held_Alumina_28_42W"):
            chosen = chosen[chosen.route.ne("original_integral_stage2")]
        scenarios = {"all_available": chosen}
        common = set.intersection(*[
            set(group.record_id) for _, group in chosen.groupby("route")])
        if common != set(chosen.record_id):
            scenarios["common_rows"] = chosen.loc[chosen.record_id.isin(common)]
        for comparison, records in scenarios.items():
            for route, group in records.groupby("route"):
                row = {"cohort": scope, "comparison": comparison, "route": route, "n": len(group)}
                for name in SPECIES:
                    error = 100 * (group[f"pred_{name}"] - group[f"meas_{name}"])
                    row[f"{name}_mae_pp"] = error.abs().mean()
                    row[f"{name}_bias_pp"] = error.mean()
                row["n_veff_out_of_range"] = (int(group.outside_V_eff_kV.eq(True).sum())
                                             if group.V_eff_kV.notna().all() else np.nan)
                row["n_any_input_out_of_range"] = (int(group.outside_any_sim_input.eq(True).sum())
                                                   if group.V_eff_kV.notna().all() else np.nan)
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    master = pd.read_csv(DATA / "master_electrical_168.csv")
    simulation = pd.read_csv(DATA / "simdb_2264.csv")
    simulation["R_time_s"] = CHEMISTRY.residence_time_s(simulation.d_gap_mm, simulation.Flow_sccm)
    surrogate = RandomForestRegressor(**CHEMISTRY.RF).fit(
        simulation[list(CHEMISTRY.SURROGATE_FEATURES)].to_numpy(),
        simulation[list(CHEMISTRY.SURROGATE_TARGETS)].to_numpy(),
    )
    training_set = pd.read_csv(DATA / "chem_train_147_raw.csv").rename(columns={
        "Material": "material", "Gap_mm": "gap_mm", "Frequency_kHz": "freq_khz",
        "Peak_to_peak_voltage_kV": "vpp_kv", "Power_W": "power_W",
    })
    history = training_set[KEYS].merge(master[KEYS + ["record_id"]], on=KEYS,
                                      validate="one_to_one").record_id.tolist()
    assert len(history) == 147
    all_predictions = pd.read_csv(ROOT.parents[2] / "data/calibration/screening_predictions.csv")
    candidate = all_predictions.loc[(all_predictions.family == CIRCUIT_FAMILY)
                                    & (all_predictions.protocol != "full")].copy()
    selected = candidate.loc[candidate.correction.eq("epsilon_energy")].copy()
    physical = candidate.loc[candidate.correction.eq("physical")]
    np.testing.assert_array_equal(selected[["record_id", "protocol"]], physical[["record_id", "protocol"]])
    for col in GAS_INPUTS:
        np.testing.assert_array_equal(selected[col], physical[col])
    assert selected.root_found.all()
    coefficients = pd.read_csv(ROOT.parents[2] / "data/calibration/screening_coefficients.csv")
    scales = coefficients.loc[coefficients.family.eq(CIRCUIT_FAMILY) & coefficients.empirical.isna()
                               ].set_index("protocol")["cd_scale"]
    cd, cg = coaxial_caps(selected.epsilon, selected.gap_mm)
    selected["cd_pf"] = cd * selected.protocol.map(scales)
    selected["cg_pf"] = cg
    actual = master[["record_id", *TARGETS]]
    rows = selected.merge(actual, on="record_id", validate="many_to_one")
    results = []
    groups = list(rows.groupby("protocol"))
    evaluate = partial(run_group, master=master, history=history, surrogate=surrogate)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for (protocol, cases), outputs in zip(groups, pool.map(evaluate, groups)):
            results.extend(outputs)
            n_bridge = len(outputs[-1]) if len(outputs) > 1 else 0
            print(protocol, len(cases), "legacy bridge", n_bridge, flush=True)
    results.append(old_benchmark(rows, actual))
    table = pd.concat(results, ignore_index=True)
    add_support(table, simulation)
    summary = summarize(table)
    table.to_csv(ROOT / "chemistry_predictions.csv", index=False)
    summary.to_csv(ROOT / "chemistry_mae.csv", index=False)
    print(summary[["cohort", "comparison", "route", "n", *[f"{s}_mae_pp" for s in SPECIES],
                   "n_veff_out_of_range"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
