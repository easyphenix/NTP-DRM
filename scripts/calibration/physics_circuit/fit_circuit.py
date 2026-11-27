"""Shared-parameter fixed-power inverse for a coaxial dielectric-barrier discharge."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
RELEASE = Path(__file__).resolve().parents[3]
REFERENCE = RELEASE / "data/calibration"
EPSILON = {"PTFE": 2.1, "Quartz": 3.8, "Alumina": 9.8}
# Standard coaxial fixture dimensions (mm).
TUBE_INNER_RADIUS = 6.0
TUBE_OUTER_RADIUS = 8.0
ELECTRODE_LENGTH = 50.0
N_TRAIN, N_PREDICT = 128, 512
FAMILIES = {
    "manley": (("cap_scale", "vb_kv"), [1.3, 4.5], [.2, .5], [4, 12]),
    "gap_threshold": (("cap_scale", "vb_kv", "gap_exponent"), [1.3, 4.5, .2],
                      [.2, .5, 0], [4, 12, 1]),
    "partial_area": (("cap_scale", "vb_kv", "areal_growth"), [1.5, 4.5, 2],
                     [.2, .5, .12], [4, 12, 25]),
    "finite_conductance": (("cap_scale", "vb_kv", "relaxation_us"), [1.3, 4.5, 1],
                           [.2, .5, .01], [4, 12, 25]),
    "parallel_capacitance": (("cap_scale", "vb_kv", "parasitic_pf"), [1.3, 4.5, 6],
                             [.2, .5, 0], [4, 12, 150]),
}
INVERSE_FIT = "finite_inverse_fit"


def coaxial_caps(epsilon, gap_mm):
    """Ideal full-area coax capacitances in pF."""
    k = 2 * np.pi * 8.8541878128 * ELECTRODE_LENGTH / 1000
    cd = k * epsilon / np.log(TUBE_OUTER_RADIUS / TUBE_INNER_RADIUS)
    cg = k / np.log(TUBE_INNER_RADIUS / (TUBE_INNER_RADIUS - gap_mm))
    return cd, cg


def electrical_inputs(records, model, parameters, vpp_kv):
    cap_scale, vb_kv, *extra = parameters
    gap = records.gap_mm.to_numpy()
    eps = records.epsilon.to_numpy()
    cd, cg = (cap_scale * c for c in coaxial_caps(eps, gap))
    alpha = cd / (cd + cg)
    vb = np.broadcast_to(vb_kv, gap.shape)
    beta = np.ones_like(gap)
    if model == "gap_threshold":
        vb = vb * (gap / 2) ** extra[0]
    if model == "partial_area":
        overdrive = np.maximum(alpha * vpp_kv / (2 * vb) - 1, 0)
        beta = -np.expm1(-extra[0] * overdrive)
    return cd, cg, alpha, vb, beta


def cycle(records, model, parameters, vpp_kv, n, metrics=False, traces=False):
    """Phase-resolved terminal charge and gas-gap state of a periodic AC cycle.

    Voltages are kV, capacitances pF, charge increments nC, frequency kHz.
    I_c has the sign of the gap voltage. The finite conductance branch uses
    a semi-implicit update and converges to the Manley clamp as tau -> 0.
    """
    if model == INVERSE_FIT:
        model = "finite_conductance"
    vpp_kv = np.asarray(vpp_kv)
    cd, cg, alpha, vb, beta = electrical_inputs(records, model, parameters, vpp_kv)
    frequency = records.freq_khz.to_numpy()
    phase = np.linspace(0, 1, n + 1)
    angle = 2 * np.pi * phase
    amplitude = vpp_kv / 2
    voltage = amplitude[:, None] * np.sin(angle)
    if model == "finite_conductance":
        tau_us = parameters[2]
        step_us = 1000 / (n * frequency)
        retained = tau_us / (tau_us + step_us)
        drive = alpha[:, None] * np.diff(voltage, axis=1)
        end_previous = np.zeros_like(amplitude)
        gap_voltage = np.empty_like(voltage)
        for _ in range(7):
            gap_voltage[:, 0] = end_previous
            for j, step in enumerate(drive.T, 1):
                free_voltage = gap_voltage[:, j - 1] + step
                clamped = np.clip(free_voltage, -vb, vb)
                gap_voltage[:, j] = clamped + retained * (free_voltage - clamped)
            if np.max(np.abs(gap_voltage[:, -1] - end_previous)) < 1e-7:
                break
            end_previous = gap_voltage[:, -1].copy()
    else:
        rising = np.cos(angle) >= -1e-12
        nonconductive = alpha[:, None] * voltage
        positive = np.minimum(vb[:, None], -vb[:, None] + alpha[:, None] * (voltage + amplitude[:, None]))
        negative = np.maximum(-vb[:, None], vb[:, None] + alpha[:, None] * (voltage - amplitude[:, None]))
        gap_voltage = np.where(rising, positive, negative)
        gap_voltage = np.where((alpha * amplitude > vb)[:, None], gap_voltage, nonconductive)

    cold = alpha[:, None] * cg[:, None] * voltage
    active_charge = cd[:, None] * (voltage - gap_voltage)
    charge = (1 - beta[:, None]) * cold + beta[:, None] * active_charge
    if model == "parallel_capacitance":
        charge += parameters[2] * voltage
    charge -= charge[:, :-1].mean(axis=1)[:, None]
    mean_voltage = (voltage[:, 1:] + voltage[:, :-1]) / 2
    power = np.sum(mean_voltage * np.diff(charge, axis=1), axis=1) * frequency / 1000
    if not (metrics or traces):
        return power, charge

    dq_c = beta[:, None] * (cd + cg)[:, None] * (
        alpha[:, None] * np.diff(voltage, axis=1) - np.diff(gap_voltage, axis=1)
    )
    mean_gap_v = (gap_voltage[:, 1:] + gap_voltage[:, :-1]) / 2
    interval_gas_work = mean_gap_v * dq_c
    gas_power = interval_gas_work.sum(axis=1) * frequency / 1000
    absolute_work = np.abs(interval_gas_work)
    weighted_gap_v = (np.sum(absolute_work * np.abs(mean_gap_v),axis=1)
                      / np.maximum(absolute_work.sum(axis=1), 1e-12))
    active = np.abs(dq_c) > 1e-3 * np.maximum(np.max(np.abs(dq_c),axis=1,keepdims=True), 1e-8)
    duty = active.mean(axis=1)
    if traces:
        time_us = 1000 * phase / frequency[:, None]
        dt_us = np.diff(time_us, axis=1)
        return {
            "time_us": time_us, "applied_voltage_kv": voltage, "terminal_charge_nc": charge,
            "active_gap_voltage_kv": gap_voltage,
            "current_time_us": (time_us[:, :-1] + time_us[:, 1:]) / 2,
            "terminal_current_ma": np.diff(charge, axis=1) / dt_us,
            "gas_conduction_current_ma": dq_c / dt_us,
            "power_w": power, "gas_power_w": gas_power,
            "weighted_gap_voltage_kv": weighted_gap_v, "duty": duty,
            "qpp_nc": np.ptp(charge, axis=1),
        }
    return (power, charge, cd, cg, beta, vb, weighted_gap_v, duty, gas_power,
            np.abs(charge[:, -1] - charge[:, 0]), np.abs(dq_c).sum(axis=1) / 2)


def fit(records, observed_q, model):
    inverse_fit = model == INVERSE_FIT
    names, start, lower, upper = FAMILIES["finite_conductance" if inverse_fit else model]
    # Equal total weight per material. Separate residuals for P, Qpp and full Q(t).
    weight = np.sqrt(len(records) / (records.material.nunique() * records.material.map(
        records.material.value_counts()).to_numpy()))
    v = records.vpp_kv.to_numpy()
    p_obs = records.integral_power_w.to_numpy()
    q_obs_pp = records.qpp_nc.to_numpy()
    original = observed_q[:, ::1024 // N_TRAIN]

    def residual(parameters):
        if inverse_fit:
            v_inv = invert(records, model, parameters, N_TRAIN, iterations=21)
            v_eval = np.where(np.isfinite(v_inv), v_inv, 60)
            p, q = cycle(records, model, parameters, v_eval, N_TRAIN)
            first_error = (v_eval/v - 1) + np.where(np.isfinite(v_inv), 0, 1-p/p_obs)
        else:
            p, q = cycle(records, model, parameters, v, N_TRAIN)
            first_error = p / p_obs - 1
        qpp = np.ptp(q, axis=1)
        return np.concatenate((
            weight * first_error,
            weight * (qpp / q_obs_pp - 1),
            ((q[:, :-1] - original[:, :-1]) * (weight / q_obs_pp)[:, None] / np.sqrt(N_TRAIN)).ravel(),
        ))

    result = least_squares(residual, start, bounds=(lower, upper), ftol=3e-6, max_nfev=85,
                           x_scale="jac", diff_step=2e-3 if inverse_fit else None)
    conditioning = np.linalg.svd(result.jac, compute_uv=False)
    fitted = dict(zip(names, result.x))
    return result.x, {
        **fitted, "n_fit": len(records), "fit_success": result.success,
        "n_evaluations": result.nfev, "bound_active": bool(result.active_mask.any()),
        "jacobian_condition": conditioning[0] / max(conditioning[-1], 1e-12),
        "relative_residual_std": np.linalg.norm(result.fun) / np.sqrt(3 * len(records)),
    }


def invert(records, model, parameters, n=N_PREDICT, iterations=25):
    """Monotone branch of the single-threshold or partial-discharge model."""
    target = records.integral_power_w.to_numpy()
    lo = np.zeros(len(records))
    hi = np.full(len(records), 60.)
    at_high, _ = cycle(records, model, parameters, hi, n)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        power, _ = cycle(records, model, parameters, mid, n)
        is_low = power < target
        lo = np.where(is_low, mid, lo)
        hi = np.where(is_low, hi, mid)
    reached = (at_high >= target) & np.isfinite(at_high)
    v = (lo + hi) / 2
    return np.where(reached, v, np.nan)


def fixed_power_waveform(epsilon, gap_mm, power_w, frequency_khz, model, parameters, n=N_PREDICT):
    """Solve from prescribed inputs alone and return one modelled whole cycle."""
    inputs = np.array([epsilon, gap_mm, power_w, frequency_khz], dtype=float)
    if not np.isfinite(inputs).all() or min(inputs) <= 0 or gap_mm >= TUBE_INNER_RADIUS:
        raise ValueError("Positive inputs and a gap below the tube radius are required")
    condition = pd.DataFrame({"epsilon": [epsilon], "gap_mm": [gap_mm],
                              "integral_power_w": [power_w], "freq_khz": [frequency_khz]})
    v = invert(condition, model, parameters, n=n)
    if not np.isfinite(v[0]):
        raise ValueError("Target power exceeds the modelled range up to 60 kV")
    waveform = cycle(condition, model, parameters, v, n, traces=True)
    return {"vpp_kv": v[0], **{name: values[0] for name, values in waveform.items()}}


def predict(records, q_obs, model, parameters, key):
    v_pred = invert(records, model, parameters)
    p, q, cd, cg, beta, vb, vg_w, duty, p_gas, endpoint, q_cond_half = cycle(
        records, model, parameters, np.where(np.isfinite(v_pred), v_pred, 60.), N_PREDICT, metrics=True,
    )
    # Higher-resolution check with unchanged fitted parameters and input voltage.
    p_fine, q_fine, *_, vg_fine, duty_fine, p_gas_fine, _, _ = cycle(
        records, model, parameters, np.where(np.isfinite(v_pred), v_pred, 60.), 2 * N_PREDICT, metrics=True,
    )
    records_qpp = records.qpp_nc.to_numpy()
    closed = np.abs(p / records.integral_power_w.to_numpy() - 1) <= .05
    reached = np.isfinite(v_pred) & closed
    info = records[["record_id", "material", "gap_mm", "freq_khz", "flow_sccm", "integral_power_w",
                    "qpp_nc", "vpp_kv", "epsilon", "file"]].copy()
    info["model"], info["protocol"] = model, key
    info["reached_power"] = reached
    interval = slice(None, -1)
    observed_mid = q_obs[:, ::1024 // N_PREDICT]
    anti = .5 * (observed_mid[:, interval] + np.roll(observed_mid[:, interval], N_PREDICT//2, axis=1))
    outputs = {
        "pred_vpp_kv": v_pred, "pred_qpp_nc": np.ptp(q, axis=1), "pred_power_w": p,
        "phase_q_nmae_pct": 100*np.mean(np.abs(q[:, interval]-observed_mid[:, interval]),axis=1)/records_qpp,
        "half_wave_floor_pct": 100*np.mean(np.abs(anti),axis=1)/records_qpp,
        "vg_weighted_kv": vg_w, "duty": duty, "gas_power_w": p_gas, "q_cond_half_nc": q_cond_half,
        "cap_d_pf": cd, "cap_g_pf": cg, "vb_kv": vb, "area_fraction": beta,
        "endpoint_charge_nc": endpoint,
        "fine_power_error_pct": 100*np.abs(p_fine-p)/np.maximum(p, 1e-6),
        "fine_charge_error_pct": 100*np.abs(np.ptp(q_fine, axis=1)-np.ptp(q, axis=1))/records_qpp,
        "fine_vg_error_kv": np.abs(vg_fine-vg_w), "fine_duty_error_pp": 100*np.abs(duty_fine-duty),
        "fine_power_balance_w": np.abs(p_fine-p_gas_fine),
    }
    for name, arr in outputs.items():
        info[name] = np.where(reached, arr, np.nan)
    return info


def load_data():
    master = pd.read_csv(RELEASE / "data/processed/master_electrical_168.csv")
    reference = pd.read_csv(REFERENCE / "experimental_cycle_reference.csv")
    data = reference.loc[reference.qualified].merge(
        master[["record_id", "nominal_Vpp_set_kV"]], on="record_id", validate="one_to_one",
    ).reset_index(drop=True)
    data["epsilon"] = data.material.map(EPSILON)
    assert data.epsilon.notna().all()
    with np.load(REFERENCE / "experimental_cycle_traces.npz") as archive:
        waveforms = np.stack([archive[key] for key in data.record_id])
    np.testing.assert_allclose(np.ptp(waveforms[:, 1], axis=1), data.qpp_nc)
    return data, waveforms


def validate(task):
    model, label, train_ix, test_ix = task
    train, test = DATA.iloc[train_ix], DATA.iloc[test_ix]
    parameters, info = fit(train, WAVEFORMS[train_ix, 1], model)
    table = predict(test, WAVEFORMS[test_ix, 1], model, parameters, label)
    return {**info, "model": model, "protocol": label}, table


def main():
    global DATA, WAVEFORMS
    DATA, WAVEFORMS = load_data()
    all_indexes = np.arange(len(DATA))
    groups = DATA.groupby(["material", "gap_mm", "freq_khz", "nominal_Vpp_set_kV"]).ngroup()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = [(f"cv_{i+1}", train, test) for i, (train, test) in enumerate(
        splitter.split(DATA, DATA.material, groups))]
    for m in EPSILON:
        mask = (DATA.material == m).to_numpy()
        splits.append((f"lomo_{m}", all_indexes[~mask], all_indexes[mask]))
    splits.append(("full", all_indexes, all_indexes))
    jobs = [(model, *split) for split in splits for model in FAMILIES]
    jobs.extend((INVERSE_FIT, *split) for split in splits)
    coefficients, tables = [], []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for info, table in pool.map(validate, jobs):
            coefficients.append(info)
            tables.append(table)
            print(info["model"], info["protocol"], info["fit_success"], flush=True)
    pd.DataFrame(coefficients).to_csv(ROOT / "circuit_coefficients.csv", index=False)
    pd.concat(tables, ignore_index=True).to_csv(ROOT / "circuit_predictions.csv", index=False)


if __name__ == "__main__":
    main()
