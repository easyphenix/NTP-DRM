"""Equivalent-circuit electrical model and waveform reconstruction.

Forward chain: geometric priors (Cd, Cg, Vb) scaled by five multiplicative
random-forest corrections -> event-based circuit solver -> reconstructed
cycle waveforms -> four-vertex Lissajous power.
"""
from __future__ import annotations

import numpy as np
import scipy.signal
from scipy.optimize import root_scalar

PEAK_RATIO = 0.7
MODEL_VERSION = "v2-electrical-1"

# ---------------------------------------------------------------------------
# geometric priors
# ---------------------------------------------------------------------------

def coaxial_capacitances_pf(inner_radius_mm, gap_mm, wall_mm, length_mm, relative_permittivity):
    """Ideal coaxial dielectric and gas capacitances in pF."""
    if min(inner_radius_mm, gap_mm, wall_mm, length_mm, relative_permittivity) <= 0:
        raise ValueError("Geometry and permittivity must be positive")
    eps0 = 8.8541878128e-12
    inner_wall = inner_radius_mm + gap_mm
    outer_wall = inner_wall + wall_mm
    gas = 2 * np.pi * eps0 * length_mm / 1000 / np.log(inner_wall / inner_radius_mm)
    dielectric = 2 * np.pi * eps0 * relative_permittivity * length_mm / 1000 / np.log(outer_wall / inner_wall)
    return dielectric * 1e12, gas * 1e12


def kp_prior(cd_pf: np.ndarray | float):
    """Empirical current-scale prior; kp carries units A/s with Cd in pF."""
    return 1e6 / cd_pf + 1000 * cd_pf / (cd_pf + 1000)


# ---------------------------------------------------------------------------
# correction model features and targets
# ---------------------------------------------------------------------------

def correction_features(table) -> np.ndarray:
    eps = np.asarray(table["relative_permittivity"], dtype=float)
    if np.any(eps <= 0):
        raise ValueError("Permittivity must be known and positive")
    return np.column_stack([np.log10(eps), table["gap_mm"], table["frequency_khz"],
                            table["measured_vpp_kv"], table["prior_dielectric_capacitance_pf"]])


def correction_targets(table) -> np.ndarray:
    cd = np.asarray(table["inverted_dielectric_capacitance_pf"], dtype=float)
    prior_kp = kp_prior(cd)
    ratios = np.column_stack([
        np.asarray(table["inverted_breakdown_voltage_v"], float) / np.asarray(table["prior_breakdown_voltage_v"], float),
        cd / np.asarray(table["prior_dielectric_capacitance_pf"], float),
        np.asarray(table["inverted_gap_capacitance_pf"], float) / np.asarray(table["prior_gap_capacitance_pf"], float),
        np.asarray(table["inverted_extinction_voltage_v"], float) / np.asarray(table["inverted_breakdown_voltage_v"], float) / 0.8,
        np.asarray(table["inverted_current_scale_a_per_s"], float) / prior_kp,
    ])
    if not np.all(np.isfinite(ratios)) or np.any(ratios <= 0):
        raise ValueError("Log correction targets require finite positive ratios")
    return np.log10(ratios)


def fit_correction_model(table, *, n_estimators=300, max_depth=12, random_state=42, n_jobs=1):
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                  random_state=random_state, n_jobs=n_jobs)
    model.fit(correction_features(table), correction_targets(table))
    return model


def predict_parameters(table, model) -> np.ndarray:
    """Decode five corrections to (Cd pF, Cg pF, Vb V, Vs V, kp A/s)."""
    scale = 10 ** model.predict(correction_features(table))
    vb = np.asarray(table["prior_breakdown_voltage_v"], float) * scale[:, 0]
    cd = np.asarray(table["prior_dielectric_capacitance_pf"], float) * scale[:, 1]
    cg = np.asarray(table["prior_gap_capacitance_pf"], float) * scale[:, 2]
    vs = vb * 0.8 * scale[:, 3]
    kp = kp_prior(cd) * scale[:, 4]
    return np.column_stack([cd, cg, vb, vs, kp])


def order_thresholds(vb: float, vs: float):
    """Fixed physical-domain rule: breakdown strictly above extinction."""
    vb_o, vs_o = max(vb, vs), min(vb, vs)
    if vb_o == vs_o:
        vs_o = np.nextafter(vb_o, 0.0)
    return vb_o, vs_o


# ---------------------------------------------------------------------------
# event circuit solver and waveform reconstruction
# ---------------------------------------------------------------------------

def pulse_fraction(u, peak_ratio=PEAK_RATIO):
    if not 0 < peak_ratio < 1:
        raise ValueError("Peak ratio must be between zero and one")
    u = np.clip(np.asarray(u, dtype=float), 0, 1)
    return np.where(u <= peak_ratio, u * u / peak_ratio, 1 - (1 - u) ** 2 / (1 - peak_ratio))


def pulse_density(u, peak_ratio=PEAK_RATIO):
    u = np.asarray(u, dtype=float)
    return np.where((u >= 0) & (u <= 1),
                    np.where(u <= peak_ratio, 2 * u / peak_ratio, 2 * (1 - u) / (1 - peak_ratio)), 0)


def solve_events(amplitude_v, frequency_hz, cd_f, cg_f, vb_v, vs_v,
                 current_scale_a_per_s, dt_s=1e-8, cycles=4):
    values = np.asarray([amplitude_v, frequency_hz, cd_f, cg_f, vb_v, vs_v,
                         current_scale_a_per_s, dt_s, cycles], dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0) or vs_v >= vb_v:
        raise ValueError("Finite positive parameters and extinction below breakdown are required")
    omega = 2 * np.pi * frequency_hz
    alpha = cd_f / (cd_f + cg_f)
    end = cycles / frequency_hz
    now, memory_v = 0.0, 0.0
    events = []
    while now < end:
        gap_v = amplitude_v * np.sin(omega * now) * alpha - memory_v
        if abs(gap_v) >= vb_v:
            polarity = np.sign(gap_v)
            start = now

            def residual(width):
                transferred_v = 0.5 * current_scale_a_per_s * width ** 2 / cd_f
                applied_delta = amplitude_v * (np.sin(omega * (start + width)) - np.sin(omega * start))
                return transferred_v - alpha * applied_delta / polarity - (vb_v - vs_v)

            solution = root_scalar(residual, bracket=[1e-9, 50e-6], method="brentq")
            if not solution.converged:
                raise RuntimeError("Event width did not converge")
            width = solution.root
            charge = polarity * 0.5 * current_scale_a_per_s * width ** 2
            events.append({"t0": start, "W": width, "Q": charge, "Vm_start": memory_v,
                           "root_residual_v": residual(width),
                           "threshold_overshoot_v": abs(gap_v) - vb_v})
            memory_v += charge / cd_f
            now += width
        else:
            now += dt_s
        if len(events) > 10000:
            raise RuntimeError("Event budget exceeded")
    return events, end, omega, alpha


def reconstruct_at(times_s, events, amplitude_v, omega, cd_f, cg_f):
    t = np.asarray(times_s, dtype=float)
    alpha = cd_f / (cd_f + cg_f)
    ceq = cd_f * cg_f / (cd_f + cg_f)
    excess_charge = np.zeros_like(t)
    excess_current = np.zeros_like(t)
    for event in events:
        u = (t - event["t0"]) / event["W"]
        excess_charge += event["Q"] * pulse_fraction(u)
        excess_current += event["Q"] / event["W"] * pulse_density(u)
    applied = amplitude_v * np.sin(omega * t)
    applied_derivative = amplitude_v * omega * np.cos(omega * t)
    gap = alpha * applied - excess_charge / cd_f
    return {
        "time_s": t, "applied_voltage_v": applied, "gap_voltage_v": gap,
        "cell_charge_c": ceq * applied + excess_charge,
        "excess_charge_c": excess_charge, "excess_current_a": excess_current,
        "terminal_current_a": ceq * applied_derivative + excess_current,
        "conduction_current_a": excess_current / alpha,
        "applied_voltage_derivative_v_per_s": applied_derivative,
        "gap_voltage_derivative_v_per_s": alpha * applied_derivative - excess_current / cd_f,
    }


def simulate_cycle(parameters, dt_s=1e-8, cycles=4):
    amplitude, frequency, cd, cg, vb, vs, scale = map(float, parameters)
    events, end, omega, _ = solve_events(amplitude, frequency, cd, cg, vb, vs, scale, dt_s=dt_s, cycles=cycles)
    count = int(np.ceil(1 / frequency / dt_s))
    times = np.linspace(end - 1 / frequency, end, count + 1)
    return events, reconstruct_at(times, events, amplitude, omega, cd, cg)


# ---------------------------------------------------------------------------
# Lissajous vertex readout and cycle metrics
# ---------------------------------------------------------------------------

def extended_vertices_peak(va_kv, q_nc, i_ma, cd_f, cg_f):
    """Four-vertex Lissajous readout on one period (source-calibrated estimator)."""
    n = len(va_kv)
    va = np.tile(va_kv, 3)
    q = np.tile(q_nc, 3)
    current = np.tile(i_ma, 3)
    idx_vmin = int(np.argmin(va[n:2 * n])) + n
    idx_vmax = int(np.argmax(va[n:2 * n])) + n
    v_min, q_min = va[idx_vmin], q[idx_vmin]
    v_max, q_max = va[idx_vmax], q[idx_vmax]

    next_vmax = idx_vmax if idx_vmax > idx_vmin else idx_vmax + n
    seg = current[idx_vmin:next_vmax]
    peaks, _ = scipy.signal.find_peaks(seg, height=np.max(i_ma) * 0.05)
    idx_pp = idx_vmin + (peaks[0] if len(peaks) else int(np.argmax(seg)))
    v_peak_pos = va[idx_pp]

    next_vmin = idx_vmin if idx_vmin > idx_vmax else idx_vmin + n
    seg_neg = -current[idx_vmax:next_vmin]
    peaks, _ = scipy.signal.find_peaks(seg_neg, height=np.max(-i_ma) * 0.05)
    idx_np = idx_vmax + (peaks[0] if len(peaks) else int(np.argmax(seg_neg)))
    v_peak_neg = va[idx_np]

    c_cell_pf = cd_f * cg_f / (cd_f + cg_f) * 1e12
    q_ext_pos = q_min + c_cell_pf * (v_peak_pos - v_min)
    q_ext_neg = q_max + c_cell_pf * (v_peak_neg - v_max)
    return np.array([[v_min, q_min], [v_peak_pos, q_ext_pos], [v_max, q_max], [v_peak_neg, q_ext_neg]])


def four_vertex_power_w(wave, frequency_hz, cd_f, cg_f) -> float:
    vertices = extended_vertices_peak(wave["applied_voltage_v"] / 1000,
                                      wave["cell_charge_c"] * 1e9,
                                      wave["excess_current_a"] * 1000, cd_f, cg_f)
    x, y = vertices.T
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2 * frequency_hz * 1e-6)


def half_cycle_pulse_count(wave) -> int:
    va = wave["applied_voltage_v"]
    current = np.abs(wave["conduction_current_a"])
    peak = current.max()
    start, end = sorted([int(np.argmax(va)), int(np.argmin(va))])
    return max(1, len(scipy.signal.find_peaks(current[start:end], height=peak * 0.1)[0]))


def cycle_metrics(wave, cd_f, cg_f):
    t, va, vg = wave["time_s"], wave["applied_voltage_v"], wave["gap_voltage_v"]
    period = t[-1] - t[0]
    ip, it, q = wave["conduction_current_a"], wave["terminal_current_a"], wave["cell_charge_c"]
    integrate = lambda a: float(np.trapezoid(a, t) / period)
    terminal_power = integrate(va * it)
    conduction_power = integrate(vg * ip)
    weight = np.abs(vg * ip)
    weight_integral = np.trapezoid(weight, t)
    weighted_voltage = (float(np.trapezoid(np.abs(vg) * weight, t) / weight_integral)
                        if weight_integral > 0 else 0.0)
    stored = 0.5 * cd_f * (va - vg) ** 2 + 0.5 * cg_f * vg ** 2
    boundary_power = float((stored[-1] - stored[0]) / period)
    scale = max(abs(terminal_power), abs(conduction_power), 1e-12)
    current_error = it - ip - cg_f * wave["gap_voltage_derivative_v_per_s"]
    return {
        "terminal_power_w": terminal_power,
        "conduction_power_w": conduction_power,
        "energy_balance_relative_residual": abs(terminal_power - conduction_power - boundary_power) / scale,
        "current_identity_relative_residual": float(np.max(np.abs(current_error)) / max(float(np.max(np.abs(it))), 1e-12)),
        "weighted_gap_voltage_kv": weighted_voltage / 1000,
        "duty_fraction": float(np.trapezoid((np.abs(ip) > np.max(np.abs(ip)) * 1e-3).astype(float), t) / period),
        "peak_to_peak_charge_nc": float(np.ptp(q) * 1e9),
    }


def parity_metrics(observed, predicted, unit="W"):
    observed = np.asarray(observed, float)
    predicted = np.asarray(predicted, float)
    resid = observed - predicted
    ss = float(np.sum((observed - observed.mean()) ** 2))
    return {
        "n": int(observed.size),
        "r2": (1 - float(np.sum(resid ** 2)) / ss) if ss > 0 else None,
        "mae_" + unit.lower(): float(np.mean(np.abs(resid))),
        "rmse_" + unit.lower(): float(np.sqrt(np.mean(resid ** 2))),
        "median_relative_error": float(np.median(np.abs(resid) / np.maximum(np.abs(observed), 1e-12))),
    }
