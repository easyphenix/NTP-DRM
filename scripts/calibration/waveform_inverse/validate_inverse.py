"""Test power-to-waveform transfer without target-material electrical or GC fitting."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from sklearn.ensemble import RandomForestRegressor

HERE = Path(__file__).resolve().parent
RELEASE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(RELEASE / "src"), str(HERE.parent)]
sys.path.insert(0, str(HERE.parent))
from ntp_drm_v2 import electrical as E, priors as P
from replay_alumina_holdout import chemical_inputs, KEYS, SPECIES

SPEC = spec_from_file_location("chemistry_model", RELEASE / "scripts/03_chemistry_model.py")
CHEMISTRY = module_from_spec(SPEC)
SPEC.loader.exec_module(CHEMISTRY)

ROUTES = ("four_vertex", "cycle_integral", "voltage_consistent", "capacitance_constrained")
PARAM_NAMES = ("inv_Cd_pF", "inv_Cg_pF", "inv_Vb_V", "inv_Vs_V", "inv_kp_abs")


def off_slope(voltage, charge):
    """Estimate a terminal slope on the early falling flank after each peak.

    Fit the 0.98–0.72 interval in normalized signed voltage after each
    extremum. This proxy can include discharge activity near an extremum.
    """
    v_mid = (voltage.max() + voltage.min()) / 2
    voltage, charge = voltage[:-1], charge[:-1]
    normalized = (voltage - v_mid) / (np.ptp(voltage) / 2)
    slopes = []
    for polarity in (-1, 1):
        signed = polarity * normalized
        flank = (np.argmax(signed) + np.arange(len(voltage)//4)) % len(voltage)
        mask = (signed[flank] < 0.98) & (signed[flank] > 0.72)
        v, q = voltage[flank[mask]], charge[flank[mask]]
        if len(v) < 12 or np.ptp(v) < 0.06 * np.ptp(voltage):
            return np.nan
        centered_v, centered_q = v - v.mean(), q - q.mean()
        slopes.append(centered_v @ centered_q / (centered_v @ centered_v))
    return np.mean(slopes) if min(slopes) > 0 else np.nan


def train_once(master):
    source = master[master.material.isin(["Quartz", "PTFE"])]
    source_electrical = CHEMISTRY.build_elec_table(source)
    rf = RandomForestRegressor(**CHEMISTRY.RF).fit(
        E.correction_features(source_electrical), E.correction_targets(source_electrical)
    )
    data = RELEASE / "data/processed"
    sim = pd.read_csv(data / "simdb_2264.csv")
    sim["R_time_s"] = CHEMISTRY.residence_time_s(sim.d_gap_mm, sim.Flow_sccm)
    surrogate = RandomForestRegressor(**CHEMISTRY.RF).fit(
        sim[list(CHEMISTRY.SURROGATE_FEATURES)].to_numpy(),
        sim[list(CHEMISTRY.SURROGATE_TARGETS)].to_numpy(),
    )
    train_cases = pd.read_csv(data / "chem_train_147_raw.csv").rename(columns={
        "Material": "material", "Gap_mm": "gap_mm", "Frequency_kHz": "freq_khz",
        "Peak_to_peak_voltage_kV": "vpp_kv", "Power_W": "power_W",
    })
    train_cases = train_cases.loc[train_cases.material.ne("Alumina"), KEYS]
    chem_train = train_cases.merge(source, on=KEYS, validate="one_to_one")
    assert len(source) == 91 and len(chem_train) == 76
    chem_input = CHEMISTRY.build_elec_table(chem_train)
    chem_states = CHEMISTRY.waveform_features(chem_input, E.predict_parameters(chem_input, rf))
    x, base = zip(*[chemical_inputs(CHEMISTRY, surrogate, rec, state)
                    for rec, state in zip(chem_train.itertuples(), chem_states.itertuples())])
    residual = RandomForestRegressor(**CHEMISTRY.RF).fit(
        x, chem_train[list(CHEMISTRY.EXPERIMENT_TARGETS)].to_numpy() - np.asarray(base)
    )
    return source, rf, surrogate, residual


def simulate(parameters, voltage_kv, freq_khz, coarse=False):
    cd, cg, vb, vs, kp = parameters
    vb, vs = E.order_thresholds(vb, vs)
    freq = freq_khz * 1000
    cd_f, cg_f = cd * 1e-12, cg * 1e-12
    dt, cycles = (6e-8, 3) if coarse else (1e-8, 4)
    _, wave = E.simulate_cycle((voltage_kv * 500, freq, cd_f, cg_f, vb, vs, kp),
                               dt_s=dt, cycles=cycles)
    first_v, last_v = wave["applied_voltage_v"][[0, -1]]
    q = wave["cell_charge_c"]
    integral = freq * (np.trapezoid(wave["applied_voltage_v"], x=q)
                       + 0.5 * (last_v + first_v) * (q[0] - q[-1]))
    return integral, E.four_vertex_power_w(wave, freq, cd_f, cg_f), wave


def series_cap(cd, cg):
    return cd * cg / (cd + cg)


def invert(rec, route, geom, target_off_pf, charge_scale=1.0, threshold_scale=1.0):
    cd, cg, vb = geom
    # The unseen barrier is represented by epsilon and gap, without its archive labels.
    eps = CHEMISTRY.D.MATERIAL_EPS_R[rec.material]
    template = pd.DataFrame({"relative_permittivity": [eps], "gap_mm": [rec.gap_mm],
                             "frequency_khz": [rec.freq_khz], "measured_vpp_kv": [np.nan],
                             "prior_dielectric_capacitance_pf": [cd],
                             "prior_gap_capacitance_pf": [cg], "prior_breakdown_voltage_v": [vb]})
    frozen = E.predict_parameters(template, RF)[0]
    frozen[[0, 1, 4]] *= charge_scale
    frozen[2:4] *= threshold_scale

    @lru_cache(maxsize=None)
    def parameters(voltage):
        if route in ("four_vertex", "cycle_integral"):
            return frozen
        p = E.predict_parameters(template.assign(measured_vpp_kv=voltage), RF)[0]
        if route == "capacitance_constrained":
            scale = target_off_pf / series_cap(*p[:2])
            # Preserve capacitance division and k_p/C_d at a given voltage.
            # The geometry-normalized cold slope then sets the external charge scale.
            p[[0, 1, 4]] *= scale
        return p

    power_index = 1 if route == "four_vertex" else 0

    @lru_cache(maxsize=None)
    def power(voltage, coarse):
        try:
            return simulate(parameters(voltage), voltage, rec.freq_khz, coarse)[power_index]
        except (ValueError, RuntimeError, OverflowError):
            return np.nan

    target = rec.integral_power_w
    grid = np.arange(4.0, 51.0, 2.0)
    screened = [(v, power(v, True) - target) for v in grid]
    ascending = [(a, b) for (a, ea), (b, eb) in zip(screened, screened[1:]) if ea <= 0 <= eb]
    best = None
    for a, b in ascending:
        # Pick the lowest-drive branch that matches the requested power.
        # Check discrete mode jumps at production integration resolution.
        fine = np.linspace(max(2.0, a - 0.25), b + 0.25, 7)
        trials = [(v, power(v, False) - target) for v in fine]
        for (lo, elo), (hi, ehi) in zip(trials, trials[1:]):
            if elo * ehi < 0:
                try:
                    root = brentq(lambda v: power(v, False) - target, lo, hi, xtol=0.003)
                except ValueError:
                    continue
                trials += [(root, power(root, False) - target)]
        finite = [(v, err) for v, err in trials if np.isfinite(err)]
        if not finite:
            continue
        local = min(finite, key=lambda x: abs(x[1]))
        if best is None or abs(local[1]) < abs(best[1]):
            best = local
        if abs(local[1]) <= 0.05 * target:
            break
    if best is None:
        return {"status": "no_power_crossing", "coarse_crossings": len(ascending)}
    voltage, error = best
    p = parameters(voltage)
    p_int, p_4, wave = simulate(p, voltage, rec.freq_khz)
    return {"status": "power_within_5pct" if abs(error) <= 0.05 * target else "power_miss",
            "coarse_crossings": len(ascending), "voltage": voltage, "parameters": p,
            "integral_power_w": p_int, "four_vertex_power_w": p_4, "wave": wave}


def evaluate(rec, route, result, raw_voltage, raw_charge, evaluate_chemistry):
    row = {"record_id": rec.record_id, "gap_mm": rec.gap_mm, "flow_sccm": rec.flow_sccm,
           "freq_khz": rec.freq_khz, "route": route, "status": result["status"],
           "target_cycle_power_w": rec.integral_power_w, "raw_qpp_nc": np.ptp(raw_charge),
           "raw_vpp_kv": np.ptp(raw_voltage), "raw_cold_slope_pf": rec.cold_slope_pf,
           "coarse_crossings": result.get("coarse_crossings", np.nan)}
    for name, column in zip(SPECIES, CHEMISTRY.EXPERIMENT_TARGETS):
        row[f"meas_{name}"] = getattr(rec, column)
    if "wave" not in result:
        return row
    p = result["parameters"]
    wave = result["wave"]
    met = E.cycle_metrics(wave, p[0] * 1e-12, p[1] * 1e-12)
    phase = np.linspace(0.0, 1.0, len(raw_charge))
    time = wave["time_s"]
    q = np.interp(phase, (time - time[0]) / (time[-1] - time[0]), wave["cell_charge_c"] * 1e9)
    q -= q[:-1].mean()
    vb, vs = E.order_thresholds(p[2], p[3])
    row.update({"pred_vpp_kv": result["voltage"], "pred_qpp_nc": np.ptp(q),
                "pred_cycle_power_w": result["integral_power_w"],
                "pred_four_vertex_power_w": result["four_vertex_power_w"],
                "pred_cold_capacitance_pf": series_cap(*p[:2]),
                "pred_charge_endpoint_fraction": abs(q[-1] - q[0]) / max(np.ptp(q), 1e-6),
                "q_phase_nmae_pct": np.mean(np.abs(q[:-1] - raw_charge[:-1])) / np.ptp(raw_charge) * 100,
                "gas_power_w": met["conduction_power_w"], "duty": met["duty_fraction"],
                "weighted_gap_voltage_kv": met["weighted_gap_voltage_kv"],
                "n_pulses": E.half_cycle_pulse_count(wave)})
    if evaluate_chemistry:
        if route == "four_vertex":
            # Same chemical power interface as the previous replay. All predictions
            # use the attained target only when the route meets its power criterion.
            chemical_power = rec.integral_power_w
        else:
            chemical_power = met["conduction_power_w"]
        circuit = SimpleNamespace(Cd=p[0], Cg=p[1], Vb=vb, Vs=vs, kp=p[4],
                                  power_w=chemical_power, vg_w_kv=row["weighted_gap_voltage_kv"],
                                  duty=row["duty"], n_pulses=row["n_pulses"])
        current = SimpleNamespace(**(vars(rec) | {"vpp_kv": result["voltage"]}))
        x, base = chemical_inputs(CHEMISTRY, SURROGATE, current, circuit)
        row.update({f"pred_{name}": value for name, value in
                    zip(SPECIES, base + RESIDUAL.predict([x])[0])})
    return row


def run_record(case):
    raw_record, raw_voltage, raw_charge = case
    rec = SimpleNamespace(**raw_record)
    inverse_input = SimpleNamespace(material=rec.material, gap_mm=rec.gap_mm,
                                    freq_khz=rec.freq_khz, integral_power_w=rec.integral_power_w)
    eps = CHEMISTRY.D.MATERIAL_EPS_R[rec.material]
    geom = P.priors(rec.material, rec.gap_mm, eps, CONSTANTS)
    target_off_pf = COLD_COEFS[0] + COLD_COEFS[1] * series_cap(*geom[:2])
    rows = []
    for route in ROUTES:
        result = invert(inverse_input, route, geom, target_off_pf)
        rows.append(evaluate(rec, route, result, raw_voltage, raw_charge,
                             result["status"] == "power_within_5pct"))
    if rec.record_id == "R090":
        # Existing alumina record at the screening frequency and flow, near 35 W.
        # Sensitivities vary unmeasured circuit properties, then restore its power.
        for label, charge_scale, threshold_scale in (
            ("charge_scale_075", 0.75, 1.0), ("charge_scale_125", 1.25, 1.0),
            ("threshold_scale_085", 1.0, 0.85), ("threshold_scale_115", 1.0, 1.15),
        ):
            result = invert(inverse_input, "cycle_integral", geom, target_off_pf,
                            charge_scale=charge_scale, threshold_scale=threshold_scale)
            rows.append(evaluate(rec, label, result, raw_voltage, raw_charge,
                                 result["status"] == "power_within_5pct"))
    p = np.asarray([getattr(rec, name) for name in PARAM_NAMES])
    trace_voltage = np.ptp(raw_voltage)
    p_int, p_4, wave = simulate(p, trace_voltage, rec.freq_khz)
    rows.append(evaluate(rec, "same_record_forward_diagnostic",
                         {"status": "conditional", "voltage": trace_voltage,
                          "parameters": p, "integral_power_w": p_int, "four_vertex_power_w": p_4,
                          "wave": wave}, raw_voltage, raw_charge, False))
    return rows


def main():
    global RF, SURROGATE, RESIDUAL, CONSTANTS, COLD_COEFS
    master = pd.read_csv(RELEASE / "data/processed/master_electrical_168.csv")
    source, RF, SURROGATE, RESIDUAL = train_once(master)
    CONSTANTS = P.fit_constants(source)
    reference = pd.read_csv(RELEASE / "data/calibration/experimental_cycle_reference.csv")
    reference = reference.loc[reference.qualified].set_index("record_id")
    with np.load(RELEASE / "data/calibration/experimental_cycle_traces.npz") as file:
        traces = {key: file[key] for key in reference.index}
    reference["cold_slope_pf"] = [off_slope(*traces[key]) for key in reference.index]
    training = reference[reference.material.ne("Alumina")].dropna(subset=["cold_slope_pf"])
    geom_series = np.asarray([series_cap(*P.priors(
        rec.material, rec.gap_mm, CHEMISTRY.D.MATERIAL_EPS_R[rec.material], CONSTANTS)[:2])
        for rec in training.itertuples()])
    observed = training.cold_slope_pf.to_numpy()
    COLD_COEFS = least_squares(lambda p: p[0] + p[1]*geom_series - observed, [5, 1],
                               bounds=(0, np.inf), loss="soft_l1", f_scale=3).x
    print("Cold slope fit (source n, intercept pF, geometry multiplier):", len(training), *COLD_COEFS, flush=True)
    diagnostic = reference.reset_index()[["record_id", "cold_slope_pf"]].merge(
        master[["record_id", "liss_Ctot_pF"]], on="record_id", validate="one_to_one").set_index("record_id")
    reference = reference.join(diagnostic[["liss_Ctot_pF"]])
    reference["cold_geometry_pred_pf"] = [COLD_COEFS[0] + COLD_COEFS[1] * series_cap(*P.priors(
        r.material, r.gap_mm, CHEMISTRY.D.MATERIAL_EPS_R[r.material], CONSTANTS)[:2])
        for r in reference.itertuples()]
    reference.to_csv(HERE / "cold_capacitance_check.csv")
    eligible = master.loc[master.material.eq("Alumina")].merge(
        reference[["integral_power_w", "cold_slope_pf"]], left_on="record_id", right_index=True,
        validate="one_to_one",
    )
    cases = [(rec, *traces[rec["record_id"]]) for rec in eligible.to_dict("records")]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i, group in enumerate(pool.map(run_record, cases), 1):
            rows.extend(group)
            if i % 10 == 0:
                print(f"Completed {i}/{len(cases)} records", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "inverse_validation.csv", index=False)


if __name__ == "__main__":
    main()
