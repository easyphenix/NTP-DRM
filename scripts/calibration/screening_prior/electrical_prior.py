"""Low-parameter fixed-power screening with a periodic surface-charge state."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "physics_circuit"))
from fit_circuit import EPSILON, TUBE_INNER_RADIUS, coaxial_caps, load_data

FEATURES = ["epsilon", "gap_mm", "freq_khz", "integral_power_w"]
FAMILIES = {
    "geometric_retention": ([1., 6.], [.15, .1], [12., 25.]),
    "capacitance_fit": ([1., 6., 1.15], [.15, .1, .75], [12., 25., 2.25]),
    "memory_relaxation": ([1., 6., .10], [.15, .1, 0.], [12., 25., 3.]),
    "power_wave_fit": ([1., 6., 1.15], [.15, .1, .75], [12., 25., 2.25]),
}
N_FIT, N_TEST = 128, 384
REF_F_KHZ = 8.5
REF_CD, REF_CG = coaxial_caps(3.8, 2.)
G_PER_EXPOSURE = (REF_CD + REF_CG) / (500 / REF_F_KHZ)


def features(records):
    return records[FEATURES].to_numpy(dtype=float)


def cycle(x, drive_vpp_kv, family, parameters, n=N_TEST, detailed=False, *, capacitances_pf=None):
    """Solve the periodic circuit by an implicit midpoint charge update.

    Circuit branches: Cd || Gd in series with Cg || discharge resistance.
    Units kV, pF, microseconds, nC and mA. Work arrays are in nC kV.
    """
    eps, gap, freq, _ = x.T
    vb, tau_p, *extra = parameters
    cd, cg = coaxial_caps(eps, gap) if capacitances_pf is None else capacitances_pf
    if family in ("capacitance_fit", "power_wave_fit"):
        cd = cd * extra[0]
    gd = extra[0] * G_PER_EXPOSURE if family == "memory_relaxation" else 0.
    csum = cd + cg
    alpha = cd / csum
    gp = csum / tau_p
    phase = np.linspace(0, 1, n + 1)
    voltage = np.asarray(drive_vpp_kv)[:, None] * 0.5 * np.sin(2*np.pi*phase)
    dt = 1000/(freq*n)
    va_mid = .5 * (voltage[:, :-1] + voltage[:, 1:])
    va_step = np.diff(voltage, axis=1)
    coeff = 2 * csum / dt
    denominator = coeff + gd
    retained = denominator / (denominator + gp)
    mid_drive = (cd[:, None] * va_step / dt[:, None] + gd * va_mid) / denominator[:, None]
    vg = np.empty_like(voltage)
    initial = np.zeros(len(x))
    for _ in range(12):
        vg[:, 0] = initial
        for k, drive in enumerate(mid_drive.T, 1):
            free = vg[:, k-1] * coeff / denominator + drive
            clamp = np.clip(free, -vb, vb)
            vg[:, k] = 2*(clamp + retained*(free-clamp)) - vg[:, k-1]
        if np.max(np.abs(vg[:, -1]-initial)) <= 1e-7:
            break
        initial = vg[:, -1].copy()

    vg_mid = .5 * (vg[:, :-1]+vg[:, 1:])
    vd = voltage - vg
    vd_mid = va_mid - vg_mid
    plasma_current = gp[:, None] * (vg_mid-np.clip(vg_mid, -vb, vb))
    dq_p = plasma_current * dt[:, None]
    dq_t = cd[:, None]*np.diff(vd, axis=1) + gd*vd_mid*dt[:, None]
    charge = np.pad(np.cumsum(dq_t, axis=1), ((0, 0), (1, 0)))
    charge -= charge[:, :-1].mean(axis=1)[:, None]
    power = (va_mid*dq_t).sum(axis=1)*freq/1000
    if not detailed:
        return power, charge

    gas_work = vg_mid*dq_p
    gas_power = gas_work.sum(axis=1)*freq/1000
    loss_power = (gd * vd_mid**2 * dt[:, None]).sum(axis=1)*freq/1000
    storage = .5*(cd[:, None]*vd**2 + cg[:, None]*vg**2)
    storage_rate = (storage[:, -1]-storage[:, 0])*freq/1000
    weight = (gas_work * np.abs(vg_mid)).sum(axis=1) / np.maximum(gas_work.sum(axis=1), 1e-14)
    active = np.abs(dq_p) > 1e-3*np.maximum(np.max(np.abs(dq_p),axis=1,keepdims=True), 1e-10)
    angular_per_us = 2*np.pi*freq/1000
    yd = gd + 1j*angular_per_us*cd
    yg = 1j*angular_per_us*cg
    coff = np.imag(yd*yg/(yd+yg))/angular_per_us
    memory = -csum[:, None]*(vg-alpha[:, None]*voltage)
    return {
        "voltage": voltage, "charge": charge, "vg": vg, "plasma_current": plasma_current,
        "power": power, "gas_power": gas_power, "loss_power": loss_power, "storage_rate": storage_rate,
        "balance_error": power-gas_power-loss_power-storage_rate,
        "end_vg_error": np.abs(vg[:, -1]-vg[:, 0]),
        "coff_pf": coff, "cd_pf": cd, "cg_pf": cg,
        "memory": memory, "memory_zero_nc": memory[:, 0],
        "memory_peak_nc": np.max(np.abs(memory),axis=1),
        "memory_retention_cycle": np.exp(-gd*1000/(freq*csum)),
        "weighted_vg_kv": weight, "duty": active.mean(axis=1),
        "conducted_half_nc": 0.5*np.abs(dq_p).sum(axis=1),
    }


def inverse(x, family, parameters, n=N_TEST, *, capacitances_pf=None):
    p_target = x[:, 3]
    lo, hi = np.zeros(len(x)), np.full(len(x), 60.)
    maximum, _ = cycle(x, hi, family, parameters, n, capacitances_pf=capacitances_pf)
    for _ in range(23):
        midpoint = (lo+hi)/2
        p, _ = cycle(x, midpoint, family, parameters, n, capacitances_pf=capacitances_pf)
        more = p < p_target
        lo, hi = np.where(more, midpoint, lo), np.where(more, hi, midpoint)
    root = (lo+hi)/2
    wave = cycle(x, root, family, parameters, n, detailed=True, capacitances_pf=capacitances_pf)
    ok = ((maximum >= p_target)
          & (np.abs(wave["power"]/p_target-1) <= .05)
          & (wave["end_vg_error"] <= 1e-4))
    return np.where(ok, root, np.nan), wave


def fit_physics(data, q, family, fixed_exposure=None):
    x = features(data)
    v = data.vpp_kv.to_numpy()
    observed_qpp = data.qpp_nc.to_numpy()
    weights = np.sqrt(len(data) / (data.material.nunique()*data.material.map(
        data.material.value_counts()).to_numpy()))
    q = q[:, ::1024//N_FIT]
    voltage_sine = np.sin(2*np.pi*np.arange(N_FIT)/N_FIT)
    voltage_sine /= np.linalg.norm(voltage_sine)
    start, low, high = FAMILIES[family]
    if fixed_exposure is not None:
        start, low, high = start[:2], low[:2], high[:2]

    def residual(theta):
        p = (*theta, fixed_exposure) if fixed_exposure is not None else theta
        power, charge = cycle(x, v, family, p, N_FIT)
        trace_error = charge[:, :-1] - q[:, :-1]
        if family == "power_wave_fit":
            # Isolate the electrical fit from a readout term proportional to
            # V_a. Its projection contributes no cycle work for this drive.
            trace_error -= (trace_error @ voltage_sine)[:, None] * voltage_sine
            return np.r_[weights*(power/x[:, 3]-1),
                         (trace_error*(weights/observed_qpp)[:, None]/np.sqrt(N_FIT)).ravel()]
        return np.concatenate((
            weights*(power/x[:,3]-1),
            weights*(np.ptp(charge,axis=1)/observed_qpp-1),
            (trace_error*(weights/observed_qpp)[:,None]/np.sqrt(N_FIT)).ravel(),
        ))

    result = least_squares(residual, start, bounds=(low, high), x_scale="jac", ftol=3e-6,
                           max_nfev=75, diff_step=1e-4)
    theta = (*result.x, fixed_exposure) if fixed_exposure is not None else result.x
    return theta, {"loss_rms": float(np.linalg.norm(result.fun)/np.sqrt(3*len(data))),
                   "at_bound": bool(result.active_mask.any()), "fit_success": bool(result.success)}


def in_phase_basis(x, kind):
    eps, d, f, p = x.T
    if kind == "epsilon_gap":
        return np.c_[np.ones(len(x)), np.log(eps/3.8), (d-2)/2]
    if kind == "epsilon_energy":
        return np.c_[np.ones(len(x)), np.log(eps/3.8), np.log((p/f)/(35/8.5))]
    raise ValueError(f"Unknown empirical basis {kind}")


def correct_terminal_wave(x, wave, coefficients, kind):
    """A signed, cycle-constant readout term, with zero period-average work."""
    cd, _ = coaxial_caps(x[:,0], x[:,1])
    trial_pf = cd*(in_phase_basis(x, kind) @ coefficients)
    # The mathematical correction can be signed, but must keep a positive
    # terminal slope on any plasma-off portion of the corrected waveform.
    delta_pf = np.clip(trial_pf, -.95 * wave["coff_pf"], cd)
    corrected_q = wave["charge"] + delta_pf[:,None]*wave["voltage"]
    return corrected_q, delta_pf


def fit_readout(train, wave, kind):
    x = features(train)
    measured = train.qpp_nc.to_numpy()
    weights = np.sqrt(len(train) / (train.material.nunique()*train.material.map(
        train.material.value_counts()).to_numpy()))

    def residual(coefficients):
        q, _ = correct_terminal_wave(x, wave, coefficients, kind)
        return np.r_[weights*(np.ptp(q,axis=1)/measured-1), .15*coefficients[1:]]

    return least_squares(residual, np.zeros(3), bounds=(-1.,1.), ftol=1e-7).x


def fit_direct_charge(train, basis_name):
    x = features(train)
    cd, _ = coaxial_caps(x[:,0], x[:,1])
    units = np.sqrt(cd*1000*x[:,3]/x[:,2])
    y = np.log(train.qpp_nc.to_numpy()/units)
    basis = in_phase_basis(x, basis_name)
    w = np.sqrt(len(train) / (train.material.nunique()*train.material.map(
        train.material.value_counts()).to_numpy()))
    design = np.vstack([basis*w[:,None], np.diag([0.,.25,.25])])
    return np.linalg.lstsq(design, np.r_[w*y, 0.,0.,0.], rcond=None)[0]


def predict_records(test, q, family, better, protocol, output, empirical=None):
    x = features(test)
    voltage, wave = output
    table = test[["record_id","material","gap_mm","flow_sccm","freq_khz","vpp_kv",
                  "integral_power_w","qpp_nc","epsilon"]].copy()
    table["family"], table["correction"], table["protocol"] = family, better, protocol
    table["pred_vpp_kv"] = voltage
    table["root_found"] = np.isfinite(voltage)
    for name in ("power","gas_power","loss_power","storage_rate","balance_error","end_vg_error",
                 "coff_pf","memory_retention_cycle","memory_zero_nc","memory_peak_nc",
                 "weighted_vg_kv","duty","conducted_half_nc"):
        table[name] = wave[name]
    raw_index = np.linspace(0, q.shape[1]-1, N_TEST+1)
    obs = np.asarray([np.interp(raw_index, np.arange(q.shape[1]), row) for row in q])
    obs -= obs[:,:-1].mean(axis=1)[:,None]
    corrected = wave["charge"]
    table["in_phase_pf"] = 0.
    table["in_phase_work_error_w"] = 0.
    if better.startswith("epsilon_"):
        corrected, delta = correct_terminal_wave(x, wave, empirical, better)
        table["in_phase_pf"] = delta
        voltage_mid = (wave["voltage"][:,1:] + wave["voltage"][:,:-1])/2
        table["in_phase_work_error_w"] = (voltage_mid*np.diff(corrected-wave["charge"],
                                         axis=1)).sum(axis=1)*x[:,2]/1000
    table["apparent_cold_pf"] = table.coff_pf + table.in_phase_pf
    table["pred_qpp_nc"] = np.ptp(corrected,axis=1)
    table["phase_q_nmae_pct"] = 100*np.mean(np.abs(corrected[:,:-1]-obs[:,:-1]),axis=1)/test.qpp_nc
    if better.startswith("direct_"):
        cd, _ = coaxial_caps(x[:,0], x[:,1])
        basis_name = "epsilon_gap" if better == "direct_qpp" else "epsilon_energy"
        table["pred_qpp_nc"] = (np.sqrt(cd*1000*x[:,3]/x[:,2])
                                * np.exp(in_phase_basis(x, basis_name)@empirical))
        table["phase_q_nmae_pct"] = np.nan
    return table


def fit_fold(split):
    protocol, itrain, itest = split
    train, test = DATA.iloc[itrain], DATA.iloc[itest]
    q_train, q_test = TRACES[itrain,1], TRACES[itest,1]
    coefficients, output = [], []
    for family in FAMILIES:
        theta, info = fit_physics(train, q_train, family)
        coefficients.append({"family":family,"protocol":protocol,"n_train":len(train),
                             "vb_kv":theta[0],"tau_p_us":theta[1],
                             "cd_scale":theta[-1] if family in ("capacitance_fit","power_wave_fit") else 1.,
                             "memory_exposure":theta[-1] if family=="memory_relaxation" else 0.,
                             **info})
        result = inverse(features(test), family, theta)
        output.append(predict_records(test, q_test, family, "physical", protocol, result))
        if family not in ("capacitance_fit", "power_wave_fit"):
            continue
        _, train_w = inverse(features(train), family, theta)
        assert np.all(train_w["end_vg_error"] < 1e-4)
        options = ("epsilon_energy",) if family == "power_wave_fit" else (
            "epsilon_gap","epsilon_energy","direct_qpp","direct_energy")
        for kind in options:
            if kind.startswith("direct_"):
                basis_name = "epsilon_gap" if kind == "direct_qpp" else "epsilon_energy"
                emf = fit_direct_charge(train, basis_name)
            else:
                emf = fit_readout(train, train_w, kind)
            coefficients.append({"family":family,"protocol":protocol,"n_train":len(train),
                                 "empirical":kind,"term_0":emf[0],"term_1":emf[1],"term_2":emf[2]})
            output.append(predict_records(test, q_test, family, kind, protocol, result, emf))
    return coefficients, output


def fixed_power_point(epsilon, gap_mm, frequency_khz, target_w, physical_parameters,
                      readout_parameters=None):
    """Estimate one new permittivity-gap combination for the reference fixture."""
    x = np.array([[epsilon, gap_mm, frequency_khz, target_w]], dtype=float)
    if not np.isfinite(x).all() or np.min(x) <= 0 or gap_mm >= TUBE_INNER_RADIUS:
        raise ValueError("Positive inputs and a gap below the fixture radius are required.")
    vpp, wave = inverse(x, "capacitance_fit", physical_parameters)
    if not np.isfinite(vpp[0]):
        raise ValueError("No periodic solution at the requested power within the voltage search.")
    data = {name: arr[0] for name, arr in wave.items()}
    data["applied_vpp_kv"] = vpp[0]
    data["qpp_physical_nc"] = np.ptp(data["charge"])
    data["within_calibrated_variable_ranges"] = (
        2.1 <= epsilon <= 9.8 and 1 <= gap_mm <= 3 and 7.5 <= frequency_khz <= 9.5
    )
    if readout_parameters is not None:
        q, delta = correct_terminal_wave(x, wave, readout_parameters, "epsilon_energy")
        data.update({"estimated_terminal_charge_nc": q[0], "math_readout_pf": delta[0],
                     "qpp_estimate_nc": np.ptp(q[0])})
    return data


def screen_sensitivity(data, raw):
    """Parametric range at 35 W for the actual apparatus. Exploratory only."""
    eps, gap = np.meshgrid([2.1, 3., 3.8, 6., 9.8], [1., 2., 3.], indexing="ij")
    screening = np.c_[eps.ravel(), gap.ravel(), np.full(eps.size,8.5), np.full(eps.size,35.)]
    cases, fits = [], []
    for exposure in (0., .006, .025, .05, .10, .15, .25, .75, 1.5, 3.):
        theta, info = fit_physics(data, raw, "memory_relaxation", fixed_exposure=exposure)
        v, w = inverse(screening,"memory_relaxation",theta)
        cases.append(pd.DataFrame({"epsilon":screening[:,0],"gap_mm":screening[:,1],
                "exposure_ref":exposure,"voltage_kv":v,"qpp_nc":np.ptp(w["charge"],axis=1),
                "coff_pf":w["coff_pf"],"memory_retention_cycle":w["memory_retention_cycle"],
                "abs_residual_nc":np.abs(w["memory_zero_nc"]),"gas_power_w":w["gas_power"],
                "loss_fraction":w["loss_power"]/screening[:,3],"weighted_vg_kv":w["weighted_vg_kv"]}))
        fits.append({"exposure_ref":exposure,"vb_kv":theta[0],"tau_p_us":theta[1],**info})
    return pd.concat(cases,ignore_index=True), pd.DataFrame(fits)


def main():
    global DATA, TRACES
    DATA, TRACES = load_data()
    ids = np.arange(len(DATA))
    groups = DATA.groupby(["material","gap_mm","freq_khz","nominal_Vpp_set_kV"]).ngroup()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True,random_state=42)
    splits = [(f"cv_{n+1}",tr,te) for n,(tr,te) in enumerate(splitter.split(DATA,DATA.material,groups))]
    for m in EPSILON:
        moved = DATA.material.eq(m).to_numpy()
        splits.append((f"lomo_{m}",ids[~moved],ids[moved]))
    splits.append(("full",ids,ids))
    coef, predictions = [], []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for split, (p, rows) in zip(splits,pool.map(fit_fold,splits)):
            coef.extend(p)
            predictions.extend(rows)
            print(split[0],flush=True)
    coefficients = pd.DataFrame(coef)
    coefficients.to_csv(ROOT.parents[2]/"data/calibration/screening_coefficients.csv",index=False)
    pd.concat(predictions,ignore_index=True).to_csv(ROOT.parents[2]/"data/calibration/screening_predictions.csv",index=False)
    sensitivity, profile = screen_sensitivity(DATA,TRACES[:,1])
    sensitivity.to_csv(ROOT/"fixed35_prior_sensitivity.csv",index=False)
    profile.to_csv(ROOT/"memory_parameter_profile.csv",index=False)
    fitted = coefficients.query("family == 'capacitance_fit' and protocol == 'full'")
    physical = fitted.loc[fitted.empirical.isna(), ["vb_kv","tau_p_us","cd_scale"]].iloc[0]
    empirical = fitted.loc[fitted.empirical.eq("epsilon_energy"), ["term_0","term_1","term_2"]].iloc[0]
    grid = []
    for eps in (2.1, 3., 3.8, 6., 9.8):
        for gap in (1., 1.5, 2., 2.5, 3.):
            point = fixed_power_point(eps, gap, 8.5, 35., physical, empirical)
            keep = ("applied_vpp_kv","qpp_physical_nc","qpp_estimate_nc","coff_pf",
                    "memory_peak_nc","memory_zero_nc","weighted_vg_kv","duty","gas_power","math_readout_pf")
            grid.append({"epsilon":eps,"gap_mm":gap,"frequency_khz":8.5,"target_w":35.,
                         **{name:point[name] for name in keep}})
    pd.DataFrame(grid).to_csv(ROOT.parents[2]/"data/calibration/fixed35_screening_estimates.csv",index=False)


if __name__ == "__main__":
    main()
