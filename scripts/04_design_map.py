"""Fixed-power virtual design screening across permittivity and discharge gap.

For each (eps_r, gap) node: geometric priors -> full-fit electrical correction RF
-> event waveform -> constant-power voltage solved by bisection -> mapped surrogate
features -> Stage-1 surrogate -> residual correction -> outlet predictions and
empirical error quantiles. Nodes outside [2.1, 9.8] carry an extrapolation flag.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ntp_drm_v2 import dataio as D
from ntp_drm_v2 import electrical as E
from ntp_drm_v2 import priors as P

import importlib.util
spec = importlib.util.spec_from_file_location("s03", Path(__file__).with_name("03_chemistry_model.py"))
s03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s03)

OUT = D.RESULTS / "A5_design_map"
RF = s03.RF
SURR = ("V_eff_kV", "d_gap_mm", "Flow_sccm", "P_Setpoint_W", "ratio", "sigma_mm", "R_time_s")


def solve_power(params, gap_mm, freq_khz, flow, target_w, vpp_lo=4.0, vpp_hi=30.0):
    """Bisection for applied Vpp [kV] attaining target four-vertex power."""
    def power_at(vpp):
        vb, vs = E.order_thresholds(params[2], params[3])
        vals = (vpp * 500, freq_khz * 1e3, params[0] * 1e-12, params[1] * 1e-12, vb, vs, params[4])
        try:
            events, wave = E.simulate_cycle(vals, dt_s=1e-8, cycles=4)
        except Exception:  # noqa: BLE001
            return None, None, None, None
        if wave is None or len(events) == 0:
            return 0.0, 0.0, 0.0, 0.0
        met = E.cycle_metrics(wave, vals[2], vals[3])
        pw = E.four_vertex_power_w(wave, vals[1], vals[2], vals[3])
        return pw, met["weighted_gap_voltage_kv"], met["duty_fraction"], E.half_cycle_pulse_count(wave)

    lo, hi = vpp_lo, vpp_hi
    p_lo, *_ = power_at(lo)
    p_hi, feat_hi = power_at(hi)[0], power_at(hi)[1:]
    if p_lo is None or p_hi is None:
        return {"status": "solver_failure"}
    if p_hi < target_w:
        return {"status": "power_unreachable_at_max_voltage", "max_power_w": p_hi}
    if p_lo > target_w:
        return {"status": "above_target_at_min_voltage", "min_power_w": p_lo}
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        pw, vg, duty, n = power_at(mid)
        if pw is None:
            hi = mid
            continue
        if pw < target_w:
            lo = mid
        else:
            hi = mid
    pw, vg, duty, n = power_at(0.5 * (lo + hi))
    return {"status": "ok", "vpp_kv": 0.5 * (lo + hi), "power_w": pw,
            "vg_w_kv": vg, "duty": duty, "n_pulses": n}


def build_models():
    """Return (elec, stage1, resid, conf, const, master) - shared by A5/A6."""
    master = pd.read_csv(D.PROCESSED / "master_electrical_168.csv")
    const = P.fit_constants(master)
    t = s03.build_elec_table(master)
    x, y = E.correction_features(t), E.correction_targets(t)
    elec = RandomForestRegressor(**RF); elec.fit(x, y)

    surrogate = pd.read_csv(D.PROCESSED / "simdb_2264.csv")
    surrogate["R_time_s"] = s03.residence_time_s(surrogate["d_gap_mm"], surrogate["Flow_sccm"])
    stage1 = RandomForestRegressor(**RF)
    stage1.fit(surrogate[list(s03.SURROGATE_FEATURES)].to_numpy(),
               surrogate[list(s03.SURROGATE_TARGETS)].to_numpy())

    params_full = E.predict_parameters(t, elec)
    wf_full = s03.waveform_features(t, params_full)
    wf_full = wf_full[wf_full["power_w"].notna()]
    tr = pd.read_csv(D.PROCESSED / "chem_train_147_raw.csv")
    mk = master[["material", "gap_mm", "freq_khz", "vpp_kv", "power_W"]].apply(
        lambda r: (r["material"], float(r["gap_mm"]), float(r["freq_khz"]), float(r["vpp_kv"]), float(r["power_W"])), axis=1)
    key_to_id = dict(zip(mk, master["record_id"]))
    tr["record_id"] = [key_to_id[(r["Material"], float(r["Gap_mm"]), float(r["Frequency_kHz"]),
                                 float(r["Peak_to_peak_voltage_kV"]), float(r["Power_W"]))] for r in tr.to_dict("records")]
    exp_by_id = master.set_index("record_id")
    fmap, bmap = {}, {}
    w = wf_full.set_index("record_id")
    for rid, row in w.iterrows():
        m = exp_by_id.loc[rid]
        si = s03.mapped_surrogate_inputs(row["vg_w_kv"], row["duty"], row["n_pulses"], m["gap_mm"],
                                         m["flow_sccm"], row["power_w"], D.MATERIAL_EPS_R[m["material"]],
                                         row["Cd"], row["Cg"], s03.residence_time_s(m["gap_mm"], m["flow_sccm"]))
        bmap[rid] = list(stage1.predict(np.array([[si[f] for f in SURR]]))[0][:7])
        fmap[rid] = dict(zip(s03.RESIDUAL_PHYSICAL, (
            np.log10(D.MATERIAL_EPS_R[m["material"]]), row["Cd"], row["Cg"], m["vpp_kv"],
            m["freq_khz"], m["gap_mm"], m["flow_sccm"], row["Vb"], row["Vs"], row["kp"],
            row["power_w"], row["vg_w_kv"], row["duty"])))
    ids = [r for r in tr["record_id"] if r in fmap]
    Xtr = np.array([[fmap[r][k] for k in s03.RESIDUAL_PHYSICAL] + bmap[r] for r in ids])
    Ytr = np.array([[float(exp_by_id.loc[r, tg]) for tg in s03.EXPERIMENT_TARGETS] for r in ids])
    resid = RandomForestRegressor(**RF)
    resid.fit(Xtr, Ytr - np.array([bmap[r] for r in ids]))
    conf = json.load(open(D.RESULTS / "A3_chemistry" / "conformal_halfwidths.json"))
    return elec, stage1, resid, conf, const, master


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    elec, stage1, resid, conf, const, master = build_models()
    json.dump(const, open(OUT / "prior_constants_fitted.json", "w"), indent=1)

    eps_grid = {2.1: "PTFE", 3.8: "Quartz", 9.8: "Alumina"}
    main_eps = [2.1, 2.5, 3.0, 3.8, 5.0, 6.5, 8.0, 9.8]
    ext_eps = [15.0, 50.0, 100.0, 500.0, 3200.0]
    gaps_main = [1.0, 1.5, 2.0, 2.5, 3.0]
    gaps_ext = [6.0, 12.5]
    rows = []
    for eps, gap, target in itertools.product(main_eps + ext_eps, gaps_main + gaps_ext, [35.0]):
        material = eps_grid.get(eps, "Quartz")
        cd, cg, vb = P.priors("Quartz" if eps > 9.8 else material, gap, eps, const)
        rec = pd.DataFrame({"relative_permittivity": [eps], "gap_mm": [gap], "frequency_khz": [8.5],
                            "measured_vpp_kv": [np.nan], "flow_sccm": [40.0],
                            "prior_dielectric_capacitance_pf": [cd], "prior_gap_capacitance_pf": [cg],
                            "prior_breakdown_voltage_v": [vb]})
        params = E.predict_parameters(rec, elec)[0]
        sol = solve_power(params, gap, 8.5, 40.0, target)
        row = {"eps_r": eps, "gap_mm": gap, "target_power_w": target,
               "prior_Cd_pF": cd, "prior_Cg_pF": cg, "prior_Vb_V": vb,
               "pred_Cd_pF": params[0], "pred_Cg_pF": params[1], "pred_Vb_V": params[2],
               "pred_Vs_V": params[3], "pred_kp": params[4],
               "extrapolation": bool(eps > 9.8 or gap > 3.0), "status": sol["status"]}
        if sol["status"] == "ok":
            si = s03.mapped_surrogate_inputs(sol["vg_w_kv"], sol["duty"], sol["n_pulses"], gap,
                                             40.0, target, eps, params[0], params[1],
                                             s03.residence_time_s(gap, 40.0))
            base = stage1.predict(np.array([[si[f] for f in SURR]]))[0][:7]
            xf = np.array([[np.log10(eps), params[0], params[1], sol["vpp_kv"], 8.5, gap, 40.0,
                            params[2], params[3], params[4], target, sol["vg_w_kv"], sol["duty"]]
                           + list(base)])
            fin = base + resid.predict(xf)[0]
            row.update({"vpp_kv": sol["vpp_kv"], "duty": sol["duty"], "n_pulses": sol["n_pulses"],
                        "vg_w_kv": sol["vg_w_kv"]})
            for j, tg in enumerate(s03.EXPERIMENT_TARGETS):
                row[f"base_{tg}"] = base[j]
                row[f"pred_{tg}"] = fin[j]
                row[f"lo_{tg}"] = fin[j] - conf[f"{tg}|80"]
                row[f"hi_{tg}"] = fin[j] + conf[f"{tg}|80"]
        rows.append(row)
        print(f"eps {eps} gap {gap} -> {sol['status']}", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "design_map_35W.csv", index=False)
    ledger = frame.groupby(["status", "extrapolation"]).size().to_dict()
    json.dump({"status_ledger": {str(k): v for k, v in ledger.items()},
               "prior_constants": const,
               "note": "main grid eps in [2.1,9.8], gap<=3mm; nodes flagged extrapolation"},
              open(OUT / "run_ledger.json", "w"), indent=1)
    ok = frame[frame.status == "ok"]
    print("OK nodes:", len(ok), "of", len(frame))


if __name__ == "__main__":
    main()
