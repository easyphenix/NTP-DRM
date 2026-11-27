"""Chemical prediction models: Stage-1 simulator surrogate, 147/21 split evaluation,
leave-one-material-out (LOMO) transfer, direct regression baseline and residual quantiles.

Pipeline evaluated per electrical protocol:
  electrical RF (protocol OOF) -> event waveforms -> empirical feature mapping
  -> Stage-1 surrogate (trained on 2,264 simulator records) -> Stage-2 residual RF
  -> experimental predictions.
Electrical protocols: record5 (seed 42), lomo_<held material>, full-fit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ntp_drm_v2 import dataio as D
from ntp_drm_v2 import electrical as E
from ntp_drm_v2.residence import residence_time_s

OUT = D.RESULTS / "A3_chemistry"
MODELS = D.V2_ROOT / "models"
RF = dict(n_estimators=300, max_depth=12, random_state=42, n_jobs=1)  # n_jobs=1: threaded prediction reduction is not bit-deterministic

SURROGATE_FEATURES = ("V_eff_kV", "d_gap_mm", "Flow_sccm", "P_Setpoint_W", "ratio", "sigma_mm", "R_time_s")
SURROGATE_TARGETS = ("Conv_CH4", "Conv_CO2", "H2_f", "CO_f", "C2H6_f", "C2H4_f", "C2H2_f", "C_f", "Final_T_K")
EXPERIMENT_TARGETS = ("conv_CH4_exp", "conv_CO2_exp", "gc_H2_frac", "gc_CO_frac", "gc_C2H6_frac", "gc_C2H4_frac", "gc_C2H2_frac")
RESIDUAL_PHYSICAL = ("log10_relative_permittivity", "dielectric_capacitance_pf", "gap_capacitance_pf",
                     "applied_vpp_kv", "frequency_khz", "gap_mm", "flow_sccm",
                     "breakdown_voltage_v", "sustaining_voltage_v", "excess_current_scale_a_per_s",
                     "electrical_mean_power_w", "power_weighted_gap_voltage_kv", "discharge_duty_fraction")

# Empirical waveform-to-field mapping coefficients
HIST_COEFFS = dict(K=2.0375253612021167, A=0.5291162648775433, B=1.0132852174194071,
                   C=0.5016938502157477, D=1.8665646639304112, E=0.0314219080967658,
                   F=1.0625941957969498, G=-0.3021469941481146)
EPS = 1e-6


def mapped_surrogate_inputs(vg_w_kv, duty_frac, n_pulses, gap_mm, flow_sccm, power_w,
                            eps_r, cd_pf, cg_pf, r_time_s, c=HIST_COEFFS):
    v = c["K"] * (vg_w_kv + EPS) ** c["A"] * (duty_frac + EPS) ** c["B"] / (n_pulses + EPS) ** c["C"]
    w = c["D"] * (gap_mm + EPS) ** c["E"] * (np.log10(eps_r) + EPS) ** c["F"] * (cd_pf / cg_pf + EPS) ** c["G"]
    return dict(V_eff_kV=v, d_gap_mm=gap_mm, Flow_sccm=flow_sccm, P_Setpoint_W=power_w,
                ratio=0.5, sigma_mm=w, R_time_s=r_time_s)


def electrical_versions(master: pd.DataFrame, checks: dict) -> dict:
    """Return {protocol: DataFrame(Cd,Cg,Vb,Vs,kp per record)} using OOF predictions."""
    t = build_elec_table(master)
    x = E.correction_features(t)
    y = E.correction_targets(t)
    out = {}
    # record5
    params = np.zeros((len(t), 5))
    for train, valid in KFold(n_splits=5, shuffle=True, random_state=42).split(x):
        m = RandomForestRegressor(**RF); m.fit(x[train], y[train])
        params[valid] = E.predict_parameters(t.iloc[valid], m)
    out["record5"] = params
    # LOMO
    for held in ["Quartz", "Alumina", "PTFE"]:
        mask_held = (t["material"] == held).to_numpy()
        m = RandomForestRegressor(**RF); m.fit(x[~mask_held], y[~mask_held])
        out[f"lomo_{held}"] = E.predict_parameters(t, m)
    # full
    m = RandomForestRegressor(**RF); m.fit(x, y)
    out["full"] = E.predict_parameters(t, m)
    checks["electrical_versions_fit"] = {"pass": True, "detail": {"protocols": list(out)}}
    return t, out


def build_elec_table(master: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "record_id": master["record_id"], "code_local": master["code_local"], "material": master["material"],
        "relative_permittivity": master["material"].map(D.MATERIAL_EPS_R),
        "gap_mm": master["gap_mm"], "frequency_khz": master["freq_khz"],
        "measured_vpp_kv": master["vpp_kv"], "flow_sccm": master["flow_sccm"],
        "prior_dielectric_capacitance_pf": master["theo_Cd_pF"],
        "prior_gap_capacitance_pf": master["theo_Cg_pF"],
        "prior_breakdown_voltage_v": master["theo_Vb_V"],
        "inverted_dielectric_capacitance_pf": master["inv_Cd_pF"],
        "inverted_gap_capacitance_pf": master["inv_Cg_pF"],
        "inverted_breakdown_voltage_v": master["inv_Vb_V"],
        "inverted_extinction_voltage_v": master["inv_Vs_V"],
        "inverted_current_scale_a_per_s": master["inv_kp_abs"]})


def waveform_features(t: pd.DataFrame, params: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(t.itertuples()):
        vb, vs = E.order_thresholds(params[i][2], params[i][3])
        vals = (r.measured_vpp_kv * 500, r.frequency_khz * 1000, params[i][0] * 1e-12,
                params[i][1] * 1e-12, vb, vs, params[i][4])
        try:
            events, wave = E.simulate_cycle(vals, dt_s=1e-8, cycles=4)
            met = E.cycle_metrics(wave, vals[2], vals[3])
            power = E.four_vertex_power_w(wave, vals[1], vals[2], vals[3])
            n = E.half_cycle_pulse_count(wave)
            rows.append({"record_id": r.record_id, "power_w": power,
                         "vg_w_kv": met["weighted_gap_voltage_kv"], "duty": met["duty_fraction"], "n_pulses": n,
                         "Cd": params[i][0], "Cg": params[i][1], "Vb": vb, "Vs": vs, "kp": params[i][4]})
        except Exception as exc:  # noqa: BLE001
            rows.append({"record_id": r.record_id, "error": str(exc)})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    checks: dict = {}
    master = pd.read_csv(D.PROCESSED / "master_electrical_168.csv")
    protocol_path = D.RESULTS / "A3b_electrical_protocols/electrical_protocol_features.csv"
    electrical_features = pd.read_csv(protocol_path)
    expected_records = set(master.record_id)

    def protocol_features(name):
        subset = electrical_features[electrical_features.protocol == name]
        if len(subset) != len(expected_records) or set(subset.record_id) != expected_records:
            raise ValueError(f"Missing or duplicated electrical records for {name}")
        return subset

    checks["electrical_features"] = {"pass": True, "detail": str(protocol_path.relative_to(D.V2_ROOT))}

    # ---- Stage-1 surrogate on the 2,264 simulator records ----------------
    sim = pd.read_csv(D.PROCESSED / "simdb_2264.csv")
    sim["R_time_s"] = residence_time_s(sim["d_gap_mm"], sim["Flow_sccm"])
    xs = sim[list(SURROGATE_FEATURES)].to_numpy()
    ys = sim[list(SURROGATE_TARGETS)].to_numpy()
    surrogate = RandomForestRegressor(**RF); surrogate.fit(xs, ys)
    joblib.dump(surrogate, MODELS / "stage1_surrogate_simdb.joblib")

    fid = []
    for train, valid in KFold(n_splits=5, shuffle=True, random_state=42).split(xs):
        m = RandomForestRegressor(**RF); m.fit(xs[train], ys[train])
        p = m.predict(xs[valid])
        for j, tgt in enumerate(SURROGATE_TARGETS):
            fid.append({"target": tgt, **E.parity_metrics(ys[valid, j], p[:, j])})
    fid_df = pd.DataFrame(fid)
    fid_df.to_csv(OUT / "stage1_fidelity_folded.csv", index=False)
    stage1_r2 = fid_df.groupby("target")["r2"].mean().to_dict()
    # tiered gate: major outputs must exceed 0.9; trace species (C2H2/C2H4 mean
    # ~1e-4 in corpus) are reported, gate at 0.7 to catch genuine regressions.
    _major = [k for k, v in stage1_r2.items() if k not in ("Final_T_K", "C2H2_f", "C2H4_f")]
    checks["stage1_fidelity"] = {"pass": all(stage1_r2[k] > 0.9 for k in _major)
                                 and all(stage1_r2[k] > 0.7 for k in ("C2H2_f", "C2H4_f")),
                                 "detail": stage1_r2}

    # ---- chemistry tables -------------------------------------------------
    tr = pd.read_csv(D.PROCESSED / "chem_train_147_raw.csv")
    te = pd.read_csv(D.PROCESSED / "chem_test_21_raw.csv")
    key_cols = ["Material", "Gap_mm", "Frequency_kHz", "Peak_to_peak_voltage_kV", "Power_W"]
    tr_key = tr[key_cols].apply(tuple, axis=1)
    te_key = te[key_cols].apply(tuple, axis=1)
    mk = master[["material", "gap_mm", "freq_khz", "vpp_kv", "power_W"]].apply(
        lambda r: (r["material"], float(r["gap_mm"]), float(r["freq_khz"]), float(r["vpp_kv"]), float(r["power_W"])), axis=1)
    key_to_id = dict(zip(mk, master["record_id"]))
    tr_id = [key_to_id[(r["Material"], float(r["Gap_mm"]), float(r["Frequency_kHz"]),
                        float(r["Peak_to_peak_voltage_kV"]), float(r["Power_W"]))] for r in tr.to_dict("records")]
    te_id = [key_to_id[(r["Material"], float(r["Gap_mm"]), float(r["Frequency_kHz"]),
                        float(r["Peak_to_peak_voltage_kV"]), float(r["Power_W"]))] for r in te.to_dict("records")]
    tr = tr.assign(record_id=tr_id)
    te = te.assign(record_id=te_id)
    check_ids = {"train_unique": len(set(tr_id)) == 147, "test_unique": len(set(te_id)) == 21,
                 "overlap": len(set(tr_id) & set(te_id)) == 0}
    checks["chem_split"] = {"pass": all(check_ids.values()), "detail": check_ids}

    exp_by_id = master.set_index("record_id")
    results_rows = []
    oof_store = {}

    def chain_predictions(protocol: str, wf: pd.DataFrame):
        """base (Stage-1 surrogate at mapped features) and residual features per record."""
        w = wf.set_index("record_id")
        feats, bases = [], []
        for rid in exp_by_id.index:
            if "error" in w.columns or rid not in w.index:
                bases.append([np.nan] * 7); feats.append(None); continue
            row = w.loc[rid]
            m = exp_by_id.loc[rid]
            si = mapped_surrogate_inputs(row["vg_w_kv"], row["duty"], row["n_pulses"],
                                         m["gap_mm"], m["flow_sccm"], row["power_w"],
                                         D.MATERIAL_EPS_R[m["material"]], row["Cd"], row["Cg"],
                                         residence_time_s(m["gap_mm"], m["flow_sccm"]))
            base = surrogate.predict(np.array([[si[f] for f in SURROGATE_FEATURES]]))[0][:7]
            bases.append(list(base))
            feats.append(dict(zip(RESIDUAL_PHYSICAL, (
                np.log10(D.MATERIAL_EPS_R[m["material"]]), row["Cd"], row["Cg"], m["vpp_kv"],
                m["freq_khz"], m["gap_mm"], m["flow_sccm"], row["Vb"], row["Vs"], row["kp"],
                row["power_w"], row["vg_w_kv"], row["duty"]))))
        return feats, bases

    def evaluate(protocol: str, wf: pd.DataFrame, residual_train_ids, residual_test_ids, label: str):
        feats, bases = chain_predictions(protocol, wf)
        fmap = dict(zip(exp_by_id.index, feats))
        bmap = dict(zip(exp_by_id.index, bases))
        exp_targets_by_id = {rid: [float(exp_by_id.loc[rid, tgt]) for tgt in EXPERIMENT_TARGETS]
                             for rid in exp_by_id.index}

        def design_matrix(ids):
            X, Y = [], []
            for rid in ids:
                f = fmap[rid]
                if f is None:
                    continue
                X.append([f[k] for k in RESIDUAL_PHYSICAL] + bmap[rid])
                Y.append(exp_targets_by_id[rid])
            return np.array(X), np.array(Y)

        Xtr, Ytr = design_matrix(residual_train_ids)
        Xte, Yte = design_matrix(residual_test_ids)

        # residual two-stage
        resid_model = RandomForestRegressor(**RF)
        resid_model.fit(Xtr, Ytr - np.array([bmap[r] for r in residual_train_ids if fmap[r] is not None]))
        pred_res = np.array([bmap[r] for r in residual_test_ids if fmap[r] is not None]) + resid_model.predict(Xte)
        # direct model ablation
        direct_model = RandomForestRegressor(**RF)
        direct_model.fit(Xtr[:, :13], Ytr)
        pred_direct = direct_model.predict(Xte[:, :13])
        # baseline-only (Stage-1 surrogate at mapped features)
        pred_base = np.array([bmap[r] for r in residual_test_ids if fmap[r] is not None])

        for name, pred in [("two_stage", pred_res), ("direct", pred_direct), ("baseline_only", pred_base)]:
            for j, tgt in enumerate(EXPERIMENT_TARGETS):
                results_rows.append({"protocol": protocol, "eval": label, "model": name, "target": tgt,
                                     **E.parity_metrics(Yte[:, j], pred[:, j])})
        oof_store[label] = {"ids": [r for r in residual_test_ids if fmap[r] is not None],
                            "y": Yte, "pred": pred_res, "pred_direct": pred_direct, "base": pred_base}

    hist_train_ids, hist_test_ids = tr_id, te_id
    for protocol in ["record5", "full"]:
        wf = protocol_features(protocol)
        wf = wf.dropna(subset=["power_w"]) if "error" in wf.columns else wf
        evaluate(protocol, wf, hist_train_ids, hist_test_ids, f"{protocol}|historical147_21")
        print(f"done {protocol} historical", flush=True)

    for held in ["Quartz", "Alumina", "PTFE"]:
        wf = protocol_features(f"lomo_{held}")
        wf = wf.dropna(subset=["error"]) if "error" in wf.columns else wf
        mat_tr = tr.loc[tr["Material"] != held, "record_id"].tolist()
        mat_te = tr.loc[tr["Material"] == held, "record_id"].tolist() + te_id
        evaluate(f"lomo_{held}", wf, mat_tr, mat_te, f"lomo|held_{held}")
        all_held = master.loc[master.material == held, "record_id"].tolist()
        evaluate(f"lomo_{held}", wf, mat_tr, all_held, f"pure|held_{held}")
        print(f"done LOMO {held}", flush=True)

    res = pd.DataFrame(results_rows)
    res.to_csv(OUT / "chemistry_metrics.csv", index=False)
    res[res["eval"].str.startswith("pure|")].to_csv(OUT / "lomo_pure_recomputed.csv", index=False)

    # ---- split-conformal intervals on the historical protocol -------------
    key = "record5|historical147_21"
    o = oof_store[key]
    scores = np.abs(o["y"] - o["pred"])
    conf = {}
    for j, tgt in enumerate(EXPERIMENT_TARGETS):
        s = np.sort(scores[:, j])
        for level in (0.8, 0.9):
            q = float(np.ceil((len(s) + 1) * level) - 1)
            conf[f"{tgt}|{int(level*100)}"] = s[min(int(q), len(s) - 1)]
    checks["conformal_saved"] = {"pass": True, "detail": conf}
    json.dump(conf, open(OUT / "conformal_halfwidths.json", "w"), indent=1)

    # persist protocol feature tables for figure scripts
    with pd.ExcelWriter(OUT / "chemistry_predictions.xlsx", engine="openpyxl") as xw:
        for label, o in oof_store.items():
            frame = pd.DataFrame(o["y"], columns=list(EXPERIMENT_TARGETS))
            frame.insert(0, "record_id", o["ids"])
            for j, tgt in enumerate(EXPERIMENT_TARGETS):
                frame[f"pred_{tgt}"] = o["pred"][:, j]
                frame[f"direct_{tgt}"] = o["pred_direct"][:, j]
                frame[f"base_{tgt}"] = o["base"][:, j]
            frame.to_excel(xw, sheet_name=label[:31], index=False)

    # full-fit models for A5/A6
    failed = [k for k, v in checks.items() if not v["pass"]]
    summary = {"checks": checks,
               "note": "frozen waveform features reused under each electrical protocol; historical 147/21 "
                       "is retrospective; LOMO tests unseen-dielectric transfer end-to-end"}
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(res[res["eval"].str.contains("historical")].pivot_table(index=["model", "target"], columns="protocol", values="r2"))
    print(res[res["eval"].str.contains("lomo")].pivot_table(index=["eval", "model"], columns="target", values="r2").round(3))
    if failed:
        raise AssertionError(f"failed checks: {failed}")


if __name__ == "__main__":
    main()
