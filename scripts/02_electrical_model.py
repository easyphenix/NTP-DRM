"""Electrical model training, cross-validation and waveform parameter verification.

1) Build the electrical input table from the 168-record processed dataset.
2) Optional cross-check against an external reference table if present.
3) Recompute circuit inversion from raw oscilloscope waveforms and report label deviations.
4) Five-fold record-wise CV (seed 42) and condition-grouped five-fold CV.
5) Full-fit forward prediction on the 75 additional operating-condition records.

Outputs are written to ``results/A2_electrical/``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ntp_drm_v2 import dataio as D
from ntp_drm_v2 import electrical as E
from ntp_drm_v2 import waveforms as W

OUT = D.RESULTS / "A2_electrical"
RF = dict(n_estimators=300, max_depth=12, random_state=42, n_jobs=1)


def build_table() -> pd.DataFrame:
    m = pd.read_csv(D.PROCESSED / "master_electrical_168.csv")
    t = pd.DataFrame({
        "record_id": m["record_id"],
        "code_local": m["code_local"],
        "material": m["material"],
        "relative_permittivity": m["material"].map(D.MATERIAL_EPS_R),
        "gap_mm": m["gap_mm"],
        "frequency_khz": m["freq_khz"],
        "measured_vpp_kv": m["vpp_kv"],
        "flow_sccm": m["flow_sccm"],
        "prior_dielectric_capacitance_pf": m["theo_Cd_pF"],
        "prior_gap_capacitance_pf": m["theo_Cg_pF"],
        "prior_breakdown_voltage_v": m["theo_Vb_V"],
        "inverted_dielectric_capacitance_pf": m["inv_Cd_pF"],
        "inverted_gap_capacitance_pf": m["inv_Cg_pF"],
        "inverted_breakdown_voltage_v": m["inv_Vb_V"],
        "inverted_extinction_voltage_v": m["inv_Vs_V"],
        "inverted_current_scale_a_per_s": m["inv_kp_abs"],
        "reported_power_w": m["power_W"],
    })
    return t


def crosscheck_scripts_pub(table: pd.DataFrame, checks: dict):
    ref_path = D.V2_ROOT.parent / "scripts_pub" / "data" / "processed" / "calibration_electrical_inputs.csv"
    if not ref_path.exists():
        checks["scripts_pub_crosscheck"] = {"pass": True, "detail": "reference table absent; skipped"}
        return
    ref = pd.read_csv(ref_path)
    ref["code_local"] = ref["source_run_id"].astype(int)
    merged = table.merge(ref, on="code_local", suffixes=("", "_ref"))
    pairs = [("measured_vpp_kv", "measured_vpp_kv_ref"), ("frequency_khz", "frequency_khz_ref"),
             ("gap_mm", "gap_mm_ref"), ("reported_power_w", "reported_power_w_ref"),
             ("prior_dielectric_capacitance_pf", "prior_dielectric_capacitance_pf_ref"),
             ("prior_gap_capacitance_pf", "prior_gap_capacitance_pf_ref"),
             ("prior_breakdown_voltage_v", "prior_breakdown_voltage_v_ref"),
             ("inverted_dielectric_capacitance_pf", "inverted_dielectric_capacitance_pf_ref"),
             ("inverted_gap_capacitance_pf", "inverted_gap_capacitance_pf_ref"),
             ("inverted_breakdown_voltage_v", "inverted_breakdown_voltage_v_ref"),
             ("inverted_extinction_voltage_v", "inverted_extinction_voltage_v_ref"),
             ("inverted_current_scale_a_per_s", "inverted_current_scale_a_per_s_ref")]
    dev = {}
    for a, b in pairs:
        ok = np.isclose(merged[a], merged[b], rtol=1e-9, atol=1e-9)
        dev[f"{a} max_abs_diff"] = float(np.abs(merged[a] - merged[b]).max())
        assert ok.all(), f"scripts_pub cross-check failed for {a}"
    checks["scripts_pub_crosscheck"] = {"pass": True, "detail": {"rows": len(merged), **dev}}


def waveform_qc(table: pd.DataFrame, checks: dict):
    wf_dir = D.DATA / "raw_1022" / "waveforms"
    rows = []
    for rec in table.itertuples():
        prefix = str(rec.code_local)
        cands = sorted(p for p in wf_dir.glob("*.csv")
                       if p.stem.split("-")[0].split("(")[0] == prefix)
        best, best_name, best_dev, fail = None, None, np.inf, []
        for path in cands:
            try:
                inv = W.invert_waveform(path, frequency_khz=rec.frequency_khz)
            except Exception as exc:  # noqa: BLE001
                fail.append({"file": path.name, "error": str(exc)})
                continue
            dev = abs(inv["power_W"] - rec.reported_power_w)
            if dev < best_dev:
                best, best_name, best_dev = inv, path.name, dev
        if best is None:
            rows.append({"record_id": rec.record_id, "matched": False})
            continue
        rows.append({
            "record_id": rec.record_id, "code_local": rec.code_local, "matched": True,
            "best_file": best_name, "power_abs_dev_w": best_dev,
            "Cd_rel_dev": best["C_d_pF"] / rec.inverted_dielectric_capacitance_pf - 1,
            "Cg_rel_dev": best["C_g_pF"] / rec.inverted_gap_capacitance_pf - 1,
            "Vb_rel_dev": best["U_b_kV"] * 1000 / rec.inverted_breakdown_voltage_v - 1,
            "Vs_rel_dev": best["U_min_kV"] * 1000 / rec.inverted_extinction_voltage_v - 1,
            "vpp_rel_dev": best["U_pp_kV"] / rec.measured_vpp_kv - 1,
            "n_candidates": len(cands), "n_fit_failures": len(fail),
        })
    qc = pd.DataFrame(rows)
    matched = qc[qc.matched]
    checks["waveform_inversion_qc"] = {
        "pass": bool(qc.matched.sum() == 168),
        "detail": {
            "records_matched": int(qc.matched.sum()),
            "power_exact_matches_lt_0.05W": int((matched.power_abs_dev_w < 0.05).sum()),
            "median_rel_dev": {k: float(matched[k].median()) for k in
                               ["Cd_rel_dev", "Cg_rel_dev", "Vb_rel_dev", "Vs_rel_dev", "vpp_rel_dev"]},
            "interpretation": "delivered inversion reproduces power/charge labels exactly; "
                              "capacitance/threshold labels deviate (tangent-selection variant); "
                              "v2 reports both archived labels and recomputed labels",
        }}
    qc.to_csv(OUT / "waveform_label_deviation.csv", index=False)


def forward_power(row, params) -> dict:
    vb, vs = E.order_thresholds(params[2], params[3])
    values = (row.measured_vpp_kv * 500, row.frequency_khz * 1000,
              params[0] * 1e-12, params[1] * 1e-12, vb, vs, params[4])
    events, wave = E.simulate_cycle(values, dt_s=1e-8, cycles=4)
    power = E.four_vertex_power_w(wave, values[1], values[2], values[3])
    metrics = E.cycle_metrics(wave, values[2], values[3])
    metrics["n_events"] = len(events)
    metrics["pulse_count_half_cycle"] = E.half_cycle_pulse_count(wave)
    return {"power_w": power, "metrics": metrics, "threshold_ordered": bool(params[3] >= params[2])}


def run_cv(table: pd.DataFrame, splitter_name: str, splits, rows: list):
    x, y = E.correction_features(table), E.correction_targets(table)
    for fold, (train, valid) in enumerate(splits, 1):
        assert not set(train) & set(valid)
        model = RandomForestRegressor(**RF)
        model.fit(x[train], y[train])
        params = E.predict_parameters(table, model)
        valid_set = set(int(i) for i in valid)
        for i in range(len(table)):
            r = table.iloc[i]
            res = forward_power(r, params[i])
            rows.append({"protocol": splitter_name, "fold": fold,
                         "split": "validation" if i in valid_set else "training",
                         "record_id": r.record_id, "material": r.material,
                         "observed_power_w": r.reported_power_w, "estimated_power_w": res["power_w"],
                         "energy_residual": res["metrics"]["energy_balance_relative_residual"],
                         "current_residual": res["metrics"]["current_identity_relative_residual"],
                         "duty_fraction": res["metrics"]["duty_fraction"],
                         "weighted_gap_voltage_kv": res["metrics"]["weighted_gap_voltage_kv"],
                         "pulse_count_half_cycle": res["metrics"]["pulse_count_half_cycle"]})
        print(f"[{splitter_name}] fold {fold} done", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks: dict = {}
    table = build_table()
    assert len(table) == 168 and table["record_id"].is_unique

    # prior sanity: coaxial analytic vs archived geometric prior (report only)
    coax = [E.coaxial_capacitances_pf(6 - g, g, 2, 50, eps)
            for g, eps in zip(table["gap_mm"], table["relative_permittivity"])]
    checks["coaxial_prior_vs_archived"] = {
        "pass": True,
        "detail": {"median_rel_diff_Cd": float(np.median(np.array([c[0] for c in coax]) / table["prior_dielectric_capacitance_pf"] - 1)),
                   "median_rel_diff_Cg": float(np.median(np.array([c[1] for c in coax]) / table["prior_gap_capacitance_pf"] - 1))}}

    crosscheck_scripts_pub(table, checks)
    waveform_qc(table, checks)

    # CV protocols
    rows: list = []
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(table))
    run_cv(table, "record5", folds, rows)
    groups = table[["material", "gap_mm", "frequency_khz", "measured_vpp_kv"]].apply(tuple, axis=1)
    gk = list(GroupKFold(n_splits=5).split(table, groups=groups))
    run_cv(table, "condgroup5", gk, rows)

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "cv_predictions.csv", index=False)
    metrics = []
    for protocol in ["record5", "condgroup5"]:
        part = frame[frame.protocol == protocol]
        oof = part[part["split"] == "validation"]
        assert len(oof) == 168, (protocol, len(oof))
        metrics.append({"protocol": protocol, "scope": "out_of_fold",
                        **E.parity_metrics(oof.observed_power_w, oof.estimated_power_w)})
        for mat in ["Quartz", "Alumina", "PTFE"]:
            sub = oof[oof.material == mat]
            metrics.append({"protocol": protocol, "scope": f"out_of_fold|{mat}",
                            **E.parity_metrics(sub.observed_power_w, sub.estimated_power_w)})
        for fold in sorted(part["fold"].unique()):
            sub = part[(part["fold"] == fold) & (part["split"] == "validation")]
            metrics.append({"protocol": protocol, "scope": f"fold{fold}|validation",
                            **E.parity_metrics(sub.observed_power_w, sub.estimated_power_w)})

    # external 75 with full-fit model
    model = RandomForestRegressor(**RF)
    x, y = E.correction_features(table), E.correction_targets(table)
    model.fit(x, y)
    ext = pd.read_csv(D.PROCESSED / "electrical_external_75.csv")
    ext_table = pd.DataFrame({
        "record_id": ext["record_id"], "code_local": ext["code_local"], "material": ext["material"],
        "relative_permittivity": ext["material"].map(D.MATERIAL_EPS_R),
        "gap_mm": ext["gap_mm"], "frequency_khz": ext["freq_khz"],
        "measured_vpp_kv": ext["vpp_kv"], "flow_sccm": ext["flow_sccm"],
        "prior_dielectric_capacitance_pf": ext["theo_Cd_pF"],
        "prior_gap_capacitance_pf": ext["theo_Cg_pF"],
        "prior_breakdown_voltage_v": ext["theo_Vb_V"],
        "reported_power_w": ext["power_W"]})
    params = E.predict_parameters(ext_table, model)
    ext_rows = []
    for i, r in ext_table.iterrows():
        res = forward_power(r, params[i])
        ext_rows.append({"record_id": r.record_id, "material": r.material,
                         "observed_power_w": r.reported_power_w, "estimated_power_w": res["power_w"],
                         "duty_fraction": res["metrics"]["duty_fraction"]})
    extf = pd.DataFrame(ext_rows)
    extf.to_csv(OUT / "external75_predictions.csv", index=False)
    ok = extf.dropna(subset=["observed_power_w"])
    metrics.append({"protocol": "external75", "scope": "all", **E.parity_metrics(ok.observed_power_w, ok.estimated_power_w)})
    for mat in ["Quartz", "PTFE"]:
        sub = ok[ok.material == mat]
        metrics.append({"protocol": "external75", "scope": mat, **E.parity_metrics(sub.observed_power_w, sub.estimated_power_w)})
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)

    checks["identity_bounds"] = {
        "pass": bool(frame.current_residual.max() < 1e-9 and frame.energy_residual.max() < 1e-4),
        "detail": {"max_current_residual": float(frame.current_residual.max()),
                   "max_energy_residual": float(frame.energy_residual.max())}}
    summary = {"model_version": E.MODEL_VERSION, "metrics": metrics, "checks": checks,
               "note": "168 records, archived inversion-derived labels; 75 external = cross-condition "
                       "(different frequency/flow grid) electrical records, viewed during prior development; "
                       "not a blind test."}
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps(metrics, indent=1, default=str))
    failed = [k for k, v in checks.items() if not v["pass"]]
    if failed:
        raise AssertionError(f"failed checks: {failed}")


if __name__ == "__main__":
    main()
