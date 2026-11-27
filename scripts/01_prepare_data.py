"""Build processed experimental and simulation tables and run input consistency checks.

Summary statistics and check results are written to ``results/A1_data_contract.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ntp_drm_v2 import dataio as D

TOL = 1e-9
report: dict = {"checks": {}}


def check(name: str, ok: bool, detail=None):
    report["checks"][name] = {"pass": bool(ok), "detail": detail}
    if not ok:
        raise AssertionError(f"{name}: {detail}")


def main() -> None:
    master = D.load_master()
    ext = D.load_external()
    tr = D.load_chem_train()
    te = D.load_chem_test()
    sim = D.load_simdb()

    # ---- sizes -----------------------------------------------------------
    check("row_counts", [len(master), len(ext), len(tr), len(te), len(sim)] == [168, 75, 147, 21, 2264],
          [len(master), len(ext), len(tr), len(te), len(sim)])
    check("materials_168", master["material"].value_counts().to_dict() == {"Alumina": 77, "Quartz": 55, "PTFE": 36},
          master["material"].value_counts().to_dict())
    check("gaps_168", master["gap_mm"].value_counts().to_dict() == {3: 66, 2: 57, 1: 45},
          master["gap_mm"].value_counts().to_dict())
    check("materials_75", ext["material"].value_counts().to_dict() == {"Quartz": 74, "PTFE": 1},
          ext["material"].value_counts().to_dict())

    # ---- internal duplicate-column consistency in master -----------------
    dup_pairs = [("legacy_Gap_mm_x", "gap_mm"), ("legacy_Gap_mm_y", "gap_mm"),
                 ("legacy_Freq_kHz_x", "freq_khz"), ("legacy_Freq_kHz_y", "freq_khz"),
                 ("legacy_Flow_sccm_x", "flow_sccm"), ("legacy_Flow_sccm_y", "flow_sccm"),
                 ("nominal_Vpp_set_kV", "nominal_Vpp_set_kV_dup")]
    dup_report = {}
    for a, b in dup_pairs:
        if a in master.columns:
            n_bad = int((~np.isclose(master[a], master[b], rtol=0, atol=TOL)).sum())
            dup_report[f"{a} vs {b}"] = n_bad
    check("duplicate_operating_columns_identical", all(v == 0 for v in dup_report.values()), dup_report)

    # measured vs nominal drive: measured Vpp sits 0.85-0.94x the set Vpp;
    # nominal Va setpoint x2 diverges from measured Vpp for alumina (known).
    ratio_meas_nom = master["vpp_kv"] / master["nominal_Vpp_set_kV"]
    n_vdiff = int((~np.isclose(master["nominal_Va_set_kV"], master["vpp_kv"] / 2.0, atol=1e-3)).sum())
    report["checks"]["measured_vs_nominal_drive"] = {
        "pass": bool(ratio_meas_nom.between(0.6, 1.3).all()),
        "detail": {"measured_over_set_vpp_min": float(ratio_meas_nom.min()),
                   "measured_over_set_vpp_max": float(ratio_meas_nom.max()),
                   "rows_where_2x_nominal_Va_differs_from_measured_vpp": n_vdiff,
                   "by_material": master.loc[~np.isclose(master["nominal_Va_set_kV"],
                                                        master["vpp_kv"] / 2.0, atol=1e-3),
                                             "material"].value_counts().to_dict(),
                   "note": "Measured peak-to-peak voltage vpp_kv is used as the electrical drive; setpoints are retained alongside."}}

    # ---- conversion identities -------------------------------------------
    ok1 = np.isclose(master["conv_CH4_exp"], 1 - 2 * master["gc_CH4_frac"], atol=1e-9)
    check("conv_CH4_identity", ok1.all(), int((~ok1).sum()))
    cand = {
        "1-2*CO2_x": 1 - 2 * master["gc_CO2_x_frac"],
    }
    diffs = {k: float(np.abs(master["conv_CO2_exp"] - v).max()) for k, v in cand.items()}
    best = min(diffs, key=diffs.get)
    check("conv_CO2_identity", diffs[best] < 1e-9, {"identity": best, "max_abs_diff": diffs[best]})
    inlet_co2_const = bool(np.isclose(master["gc_CO2_y_frac"], 0.5, atol=1e-6).all())
    inlet_ch4_const = bool(np.isclose(master["gc_CH4_alt_frac"], 0.5, atol=1e-6).all())
    report["checks"]["inlet_fractions"] = {"pass": True, "detail": {
        "CO2_inlet_col(gc_CO2_y)_=0.5": inlet_co2_const, "CH4_inlet_col(gc_CH4_alt)_=0.5": inlet_ch4_const}}

    # ---- chem train/test join to master by condition key -----------------
    km = D.join_key(pd.read_csv(D.DATA / "original" / "data" / "master_electrical_168.csv"))
    kt = D.join_key(tr)
    ke = D.join_key(te)
    master_keys = km.apply(tuple, axis=1)
    miss_tr = int((~kt.apply(tuple, axis=1).isin(set(master_keys))).sum())
    miss_te = int((~ke.apply(tuple, axis=1).isin(set(master_keys))).sum())
    check("chem_train_join", miss_tr == 0, {"unmatched": miss_tr})
    check("chem_test_join", miss_te == 0, {"unmatched": miss_te})
    used = set(ke.apply(tuple, axis=1))
    test_master_rows = km.index[km.apply(tuple, axis=1).isin(used)].tolist()
    report["checks"]["chem_test_master_rows"] = {"pass": True,
                                                 "detail": {"n": len(test_master_rows),
                                                            "first": int(min(test_master_rows)) + 1,
                                                            "last": int(max(test_master_rows)) + 1}}

    # ---- external 75 completeness ----------------------------------------
    n_missing_cols = ext[["power_W", "liss_Cgas_pF", "liss_Cdie_pF", "liss_Ctot_pF",
                          "liss_Qpp_nC", "liss_Qhalf_nC", "liss_Qdis_nC"]].isna().any(axis=1)
    report["checks"]["external_missing_profile"] = {"pass": bool(int(n_missing_cols.sum()) == 1),
                                                    "detail": {"rows_with_missing": int(n_missing_cols.sum())}}
    report["external_grid"] = {"freq_khz": sorted(ext["freq_khz"].unique().tolist()),
                               "flow_sccm": sorted(ext["flow_sccm"].unique().tolist()),
                               "gap_mm": sorted(ext["gap_mm"].unique().tolist())}
    report["master_grid"] = {"freq_khz": sorted(master["freq_khz"].unique().tolist()),
                             "flow_sccm": sorted(master["flow_sccm"].unique().tolist()),
                             "vpp_kv": sorted(master["vpp_kv"].round(6).unique().tolist())}

    # ---- simdb contract ---------------------------------------------------
    frac_sum = sim[["O2_f", "H2O_f", "H2O2_f", "CO_f", "CO2_f", "CH3OH_f", "CH4_f", "C2H6_f",
                    "C2H4_f", "C2H2_f", "CH3CHO_f", "C2H5OH_f", "H2_f", "C3H6_f", "C3H8_f", "C_f"]].sum(axis=1)
    check("simdb_fraction_normalization", bool(np.allclose(frac_sum, 1.0, atol=1e-12)),
          float(np.abs(frac_sum - 1.0).max()))
    check("simdb_no_nan", not sim.isna().any().any(), None)
    sim_inputs_in_db = [c for c in D.SIM_INPUTS if c in sim.columns]  # R_time_s is derived downstream
    sim_keys = sim[sim_inputs_in_db].apply(tuple, axis=1)
    check("simdb_input_keys_unique", not sim_keys.duplicated().any(), int(sim_keys.duplicated().sum()))
    report["simdb_grid"] = {c: sorted(sim[c].unique().tolist())[:25] for c in sim_inputs_in_db}
    report["simdb_grid"]["n_sigma"] = int(sim["sigma_mm"].nunique())

    # ---- waveform inventory ------------------------------------------------
    wf_hashes = json.load(open(D.DATA / "raw_1022" / "waveform_hashes.json"))
    import re
    bases = set()
    odd_names = []
    for name in wf_hashes:
        stem = name[:-4]
        head = stem.split("-")[0]
        mo = re.match(r"^(\d+)", head)
        if mo:
            bases.add(int(mo.group(1)))
            if head != mo.group(1):
                odd_names.append(name)
        else:
            odd_names.append(name)
    check("waveform_files", len(wf_hashes) == 816, len(wf_hashes))
    report["waveforms"] = {"distinct_base_ids": len(bases), "base_id_min": min(bases), "base_id_max": max(bases),
                           "names_with_nonnumeric_suffix": sorted(odd_names)}

    # ---- processed outputs --------------------------------------------------
    D.PROCESSED.mkdir(exist_ok=True)
    master.to_csv(D.PROCESSED / "master_electrical_168.csv", index=False)
    ext.to_csv(D.PROCESSED / "electrical_external_75.csv", index=False)
    tr.to_csv(D.PROCESSED / "chem_train_147_raw.csv", index=False)
    te.to_csv(D.PROCESSED / "chem_test_21_raw.csv", index=False)
    sim.to_csv(D.PROCESSED / "simdb_2264.csv", index=False)

    report["processed_sha256"] = {p.name: D.sha256_file(p) for p in sorted(D.PROCESSED.glob("*.csv"))}
    report["generated"] = "2026-11-06"
    D.RESULTS.mkdir(exist_ok=True)
    with open(D.RESULTS / "A1_data_contract.json", "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v["pass"] for k, v in report["checks"].items()}, indent=1))
    print("A1 done. processed:", [p.name for p in sorted(D.PROCESSED.glob("*.csv"))])


if __name__ == "__main__":
    main()
