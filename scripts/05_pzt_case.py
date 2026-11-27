"""PZT geometry evaluation and parameter sensitivity analysis.

Models (electrical RF, Stage-1 surrogate and residual correction) fitted on the
168 conventional-dielectric records and 2,264 simulator records are evaluated at
the PZT reactor geometry (eps_r ~3200, 12.5 mm gap, 8.5 kHz, 40 sccm; active
length sensitivity 50-150 mm) and compared with the PZT waveform and GC records.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ntp_drm_v2 import dataio as D
from ntp_drm_v2 import electrical as E
from ntp_drm_v2 import priors as P
from ntp_drm_v2 import waveforms as W

import importlib.util
spec = importlib.util.spec_from_file_location("s04", Path(__file__).with_name("04_design_map.py"))
s04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s04)
s03 = s04.s03

OUT = D.RESULTS / "A6_pzt_case"
SURR = s04.SURR
EPS_PZT = 3200.0


def chemistry_chain(elec, stage1, resid, eps_r, gap, vpp_kv, flow, cd, cg, vb, vs, kp, conf):
    vb_o, vs_o = E.order_thresholds(vb, vs)
    vals = (vpp_kv * 500, 8.5e3, cd * 1e-12, cg * 1e-12, vb_o, vs_o, kp)
    events, wave = E.simulate_cycle(vals, dt_s=1e-8, cycles=4)
    met = E.cycle_metrics(wave, vals[2], vals[3])
    power = E.four_vertex_power_w(wave, vals[1], vals[2], vals[3])
    n = E.half_cycle_pulse_count(wave)
    si = s03.mapped_surrogate_inputs(met["weighted_gap_voltage_kv"], met["duty_fraction"], n,
                                     gap, flow, power, eps_r, cd, cg, s03.residence_time_s(gap, flow))
    base = stage1.predict(np.array([[si[f] for f in SURR]]))[0][:7]
    xf = np.array([[np.log10(eps_r), cd, cg, vpp_kv, 8.5, gap, flow, vb, vs, kp,
                    power, met["weighted_gap_voltage_kv"], met["duty_fraction"]] + list(base)])
    fin = base + resid.predict(xf)[0]
    pred = {"power_w": power, "duty": met["duty_fraction"], "n_pulses": n,
            "vg_w_kv": met["weighted_gap_voltage_kv"]}
    for j, tg in enumerate(s03.EXPERIMENT_TARGETS):
        pred[f"base_{tg}"] = float(base[j])
        pred[f"pred_{tg}"] = float(fin[j])
        pred[f"lo80_{tg}"] = float(fin[j] - conf[f"{tg}|80"])
        pred[f"hi80_{tg}"] = float(fin[j] + conf[f"{tg}|80"])
    return pred


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    elec, stage1, resid, conf, const, master = s04.build_models()

    # experimental record
    wb = pd.read_excel(D.DATA / "raw_1022" / "experimental_data.xlsx", sheet_name="Sheet1")
    pz = wb[wb["Material"].astype(str).str.contains("PZT")].iloc[0]
    frac = {"H2": float(pz["Concentration_H2"]), "CO": float(pz["Concentration_CO"]),
            "CH4_FID": float(pz["Concentration_CH4-FID"]), "CH4_TCD": float(pz["Concentration_CH4-TCD"]),
            "CO2": float(pz["Concentration_CO2"])}
    exp = {"conv_CH4_exp_TCD": 1 - 2 * frac["CH4_TCD"], "conv_CH4_exp_FID": 1 - 2 * frac["CH4_FID"],
           "conv_CO2_exp": 1 - 2 * frac["CO2"], "gc_H2_frac": frac["H2"], "gc_CO_frac": frac["CO"],
           "gc_C2H6_frac": float(pz["Concentration_C2H6"]), "gc_C2H4_frac": float(pz["Concentration_C2H4"]),
           "gc_C2H2_frac": float(pz["Concentration_C2H2"])}
    gap, flow, vpp_nom = 12.5, 40.0, 16.9  # operating Vpp from manuscript text (30 W, 12.5 mm)

    # measured layer: waveform inversion of PZT.csv
    inv = W.invert_waveform(D.DATA / "raw_1022" / "waveforms" / "PZT.csv", frequency_khz=8.5)

    # frozen prediction under published fixture geometry (sensitivity on length)
    rows, sens = [], []
    for L in (50.0, 100.0, 150.0):
        cd_g, cg_g = P.cylindrical_priors(EPS_PZT, 4.0, 16.5, 20.0, L)
        vb_g = float(P._paschen(np.array([gap]), const["paschen_a"], const["paschen_b"])[0])
        rec = pd.DataFrame({"relative_permittivity": [EPS_PZT], "gap_mm": [gap], "frequency_khz": [8.5],
                            "measured_vpp_kv": [vpp_nom], "flow_sccm": [flow],
                            "prior_dielectric_capacitance_pf": [cd_g], "prior_gap_capacitance_pf": [cg_g],
                            "prior_breakdown_voltage_v": [vb_g]})
        pr = E.predict_parameters(rec, elec)[0]
        pred = chemistry_chain(elec, stage1, resid, EPS_PZT, gap, vpp_nom, flow, pr[0], pr[1], pr[2], pr[3], pr[4], conf)
        rows.append({"length_mm": L, "prior_Cd_pF": cd_g, "prior_Cg_pF": cg_g, "prior_Vb_V": vb_g,
                     "pred_Cd_pF": pr[0], "pred_Cg_pF": pr[1], "pred_Vb_V": pr[2], "pred_Vs_V": pr[3],
                     "pred_kp": pr[4], **pred})
        for scale in (0.5, 1.0, 2.0):
            if scale != 1.0:
                p2 = chemistry_chain(elec, stage1, resid, EPS_PZT, gap, vpp_nom, flow,
                                     pr[0], pr[1], pr[2], pr[3], pr[4] * scale, conf)
                sens.append({"length_mm": L, "kp_scale": scale, "power_w": p2["power_w"],
                             "conv_CH4": p2["pred_conv_CH4_exp"]})
        for e2 in (2000.0, 4000.0):
            cd2, cg2 = P.cylindrical_priors(e2, 4.0, 16.5, 20.0, L)
            rec2 = rec.copy(); rec2["relative_permittivity"] = e2; rec2["prior_dielectric_capacitance_pf"] = cd2
            pr2 = E.predict_parameters(rec2, elec)[0]
            p3 = chemistry_chain(elec, stage1, resid, e2, gap, vpp_nom, flow, pr2[0], pr2[1], pr2[2], pr2[3], pr2[4], conf)
            sens.append({"length_mm": L, "eps_r": e2, "power_w": p3["power_w"], "conv_CH4": p3["pred_conv_CH4_exp"]})
    base_case = rows[1]  # L=100 mm reference

    pd.DataFrame(rows).to_csv(OUT / "electrical_length_sensitivity.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "sensitivity_kp_eps.csv", index=False)

    err = {"experimental_fractions": frac, "experimental_conversions_convention": exp,
           "waveform_inversion_PZT": inv, "frozen_prediction_L100": base_case,
           "prediction_vs_experiment_abs_error": {
               "conv_CH4": base_case["pred_conv_CH4_exp"] - exp["conv_CH4_exp_TCD"],
               "conv_CO2": base_case["pred_conv_CO2_exp"] - exp["conv_CO2_exp"],
               "H2": base_case["pred_gc_H2_frac"] - exp["gc_H2_frac"],
               "CO": base_case["pred_gc_CO_frac"] - exp["gc_CO_frac"]},
           "note": "electrical prior for PZT uses coaxial formula with published fixture "
                   "dimensions (ID33/OD40/electrode 8mm); active length 100mm assumed and varied "
                   "50-150 mm; PZT operating power taken from delivered waveform inversion "
                   "(workbook row has no power column)."}
    json.dump(err, open(OUT / "pzt_error_budget.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(err["prediction_vs_experiment_abs_error"], indent=1))
    print("inverted:", {k: round(v, 3) for k, v in inv.items() if isinstance(v, float)})
    print("predicted duty:", round(base_case["duty"], 3), " n_pulses:", base_case["n_pulses"],
          " power_w:", round(base_case["power_w"], 1))


if __name__ == "__main__":
    main()
