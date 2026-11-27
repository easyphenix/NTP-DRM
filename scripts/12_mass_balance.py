#!/usr/bin/env python3
"""Elemental mass balance, flow-expansion factor phi_flow and specific energy metrics.

Method (elemental conservation; no constant-flow assumption):
  x_j   : calibrated dry-basis outlet mole fractions (GC; 273 K cold trap -> H2O removed)
  S_C,S_H,S_O : C/H/O atoms per mol dry outlet gas
  resid : 1 - sum(x_j) -> assigned to condensable/unmeasured (H2O upper bound)
  phi   : outlet/inlet total molar flow ratio, from H balance  phi*(S_H + 2*resid) = 2,
          capped by C_s = 1 - phi*S_C >= 0
  C_s   : solid carbon per mol feed (from C balance)
  O_resid = phi*(S_O + resid) - 1   (validation residual only)
  X_lab = 1 - 2 x_j (concentration basis, reporting convention)
  X_phi = 1 - phi x_j / 0.5 (molar-flow basis)
  SEI_sg   = P / [phi*F*(x_H2+x_CO)]   kWh Nm-3 syngas (measured product basis)
  SEI_feed = P / [0.5*F*(X_phi_CH4+X_phi_CO2)]  kWh Nm-3 converted feed
  E_xi     = P / (4*xi) ideal-DRM lower reference, xi = 0.5*F*min(X_lab)

Probes (asserted):
  * PZT X_lab reproduces 0.891/0.856 (+-0.003)
  * PZT phi in [1.55,1.80]; C_s in [-0.01,0.06]; |O_resid| <= 0.04
  * per-material median Y_E(CH4, lab) matches SI Table 12 within 0.006
Outputs: data/processed/mass_balance_records.csv, mass_balance_summary.csv
"""
import csv, sys, statistics as st
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "processed" / "master_electrical_168.csv"
OUT = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

SCCM_TO_MOL_S = 1e-6 / 0.022414 / 60.0  # Nm3 basis 0 degC
def sei_kWh_per_Nm3(P_W, sccm): return P_W / (sccm * 6e-5) / 1000.0

def balance(F, P, xC, xD, xH2, xCO, xE, xT, xA):
    S_C = xC + xD + xCO + 2 * (xE + xT + xA)
    S_H = 4 * xC + 2 * xH2 + 6 * xE + 4 * xT + 2 * xA
    S_O = 2 * xD + xCO
    resid = max(0.0, 1 - (xC + xD + xH2 + xCO + xE + xT + xA))
    phi_H = 2.0 / (S_H + 2 * resid) if S_H > 0 else float("nan")
    phi_C = 1.0 / S_C if S_C > 0 else float("nan")
    phi = min(phi_H, phi_C)
    C_s = 1 - phi * S_C
    O_resid = phi * (S_O + resid) - 1
    XlC, XlD = 1 - 2 * xC, 1 - 2 * xD
    XpC, XpD = 1 - phi * xC / 0.5, 1 - phi * xD / 0.5
    R_sg = phi * F * (xH2 + xCO)
    R_conv = 0.5 * F * (XpC + XpD)
    xi = 0.5 * F * min(XpC, XpD)
    return dict(
        phi=phi, C_s=C_s, O_resid=O_resid, resid=resid,
        X_lab_CH4=XlC, X_lab_CO2=XlD, X_phi_CH4=XpC, X_phi_CO2=XpD,
        Y_E_lab_umol_J=(0.5 * F * XlC * SCCM_TO_MOL_S) / P * 1e6,
        R_sg_sccm=R_sg, SEI_sg_kWh_Nm3=sei_kWh_per_Nm3(P, R_sg),
        SEI_feed_kWh_Nm3=sei_kWh_per_Nm3(P, R_conv),
        E_xi_kWh_Nm3=sei_kWh_per_Nm3(P, 4 * xi),
    )

rows = []
with open(MASTER) as f:
    for r in csv.DictReader(f):
        if not r["gc_CH4_frac"]:
            continue
        g = lambda k: float(r[k])
        b = balance(g("flow_sccm"), g("power_W"), g("gc_CH4_frac"), g("gc_CO2_x_frac"),
                    g("gc_H2_frac"), g("gc_CO_frac"), g("gc_C2H6_frac"),
                    g("gc_C2H4_frac"), g("gc_C2H2_frac"))
        rows.append(dict(record=r.get("record_id", ""), material=r["material"],
                         flow_sccm=g("flow_sccm"), power_W=g("power_W"), **b))

# PZT row from the experimental workbook (last row; CH4 TCD primary, FID sensitivity)
try:
    import openpyxl
    wb = openpyxl.load_workbook(ROOT / "data" / "raw_1022" / "experimental_data.xlsx", data_only=True)
    ws = wb[wb.sheetnames[0]]
    last = [c.value for c in ws[ws.max_row]]
    # header: ..., Concentration_CH4-FID(21) ... map by name
    hdr = [c.value for c in ws[1]]
    def col(name):
        i = hdr.index(name)
        v = last[i]
        return float(v) if v not in (None, "") else 0.0
    pzt_x = dict(xC=col("Concentration_CH4-TCD"), xD=col("Concentration_CO2"), xH2=col("Concentration_H2"),
                 xCO=col("Concentration_CO"), xE=col("Concentration_C2H6"), xT=col("Concentration_C2H4"),
                 xA=col("Concentration_C2H2"))
    pzt_f = dict(pzt_x, xC=col("Concentration_CH4-FID"))
    for tag, x in (("PZT-TCD", pzt_x), ("PZT-FID", pzt_f)):
        b = balance(40.0, 29.05, x["xC"], x["xD"], x["xH2"], x["xCO"], x["xE"], x["T"] if "T" in x else x["xT"], x["xA"])
        rows.append(dict(record=tag, material="PZT", flow_sccm=40.0, power_W=29.05, **b))
    print("PZT row loaded from workbook:", tag)
except Exception as e:  # keep explicit: PZT must be present
    print("ERROR reading PZT workbook row:", e); sys.exit(1)

fields = list(rows[0].keys())
with open(OUT / "mass_balance_records.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for r in rows: w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

def med(vs): return st.median(vs)
summ = []
for mat in ("Alumina", "Quartz", "PTFE", "PZT"):
    m = [r for r in rows if r["material"] == mat and not r["record"].startswith("PZT-F")]
    if not m: continue
    q = lambda k: st.quantiles([r[k] for r in m], n=4) if len(m) > 2 else (float("nan"),) * 3
    summ.append(dict(material=mat, n=len(m),
        phi_med=med([r["phi"] for r in m]), phi_lo=q("phi")[0], phi_hi=q("phi")[2],
        C_s_med=med([max(0.0, r["C_s"]) for r in m]), O_resid_med=med([r["O_resid"] for r in m]),
        XlabC_med=med([r["X_lab_CH4"] for r in m]), XphiC_med=med([r["X_phi_CH4"] for r in m]),
        YE_lab_med=med([r["Y_E_lab_umol_J"] for r in m]),
        SEIsg_med=med([r["SEI_sg_kWh_Nm3"] for r in m]),
        SEIfeed_med=med([r["SEI_feed_kWh_Nm3"] for r in m]),
        Exi_med=med([r["E_xi_kWh_Nm3"] for r in m])))
with open(OUT / "mass_balance_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader()
    for r in summ: w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})

# Overall conventional-record medians
conv = [r for r in rows if r["material"] != "PZT"]
print(f"conventional SEI_sg overall median {med([r['SEI_sg_kWh_Nm3'] for r in conv]):.1f} "
      f"(IQR {st.quantiles([r['SEI_sg_kWh_Nm3'] for r in conv], n=4)[0]:.1f}-"
      f"{st.quantiles([r['SEI_sg_kWh_Nm3'] for r in conv], n=4)[2]:.1f})")
print(f"conventional E_xi overall median {med([r['E_xi_kWh_Nm3'] for r in conv]):.1f}")

# probes
pz = [r for r in rows if r["record"] == "PZT-TCD"][0]
assert abs(pz["X_lab_CH4"] - 0.891) < 0.003 and abs(pz["X_lab_CO2"] - 0.856) < 0.003
assert 1.55 <= pz["phi"] <= 1.80 and -0.01 <= pz["C_s"] <= 0.06 and abs(pz["O_resid"]) <= 0.04
t12 = {"Alumina": 0.044, "Quartz": 0.094, "PTFE": 0.144}
for s in summ:
    if s["material"] in t12:
        assert abs(s["YE_lab_med"] - t12[s["material"]]) < 0.006, s["material"]
    assert 0.8 <= s["phi_med"] <= 2.0
assert abs(pz["Y_E_lab_umol_J"] - 0.456) < 0.005
for r in rows:
    assert r["phi"] > 0 and r["SEI_sg_kWh_Nm3"] > 0
print("PROBES OK")
for s in summ: print(s)
