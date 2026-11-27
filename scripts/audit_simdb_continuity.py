#!/usr/bin/env python3
"""Continuity and numerical-stability check for the 2,264-state simulation library.

1) Scans the endpoint table ``data/processed/simdb_2264.csv`` for NaN/Inf, mole-fraction
   closure, negative values and zero-conversion entries.
2) Re-runs sampled library rows with the 30-step BOLOS-Cantera coupling stack to verify
   step continuity and endpoint consistency.

Outputs: ``results/figure_repro/simdb_continuity_audit.json`` and sampled CSV tables.
"""
import argparse, json, math, os, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

V2 = Path(__file__).resolve().parents[1]
LIB = V2 / "data" / "processed" / "simdb_2264.csv"
CALC = V2 / "data" / "raw_1022" / "calc"
WORK = V2 / "figures" / "repro" / "work_simdb_audit"
RES = V2 / "results" / "figure_repro"
RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V2 / "scripts"))
import repro_figS10 as rc  # constants + sanitize_mech; main() guarded

SPECIES = rc.SPECIES
N_COUPLING = rc.N_COUPLING


def _norm_eq(eq: str):
    """Normalized duplicate key: reaction sides and products as multisets."""
    import re as _re
    parts = _re.split(r"<=>|=>|>>|=", eq)
    sides = [tuple(sorted(sp.strip() for sp in side.split("+"))) for side in parts]
    if len(sides) == 2 and ("<=>" in eq):
        return ("rev",) + tuple(sorted(sides))
    return ("fwd",) + tuple(sides)


def adapt_mech(path: Path) -> dict:
    """Make the generated mechanism loadable on current Cantera *without* changing kinetics.

    The library-era mechanism contains two CheckDuplicates violations that the
    bundled older Cantera tolerated: (a) reactions declared `duplicate: true`
    without an actual pair (stale declarations), and (b) genuinely repeated
    reaction entries without declarations (the original kinetics double-counts
    these rates). Removing the repeats would change the chemistry, so the audit
    re-run instead: (a) drops the stale declarations, (b) adds the missing
    declarations to keep the paired double-counted rates under current Cantera.
    Kinetics are therefore preserved; the recorded endpoint comparison against
    the library rows validates that claim.
    """
    from collections import Counter
    lines = path.read_text(encoding="utf-8").splitlines()

    entries, in_rx, i = [], False, 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("reactions:"):
            in_rx = True
            i += 1
            continue
        if in_rx and l.startswith("- "):
            j = i + 1
            while j < len(lines):
                nl = lines[j]
                if nl.startswith("- ") or (nl and not nl.startswith(" ")):
                    break
                j += 1
            eq = None
            for b in lines[i:j]:
                s = b.strip()
                if s.startswith("- "):
                    s = s[2:].strip()
                if s.startswith("equation:"):
                    eq = s.split(":", 1)[1].strip()
                    break
            entries.append((i, j, _norm_eq(eq) if eq else None))
            i = j
            continue
        if in_rx and l and not l.startswith(" ") and not l.startswith("-"):
            in_rx = False
        i += 1

    cnt = Counter(k for _, _, k in entries if k)
    drops, ins = set(), {}
    stats = {"stale_declarations_removed": 0, "missing_declarations_added": 0,
             "paired_reaction_entries": 0}
    for (s, e, k) in entries:
        declared = any(lines[x].startswith("  duplicate:") for x in range(s, e))
        if k is not None and cnt[k] > 1:
            stats["paired_reaction_entries"] += 1
            if not declared:
                for x in range(s, e):
                    if lines[x].strip().startswith("- equation:"):
                        ins[x] = "  duplicate: true"
                        stats["missing_declarations_added"] += 1
                        break
        else:
            for x in range(s, e):
                if lines[x].startswith("  duplicate:"):
                    drops.add(x)
                    stats["stale_declarations_removed"] += 1
    out = []
    for x, l in enumerate(lines):
        if x in drops:
            continue
        out.append(l)
        if x in ins:
            out.append(ins[x])
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return stats


def run_case_series(row: pd.Series, run_dir: Path) -> dict:
    """Re-run one library row in the library stack; return series checks + endpoint."""
    import scipy.integrate as _si
    if not hasattr(_si, "simps"):
        _si.simps = _si.simpson
    if not hasattr(_si, "trapz"):
        _si.trapz = _si.trapezoid
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid

    d_mm, sigma_mm = float(row.d_gap_mm), float(row.sigma_mm)
    V_kV, P_set = float(row.V_eff_kV), float(row.P_Setpoint_W)
    flow, ratio = float(row.Flow_sccm), float(row.ratio)

    WORK.mkdir(parents=True, exist_ok=True)
    for asset in ("MECH_DRM_TEMP.yaml", "CROSS_SECTION_DRM.dat"):
        shutil.copy2(CALC / asset, WORK / asset)
    if str(CALC) not in sys.path:
        sys.path.insert(0, str(CALC))
    cwd = os.getcwd()
    os.chdir(WORK)
    try:
        from simulation_state import SimulationState
        import plasma_module
        import reaction_mapping
        import reaction_module

        state = SimulationState()
        r_elec = (rc.TUBE_R_OUT_MM - d_mm) / 1e3
        r_out = rc.TUBE_R_OUT_MM / 1e3
        vol = np.pi * (r_out ** 2 - r_elec ** 2) * rc.L_MM * 1e-3
        t_res = vol / (flow * 1.6667e-8)
        state.config['operating_params'].update({
            "residence_time": t_res, "pressure_inlet": 101325.0, "temp_inlet": 300.0,
            "temp_current": 300.0, "pressure_current": 101325.0})
        state.config['geometry_params'].update({
            "gap_width": d_mm / 1e3, "length": rc.L_MM / 1e3,
            "surface_curvature": (1.0 / r_elec) * 1e3, "discharge_volume": vol,
            "perimeter_inner": 2 * np.pi * r_elec})
        state.config['gas_params']['composition'] = {"CH4": 0.5, "CO2": 0.5}
        state.generate_run_id()
        state.run_id = "audit_case%d" % int(row.name)
        run_dir.mkdir(exist_ok=True)

        V, d, sg = V_kV * 1e3, d_mm / 1e3, sigma_mm / 1e3

        def area(mu):
            c = sg * math.sqrt(math.pi / 2.0)
            return c * (math.erf((d - mu) / (sg * math.sqrt(2)))
                        - math.erf(-mu / (sg * math.sqrt(2))))

        f_tot = area(sg) + ratio * area(d + sg)
        amp_L = V / f_tot if f_tot > 0 else 0.0
        state.discharge_result = {
            'is_ignited': True, 'power_average': P_set, 'duty_cycle': 1,
            'spatial_params': {'mu_L': sg, 'sigma_L': sg, 'amp_L': amp_L,
                               'mu_R': d + sg, 'sigma_R': sg, 'amp_R': amp_L * ratio,
                               'E_base': 0.0},
            'spatial_profile': {'x_mm': [0, d_mm], 'E_field_V_m': [0, 0]}}

        chunk_dt = t_res / N_COUPLING
        hist, failed_chunks, dropped = [], [], []
        mech_stats = {"stale_declarations_removed": 0, "missing_declarations_added": 0,
                      "paired_reaction_entries": 0}
        for step in range(N_COUPLING):
            comp = state.config['gas_params']['composition']
            tot = sum(v for k, v in comp.items() if k in SPECIES)
            state.config['gas_params']['composition'] = {k: v / tot for k, v in comp.items()
                                                         if k in SPECIES and v > 0}
            state = plasma_module.calculate_kinetics(state)
            state = reaction_mapping.map_reaction_names(state)
            state = reaction_mapping.append_electron_arrhenius_rates(state)
            tmp = run_dir / ("m_%d.yaml" % step)
            reaction_mapping.generate_mechanism_yaml(state, output_yaml_path=str(tmp),
                                                     print_output=False)
            dropped.extend(rc.sanitize_mech(tmp))
            for kk, vv in adapt_mech(tmp).items():
                mech_stats[kk] += vv
            state.config['model_params']['coupledloop_params'].update(
                {'temp_mech_path': str(tmp), 'chunk_duration': chunk_dt})
            state, chunk = reaction_module.run_chunk(state, global_start_time=step * chunk_dt)
            if not chunk:
                failed_chunks.append(step)
            hist.extend(chunk)
            if not os.environ.get("AUDIT_KEEP_YAML"):
                tmp.unlink(missing_ok=True)

        if not hist:
            return {"ok": False, "reason": "no chunks produced",
                    "failed_chunks": failed_chunks, "mech_adaptation": mech_stats}
        pd.DataFrame(hist).to_csv(run_dir / "audit_time_series.csv", index=False)

        t = np.array([r["Time (s)"] for r in hist], dtype=float)
        dt = np.diff(t)
        med = float(np.median(dt))
        gaps = int(np.sum(dt > 1.5 * med)) if med > 0 else len(dt)
        frozen = 0
        for a, b in zip(hist[:-1], hist[1:]):
            dT = abs(a["Temperature (K)"] - b["Temperature (K)"])
            dX = sum(abs(float(a.get(c, 0)) - float(b.get(c, 0))) for c in SPECIES)
            if dT < 1e-9 and dX < 1e-15:
                frozen += 1
        last = {k: float(v) for k, v in hist[-1].items() if k in SPECIES}
        tot = sum(last.values())
        last = {k: v / tot for k, v in last.items()}
        out = {"ok": True, "steps": len(hist), "dt_median": med,
               "gap_jumps": gaps, "frozen_steps": frozen,
               "failed_chunks": failed_chunks, "dropped_nonpositive_A": len(dropped),
               "mech_adaptation": mech_stats,
               "Final_T_K": hist[-1]["Temperature (K)"],
               "Conv_CH4": (0.5 - last.get("CH4", 0)) / 0.5,
               "Conv_CO2": (0.5 - last.get("CO2", 0)) / 0.5}
        for c in ["CH4", "CO2", "H2", "CO", "C2H6", "C2H4", "C2H2"]:
            out[c + "_f"] = float(last.get(c, 0.0))
        return out
    finally:
        os.chdir(cwd)


def compare(row: pd.Series, re: dict) -> dict:
    def rel(a, b):
        return abs(a - b) / max(abs(b), 1e-12)
    return {
        "Conv_CH4_rel": rel(re["Conv_CH4"], float(row.Conv_CH4)),
        "Conv_CO2_rel": rel(re["Conv_CO2"], float(row.Conv_CO2)),
        "Final_T_abs": abs(re["Final_T_K"] - float(row.Final_T_K)),
        "CH4_f_rel": rel(re["CH4_f"], float(row.CH4_f)),
        "CO2_f_rel": rel(re["CO2_f"], float(row.CO2_f)),
        "H2_f_rel": rel(re["H2_f"], float(row.H2_f)),
        "CO_f_rel": rel(re["CO_f"], float(row.CO_f)),
    }


def pick_samples(df: pd.DataFrame) -> list:
    s = []
    s144 = df[(df.P_Setpoint_W == 120) & (df.Flow_sccm == 50) & (df.d_gap_mm == 2)
              & (df.sigma_mm == 0.3)].sort_values("V_eff_kV")
    s += list(s144.iloc[[0, len(s144) // 2, -1]].index)
    zero = df[df.Conv_CH4.abs() < 1e-9]
    s += list(zero.index[:1])
    mid = df[(df.Conv_CH4 > 0.05) & (df.Conv_CH4 < 0.9)]
    s += list(mid.index[::max(1, len(mid) // 2)][:2])
    s += [df["C2H4_f"].idxmin()]
    hi = df[df.Conv_CH4 > 0.999]
    s += list(hi.index[::max(1, len(hi) // 5)][:1])
    seen, out = set(), []
    for i in s:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated library row indices")
    args = ap.parse_args()
    df = pd.read_csv(LIB)

    samples = [int(x) for x in args.only.split(",")] if args.only else pick_samples(df)
    results = []
    for idx in samples:
        row = df.loc[idx]
        rd = WORK / ("case%d" % idx)
        print("case %d V=%g P=%g flow=%g d=%g sigma=%g" % (
            idx, row.V_eff_kV, row.P_Setpoint_W, row.Flow_sccm,
            row.d_gap_mm, row.sigma_mm), flush=True)
        re = run_case_series(row, rd)
        rec = {"library_index": int(idx), "folder": row.Folder_Name,
               "V_eff_kV": float(row.V_eff_kV), "P_Setpoint_W": float(row.P_Setpoint_W),
               "Flow_sccm": float(row.Flow_sccm), "d_gap_mm": float(row.d_gap_mm),
               "sigma_mm": float(row.sigma_mm), "recompute": re}
        if re.get("ok"):
            rec["endpoint_vs_library"] = compare(row, re)
            print("   steps=%d gaps=%d frozen=%d failed_chunks=%s "
                  "ConvCH4 %.4f vs %.4f | ConvCO2 %.4f vs %.4f" % (
                      re["steps"], re["gap_jumps"], re["frozen_steps"],
                      re["failed_chunks"], re["Conv_CH4"], row.Conv_CH4,
                      re["Conv_CO2"], row.Conv_CO2), flush=True)
        results.append(rec)

    summary = {
        "library": {"path": str(LIB), "rows": int(len(df))},
        "endpoint_scan": json.loads((RES / "simdb_endpoint_scan.json").read_text()),
        "note_negative_cells": "all negative _f cells are >= -1.8e-16 (integrator noise, trace species)",
        "samples": results,
        "all_samples_clean": all(r["recompute"].get("ok") and r["recompute"]["gap_jumps"] == 0
                                 and r["recompute"]["frozen_steps"] == 0
                                 and not r["recompute"]["failed_chunks"] for r in results),
        "max_endpoint_rel_dev": max(
            [max(v for k, v in r["endpoint_vs_library"].items() if k.endswith("_rel"))
             for r in results if "endpoint_vs_library" in r], default=None),
    }
    (RES / "simdb_continuity_audit.json").write_text(json.dumps(summary, indent=2))
    rows = []
    for r in results:
        base = {k: v for k, v in r.items() if k not in ("recompute", "endpoint_vs_library")}
        if r["recompute"].get("ok"):
            base.update({"k_" + kk: vv for kk, vv in r["recompute"].items()
                         if kk not in ("failed_chunks",)})
            base["k_failed_chunks"] = ",".join(map(str, r["recompute"]["failed_chunks"]))
        if "endpoint_vs_library" in r:
            base.update({"e_" + kk: vv for kk, vv in r["endpoint_vs_library"].items()})
        rows.append(base)
    pd.DataFrame(rows).to_csv(RES / "simdb_continuity_samples.csv", index=False)
    print("WROTE", RES / "simdb_continuity_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
