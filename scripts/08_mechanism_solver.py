"""Zero-dimensional BOLOS-Cantera plasma-chemistry solver for conditioned quartz and PZT states.

Computes prescribed sheath field profiles E(y), reduced fields E/N, mean electron
energy Te(y) via BOLOS, and outlet composition/temperature via Cantera.
Outputs are written to ``results/A7_mechanism/``.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Compatibility shims for the archived bolos-based solver (written against
# scipy<1.14 / numpy<2): restore removed aliases used at call time.
import scipy.integrate as _si
if not hasattr(_si, "simps"):
    _si.simps = _si.simpson
if not hasattr(_si, "trapz"):
    _si.trapz = _si.trapezoid
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

V2 = Path(__file__).resolve().parents[1]
CALC = V2 / "data" / "raw_1022" / "calc"   # archived solver modules shipped in the package
OUT = V2 / "results" / "A7_mechanism"
WORK = OUT / "work"
OUT.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
for asset in ("MECH_DRM_TEMP.yaml", "CROSS_SECTION_DRM.dat"):
    shutil.copy2(CALC / asset, WORK / asset)
sys.path.insert(0, str(CALC))
os.chdir(WORK)

from simulation_state import SimulationState  # noqa: E402
import plasma_module  # noqa: E402
import reaction_mapping  # noqa: E402
import reaction_module  # noqa: E402

SPECIES = ['H2', 'O2', 'H2O', 'H2O2', 'CO', 'CO2', 'CH3OH', 'CH4',
           'C2H6', 'C2H4', 'C2C2H2', 'C2H2', 'CH3CHO', 'C2H5OH', 'C3H6', 'C3H8', 'C']
SPECIES = sorted(set(SPECIES))
N_COUPLING = 30
L_MM = 50.0


def self_consistent_amps(V_kV, d_mm, sigma_mm, ratio):
    V, d, s = V_kV * 1e3, d_mm / 1e3, sigma_mm / 1e3
    def area(mu):
        c = s * math.sqrt(math.pi / 2.0)
        return c * (math.erf((d - mu) / (s * math.sqrt(2))) - math.erf(-mu / (s * math.sqrt(2))))
    f = area(s) + ratio * area(d + s)
    amp_L = V / f if f > 0 else 0.0
    return amp_L, amp_L * ratio


def run_case(name, V_kV, d_mm, sigma_mm, P_set, rod_mm, flow=40.0, ratio=0.5):
    state = SimulationState()
    r_elec = rod_mm / 1e3
    r_out = (rod_mm + d_mm) / 1e3
    vol = np.pi * (r_out ** 2 - r_elec ** 2) * L_MM * 1e-3
    t_res = vol / (flow * 1.6667e-8)
    state.config['operating_params'].update({
        "residence_time": t_res, "pressure_inlet": 101325.0, "temp_inlet": 300.0,
        "temp_current": 300.0, "pressure_current": 101325.0})
    state.config['geometry_params'].update({
        "gap_width": d_mm / 1e3, "length": L_MM / 1e3, "surface_curvature": (1.0 / r_elec) * 1e3,
        "discharge_volume": vol, "perimeter_inner": 2 * np.pi * r_elec})
    state.config['gas_params']['composition'] = {"CH4": 0.5, "CO2": 0.5}
    state.generate_run_id()
    state.run_id = f"A7_{name}"
    run_dir = Path("case_" + name)
    run_dir.mkdir(exist_ok=True)

    amp_L, amp_R = self_consistent_amps(V_kV, d_mm, sigma_mm, ratio)
    state.discharge_result = {
        'is_ignited': True, 'power_average': P_set, 'duty_cycle': 1,
        'spatial_params': {'mu_L': sigma_mm / 1e3, 'sigma_L': sigma_mm / 1e3, 'amp_L': amp_L,
                           'mu_R': (d_mm + sigma_mm) / 1e3, 'sigma_R': sigma_mm / 1e3,
                           'amp_R': amp_R, 'E_base': 0.0},
        'spatial_profile': {'x_mm': [0, d_mm], 'E_field_V_m': [0, 0]}}

    # electron-impact profile at inlet composition (BOLOS on the same mesh logic)
    prof = profile_case(state)

    chunk_dt = t_res / N_COUPLING
    hist, p_chem, p_heat = [], [], []
    for step in range(N_COUPLING):
        comp = state.config['gas_params']['composition']
        tot = sum(v for k, v in comp.items() if k in SPECIES)
        state.config['gas_params']['composition'] = {k: v / tot for k, v in comp.items()
                                                     if k in SPECIES and v > 0}
        state = plasma_module.calculate_kinetics(state)
        h = state.plasma_data.get('heating_ratio', 1.0)
        p_chem.append(P_set * (1 - h)); p_heat.append(P_set * h)
        state = reaction_mapping.map_reaction_names(state)
        state = reaction_mapping.append_electron_arrhenius_rates(state)
        tmp = run_dir / f"m_{step}.yaml"
        reaction_mapping.generate_mechanism_yaml(state, output_yaml_path=str(tmp), print_output=False)
        state.config['model_params']['coupledloop_params'].update(
            {'temp_mech_path': str(tmp), 'chunk_duration': chunk_dt})
        state, chunk = reaction_module.run_chunk(state, global_start_time=step * chunk_dt)
        hist.extend(chunk)
        tmp.unlink(missing_ok=True)

    last = {k: v for k, v in hist[-1].items() if k in SPECIES}
    tot = sum(last.values())
    last = {k: v / tot for k, v in last.items()}
    res = {'case': name, 'V_kV': V_kV, 'gap_mm': d_mm, 'sigma_mm': sigma_mm, 'P_set_W': P_set,
           'rod_mm': rod_mm, 'residence_s': t_res, 'peak_E_kV_per_m': amp_L / 1e3,
           'Avg_P_Chem_W': float(np.mean(p_chem)), 'Avg_P_Heat_W': float(np.mean(p_heat)),
           'Final_T_K': hist[-1]['Temperature (K)'],
           'Conv_CH4': (0.5 - last.get('CH4', 0)) / 0.5, 'Conv_CO2': (0.5 - last.get('CO2', 0)) / 0.5,
           'Y_H2': last.get('H2', 0), 'Y_CO': last.get('CO', 0),
           'Y_C2H6': 2 * last.get('C2H6', 0), 'Y_C2H2': 2 * last.get('C2H2', 0)}
    prof.to_csv(run_dir / "profile.csv", index=False)
    pd.DataFrame(hist).to_csv(run_dir / "time_series.csv", index=False)
    return res, prof


def profile_case(state):
    geo = state.config['geometry_params']
    op = state.config['operating_params']
    sp = state.discharge_result['spatial_params']
    d = geo['gap_width']

    def E(y):
        return (sp['amp_L'] * np.exp(-((y - sp['mu_L']) ** 2) / (2 * sp['sigma_L'] ** 2))
                + sp['amp_R'] * np.exp(-((y - sp['mu_R']) ** 2) / (2 * sp['sigma_R'] ** 2)))

    bound_L = min(max(sp['mu_L'] + 3 * sp['sigma_L'], 0.0), d)
    bound_R = min(max(sp['mu_R'] - 3 * sp['sigma_R'], 0.0), d)
    if bound_L >= bound_R:
        bound_L, bound_R = d * 0.4, d * 0.6
    nodes = np.unique(np.concatenate([np.linspace(0, bound_L, 31), np.linspace(bound_L, bound_R, 6),
                                      np.linspace(bound_R, d, 31)]))
    y_mid = (nodes[:-1] + nodes[1:]) / 2
    N = op['pressure_inlet'] / (1.380649e-23 * op['temp_inlet'])
    en = (E(y_mid) / N) / 1e-21
    batch, _ = plasma_module.calculate_bolos_batch(en, {"CH4": 0.5, "CO2": 0.5}, op['temp_inlet'],
                                                   "CROSS_SECTION_DRM.dat")
    return pd.DataFrame({'y_mm': y_mid * 1e3, 'E_kV_per_m': E(y_mid) / 1e3, 'EN_Td': en,
                         'Te_eV': [b['Te'] for b in batch], 'vd_m_s': [b['vd'] for b in batch],
                         'mu_m2_Vs': [b['mu'] for b in batch]})


if __name__ == "__main__":
    grid = pd.read_csv(V2 / "data/inputs/ordinary_design_grid.csv")
    q = grid[(grid.eps == 3.8) & (grid.gap_mm == 1.0) & (grid.status == "computed")
             & (grid.target_power_w == 35.0)]
    if q.empty:
        q = grid[(grid.eps == 3.8) & (grid.gap_mm == 1.0) & (grid.status == "computed")]
    qr = q.iloc[0]
    pzt = pd.read_csv(V2 / "data/inputs/PZT_conditional_chemistry.csv")
    pr = pzt[pzt.case == "representative"].iloc[0]
    cases = [
        dict(name="quartz_conditioned", V_kV=float(qr.mapped_voltage_kv), d_mm=1.0,
             sigma_mm=float(qr.mapped_width_mm), P_set=float(qr.power_w), rod_mm=5.0),
        dict(name="pzt_conditioned", V_kV=float(pr.mapped_voltage_kv), d_mm=12.5,
             sigma_mm=float(pr.mapped_width_mm), P_set=float(pr.power_w), rod_mm=4.0),
    ]
    results, profiles = [], []
    for c in cases:
        t0 = time.time()
        res, prof = run_case(**c)
        print(c['name'], f"{time.time()-t0:.0f}s", json.dumps(
            {k: round(v, 4) for k, v in res.items() if isinstance(v, float)}))
        results.append(res); profiles.append((c['name'], prof))
    json.dump(results, open(OUT / "mechanism_summary.json", "w"), indent=2)
    for name, prof in profiles:
        prof.to_csv(OUT / f"profile_{name}.csv", index=False)
    print("A7 written to", OUT)
