"""Data loaders and standardised column mappings for the NTP-DRM dataset.

Loaders read experimental and simulation tables under ``data/`` and return DataFrames
with standardised column names and explicit units.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

V2_ROOT = Path(__file__).resolve().parents[2]
DATA = V2_ROOT / "data"
PROCESSED = DATA / "processed"
RESULTS = V2_ROOT / "results"

MATERIAL_EPS_R = {"Quartz": 3.8, "Alumina": 9.8, "PTFE": 2.1, "PZT": 3200.0}

# ---------------------------------------------------------------------------
# master experimental table (168 records)
# ---------------------------------------------------------------------------
MASTER_MAP = {
    "Material": "material",
    "ID": "code_local",
    "Peak_to_peak_voltage_kV": "vpp_kv",
    "Frequency_kHz": "freq_khz",
    "Gap_mm": "gap_mm",
    "Flow_sccm_x": "flow_sccm",
    "Power_W": "power_W",
    "Discharge_sustaining_voltage_kV": "hold_voltage_kV",
    "Gas_gap_capacitance_pF": "liss_Cgas_pF",
    "Dielectric_capacitance_pF": "liss_Cdie_pF",
    "Total_capacitance_pF": "liss_Ctot_pF",
    "Peak_to_peak_charge_nC": "liss_Qpp_nC",
    "Discharge_transfer_charge_nC": "liss_Qdis_nC",
    "Theoretical_Cd_pF": "theo_Cd_pF",
    "Theoretical_Cg_pF": "theo_Cg_pF",
    "Theoretical_Vb_V": "theo_Vb_V",
    "Inverted_Cd_pF": "inv_Cd_pF",
    "Inverted_Cg_pF": "inv_Cg_pF",
    "Inverted_Vb_V": "inv_Vb_V",
    "Inverted_Vs_V": "inv_Vs_V",
    "Inverted_kp_abs": "inv_kp_abs",
    "CH4-FID": "gc_CH4_frac",
    "CO2_x": "gc_CO2_x_frac",
    "CO2_y": "gc_CO2_y_frac",
    "CH4": "gc_CH4_alt_frac",
    "H2": "gc_H2_frac",
    "CO": "gc_CO_frac",
    "C2H6": "gc_C2H6_frac",
    "C2H4": "gc_C2H4_frac",
    "C2H2": "gc_C2H2_frac",
    "Conv_CH4_exp": "conv_CH4_exp",
    "Conv_CO2_exp": "conv_CO2_exp",
    "Pressure_Pa": "pressure_pa",
    "Dielectric_thickness_mm": "dielectric_thickness_mm",
    "Inner_electrode_curvature_mm_1": "curvature_mm_1",
    "Area_mm2": "area_mm2",
    "Volume_cm3": "volume_cm3",
    "R_time_s": "residence_time_s",
    # nominal generator setpoints (not measured); measured vpp_kv is the drive
    "Voltage_kV": "nominal_Va_set_kV",
    "VPP_x": "nominal_Vpp_set_kV",
    "VPP_y": "nominal_Vpp_set_kV_dup",
    "Freq_kHz_x": "legacy_Freq_kHz_x",
    "Freq_kHz_y": "legacy_Freq_kHz_y",
    "Gap_mm_x": "legacy_Gap_mm_x",
    "Gap_mm_y": "legacy_Gap_mm_y",
    "Flow_sccm_y": "legacy_Flow_sccm_y",
    "Sim_power_weighted_Vg_kV": "legacy_sim_Vg_w_kV",
    "Sim_power_weighted_I_mA": "legacy_sim_I_w_mA",
    "Sim_pulse_duty_pct": "legacy_sim_duty_pct",
    "V_eff_macro_kV": "legacy_Veff_macro_kV",
}

EXTERNAL_MAP = {
    "ID": "code_local",
    "Material": "material",
    "Peak_to_peak_voltage_kV": "vpp_kv",
    "VPP": "vpp_alt",
    "Frequency_kHz": "freq_khz",
    "Gap_mm": "gap_mm",
    "Flow_sccm": "flow_sccm",
    "Power_W": "power_W",
    "Fitted_power_W": "legacy_fit_power_W",
    "Gas_gap_capacitance_pF": "liss_Cgas_pF",
    "Dielectric_capacitance_pF": "liss_Cdie_pF",
    "Total_capacitance_pF": "liss_Ctot_pF",
    "Peak_to_peak_charge_nC": "liss_Qpp_nC",
    "Half_cycle_charge_nC": "liss_Qhalf_nC",
    "Discharge_charge_nC": "liss_Qdis_nC",
    "Theoretical_Cd_pF": "theo_Cd_pF",
    "Theoretical_Cg_pF": "theo_Cg_pF",
    "Theoretical_Vb_V": "theo_Vb_V",
}

CHEM_TARGETS = ["conv_CH4_exp", "conv_CO2_exp", "gc_H2_frac", "gc_CO_frac",
                "gc_C2H6_frac", "gc_C2H4_frac", "gc_C2H2_frac"]

SIM_INPUTS = ["V_eff_kV", "d_gap_mm", "Flow_sccm", "P_Setpoint_W", "ratio", "sigma_mm", "R_time_s"]
SIM_OUTPUTS = ["Conv_CH4", "Conv_CO2", "H2_f", "CO_f", "C2H6_f", "C2H4_f", "C2H2_f", "C_f", "Final_T_K"]
FRACTION_COLS = ["O2_f", "H2O_f", "H2O2_f", "CO_f", "CO2_f", "CH3OH_f", "CH4_f",
                 "C2H6_f", "C2H4_f", "C2H2_f", "CH3CHO_f", "C2H5OH_f", "H2_f",
                 "C3H6_f", "C3H8_f", "C_f"]


def _canon(df: pd.DataFrame, mapping: dict, *, drop_unmapped_prefixes=()) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for raw, canon in mapping.items():
        if raw in df.columns:
            out[canon] = df[raw]
    for col in df.columns:
        if col not in mapping and any(col.startswith(p) for p in drop_unmapped_prefixes):
            out["raw_" + col] = df[col]
    return out


def load_master(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or DATA / "original" / "data" / "master_electrical_168.csv")
    out = _canon(df, MASTER_MAP)
    out.insert(0, "record_id", [f"R{i + 1:03d}" for i in range(len(out))])
    return out


def load_external(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or DATA / "original" / "data" / "electrical_external_75.csv")
    out = _canon(df, EXTERNAL_MAP)
    out.insert(0, "record_id", [f"E{i + 1:03d}" for i in range(len(out))])
    return out


def load_chem_train(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "original" / "data" / "chem_train_147.csv")


def load_chem_test(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "original" / "data" / "chem_test_21.csv")


def load_simdb(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "original" / "data" / "simdb_2264.csv")


def join_key(df: pd.DataFrame) -> pd.DataFrame:
    """Operating-condition key linking chemistry tables to the master dataset."""
    return df[["Material", "Gap_mm", "Frequency_kHz", "Peak_to_peak_voltage_kV", "Power_W"]]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
