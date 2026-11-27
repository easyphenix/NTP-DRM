"""Extract full raw Q–V cycles for the matched waveform candidates."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RELEASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RELEASE / "src"))
from ntp_drm_v2.waveforms import PROBE, fourier8_fit, read_waveform

PHASE = np.linspace(0, 1, 1025)


def cycles(path, frequency_khz):
    _, voltage, sensor, step_s = read_waveform(path)
    index = np.arange(len(voltage), dtype=float)
    parameters, _, error = fourier8_fit(index, voltage)
    period = abs(2*np.pi / parameters[17])
    if not 2 < period < len(index):
        raise ValueError("No complete voltage period")
    # Align voltage phase without optimizing against the measured charge.
    phase0 = np.arctan2(parameters[1], parameters[9]) * period / (2*np.pi)
    start0 = (-phase0) % period
    starts = np.arange(start0, index[-1] - period + 1e-9, period)
    if not len(starts):
        raise ValueError("No full cycle at the measured voltage phase")
    powers, v_cycles, q_cycles = [], [], []
    for start in starts:
        ix = np.r_[start, index[(index > start) & (index < start + period)], start + period]
        v = np.interp(ix, index, voltage)
        q = np.interp(ix, index, sensor) * PROBE
        closed_area = np.trapezoid(v, x=q) + 0.5 * (v[-1] + v[0]) * (q[0] - q[-1])
        powers.append(closed_area * frequency_khz * 1e-3)
        v_cycles.append(np.interp(start+PHASE*period, index, voltage))
        q_cycles.append(np.interp(start+PHASE*period, index, sensor)*PROBE)
    v = np.mean(v_cycles, axis=0)
    q = np.mean(q_cycles, axis=0)
    q -= q[:-1].mean()
    frequency_observed = 1/(period*step_s)/1000 if np.isfinite(step_s) and step_s > 0 else np.nan
    return {
        "integral_power_w": abs(np.mean(powers)), "qpp_nc": np.ptp(q), "vpp_kv": np.ptp(v),
        "fitted_frequency_khz": frequency_observed, "cycle_count": len(starts),
        "voltage_fourier_rms_kv": error, "charge_endpoint_delta_nc": abs(q[-1]-q[0]),
    }, v, q


def main():
    master = pd.read_csv(RELEASE / "data/processed/master_electrical_168.csv")
    qc = pd.read_csv(RELEASE / "results/A2_electrical/waveform_label_deviation.csv")
    rows, traces = [], {}
    for rec in master.merge(qc[["record_id", "best_file"]], on="record_id", validate="one_to_one").itertuples():
        row = {"record_id": rec.record_id, "material": rec.material, "gap_mm": rec.gap_mm,
               "freq_khz": rec.freq_khz, "flow_sccm": rec.flow_sccm, "file": rec.best_file,
               "archived_power_w": rec.power_W, "archived_vpp_kv": rec.vpp_kv, "archived_qpp_nc": rec.liss_Qpp_nC}
        try:
            metrics, voltage, charge = cycles(RELEASE/"data/raw_1022/waveforms"/rec.best_file, rec.freq_khz)
        except (OSError, ValueError, RuntimeError, FloatingPointError) as e:
            rows.append({**row, "qualified": False, "error": str(e)})
            continue
        row.update(metrics)
        row["qualified"] = (
            abs(metrics["vpp_kv"]/rec.vpp_kv-1) <= .05
            and abs(metrics["integral_power_w"]/rec.power_W-1) <= .05
            and (not np.isfinite(metrics["fitted_frequency_khz"])
                 or abs(metrics["fitted_frequency_khz"]/rec.freq_khz-1) <= .05)
            and metrics["charge_endpoint_delta_nc"] <= .1*metrics["qpp_nc"]
        )
        rows.append(row)
        traces[rec.record_id] = np.vstack((voltage, charge))
    result = pd.DataFrame(rows)
    result.to_csv(RELEASE / "data/calibration/experimental_cycle_reference.csv", index=False)
    np.savez_compressed(RELEASE / "data/calibration/experimental_cycle_traces.npz", phase=PHASE, **traces)
    print(result.groupby("material").qualified.agg(["sum","size"]).to_string())
    q = result.loc[result.qualified]
    print("Qualified power MAE vs labels, W:",
          (q.integral_power_w-q.archived_power_w).abs().groupby(q.material).mean().round(3).to_dict())


if __name__ == "__main__":
    main()
