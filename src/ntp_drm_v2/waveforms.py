"""Oscilloscope waveform loading and Lissajous circuit-parameter inversion.

Performs 8-harmonic Fourier smoothing at the fitted fundamental frequency,
parallelogram (Massines-style) tangent fits on the Q-V plane, and extracts
effective capacitances, transferred charge, breakdown/sustaining voltages
and Lissajous-area power (measuring capacitor 0.47 uF).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

PROBE = 0.47 * 1000.0  # measuring capacitor factor (0.47 uF -> nC/V)


def read_waveform(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_index, ch1, ch2) for one oscilloscope CSV, skipping unit rows."""
    df = pd.read_csv(path)
    if df.shape[1] >= 6 and "X" in df.columns:
        x = df["X"].iloc[1:1001].astype(float).to_numpy()
        ch1 = df["CH1"].iloc[1:1001].astype(float).to_numpy()
        ch2 = df["CH2"].iloc[1:1001].astype(float).to_numpy()
        increment = float(df["Increment"].iloc[0])
    else:
        x = np.arange(1000, dtype=float)
        ch1 = df["CH1(V)"].iloc[0:1000].astype(float).to_numpy()
        ch2 = df["CH2(V)"].iloc[0:1000].astype(float).to_numpy()
        increment = np.nan
    return x, ch1, ch2, increment


def _fourier8(x, *p):
    a0 = p[0]
    w = p[17]
    out = np.full_like(x, a0, dtype=float)
    for k in range(1, 9):
        out += p[k] * np.cos(k * w * x) + p[k + 8] * np.sin(k * w * x)
    return out


def fourier8_fit(x, y):
    """Fit y = a0 + sum_{k=1..8} [a_k cos(k w x) + b_k sin(k w x)] with free w."""
    n = len(x)
    spec = np.abs(np.fft.rfft(y - y.mean()))
    w0 = 2 * np.pi * int(np.argmax(spec[1:50]) + 1) / n
    p0 = np.concatenate([[y.mean()], np.zeros(16), [w0]])
    popt, _ = curve_fit(_fourier8, x, y, p0=p0, maxfev=200000)
    fit = _fourier8(x, *popt)
    rms = float(np.sqrt(np.mean((y - fit) ** 2)))
    return popt, fit, rms


def _shoelace_area(xs, ys) -> float:
    x = np.asarray(xs); y = np.asarray(ys)
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def invert_waveform(path, frequency_khz=8.5) -> dict:
    """Invert circuit parameters from one waveform file (delivered method)."""
    x, ch1, ch2, increment = read_waveform(path)
    _, c1, rms1 = fourier8_fit(x, ch1)
    p2, c2, rms2 = fourier8_fit(x, ch2)

    zero_index = int(np.argmin(np.abs(c2)))
    combo = c1 + c2
    max_index = int(np.argmax(combo))
    min_index = int(np.argmin(combo))

    if c1[zero_index] < 0:
        k_d = (c2[zero_index] - c2[min_index]) / (c1[zero_index] - c1[min_index])
    else:
        k_d = (c2[zero_index] - c2[max_index]) / (c1[zero_index] - c1[max_index])
    b_d = c2[max_index] - k_d * c1[max_index]

    k_diag = (c2[max_index] - c2[min_index]) / (c1[max_index] - c1[min_index])
    b_diag = c2[max_index] - k_diag * c1[max_index]

    area_fit = _shoelace_area(c1, c2) / 2
    dx = c1[max_index] - c1[min_index]
    dy = c2[max_index] - c2[min_index]
    x_cell = (area_fit * np.sqrt(1 + k_diag ** 2) / np.hypot(dx, dy) + (b_d - b_diag)) / (k_diag - k_d)
    y_cell = k_d * x_cell + b_d
    k_c = (y_cell - c2[min_index]) / (x_cell - c1[min_index])
    b_c = c2[min_index] - k_c * c1[min_index]

    c_d = k_d * PROBE
    c_cell = k_c * PROBE
    c_g = (c_d * c_cell) / (c_d - c_cell)

    # U_min: mean |ch1| at the four zero crossings of the fitted charge channel
    crossings = []
    for i in range(len(c2) - 1):
        if c2[i] == 0:
            crossings.append(float(x[i]))
        elif c2[i] * c2[i + 1] < 0:
            frac = c2[i] / (c2[i] - c2[i + 1])
            crossings.append(float(x[i] + frac * (x[i + 1] - x[i])))
    vals = [abs(float(np.interp(xc, x, c1))) for xc in crossings[:4]]
    u_min = float(np.mean(vals)) if len(vals) == 4 else float("nan")
    u_b = (1 / (1 + (c_g / c_d))) * u_min
    u_pp = float(c1[max_index] - c1[min_index])
    q_half = 2 * PROBE * max(abs(b_c), abs(c2[max_index] - k_c * c1[max_index]))
    q_dis = q_half / (1 - (c_cell / c_d))
    q_pp = 2 * PROBE * max(abs(c2[max_index]), abs(c2[min_index]))

    area_raw = _shoelace_area(ch1, ch2)
    # Lissajous-area power: P = 0.47 * f * area / 2, with f in kHz
    power_w = 0.47 * frequency_khz * area_raw / 2

    return {
        "C_d_pF": c_d, "C_g_pF": c_g, "C_cell_pF": c_cell,
        "U_min_kV": u_min, "U_b_kV": u_b, "U_pp_kV": u_pp,
        "Q_pp_nC": q_pp, "Q_half_nC": q_half, "Q_dis_nC": q_dis,
        "power_W": power_w,
        "fourier_rms_ch1": rms1, "fourier_rms_ch2": rms2,
        "fitted_freq_khz_from_increment": (p2[17] / (2 * np.pi) / increment / 1e3) if increment == increment else np.nan,
    }
