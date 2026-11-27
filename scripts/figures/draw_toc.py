"""Draw the v1.0.0 three-stage graphical abstract (TOC) from archived manuscript data."""

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.interpolate import RegularGridInterpolator


ROOT = Path(__file__).resolve().parents[2]
QUARTZ_SOURCE = ROOT / "results" / "figure_evidence" / "Fig4_quartz_reconstruction.csv"
PZT_SOURCE = ROOT / "results" / "figure_evidence" / "Fig4_pzt_reconstruction.csv"
SCREEN_SOURCE = ROOT / "figures" / "source_data" / "Fig3b_fixed35_waveform.csv"

# Physical canvas: 126 x 63 mm (2:1 aspect, 357.17 x 178.58 pt)
SIZE_MM = (126.0, 63.0)
W_PT = SIZE_MM[0] / 25.4 * 72.0
H_PT = SIZE_MM[1] / 25.4 * 72.0

INK = "#202E34"
MUTED = "#526060"
EDGE = "#586B71"
TEAL = "#346C63"
TEAL_DARK = "#245049"
TEAL_PALE = "#EEF5F3"
SLATE = "#57768B"
TERRA = "#A96652"
CLAY = "#8B4E3E"
CERAMIC = "#DDC3AC"
METAL = ("#576A73", "#8699A0", "#C4D0D3", "#8B9BA2", "#586E78")
SEA_CMAP = LinearSegmentedColormap.from_list(
    "sea", ["#f6efe1", "#dce5d9", "#aac8bc", "#638f88", "#2a554f"]
)


def rounded_box(ax, x, y, w, h, *, face, edge="none", lw=0.72, radius=6.0, zorder=1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder,
    ))


def cyl_surface(ax, x0, x1, y0, y1, colors, *, zorder, ec=EDGE, lw=0.48):
    cmap = LinearSegmentedColormap.from_list("cyl", colors)
    levels = np.linspace(y0, y1, 36)
    for idx, (lo, hi) in enumerate(zip(levels[:-1], levels[1:], strict=True)):
        ax.add_patch(Rectangle(
            (x0, lo), x1 - x0, hi - lo + 0.03,
            facecolor=cmap(idx / (len(levels) - 2)), edgecolor="none", zorder=zorder,
        ))
    if ec is not None:
        ax.add_patch(Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            facecolor="none", edgecolor=ec, linewidth=lw, zorder=zorder + 0.06,
        ))


def feathered_plasma(ax, x0, x1, cy, r_rod, r_in):
    """Render axial-feathered volumetric plasma glow inside the upper and lower annular gaps."""
    nx, ny = 200, 80
    u = np.linspace(0.0, 1.0, nx)
    v = np.linspace(0.0, 1.0, ny)
    U, V = np.meshgrid(u, v)

    axial = np.sin(np.pi * U) ** 0.65
    inner_sheath = np.exp(-((V - 0.14) / 0.18) ** 2)
    outer_sheath = np.exp(-((V - 0.86) / 0.16) ** 2)
    bulk = 0.52 + 0.38 * np.sin(np.pi * V)

    r = np.clip(0.26 + 0.24 * inner_sheath + 0.16 * outer_sheath + 0.08 * bulk, 0, 1)
    g = np.clip(0.58 + 0.16 * inner_sheath + 0.26 * outer_sheath + 0.14 * bulk, 0, 1)
    b = np.clip(0.80 + 0.18 * inner_sheath + 0.16 * outer_sheath + 0.08 * bulk, 0, 1)
    a = np.clip(axial * (0.40 * bulk + 0.42 * inner_sheath + 0.26 * outer_sheath), 0, 0.82)

    rgba_top = np.dstack([r, g, b, a])
    rgba_bot = rgba_top[::-1, :, :]

    ax.imshow(
        rgba_top,
        extent=(x0, x1, cy + r_rod + 0.35, cy + r_in - 0.35),
        origin="lower", aspect="auto", interpolation="bicubic", zorder=3.6,
    )
    ax.imshow(
        rgba_bot,
        extent=(x0, x1, cy - r_in + 0.35, cy - r_rod - 0.35),
        origin="lower", aspect="auto", interpolation="bicubic", zorder=3.6,
    )

    xs = np.linspace(x0 + 4.0, x1 - 4.0, 40)
    for side in (-1, 1):
        ymid = cy + side * (r_rod + 0.50 * (r_in - r_rod))
        ax.plot(xs, ymid + 0.42 * np.sin(2.0 * np.pi * (xs - x0) / (x1 - x0)),
                color="#EFFBFF", lw=0.52, alpha=0.48, solid_capstyle="round", zorder=3.75)


def draw_gutter_chevron(ax, cx, cy, *, color=TEAL):
    pts = np.array([
        [cx - 3.5, cy + 5.6],
        [cx - 0.4, cy + 5.6],
        [cx + 3.6, cy],
        [cx - 0.4, cy - 5.6],
        [cx - 3.5, cy - 5.6],
        [cx + 0.5, cy],
    ])
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", alpha=0.88, zorder=7))


def draw_stage1_reactor(ax):
    """Left panel: coaxial DBD reactor cutaway with tunable gap d and permittivity epsilon_r."""
    x_left, w = 6.0, 117.0
    cx = x_left + w / 2.0
    rounded_box(ax, x_left, 8.0, w, 163.0, face="#F9FAFA", edge="#D7E1DF", lw=0.72, radius=7.0, zorder=1)
    ax.text(cx, 162.5, "Coaxial DBD reactor", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=INK, zorder=8)
    ax.plot([x_left + 8, x_left + w - 8], [155.2, 155.2], color="#D6E1DF", lw=0.55, zorder=2)

    x0, x1, cy = 32.5, 92.5, 102.0
    r_out, r_in, r_rod = 20.0, 15.2, 4.2
    gx0, gx1 = 41.5, 80.5

    ax.add_patch(Ellipse((x0, cy), 11.2, 2 * r_out + 2.0, fc="#9EADB0", ec=EDGE, lw=0.55, zorder=2.0))
    cyl_surface(ax, x0, x1, cy - r_out, cy + r_out,
                ("#A68C77", "#D7BDA4", "#F0DFCC", "#D2B295", CERAMIC), zorder=2.2)
    cyl_surface(ax, x0, x1, cy - r_in, cy + r_in,
                ("#B0C1C7", "#E6EFEE", "#F3F8F7", "#E4EFF0", "#B5C7CC"), zorder=3.0)

    feathered_plasma(ax, gx0 - 1.5, gx1 + 1.5, cy, r_rod, r_in)

    ax.add_patch(Ellipse((x1, cy), 13.6, 2 * r_out + 1.5, fc="#748B95", ec=EDGE, lw=0.58, zorder=4.2))
    ax.add_patch(Ellipse((x1 + 0.45, cy + 0.2), 12.2, 2 * r_out, fc="#BD9D82", ec=EDGE, lw=0.44, zorder=4.4))
    ax.add_patch(Ellipse((x1 + 0.80, cy + 0.42), 11.0, 2 * r_out - 2.0, fc="#E7D4BE", ec="none", zorder=4.5))
    ax.add_patch(Ellipse((x1 + 0.50, cy), 9.2, 2 * r_in, fc="#647C88", ec=EDGE, lw=0.46, zorder=4.6))
    ax.add_patch(Ellipse((x1 + 0.30, cy + 0.14), 7.7, 2 * r_in - 1.6, fc="#CADDE1", ec="none", zorder=4.7))

    for side in (-1, 1):
        ys = cy + side * r_out + (0.0 if side > 0 else -2.4)
        cyl_surface(ax, gx0, gx1, ys, ys + 2.4, ("#617076", "#C3C9C4", "#707E84"), zorder=4.0, lw=0.42)
        yc = cy + side * r_out + (0.0 if side > 0 else -1.4)
        cyl_surface(ax, x0 - 2.4, x0 + 1.3, yc - 0.3, yc + 1.4,
                    ("#5E707A", "#C3D0D3", "#83979D"), zorder=4.05, lw=0.38)

    cyl_surface(ax, 23.0, x0 - 1.0, cy - 6.0, cy + 6.0,
                ("#88999C", "#DCE5E2", "#F2F3E9", "#A1ACA7"), zorder=4.3, lw=0.45)
    ax.add_patch(Ellipse((23.0, cy), 3.2, 12.0, fc="#B4BFBC", ec=EDGE, lw=0.48, zorder=4.45))
    cyl_surface(ax, x0 - 1.6, x1 + 0.45, cy - r_rod, cy + r_rod, METAL, zorder=5.0, lw=0.45)
    ax.add_patch(Ellipse((x1 + 0.45, cy), 3.8, 2 * r_rod, fc="#849CA6", ec=EDGE, lw=0.44, zorder=5.3))
    ax.add_patch(Ellipse((x1 + 0.85, cy + 0.55), 2.1, 2 * r_rod - 2.8, fc="#A6B9BE", ec="none", zorder=5.4))

    cyl_surface(ax, 21.8, 29.0, cy + 7.6, cy + 10.8, ("#7D9299", "#DDE6E5", "#93A7AD"), zorder=4.4, lw=0.40)
    ax.add_patch(FancyArrowPatch((11.5, cy + 9.2), (21.4, cy + 9.2),
                                 arrowstyle="-|>", mutation_scale=6.2, lw=0.92, color=TEAL, zorder=6))
    ax.add_patch(FancyArrowPatch((29.5, cy + 9.2), (39.5, cy + 9.2),
                                 arrowstyle="-|>", mutation_scale=5.8, lw=0.82, color=TEAL, zorder=6))
    ax.text(23.2, cy + 23.8, r"$\mathbf{CH_4 + CO_2}$", ha="center", va="center",
            fontsize=5.9, color=INK, zorder=8)

    for dy in (-6.8, 6.8):
        ax.plot([x1 + 6.2, x1 + 10.6, x1 + 14.5, 114.5],
                [cy + dy, cy + dy, cy, cy], color="#7EA39D", lw=0.88, solid_capstyle="round", zorder=3.5)
    ax.add_patch(FancyArrowPatch((110.5, cy), (118.2, cy),
                                 arrowstyle="-|>", mutation_scale=6.5, lw=0.92, color=TEAL, zorder=6))
    ax.text(108.5, cy + 15.8, r"$\mathbf{H_2 + CO}$", ha="center", va="center",
            fontsize=5.7, color=INK, zorder=8)
    ax.text(108.5, cy - 12.8, "Syngas", ha="center", va="center",
            fontsize=5.1, color=MUTED, zorder=8)

    ax.plot([17.5, 17.5, 22.2], [cy - 17.5, cy, cy], color=SLATE, lw=0.90, zorder=4)
    ax.add_patch(Circle((17.5, cy - 21.6), 4.1, fc="white", ec=EDGE, lw=0.58, zorder=5))
    ph = np.linspace(0.0, 2.0 * np.pi, 40)
    ax.plot(17.5 + np.linspace(-2.2, 2.2, 40), cy - 21.6 + 1.38 * np.sin(ph),
            color=TEAL, lw=0.70, zorder=6)
    ax.text(17.5, cy - 30.2, "HV AC", ha="center", va="center", fontsize=5.2, fontweight="bold", color=INK, zorder=8)

    ax.plot([46.5, 46.5], [cy - r_out - 2.4, cy - r_out - 8.2], color=EDGE, lw=0.66, zorder=4)
    for dy, span in ((8.2, 6.0), (10.2, 3.8), (12.2, 1.8)):
        ax.plot([46.5 - span / 2, 46.5 + span / 2], [cy - r_out - dy, cy - r_out - dy],
                color=EDGE, lw=0.66, zorder=4)

    ax.add_patch(FancyArrowPatch((84.5, cy + r_rod + 0.4), (84.5, cy + r_in - 0.3),
                                 arrowstyle="<|-|>", mutation_scale=3.6, lw=0.62, color=TEAL_DARK, zorder=6))
    ax.plot([84.5, 84.5], [cy + r_in + 0.6, cy + r_out + 10.5], color=EDGE, lw=0.52, zorder=5)
    ax.text(84.5, cy + r_out + 15.8, r"Gas gap $d$", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=TEAL, zorder=8)

    ax.plot([84.5, 84.5, 80.5], [cy - r_out + 2.2, cy - r_out - 9.2, cy - r_out - 13.0],
            color=TERRA, lw=0.68, zorder=5.2)
    ax.add_patch(Circle((84.5, cy - r_out + 2.2), 1.0, fc=TERRA, ec="none", zorder=5.5))
    ax.text(77.0, cy - r_out - 17.8, r"Dielectric barrier ($\varepsilon_r$)",
            ha="center", va="center", fontsize=5.6, fontweight="bold", color=TERRA, zorder=8)

    rounded_box(ax, x_left + 6.0, 14.0, w - 12.0, 31.5, face="white", edge="#D3DFDC", lw=0.62, radius=4.5, zorder=2)
    ax.text(cx, 38.2, r"Tunable dielectric ($\varepsilon_r$) & gap ($d$)", ha="center", va="center",
            fontsize=5.5, fontweight="bold", color=INK, zorder=8)
    chips = [
        (x_left + 9.0, 22.8, "PTFE", "2.1", "#EFECE6", "#ABA397", INK),
        (x_left + 33.8, 24.0, "Quartz", "3.8", "#EBF2F6", "#8AA6B7", "#3D5A6C"),
        (x_left + 59.8, 25.8, "Alumina", "9.8", "#F4EAE5", "#C48E7C", CLAY),
        (x_left + 87.6, 23.4, "PZT", "3,200", "#A96652", "#8C4D3B", "white"),
    ]
    for bx, bw, name, val, fc, ec, tc in chips:
        rounded_box(ax, bx, 17.5, bw, 14.5, face=fc, edge=ec, lw=0.52, radius=2.8, zorder=3)
        ax.text(bx + bw / 2.0, 27.2, name, ha="center", va="center",
                fontsize=5.1, fontweight="bold", color=tc, zorder=8)
        ax.text(bx + bw / 2.0, 20.8, val, ha="center", va="center",
                fontsize=4.9, color=tc, alpha=0.94 if tc == "white" else 0.86, zorder=8)


def draw_stage2_mapping(ax, quartz_df, pzt_df):
    """Center panel: dual-regime conduction current waveforms -> (V_eff, w) -> composition."""
    x_left, w = 135.0, 101.0
    cx = x_left + w / 2.0
    rounded_box(ax, x_left, 8.0, w, 163.0, face=TEAL_PALE, edge="#BDD7D0", lw=0.72, radius=7.0, zorder=1)
    ax.text(cx, 162.5, "Discharge-to-composition", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=INK, zorder=8)
    ax.plot([x_left + 7, x_left + w - 7], [155.2, 155.2], color="#C4DCD5", lw=0.55, zorder=2)

    rounded_box(ax, x_left + 6.0, 86.0, w - 12.0, 64.0, face="white", edge="#C5DCD6", lw=0.62, radius=4.5, zorder=2)

    tq = quartz_df["time_s"].to_numpy(float)
    iq = quartz_df["conduction_current_a"].to_numpy(float)
    assert (np.isfinite(iq).all() and iq.min() < 0 < iq.max()
            and np.all(np.diff(tq) > 0) and np.isclose(np.ptp(tq), 1 / 8500, rtol=0.005))
    iq_shifted = np.roll(iq, int(0.11 * len(iq)))
    tq_n = np.linspace(0.0, 1.0, len(iq_shifted))
    iq_n = iq_shifted / np.abs(iq_shifted).max()

    wx0, wx1 = x_left + 11.0, x_left + w - 11.0
    wy_q = 131.5
    ax.text(wx0, 144.8, "Conventional", ha="left", va="center", fontsize=5.3, fontweight="bold", color=SLATE, zorder=8)
    ax.text(wx1, 144.8, "narrow pulses", ha="right", va="center", fontsize=5.0, style="italic", color=MUTED, zorder=8)
    ax.plot([wx0, wx1], [wy_q, wy_q], color="#CFDADF", lw=0.50, zorder=3)
    ax.plot(wx0 + (wx1 - wx0) * tq_n, wy_q + 9.2 * iq_n, color=SLATE, lw=0.68, zorder=4)

    ax.plot([wx0, wx1], [118.2, 118.2], color="#E1EAE8", lw=0.55, linestyle=(0, (2.2, 1.8)), zorder=3)

    tp = pzt_df["time_s"].to_numpy(float)
    ip = pzt_df["conduction_current_a"].to_numpy(float)
    assert (np.isfinite(ip).all() and ip.min() < 0 < ip.max()
            and np.all(np.diff(tp) > 0) and np.isclose(np.ptp(tp), 1 / 8500, rtol=0.005))
    tp_n = (tp - tp[0]) / (tp[-1] - tp[0])
    ip_n = ip / np.abs(ip).max()

    wy_p = 99.0
    ax.text(wx0, 112.5, r"High-$\varepsilon_r$ PZT", ha="left", va="center", fontsize=5.3, fontweight="bold", color=TERRA, zorder=8)
    ax.text(wx1, 112.5, "broad pulse", ha="right", va="center", fontsize=5.0, style="italic", color="#8B5D4F", zorder=8)
    ax.plot([wx0, wx1], [wy_p, wy_p], color="#DECBC3", lw=0.50, zorder=3)
    xp_plot = wx0 + (wx1 - wx0) * tp_n
    yp_plot = wy_p + 9.5 * ip_n
    ax.fill_between(xp_plot, wy_p, yp_plot, color=TERRA, alpha=0.18, linewidth=0, zorder=3.5)
    ax.plot(xp_plot, yp_plot, color=TERRA, lw=0.95, zorder=4)

    ax.add_patch(FancyArrowPatch((cx, 85.2), (cx, 76.2),
                                 arrowstyle="-|>", mutation_scale=6.8, lw=0.95, color=TEAL, zorder=6))
    ax.text(cx + 4.5, 80.7, "Fixed power", ha="left", va="center", fontsize=5.1, fontweight="bold", color=TEAL, zorder=8)

    rounded_box(ax, x_left + 6.0, 48.0, w - 12.0, 27.5, face="white", edge="#8EB7AC", lw=0.72, radius=4.5, zorder=2)
    ax.text(cx, 67.2, r"Effective voltage ($V_{\mathrm{eff}}$)", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=INK, zorder=8)
    ax.text(cx, 56.2, r"Field width ($w$)  ·  Attenuation", ha="center", va="center",
            fontsize=5.4, color=TEAL_DARK, zorder=8)

    ax.add_patch(FancyArrowPatch((cx, 47.2), (cx, 38.2),
                                 arrowstyle="-|>", mutation_scale=6.8, lw=0.95, color=TEAL, zorder=6))

    rounded_box(ax, x_left + 6.0, 14.0, w - 12.0, 23.5, face="#D8EBE5", edge="#5D9286", lw=0.72, radius=4.5, zorder=2)
    ax.text(cx, 29.5, r"$\mathbf{CH_4,\ CO_2,\ H_2,\ CO}$", ha="center", va="center",
            fontsize=6.4, color=INK, zorder=8)
    ax.text(cx, 19.8, "Calibrated outlet composition", ha="center", va="center",
            fontsize=5.3, fontweight="bold", color=TEAL_DARK, zorder=8)


def draw_stage3_transfer(fig, ax, screen_df):
    """Right panel: blind alumina MAE reduction bars and 35 W (d, epsilon_r) CH4 conversion screen."""
    x_left, w = 248.0, 103.0
    cx = x_left + w / 2.0
    rounded_box(ax, x_left, 8.0, w, 163.0, face="#FAF4EE", edge="#DEC2B0", lw=0.72, radius=7.0, zorder=1)
    ax.text(cx, 162.5, "Fixed-power design transfer", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=CLAY, zorder=8)
    ax.plot([x_left + 7, x_left + w - 7], [155.2, 155.2], color="#E2CBB9", lw=0.55, zorder=2)

    rounded_box(ax, x_left + 6.0, 104.5, w - 12.0, 45.5, face="white", edge="#DEC9BA", lw=0.62, radius=4.5, zorder=2)
    ax.text(cx, 143.4, r"Blind alumina MAE ($\varepsilon_r = 9.8$)", ha="center", va="center",
            fontsize=5.4, fontweight="bold", color=INK, zorder=8)

    bar_x0 = x_left + 35.0
    bar_max = 31.8
    bar_h = 8.0
    ax.plot([bar_x0, bar_x0], [110.2, 136.2], color="#C7D2D6", lw=0.55, zorder=3.5)

    y1 = 126.4
    ax.text(bar_x0 - 2.4, y1 + bar_h / 2.0, "Power-only", ha="right", va="center",
            fontsize=5.0, color=MUTED, zorder=8)
    rounded_box(ax, bar_x0, y1, bar_max, bar_h, face="#A3B4BE", edge="none", radius=1.5, zorder=3)
    ax.text(bar_x0 + bar_max + 2.2, y1 + bar_h / 2.0, "25.0 pp", ha="left", va="center",
            fontsize=5.1, fontweight="bold", color=MUTED, zorder=8)

    y2 = 111.8
    w2 = bar_max * (6.9 / 25.0)
    ax.text(bar_x0 - 2.4, y2 + bar_h / 2.0, "Mapped", ha="right", va="center",
            fontsize=5.1, fontweight="bold", color=TEAL_DARK, zorder=8)
    rounded_box(ax, bar_x0, y2, w2, bar_h, face=TEAL, edge="none", radius=1.5, zorder=3)
    ax.text(bar_x0 + w2 + 2.2, y2 + bar_h / 2.0, "6.9 pp", ha="left", va="center",
            fontsize=5.3, fontweight="bold", color=TEAL_DARK, zorder=8)

    badge_x = bar_x0 + w2 + 21.2
    rounded_box(ax, badge_x, y2 + 0.3, 19.2, bar_h - 0.6, face=TEAL_PALE, edge=TEAL, lw=0.55, radius=2.0, zorder=3)
    ax.text(badge_x + 9.6, y2 + bar_h / 2.0, "−72%", ha="center", va="center",
            fontsize=5.1, fontweight="bold", color=TEAL_DARK, zorder=8)

    rounded_box(ax, x_left + 6.0, 14.0, w - 12.0, 85.5, face="white", edge="#DEC9BA", lw=0.62, radius=4.5, zorder=2)
    ax.text(cx, 93.2, r"35 W screen: CH$_4$ conv. (%)", ha="center", va="center",
            fontsize=5.4, fontweight="bold", color=INK, zorder=8)

    ax_map = fig.add_axes([274.2 / W_PT, 31.2 / H_PT, 50.8 / W_PT, 53.6 / H_PT])
    ax_map.set_zorder(10)

    table = screen_df.pivot(index="epsilon", columns="gap_mm", values="ch4_pct")
    log_eps = np.log(table.index.to_numpy(float))
    gaps = table.columns.to_numpy(float)
    gx, gy = np.meshgrid(np.linspace(gaps[0], gaps[-1], 101),
                         np.linspace(log_eps[0], log_eps[-1], 81))
    z = RegularGridInterpolator((log_eps, gaps), table.to_numpy())((gy, gx))
    assert np.isfinite(z).all() and z.min() >= 0.0 and z.max() <= 100.0
    norm = Normalize(0.0, 100.0)

    ax_map.contourf(gx, np.exp(gy), z, levels=np.linspace(0, 100, 21), cmap=SEA_CMAP, norm=norm)
    ax_map.contour(gx, np.exp(gy), z, levels=(20, 40, 60, 80), colors=INK, alpha=0.52, linewidths=0.42)
    ax_map.axvline(10.88, linestyle="--", color="#8A4B38", linewidth=0.72, zorder=4)
    ax_map.scatter([12.5], [3200.0], marker="*", s=46, facecolor="white", edgecolor=INK, linewidth=0.58, zorder=6)
    ax_map.text(13.8, 2250.0, "PZT", ha="left", va="top", fontsize=5.1, fontweight="bold", color="white", zorder=7)

    ax_map.set(yscale="log", xlim=(1.0, 20.0), ylim=(100.0, 10000.0))
    ax_map.set_xticks([1, 10, 20], ["1", "10", "20"])
    ax_map.set_yticks([100, 1000, 10000], [r"$10^2$", r"$10^3$", r"$10^4$"])
    ax_map.minorticks_off()
    ax_map.tick_params(length=1.8, width=0.5, pad=1.4, labelsize=5.0, colors=INK)
    ax_map.set_xlabel(r"Gap $d$ (mm)", fontsize=5.1, labelpad=1.5, color=INK)
    ax_map.set_ylabel(r"$\varepsilon_r$", fontsize=5.3, labelpad=1.2, color=INK)
    for sp in ax_map.spines.values():
        sp.set_linewidth(0.55)
        sp.set_color(EDGE)

    ax_cb = fig.add_axes([328.8 / W_PT, 31.2 / H_PT, 3.5 / W_PT, 53.6 / H_PT])
    ax_cb.set_zorder(10)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEA_CMAP), cax=ax_cb, ticks=[0, 50, 100])
    cb.ax.tick_params(length=1.6, width=0.45, pad=1.4, labelsize=4.9, colors=INK)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(EDGE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--quartz-source", type=Path, default=QUARTZ_SOURCE)
    parser.add_argument("--current-source", type=Path, default=PZT_SOURCE)
    parser.add_argument("--screen-source", type=Path, default=SCREEN_SOURCE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    quartz_df = pd.read_csv(args.quartz_source)
    pzt_df = pd.read_csv(args.current_source)
    screen_df = pd.read_csv(args.screen_source)
    assert len(screen_df) == 120 and screen_df.epsilon.gt(100).sum() == 105
    screen_df = screen_df.assign(ch4_pct=100.0 * screen_df["pred_CH4"])

    plt.rcParams.update({
        "font.family": "Arial",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "text.color": INK,
    })

    fig = plt.figure(figsize=(SIZE_MM[0] / 25.4, SIZE_MM[1] / 25.4), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W_PT), ylim=(0, H_PT))
    ax.set_axis_off()

    draw_stage1_reactor(ax)
    draw_stage2_mapping(ax, quartz_df, pzt_df)
    draw_stage3_transfer(fig, ax, screen_df)

    draw_gutter_chevron(ax, 129.0, 90.0, color=TEAL)
    draw_gutter_chevron(ax, 242.0, 90.0, color=CLAY)

    fig.savefig(args.output / "TOC.pdf", facecolor="white")
    svg = args.output / "TOC.svg"
    fig.savefig(svg, facecolor="white")
    markup = re.sub(r"<!DOCTYPE svg PUBLIC[^>]*>\s*", "", svg.read_text(), count=1)
    svg.write_text(markup)

    png = args.output / "TOC.png"
    fig.savefig(png, dpi=600, facecolor="white")
    with Image.open(png) as image:
        rgb = image.convert("RGB")
        rgb.save(png, dpi=(600, 600))
        rgb.save(args.output / "TOC.tiff", dpi=(600, 600), compression="tiff_lzw")
    plt.close(fig)


if __name__ == "__main__":
    main()
