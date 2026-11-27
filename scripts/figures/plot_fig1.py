"""Draw the three-panel Fig. 1 (coaxial DBD reactor, regime shift, design-space map)."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MASTER_CSV = ROOT / "data/processed/master_electrical_168.csv"
SCREEN_CSV = ROOT / "figures/source_data/Fig3b_fixed35_waveform.csv"

INK = "#252b2c"
MUTED = "#526060"
GRID = "#e2e6e5"
TEAL = "#427368"
TEAL_PALE = "#eaf2ef"
SLATE = "#6f8799"
SLATE_PALE = "#edf3f6"
TERRA = "#a96652"
TERRA_PALE = "#f6ece8"
CERAMIC = "#ddc3ac"
EDGE = "#586b71"
METAL = ("#576a73", "#8699a0", "#c4d0d3", "#8b9ba2", "#586e78")
EPS_STAR = 33.68


def cyl_band(ax, x0, x1, y0, y1, colors, *, zorder, ec=EDGE, lw=0.48):
    palette = LinearSegmentedColormap.from_list("surf", colors)
    levels = np.linspace(y0, y1, 32)
    for i, (lo, hi) in enumerate(zip(levels[:-1], levels[1:], strict=True)):
        ax.add_patch(Rectangle((x0, lo), x1 - x0, hi - lo + 0.001,
                               fc=palette(i / (len(levels) - 2)), ec="none", zorder=zorder))
    if ec is not None:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                               fc="none", ec=ec, lw=lw, zorder=zorder + 0.05))


def draw_panel_a(fig):
    """Panel a: Coaxial DBD reactor cutaway, diagnostics and calibration dataset."""
    ax = fig.add_axes([0.012, 0.025, 0.415, 0.945])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    ax.text(0.01, 0.985, "a", fontsize=11.5, fontweight="bold", va="top", ha="left", color=INK)
    ax.text(0.072, 0.985, "Coaxial DBD reactor & measurements",
            fontsize=9.6, fontweight="bold", va="top", ha="left", color=INK)

    x0, x1, cy = 0.24, 0.77, 0.71
    r_out, r_in, r_rod = 0.118, 0.090, 0.026

    ax.add_patch(Ellipse((x0, cy), 0.068, 2 * r_out + 0.012, fc="#9eadb0", ec=EDGE, lw=0.6, zorder=2))
    cyl_band(ax, x0, x1, cy - r_out, cy + r_out,
             ("#a68c77", "#d7bda4", "#f0dfcc", "#d2b295", CERAMIC), zorder=2.2)
    cyl_band(ax, x0, x1, cy - r_in, cy + r_in,
             ("#b1c2c8", "#e6efee", "#f4f8f7", "#e4eff0", "#b8c9ce"), zorder=3.0)

    gx0, gx1 = 0.34, 0.67
    for side in (-1, 1):
        y_lo = cy + (r_rod + 0.004 if side > 0 else -(r_in - 0.004))
        y_hi = cy + (r_in - 0.004 if side > 0 else -(r_rod + 0.004))
        ax.add_patch(Rectangle((gx0, y_lo), gx1 - gx0, y_hi - y_lo,
                               fc="#73a4ad", ec="none", alpha=0.22, zorder=3.3))
        mid = 0.5 * (y_lo + y_hi)
        span = 0.45 * (y_hi - y_lo)
        ax.add_patch(Rectangle((gx0 + 0.01, mid - span), gx1 - gx0 - 0.02, 2 * span,
                               fc="#a5d1d8", ec="none", alpha=0.25, zorder=3.4))

    ax.add_patch(Ellipse((x1, cy), 0.078, 2 * r_out + 0.008, fc="#748b95", ec=EDGE, lw=0.65, zorder=4.2))
    ax.add_patch(Ellipse((x1 + 0.002, cy + 0.001), 0.070, 2 * r_out - 0.002, fc="#c7a88e", ec=EDGE, lw=0.45, zorder=4.4))
    ax.add_patch(Ellipse((x1 + 0.003, cy), 0.052, 2 * r_in, fc="#6a8390", ec=EDGE, lw=0.50, zorder=4.6))
    ax.add_patch(Ellipse((x1 + 0.002, cy + 0.001), 0.044, 2 * r_in - 0.008, fc="#cde0e3", ec="none", zorder=4.7))

    for side in (-1, 1):
        ys = cy + side * r_out + (0 if side > 0 else -0.014)
        cyl_band(ax, gx0, gx1, ys, ys + 0.014, ("#5f6f75", "#bcc5c2", "#6c7c82"), zorder=4.0, lw=0.45)

    cyl_band(ax, 0.175, x0 + 0.005, cy - 0.036, cy + 0.036,
             ("#88999c", "#dce5e2", "#f2f3e9", "#a1aca7"), zorder=4.3)
    ax.add_patch(Ellipse((0.175, cy), 0.020, 0.072, fc="#b4bfbc", ec=EDGE, lw=0.55, zorder=4.45))
    cyl_band(ax, x0 - 0.01, x1 + 0.003, cy - r_rod, cy + r_rod, METAL, zorder=5.0)
    ax.add_patch(Ellipse((x1 + 0.003, cy), 0.022, 2 * r_rod, fc="#849ca6", ec=EDGE, lw=0.5, zorder=5.3))

    cyl_band(ax, 0.165, 0.228, cy + 0.045, cy + 0.068,
             ("#7b8d94", "#d6e0e2", "#889aa1"), zorder=4.6)
    ax.add_patch(FancyArrowPatch((0.035, cy + 0.056), (0.160, cy + 0.056),
                                 arrowstyle="-|>", mutation_scale=8.5, lw=1.15, color=TEAL, zorder=6))
    ax.add_patch(FancyArrowPatch((0.232, cy + 0.056), (0.325, cy + 0.056),
                                 arrowstyle="-|>", mutation_scale=7.5, lw=1.0, color=TEAL, zorder=6))
    ax.text(0.095, cy + 0.092, r"$\mathrm{CH_4 + CO_2}$", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=INK)

    for dy in (-0.042, 0.042):
        ax.plot([x1 + 0.038, x1 + 0.075, x1 + 0.105, 0.94],
                [cy + dy, cy + dy, cy, cy], color="#7ba19c", lw=1.05, zorder=3)
    ax.add_patch(FancyArrowPatch((0.90, cy), (0.975, cy),
                                 arrowstyle="-|>", mutation_scale=8.5, lw=1.15, color=TEAL, zorder=6))
    ax.text(0.905, cy + 0.062, r"$\mathrm{H_2 + CO}$", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=INK)
    ax.text(0.905, cy - 0.055, "Syngas", ha="center", va="top", fontsize=7.3, color=MUTED)

    ax.plot([0.105, 0.105, 0.165], [cy - 0.075, cy, cy], color=SLATE, lw=1.1, zorder=4)
    ax.add_patch(Circle((0.105, cy - 0.102), 0.027, fc="white", ec=EDGE, lw=0.7, zorder=5))
    ph = np.linspace(0, 2 * np.pi, 40)
    ax.plot(0.105 + np.linspace(-0.015, 0.015, 40), cy - 0.102 + 0.010 * np.sin(ph),
            color=TEAL, lw=0.85, zorder=6)
    ax.text(0.105, cy - 0.145, "HV AC", ha="center", va="top", fontsize=7.2, fontweight="bold", color=INK)

    ax.plot([0.39, 0.39], [cy - r_out - 0.014, cy - r_out - 0.052], color=EDGE, lw=0.85, zorder=4)
    for dy, span in ((0.052, 0.044), (0.064, 0.028), (0.076, 0.014)):
        ax.plot([0.39 - span / 2, 0.39 + span / 2],
                [cy - r_out - dy, cy - r_out - dy], color=EDGE, lw=0.85, zorder=4)

    ax.add_patch(FancyArrowPatch((0.695, cy + r_rod + 0.004), (0.695, cy + r_in - 0.002),
                                 arrowstyle="<->", mutation_scale=6.5, lw=0.8, color=INK, zorder=6))
    ax.plot([0.695, 0.695], [cy + r_in + 0.006, cy + r_out + 0.055], color=EDGE, lw=0.6, zorder=5)
    ax.text(0.695, cy + r_out + 0.065, r"Gas gap $d$", ha="center", va="bottom",
            fontsize=7.6, fontweight="bold", color=TEAL)

    ax.annotate("Outer ground", xy=(0.45, cy + r_out + 0.014), xytext=(0.41, cy + r_out + 0.068),
                ha="center", va="bottom", fontsize=7.4, color=INK,
                arrowprops=dict(arrowstyle="-", color=EDGE, lw=0.65, shrinkA=1, shrinkB=0))

    ax.annotate(r"Dielectric barrier ($\varepsilon_r$)",
                xy=(0.715, cy - r_out + 0.012), xytext=(0.735, cy - r_out - 0.058),
                ha="center", va="top", fontsize=7.5, color=TERRA, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=TERRA, lw=0.75, shrinkA=1, shrinkB=0))

    ax.plot([0.50, 0.50], [0.495, 0.458], color="#a8b5b2", lw=0.85)
    ax.plot([0.255, 0.745], [0.458, 0.458], color="#a8b5b2", lw=0.85)
    for cx in (0.255, 0.745):
        ax.add_patch(FancyArrowPatch((cx, 0.458), (cx, 0.422),
                                     arrowstyle="-|>", mutation_scale=8.5, lw=0.85, color="#7d8f8c"))

    for x, w, title, sub1, sub2, fc, ec in (
        (0.035, 0.44, "Oscilloscope", r"$V(t)$ & charge $Q(t)$", "816 waveform files", SLATE_PALE, "#9fb4c0"),
        (0.525, 0.44, "GC–TCD/FID", r"$\mathrm{CH_4,\ CO_2,\ H_2,\ CO}$", "168 operating records", TEAL_PALE, "#9dbab2"),
    ):
        ax.add_patch(FancyBboxPatch((x, 0.275), w, 0.145,
                                    boxstyle="round,pad=0.0,rounding_size=0.022",
                                    fc=fc, ec=ec, lw=0.75, zorder=2))
        cx = x + w / 2
        ax.text(cx, 0.386, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK)
        ax.text(cx, 0.340, sub1, ha="center", va="center", fontsize=7.4, color=INK)
        ax.text(cx, 0.298, sub2, ha="center", va="center", fontsize=7.1, color=MUTED, fontweight="bold")

    ax.add_patch(FancyBboxPatch((0.035, 0.020), 0.930, 0.218,
                                boxstyle="round,pad=0.0,rounding_size=0.022",
                                fc="#f7f6f2", ec="#d4d1c8", lw=0.75, zorder=2))
    ax.text(0.065, 0.205, "Conventional calibration dataset (168 records)",
            ha="left", va="center", fontsize=7.8, fontweight="bold", color=INK)

    badges = [
        (0.065, "PTFE", r"$\varepsilon_r = 2.1$", "n = 36", "#edeae3", "#9b9488"),
        (0.365, "Quartz", r"$\varepsilon_r = 3.8$", "n = 55", "#e7eef2", "#7a98a8"),
        (0.665, "Alumina", r"$\varepsilon_r = 9.8$", "n = 77", "#f2e7e2", "#a96652"),
    ]
    for bx, mat, eps_txt, n_txt, bfc, bec in badges:
        ax.add_patch(FancyBboxPatch((bx, 0.088), 0.272, 0.088,
                                    boxstyle="round,pad=0.0,rounding_size=0.016",
                                    fc=bfc, ec=bec, lw=0.65, zorder=3))
        ax.text(bx + 0.136, 0.148, f"{mat} ({n_txt})", ha="center", va="center",
                fontsize=7.2, fontweight="bold", color=INK, zorder=4)
        ax.text(bx + 0.136, 0.109, eps_txt, ha="center", va="center",
                fontsize=6.9, color=MUTED, zorder=4)

    ax.text(0.50, 0.048, r"Gap $d$ = 1–3 mm  ·  7.5–9.5 kHz  ·  30–50 sccm equimolar feed",
            ha="center", va="center", fontsize=7.0, color=MUTED, zorder=4)

    fig.add_artist(plt.Line2D([0.436, 0.436], [0.045, 0.945], transform=fig.transFigure,
                              color="#dde3e1", lw=0.75))


def draw_panel_b(fig):
    """Panel b: Physical cross-dielectric regime shift and fixed-power study bridge."""
    ax = fig.add_axes([0.452, 0.565, 0.535, 0.405])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    ax.text(0.005, 0.965, "b", fontsize=11.5, fontweight="bold", va="top", ha="left", color=INK)
    ax.text(0.052, 0.965, "Cross-dielectric discharge regime shift",
            fontsize=9.6, fontweight="bold", va="top", ha="left", color=INK)

    ax.add_patch(FancyBboxPatch((0.010, 0.255), 0.375, 0.595,
                                boxstyle="round,pad=0.0,rounding_size=0.022",
                                fc="#f6f5f0", ec="#cfc9be", lw=0.75, zorder=1))
    ax.text(0.1975, 0.798, r"Conventional ($\varepsilon_r = 2.1\text{–}9.8$)",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color=INK)
    qv_x = np.array([0.045, 0.088, 0.170, 0.127, 0.045])
    qv_y = np.array([0.485, 0.695, 0.718, 0.508, 0.485])
    ax.plot(qv_x, qv_y, color=SLATE, lw=1.25, zorder=3)
    ax.fill(qv_x, qv_y, color=SLATE, alpha=0.14, zorder=2)
    ax.text(0.050, 0.688, "$Q$", fontsize=6.6, color=SLATE, ha="center", va="center")
    ax.text(0.164, 0.480, "$V$", fontsize=6.6, color=SLATE, ha="center", va="center")

    t = np.linspace(0, 1, 300)
    cur = np.zeros_like(t)
    for pk, amp in ((0.14, 0.85), (0.24, 0.68), (0.34, 0.55), (0.64, -0.82), (0.74, -0.66), (0.84, -0.52)):
        cur += amp * np.exp(-((t - pk) / 0.022) ** 2)
    ax.plot([0.200, 0.365], [0.598, 0.598], color="#c6d0ce", lw=0.55, zorder=2)
    ax.plot(0.200 + 0.165 * t, 0.598 + 0.115 * cur, color=SLATE, lw=1.05, zorder=3)
    ax.text(0.200, 0.728, "$I_p$", fontsize=6.5, color=SLATE, ha="left", va="center")
    ax.text(0.365, 0.558, "$t$", fontsize=6.5, color=SLATE, ha="right", va="center")
    ax.text(0.1975, 0.352, "Multiple narrow pulses\nHigh breakdown voltage",
            ha="center", va="center", fontsize=6.9, color=MUTED, linespacing=1.22)

    ax.add_patch(FancyArrowPatch((0.392, 0.615), (0.608, 0.615),
                                 arrowstyle="-|>", mutation_scale=11, lw=1.3,
                                 linestyle=(0, (3, 2)), color=TERRA, zorder=3))
    ax.text(0.500, 0.725, r"Change $\varepsilon_r$ & $d$", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=TERRA)
    ax.text(0.500, 0.475, "Alters $V_b$, $C_{\\mathrm{eff}}$\n& pulse timing",
            ha="center", va="center", fontsize=6.9, color=TERRA, linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.24", fc=TERRA_PALE, ec="#d8b5a7", lw=0.6))

    ax.add_patch(FancyBboxPatch((0.615, 0.255), 0.375, 0.595,
                                boxstyle="round,pad=0.0,rounding_size=0.022",
                                fc="#f8f2ef", ec="#d7b6a8", lw=0.75, zorder=1))
    ax.text(0.8025, 0.798, r"High permittivity ($\varepsilon_r \gg 100$)",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color=INK)
    ang = np.linspace(0, 2 * np.pi, 120)
    rx = 0.052 * np.sign(np.cos(ang)) * (np.abs(np.cos(ang)) ** 0.45)
    ry = 0.096 * np.sign(np.sin(ang)) * (np.abs(np.sin(ang)) ** 0.45)
    ax.plot(0.710 + rx, 0.598 + ry, color=TERRA, lw=1.25, zorder=3)
    ax.fill(0.710 + rx, 0.598 + ry, color=TERRA, alpha=0.14, zorder=2)
    ax.text(0.640, 0.706, "$Q$", fontsize=6.6, color=TERRA, ha="center", va="center")
    ax.text(0.774, 0.486, "$V$", fontsize=6.6, color=TERRA, ha="center", va="center")

    tb = np.array([0.0, 0.05, 0.32, 0.44, 0.55, 0.82, 0.94, 1.0])
    ib = np.array([0.0, 0.0, 0.88, 0.0, 0.0, -0.88, 0.0, 0.0])
    ax.plot([0.800, 0.968], [0.598, 0.598], color="#d9c6be", lw=0.55, zorder=2)
    ax.fill_between(0.800 + 0.168 * tb, 0.598, 0.598 + 0.112 * ib, color=TERRA, alpha=0.18, zorder=2)
    ax.plot(0.800 + 0.168 * tb, 0.598 + 0.112 * ib, color=TERRA, lw=1.15, zorder=3)
    ax.text(0.800, 0.728, "$I_p$", fontsize=6.5, color=TERRA, ha="left", va="center")
    ax.text(0.968, 0.558, "$t$", fontsize=6.5, color=TERRA, ha="right", va="center")
    ax.text(0.8025, 0.352, "Broad single pulse / half-cycle\nLower applied voltage",
            ha="center", va="center", fontsize=6.9, color=MUTED, linespacing=1.22)

    ax.add_patch(FancyBboxPatch((0.010, 0.025), 0.980, 0.175,
                                boxstyle="round,pad=0.0,rounding_size=0.020",
                                fc=TEAL_PALE, ec="#9dbab2", lw=0.75, zorder=2))
    ax.text(0.500, 0.112,
            r"This study:  ($P^*$, $\varepsilon_r$, $d$)  →  Waveform inversion  →  ($V_{\mathrm{eff}}$, $\sigma$)  →  Syngas",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1f473f", zorder=3)


def draw_panel_c(fig, master, screen):
    """Panel c: Real-coordinate parameter space (gap d vs log permittivity eps_r)."""
    left, bottom, width, height = 0.518, 0.112, 0.455, 0.375
    ax = fig.add_axes([left, bottom, width, height])
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    ax.add_patch(FancyBboxPatch(
        (0.65, 1.5), 2.75, 12.0,
        boxstyle="round,pad=0.0,rounding_size=0.15",
        fc="#f3f1ea", ec="#a89f91", lw=0.75, linestyle="-", zorder=1,
    ))
    ax.add_patch(Rectangle(
        (0.65, 160), 19.7, 12000 - 160,
        fc="#e8f1ee", ec="#8bb0a6", lw=0.75, linestyle="-", zorder=1,
    ))

    hi = screen.loc[screen.epsilon.gt(100)]
    ax.scatter(hi.gap_mm, hi.epsilon, s=5.5, color="#6d998e", alpha=0.55, linewidths=0, zorder=2)

    cal_pts = master.groupby(["material", "gap_mm"]).size().reset_index(name="n")
    mat_styles = {
        "PTFE": ("#8f867a", "o", 2.1),
        "Quartz": (SLATE, "s", 3.8),
        "Alumina": (TERRA, "^", 9.8),
    }
    for mat, (col, mk, eps_v) in mat_styles.items():
        sub = cal_pts.loc[cal_pts.material.eq(mat)]
        ax.scatter(sub.gap_mm, np.full(len(sub), eps_v), s=24, marker=mk,
                   facecolor=col, edgecolor="white", linewidth=0.45, zorder=4)

    ax.text(3.75, 9.8, "Alumina (9.8)", ha="left", va="center", fontsize=6.7, color=TERRA, fontweight="bold")
    ax.text(3.75, 3.8, "Quartz (3.8)", ha="left", va="center", fontsize=6.7, color="#496475", fontweight="bold")
    ax.text(3.75, 2.0, "PTFE (2.1)", ha="left", va="center", fontsize=6.7, color="#6b6359", fontweight="bold")
    ax.text(0.60, 15.2, "Calibration (168)", ha="left", va="bottom",
            fontsize=6.25, color=MUTED, fontweight="bold")

    ax.axhline(EPS_STAR, color="#6a8582", linestyle=":", linewidth=0.95, zorder=2.5)
    ax.text(20.35, EPS_STAR * 0.78, r"Attenuation onset $\varepsilon^* = 33.7$",
            ha="right", va="top", fontsize=6.5, color="#3b5e5a", style="italic")

    ax.plot([10.88, 10.88], [160, 12000], color=TERRA, linestyle="--", linewidth=0.85, zorder=3)
    ax.text(11.2, 235, r"Library $\tau_{\mathrm{res}}$ limit", ha="left", va="bottom",
            fontsize=6.3, color=TERRA, style="italic")

    ax.scatter([12.5], [3200], marker="*", s=95, facecolor="white", edgecolor=INK,
               linewidth=0.8, zorder=6)
    ax.annotate("PZT reference\n(3,200, 12.5 mm)", xy=(12.95, 3200), xytext=(16.7, 2300),
                ha="center", va="top", fontsize=6.5, fontweight="bold", color=INK, linespacing=1.12,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.65, shrinkA=2, shrinkB=2),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#b9c9c4", lw=0.5, alpha=0.92),
                zorder=7)

    ax.text(1.15, 7600, "35 W design screen (105 nodes)", ha="left", va="center",
            fontsize=6.9, fontweight="bold", color="#26544b",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.78), zorder=5)

    ax.add_patch(FancyArrowPatch(
        (5.5, 14), (8.8, 520),
        connectionstyle="arc3,rad=-0.22",
        arrowstyle="-|>", mutation_scale=11, lw=1.35, color=TEAL, zorder=5,
    ))
    ax.text(8.8, 76, "Fixed-power mapping\n+ attenuation $(1-\\omega)$",
            ha="left", va="center", fontsize=6.5, fontweight="bold", color=TEAL, linespacing=1.15)

    ax.set(yscale="log", xlim=(0, 21), ylim=(1.2, 16000),
           xticks=[1, 3, 8, 12.5, 16, 20],
           xticklabels=["1", "3", "8", "12.5", "16", "20"],
           yticks=[1, 10, 100, 1000, 10000],
           yticklabels=["1", "10", "100", "1,000", "10,000"],
           xlabel="Discharge gap $d$ (mm)",
           ylabel=r"Relative permittivity, $\varepsilon_r$")
    ax.minorticks_off()
    ax.xaxis.label.set_size(8.4)
    ax.yaxis.label.set_size(8.4)
    ax.xaxis.labelpad = 3
    ax.yaxis.labelpad = 3
    ax.tick_params(length=2.5, pad=2.5, labelsize=7.9)
    ax.grid(color=GRID, linewidth=0.45, alpha=0.7)

    fig.text(0.454, 0.512, "c", fontsize=11.5, fontweight="bold", va="bottom", ha="left", color=INK)
    fig.text(0.480, 0.512, "Calibration domain versus 35 W design-screening space",
             fontsize=9.2, fontweight="bold", va="bottom", ha="left", color=INK)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    master = pd.read_csv(MASTER_CSV)
    screen = pd.read_csv(SCREEN_CSV)
    assert len(master) == 168 and screen.epsilon.gt(100).sum() == 105

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "pdf.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "axes.linewidth": 0.65, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    })

    fig = plt.figure(figsize=(7.25, 4.48), dpi=600, facecolor="white")
    draw_panel_a(fig)
    draw_panel_b(fig)
    draw_panel_c(fig, master, screen)

    args.output.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(args.output / f"Fig1.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
