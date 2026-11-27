"""Render the four-panel Fig. 2 (workflow, electrical attribution, parity, multi-species errors)."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
F1_SUMMARY = ROOT / "results/f1_oracle_k/f1_summary.csv"
PRED_CSV = ROOT / "figures/source_data/Fig2b_predictions.csv"
CTRL_CSV = ROOT / "figures/source_data/Fig2b_same_power_voltage_control.csv"

INK = "#252b2c"
MUTED = "#526060"
GRID = "#e2e6e5"
TAUPE = "#b8b1a7"
TAUPE_DARK = "#827a70"
SLATE = "#7a98a8"
TEAL = "#427368"
TERRA = "#a96652"
TERRA_SOFT = "#c98b78"

FIG_W, FIG_H = 7.25, 4.72
ROW2_BOTTOM = 0.148
ROW2_H = 0.422
ROW2_TITLE_Y = ROW2_BOTTOM + ROW2_H + 0.024
ROW2_TAG_Y = ROW2_TITLE_Y + 0.002


def draw_workflow_banner(fig):
    """Panel a: Horizontal four-stage fixed-power mapping workflow."""
    ax = fig.add_axes([0.012, 0.705, 0.976, 0.270])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    ax.text(0.004, 0.95, "a", fontsize=11.5, fontweight="bold", va="top", ha="left", color=INK)
    ax.text(0.028, 0.95, "Fixed-power discharge-to-composition mapping",
            fontsize=10.0, fontweight="bold", va="top", ha="left", color=INK)

    ax.add_patch(FancyBboxPatch(
        (0.008, 0.04), 0.984, 0.74,
        boxstyle="round,pad=0.0,rounding_size=0.020",
        facecolor="#f8faf9", edgecolor="#d4dfdc", linewidth=0.75, zorder=1,
    ))

    cards = [
        (0.020, 0.188, "1. Design inputs",
         "Target power $P^*$\nPermittivity $\\varepsilon_r$ · Gap $d$",
         "#f4f2ec", "#b5b0a4", INK),
        (0.242, 0.228, "2. Circuit inversion",
         "Solve $V_a(t)$ & pulse timing\n$P^* = f\\oint V_a\\,\\mathrm{d}Q$ · Eq. (1a)",
         "#edf3f6", "#7a98a8", "#2d4c5c"),
        (0.504, 0.224, "3. Waveform interface",
         "Eff. voltage $V_{\\mathrm{eff}}$ · Eq. (1b)\nField width $\\sigma$ · Eq. (1c)",
         "#e9f2ee", "#5c8c80", "#28534a"),
        (0.762, 0.218, "4. Outlet chemistry",
         "BOLOS–Cantera RF surrogate\nAttenuation $(1-\\omega)$ · Eq. (2)",
         "#e0ede8", "#427368", "#1f473f"),
    ]

    y0, h = 0.125, 0.57
    for x, w, title, body, fc, ec, title_col in cards:
        ax.add_patch(FancyBboxPatch(
            (x, y0), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=fc, edgecolor=ec, linewidth=0.8, zorder=2,
        ))
        cx = x + w / 2
        ax.text(cx, y0 + h * 0.78, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=title_col, zorder=3)
        ax.text(cx, y0 + h * 0.34, body, ha="center", va="center",
                fontsize=7.05, color=INK, linespacing=1.34, zorder=3)

    ym = y0 + h / 2
    for x_start, x_end in ((0.211, 0.239), (0.473, 0.501), (0.731, 0.759)):
        ax.add_patch(FancyArrowPatch(
            (x_start, ym), (x_end, ym),
            arrowstyle="-|>", mutation_scale=10.0, linewidth=1.1,
            color=TEAL, shrinkA=0, shrinkB=0, zorder=4,
        ))


def draw_panel_b(fig, f1):
    """Panel b: Leave-one-material-out electrical power MAE + alumina parameter attribution."""
    left, width = 0.128, 0.202
    ax = fig.add_axes([left, ROW2_BOTTOM, width, ROW2_H])
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    lomo = f1.loc[f1.variant.eq("baseline_lomo")].set_index("held")
    alu = f1.loc[f1.held.eq("Alumina")].set_index("variant")
    np.testing.assert_array_equal(lomo.loc[["PTFE", "Quartz", "Alumina"], "n"], [36, 55, 77])

    y_pos = np.array([0.0, 1.0, 2.0, 3.45, 4.45, 5.45])
    labels = [
        "PTFE (36)",
        "Quartz (55)",
        "Alumina (77)",
        "+ Gap cap. $k_2$",
        "+ Breakdown $k_3$",
        "+ All 5 params",
    ]
    vals = [
        lomo.loc["PTFE", "mae_w"],
        lomo.loc["Quartz", "mae_w"],
        lomo.loc["Alumina", "mae_w"],
        alu.loc["oracle_k2", "mae_w"],
        alu.loc["oracle_k3", "mae_w"],
        alu.loc["oracle_all5", "mae_w"],
    ]
    np.testing.assert_allclose(np.round(vals, 1), [4.8, 10.3, 45.8, 34.2, 25.3, 6.4])
    colors = [TAUPE, TAUPE, TERRA, TERRA_SOFT, SLATE, TEAL]

    ax.barh(y_pos, vals, height=0.58, color=colors, edgecolor="#384242", linewidth=0.35, zorder=3)
    for y, v in zip(y_pos, vals, strict=True):
        ax.text(v + 1.5, y, f"{v:.1f}", va="center", ha="left", fontsize=7.5,
                fontweight="bold" if y in (2.0, 5.45) else "normal", color=INK)

    ax.axhline(2.72, color="#c6d0ce", linestyle="--", linewidth=0.75, zorder=2)
    ax.text(72.5, 0.18, "Leave-one-out\n(applied voltage)", ha="right", va="center",
            fontsize=6.4, color=MUTED, style="italic", linespacing=1.15)
    ax.text(72.5, 5.42, "Alumina attribution\n(same-record)", ha="right", va="center",
            fontsize=6.4, color=MUTED, style="italic", linespacing=1.15)
    ax.text(72.5, 4.45, "bias: +35→−1.5 W", va="center", ha="right",
            fontsize=5.55, color="#315060",
            bbox=dict(boxstyle="round,pad=0.17", fc="#eef4f7", ec="#b9ccd6", lw=0.45))

    ax.set_yticks(y_pos, labels)
    ax.set_ylim(6.05, -0.60)
    ax.set_xlim(0, 74)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("Power MAE (W)", fontsize=8.3, labelpad=3)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=7.5)
    ax.tick_params(axis="x", length=2.5, pad=2.5, labelsize=7.8)
    ax.grid(axis="x", color=GRID, linewidth=0.55)

    fig.text(0.015, ROW2_TAG_Y, "b", fontsize=11.5, fontweight="bold", va="bottom", ha="left", color=INK)
    fig.text(left + width / 2, ROW2_TITLE_Y, "Electrical transfer diagnosis",
             fontsize=8.9, fontweight="bold", va="bottom", ha="center", color=INK)
    return ax


def draw_panel_c(fig, merged):
    """Panel c: Individual-record CH4 parity plot for 69 held-out alumina records."""
    width = ROW2_H * FIG_H / FIG_W
    left = 0.408
    ax = fig.add_axes([left, ROW2_BOTTOM, width, ROW2_H])
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    y_meas = 100 * merged["measured_CH4"].to_numpy()
    y_volt = 100 * merged["voltage_driven_CH4"].to_numpy()
    y_wave = 100 * merged["unified_CH4"].to_numpy()
    in_win = merged["within_28_to_42_w"].to_numpy().astype(bool)
    assert int(in_win.sum()) == 7
    assert round(float(np.abs(y_wave[in_win] - y_meas[in_win]).mean()), 2) == 4.83

    lims = (0, 65)
    grid_x = np.linspace(lims[0], lims[1], 100)
    ax.fill_between(grid_x, np.maximum(0, grid_x - 10), np.minimum(lims[1], grid_x + 10),
                    color="#e9f0ee", alpha=0.85, linewidth=0, zorder=1)
    ax.plot(lims, lims, color="#6d7c7c", linestyle="--", linewidth=0.85, zorder=2)
    ax.text(47.5, 57.2, "±10 pp", fontsize=6.5, color="#4f6c66", rotation=45, ha="center", va="center")

    h_volt = ax.scatter(y_meas, y_volt, s=16, facecolor=TAUPE, edgecolor=TAUPE_DARK,
                        linewidth=0.45, alpha=0.65, zorder=3)
    h_wave = ax.scatter(y_meas[~in_win], y_wave[~in_win], s=19, facecolor=TEAL, edgecolor="white",
                        linewidth=0.45, alpha=0.88, zorder=4)
    h_win = ax.scatter(y_meas[in_win], y_wave[in_win], s=27, marker="D", facecolor=TERRA,
                       edgecolor="white", linewidth=0.55, alpha=0.95, zorder=5)

    ax.text(0.97, 0.04,
            "Held-out alumina (n = 69)\n"
            "Voltage-driven: 25.0 pp\n"
            "Waveform map: 6.9 pp\n"
            "28–42 W subset: 4.8 pp",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.25, color=INK,
            linespacing=1.28,
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#cfd9d6", lw=0.55, alpha=0.94),
            zorder=6)

    ax.set(xlim=lims, ylim=lims,
           xticks=[0, 20, 40, 60], yticks=[0, 20, 40, 60],
           xlabel=r"Measured CH$_4$ conversion (%)",
           ylabel=r"Predicted CH$_4$ conversion (%)")
    ax.xaxis.label.set_size(8.3)
    ax.yaxis.label.set_size(8.3)
    ax.xaxis.labelpad = 3
    ax.yaxis.labelpad = 3
    ax.tick_params(length=2.5, pad=2.5, labelsize=7.8)
    ax.grid(color=GRID, linewidth=0.5)

    fig.text(left - 0.056, ROW2_TAG_Y, "c", fontsize=11.5, fontweight="bold", va="bottom", ha="left", color=INK)
    fig.text(left + width / 2, ROW2_TITLE_Y, r"Alumina CH$_4$ parity",
             fontsize=8.9, fontweight="bold", va="bottom", ha="center", color=INK)
    return ax, (h_volt, h_wave, h_win)


def draw_panel_d(fig, merged):
    """Panel d: Three-method MAE and per-record IQR across CH4, CO2, H2, CO."""
    left, width = 0.754, 0.228
    ax = fig.add_axes([left, ROW2_BOTTOM, width, ROW2_H])
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    species = ("CH4", "CO2", "H2", "CO")
    labels = (r"CH$_4$", r"CO$_2$", r"H$_2$", "CO")
    routes = (
        ("voltage_driven", TAUPE, "Applied-voltage input"),
        ("regression", SLATE, "Measured power, regression voltage"),
        ("unified", TEAL, "Measured power, waveform mapping"),
    )

    x = np.arange(len(species))
    bw = 0.275
    shifts = (-bw, 0.0, bw)
    lbl_nudge = (0.0, 0.01, +0.06)

    mae_table = []
    bar_handles = []
    for shift, nudge, (route, color, lbl) in zip(shifts, lbl_nudge, routes, strict=True):
        means, q25s, q75s = [], [], []
        for sp in species:
            err = 100 * np.abs(merged[f"{route}_{sp}"].to_numpy() - merged[f"measured_{sp}"].to_numpy())
            means.append(err.mean())
            q25s.append(np.percentile(err, 25))
            q75s.append(np.percentile(err, 75))
        means = np.array(means)
        q25s = np.array(q25s)
        q75s = np.array(q75s)
        mae_table.append(means)

        bars = ax.bar(x + shift, means, bw * 0.86, color=color, edgecolor="#384242",
                      linewidth=0.35, label=lbl, zorder=3)
        bar_handles.append(bars[0])

        for xi, m, lo, hi in zip(x + shift, means, q25s, q75s, strict=True):
            ax.plot([xi, xi], [lo, hi], color="#2a3335", linewidth=0.80, zorder=4)
            ax.plot([xi - 0.042, xi + 0.042], [lo, lo], color="#2a3335", linewidth=0.65, zorder=4)
            ax.plot([xi - 0.042, xi + 0.042], [hi, hi], color="#2a3335", linewidth=0.65, zorder=4)
            top_y = max(m, hi)
            y_bump = 1.05 if route == "regression" else 0.85
            ax.text(xi + nudge, top_y + y_bump, f"{m:.1f}", ha="center", va="bottom",
                    fontsize=5.75, color=INK, fontweight="bold" if route == "unified" else "normal")

    np.testing.assert_array_equal(
        np.round(mae_table, 2),
        [
            [24.98, 29.03, 8.17, 14.79],
            [7.87, 8.57, 4.12, 5.02],
            [6.90, 7.99, 3.82, 4.74],
        ],
    )

    ax.set(xticks=x, xticklabels=labels, xlim=(-0.52, 3.55), ylim=(0, 46),
           yticks=[0, 10, 20, 30, 40],
           ylabel="Error (percentage points)",
           xlabel="Outlet metric (MAE bars, IQR)")
    ax.xaxis.label.set_size(8.1)
    ax.yaxis.label.set_size(8.3)
    ax.xaxis.labelpad = 3
    ax.yaxis.labelpad = 3
    ax.tick_params(length=2.5, pad=2.5, labelsize=7.8)
    ax.grid(axis="y", color=GRID, linewidth=0.55)

    ax.text(0.98, 0.96, "Same-power waveform gain:\n0.3–1.0 pp across outputs",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.3, color="#295249",
            linespacing=1.22,
            bbox=dict(boxstyle="round,pad=0.24", fc="#edf4f1", ec="#b9cfc7", lw=0.5))

    fig.text(left - 0.056, ROW2_TAG_Y, "d", fontsize=11.5, fontweight="bold", va="bottom", ha="left", color=INK)
    fig.text(left + width / 2, ROW2_TITLE_Y, "Multi-species error comparison",
             fontsize=8.9, fontweight="bold", va="bottom", ha="center", color=INK)
    return ax, bar_handles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    f1 = pd.read_csv(F1_SUMMARY)
    p1 = pd.read_csv(PRED_CSV)
    p2 = pd.read_csv(CTRL_CSV)
    assert p1.material.eq("Alumina").all() and p1.record_id.nunique() == len(p1) == 69
    merged = p1.merge(p2[["record_id", "regression_CH4", "regression_CO2", "regression_H2", "regression_CO"]],
                      on="record_id")
    assert len(merged) == 69

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "pdf.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "axes.linewidth": 0.65, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    })

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=600, facecolor="white")
    draw_workflow_banner(fig)
    draw_panel_b(fig, f1)
    _, (_, _, h_win) = draw_panel_c(fig, merged)
    _, bar_handles = draw_panel_d(fig, merged)

    legend_handles = [*bar_handles, h_win]
    legend_labels = [
        "Applied-voltage input",
        "Measured power, regression voltage",
        "Measured power, waveform mapping",
        "28–42 W subset (c, n = 7)",
    ]
    fig.legend(legend_handles, legend_labels, loc="lower center", ncol=4,
               bbox_to_anchor=(0.50, 0.012), frameon=False, fontsize=7.2,
               handlelength=1.1, handletextpad=0.45, columnspacing=1.15)

    args.output.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(args.output / f"Fig2.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
