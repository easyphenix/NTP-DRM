"""Render Fig. 3 and Supplementary Fig. 4 from the 35 W screening grids."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator


ROOT = Path(__file__).resolve().parents[2]
INK = "#252b2c"
LIMIT_COLOR = "#8a4b38"
TAU_LIMIT_GAP_MM = 10.88
COLOURS = LinearSegmentedColormap.from_list(
    "sea", ["#f6efe1", "#dce5d9", "#aac8bc", "#638f88", "#2a554f"]
)
VOLTAGE_MARKS = (("floor", "v", "0.4 kV floor"), ("ceiling", "^", "2.0 kV ceiling"))


def draw_map(ax, nodes, response, scale, lines, label_levels, label_fmt, *, high, manual_labels=None):
    table = nodes.pivot(index="epsilon", columns="gap_mm", values=response)
    log_eps = np.log(table.index.to_numpy(float))
    gaps = table.columns.to_numpy(float)
    x, y = np.meshgrid(np.linspace(gaps[0], gaps[-1], 121),
                       np.linspace(log_eps[0], log_eps[-1], 101))
    z = RegularGridInterpolator((log_eps, gaps), table.to_numpy())((y, x))
    assert np.isfinite(z).all() and z.min() >= scale.vmin and z.max() <= scale.vmax
    ax.contourf(x, np.exp(y), z, levels=np.linspace(scale.vmin, scale.vmax, 26),
                cmap=COLOURS, norm=scale)
    cs = ax.contour(x, np.exp(y), z, levels=lines, colors=INK, alpha=.58, linewidths=.47)
    if label_levels:
        kw = {"manual": manual_labels} if manual_labels is not None else {}
        clabels = ax.clabel(cs, levels=label_levels, inline=True, inline_spacing=3,
                            fontsize=7.0, fmt=label_fmt, colors=INK, **kw)
        for txt in clabels:
            txt.set_alpha(0.90)
    ax.set(yscale="log", xlim=(0.35, 20.65), ylim=(100 if high else 2.1, 10000))
    ax.set_box_aspect(1)
    ax.set_xticks([1, 3, 8, 12.5, 16, 20], ["1", "3", "8", "12.5", "16", "20"])
    if high:
        ax.set_yticks([100, 300, 1000, 3000, 10000], ["100", "300", "1,000", "3,000", "10,000"])
        visible = nodes.loc[nodes.epsilon.gt(100)
                            & ~(nodes.epsilon.eq(3200) & nodes.gap_mm.eq(12.5))]
        for flag, marker, _ in VOLTAGE_MARKS:
            limited = visible.loc[visible.voltage_bound.eq(flag)]
            ax.scatter(limited.gap_mm, limited.epsilon, marker=marker, s=9,
                       facecolor="white", edgecolor=INK, linewidth=.50, zorder=5)
        ax.axvline(TAU_LIMIT_GAP_MM, linestyle="--", color=LIMIT_COLOR, linewidth=0.9, zorder=4)
    else:
        ax.set_yticks([2.1, 9.8, 100, 1000, 10000], ["2.1", "9.8", "100", "1,000", "10,000"])
    ax.scatter([12.5], [3200], marker="*", s=79, facecolor="white", edgecolor=INK,
               linewidth=.65, zorder=6)
    ax.minorticks_off()
    ax.tick_params(length=2.5, pad=2.5, labelsize=8.6)
    ax.set_xlabel("Discharge gap (mm)", labelpad=4)


def draw_figure(destination, baseline, high, *, supplementary=False):
    conversion = Normalize(0, 100)
    conversion_ticks = np.arange(0, 101, 20)
    if supplementary:
        panels = (
            (baseline, "ch4_pct", conversion, (15, 20, 25), (15, 20, 25), "%d",
             "Conventional-model extrapolation", False, [(8.0, 115), (15.0, 3.0), (1.9, 3.3)]),
            (high, "h2_co", Normalize(.25, 1), (.50, .75), (.50, .75), "%.2f",
             r"Outlet H$_2$/CO molar ratio", True, [(5.5, 198), (9.5, 140)]),
        )
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.08))
        fig.subplots_adjust(left=.118, right=.944, bottom=.305, top=.86, wspace=.30)
    else:
        panels = (
            (high, "ch4_pct", conversion, (20, 40, 60, 80, 90), (20, 40, 60, 80), "%d",
             r"CH$_4$ conversion", True, [(5.5, 221), (7.5, 632), (9.5, 821), (15.0, 7295)]),
            (high, "co2_pct", conversion, (20, 40, 60, 80), (20, 40, 60, 80), "%d",
             r"CO$_2$ conversion", True, [(5.5, 143), (7.5, 399), (7.5, 896), (9.5, 3180)]),
        )
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.64))
        fig.subplots_adjust(left=.118, right=.857, bottom=.192, top=.83, wspace=.31)

    for ax, label, (nodes, response, scale, lines, label_levels, label_fmt, title, high_permittivity, manual_labels) in zip(axes, "ab", panels):
        draw_map(ax, nodes, response, scale, lines, label_levels, label_fmt,
                 high=high_permittivity, manual_labels=manual_labels)
        ax.text(-.12, 1.04, label, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=10.5, weight="bold")
        ax.set_title(title, fontsize=9.8, pad=6)
    axes[0].set_ylabel(r"Relative permittivity, $\varepsilon_r$", labelpad=4)
    fig.canvas.draw()

    if supplementary:
        bars = ((conversion, [0, 25, 50, 75, 100], r"CH$_4$ conversion (%)"),
                (panels[1][2], [.25, .50, .75, 1.], "Molar ratio"))
        for ax, (scale, ticks, label) in zip(axes, bars):
            box = ax.get_position()
            slot = fig.add_axes([box.x0+.016, .185, box.width-.032, .022])
            bar = fig.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=COLOURS),
                               cax=slot, ticks=ticks, orientation="horizontal")
            bar.ax.tick_params(length=2.5, pad=2.3, labelsize=8.2)
            bar.set_label(label, fontsize=8.7, labelpad=2)
    else:
        box = axes[1].get_position()
        slot = fig.add_axes([.895, box.y0+.016, .022, box.height-.032])
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=conversion, cmap=COLOURS),
                           cax=slot, ticks=conversion_ticks)
        bar.ax.tick_params(length=2.5, pad=2.3, labelsize=8.5)
        bar.set_label("Conversion (%)", fontsize=9, labelpad=4)

    fig.text(.5, .973 if supplementary else .957, "35 W cycle-integrated power  ·  8.5 kHz  ·  40 sccm",
             ha="center", va="top")
    legend = [Line2D([], [], ls="", marker="*", ms=7.5, mfc="white", mec=INK, mew=.65, label="PZT geometry")]
    legend.extend(Line2D([], [], ls="", marker=marker, ms=4.5, mfc="white",
                         mec=INK, mew=.6, label=label) for _, marker, label in VOLTAGE_MARKS)
    legend.append(Line2D([], [], ls="--", color=LIMIT_COLOR, lw=0.9,
                         label=r"Library $\tau_{\mathrm{res}}$ limit"))
    fig.legend(handles=legend, ncols=4, loc="lower center", bbox_to_anchor=(.49, .014),
               frameon=False, fontsize=8.1, handlelength=1.1, columnspacing=1.25)
    fig.canvas.draw()
    width, height = np.array([ax.get_window_extent().size for ax in axes.flat]).T
    np.testing.assert_allclose(width, height, rtol=0, atol=.1)
    np.testing.assert_allclose(width, width[0], rtol=0, atol=.1)
    name = "FigS4" if supplementary else "Fig3"
    for extension in ("png", "pdf", "svg"):
        fig.savefig(destination / f"{name}.{extension}", dpi=600, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT/"figures/source_data/Fig3a_fixed35_baseline.csv")
    parser.add_argument("--waveform", type=Path, default=ROOT/"figures/source_data/Fig3b_fixed35_waveform.csv")
    parser.add_argument("--output", type=Path, default=ROOT/"figures")
    args = parser.parse_args()
    baseline, high = pd.read_csv(args.baseline), pd.read_csv(args.waveform)
    assert len(baseline) == 315 and len(high) == 120 and high.epsilon.gt(100).sum() == 105
    assert high.status.eq("ok").all() and high.scenario.eq("median").all()
    assert high.terminal_power_w.sub(35).abs().max() < .01
    np.testing.assert_allclose(baseline.integral_power_w, 35)
    assert high.pred_CO.gt(0).all()
    baseline = baseline.assign(ch4_pct=100*baseline.pred_CH4)
    high = high.assign(ch4_pct=100*high.pred_CH4, co2_pct=100*high.pred_CO2,
                       h2_co=high.pred_H2/high.pred_CO)
    plt.rcParams.update({"font.family":"Arial", "font.size":9, "pdf.fonttype":42,
                         "svg.fonttype":"none", "mathtext.fontset":"custom", "mathtext.rm":"Arial",
                         "mathtext.it":"Arial:italic", "mathtext.bf":"Arial:bold",
                         "axes.linewidth":.65, "text.color":INK, "axes.labelcolor":INK,
                         "xtick.color":INK, "ytick.color":INK})
    args.output.mkdir(parents=True, exist_ok=True)
    draw_figure(args.output, baseline, high)
    draw_figure(args.output, baseline, high, supplementary=True)


if __name__ == "__main__":
    main()
