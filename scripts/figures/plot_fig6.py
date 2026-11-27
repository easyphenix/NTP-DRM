"""Plot the archived PZT voltage comparison and the separate quartz control."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from figure_style import INK, figure_style, save

V2 = Path(__file__).resolve().parents[2]
SENSITIVITY = V2/"figures/archive_data/FigS13_sensitivity.csv"
FLUX = V2/"results/reaction_pathways"
CASES = (("pzt_low", 1.278, "width_replay"), ("pzt_high", 2.296, "voltage_replay"))
CH4 = "CH4 + E => CH3 + E + H"
CO2 = "CO2 + E => CO + E + O"
RECOMBINATION = "CH3 + H (+M) <=> CH4 (+M)"
ABSTRACTION = "CH4 + OH <=> CH3 + H2O"
PRODUCTION = ("CH4 + E => CH2 + E + H2", "CH2O + H <=> H2 + HCO", "C2H5 + H <=> C2H4 + H2")
COLORS = ("#748da5", "#a96652")
RESPONSES = ("H2_mole_fraction", "CO_mole_fraction")


def load_data():
    sensitivity = pd.read_csv(SENSITIVITY)
    assert len(sensitivity) == 24 and not sensitivity.duplicated(["response", "case", "reaction"]).any()
    quartz = sensitivity.loc[sensitivity.case.eq("quartz")].copy()
    pzt = sensitivity.loc[sensitivity.case.ne("quartz")].copy()
    pzt["effective_voltage_kv"] = pzt.case.map({case: voltage for case, voltage, _ in CASES})
    rows = []
    for case, voltage, filename in CASES:
        with np.load(FLUX/f"{filename}.flux.npz", allow_pickle=False) as source:
            h2 = list(source["targets"]).index("H2")
            net = source["flux"][:, h2, :].sum(axis=0)
            summed = pd.Series(net, index=source["reaction_names"]).groupby(level=0).sum()
        positive = float(summed.loc[summed > 0.].sum())
        for reaction, contribution in summed.items():
            if contribution > 0.:
                rows.append((case, voltage, reaction, contribution, positive, 100.*contribution/positive))
    sources = pd.DataFrame(rows, columns=["case", "effective_voltage_kv", "reaction",
        "integrated_mass_fraction_change", "sum_positive_integrated_contributions", "positive_contribution_share_pct"])
    subset = pzt.set_index(["response", "case", "reaction"]).partial_log_sensitivity.sort_index()
    assert subset.loc[(RESPONSES[0],"pzt_low")].idxmax() == CO2
    assert subset.loc[(RESPONSES[0],"pzt_high")].idxmax() == CH4
    assert all(subset.loc[(RESPONSES[1],case)].idxmax() == CO2 for case, _, _ in CASES)
    assert sources.loc[sources.case.eq("pzt_high")].nlargest(1,"integrated_mass_fraction_change").reaction.iat[0] == PRODUCTION[0]
    return pzt, sources, quartz


def style_ax(ax, label, title, *, horizontal=False):
    ax.set_box_aspect(1)
    ax.set_title(title, fontsize=10, pad=8)
    ax.text(-.15, 1.05, label, transform=ax.transAxes, va="bottom", weight="bold", fontsize=11)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="x" if horizontal else "y", color="#dee4e3", linewidth=.55)
    ax.tick_params(length=2.5, pad=2.5, labelsize=9)


def figure7(pzt, sources, destination):
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 3.16))
    fig.subplots_adjust(left=.11, right=.969, bottom=.235, top=.805, wspace=.49)
    fig.text(.535, .968, r"Standalone PZT kinetic state  ·  28.7 W  ·  12.5 mm gap  ·  $\sigma$ = 0.60 mm",
             ha="center", va="top", fontsize=8.8, color="#4d5c5c")
    titles = (r"H$_2$ sensitivity", "CO sensitivity", r"H$_2$ formation")
    table = pzt.pivot(index="case", columns=["response","reaction"], values="partial_log_sensitivity")
    flux = sources.pivot(index="case", columns="reaction", values="positive_contribution_share_pct")
    for i, (ax, title) in enumerate(zip(axes,titles,strict=True)):
        style_ax(ax, "abc"[i], title)
        if i < 2:
            entries = (CO2, CH4)
            labels = (r"CO$_2$ dissoc.", r"CH$_4$ dissoc.")
            limit, ticks = .92, [0., .2, .4, .6, .8]
            fmt = "{:.2f}"
            offset = .018
        else:
            entries = PRODUCTION
            labels = ("CH$_4$\n+ e$^{-}$", "CH$_2$O\n+ H", "C$_2$H$_5$\n+ H")
            limit, ticks = 17.5, [0, 4, 8, 12, 16]
            fmt = "{:.1f}%"
            offset = .35
        x = np.arange(len(entries))
        for (case, voltage, _), color, shift in zip(CASES, COLORS, (-.17,.17), strict=True):
            values = ([table.loc[case,(RESPONSES[i],r)] for r in entries] if i < 2
                      else [flux.loc[case, r] for r in entries])
            bars = ax.bar(x+shift, values, .30, color=color, label=f"{voltage:.3f} kV", linewidth=0.)
            for rect, val in zip(bars, values, strict=True):
                ax.text(rect.get_x() + rect.get_width()/2, val + offset, fmt.format(val),
                        ha="center", va="bottom", fontsize=6.9 if i == 2 else 7.2, color=INK)
        ax.set(xticks=x, xticklabels=labels, ylim=(0.,limit), yticks=ticks, xlim=(-.52,len(entries)-.48))
        if i == 2:
            plt.setp(ax.get_xticklabels(), linespacing=1.6)
    axes[0].set_ylabel("Local log sensitivity", fontsize=9.2)
    axes[2].set_ylabel(r"H$_2$ production share (%)", fontsize=9.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="lower center", bbox_to_anchor=(.51,.025), frameon=False,
               title="Effective voltage", title_fontsize=9, fontsize=9, handlelength=1.)
    save(fig, axes, "Fig6", destination)


def quartz_figure(quartz, destination):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.83))
    fig.subplots_adjust(left=.28, right=.975, bottom=.24, top=.855, wspace=.24)
    labels = (r"CH$_4$ electron-impact dissociation", r"CO$_2$ electron-impact dissociation",
              r"CH$_3$ + H recombination", r"CH$_4$ + OH abstraction")
    reactions = (CH4, CO2, RECOMBINATION, ABSTRACTION)
    table = quartz.pivot(index="reaction", columns="response", values="partial_log_sensitivity")
    y = np.arange(len(reactions))
    for i, (ax, response, title) in enumerate(zip(axes, RESPONSES, (r"H$_2$ sensitivity","CO sensitivity"), strict=True)):
        style_ax(ax, "ab"[i], title, horizontal=True)
        vals = table.loc[list(reactions), response].to_numpy()
        ax.barh(y, vals, .5, color=COLORS[0], linewidth=0.)
        for row_y, val in zip(y, vals, strict=True):
            if val >= 0:
                ax.text(val + .018, row_y, f"{val:.2f}", va="center", ha="left", fontsize=7.2, color=INK)
            else:
                ax.text(val - .018, row_y, f"{val:.2f}", va="center", ha="right", fontsize=7.2, color=INK)
        ax.axvline(0., color="#687577", linewidth=.65, zorder=0)
        ax.set(xlim=(-.34, .75), xticks=[-.2, 0., .2, .4, .6], yticks=y)
        ax.invert_yaxis()
        if i == 0:
            ax.set_yticklabels(labels, fontsize=8.2)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Local log sensitivity", fontsize=9.2)
    save(fig, axes, "FigS9", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    pzt, sources, quartz = load_data()
    figure_style()
    figure7(pzt, sources, args.destination)
    quartz_figure(quartz, args.destination)
    pzt.to_csv(args.destination/"Fig6_sensitivity.csv", index=False)
    sources.to_csv(args.destination/"Fig6_H2_contributions.csv", index=False)
    quartz.to_csv(args.destination/"FigS9_quartz_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
