"""Draw the two 29 W field and electron-energy panels of Fig. 5 (v1.0.0)."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INK = "#252b2c"
CASES = (("Quartz baseline", "#748da5"), ("PZT waveform constraints", "#a96652"))


def style_inset(inset, ylim, yticks):
    inset.set_xlim(0, 2.5)
    inset.set_ylim(*ylim)
    inset.set_xticks([0, 1, 2])
    inset.set_yticks(yticks)
    inset.tick_params(length=2.0, pad=1.8, labelsize=7.2)
    inset.spines[["right", "top"]].set_visible(False)
    inset.set_facecolor("#fbfcfc")
    inset.patch.set_alpha(0.94)
    inset.grid(axis="y", color="#e4e9e8", linewidth=.45)
    inset.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"figures")
    args = parser.parse_args()
    profiles = pd.read_csv(ROOT/"figures/source_data/Fig5_fixed29_profiles.csv")
    diagnostics = pd.read_csv(ROOT/"figures/source_data/Fig5_fixed29_kinetics.csv").set_index("case")
    assert set(profiles.case) == set(diagnostics.index) == {case for case, _ in CASES}

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .65,
    })
    fig, (field_ax, energy_ax) = plt.subplots(1, 2, figsize=(6.8, 3.62))
    fig.subplots_adjust(left=.12, right=.95, bottom=.225, top=.89, wspace=.31)
    for ax, label in zip((field_ax, energy_ax), "ab", strict=True):
        ax.set_box_aspect(1)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dee4e3", linewidth=.52)
        ax.tick_params(length=2.5, pad=2.5, labelsize=9.5)
        ax.text(-.16, 1.04, label, transform=ax.transAxes, va="bottom", weight="bold", fontsize=11)
        ax.set(xlim=(0, 12.5), xlabel="Gap coordinate (mm)")
        ax.xaxis.labelpad = 6
        ax.set_xticks([0, 4, 8, 12.5], ["0", "4", "8", "12.5"])
        ax.text(0.03, -0.09, "Inner HV", transform=ax.transAxes, ha="left", va="top",
                fontsize=7.2, color="#5a6868")
        ax.text(0.97, -0.09, "Barrier", transform=ax.transAxes, ha="right", va="top",
                fontsize=7.2, color="#5a6868")

    field_inset = field_ax.inset_axes([0.34, 0.43, 0.57, 0.49])
    energy_inset = energy_ax.inset_axes([0.34, 0.43, 0.57, 0.49])
    style_inset(field_inset, (0, 2.55), [0, 1, 2])
    style_inset(energy_inset, (0, 4.35), [0, 2, 4])

    for case, color in CASES:
        data = profiles.loc[profiles.case.eq(case)].sort_values("distance_mm")
        bounds = diagnostics.loc[case]
        position = data.distance_mm.to_numpy()
        field = data.field_v_m.to_numpy()/1e6
        energy = data.mean_electron_energy_ev.to_numpy()
        np.testing.assert_allclose(field.max(), bounds.peak_field_kv_m/1000)

        field_ax.plot(position, field, color=color, lw=1.35, label=case)
        mask_hm = (position >= bounds.halfmax_start_mm) & (position <= bounds.halfmax_stop_mm)
        field_ax.fill_between(position, 0, field, where=mask_hm, color=color, alpha=.17, linewidth=0)
        energy_ax.plot(position, energy, color=color, lw=1.35)

        zoom = position <= 2.55
        field_inset.plot(position[zoom], field[zoom], color=color, lw=1.2)
        field_inset.fill_between(position[zoom], 0, field[zoom], where=mask_hm[zoom],
                                 color=color, alpha=.18, linewidth=0)
        energy_inset.plot(position[zoom], energy[zoom], color=color, lw=1.2)

    # Concise inset annotations
    field_inset.text(0.97, 0.94,
                     "PZT: 2.22 MV m$^{-1}$\n$L_{1/2}$ = 0.79 mm",
                     transform=field_inset.transAxes, ha="right", va="top",
                     fontsize=6.5, color="#8f4d3b", linespacing=1.15)
    field_inset.text(0.98, 0.25,
                     "Quartz: 0.224 MV m$^{-1}$\n$L_{1/2}$ = 2.20 mm",
                     transform=field_inset.transAxes, ha="right", va="bottom",
                     fontsize=6.1, color="#4f6982", linespacing=1.15)
    field_inset.set_title("0–2.5 mm zoom", fontsize=7.0, pad=2, color="#4d5c5c")

    energy_inset.text(0.95, 0.88, "3.84 eV", transform=energy_inset.transAxes,
                      ha="right", va="top", fontsize=6.8, fontweight="bold", color="#8f4d3b")
    energy_inset.text(0.95, 0.14, "0.17 eV", transform=energy_inset.transAxes,
                      ha="right", va="bottom", fontsize=6.8, fontweight="bold", color="#4f6982")
    energy_inset.set_title("0–2.5 mm zoom", fontsize=7.0, pad=2, color="#4d5c5c")

    field_ax.set_ylabel(r"Electric field (MV m$^{-1}$)")
    energy_ax.set_ylabel("Mean electron energy (eV)")
    field_ax.set_ylim(0, 2.45)
    energy_ax.set_ylim(0, 4.15)
    field_ax.yaxis.set_major_locator(MultipleLocator(.5))
    energy_ax.yaxis.set_major_locator(MultipleLocator(1))
    handles, labels = field_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(.52, .018),
               frameon=False, fontsize=9.5, handlelength=1.7)
    fig.canvas.draw()
    sizes = np.array([ax.get_window_extent().size for ax in (field_ax, energy_ax)])
    np.testing.assert_allclose(sizes, sizes[0, 0], rtol=0, atol=.1)

    args.output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(args.output/f"Fig5.{extension}", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
