"""Render Fig. 4 from raw charge-voltage waveforms and fitted circuit parameters."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
from ntp_drm_v2 import electrical
from figure_replay_helpers import drive, simulate

INK = "#252b2c"
SLATE_DARK = "#4a6573"
SLATE_MID = "#637d8c"
SLATE_LIGHT = "#8ea3ae"
TERRACOTTA = "#a96652"
TEAL_MUTE = "#4e7a70"


def recorded_cycle(name):
    table = pd.read_csv(ROOT/"data/raw_1022/waveforms"/name)
    dt = float(table.Increment.iloc[0])
    rows = table.iloc[1:1001]
    data = pd.DataFrame({"time_s":np.arange(len(rows))*dt,
                         "voltage_kv":rows.CH1.astype(float).to_numpy(),
                         "charge_nc":rows.CH2.astype(float).to_numpy()*470,
                         "record":name})
    return data.loc[data.time_s.lt(1/8500)].reset_index(drop=True)


def loop_tables():
    measured = pd.concat([recorded_cycle(name) for name in
                          ("18.csv", "18-1.csv", "18-2.csv", "PZT.csv")], ignore_index=True)
    rows = pd.read_csv(ROOT/"data/processed/master_electrical_168.csv")
    row = rows.loc[rows.record_id.eq("R018")].iloc[0]
    vb, vs = electrical.order_thresholds(row.inv_Vb_V, row.inv_Vs_V)
    params = [row.vpp_kv*500, row.freq_khz*1000, row.inv_Cd_pF*1e-12,
              row.inv_Cg_pF*1e-12, vb, vs, row.inv_kp_abs]
    _, wave = electrical.simulate_cycle(params)
    quartz = pd.DataFrame({"time_s":wave["time_s"]-wave["time_s"][0],
                           "voltage_kv":wave["applied_voltage_v"]/1000,
                           "charge_nc":wave["cell_charge_c"]*1e9,
                           "conduction_current_a":wave["conduction_current_a"]})
    adapter = json.loads((ROOT/"data/figure_replay/pzt_frozen_adapter.json").read_text())
    time = recorded_cycle("PZT.csv").time_s.to_numpy()
    coefficients = np.asarray(adapter["drive_coefficients"])
    charge, gap_voltage, conduction, _ = simulate(np.asarray(adapter["parameters_SI"]), coefficients, time)
    pzt = pd.DataFrame({"time_s":time, "voltage_kv":drive(time, coefficients)/1000,
                        "charge_nc":(charge+adapter["offset_C"])*1e9, "gap_voltage_v":gap_voltage,
                        "conduction_current_a":conduction})
    source = ROOT/"results/figure_evidence"
    for table, name in ((measured,"measured_loops"),(quartz,"quartz_reconstruction"),(pzt,"pzt_reconstruction")):
        reference = pd.read_csv(source/f"Fig4_{name}.csv")
        columns = table.select_dtypes(include="number").columns
        np.testing.assert_allclose(table[columns],reference[columns],rtol=1e-9,atol=1e-9)
    return measured, quartz, pzt


def style_panel(ax, letter, title):
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dee4e3", linewidth=.55)
    ax.tick_params(length=2.7, pad=3, labelsize=8.6)
    ax.text(-.15, 1.05, letter, transform=ax.transAxes, fontsize=10.8,
            fontweight="bold", va="bottom", color=INK)
    ax.set_title(title, fontsize=9.6, pad=7, color=INK)


def draw(measured, q, p, output):
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.2), facecolor="white")
    fig.subplots_adjust(left=.11, right=.968, bottom=.105, top=.925, wspace=.29, hspace=.38)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # Panel a: Quartz Q-V loop
    style_panel(ax_a, "a", "Quartz — charge–voltage loop")
    for name, col, ls in (("18.csv", SLATE_DARK, "-"),
                          ("18-1.csv", SLATE_MID, "--"),
                          ("18-2.csv", SLATE_LIGHT, ":")):
        z = measured[measured.record == name]
        ax_a.plot(z.voltage_kv, z.charge_nc, c=col, ls=ls, lw=.95,
                  label=name.removesuffix(".csv"), zorder=2)
    ax_a.plot(q.voltage_kv, q.charge_nc, c=TERRACOTTA, lw=1.6,
              label="Reconstruction (R018)", zorder=4)
    ax_a.set(xlabel="Voltage (kV)", ylabel="Charge (nC)",
             xlim=(-13, 13), ylim=(-600, 600),
             xticks=[-10, 0, 10], yticks=[-400, 0, 400])
    ax_a.legend(loc="lower right", frameon=False, fontsize=7.2,
                handlelength=1.4, handletextpad=.4, labelspacing=.22)

    # Panel b: PZT Q-V loop
    style_panel(ax_b, "b", "PZT — charge–voltage loop")
    z = measured[measured.record == "PZT.csv"]
    ax_b.plot(z.voltage_kv, z.charge_nc, c=SLATE_MID, lw=1.35,
              label="Recorded waveform", zorder=2)
    ax_b.plot(p.voltage_kv, p.charge_nc, c=TERRACOTTA, ls="--", lw=1.6,
              label="Same-record fit", zorder=4)
    ax_b.set(xlabel="Voltage (kV)", ylabel="Charge (nC)",
             xlim=(-3.2, 3.2), ylim=(-600, 600),
             xticks=[-3, 0, 3], yticks=[-400, 0, 400])
    ax_b.text(.04, .95, "29.05 W, 8.5 kHz", transform=ax_b.transAxes,
              ha="left", va="top", fontsize=7.8, color="#4d5c5c")
    ax_b.legend(loc="center", frameon=False, fontsize=7.4,
                handlelength=1.4, handletextpad=.45, labelspacing=.30)

    # Panel c: Quartz reconstructed conduction current
    style_panel(ax_c, "c", "Quartz — reconstructed conduction current")
    t_q = q.time_s.to_numpy()
    phase_q = (t_q - t_q[0]) / (t_q[-1] - t_q[0])
    i_q_ma = q.conduction_current_a.to_numpy() * 1e3
    duty_q = float(np.mean(np.abs(q.conduction_current_a.to_numpy()) > 1e-6))
    ax_c.axhline(0, color="#9aa6a8", lw=.6, zorder=1)
    ax_c.fill_between(phase_q, 0, i_q_ma, where=np.abs(i_q_ma) > 1e-3,
                      color=TEAL_MUTE, alpha=.18, lw=0, zorder=2)
    ax_c.plot(phase_q, i_q_ma, color=SLATE_DARK, lw=1.05, zorder=3)
    ax_c.set(xlabel=r"Normalised cycle phase ($t / T$)",
             ylabel="Conduction current (mA)",
             xlim=(0, 1), ylim=(-115, 134),
             xticks=[0, 0.25, 0.5, 0.75, 1.0],
             yticks=[-100, -50, 0, 50, 100])
    ax_c.text(.96, .95, f"Duty factor $D = {duty_q:.2f}$",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=7.8,
              color=INK, bbox=dict(boxstyle="round,pad=0.28", fc="#eef3f2", ec="#b9c7c4", lw=.6))

    # Panel d: PZT reconstructed conduction current
    style_panel(ax_d, "d", "PZT — reconstructed conduction current")
    t_p = p.time_s.to_numpy()
    phase_p = (t_p - t_p[0]) / (t_p[-1] - t_p[0])
    i_p_ma = p.conduction_current_a.to_numpy() * 1e3
    duty_p = float(np.mean(np.abs(p.conduction_current_a.to_numpy()) > 1e-6))
    ax_d.axhline(0, color="#9aa6a8", lw=.6, zorder=1)
    ax_d.fill_between(phase_p, 0, i_p_ma, where=np.abs(i_p_ma) > 1e-3,
                      color=TERRACOTTA, alpha=.18, lw=0, zorder=2)
    ax_d.plot(phase_p, i_p_ma, color=TERRACOTTA, lw=1.35, zorder=3)
    ax_d.set(xlabel=r"Normalised cycle phase ($t / T$)",
             ylabel="Conduction current (mA)",
             xlim=(0, 1), ylim=(-45, 45),
             xticks=[0, 0.25, 0.5, 0.75, 1.0],
             yticks=[-40, -20, 0, 20, 40])
    ax_d.text(.96, .94, f"Duty factor $D = {duty_p:.2f}$",
              transform=ax_d.transAxes, ha="right", va="top", fontsize=7.8,
              color=INK, bbox=dict(boxstyle="round,pad=0.28", fc="#f6ece8", ec="#d4b5aa", lw=.6))

    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output/f"Fig4.{suffix}", dpi=600, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 9.6, "xtick.labelsize": 8.6, "ytick.labelsize": 8.6,
        "legend.frameon": False, "axes.linewidth": .68,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
    })
    args.output.mkdir(parents=True, exist_ok=True)
    measured, quartz, pzt = loop_tables()
    for table, name in ((measured,"measured_loops"),(quartz,"quartz_reconstruction"),(pzt,"pzt_reconstruction")):
        table.to_csv(args.output/f"Fig4_{name}.csv",index=False)
    draw(measured, quartz, pzt, args.output)


if __name__ == "__main__":
    main()
