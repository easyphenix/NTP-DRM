"""Reproduce numerical calculations and figures into build/ (v1.0.0)."""

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT/"scripts/figures"


def run(script, *args):
    script = ROOT/"scripts"/script
    print(f"Running {script.relative_to(ROOT)}",flush=True)
    subprocess.run([sys.executable, "-B", str(script), *map(str,args)], cwd=ROOT, check=True)


def checked_screen(output, workers, all_cases):
    destination = output/"screen_35w"
    args = [ROOT, destination, "--workers", workers]
    if not all_cases:
        args.append("--median-only")
    run("mapping/screen_35w.py", *args)
    actual = pd.read_csv(destination/"waveform_sweep.csv")
    reference = pd.read_csv(ROOT/"results/screening_35w/waveform_sweep.csv")
    if not all_cases:
        reference = reference.loc[reference.scenario.eq("median")]
    keys = ["scenario","epsilon","gap_mm"]
    a, b = (x.set_index(keys).sort_index() for x in (actual, reference))
    assert a.index.equals(b.index) and a.status.equals(b.status)
    ok = a.status.eq("ok")
    np.testing.assert_allclose(a.loc[ok,"terminal_power_w"], 35, atol=.01, rtol=0)
    measures = ["applied_vpp_kv","terminal_power_w","effective_voltage_kv","field_width_mm",
                "pred_CH4","pred_CO2","pred_H2","pred_CO"]
    np.testing.assert_allclose(a.loc[ok,measures], b.loc[ok,measures], atol=1e-8, rtol=1e-8)


def verify_energy(output):
    run("12_mass_balance.py", output)
    rows = pd.read_csv(output/"mass_balance_records.csv")
    pzt = rows.loc[rows.record.eq("PZT-TCD")].iloc[0]
    assert round(pzt.SEI_sg_kWh_Nm3,1) == 9.5
    assert round(pzt.R_sg_sccm,2) == 50.87
    assert round(rows.loc[rows.material.ne("PZT"),"SEI_sg_kWh_Nm3"].median(),1) == 98.2


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT/"build")
    cli.add_argument("--figures-only", action="store_true", help="Draw the figures from the supplied evidence.")
    cli.add_argument("--screen", choices=("median","all"), help="Also solve the electrical screening grid from scratch.")
    cli.add_argument("--workers", type=int, default=4, help="Parallel workers for the electrical screening.")
    cli.add_argument("--with-kinetics", action="store_true", help="Recompute the 29 W electron kinetics with the external Morgan data.")
    args = cli.parse_args()
    out = args.output.resolve()
    if out == ROOT or out in ROOT.parents:
        cli.error("Use a separate output directory.")
    if out.is_relative_to(ROOT) and out.relative_to(ROOT).parts[0] != "build":
        cli.error("Use build/ or an output path outside the repository.")
    if not args.figures_only:
        run("mapping/recalculate.py",out/"calculations")
        verify_energy(out/"energy")
    if args.screen:
        checked_screen(out,args.workers,args.screen=="all")
    if args.with_kinetics:
        kinetics = out/"kinetics"
        run("mapping/pzt_matched_power.py",kinetics,"--with-kinetics")
        for filename in ("Fig5_fixed29_profiles.csv","Fig5_fixed29_kinetics.csv"):
            result = pd.read_csv(kinetics/filename)
            expected = pd.read_csv(ROOT/"figures/source_data"/filename)
            pd.testing.assert_frame_equal(result,expected,check_exact=False,atol=1e-8,rtol=1e-8)
    plots = out/"figures"
    run("figures/plot_fig1.py",plots)
    run("figures/plot_fig2.py","--output",plots)
    run("figures/plot_fig3.py","--output",plots)
    run("figures/plot_fig4.py","--output",plots)
    run("figures/plot_fig5.py","--output",plots)
    run("figures/plot_fig6.py",plots)
    run("figures/plot_figs1.py",plots)
    run("figures/draw_toc.py","--output",out/"toc")
    print(f"v1.0.0 outputs written to {out}",flush=True)


if __name__ == "__main__":
    main()
