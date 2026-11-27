"""Screen the high-permittivity region with waveform parameters from conventional dielectrics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq


POWER = 35.0
FREQ = 8500.0
FLOW = 40.0
RADIUS = 4.0
WALL = 3.5
LENGTH = 100.0
MAX_VPP = 40.0  # CTP-2000K 20 kV peak drive limit.
TOL_W = 0.01
CHEM_OUTPUTS = ("CH4", "CO2", "H2", "CO")


def load_project(project):
    source = project / "src"
    sys.path.insert(0, str(source))
    from ntp_drm_v2 import electrical, priors
    return electrical, priors


def reference_threshold(gap, radius, planar_voltage):
    """Transfer the archived planar Paschen field scale to a charge-free coaxial gap."""
    return planar_voltage * radius * np.log1p(gap / radius) / gap


def conventional_inputs(project, electrical, priors):
    source = project / "data/processed/master_electrical_168.csv"
    data = pd.read_csv(source)
    assert len(data) == 168 and set(data.material) == {"Quartz", "PTFE", "Alumina"}
    d = data.gap_mm.to_numpy()
    r = 6.0 - d
    reference = reference_threshold(d, r, data.theo_Vb_V.to_numpy())
    parameters = pd.DataFrame({
        "record_id": data.record_id,
        "material": data.material,
        "gap_mm": d,
        "breakdown_ratio": data.inv_Vb_V.to_numpy() / reference,
        "extinction_ratio": data.inv_Vs_V / data.inv_Vb_V,
        "current_ratio": data.inv_kp_abs / electrical.kp_prior(data.inv_Cd_pF),
    })
    valid = (
        np.isfinite(parameters.iloc[:, 3:]).all(axis=1)
        & parameters.breakdown_ratio.gt(0)
        & parameters.extinction_ratio.gt(0)
        & parameters.extinction_ratio.lt(1)
        & parameters.current_ratio.gt(0)
    )
    selected = parameters.loc[valid]
    quantiles = selected.iloc[:, 3:].quantile([.1, .5, .9])
    paschen = priors.fit_constants(data)
    return selected, quantiles, paschen


def solve_node(task, dt_s=1e-8):
    scenario, e, d, vb, vs, kp, cd_pf, cg_pf = task
    row = {
        "scenario": scenario, "epsilon": e, "gap_mm": d, "breakdown_v": vb,
        "extinction_v": vs, "current_rise_a_s": kp, "cd_pf": cd_pf, "cg_pf": cg_pf,
        "time_step_ns": dt_s * 1e9,
    }
    cd, cg = cd_pf * 1e-12, cg_pf * 1e-12
    ignition = 2.0 * vb * (cd + cg) / cd / 1000
    row["minimum_ignition_vpp_kv"] = ignition
    if ignition >= MAX_VPP:
        return row | {"status": "outside_nominal_drive"}

    cache = {}

    def evaluate(vpp):
        if vpp not in cache:
            try:
                _, trace = ELECTRICAL.simulate_cycle((vpp * 500, FREQ, cd, cg, vb, vs, kp), dt_s=dt_s)
                values = ELECTRICAL.cycle_metrics(trace, cd, cg)
                power = values["terminal_power_w"]
                if not np.isfinite(power):
                    raise ValueError("nonfinite power")
                values["pulse_count_per_half_cycle"] = ELECTRICAL.half_cycle_pulse_count(trace)
                cache[vpp] = values
            except (ValueError, RuntimeError, FloatingPointError, OverflowError):
                cache[vpp] = None
        return cache[vpp]

    def objective(vpp):
        value = evaluate(vpp)
        if value is None:
            raise ValueError("waveform solver failed within root interval")
        return value["terminal_power_w"] - POWER

    points = np.unique(np.minimum(
        ignition * np.array([.9999, 1.0001, 1.009, 1.024, 1.05, 1.11, 1.23, 1.42, 1.72, 2.1, 2.65, 3.45, 4.5, 6.5, 10.0, 50.0]),
        MAX_VPP,
    ))
    if points[-1] < MAX_VPP:
        points = np.append(points,MAX_VPP)
    previous = None
    accepted = None
    discontinuity = False
    for point in points:
        current = evaluate(float(point))
        if current is None:
            previous = None
            continue
        this = current["terminal_power_w"] - POWER
        if abs(this) <= TOL_W:
            accepted = float(point), current
            break
        if previous is not None and previous[1] * this < 0.:
            try:
                root = float(brentq(objective, previous[0], point, xtol=1e-8))
                value = evaluate(root)
                if abs(value["terminal_power_w"] - POWER) <= TOL_W:
                    accepted = root,value
                    break
                discontinuity = True
            except ValueError:
                discontinuity = True
        previous = float(point), this
    available = [p["terminal_power_w"] for p in cache.values() if p is not None]
    row["maximum_evaluated_power_w"] = max(available, default=np.nan)
    row["valid_voltage_evaluations"] = len(available)
    if accepted is None:
        code = "crossing_unresolved" if discontinuity else "no_bracket_in_drive_range"
        if not available:
            code = "waveform_solver_failed"
        return row | {"status": code}
    voltage, values = accepted
    return row | {"status": "ok", "applied_vpp_kv": voltage} | values


def solve_with_refinement(task, first=None):
    result = solve_node(task) if first is None else first
    if result["status"] == "crossing_unresolved":
        steps = (2.5e-9, 0.625e-9) if task[0] == "median" else (2.5e-9,)
        for step in steps:
            refined = solve_node(task, step)
            if refined["status"] == "ok":
                return refined
            if refined["status"] == "crossing_unresolved":
                result = refined
    return result


def refine_saved(trial):
    task, prior = trial
    return solve_with_refinement(task, prior)


def compute(project, destination, workers, pilot, resume=None, median_only=False):
    global ELECTRICAL
    ELECTRICAL, priors = load_project(project)
    conventional, quantiles, params = conventional_inputs(project,ELECTRICAL,priors)
    values = quantiles.to_numpy()
    central = [("median", *values[1])]
    corners = [
        ("".join("L" if i == 0 else "H" for i in combination),
         *(values[i, j] for j, i in enumerate(combination)))
        for combination in product((0, 2), repeat=3)
    ]
    profiles = pd.DataFrame(central if median_only else central + corners, columns=[
        "scenario", "breakdown_ratio", "extinction_ratio", "current_ratio"])
    grid_file = project / "figures/source_data/Fig3a_fixed35_baseline.csv"
    grid = pd.read_csv(grid_file, usecols=["epsilon", "gap_mm"]).query("epsilon >= 100").sort_values(["epsilon","gap_mm"])
    assert len(grid) == 120 and grid.epsilon.gt(100).sum() == 105
    if pilot:
        grid = grid.query("epsilon in [500,3200,10000] and gap_mm in [1,12.5,20]")
        profiles = profiles.query("scenario in ['median','LLL','HHH']")
    tasks = []
    for q in profiles.itertuples(index=False):
        for s in grid.itertuples(index=False):
            cd, cg = ELECTRICAL.coaxial_capacitances_pf(RADIUS, s.gap_mm, WALL, LENGTH, s.epsilon)
            planar = priors._paschen(s.gap_mm, params["paschen_a"], params["paschen_b"])
            vb = reference_threshold(s.gap_mm,RADIUS,planar) * q.breakdown_ratio
            vs = vb * q.extinction_ratio
            kp = ELECTRICAL.kp_prior(cd) * q.current_ratio
            tasks.append((q.scenario,s.epsilon,s.gap_mm,vb,vs,kp,cd,cg))

    # Forked workers reuse the unchanged event solver and run independent nodes.
    rows = []
    if resume is not None:
        previous = pd.read_csv(resume).set_index(["scenario","epsilon","gap_mm"],drop=False)
        electrical_keys = ["breakdown_v","extinction_v","current_rise_a_s","cd_pf","cg_pf"]
        output_keys = ["effective_voltage_kv","field_width_mm","raw_effective_voltage_kv","voltage_bound",
                       *[f"pred_{s}" for s in CHEM_OUTPUTS]]
        previous = previous.drop(columns=output_keys, errors="ignore")
        trials=[]
        for task in tasks:
            record=previous.loc[task[:3]].to_dict()
            np.testing.assert_allclose([record[k] for k in electrical_keys],task[3:])
            record.setdefault("time_step_ns",10.0)
            if record["status"] == "crossing_unresolved":
                trials.append((task,record))
            else:
                rows.append(record)
        jobs, function = trials, refine_saved
    else:
        jobs, function = tasks, solve_with_refinement
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(function,jobs,chunksize=2),1):
            rows.append(result)
            if i % 40 == 0 or i == len(jobs):
                print(f"Electrical calculations {i}/{len(jobs)}", flush=True)
    assert len(rows)==len(tasks)
    results = pd.DataFrame(rows).sort_values(["scenario","epsilon","gap_mm"]).reset_index(drop=True)
    ok = results.status.eq("ok")
    results["power_w"] = POWER
    results["flow_sccm"] = FLOW
    results["residence_time_s"] = np.pi*((RADIUS+results.gap_mm)**2-RADIUS**2)*LENGTH*.06/FLOW
    if ok.any():
        assert (results.loc[ok,"terminal_power_w"]-POWER).abs().max() <= TOL_W
        assert results.loc[ok,"duty_fraction"].between(0,1,inclusive="right").all()
        from waveform_interface import VOLTAGE_RANGE_KV, predict_interface
        from fixed_power_screening_core import predictors
        sim, forest, coef, _ = predictors()
        full=coef.loc[coef.protocol.eq("full")]
        valid=results.loc[ok]
        x,raw,blend,baseline,calibrated,prediction = predict_interface(
            sim,forest,full,valid,radius_mm=RADIUS,
            cd_pf=valid.cd_pf.to_numpy(),cg_pf=valid.cg_pf.to_numpy())
        results["effective_voltage_kv"] = np.nan
        results["field_width_mm"] = np.nan
        results["raw_effective_voltage_kv"] = np.nan
        results["voltage_bound"] = "unsolved"
        results.loc[ok,"effective_voltage_kv"] = x[:,0]
        results.loc[ok,"field_width_mm"] = x[:,5]
        results.loc[ok,"raw_effective_voltage_kv"] = raw
        results.loc[ok,"voltage_bound"] = np.select(
            [raw < VOLTAGE_RANGE_KV[0],raw > VOLTAGE_RANGE_KV[1]],["floor","ceiling"],default="interior")
        for i, species in enumerate(CHEM_OUTPUTS):
            assert np.isfinite(prediction[:,i]).all() and (prediction[:,i]>=0).all() and (prediction[:,i]<=1).all()
            results.loc[ok,f"pred_{species}"] = prediction[:,i]

    destination.mkdir(parents=True,exist_ok=True)
    results.to_csv(destination/"waveform_sweep.csv",index=False)
    profiles.to_csv(destination/"electrical_prior_cases.csv",index=False)
    summary = {
        "calibration": {"ordinary_ordered_records": len(conventional),
                        "counts_by_material": conventional.material.value_counts().to_dict(),
                        "q10_median_q90": quantiles.to_dict(),
                        "reference": "archived planar Paschen field scaled by coaxial gap length",
                        "current_rise_scale": "legacy capacitance scaling times ordinary-dielectric correction"},
        "fixed_inputs": {"power_w": POWER, "frequency_hz": FREQ, "flow_sccm": FLOW, "radius_mm": RADIUS,
                         "wall_mm": WALL, "length_mm": LENGTH, "nominal_max_vpp_kv": MAX_VPP},
        "status": {f"{a}/{b}": int(c) for (a,b),c in results.groupby(["scenario","status"]).size().items()},
    }
    (destination/"sweep_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(results.groupby(["scenario","status"]).size().to_string())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--workers",type=int,default=10)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--median-only",action="store_true", help="Run the central screening grid.")
    cli.add_argument("--resume", type=Path, help="Refine unresolved crossings from a matching 10 ns sweep.")
    args=cli.parse_args()
    compute(args.project.resolve(),args.output,args.workers,args.pilot,args.resume,args.median_only)
