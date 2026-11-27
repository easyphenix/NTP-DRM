"""PZT residual sensitivity and matched-power field comparison (v1.0.0)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import constants
from scipy.optimize import brentq, minimize_scalar

from fixed_power_screening_core import (
    DATA, PARAMETERS, SPECIES, apply_composition_correction, features, inverse, predictors,
)
from continued_width import continued_width
from historic_capacitance import historical_prior_nodes
from event_waveform import waveform, ROOT, electrical
from fit_unified_chemical_residual import decode_composition, encode_composition
from waveform_interface import predict_interface


POWER = 29.
FREQ = 8.5
FLOW = 40.
RADIUS = 4.
GAP = 12.5
LENGTH = 100.
RESIDENCE = np.pi*((RADIUS+GAP)**2-RADIUS**2)*LENGTH*.06/FLOW


def model_states(library, surrogate, coeff, circuit):
    quartz = pd.DataFrame([dict(epsilon=3.8, gap_mm=GAP, freq_khz=FREQ, flow_sccm=FLOW,
                               integral_power_w=POWER)])
    master = pd.read_csv(DATA/"master_electrical_168.csv")
    fitted = circuit.loc[circuit.protocol.eq("full") & circuit.empirical.isna()].iloc[0]
    cd, cg = historical_prior_nodes(quartz, master)
    terminal_quartz, q = inverse(features(quartz), "capacitance_fit",
                                 fitted[list(PARAMETERS)].to_numpy(float), capacitances_pf=(cd, cg))
    effective_q = np.clip(float(coeff.k_voltage.iloc[0])*q["weighted_vg_kv"], .4, 2.)
    width_q = continued_width(library, quartz.gap_mm.to_numpy(), effective_q)
    x_q = np.column_stack((effective_q, [GAP], [FLOW], [POWER], [.5], width_q, [RESIDENCE]))
    raw_q = surrogate.predict(x_q)[:, :4]
    full_q = apply_composition_correction(coeff, raw_q, x_q)

    with (ROOT/"data/figure_replay/pzt_error_budget_r30.json").open() as file:
        archive = json.load(file)
    inv = archive["waveform_inversion_PZT"]
    thresholds = electrical.order_thresholds(inv["U_b_kV"]*1000., inv["U_min_kV"]*1000.)

    def at_voltage(voltage):
        return waveform(voltage, 3200., GAP, *thresholds)

    terminal_pzt = brentq(lambda v: at_voltage(v)["terminal_power_w"]-POWER, 4., 15., xtol=1e-7)
    p = at_voltage(terminal_pzt)
    cd_p, cg_p = electrical_priors(3200.)
    pzt = pd.DataFrame([dict(epsilon=3200., gap_mm=GAP, flow_sccm=FLOW, power_w=POWER,
                             residence_time_s=RESIDENCE, **p)])
    x_p, raw_eff_p, blend, base_p, full_p, _ = predict_interface(
        library, surrogate, coeff, pzt, radius_mm=RADIUS, cd_pf=cd_p, cg_pf=cg_p,
    )
    states = pd.DataFrame([
        dict(case="Quartz baseline", epsilon=3.8, cycle_power_w=q["gas_power"][0],
             applied_vpp_kv=terminal_quartz[0], weighted_gap_voltage_kv=q["weighted_vg_kv"][0],
             duty_fraction=q["duty"][0], raw_effective_voltage_kv=effective_q[0],
             effective_voltage_kv=effective_q[0], width_mm=width_q[0]),
        dict(case="PZT waveform constraints", epsilon=3200., cycle_power_w=p["terminal_power_w"],
             applied_vpp_kv=terminal_pzt, weighted_gap_voltage_kv=p["weighted_gap_voltage_kv"],
             duty_fraction=p["duty_fraction"], raw_effective_voltage_kv=raw_eff_p[0],
             effective_voltage_kv=x_p[0, 0], width_mm=x_p[0, 5]),
    ]).assign(target_power_w=POWER, freq_khz=FREQ, flow_sccm=FLOW, gap_mm=GAP,
              radius_mm=RADIUS, length_mm=LENGTH, residence_time_s=RESIDENCE)
    np.testing.assert_allclose(states.cycle_power_w, POWER, atol=.012, rtol=0.)
    targets = ("conv_CH4_exp_TCD", "conv_CO2_exp", "gc_H2_frac", "gc_CO_frac")
    gc = np.array([archive["experimental_conversions_convention"][name] for name in targets])
    return states, (raw_q, full_q), (base_p, full_p), gc, float(1.-blend[0])


def electrical_priors(epsilon):
    from ntp_drm_v2.priors import cylindrical_priors

    return cylindrical_priors(epsilon, RADIUS, RADIUS+GAP, RADIUS+GAP+3.5, LENGTH)


def residual_sensitivity(base, calibrated, gc, prior_fraction):
    base_z = encode_composition(base)
    delta_z = encode_composition(calibrated)-base_z

    def corrected(weight):
        return decode_composition(base_z+np.atleast_1d(weight)[:, None]*delta_z)

    def mae(weight):
        return float(np.abs(corrected(weight)[0]-gc).mean()*100.)

    weights = np.linspace(0., 1., 10001)
    errors = np.abs(corrected(weights)-gc)
    minimum = int(errors.mean(axis=1).argmin())
    best = weights[minimum]
    if 0 < minimum < len(weights)-1:
        result = minimize_scalar(mae, bounds=(weights[minimum-1], weights[minimum+1]),
                                 method="bounded", options={"xatol": 1e-12})
        if result.fun < mae(best):
            best = float(result.x)
    empty, prior, optimum, full = (corrected(w)[0] for w in (0., prior_fraction, best, 1.))
    reference = pd.DataFrame([empty, prior, optimum, full], columns=SPECIES).assign(
        case=["zero", "equation_2", "pzt_minimum", "full"],
        retained_fraction=[0., prior_fraction, best, 1.],
    )
    weights = np.unique(np.r_[weights[::10], prior_fraction, best])
    estimates = corrected(weights)
    scan = pd.DataFrame(dict(retained_fraction=weights, MAE_pp=100.*np.abs(estimates-gc).mean(axis=1)))
    for i, name in enumerate(SPECIES):
        scan[f"estimate_{name}"] = estimates[:, i]
        scan[f"absolute_error_{name}_pp"] = 100.*np.abs(estimates[:, i]-gc[i])
        reference[f"observed_{name}"] = gc[i]
        reference[f"absolute_error_{name}_pp"] = 100.*np.abs(reference[name]-gc[i])
    reference["MAE_pp"] = [mae(w) for w in reference.retained_fraction]
    return scan, reference, optimum, best


def field_shape(gap, sigma, voltage):
    x = np.linspace(0., gap, 4097)
    shape = np.exp(-.5*((x-sigma)/sigma)**2)+.5*np.exp(-.5*((x-gap-sigma)/sigma)**2)
    return x, voltage*1000.*shape/np.trapezoid(shape, x)


def field_and_kinetics(states):
    from pulse_kinetics import (
        GAS_DENSITY, TEMPERATURE, chemistry_phase, kinetics, power_and_rates, transport,
    )

    profiles = []
    for row in states.itertuples(index=False):
        distance, field = field_shape(row.gap_mm, row.width_mm, row.effective_voltage_kv)
        reduced = field*1000./GAS_DENSITY/1e-21
        profiles.append(pd.DataFrame(dict(case=row.case, distance_mm=distance, field_v_m=field*1000.,
                                          reduced_field_td=reduced)))
    upper = 1.05*max(p.reduced_field_td.max() for p in profiles)
    td = np.geomspace(.03, upper, 170)
    names, swarm = transport(td, 1000)
    _, finer = transport(td, 1400)
    thermal_mean = 1.5*constants.k*TEMPERATURE/constants.e
    records = []
    for row, profile in zip(states.itertuples(index=False), profiles, strict=True):
        profile["mean_electron_energy_ev"] = np.interp(profile.reduced_field_td, np.r_[0., td],
                                                       np.r_[thermal_mean, 1.5*finer[:, 5]])
        peak = profile.field_v_m.idxmax()
        distance = profile.distance_mm.to_numpy()
        field = profile.field_v_m.to_numpy()
        limit = field.max()/2.
        inside = np.flatnonzero(field >= limit)
        left, right = inside[0], inside[-1]
        start = distance[0] if left == 0 else np.interp(limit, field[left-1:left+1], distance[left-1:left+1])
        stop = distance[-1] if right == len(field)-1 else np.interp(
            limit, field[right:right+2][::-1], distance[right:right+2][::-1],
        )
        rates, ledger = power_and_rates(row, td, finer, names, target_power_w=POWER)
        _, coarse = power_and_rates(row, td, swarm, names, target_power_w=POWER)
        gas, electron_indices = chemistry_phase(rates)
        direct = kinetics(gas, electron_indices, RESIDENCE, row.duty_fraction, 4, return_outlet=True)
        refined = kinetics(gas, electron_indices, RESIDENCE, row.duty_fraction, 8, return_outlet=True)
        records.append(dict(
            case=row.case, halfmax_start_mm=start, halfmax_stop_mm=stop, halfmax_extent_mm=stop-start,
            peak_field_kv_m=field.max()/1000., peak_mean_electron_energy_ev=profile.loc[peak, "mean_electron_energy_ev"],
            peak_field_energy_grid_error_ev=float(1.5*np.interp(profile.reduced_field_td.max(), td,
                                                                 np.abs(finer[:, 5]-swarm[:, 5]))),
            mapped_chemical_share_pct=100.*ledger["mapped_chemical_w"]/POWER,
            mapped_share_grid_error_pp=100.*abs(ledger["mapped_chemical_w"]-coarse["mapped_chemical_w"])/POWER,
            max_outlet_phase_grid_error_pp=100.*float(np.abs(direct-refined).max()),
            **ledger, **{f"kinetics_{s}": out for s, out in zip(SPECIES, refined, strict=True)},
        ))
    return pd.concat(profiles, ignore_index=True), pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--with-kinetics", action="store_true")
    args = parser.parse_args()
    library, surrogate, response, circuit = predictors()
    coeff = response.loc[response.protocol.eq("full")]
    states, quartz, pzt, gc, prior = model_states(library, surrogate, coeff, circuit)
    scan, cases, chosen, weight = residual_sensitivity(*pzt, gc, prior)
    states["retained_fraction"] = [1., weight]
    states["equation_2_fraction"] = [1., prior]
    for i, species in enumerate(SPECIES):
        states[f"surrogate_{species}"] = [quartz[0][0, i], pzt[0][0, i]]
        states[f"estimate_{species}"] = [quartz[1][0, i], chosen[i]]
    args.out.mkdir(parents=True, exist_ok=True)
    scan.to_csv(args.out/"pzt_residual_attenuation_scan.csv", index=False)
    cases.to_csv(args.out/"pzt_residual_attenuation_summary.csv", index=False)
    states.to_csv(args.out/"Fig5_fixed29_states.csv", index=False)
    print(states.to_string(index=False))
    print(cases.to_string(index=False))
    if args.with_kinetics:
        profiles, checks = field_and_kinetics(states)
        profiles.to_csv(args.out/"Fig5_fixed29_profiles.csv", index=False)
        checks.to_csv(args.out/"Fig5_fixed29_kinetics.csv", index=False)
        print(checks.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
