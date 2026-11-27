"""Invert the simulation surrogate and calibrate its electrical input mapping."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import StratifiedGroupKFold

from electrical_prior import coaxial_caps, features, inverse, load_data
from evaluate_chemistry import CHEMISTRY, DATA, GROUP_KEYS, SPECIES, TARGETS

ROOT = Path(__file__).resolve().parent
N_V, N_W = 41, 29
V_MIN, V_MAX = .4, 2.
GRID_V, GRID_W = np.meshgrid(np.linspace(0, 1, N_V), np.linspace(0, 1, N_W),
                              indexing="ij")
VARIANTS = ("constant_inputs", "inverse_mapping", "refined_mapping",
            "normalized_mapping", "normalized_refined", "voltage_scaled")


def field_width(library, gap, voltage, relative):
    """Interpolate the sampled width bounds at each voltage and gas gap."""
    width = np.empty_like(voltage)
    tabulated = np.sort(library.loc[library.d_gap_mm.between(1,3),"d_gap_mm"].unique())
    for d in np.unique(gap):
        mask = gap == d
        if d < tabulated[0] or d > tabulated[-1]:
            raise ValueError("Effective width map is calibrated in the 1–3 mm gap range")
        left = tabulated[np.searchsorted(tabulated,d,side="right")-1]
        right = tabulated[np.searchsorted(tabulated,d)]
        fraction = 0. if left == right else (d-left)/(right-left)
        log_bounds = []
        for support_gap in (left,right):
            bounds = library.loc[library.d_gap_mm.eq(support_gap)].groupby("V_eff_kV").sigma_mm.agg(
                ["min", "max"]
            )
            log_bounds.append(np.log(np.vstack([
                np.interp(voltage[mask],bounds.index,bounds[bound])/support_gap
                for bound in ("min","max")
            ])))
        low, high = (1-fraction)*log_bounds[0]+fraction*log_bounds[1]
        width[mask] = d*np.exp(low+relative[mask]*(high-low))
    return width


def mapped_features(library, rows, u, z):
    voltage = V_MIN + (V_MAX-V_MIN)*np.clip(u, 0., 1.)
    gap = rows.gap_mm.to_numpy()
    flow = rows.flow_sccm.to_numpy()
    power = rows.integral_power_w.to_numpy()
    width = field_width(library, gap, voltage, np.clip(z, 0., 1.))
    inputs = np.column_stack((voltage, gap, flow, power, np.full_like(power, .5), width,
                              CHEMISTRY.residence_time_s(gap, flow)))
    return inputs


def prediction_grid(library, rows, surrogate):
    n = len(rows)
    row_index = np.repeat(np.arange(n), N_V*N_W)
    x = mapped_features(library, rows.iloc[row_index], np.tile(GRID_V.ravel(),n),
                        np.tile(GRID_W.ravel(),n))
    return surrogate.predict(x)[:, :4].reshape(n, N_V, N_W, 4)


def inverse_targets(grid, target):
    costs = np.abs(grid-target[:, None,None,:]).mean(axis=-1)
    minimum = costs.min(axis=(1,2))
    # Use the centre of near-equivalent solutions as a regularized initialization.
    # The optimizer then revisits the original objective so that averages of
    # disconnected solutions do not silently become fitted states.
    mask = costs <= minimum[:, None,None] + .005
    count = mask.sum(axis=(1,2))
    init = np.column_stack(((mask*GRID_V).sum(axis=(1,2))/count,
                            (mask*GRID_W).sum(axis=(1,2))/count))
    best_index = np.argmin(costs.reshape(len(costs), -1),axis=1)
    best_v, best_w = np.unravel_index(best_index, (N_V, N_W))
    return costs, init, minimum, count, best_v, best_w


def electrical_coordinates(rows, weighted_vg, half_charge_nc, normalize=False):
    """Use the electric-field envelope and half-cycle gas charge as predictors."""
    field = weighted_vg / rows.gap_mm.to_numpy()
    if normalize:
        cd, _ = coaxial_caps(rows.epsilon.to_numpy(), rows.gap_mm.to_numpy())
        charge = 2*np.log(half_charge_nc/(cd*weighted_vg)/8)
    else:
        charge = np.log(half_charge_nc/1000)
    return np.column_stack((np.ones(len(rows)), np.log(field), charge))


def interpolated_cost(costs, raw_latents):
    x,y = (np.clip(raw_latents, 0.,1.) * (np.array(costs.shape[1:])-1)).T
    i, j = x.astype(int).clip(0,N_V-2), y.astype(int).clip(0,N_W-2)
    a,b = x-i,y-j
    ix = np.arange(len(costs))
    return ((1-a)*(1-b)*costs[ix,i,j]+a*(1-b)*costs[ix,i+1,j]
            +(1-a)*b*costs[ix,i,j+1]+a*b*costs[ix,i+1,j+1])


def fit_mapping(costs, init, x, refine):
    penalty = np.eye(x.shape[1])*.6
    penalty[0,0] = 0
    coefficients = np.linalg.solve(x.T@x+penalty, x.T@init)
    if not refine:
        return coefficients
    stable_cost = gaussian_filter(costs, (0., .6, .6), mode="nearest")
    start = coefficients.copy()

    def objective(flat):
        b = flat.reshape(x.shape[1],2)
        raw = x@b
        # Light regularization prevents unsupported extrapolation from becoming
        # an implicit lookup of a material absent from training.
        clipped = np.clip(raw,0.,1.)
        return (interpolated_cost(stable_cost,raw).mean()
                + .003*np.sum(b[1:]**2)
                + .02*np.mean((raw-clipped)**2))

    result = minimize(objective, start.ravel(), method="Powell",
                      bounds=[(-1.,2.),(-1.,2.)]+[(-1.,1.)]*(start.size-2),
                      options={"maxiter":130,"xtol":2e-5,"ftol":1e-7})
    return result.x.reshape(start.shape)


def scaled_voltage_coordinates(parameters, voltage, normalized_charge):
    scale, width_offset, width_slope = parameters
    return np.column_stack(((scale*voltage-V_MIN)/(V_MAX-V_MIN),
                            width_offset+width_slope*normalized_charge))


def fit_scaled_voltage(costs, labels, voltage, normalized_charge):
    """Calibrate a circuit-to-chemistry scale and a bounded width function."""
    physical_voltage = V_MIN + labels[:,0]*(V_MAX-V_MIN)
    voltage_scale = np.average(physical_voltage/voltage)
    width_design = np.c_[np.ones(len(voltage)),normalized_charge]
    width = np.linalg.solve(width_design.T@width_design+np.diag([0.,.6]),
                            width_design.T@labels[:,1])
    initial = np.r_[voltage_scale,width]
    stable = gaussian_filter(costs,(0.,.6,.6),mode="nearest")

    def objective(parameters):
        raw = scaled_voltage_coordinates(parameters,voltage,normalized_charge)
        return (interpolated_cost(stable,raw).mean()
                + .01*np.mean((raw-np.clip(raw,0.,1.))**2)
                + .003*parameters[2]**2)

    bounds = np.array([(.05,.65),(-.5,1.5),(-1.,1.)])
    result = minimize(objective, np.clip(initial,*bounds.T),method="Powell",bounds=bounds,
                      options={"maxiter":130,"xtol":2e-5,"ftol":1e-7})
    return result.x


def calibrated_chemical_inputs(library, rows, voltage, half_charge_nc, coefficients, charge_limits):
    """Convert predicted electrical quantities into simulation-surrogate inputs."""
    ratio = electrical_coordinates(rows, voltage, half_charge_nc, normalize=True)[:,2]
    ratio = np.clip(ratio,*charge_limits)
    coordinates = scaled_voltage_coordinates(coefficients, voltage, ratio)
    return mapped_features(library, rows, *coordinates.T)


def electrical_train(protocol, rows):
    fitted = COEF.loc[protocol]
    parameters = fitted[["vb_kv","tau_p_us","cd_scale"]].to_numpy(float)
    _,wave = inverse(features(rows), "capacitance_fit", parameters)
    np.testing.assert_allclose(wave["power"], rows.integral_power_w, rtol=1e-5)
    return wave["weighted_vg_kv"], wave["conducted_half_nc"]


def eval_fold(args):
    protocol, train, test = args
    fit_rows, held = ROWS.iloc[train], ROWS.iloc[test]
    selected = ELECTRICAL.loc[protocol].reindex(held.record_id)
    np.testing.assert_allclose(selected.integral_power_w, held.integral_power_w)
    train_state = electrical_train(protocol, fit_rows)
    test_state = (selected.weighted_vg_kv.to_numpy(), selected.conducted_half_nc.to_numpy())
    costs, labels, _, _, _, _ = inverse_targets(GRID[train], TARGET[train])
    output, fit_info = [], []
    for label in VARIANTS:
        normalized = label.startswith("normalized") or label=="voltage_scaled"
        x = electrical_coordinates(fit_rows, *train_state, normalize=normalized)
        x_hold = electrical_coordinates(held, *test_state, normalize=normalized)
        if normalized:
            x_hold = np.clip(x_hold, x.min(axis=0), x.max(axis=0))
        if label == "constant_inputs":
            x, x_hold = x[:, :1], x_hold[:, :1]
        if label == "voltage_scaled":
            coeffs = fit_scaled_voltage(costs,labels,train_state[0],x[:,2])
            estimates = scaled_voltage_coordinates(coeffs,test_state[0],x_hold[:,2])
            fit_info.extend({"protocol":protocol,"route":label,"n_train":len(train),
                             "feature":name,"coefficient":value,"charge_coordinate_min":x[:,2].min(),
                             "charge_coordinate_max":x[:,2].max()} for name,value in zip(
                ("voltage_scale","width_intercept","normalized_log_charge"),coeffs))
        else:
            beta = fit_mapping(costs, labels, x, refine=label not in ("inverse_mapping", "normalized_mapping"))
            estimates = x_hold@beta
            features_in_map = ("intercept","log_field_kv_mm",
                               "normalized_log_charge" if normalized else "log_charge_microc")
            for col, (feature,b) in enumerate(zip(features_in_map,beta)):
                fit_info.append({"protocol":protocol,"route":label,"n_train":len(train),
                                 "feature":feature,"train_min":x[:,col].min(),"train_max":x[:,col].max(),
                                 "voltage_coord_coefficient":b[0],"width_coord_coefficient":b[1]})
        estimates = np.clip(estimates,0.,1.)
        inputs = mapped_features(LIB,held,*estimates.T)
        predictions = SURROGATE.predict(inputs)[:,:4]
        table = held[["record_id","material","gap_mm","freq_khz","flow_sccm","integral_power_w"]].copy()
        table["protocol"],table["route"] = protocol,label
        table["V_eff_kV"],table["sigma_mm"] = inputs[:,0],inputs[:,5]
        table["voltage_fitted_at_bound"] = np.minimum(estimates[:,0],1-estimates[:,0]) < 1e-6
        table["width_fitted_at_bound"] = np.minimum(estimates[:,1],1-estimates[:,1]) < 1e-6
        for j,name in enumerate(SPECIES):
            table[f"meas_{name}"],table[f"pred_{name}"] = TARGET[test,j],predictions[:,j]
        output.append(table)
    return fit_info,output


def metrics(predictions, oracle):
    complete = pd.concat([predictions,oracle],ignore_index=True)
    scopes = {"grouped_cv":complete.protocol.str.startswith("cv_")|complete.protocol.eq("oracle"),
              "held_Alumina":complete.protocol.eq("lomo_Alumina")|
              (complete.protocol.eq("oracle")&complete.material.eq("Alumina")),
              "held_Quartz":complete.protocol.eq("lomo_Quartz")|
              (complete.protocol.eq("oracle")&complete.material.eq("Quartz")),
              "held_PTFE":complete.protocol.eq("lomo_PTFE")|
              (complete.protocol.eq("oracle")&complete.material.eq("PTFE"))}
    scopes["held_Alumina_28_42W"]=scopes["held_Alumina"]&complete.integral_power_w.between(28,42)
    out=[]
    for cohort, mask in scopes.items():
        for route, case in complete[mask].groupby("route"):
            row={"cohort":cohort,"route":route,"n":len(case)}
            for name in SPECIES:
                error=100*(case[f"pred_{name}"]-case[f"meas_{name}"])
                row[f"{name}_mae_pp"]=error.abs().mean()
                row[f"{name}_bias_pp"]=error.mean()
            out.append(row)
    return pd.DataFrame(out)


def main():
    global ROWS, LIB, ELECTRICAL, COEF, SURROGATE, TARGET, GRID
    ROWS,_=load_data()
    master=pd.read_csv(DATA/"master_electrical_168.csv")
    actual=master[["record_id",*TARGETS[:4]]]
    conditions=ROWS.merge(actual,on="record_id",validate="one_to_one")
    np.testing.assert_array_equal(conditions.record_id, ROWS.record_id)
    TARGET=conditions[list(TARGETS[:4])].to_numpy()
    LIB=pd.read_csv(DATA/"simdb_2264.csv")
    LIB["R_time_s"]=CHEMISTRY.residence_time_s(LIB.d_gap_mm,LIB.Flow_sccm)
    SURROGATE=RandomForestRegressor(**CHEMISTRY.RF).fit(
        LIB[list(CHEMISTRY.SURROGATE_FEATURES)].to_numpy(),LIB[list(CHEMISTRY.SURROGATE_TARGETS)].to_numpy())
    GRID=prediction_grid(LIB,ROWS,SURROGATE)
    COEF=pd.read_csv(ROOT.parents[2]/"data/calibration/screening_coefficients.csv").query(
        "family=='capacitance_fit' and empirical.isna()",engine="python").set_index("protocol")
    ELECTRICAL=pd.read_csv(ROOT.parents[2]/"data/calibration/screening_predictions.csv").query(
        "family=='capacitance_fit' and correction=='epsilon_energy'").set_index(["protocol","record_id"])
    strat=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    groups=ROWS.groupby(GROUP_KEYS).ngroup()
    splits=[(f"cv_{i+1}",tr,te) for i,(tr,te) in enumerate(
        strat.split(ROWS,ROWS.material,groups))]
    for m in sorted(ROWS.material.unique()):
        held=ROWS.material.eq(m).to_numpy()
        splits.append((f"lomo_{m}",np.flatnonzero(~held),np.flatnonzero(held)))
    total, fit_rows=[],[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for (protocol,_,_), (a,b) in zip(splits,pool.map(eval_fold,splits)):
            total.extend(b)
            fit_rows.extend(a)
            print(protocol, flush=True)
    evaluated=pd.concat(total,ignore_index=True)
    # This is a ceiling diagnostic only, computed after the held-out predictions.
    _, _, minima, ambiguous, i,j=inverse_targets(GRID,TARGET)
    oracle=ROWS[["record_id","material","gap_mm","freq_khz","flow_sccm","integral_power_w"]].copy()
    base_input=mapped_features(LIB,ROWS,i/(N_V-1),j/(N_W-1))
    oracle["protocol"],oracle["route"]="oracle","per_record_inverse"
    oracle["V_eff_kV"],oracle["sigma_mm"]=base_input[:,0],base_input[:,5]
    oracle["near_optimal_grid_count"],oracle["best_joint_mae_pp"]=ambiguous,100*minima
    best_estimates=GRID[np.arange(len(ROWS)),i,j]
    for k,name in enumerate(SPECIES):
        oracle[f"meas_{name}"],oracle[f"pred_{name}"]=TARGET[:,k],best_estimates[:,k]
    table=metrics(evaluated,oracle)
    evaluated.to_csv(ROOT/"inverse_interface_predictions.csv",index=False)
    oracle.to_csv(ROOT/"inverse_interface_oracle.csv",index=False)
    vg, q = electrical_train("full", ROWS)
    train_cost, train_labels, *_ = inverse_targets(GRID,TARGET)
    charge_coordinate = electrical_coordinates(ROWS,vg,q,normalize=True)[:,2]
    charge_limits = (charge_coordinate.min(),charge_coordinate.max())
    predictive_coefficients = fit_scaled_voltage(train_cost,train_labels,vg,charge_coordinate)
    fit_rows.extend({"protocol":"full","route":"voltage_scaled","n_train":len(ROWS),
                     "feature":feature,"coefficient":value,
                     "charge_coordinate_min":charge_limits[0],"charge_coordinate_max":charge_limits[1]}
                    for feature,value in zip(("voltage_scale","width_intercept",
                                              "normalized_log_charge"),predictive_coefficients))
    pd.DataFrame(fit_rows).to_csv(ROOT.parents[2]/"data/calibration/inverse_interface_coefficients.csv",index=False)
    table.to_csv(ROOT/"inverse_interface_mae.csv",index=False)
    design = pd.read_csv(ROOT.parents[2]/"data/calibration/fixed35_screening_estimates.csv").rename(
        columns={"frequency_khz":"freq_khz","target_w":"integral_power_w"}).assign(flow_sccm=40.)
    vg, q = electrical_train("full",design)
    inputs = calibrated_chemical_inputs(LIB,design,vg,q,predictive_coefficients,charge_limits)
    guesses = SURROGATE.predict(inputs)[:,:4]
    result = design[["epsilon","gap_mm","freq_khz","flow_sccm","integral_power_w",
                     "applied_vpp_kv"]].copy()
    result["V_eff_kV"], result["sigma_mm"] = inputs[:,0],inputs[:,5]
    for j,name in enumerate(SPECIES):
        result[f"pred_{name}"] = guesses[:,j]
    result.to_csv(ROOT/"inverse_interface_fixed35.csv",index=False)
    print(table.round(2).to_string(index=False))


if __name__=="__main__":
    main()
