"""Fit a material-independent residual inside the fixed-power chemistry inverse."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import StratifiedGroupKFold

from calibrate_chemical_inputs import (
    GRID_V, GRID_W, N_V, N_W, calibrated_chemical_inputs, electrical_coordinates,
    fit_scaled_voltage, inverse_targets, mapped_features,
)
from electrical_prior import TUBE_INNER_RADIUS, features, inverse, load_data
from evaluate_chemistry import CHEMISTRY, DATA, GROUP_KEYS, SPECIES, TARGETS

ROOT = Path(__file__).resolve().parent
RESIDUAL_TERMS = ("intercept", "log_v_eff", "log_relative_width", "log_specific_power",
                  "log_wall_area_per_volume")
ROUTES = ("unchanged_link", "constant_residual", "energy_residual",
          "unified_residual", "joint_recalibration", "response_residual", "response_joint",
          "response_full", "response_full_joint", "geometry_response", "exposure_only",
          "same_inputs_without_proxy")
FRACTION_FLOOR = 1e-4


def encode_composition(y):
    """Two conversion logits plus two gas log-ratios versus other gases."""
    conv = logit(np.clip(y[..., :2], FRACTION_FLOOR, 1-FRACTION_FLOOR))
    gas = np.maximum(y[..., 2:4], FRACTION_FLOOR)
    remainder = np.maximum(1-y[..., 2:4].sum(axis=-1), FRACTION_FLOOR)
    return np.concatenate((conv,np.log(gas/remainder[...,None])),axis=-1)


def decode_composition(z):
    conv = expit(z[..., :2])
    mixture = softmax(np.concatenate((z[..., 2:4],np.zeros_like(z[..., :1])),axis=-1),axis=-1)
    return np.concatenate((conv,mixture[..., :2]),axis=-1)


def residual_features(inputs, terms=None):
    """Build the requested features for the fixed gap and inlet flow."""
    voltage, gap, flow, power, _, width, _ = inputs.T
    columns = [np.ones(len(inputs)), np.log(voltage/.5),
               np.log((width/gap)/.10), np.log((power/flow)/(35/40))]
    if terms is None or 4 in terms:
        radius = TUBE_INNER_RADIUS
        annulus = gap*(2*radius-gap)
        reference_annulus = 2*(2*radius-2)
        columns.append(np.log(reference_annulus/annulus))
    matrix = np.column_stack(columns)
    return matrix if terms is None else matrix[:, terms]


def residual_prediction(base, inputs, coefficients, limits, terms, gain):
    """Apply the calibrated residual after the unchanged surrogate prediction."""
    x = residual_features(inputs, terms)
    x = np.clip(x,*limits)
    return decode_composition(encode_composition(base)*gain+x @ coefficients)


def fit_residual(base, inputs, measured, terms, fit_gain=False, fixed_gain=1.):
    x = residual_features(inputs, terms)
    limits = (x.min(axis=0),x.max(axis=0))
    encoded = encode_composition(base)
    # In the limit of zero smoothing the composition objective is an MAE.
    strength = np.full((len(terms),1), .0015)
    strength[0] = .00015
    gain_strength = .001
    coefficient_count = 4*len(terms)
    fixed_gain_vector = np.full(4, fixed_gain)

    def objective(flat):
        b = flat[:coefficient_count].reshape(len(terms),4)
        gain = flat[coefficient_count:] if fit_gain else fixed_gain_vector
        y = decode_composition(encoded*gain+x@b)
        difference = y-measured
        magnitude = np.sqrt(difference**2+.004**2)
        dy = difference/magnitude/difference.size
        d_conv = dy[:,:2]*y[:,:2]*(1-y[:,:2])
        d_gas = y[:,2:4]*(dy[:,2:4]-(dy[:,2:4]*y[:,2:4]).sum(axis=1)[:,None])
        dz = np.column_stack((d_conv,d_gas))
        derivative = (x.T @ dz+2*strength*b).ravel()
        score = magnitude.mean()+np.sum(strength*b**2)
        if fit_gain:
            derivative = np.r_[derivative,(encoded*dz).sum(axis=0)+2*gain_strength*(gain-1)]
            score += gain_strength*np.sum((gain-1)**2)
        return score,derivative

    bounds = [(-4.,4.)]*4+[(-2.5,2.5)]*(4*(len(terms)-1))
    start = np.zeros(coefficient_count)
    if fit_gain:
        start = np.r_[start,np.ones(4)]
        bounds += [(.15,1.75)]*4
    result = minimize(objective,start,jac=True,method="L-BFGS-B",bounds=bounds,
                      options={"ftol":1e-11,"maxiter":500})
    if not result.success:
        raise RuntimeError(result.message)
    return (result.x[:coefficient_count].reshape(len(terms),4),limits,
            result.x[coefficient_count:] if fit_gain else fixed_gain_vector)


def circuit_states(protocol, train, held):
    pars = CIRCUIT.loc[protocol,["vb_kv","tau_p_us","cd_scale"]].to_numpy(float)
    voltage, wave = inverse(features(train),"capacitance_fit",pars)
    assert np.isfinite(voltage).all()
    np.testing.assert_allclose(wave["gas_power"],train.integral_power_w,rtol=1e-5)
    train_state = (wave["weighted_vg_kv"],wave["conducted_half_nc"])
    if held is None:
        return train_state,None
    test_state = ELECTRICAL.loc[protocol].reindex(held.record_id)
    np.testing.assert_allclose(test_state.integral_power_w,held.integral_power_w)
    np.testing.assert_allclose(test_state.gas_power,held.integral_power_w,rtol=1e-5)
    return train_state,(test_state.weighted_vg_kv.to_numpy(),test_state.conducted_half_nc.to_numpy())


def coefficients_from_link(protocol):
    fit = LINK.loc[protocol]
    names = ["voltage_scale","width_intercept","normalized_log_charge"]
    beta = fit.set_index("feature").loc[names,"coefficient"].to_numpy(float)
    return beta,(float(fit.charge_coordinate_min.iloc[0]),float(fit.charge_coordinate_max.iloc[0]))


def inverse_with_residual(idx, coefficients, limits, terms, gain):
    template = GRID_X[idx].reshape(-1,len(CHEMISTRY.SURROGATE_FEATURES))
    outputs = GRID_Y[idx].reshape(-1,4)
    adjusted = residual_prediction(outputs,template,coefficients,limits,terms,gain)
    return adjusted.reshape(len(idx),N_V,N_W,4)


def predict_forward(rows, states, beta, q_range):
    v,q = states
    specs = calibrated_chemical_inputs(LIB,rows,v,q,beta,q_range)
    return specs,SURROGATE.predict(specs)[:,:4]


def prediction_table(held, target, protocol, route, inputs, pred):
    table = held[["record_id","material","gap_mm","freq_khz","flow_sccm","integral_power_w"]].copy()
    table["protocol"],table["route"] = protocol,route
    table["V_eff_kV"],table["sigma_mm"] = inputs[:,0],inputs[:,5]
    for k,name in enumerate(SPECIES):
        table[f"meas_{name}"],table[f"pred_{name}"] = target[:,k],pred[:,k]
    return table


def diagnostic_inverse(idx, corrected, protocol, route):
    _,_,_,_,i,j = inverse_targets(corrected,TARGET[idx])
    points = GRID_X[idx,i,j]
    result = corrected[np.arange(len(idx)),i,j]
    return prediction_table(ROWS.iloc[idx],TARGET[idx],protocol,route,points,result)


def fit_protocol(protocol, tr, te=None):
    train = ROWS.iloc[tr]
    held = None if te is None else ROWS.iloc[te]
    states_train,states_test = circuit_states(protocol,train,held)
    original_beta,q_range = coefficients_from_link(protocol)
    values,base = predict_forward(train,states_train,original_beta,q_range)
    beta = original_beta
    result,metadata = [],[]
    for label in ROUTES:
        if label == "unchanged_link":
            if te is not None:
                inp,pred = predict_forward(held,states_test,original_beta,q_range)
                result.append(prediction_table(held,TARGET[te],protocol,label,inp,pred))
            continue
        fit_gain = label in ("response_residual","response_joint","response_full",
                             "response_full_joint","geometry_response")
        term_selection = {
            "constant_residual": (0,),
            "energy_residual": (0,3),
            "response_residual": (0,3),
            "response_joint": (0,3),
            "geometry_response": (0,1,2,3,4),
            "exposure_only": (0,3),
        }
        terms = term_selection.get(label, (0,1,2,3))
        beta = original_beta
        b,limits,gain = fit_residual(
            base,values,TARGET[tr],terms,fit_gain=fit_gain,
            fixed_gain=0. if label in ("exposure_only","same_inputs_without_proxy") else 1.,
        )
        if label in ("joint_recalibration","response_joint","response_full_joint"):
            corrected = inverse_with_residual(tr,b,limits,terms,gain)
            costs,labels,*_ = inverse_targets(corrected,TARGET[tr])
            charge = electrical_coordinates(train,*states_train,normalize=True)[:,2]
            beta = fit_scaled_voltage(costs,labels,states_train[0],charge)
            recal_values,recal_base = predict_forward(train,states_train,beta,q_range)
            b,limits,gain = fit_residual(recal_base,recal_values,TARGET[tr],terms,fit_gain=fit_gain)
        if te is not None:
            inp,uncorrected = predict_forward(held,states_test,beta,q_range)
            pred = residual_prediction(uncorrected,inp,b,limits,terms,gain)
            result.append(prediction_table(held,TARGET[te],protocol,label,inp,pred))
            if label in ("unified_residual","joint_recalibration","response_residual","response_joint",
                         "response_full","response_full_joint","geometry_response"):
                # The same fitted residual is held fixed while scanning test
                # latents. This is a diagnostic, never used for prediction.
                corrected = inverse_with_residual(te,b,limits,terms,gain)
                result.append(diagnostic_inverse(te,corrected,protocol,f"oracle_{label}"))
        for i,t in enumerate(terms):
            for j,name in enumerate(SPECIES):
                metadata.append({"protocol":protocol,"route":label,"n_train":len(tr),
                                 "term":RESIDUAL_TERMS[t],"output":name,"coefficient":b[i,j],
                                 "response_gain":gain[j],
                                 "train_min":limits[0][i],"train_max":limits[1][i],
                                 "k_voltage":beta[0],"width_intercept":beta[1],"width_slope":beta[2],
                                 "charge_coord_min":q_range[0],"charge_coord_max":q_range[1]})
    return metadata,result


def work(job):
    return fit_protocol(*job)


def summarize(predictions):
    cohort = {"grouped_cv":predictions.protocol.str.startswith("cv_")}
    for material in ("Alumina","Quartz","PTFE"):
        cohort[f"held_{material}"] = predictions.protocol.eq("lomo_"+material)
    cohort["held_Alumina_28_42W"] = cohort["held_Alumina"] & predictions.integral_power_w.between(28,42)
    table = []
    for name, mask in cohort.items():
        for route, part in predictions[mask].groupby("route"):
            row = {"cohort":name,"route":route,"n":len(part)}
            for label in SPECIES:
                error = 100*(part[f"pred_{label}"]-part[f"meas_{label}"])
                row[f"{label}_mae_pp"],row[f"{label}_bias_pp"] = error.abs().mean(),error.mean()
            row["voltage_floor_count"] = int(np.isclose(part.V_eff_kV,.4).sum())
            table.append(row)
    return pd.DataFrame(table)


def demo_grid(coef):
    rows = pd.read_csv(ROOT.parents[2]/"data/calibration/fixed35_screening_estimates.csv").rename(
        columns={"frequency_khz":"freq_khz","target_w":"integral_power_w"}).assign(flow_sccm=40.)
    state,_ = circuit_states("full",rows,None)
    reports = []
    for method, group in coef.groupby("route"):
        terms = [RESIDUAL_TERMS.index(term) for term in dict.fromkeys(group.term)]
        index = [RESIDUAL_TERMS[term] for term in terms]
        matrix = group.pivot(index="term",columns="output",values="coefficient").loc[index,list(SPECIES)]
        support = group.drop_duplicates("term").set_index("term").loc[index]
        gain = group.drop_duplicates("output").set_index("output").loc[list(SPECIES),"response_gain"]
        p = group.iloc[0]
        inp,base = predict_forward(rows,state,(p.k_voltage,p.width_intercept,p.width_slope),
                                  (p.charge_coord_min,p.charge_coord_max))
        pred = residual_prediction(base,inp,matrix.to_numpy(),
                  (support.train_min.to_numpy(),support.train_max.to_numpy()),terms,gain.to_numpy())
        result = rows[["epsilon","gap_mm","freq_khz","flow_sccm","integral_power_w","applied_vpp_kv"]].copy()
        result["route"],result["V_eff_kV"],result["sigma_mm"] = method,inp[:,0],inp[:,5]
        for j,name in enumerate(SPECIES):
            result[f"pred_{name}"] = pred[:,j]
        reports.append(result)
    return pd.concat(reports,ignore_index=True)


def main():
    global ROWS, LIB, TARGET, SURROGATE, CIRCUIT, LINK, ELECTRICAL, GRID_X, GRID_Y
    ROWS,_ = load_data()
    master = pd.read_csv(DATA/"master_electrical_168.csv").set_index("record_id")
    TARGET = master.loc[ROWS.record_id,list(TARGETS[:4])].to_numpy()
    LIB = pd.read_csv(DATA/"simdb_2264.csv")
    LIB["R_time_s"] = CHEMISTRY.residence_time_s(LIB.d_gap_mm,LIB.Flow_sccm)
    SURROGATE = RandomForestRegressor(**CHEMISTRY.RF).fit(
        LIB[list(CHEMISTRY.SURROGATE_FEATURES)].to_numpy(),
        LIB[list(CHEMISTRY.SURROGATE_TARGETS)].to_numpy())
    CIRCUIT = pd.read_csv(ROOT.parents[2]/"data/calibration/screening_coefficients.csv").query(
        "family=='capacitance_fit' and empirical.isna()",engine="python").set_index("protocol")
    LINK = pd.read_csv(ROOT.parents[2]/"data/calibration/inverse_interface_coefficients.csv").query(
        "route=='voltage_scaled'").set_index("protocol")
    ELECTRICAL = pd.read_csv(ROOT.parents[2]/"data/calibration/screening_predictions.csv").query(
        "family=='capacitance_fit' and correction=='epsilon_energy'").set_index(["protocol","record_id"])
    repeats = N_V*N_W
    row_index = np.repeat(np.arange(len(ROWS)),repeats)
    grid = mapped_features(LIB,ROWS.iloc[row_index],np.tile(GRID_V.ravel(),len(ROWS)),
                           np.tile(GRID_W.ravel(),len(ROWS)))
    GRID_X = grid.reshape(len(ROWS),N_V,N_W,len(CHEMISTRY.SURROGATE_FEATURES))
    GRID_Y = SURROGATE.predict(grid)[:,:4].reshape(len(ROWS),N_V,N_W,4)
    groups = ROWS.groupby(GROUP_KEYS).ngroup()
    split = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    jobs = [(f"cv_{i+1}",tr,te) for i,(tr,te) in enumerate(split.split(ROWS,ROWS.material,groups))]
    for name in sorted(ROWS.material.unique()):
        held = ROWS.material.eq(name).to_numpy()
        jobs.append((f"lomo_{name}",np.flatnonzero(~held),np.flatnonzero(held)))
    predictions,coefs = [],[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for (label,tr,te),(meta,result) in zip(jobs,pool.map(work,jobs)):
            assert not np.intersect1d(tr,te).size
            coefs.extend(meta)
            predictions.extend(result)
            print(label,flush=True)
    coefs.extend(fit_protocol("full",np.arange(len(ROWS)))[0])
    # The uncorrected inverse is a comparator using the same finite input grid.
    for label, _, te in jobs:
        predictions.append(diagnostic_inverse(te,GRID_Y[te],label,"oracle_without_residual"))
    table = pd.concat(predictions,ignore_index=True)
    summary = summarize(table)
    fitted = pd.DataFrame(coefs)
    table.to_csv(ROOT/"unified_residual_predictions.csv",index=False)
    summary.to_csv(ROOT/"unified_residual_mae.csv",index=False)
    fitted.to_csv(ROOT/"unified_residual_coefficients.csv",index=False)
    demo_grid(fitted[fitted.protocol.eq("full")]).to_csv(ROOT/"unified_residual_fixed35.csv",index=False)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
