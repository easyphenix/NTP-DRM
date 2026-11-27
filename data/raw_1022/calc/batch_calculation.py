
import numpy as np
import pandas as pd
import os
import time
import json
import multiprocessing as mp
from itertools import product
from tqdm import tqdm  
from simulation_state import SimulationState
import plasma_module
import reaction_module
import reaction_mapping
import math



VOLTAGES = [0.4, 0.5, 0.8, 1, 1.2, 1.4, 1.6, 1.8, 2]
GAPS = [1,2,3] 
FLOWS = [30,40,50] 
POWERS = [10, 35, 65, 95, 120] 
SIGMA_STEPS = 5
TUBE_R_OUT = 6.0

N_COUPLING = 30
REACTOR_L_MM = 50.0
RATIOS = [0.5]
SPECIES_WHITE_LIST = [
    'H2', 'O2', 'H2O', 'H2O2', 'CO', 'CO2', 'CH3OH', 'CH4',
    'C2H6', 'C2H4', 'C2H2', 'CH3CHO', 'C2H5OH', 'C3H6', 'C3H8', 'C'
]


def get_normalized_comp(comp_dict):
    
    valid_data = {k: v for k, v in comp_dict.items() if k in SPECIES_WHITE_LIST}
    total = sum(valid_data.values())
    return {k: v / total for k, v in valid_data.items()} if total > 0 else valid_data





def get_self_consistent_amps(V_kV, d_mm, sigma_mm, ratio):
    


    
    V = V_kV * 1000.0
    d = d_mm / 1000.0
    sigma = sigma_mm / 1000.0

    
    mu_L = sigma
    mu_R = d + sigma

    
    def gaussian_area(mu):
        coef = sigma * math.sqrt(math.pi / 2.0)
        
        erf_d = math.erf((d - mu) / (sigma * math.sqrt(2.0)))
        erf_0 = math.erf((0 - mu) / (sigma * math.sqrt(2.0)))
        return coef * (erf_d - erf_0)

    
    int_L = gaussian_area(mu_L)
    int_R = gaussian_area(mu_R)

    
    total_area_factor = int_L + ratio * int_R
    if total_area_factor > 0:
        amp_L = V / total_area_factor
    else:
        amp_L = 0.0

    amp_R = amp_L * ratio

    return amp_L, amp_R





def worker_function(task):
    try:
        case_id = task['case_id']
        state = SimulationState()

        
        r_elec = 6.0 - task['d_mm']
        k_inv = 1.0 / r_elec
        vol_m3 = np.pi * (6.0 ** 2 - r_elec ** 2) * REACTOR_L_MM * 1e-9
        t_res = vol_m3 / (task['Flow'] * 1.6667e-8)

        state.config['operating_params'].update({
            "residence_time": t_res, "pressure_inlet": 101325.0,
            "temp_inlet": 300.0, "temp_current": 300.0, "pressure_current": 101325.0
        })
        state.config['geometry_params'].update({
            "gap_width": task['d_mm'] / 1000.0, "length": 0.05,
            "surface_curvature": k_inv * 1000.0, "discharge_volume": vol_m3,
            "perimeter_inner": 2 * np.pi * (r_elec / 1000.0)
        })
        state.config['gas_params']['composition'] = {"CH4": 0.5, "CO2": 0.5}

        state.generate_run_id()
        state.run_id = f"Case{case_id:04d}_{state.run_id}"
        run_dir = os.path.join("dataset", task['date_str'], state.run_id)
        os.makedirs(run_dir, exist_ok=True)

        
        
        amp_L_exact, amp_R_exact = get_self_consistent_amps(
            task['V_kV'], task['d_mm'], task['sigma_mm'], task['ratio']
        )
        v_peaks = task['V_kV']
        state.discharge_result = {
            'is_ignited': True, 'power_average': task['P_Set'], 'duty_cycle': 1,
            'spatial_params': {
                'mu_L': task['sigma_mm'] / 1000, 'sigma_L': task['sigma_mm'] / 1000, 'amp_L': amp_L_exact,
                'mu_R': (task['d_mm'] + task['sigma_mm']) / 1000, 'sigma_R': task['sigma_mm'] / 1000,
                'amp_R': amp_R_exact, 'E_base': 0 
            },
            'spatial_profile': {'x_mm': [0, task['d_mm']], 'E_field_V_m': [0, 0]}
        }

        
        chunk_dt = t_res / N_COUPLING
        full_history = []
        p_chem_abs, p_heat_abs = [], []

        for step in range(N_COUPLING):
            state.config['gas_params']['composition'] = get_normalized_comp(state.config['gas_params']['composition'])
            state = plasma_module.calculate_kinetics(state)

            h_ratio = state.plasma_data.get('heating_ratio', 1.0)
            p_chem_abs.append(task['P_Set'] * (1.0 - h_ratio))
            p_heat_abs.append(task['P_Set'] * h_ratio)

            state = reaction_mapping.map_reaction_names(state)
            state = reaction_mapping.append_electron_arrhenius_rates(state)

            temp_mech = os.path.join(run_dir, f"m_{step}.yaml")
            reaction_mapping.generate_mechanism_yaml(state, output_yaml_path=temp_mech, print_output=False)
            state.config['model_params']['coupledloop_params'].update(
                {'temp_mech_path': temp_mech, 'chunk_duration': chunk_dt})

            state, chunk_data = reaction_module.run_chunk(state, global_start_time=step * chunk_dt)
            full_history.extend(chunk_data)
            if os.path.exists(temp_mech): os.remove(temp_mech)

        
        pd.DataFrame(full_history).to_csv(os.path.join(run_dir, "simulation_time_series.csv"), index=False)
        with open(os.path.join(run_dir, "config_result.json"), "w") as f:
            json.dump(state.config, f, indent=2)

        last_norm = get_normalized_comp(full_history[-1])
        res = {
            'case_id': case_id, 'Folder_Name': state.run_id,
            'V_eff_kV': task['V_kV'], 'd_gap_mm': task['d_mm'], 'Flow_sccm': task['Flow'],
            'P_Setpoint_W': task['P_Set'],
            'ratio': task['ratio'], 'sigma_mm': task['sigma_mm'], 'Avg_P_Chem_W': np.mean(p_chem_abs),
            'Avg_P_Heat_W': np.mean(p_heat_abs), 'Final_T_K': full_history[-1]['Temperature (K)'],
            'Conv_CH4': (0.5 - last_norm.get('CH4', 0)) / 0.5,
            'Conv_CO2': (0.5 - last_norm.get('CO2', 0)) / 0.5,
            'Yield_H2': last_norm.get('H2', 0) / 1.0, 'Yield_C2H6': (2 * last_norm.get('C2H6', 0)) / 1.0
        }
        for spec in SPECIES_WHITE_LIST: res[f'{spec}_f'] = last_norm.get(spec, 0)
        return res

    except Exception as e:
        return {'case_id': task['case_id'], 'error': str(e)}





if __name__ == "__main__":
    
    date_str = time.strftime("%Y%m%d")
    raw_tasks = []
    case_counter = 0
    for v, d, flow, p, r in product(VOLTAGES, GAPS, FLOWS, POWERS, RATIOS):
        
        sigmas = np.linspace(d * 0.02, (d * 0.9) / 6.0, SIGMA_STEPS)
        for s in sigmas:
            
            if case_counter >= 0:
                raw_tasks.append({'case_id': case_counter, 'V_kV': v, 'd_mm': d, 'Flow': flow,
                              'P_Set': p, 'ratio': r, 'sigma_mm': s, 'date_str': date_str})
            case_counter += 1

    total_tasks = len(raw_tasks)
    batch_size = total_tasks // 20 if total_tasks >= 20 else 1  

    print(f"Total tasks: {total_tasks}")

    
    tracker_file = f"Task_Tracker_{date_str}.csv"
    df_tracker = pd.DataFrame(raw_tasks)
    df_tracker['Status'] = 'Pending'  
    df_tracker['Batch_ID'] = 'None'  
    df_tracker['Error_Msg'] = 'None'  
    
    df_tracker = df_tracker[['case_id', 'V_kV', 'd_mm', 'Flow', 'P_Set', 'Status', 'Batch_ID', 'Error_Msg']]
    df_tracker.to_csv(tracker_file, index=False)
    print(f"Task tracker initialized and saved to: {tracker_file}")
    

    batch_results = []
    final_csv_path = f"GRAND_DATABASE_FINAL_COMPLETE_{date_str}.csv"
    num_cores = mp.cpu_count() - 1

    
    with mp.Pool(num_cores) as pool:
        pbar = tqdm(total=total_tasks, desc="Overall Progress")

        for i, result in enumerate(pool.imap(worker_function, raw_tasks)):
            
            batch_results.append(result)
            pbar.update(1)

            
            if (i + 1) % batch_size == 0 or (i + 1) == total_tasks:
                batch_num = (i + 1) // batch_size

                
                successful_results = [res for res in batch_results if 'error' not in res]
                failed_results = [res for res in batch_results if 'error' in res]

                
                if successful_results:
                    temp_df = pd.DataFrame(successful_results)
                    write_header = not os.path.exists(final_csv_path)
                    temp_df.to_csv(final_csv_path, mode='a', index=False, header=write_header)

                
                completed_cids = [res['case_id'] for res in successful_results]
                if completed_cids:
                    df_tracker.loc[df_tracker['case_id'].isin(completed_cids), 'Status'] = 'Completed'
                    df_tracker.loc[df_tracker['case_id'].isin(completed_cids), 'Batch_ID'] = f"Batch_{batch_num}"

                
                for failed_res in failed_results:
                    cid = failed_res['case_id']
                    df_tracker.loc[df_tracker['case_id'] == cid, 'Status'] = 'Failed'
                    df_tracker.loc[df_tracker['case_id'] == cid, 'Error_Msg'] = failed_res['error']

                
                df_tracker.to_csv(tracker_file, index=False)

                print(f"\n[Checkpoint] Batch {batch_num} saved.")

                
                batch_results.clear()

    print(f"\nRun complete. Full dataset: {final_csv_path} | run tracker: {tracker_file}")