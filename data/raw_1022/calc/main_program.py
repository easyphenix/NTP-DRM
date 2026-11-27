

import pandas as pd
import numpy as np
import os
import traceback  
from simulation_state import SimulationState
import material_db
import discharge_module
import plasma_module
import reaction_module
import json
import yaml

import reaction_mapping



class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


EPSILON_0 = 8.8541878128e-12   


def read_gas_composition(row):  
    raw_dict = {}
    total = 0.0
    for col_name in row.index:
        if str(col_name).startswith("Gas_"):
            species = col_name.split("_", 1)[1]
            val = row[col_name]
            if pd.isna(val) or val <= 0:
                continue
            raw_dict[species] = float(val)
            total += float(val)
    if total <= 0:
        raise ValueError("No gas composition found (sum <= 0). Please fill 'Gas_XX' columns.")
    return {k: v / total for k, v in raw_dict.items()}

def create_template_excel(filename):
    
    base_data = {
        'Run_Enabled': [True, True],
        'Voltage_kV': [15.0, 10.0],
        'Freq_kHz': [10.0, 20.0],
    }

    gas_cols = {}
    known_gases = material_db.GAS_DB.keys()
    for gas in known_gases:
        col_name = f"Gas_{gas}"
        if gas == 'CH4':
            vals = [0.5, 0.3]
        elif gas == 'CO2':
            vals = [0.5, 0.3]
        elif gas == 'Ar':
            vals = [0.0, 0.4]
        else:
            vals = [0.0, 0.0]
        gas_cols[col_name] = vals

    other_data = {
        'Dielectric_Material': ['Quartz', 'Alumina'],
        'Dielectric_Thick_mm': [1.0, 0.5],
        'Length_mm': [100.0, 100.0],
        'Gap_mm': [2.0, 1.0],
        'Inner_Perimeter_Width_mm': [50.0, 12.56],
        'Inner_Curvature_mm': [0.0, 500.0],
        'Flow_SCCM': [40, 20],
        'Temperature_K' : [300, 300],
        'Pressure_kPa': [101.3, 101.3]
    }
    final_data = {**base_data, **gas_cols, **other_data}
    df = pd.DataFrame(final_data)
    df.to_excel(filename, index=False)
    print(f"✅ Created NEW template: {filename}")

def initialize_simulation_state(row):   
    state = SimulationState()

    
    L = row['Length_mm'] / 1000.0
    gap = row['Gap_mm'] / 1000.0
    if 'Inner_Curvature_mm' in row and pd.notna(row['Inner_Curvature_mm']):
        curvature = float(row['Inner_Curvature_mm']) * 1000.0
    else:
        curvature = 0.0
    if curvature > 0:
        p_in = 2 * np.pi / curvature
    else:
        if 'Inner_Perimeter_Width_mm' in row and pd.notna(row['Inner_Perimeter_Width_mm']):
            p_in = float(row['Inner_Perimeter_Width_mm']) / 1000.0
        else:
            p_in = 25.13 / 1000.0

    
    p_out = p_in * (1.0 + curvature * gap)
    area_inner = p_in * L
    area_outer = p_out * L
    vol = area_inner * gap * (1.0 + 0.5 * curvature * gap)

    
    gas_comp = read_gas_composition(row)

    mix_permittivity = 0.0
    mix_paschen_a = 0.0
    mix_paschen_b = 0.0
    ionization_energies = {}

    for species, frac in gas_comp.items():
        props = material_db.get_gas_props(species)
        mix_permittivity += props['relative_permittivity'] * frac
        mix_paschen_a += props['paschen_a'] * frac
        mix_paschen_b += props['paschen_b'] * frac
        ionization_energies[species] = props['ionization_energy']

    eps_gas = EPSILON_0 * mix_permittivity
    d_thick = row['Dielectric_Thick_mm'] / 1000.0
    mat_props = material_db.get_dielectric_props(row['Dielectric_Material'])
    eps_diel = EPSILON_0 * mat_props['relative_permittivity']

    if curvature == 0:  
        geo_mode = "Planar"
        c_gas = (eps_gas * area_inner) / gap
        c_diel = (eps_diel * area_outer) / d_thick
    else:  
        geo_mode = "Cylindrical"
        r_g_in = 1.0 / curvature
        r_g_out = r_g_in + gap
        c_gas = (2 * np.pi * eps_gas * L) / np.log(r_g_out / r_g_in)
        r_d_in = r_g_out
        r_d_out = r_d_in + d_thick
        c_diel = (2 * np.pi * eps_diel * L) / np.log(r_d_out / r_d_in)

    
    voltage = row['Voltage_kV'] * 1000.0
    freq = row['Freq_kHz'] * 1000.0
    p_inlet = row['Pressure_kPa'] * 1000.0
    flow_sccm = row['Flow_SCCM']

    flow_m3s = (flow_sccm * 1e-6) / 60.0
    res_time = vol / flow_m3s if flow_m3s > 0 else 0.0
    chunk_duration = res_time / state.config['model_params']['coupledloop_params']['n_coupling']

    state.config['power_params'] = {
        "voltage_peak": voltage, "frequency": freq, "waveform_type": "sine"
    }
    state.config['geometry_params'] = {
        "length": L, "gap_width": gap, "perimeter_inner": p_in,
        "surface_curvature": curvature, "discharge_volume": vol,
        "perimeter_outer": p_out, "area_inner": area_inner, "area_outer": area_outer,
        "mode": geo_mode, "heat_transfer_area": area_outer
    }
    state.config['gas_params'] = {
        "composition": gas_comp,
        "relative_permittivities": {k: material_db.get_gas_props(k)['relative_permittivity'] for k in gas_comp},
        "gas_capacitance": c_gas,
        "ionization_energies": ionization_energies,
        "breakdown_params": {"A_mix": mix_paschen_a, "B_mix": mix_paschen_b, "gamma_se": mat_props['gamma_se']}
    }
    state.config['dielectric_params'] = {
        "material_name": row['Dielectric_Material'],
        "relative_permittivity": mat_props['relative_permittivity'],
        "thickness": d_thick, "capacitance": c_diel
    }
    state.config['operating_params'] = {
        "flow_rate_sccm": flow_sccm, "pressure_inlet": p_inlet,
        "temp_inlet": 300.0, "residence_time": res_time,"temp_current": 300.0,         
        "pressure_current": p_inlet    
    }
    state.config['model_params']['coupledloop_params']['chunk_duration'] = chunk_duration
    state.generate_run_id()
    return state

def run_batch_simulation(excel_path="experiment_list.xlsx"):
    if not os.path.exists(excel_path):
        create_template_excel(excel_path)
        print("⚠️ Template created. Please edit the Excel file and run again.")
        return

    print(f"📂 Reading {excel_path}...")
    df = pd.read_excel(excel_path)

    for idx, row in df.iterrows():
        if not row.get('Run_Enabled', True): continue
        print(f"\n👉 Processing Row {idx + 1}...")

        try:
            
            state = initialize_simulation_state(row)
            print(f"   [Step 1] Init ID: {state.run_id}")

            
            print(f"   [Step 2] Running Discharge Model...")
            state = discharge_module.calculate_discharge_metrics(state)

            
            if not state.discharge_result['is_ignited']:
                print("   ⚠️  WARNING: Reactor did not ignite! Plasma and Chemistry will be skipped in future steps.")
            else:
                print(f"       [Discharge] Done.")
                
                print(f"   [Step 3] Starting Coupled Loop (Plasma Physics <-> Chemistry)...")







                
                
                
                import time
                import json
                from dataclasses import asdict

                
                current_date_str = time.strftime("%Y%m%d")

                
                run_dir = os.path.join("dataset", current_date_str, state.run_id)

                
                snapshot_dir = os.path.join(run_dir, "snapshot")

                
                if not os.path.exists(snapshot_dir):
                    os.makedirs(snapshot_dir, exist_ok=True)

                print(f"      📂 Output Dir: {run_dir}")


                print(f"      Time: {state.config['operating_params']['residence_time']:.4f}s | Steps: {state.config['model_params']['coupledloop_params']['n_coupling']} | Chunk: {state.config['model_params']['coupledloop_params']['chunk_duration']:.5f}s")






                
                full_history = []  

                for step in range(state.config['model_params']['coupledloop_params']['n_coupling']):
                    current_sim_time = step * state.config['model_params']['coupledloop_params']['chunk_duration']

                    
                    print(f"   Running Plasma Model...")
                    state = plasma_module.calculate_kinetics(state)

                    print(f"       [Plasma] Done.")

                    
                    
                    
                    
                    

                    
                    
                    
                    state = reaction_mapping.map_reaction_names(state)

                    
                    
                    
                    state = reaction_mapping.append_electron_arrhenius_rates(state)

                    
                    
                    
                    
                    

                    
                    
                    

                    
                    base_mech_file = "MECH_DRM_TEMP.yaml"
                    temp_mech_path = os.path.join(run_dir, f"mech_step_{step}.yaml")

                    
                    actual_mech_path = reaction_mapping.generate_mechanism_yaml(
                        state,
                        base_yaml_path=base_mech_file,
                        output_yaml_path=temp_mech_path,
                        print_output=1
                    )

                    
                    state.config['model_params']['coupledloop_params']['temp_mech_path'] = actual_mech_path

                    
                    
                    
                    

                    
                    

                    try:
                        print(f"   Running Reaction Model...")
                        state, chunk_data = reaction_module.run_chunk(state, global_start_time=current_sim_time)

                        full_history.extend(chunk_data)
                        current_T = state.config['operating_params']['temp_current']
                        print(f"      Step {step + 1}/{state.config['model_params']['coupledloop_params']['n_coupling']} | T={state.config['operating_params']['temp_current']:.1f}K") 

                    except Exception as e:
                        print(f"      ❌ Error at step {step}: {e}")
                        traceback.print_exc()
                        break  


                    
                    
                    
                    
                    
                    
                    
                    try:
                        
                        snapshot_filename = f"state_{step + 1}.json"
                        snapshot_path = os.path.join(snapshot_dir, snapshot_filename)

                        with open(snapshot_path, 'w', encoding='utf-8') as f:
                            json.dump(asdict(state), f, indent=4, cls=NumpyEncoder, ensure_ascii=False)

                        
                        
                    except Exception as save_e:
                        print(f"      ⚠️ Snapshot failed: {save_e}")




                    
                    
                    
                    




                print("\n      Loop Finished.")
                
                
                

                
                if full_history:
                    
                    history_df = pd.DataFrame(full_history)

                    
                    cols = list(history_df.columns)
                    priorities = ['Time (s)', 'Temperature (K)', 'Pressure (Pa)', 'Heat_In_Watt']
                    existing_prio = [c for c in priorities if c in cols]
                    others = [c for c in cols if c not in existing_prio]
                    history_df = history_df[existing_prio + others]

                    
                    csv_path = os.path.join(run_dir, "simulation_time_series.csv")

                    
                    history_df.to_csv(csv_path, index=False)
                    print(f"   💾 [Result] Time series saved to: {csv_path}")
                else:
                    print("   ⚠️ No history data collected!")

                
                
                
                state.save(base_folder="dataset")

                
                if 'csv_path' in locals():
                    print(f"   💾 [Result] Config saved to: {csv_path}")
                else:
                    print(f"   ⚠️ Config saved, but CSV path is undefined (Simulation failed early).")

        except Exception as e:
            print(f"❌ Error Row {idx + 1}: {e}")
            traceback.print_exc()  


if __name__ == "__main__":
    run_batch_simulation()

