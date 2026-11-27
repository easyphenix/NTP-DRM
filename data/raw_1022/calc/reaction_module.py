
import cantera as ct
import os
import math


def run_chunk(state, global_start_time=0.0):

    
    if not os.path.exists(state.config['model_params']['coupledloop_params']['temp_mech_path']):
        print(f"❌ Error: mechanism file missing: {state.config['model_params']['coupledloop_params']['temp_mech_path']}")
        return state, []

    T_curr = state.config['operating_params']['temp_current']
    P_curr = state.config['operating_params']['pressure_current']
    X_curr = state.config['gas_params']['composition']

    try:
        gas = ct.Solution(state.config['model_params']['coupledloop_params']['temp_mech_path'])
        gas.TPX = T_curr, P_curr, X_curr
    except Exception as e:
        print(f"❌ Cantera Load Error: {e}")
        return state, []

    
    r = ct.IdealGasConstPressureReactor(gas, energy='off')
    sim = ct.ReactorNet([r])

    
    num_substeps = int(math.ceil(state.config['model_params']['coupledloop_params']['chunk_duration'] / state.config['model_params']['coupledloop_params']['dt_internal']))
    actual_dt = state.config['model_params']['coupledloop_params']['chunk_duration'] / num_substeps

    
    P_avg = state.discharge_result['power_average']
    heating_ratio = state.plasma_data.get('heating_ratio', 0.5)

    
    h_coeff = state.plasma_data.get('heat_transfer_coeff', 20.0)  
    T_wall = state.plasma_data.get('wall_temperature', 300.0)  
    area_heat = state.config['geometry_params'].get('heat_transfer_area', 0.01)  
    vol = state.config['geometry_params']['discharge_volume']

    chunk_history = []
    current_sim_time = 0.0

    
    for i in range(num_substeps):
        
        current_sim_time += actual_dt
        sim.advance(current_sim_time)

        
        rho = gas.density
        cp = gas.cp_mass
        mass = rho * vol
        T_gas = gas.T  

        dT = 0.0
        if mass > 0 and cp > 0:
            
            
            Q_in = P_avg * heating_ratio * actual_dt

            
            
            Q_out = h_coeff * area_heat * (T_gas - T_wall) * actual_dt

            
            Q_net = Q_in - Q_out

            
            dT = Q_net / (mass * cp)

        
        T_new = T_gas + dT

        
        

        gas.TP = T_new, P_curr

        
        step_record = {
            "Time (s)": global_start_time + current_sim_time,
            "Temperature (K)": T_new,
            "Pressure (Pa)": P_curr,
            "Heat_In_Watt": P_avg * heating_ratio,  
            "Heat_Out_Watt": h_coeff * area_heat * (T_gas - T_wall)  
        }
        step_record.update(dict(zip(gas.species_names, gas.X)))
        chunk_history.append(step_record)


    
    state.config['operating_params']['temp_current'] = gas.T
    state.config['gas_params']['composition'] = dict(zip(gas.species_names, gas.X))

    return state, chunk_history