import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar
import scipy.signal  
import os




PEAK_RATIO = 0.7  
ENABLE_PLOTTING = 0  
SAVE_PLOTS = 0  
OUTPUT_FILE = "master_all_params_predictions_with_sim_features.csv"





def math_solver_engine(Va_V, f_Hz, Cd_F, Cg_F, Vb_V, Vs_V, kp_val):
    
    A_volt = Va_V
    omega = 2 * np.pi * f_Hz
    div_ratio = Cd_F / (Cg_F + Cd_F)
    sim_cycles = 4.0
    t_end = sim_cycles / f_Hz
    dt = 1e-8
    t_curr = 0.0
    V_mem = 0.0
    events = []

    while t_curr < t_end:
        Vg = A_volt * np.sin(omega * t_curr) * div_ratio - V_mem
        if abs(Vg) >= Vb_V:
            pol = np.sign(Vg)
            t0 = t_curr

            def eq_W(W):
                if W <= 0: return 1e9
                term1 = (0.5 * kp_val * W ** 2) / Cd_F
                dV = A_volt * (np.sin(omega * (t0 + W)) - np.sin(omega * t0))
                return term1 - dV * div_ratio / pol - (Vb_V - Vs_V)

            try:
                W = root_scalar(eq_W, bracket=[1e-9, 50e-6], method='brentq').root
            except:
                W = 1e-9
            Q = 0.5 * kp_val * W ** 2
            events.append({'type': 'discharge', 't0': t0, 'W': W, 'Q': pol * Q, 'Vm_start': V_mem})
            V_mem += (pol * Q) / Cd_F
            t_curr += W
        else:
            t_curr += dt
    return events, t_end, dt, A_volt, omega, div_ratio


def custom_reconstruct_waveforms(events, t_end, dt, A_volt, omega, div_ratio, Cd_F):
    
    t = np.arange(0, t_end, dt)
    Va = A_volt * np.sin(omega * t)
    Vg = Va * div_ratio
    I = np.zeros_like(t)
    Vm_current = 0.0
    event_idx = 0
    num_events = len(events)

    for i, current_time in enumerate(t):
        if event_idx < num_events:
            ev = events[event_idx]
            if current_time >= ev['t0'] + ev['W']:
                Vm_current = ev['Vm_start'] + ev['Q'] / Cd_F
                event_idx += 1
            elif current_time >= ev['t0']:
                dt_event = current_time - ev['t0']
                I_max = (2.0 * ev['Q']) / ev['W']
                t_peak = PEAK_RATIO * ev['W']
                if dt_event <= t_peak:
                    I[i] = I_max * (dt_event / t_peak)
                else:
                    I[i] = I_max * (ev['W'] - dt_event) / ((1.0 - PEAK_RATIO) * ev['W'])

                
                delta_Q = (ev['Q'] / ev['W']) * dt_event
                Vm_current = ev['Vm_start'] + delta_Q / Cd_F
        Vg[i] -= Vm_current
    return t, Va, Vg, I





def get_extended_vertices_peak(Va_exp, Q_exp, I_cond_exp, Cd_F, Cg_F):
    N = len(Va_exp)
    Va_2x = np.concatenate((Va_exp, Va_exp, Va_exp))
    Q_2x = np.concatenate((Q_exp, Q_exp, Q_exp))
    I_2x = np.concatenate((I_cond_exp, I_cond_exp, I_cond_exp))

    idx_vmin = np.argmin(Va_2x[N: 2 * N]) + N
    idx_vmax = np.argmax(Va_2x[N: 2 * N]) + N

    V_min, Q_min = Va_2x[idx_vmin], Q_2x[idx_vmin]
    V_max, Q_max = Va_2x[idx_vmax], Q_2x[idx_vmax]

    next_vmax = idx_vmax if idx_vmax > idx_vmin else idx_vmax + N
    segment_pos = I_2x[idx_vmin: next_vmax]
    peaks_pos, _ = scipy.signal.find_peaks(segment_pos, height=np.max(I_cond_exp) * 0.05)
    if len(peaks_pos) > 0:
        idx_pos_peak = idx_vmin + peaks_pos[0]
    else:
        idx_pos_peak = idx_vmin + np.argmax(segment_pos)
    V_peak_pos = Va_2x[idx_pos_peak]

    next_vmin = idx_vmin if idx_vmin > idx_vmax else idx_vmin + N
    segment_neg = -I_2x[idx_vmax: next_vmin]
    peaks_neg, _ = scipy.signal.find_peaks(segment_neg, height=np.max(-I_cond_exp) * 0.05)
    if len(peaks_neg) > 0:
        idx_neg_peak = idx_vmax + peaks_neg[0]
    else:
        idx_neg_peak = idx_vmax + np.argmax(segment_neg)
    V_peak_neg = Va_2x[idx_neg_peak]

    C_cell_pF = (Cd_F * Cg_F) / (Cd_F + Cg_F) * 1e12

    Q_ext_pos = Q_min + C_cell_pF * (V_peak_pos - V_min)
    Q_ext_neg = Q_max + C_cell_pF * (V_peak_neg - V_max)

    return np.array([[V_min, Q_min], [V_peak_pos, Q_ext_pos], [V_max, Q_max], [V_peak_neg, Q_ext_neg]])





def process_and_extract(row):
    
    Va_V = (row['Peak_to_peak_voltage_kV'] / 2) * 1000.0
    f_Hz = row['Frequency_kHz'] * 1000.0
    Cd_F = row['Pred_Cd_real'] * 1e-12
    Cg_F = row['Pred_Cg_real'] * 1e-12
    Vb_V = row['Pred_Vb_real']
    Vs_V = row['Pred_Vs_real']
    kp_val = row['Pred_kp_real']

    
    events, t_end, dt, A_volt, omega, div_ratio = math_solver_engine(
        Va_V, f_Hz, Cd_F, Cg_F, Vb_V, Vs_V, kp_val
    )
    t, Va, Vg, I = custom_reconstruct_waveforms(events, t_end, dt, A_volt, omega, div_ratio, Cd_F)

    
    pts_per_cycle = int(np.round((1.0 / f_Hz) / dt))
    idx_1c = slice(-pts_per_cycle - 1, -1)
    Va_ss, Vg_ss, I_ss = Va[idx_1c], Vg[idx_1c], I[idx_1c]
    Q_cell_ss = Cd_F * (Va_ss - Vg_ss)

    
    
    
    Va_exp = Va_ss / 1000.0
    I_cond_exp = I_ss * 1000.0
    Q_exp = Q_cell_ss * 1e9

    try:
        verts = get_extended_vertices_peak(Va_exp, Q_exp, I_cond_exp, Cd_F, Cg_F)
        x = verts[:, 0]
        y = verts[:, 1]
        P_macro = 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * f_Hz * 1e-6
    except Exception as e:
        
        P_macro = f_Hz * np.abs(np.trapz(Q_cell_ss, Va_ss))
    

    
    P_gap_t = np.abs(Vg_ss * I_ss)
    sum_P = np.sum(P_gap_t)
    if sum_P > 0:
        Vg_weighted = np.sum(np.abs(Vg_ss) * P_gap_t) / sum_P
        I_weighted = np.sum(np.abs(I_ss) * P_gap_t) / sum_P
    else:
        Vg_weighted, I_weighted = 0.0, 0.0

    
    I_max = np.max(np.abs(I_ss))
    duty = np.sum(np.abs(I_ss) > (I_max * 1e-3)) / len(I_ss) if I_max > 0 else 0.0

    
    
    
    
    idx_peak = np.argmax(Va_ss)
    idx_trough = np.argmin(Va_ss)

    
    idx_start = min(idx_peak, idx_trough)
    idx_end = max(idx_peak, idx_trough)

    
    I_half_cycle = I_ss[idx_start:idx_end]

    
    
    threshold = I_max * 0.1
    peaks, _ = scipy.signal.find_peaks(np.abs(I_half_cycle), height=threshold)

    N_pulses_half = len(peaks)
    if N_pulses_half < 1:
        N_pulses_half = 1  

    
    
    gamma = 0.1
    pulse_penalty = 1.0 / (N_pulses_half ** gamma)

    
    V_chem_eff = (Vg_weighted / 1000.0) * pulse_penalty * duty
    



    
    if ENABLE_PLOTTING:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(Va_ss / 1000, Q_cell_ss * 1e9, color='blue')
        ax1.set_title(f"Lissajous - {row.get('ID', 'Test')}")
        ax1.set_xlabel("Va (kV)");
        ax1.set_ylabel("Q (nC)")

        ax2.plot(t[idx_1c] * 1e3, Vg_ss / 1000, label='Vg (Gap)')
        ax2.set_ylabel("Voltage (kV)")
        ax2_tw = ax2.twinx()
        ax2_tw.plot(t[idx_1c] * 1e3, I_ss * 1000, color='red', alpha=0.6, label='Current')
        ax2_tw.set_ylabel("Current (mA)")
        ax2.set_title("Waveforms (Steady State)")
        plt.tight_layout()
        plt.show()

    return {
        'Sim_power_weighted_Vg_kV': Vg_weighted / 1000.0,
        'Sim_power_weighted_I_mA': I_weighted * 1000.0,
        'Sim_pulse_duty_pct': duty * 100.0,
        'Sim_mean_power_W': P_macro,
        'Half_cycle_pulse_count_N': N_pulses_half,  
        'Pulse_Penalty': pulse_penalty,
        'V_chem_eff_kV': V_chem_eff  
    }





if __name__ == "__main__":
    
    input_csv = "master_all_params_predictions.csv"
    print(f"Reading preprocessed table: {input_csv}")

    try:
        df = pd.read_csv(input_csv)
        results = []

        print("🚀 Reconstructing discharge waveforms...")
        for i, row in df.iterrows():
            print(f"▶ Progress [{i + 1}/{len(df)}]: {row.get('ID', i)} ...", end="\r")
            metrics = process_and_extract(row)
            results.append(metrics)

        
        df_res = pd.concat([df, pd.DataFrame(results)], axis=1)
        df_res.to_csv(OUTPUT_FILE, index=False, encoding='utf_8_sig')
        print(f"\nAll simulated features extracted and saved to: {OUTPUT_FILE}")

    except Exception as e:
        print(f"\n❌ Error: {e}")