import os
import numpy as np
import pandas as pd
import joblib
import warnings
from scipy.optimize import root_scalar
import scipy.signal
import matplotlib as mpl


from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")





class SafeResidualModel(BaseEstimator, RegressorMixin):
    def __init__(self, n_estimators=300, max_depth=12, random_state=247):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state
        )

    def fit(self, X, y):
        self.feat_mins_ = X.min()
        self.feat_maxs_ = X.max()
        self.feat_means_ = X.mean()
        self.model.fit(X, y)
        return self

    def predict(self, X):
        X_safe = X.copy()
        if not isinstance(X_safe, pd.DataFrame):
            X_safe = pd.DataFrame(X_safe, columns=self.feat_mins_.index)

        for col in X_safe.columns:
            if col in self.feat_mins_:
                outlier_mask = (X_safe[col] < self.feat_mins_[col]) | (X_safe[col] > self.feat_maxs_[col])
                X_safe.loc[outlier_mask, col] = self.feat_means_[col]

        return self.model.predict(X_safe)






PEAK_RATIO = 0.7



class PlasmaCatalysisOptimizer:
    def __init__(self):
        print("Initializing")


warnings.filterwarnings("ignore")


PEAK_RATIO = 0.7  

mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']

mpl.rcParams['font.sans-serif'] = ['FangSong', 'SimHei', 'DejaVu Sans']
mpl.rcParams['axes.unicode_minus'] = False

mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Times New Roman'
mpl.rcParams['mathtext.it'] = 'Times New Roman:italic'
mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold'
mpl.rcParams['mathtext.default'] = 'rm'

class PlasmaCatalysisOptimizer:
    def __init__(self):


        
        self.eps_0 = 8.854e-12
        self.paschen_A = 13.5
        self.paschen_B = 297.5
        self.gamma = 0.01
        self.p_torr = 760.0
        self.targets_exp = ['Conv_CH4_exp', 'Conv_CO2_exp', 'H2', 'CO', 'C2H6', 'C2H4', 'C2H2']

        
        try:
            self.physics_brain = joblib.load("Physical_Correction_Brain.joblib")
            self.chem_base_brain = joblib.load("Enhanced_Chemistry_RF_Model.joblib")
            self.chem_residual_brain = joblib.load("Residual_RF_Model.joblib")
            print("All models loaded and ready.")
        except FileNotFoundError as e:
            print(f"❌ Model loading failed; ensure the three .joblib files exist: {e}")

    
    
    
    def _step1_theoretical_physics(self, L_mm, w0_mm, Y_mm, d_mm, eps_r, flow_sccm):
        L_m = L_mm / 1000.0
        Cg_F = (2 * np.pi * self.eps_0 * L_m) / np.log(1 + (2 * np.pi * Y_mm) / w0_mm)
        Cd_F = (2 * np.pi * self.eps_0 * eps_r * L_m) / np.log(1 + (2 * np.pi * d_mm) / (w0_mm + 2 * np.pi * Y_mm))

        gap_cm = Y_mm / 10.0
        pd_val = self.p_torr * gap_cm
        numerator = self.paschen_B * pd_val
        denominator = np.log(self.paschen_A * pd_val) - np.log(np.log(1 + 1 / self.gamma))
        Vb_V = numerator / denominator

        V_gap_mm3 = Y_mm * (w0_mm + np.pi * Y_mm) * L_mm
        t_res_s = (0.06 * V_gap_mm3) / flow_sccm if flow_sccm > 0 else 0.0

        return {
            'Theoretical_Cd_pF': Cd_F * 1e12, 'Theoretical_Cg_pF': Cg_F * 1e12,
            'Theoretical_Vb_V': Vb_V, 'discharge_gap_mm': Y_mm, 'residence_time_s': t_res_s
        }

    
    
    
    def _step2_real_physics(self, freq_kHz, volt_pp_kV, eps_r, th_dict):
        X_phys = pd.DataFrame([{
            'log_eps': np.log10(eps_r),
            'Gap_mm': th_dict['discharge_gap_mm'],
            'Frequency_kHz': freq_kHz,
            'Peak_to_peak_voltage_kV': volt_pp_kV,
            'Theoretical_Cd_pF': th_dict['Theoretical_Cd_pF']
        }])

        log_K_Vb, log_K_Cd, log_K_Cg, log_K_Vs, log_K_kp = self.physics_brain.predict(X_phys)[0]

        real_Vb = th_dict['Theoretical_Vb_V'] * (10 ** log_K_Vb)
        real_Cd = th_dict['Theoretical_Cd_pF'] * (10 ** log_K_Cd)
        real_Cg = th_dict['Theoretical_Cg_pF'] * (10 ** log_K_Cg)

        Vs_ratio_base = 0.8
        real_Vs = real_Vb * Vs_ratio_base * (10 ** log_K_Vs)


        kp_base = 1e6 * (real_Cd ** -1) + 1000 * real_Cd / (real_Cd + 1000)
        real_kp = kp_base * (10 ** log_K_kp)

        return {
            'Pred_Cd_real': real_Cd, 'Pred_Cg_real': real_Cg,
            'Pred_Vb_real': real_Vb, 'Pred_Vs_real': real_Vs, 'Pred_kp_real': real_kp
        }

    
    
    
    def _math_solver_engine(self, Va_V, f_Hz, Cd_F, Cg_F, Vb_V, Vs_V, kp_val):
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

    def _custom_reconstruct_waveforms(self, events, t_end, dt, A_volt, omega, div_ratio, Cd_F):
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

    def _get_extended_vertices_peak(self, Va_exp, Q_exp, I_cond_exp, Cd_F, Cg_F):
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
        idx_pos_peak = idx_vmin + peaks_pos[0] if len(peaks_pos) > 0 else idx_vmin + np.argmax(segment_pos)
        V_peak_pos = Va_2x[idx_pos_peak]

        next_vmin = idx_vmin if idx_vmin > idx_vmax else idx_vmin + N
        segment_neg = -I_2x[idx_vmax: next_vmin]
        peaks_neg, _ = scipy.signal.find_peaks(segment_neg, height=np.max(-I_cond_exp) * 0.05)
        idx_neg_peak = idx_vmax + peaks_neg[0] if len(peaks_neg) > 0 else idx_vmax + np.argmax(segment_neg)
        V_peak_neg = Va_2x[idx_neg_peak]

        C_cell_pF = (Cd_F * Cg_F) / (Cd_F + Cg_F) * 1e12
        Q_ext_pos = Q_min + C_cell_pF * (V_peak_pos - V_min)
        Q_ext_neg = Q_max + C_cell_pF * (V_peak_neg - V_max)

        return np.array([[V_min, Q_min], [V_peak_pos, Q_ext_pos], [V_max, Q_max], [V_peak_neg, Q_ext_neg]])

    
    
    
    def _step3_waveform_features(self, freq_kHz, volt_pp_kV, real_dict):
        Va_V = (volt_pp_kV / 2) * 1000.0
        f_Hz = freq_kHz * 1000.0
        Cd_F = real_dict['Pred_Cd_real'] * 1e-12
        Cg_F = real_dict['Pred_Cg_real'] * 1e-12
        Vb_V = real_dict['Pred_Vb_real']
        Vs_V = real_dict['Pred_Vs_real']
        kp_val = real_dict['Pred_kp_real']

        events, t_end, dt, A_volt, omega, div_ratio = self._math_solver_engine(Va_V, f_Hz, Cd_F, Cg_F, Vb_V, Vs_V,
                                                                               kp_val)
        t, Va, Vg, I = self._custom_reconstruct_waveforms(events, t_end, dt, A_volt, omega, div_ratio, Cd_F)

        pts_per_cycle = int(np.round((1.0 / f_Hz) / dt))
        idx_1c = slice(-pts_per_cycle - 1, -1)
        Va_ss, Vg_ss, I_ss = Va[idx_1c], Vg[idx_1c], I[idx_1c]
        Q_cell_ss = Cd_F * (Va_ss - Vg_ss)

        
        
        
        
        P_integral = f_Hz * np.abs(np.trapz(Q_cell_ss, Va_ss))

        
        Va_exp = Va_ss / 1000.0
        I_cond_exp = I_ss * 1000.0
        Q_exp = Q_cell_ss * 1e9
        try:
            verts = self._get_extended_vertices_peak(Va_exp, Q_exp, I_cond_exp, Cd_F, Cg_F)
            x, y = verts[:, 0], verts[:, 1]
            P_polygon = 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * f_Hz * 1e-6

            
            P_macro = max(P_integral, P_polygon)
        except Exception:
            
            P_macro = P_integral
        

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
        idx_start, idx_end = min(idx_peak, idx_trough), max(idx_peak, idx_trough)
        I_half_cycle = I_ss[idx_start:idx_end]
        peaks, _ = scipy.signal.find_peaks(np.abs(I_half_cycle), height=I_max * 0.1)
        N_pulses_half = len(peaks) if len(peaks) >= 1 else 1

        return {
            'Sim_power_weighted_Vg_kV': Vg_weighted / 1000.0,
            'Sim_mean_power_W': P_macro,
            'Sim_pulse_duty_pct': duty * 100.0,
            'Half_cycle_pulse_count_N': N_pulses_half
        }

    
    
    
    def _step4_chemical_yields(self, freq_kHz, volt_pp_kV, flow_sccm, eps_r, th_dict, real_dict, elec_dict):

        K = 2.0375253612021167
        A = 0.5291162648775433
        B = 1.0132852174194071
        C = 0.5016938502157477
        D = 1.8665646639304112
        E = 0.0314219080967658
        F = 1.0625941957969498
        G = -0.3021469941481146

        epsilon = 1e-6
        log_Cd = np.log10(real_dict['Pred_Cd_real'] + epsilon)
        log_eps = np.log10(eps_r)

        v_eff = K * (np.power(np.abs(elec_dict['Sim_power_weighted_Vg_kV']) + epsilon, A)) * \
                (np.power(np.abs(elec_dict['Sim_pulse_duty_pct']) / 100.0 + epsilon, B)) / \
                (np.power(np.abs(elec_dict['Half_cycle_pulse_count_N']) + epsilon, C))

        
        sigma_val = D * np.power(th_dict['discharge_gap_mm'] + epsilon, E) * \
                    np.power(log_eps + epsilon, F) * \
                    np.power((real_dict['Pred_Cd_real'] / real_dict['Pred_Cg_real']) + epsilon, G)



        X_base = pd.DataFrame([{
            'V_eff_kV': v_eff,
            'd_gap_mm': th_dict['discharge_gap_mm'],
            'Flow_sccm': flow_sccm,
            'P_Setpoint_W': elec_dict['Sim_mean_power_W'],
            'ratio': 0.5,
            'sigma_mm': sigma_val,
            'R_time_s': th_dict['residence_time_s']
        }])
        
        y_base_pred = self.chem_base_brain.predict(X_base)[0][:7]

        X_res_dict = {
            'log_eps': np.log10(eps_r),
            'Pred_Cd_real': real_dict['Pred_Cd_real'], 'Pred_Cg_real': real_dict['Pred_Cg_real'],
            'Voltage_kV': volt_pp_kV, 'Freq_kHz': freq_kHz, 'Gap_mm': th_dict['discharge_gap_mm'], 'Flow_sccm': flow_sccm,
            'Pred_Vb_real': real_dict['Pred_Vb_real'], 'Pred_Vs_real': real_dict['Pred_Vs_real'],
            'Pred_kp_real': real_dict['Pred_kp_real'],
            'P_sim_W': elec_dict['Sim_mean_power_W'], 'Vg_sim_kV': elec_dict['Sim_power_weighted_Vg_kV'],
            'Duty_sim': elec_dict['Sim_pulse_duty_pct']
        }
        for i, target in enumerate(self.targets_exp):
            X_res_dict[f'Base_Pred_{target}'] = y_base_pred[i]

        y_res_pred = self.chem_residual_brain.predict(pd.DataFrame([X_res_dict]))[0]
        return dict(zip(self.targets_exp, y_base_pred + y_res_pred))

    def evaluate_condition(self, L_mm, w0_mm, Y_mm, d_mm, eps_r, freq_kHz, volt_pp_kV, flow_sccm):
        th_dict = self._step1_theoretical_physics(L_mm, w0_mm, Y_mm, d_mm, eps_r, flow_sccm)
        real_dict = self._step2_real_physics(freq_kHz, volt_pp_kV, eps_r, th_dict)
        elec_dict = self._step3_waveform_features(freq_kHz, volt_pp_kV, real_dict)
        return self._step4_chemical_yields(freq_kHz, volt_pp_kV, flow_sccm, eps_r, th_dict, real_dict, elec_dict)

    
    
    
    def find_optimal_surface(self, L_mm, w0_mm, d_mm, freq_kHz, volt_pp_kV, flow_sccm,
                             gap_min=0.5, gap_max=3.0, grid_size=20):
        print(f"\nStarting scan (permittivity: 2~4000, gap: {gap_min}~{gap_max} mm)...")


        eps_array = np.logspace(np.log10(2), np.log10(3300), grid_size)
        gap_array = np.linspace(gap_min, gap_max, grid_size)

        X_eps, Y_gap = np.meshgrid(eps_array, gap_array)
        Z_CH4 = np.zeros_like(X_eps)
        Z_CO2 = np.zeros_like(X_eps)
        Z_H2 = np.zeros_like(X_eps)
        Z_CO = np.zeros_like(X_eps)  

        total_points = grid_size * grid_size
        current_point = 0

        for i in range(grid_size):
            for j in range(grid_size):
                current_point += 1
                if current_point % 50 == 0:
                    print(f"   ")

                eps_val = X_eps[i, j]
                gap_val = Y_gap[i, j]

                try:
                    yields = self.evaluate_condition(L_mm, w0_mm, gap_val, d_mm, eps_val, freq_kHz, volt_pp_kV,
                                                     flow_sccm)
                    Z_CH4[i, j] = yields['Conv_CH4_exp'] * 100
                    Z_CO2[i, j] = yields['Conv_CO2_exp'] * 100
                    Z_H2[i, j] = yields['H2'] * 100
                    Z_CO[i, j] = yields['CO'] * 100  
                except Exception as e:
                    Z_CH4[i, j], Z_CO2[i, j], Z_H2[i, j], Z_CO[i, j] = 0.0, 0.0, 0.0, 0.0

        max_idx_ch4 = np.unravel_index(np.argmax(Z_CH4, axis=None), Z_CH4.shape)
        print("\n")


        return X_eps, Y_gap, Z_CH4, Z_CO2, Z_H2, Z_CO

        
        
        
    def evaluate_condition_fixed_power(self, target_power_W, L_mm, w0_mm, Y_mm, d_mm, eps_r, freq_kHz, flow_sccm):
        



        def power_error(test_V):
            
            th_dict = self._step1_theoretical_physics(L_mm, w0_mm, Y_mm, d_mm, eps_r, flow_sccm)
            real_dict = self._step2_real_physics(freq_kHz, test_V, eps_r, th_dict)
            elec_dict = self._step3_waveform_features(freq_kHz, test_V, real_dict)
            return elec_dict['Sim_mean_power_W'] - target_power_W

        try:
            
            
            res = root_scalar(power_error, bracket=[2.0, 100.0], method='brentq', xtol=0.5)
            best_V = res.root

            
            th_dict = self._step1_theoretical_physics(L_mm, w0_mm, Y_mm, d_mm, eps_r, flow_sccm)
            real_dict = self._step2_real_physics(freq_kHz, best_V, eps_r, th_dict)
            elec_dict = self._step3_waveform_features(freq_kHz, best_V, real_dict)
            yields = self._step4_chemical_yields(freq_kHz, best_V, flow_sccm, eps_r, th_dict, real_dict, elec_dict)

            return yields, best_V
        except ValueError:
            
            return None, None

    
    
    
    def find_optimal_surface_fixed_power(self, target_power_W, L_mm, w0_mm, d_mm, freq_kHz, flow_sccm,
                                         gap_min=0.5, gap_max=3.0, grid_size=20):
        print(f"\n")


        eps_array = np.logspace(np.log10(2), np.log10(4000), grid_size)
        gap_array = np.linspace(gap_min, gap_max, grid_size)

        X_eps, Y_gap = np.meshgrid(eps_array, gap_array)
        Z_CH4 = np.zeros_like(X_eps)
        Z_CO2 = np.zeros_like(X_eps)
        Z_H2 = np.zeros_like(X_eps)
        Z_CO = np.zeros_like(X_eps)

        total_points = grid_size * grid_size
        current_point = 0

        for i in range(grid_size):
            for j in range(grid_size):
                current_point += 1
                if current_point % 20 == 0:
                    print(f"   ")

                eps_val = X_eps[i, j]
                gap_val = Y_gap[i, j]

                
                yields, matched_V = self.evaluate_condition_fixed_power(
                    target_power_W, L_mm, w0_mm, gap_val, d_mm, eps_val, freq_kHz, flow_sccm
                )

                if yields is not None:
                    Z_CH4[i, j] = yields['Conv_CH4_exp'] * 100
                    Z_CO2[i, j] = yields['Conv_CO2_exp'] * 100
                    Z_H2[i, j] = yields['H2'] * 100
                    Z_CO[i, j] = yields['CO'] * 100
                else:
                    Z_CH4[i, j], Z_CO2[i, j], Z_H2[i, j], Z_CO[i, j] = 0.0, 0.0, 0.0, 0.0

        max_idx_ch4 = np.unravel_index(np.argmax(Z_CH4, axis=None), Z_CH4.shape)
        print("\n")

        return X_eps, Y_gap, Z_CH4, Z_CO2, Z_H2, Z_CO

        
        
        
    def plot_3d_surface(self, X_eps, Y_gap, Z_CH4, Z_CO2, Z_H2, Z_CO, scale_mode='extreme', file_suffix=''):
        import matplotlib.pyplot as plt
        import matplotlib as mpl
        import scipy.ndimage



        
        mpl.rcParams['font.family'] = 'serif'
        mpl.rcParams['font.serif'] = ['Times New Roman'] + mpl.rcParams['font.serif']
        mpl.rcParams['font.sans-serif'] = ['FangSong', 'STFangsong', 'SimSun']
        mpl.rcParams['axes.unicode_minus'] = False
        mpl.rcParams['mathtext.fontset'] = 'custom'

        LABEL_FONT_SIZE = 20
        fig = plt.figure(figsize=(14, 12))

        
        if scale_mode == 'linear':
            X_plot = X_eps
            x_label = 'Relative permittivity'
            ticks_val = [2, 1000, 2000, 4000]
            ticks_x = ticks_val

        elif scale_mode == 'log':
            X_plot = np.log10(X_eps)
            x_label = 'Relative permittivity'
            ticks_val = [2, 10, 100, 1000,4000]
            ticks_x = np.log10(ticks_val)

        elif scale_mode == 'extreme':
            
            alpha = 0.7  
            X_plot = np.power(np.log10(X_eps), alpha)
            x_label = 'Relative permittivity'
            ticks_val = [2, 10, 100, 1000, 4000]
            ticks_x = np.power(np.log10(ticks_val), alpha)

        tick_labels = ['2', '10', '100', '1000', '4000']

        
        
        
        smooth_factor = 15
        X_plot_smooth = scipy.ndimage.zoom(X_plot, smooth_factor, order=1)
        Y_gap_smooth = scipy.ndimage.zoom(Y_gap, smooth_factor, order=1)
        Z_CH4_smooth = scipy.ndimage.zoom(Z_CH4, smooth_factor, order=3)
        Z_CO2_smooth = scipy.ndimage.zoom(Z_CO2, smooth_factor, order=3)
        Z_H2_smooth = scipy.ndimage.zoom(Z_H2, smooth_factor, order=3)
        Z_CO_smooth = scipy.ndimage.zoom(Z_CO, smooth_factor, order=3)
        

        
        plot_kwargs = {
            'linewidth': 0,
            'edgecolor': 'none',
            'antialiased': False,  
            'alpha': 0.95,
            'shade': False,  
            'rcount': 300,  
            'ccount': 300  
        }

        
        plot_data = [
            (Z_CH4_smooth, '$\mathrm{CH_4}$conversion ($\mathrm{\%}$)', '(a)'),
            (Z_CO2_smooth, '$\mathrm{CO_2}$conversion ($\mathrm{\%}$)', '(b)'),
            (Z_H2_smooth, '$\mathrm{H_2}$fraction ($\mathrm{\%}$)', '(c)'),
            (Z_CO_smooth, '$\mathrm{CO}$fraction ($\mathrm{\%}$)', '(d)')
        ]

        
        
        
        from matplotlib.colors import LinearSegmentedColormap

        custom_colors = [
            "#08306B",  
            "#6BAED6",  
            "#F7F7F7",  
            "#FB6A4A",  
            "#67000D"  
        ]

        
        nature_cmap = LinearSegmentedColormap.from_list("Nature_Style", custom_colors)

        
        UNIFIED_CMAP = nature_cmap
        

        
        

        for i, (Z_data, z_label, letter) in enumerate(plot_data):
            ax = fig.add_subplot(2, 2, i + 1, projection='3d')

            try:
                ax.set_box_aspect(None, zoom=0.96)
            except AttributeError:
                ax.dist = 9.5

            
            surf = ax.plot_surface(X_plot_smooth, Y_gap_smooth, Z_data, cmap=UNIFIED_CMAP, **plot_kwargs)

            ax.tick_params(axis='x', direction='in', pad=3,labelsize=12)
            ax.tick_params(axis='y', direction='in', pad=3,labelsize=12)
            ax.tick_params(axis='z', direction='in', pad=5,labelsize=12)

            ax.set_xlabel(x_label, fontname='FangSong', fontsize=LABEL_FONT_SIZE, labelpad=6)
            ax.set_ylabel('Discharge gap ($\mathrm{mm}$)', fontname='FangSong', fontsize=LABEL_FONT_SIZE, labelpad=6)
            ax.set_zlabel(z_label, fontname='FangSong', fontsize=LABEL_FONT_SIZE, labelpad=8)

            ax.set_xticks(ticks_x)
            ax.set_xticklabels(tick_labels, fontname='Times New Roman', fontsize=12)

            ax.view_init(elev=28, azim=-125)

            ax.text2D(0.02, 0.95, letter, transform=ax.transAxes, fontsize=LABEL_FONT_SIZE + 4,
                      fontname='Times New Roman')

        plt.subplots_adjust(wspace=0.05, hspace=0.1)

        
        out_name = f"constant_power_{scale_mode}{file_suffix}.png"
        print(f"Saved: constant_power_{scale_mode}{file_suffix}.png")
        plt.savefig(out_name, dpi=600,  bbox_inches='tight',pad_inches=0.5)
        


if __name__ == "__main__":
    
    optimizer = PlasmaCatalysisOptimizer()

    
    P_target = 35.0  
    freq = 8.5  
    flow = 40.0  

    
    for grid in range(4, 5):


        try:
            
            X_eps, Y_gap, Z_CH4, Z_CO2, Z_H2, Z_CO = optimizer.find_optimal_surface_fixed_power(
                target_power_W=P_target,
                L_mm=50.0, w0_mm=12.5, d_mm=2,
                freq_kHz=freq, flow_sccm=flow,
                gap_min=1, gap_max=13.0, grid_size=grid
            )

            
            my_suffix = f"_{P_target}W_{freq}kHz_{flow}sccm"

            
            optimizer.plot_3d_surface(X_eps, Y_gap, Z_CH4, Z_CO2, Z_H2, Z_CO, scale_mode='extreme',
                                      file_suffix=my_suffix)

        except Exception as e:
            
            print(f"Runtime error: {e}")


