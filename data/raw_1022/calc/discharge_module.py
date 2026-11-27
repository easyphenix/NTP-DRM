








import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import root_scalar
from scipy.special import erf

import matplotlib

matplotlib.use('Agg')

EPSILON_0 = 8.8541878128e-12


try:
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'SimSun'],
        'mathtext.fontset': 'stix',
        'axes.unicode_minus': False,
        'figure.dpi': 150,
        'axes.labelsize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 13
    })
except:
    pass


class ElectricalEngine:

    @staticmethod
    def run_time_domain_sim(cfg):
        
        d_mm = cfg['gap_m'] * 1000.0
        Va_kV = cfg['voltage_V'] / 1000.0
        f_kHz = cfg['freq_Hz'] / 1000.0
        Cd_pF = cfg['Cd_F'] * 1e12
        Cg_pF = cfg['Cg_F'] * 1e12

        
        A_mix = cfg['paschen_A']
        B_mix = cfg['paschen_B']
        gamma = cfg['gamma']
        p_atm = cfg['pressure_Pa'] / 101325.0

        d_cm = d_mm * 0.1
        pd = (p_atm * 760.0) * d_cm
        if pd <= 0: pd = 0.01

        ln_term = np.log(np.log(1.0 + 1.0 / gamma))
        denom = np.log(A_mix * pd) - ln_term
        Vb = (B_mix * pd) / denom if denom > 0 else 20000.0

        
        xc = Cd_pF / 200.0
        vs_ratio = 0.5 + (0.99 - 0.5) / (1 + xc ** 1.5)
        Vs = Vb * vs_ratio

        
        kp = 9e5 * (Cd_pF ** -1.0)

        
        A_volt = Va_kV * 1000.0
        omega = 2 * np.pi * f_kHz * 1000.0
        div_ratio = Cd_pF / (Cg_pF + Cd_pF)

        sim_cycles = 4.0
        t_end = sim_cycles / (f_kHz * 1000.0)
        dt = 1e-8

        t_curr = 0.0
        V_mem = 0.0
        events = []

        while t_curr < t_end:
            Vg = A_volt * np.sin(omega * t_curr) * div_ratio - V_mem

            if abs(Vg) >= Vb:
                pol = np.sign(Vg)
                t0 = t_curr

                def eq_W(W):
                    if W <= 0: return 1e9
                    term1 = 0.5 * kp * W ** 2 / (Cd_pF * 1e-12)
                    dV = A_volt * (np.sin(omega * (t0 + W)) - np.sin(omega * t0))
                    return term1 - dV * div_ratio / pol - (Vb - Vs)

                try:
                    W = root_scalar(eq_W, bracket=[1e-9, 50e-6], method='brentq').root
                except:
                    W = 1e-9

                Q = 0.5 * kp * W ** 2
                events.append({'type': 'discharge', 't0': t0, 'W': W, 'Q': pol * Q, 'Vm_start': V_mem})
                V_mem += (pol * Q) / (Cd_pF * 1e-12)
                t_curr += W
            else:
                t_curr += dt

        return events, t_end, dt, A_volt, omega, div_ratio, Cd_pF, kp

    @staticmethod
    def reconstruct_waveforms(events, t_end, dt, A, omega, div_ratio, Cd_pF, kp):
        t_eval = np.arange(0, t_end, dt)
        Vg_arr = np.zeros_like(t_eval)
        I_arr = np.zeros_like(t_eval)
        Va_arr = A * np.sin(omega * t_eval)

        idx = 0
        Cd_F = Cd_pF * 1e-12

        for i, t in enumerate(t_eval):
            if idx < len(events):
                curr = events[idx]
                if t > curr.get('t0', 0) + curr.get('W', 0) and idx < len(events) - 1:
                    idx += 1
                    curr = events[idx]

            if idx >= len(events): break
            curr = events[idx]

            if curr['type'] == 'recharge' or t < curr['t0']:
                Vm_curr = curr['Vm_start'] if curr['type'] == 'discharge' else 0
                Vg_arr[i] = Va_arr[i] * div_ratio - Vm_curr
            else:
                tr = t - curr['t0']
                W = curr['W']
                if tr <= W and tr >= 0:
                    pol = np.sign(curr['Q'])
                    H = kp * W
                    t_peak = 0.2 * W
                    if tr < t_peak:
                        I_arr[i] = pol * H * (tr / t_peak)
                    else:
                        denom = W - t_peak
                        I_arr[i] = pol * H * (1 - (tr - t_peak) / denom) if denom > 0 else 0

                    q_frac = (tr / W)
                    vm_inst = curr['Vm_start'] + (curr['Q'] / Cd_F) * q_frac
                    Vg_arr[i] = Va_arr[i] * div_ratio - vm_inst

        return t_eval, Va_arr, Vg_arr, I_arr

    @staticmethod
    def process_results(t_eval, Va_arr, Vg_arr, I_arr, events, t_end):
        P_inst = Vg_arr * I_arr
        P_avg = np.mean(P_inst)
        valid = np.abs(P_inst) > (np.max(np.abs(P_inst)) * 0.01)
        if np.sum(valid) > 0:
            V_active = np.sum(np.abs(Vg_arr[valid]) * np.abs(P_inst[valid])) / np.sum(np.abs(P_inst[valid]))
            I_pulse = np.sum(np.abs(I_arr[valid]) * np.abs(P_inst[valid])) / np.sum(np.abs(P_inst[valid]))
        else:
            V_active, I_pulse = 0.0, 0.0

        discharge_widths = [e['W'] for e in events if e['type'] == 'discharge']
        W_avg = np.mean(discharge_widths) if discharge_widths else 0.0
        duty_cycle = len(discharge_widths) * W_avg / t_end
        return P_avg, V_active, I_pulse, duty_cycle

    @staticmethod
    def reconstruct_spatial_field(V_eff, I_eff, d_m, E_bulk_target, cathode_ratio=0.8):
        



        if I_eff < 1e-9: I_eff = 1e-9

        
        wc_mm = 0.5 * np.sqrt(0.1 / I_eff)
        d_mm = d_m * 1000.0
        wc_mm = np.clip(wc_mm, 0.05, d_mm * 0.45)

        wc = wc_mm * 1e-3
        wa = wc * 1.5
        sig1 = wc / 2.5
        sig2 = wa / 2.5

        
        mu1 = 0.5 * sig1  
        mu2 = d_m + sig2  

        
        
        V_base_target = E_bulk_target * d_m

        
        
        V_base_actual = min(V_base_target, V_eff * 0.95)

        
        E_bulk_actual = V_base_actual / d_m

        
        V_excess = V_eff - V_base_actual

        
        x_points = np.linspace(0, d_m, 200)

        def gaussian(x, mu, sigma, A):
            return A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

        def integrated_area_unit_A(mu, sigma):
            s2 = sigma * np.sqrt(2)
            term_d = erf((d_m - mu) / s2)
            term_0 = erf((0.0 - mu) / s2)
            return sigma * np.sqrt(np.pi / 2) * (term_d - term_0)

        Area_1 = V_excess * cathode_ratio
        Area_2 = V_excess * (1.0 - cathode_ratio)

        Unit_Area_1 = integrated_area_unit_A(mu1, sig1)
        Unit_Area_2 = integrated_area_unit_A(mu2, sig2)

        A1 = Area_1 / (Unit_Area_1 + 1e-12)
        A2 = Area_2 / (Unit_Area_2 + 1e-12)

        
        term_c = gaussian(x_points, mu1, sig1, A1)
        term_a = gaussian(x_points, mu2, sig2, A2)
        E_points = term_c + term_a + E_bulk_actual

        
        geom_params = {
            'amp_L': A1,
            'amp_R': A2,
            "sigma_L": sig1,  
            "sigma_R": sig2,  
            "mu_L": mu1,  
            "mu_R": mu2,  
            "E_base": E_bulk_actual,  
            "sheath_width": wc  
        }

        return x_points, E_points, geom_params


def save_discharge_plots(state, t, Va, Vg, I, x_space, E_space, P_avg, V_eff):
    if not state.run_id: state.generate_run_id()
    folder = os.path.dirname(state.paths['config_path']) if state.paths['config_path'] else \
        os.path.join("dataset", state.timestamp.split()[0].replace("-", ""), state.run_id)
    os.makedirs(folder, exist_ok=True)
    save_path = os.path.join(folder, "discharge_waveforms.png")

    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.2])

    
    ax1 = fig.add_subplot(gs[0, 0])
    mask = (t > t[-1] * 0.5)
    t_plot = t[mask] * 1e6
    ax1.plot(t_plot, Va[mask] / 1000, 'k:', label='$V_{applied}$', alpha=0.6)
    ax1.plot(t_plot, Vg[mask] / 1000, 'b-', label='$V_{gap}$', lw=1.5)
    ax1.set_ylabel('Voltage (kV)')
    ax1.legend()
    ax1.set_title("Voltage Waveforms")

    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t_plot, I[mask], 'r-', lw=1.2)
    ax2.set_ylabel('Current (A)')
    ax2.set_title(f"Current Waveform (I_eff={state.discharge_result['current_effective']:.4f}A)")

    
    ax3 = fig.add_subplot(gs[1, 0])
    P_inst = Vg * I
    ax3.plot(t_plot, P_inst[mask], 'purple', lw=1)
    ax3.axhline(P_avg, color='orange', ls='--', label=f'Avg: {P_avg:.2f} W')
    ax3.set_ylabel('Power (W)')
    ax3.legend()
    ax3.set_title("Instantaneous Power")

    
    ax4 = fig.add_subplot(gs[1, 1])
    Cd_F = state.config['dielectric_params']['capacitance']
    Q = (Va - Vg) * Cd_F
    ax4.plot(Va[mask] / 1000, Q[mask] * 1e9, 'g-', lw=1.5)
    ax4.set_xlabel('$V_{a}$ (kV)')
    ax4.set_ylabel('Charge (nC)')
    ax4.set_title("Lissajous Figure")

    
    ax5 = fig.add_subplot(gs[2, :])
    ax5.plot(x_space * 1000, E_space / 1e5, 'k-', lw=2)
    ax5.fill_between(x_space * 1000, E_space / 1e5, color='red', alpha=0.1)
    ax5.set_xlabel('Position (mm)')
    ax5.set_ylabel('E-Field (kV/cm)')
    ax5.set_title(f"Spatial Field (V_eff={V_eff:.0f}V)")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    print(f"   [Plot] Saved to {save_path}")


def calculate_discharge_metrics(state):
    engine_cfg = {
        'gap_m': state.config['geometry_params']['gap_width'],
        'voltage_V': state.config['power_params']['voltage_peak'],
        'freq_Hz': state.config['power_params']['frequency'],
        'Cd_F': state.config['dielectric_params']['capacitance'],
        'Cg_F': state.config['gas_params']['gas_capacitance'],
        'pressure_Pa': state.config['operating_params']['pressure_inlet'],
        'paschen_A': state.config['gas_params']['breakdown_params']['A_mix'],
        'paschen_B': state.config['gas_params']['breakdown_params']['B_mix'],
        'gamma': state.config['gas_params']['breakdown_params']['gamma_se']
    }

    events, t_end, dt, A, omega, div, Cd_pF, kp = ElectricalEngine.run_time_domain_sim(engine_cfg)
    is_ignited = len([e for e in events if e['type'] == 'discharge']) > 0

    if is_ignited:
        t, Va, Vg, I = ElectricalEngine.reconstruct_waveforms(events, t_end, dt, A, omega, div, Cd_pF, kp)
        P_avg, V_eff, I_eff, duty = ElectricalEngine.process_results(t, Va, Vg, I, events, t_end)

        
        p_torr = engine_cfg['pressure_Pa'] / 133.32
        E_base_target = engine_cfg['paschen_B'] * p_torr * 100.0 * 0.3

        c_ratio = state.config['geometry_params'].get('cathode_drop_ratio', 0.2)

        x_arr, E_arr, geom_params= ElectricalEngine.reconstruct_spatial_field(
            V_eff, I_eff, engine_cfg['gap_m'], E_base_target, cathode_ratio=c_ratio
        )

        spatial_data = {"x_mm": (x_arr * 1000.0).tolist(), "E_field_V_m": E_arr.tolist()}

        state.discharge_result = {
            "is_ignited": True,
            "power_average": P_avg,
            "voltage_effective": V_eff,
            "current_effective": I_eff,
            "duty_cycle": duty,
            "spatial_params": geom_params,  
            "spatial_profile": spatial_data
        }
        print(f"   [Physics] Ignited! P={P_avg:.2f}W, V_eff={V_eff:.0f}V")

        try:
            save_discharge_plots(state, t, Va, Vg, I, x_arr, E_arr, P_avg, V_eff)
        except Exception as e:
            print(f"   [Plot Warning] {e}")

    else:
        state.discharge_result = {"is_ignited": False, "power_average": 0.0, "spatial_profile": None}
        print(f"   [Physics] Not Ignited.")

    return state