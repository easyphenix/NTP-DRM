


import numpy as np
import os
import time
import pandas as pd
import scipy.constants as co
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import logging


import matplotlib

matplotlib.use('Agg')


logging.basicConfig(level=logging.ERROR)
np.seterr(all='ignore')


try:
    from bolos import grid, solver
    from bolos.parser import parse
    HAS_BOLOS = True
except ImportError:
    HAS_BOLOS = False
    print("⚠️ [Plasma] 'bolos' library not found! Calculations will be skipped.")






BOLOS_TARGET_SPECIES = [
    "CH4", "CO2", "CO", "H2", "AR",
    "C2H6", "C2H4", "C2H2", "C3H8", "N2"
]



def calculate_bolos_batch(en_list, composition, gas_temp, cross_section_file):
    if not HAS_BOLOS: return None, None

    
    try:
        with open(cross_section_file, "r", encoding='utf-8') as f:
            parsed_data = parse(f)
        raw_processes = list(parsed_data.values()) if isinstance(parsed_data, dict) else parsed_data

        clean_processes_dicts = []
        for p in raw_processes:
            p_dict = p.__dict__.copy() if not isinstance(p, dict) else p.copy()
            if 'data' in p_dict and isinstance(p_dict['data'], list):
                p_dict['data'] = np.array(p_dict['data'])
            clean_processes_dicts.append(p_dict)
    except Exception as e:
        print(f"❌ [Plasma] Cross section file error: {e}")
        return None, None

    
    en_grid = grid.QuadraticGrid(0, 200., 100)
    bsolver = solver.BoltzmannSolver(en_grid)
    try:
        bsolver.load_collisions(clean_processes_dicts)
    except Exception as e:
        print(f"❌ [Plasma] BOLOS load collisions failed: {e}")
        return None, None

    
    
    



    
    
    all_reactions = []
    reaction_metadata = {}
    for p_dict in clean_processes_dicts:
        t_name, p_name = p_dict.get('target'), p_dict.get('product')
        if t_name and p_name:
            try:
                found_obj = bsolver.search(t_name, p_name, first=True)
                if found_obj:
                    all_reactions.append(found_obj)
                    rx_name = f"{found_obj.target} -> {found_obj.product}"
                    thresh = getattr(found_obj, 'threshold', 0.0)
                    if thresh > 0: rx_name += f" ({thresh:.2f}eV)"

                    
                    reaction_metadata[rx_name] = {
                        'threshold': thresh,
                        'target': str(found_obj.target),
                        'product': str(found_obj.product),
                        'kind': getattr(found_obj, 'kind', 'UNKNOWN').upper()
                    }
            except:
                pass

    
    unique_rxns = []
    seen = set()
    for rx in all_reactions:
        if id(rx) not in seen:
            unique_rxns.append(rx)
            seen.add(id(rx))
    all_reactions = unique_rxns

    
    avail_species = set(bsolver.target.keys())
    comp_map = {}
    for user_gas in composition.keys():
        for file_gas in avail_species:
            if user_gas.upper() == file_gas.upper():
                comp_map[user_gas] = file_gas
                break

    N_gas = 101325 / (co.k * gas_temp)

    
    
    

    
    num_points = len(en_list)
    results = [None] * num_points

    
    
    sorted_indices = np.argsort(en_list)

    
    last_f = None

    
    print(f"   [Plasma] BOLOS calculating {num_points} points with Warm Start...")

    for i in sorted_indices:
        en = en_list[i]
        en_safe = max(en, 0.1)

        
        for target in bsolver.target.values(): target.density = 0.0
        for u_gas, frac in composition.items():
            if u_gas in comp_map:
                bsolver.target[comp_map[u_gas]].density = frac

        bsolver.EN = en_safe * solver.TOWNSEND
        bsolver.kT = gas_temp * co.k / co.eV

        try:
            bsolver.init()

            
            if last_f is not None:
                
                f0 = last_f
            else:
                
                f0 = bsolver.maxwell(2.0)

            
            f = bsolver.converge(f0, maxn=2000, rtol=1e-3)

            
            last_f = f.copy()
            

            
            mean_en = bsolver.mean_energy(f)
            mu_reduced = bsolver.mobility(f)
            mu_real = mu_reduced / N_gas
            E_actual = en_safe * 1e-21 * N_gas
            vd_real = mu_real * E_actual
            current_rates = {}
            for rx in all_reactions:
                try:
                    t_str, p_str = str(rx.target), str(rx.product)
                    p_name = f"{t_str} -> {p_str}"
                    thresh = getattr(rx, 'threshold', 0.0)
                    if thresh > 0: p_name += f" ({thresh:.2f}eV)"
                    k_val = bsolver.rate(f, rx)
                    current_rates[p_name] = k_val
                except:
                    pass

            
            results[i] = {'mu': mu_real, 'vd': vd_real, 'Te': (2.0 / 3.0) * mean_en, 'rates': current_rates}

        except Exception as e:
            
            last_f = None
            results[i] = {'mu': 0, 'vd': 0, 'Te': 0, 'rates': {}}

    return results, reaction_metadata


def plot_7_subplots(save_path, y_edges, plot_vals, sorted_reactions, k_matrix, ne_i, reaction_names, colors_spectrum, high_res_data=None):
    fig, axes = plt.subplots(7, 1, figsize=(12, 32), sharex=True)
    E_i, mu_i, vd_i, ne_i, Te_i = plot_vals
    labels = ['E (kV/cm)', '$\mu_e$ ($m^2/V\cdot s$)', '$v_d$ (m/s)', '$n_e$ ($m^{-3}$)', '$T_e$ (eV)']
    colors_basic = ['blue', 'red', 'green', 'darkblue', 'purple']

    for i in range(5):
        ax = axes[i]
        ax.step(y_edges * 1000, np.append(plot_vals[i], plot_vals[i][-1]), where='post', color=colors_basic[i], lw=2)
        if i == 0 and high_res_data:
            y_fine, E_fine = high_res_data
            ax.plot(y_fine * 1000, E_fine / 1e5, color='cyan', linestyle='--', alpha=0.8, lw=1.5,
                    label='High-Res Input')
            ax.legend(loc='upper right')
        ax.set_ylabel(labels[i])
        ax.grid(True, ls=':', alpha=0.5)

    ax_k, ax_freq = axes[5], axes[6]
    for rank, (name, freq) in enumerate(sorted_reactions):
        if rank >= 15: break
        if name in reaction_names:
            idx = reaction_names.index(name)
            k_dist = k_matrix[:, idx]
            nu_dist = k_dist * ne_i
            c_idx = int(rank * (len(colors_spectrum) - 1) / 15) if len(colors_spectrum) > 0 else 0
            color = colors_spectrum[c_idx]
            lw, alpha = (2, 1.0) if rank < 10 else (1, 0.5)
            ax_k.step(y_edges * 1000, np.append(k_dist, k_dist[-1]), where='post', color=color, lw=lw, alpha=alpha)
            ax_freq.step(y_edges * 1000, np.append(nu_dist, nu_dist[-1]), where='post', color=color, lw=lw, alpha=alpha,
                         label=name[:25])

    ax_k.set_ylabel('Rate Coeff k');
    ax_k.set_yscale('log');
    ax_k.grid(True)
    ax_freq.set_ylabel('Freq ($s^{-1}$)');
    ax_freq.set_yscale('log');
    ax_freq.grid(True)
    ax_freq.legend(fontsize='small', loc='center left', bbox_to_anchor=(1.02, 0.5), title="Top 15")
    plt.xlabel('Position y (mm)')
    plt.tight_layout()
    plt.subplots_adjust(right=0.85)
    plt.savefig(save_path)
    plt.close(fig)


def dump_bolos_reaction_names(bsolver, save_path="bolos_reaction_names.txt"):
    




    print(f"   [Tool] Dumping reaction names to: {save_path}")

    lines = []

    
    for target_name, target in bsolver.target.items():

        
        rx_list = []

        
        if hasattr(target, 'everything'):
            try:
                
                val = target.everything
                if callable(val):
                    rx_list = list(val())
                else:
                    rx_list = list(val)
                
            except:
                pass

        
        if not rx_list:
            categories = ['elastic', 'excitation', 'ionization', 'attachment']
            for cat in categories:
                if hasattr(target, cat):
                    subset = getattr(target, cat)
                    if subset:
                        
                        if isinstance(subset, (list, tuple)):
                            rx_list.extend(subset)
                        else:
                            rx_list.append(subset)

        if not rx_list:
            print(f"⚠️ Warning: No reactions found for target '{target_name}' (tried 'everything' and categories).")
            continue

        
        for rx in rx_list:
            try:
                
                
                
                if hasattr(rx, 'name') and rx.name:
                    name = str(rx.name)  
                else:
                    
                    t_str = str(getattr(rx, 'target', target_name))
                    p_str = str(getattr(rx, 'product', ''))
                    
                    if not p_str:
                        kind = getattr(rx, 'kind', 'Unknown')
                        p_str = kind
                    name = f"{t_str} -> {p_str}"

                
                thresh = getattr(rx, 'threshold', 0.0)

                
                lines.append(f"{name}|{thresh}")

            except Exception as e:
                
                pass

    
    if lines:
        with open(save_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"   [Tool] Successfully dumped {len(lines)} reactions.")
    else:
        print("⚠️ [Tool] No reactions found to dump.")



def calculate_kinetics(state):
    
    if not state.discharge_result.get('is_ignited', False): return state

    
    if not state.run_id: state.generate_run_id()
    date_str = time.strftime("%Y%m%d")
    save_folder = os.path.join("dataset", date_str, state.run_id)
    os.makedirs(save_folder, exist_ok=True)
    print(f"   [Plasma] Output folder: {save_folder}")

    
    geo = state.config['geometry_params']
    op = state.config['operating_params']

    
    

    
    raw_gas_comp = state.config['gas_params']['composition']

    
    run_comp = {}
    total_frac = 0.0
    
    target_set = set([t.upper() for t in BOLOS_TARGET_SPECIES])

    for gas_name, frac in raw_gas_comp.items():
        
        if gas_name.upper() in target_set:
            run_comp[gas_name] = frac
            total_frac += frac

    
    if total_frac > 0:
        for k in run_comp:
            run_comp[k] /= total_frac
        print(f"   [Plasma] Filtered Composition for BOLOS: {run_comp}")
    else:
        
        print(f"⚠️ [Plasma] Warning: No target species matches! Using original composition.")
        run_comp = raw_gas_comp



    model_cfg = state.config.get('model_params', {})

    spatial_raw = state.discharge_result['spatial_profile']
    x_raw = np.array(spatial_raw['x_mm']) / 1000.0
    E_raw = np.array(spatial_raw['E_field_V_m'])

    

    mesh_cfg = model_cfg.get('mesh_config', {'n_left': 30, 'n_bulk': 5, 'n_right': 30})
    n_left, n_bulk, n_right = mesh_cfg['n_left'], mesh_cfg['n_bulk'], mesh_cfg['n_right']
    d_gap = geo['gap_width']

    
    sp_params = state.discharge_result.get('spatial_params', {})

    
    
    mu1 = sp_params.get('mu_L', 0.0)
    sig1 = sp_params.get('sigma_L', 1e-3)
    amp1 = sp_params.get('amp_L', 0.0)  
    
    mu2 = sp_params.get('mu_R', d_gap)
    sig2 = sp_params.get('sigma_R', 1e-3)
    amp2 = sp_params.get('amp_R', 0.0)  
    
    E_base = sp_params.get('E_base', 0.0)  

    def E_analytic_func(y_vec):
        



        
        term_L = amp1 * np.exp(-((y_vec - mu1) ** 2) / (2 * sig1 ** 2))
        
        term_R = amp2 * np.exp(-((y_vec - mu2) ** 2) / (2 * sig2 ** 2))

        return term_L + term_R + E_base

    
    
    E_func = E_analytic_func

    
    bound_L = mu1 + 3 * sig1
    bound_R = mu2 - 3 * sig2  

    
    if bound_L < 0: bound_L = 0.0
    if bound_R > d_gap: bound_R = d_gap
    
    if bound_L >= bound_R:
        mid = d_gap / 2
        bound_L, bound_R = mid - 0.1 * d_gap, mid + 0.1 * d_gap

    
    nodes = np.unique(np.concatenate([
        np.linspace(0, bound_L, n_left + 1),
        np.linspace(bound_L, bound_R, n_bulk + 1),
        np.linspace(bound_R, d_gap, n_right + 1)
    ]))

    y_edges = nodes
    y_mid = (nodes[:-1] + nodes[1:]) / 2
    widths = np.diff(nodes)
    E_i = E_func(y_mid)

    
    N_density = op['pressure_inlet'] / (co.k * op['temp_inlet'])
    en_list = (E_i / N_density) / 1e-21
    cs_path = model_cfg.get('cross_section_path', 'cross_section.dat')
    print(f"   [Plasma] Running BOLOS on {len(y_mid)} points (3-sigma mesh)...")

    batch_data, reaction_metadata = calculate_bolos_batch(en_list, run_comp, op['temp_inlet'], cs_path)
    if not batch_data: return state

    mu_i = np.array([d['mu'] for d in batch_data])
    vd_i = np.array([d['vd'] for d in batch_data])
    Te_i = np.array([d['Te'] for d in batch_data])

    
    k = geo['surface_curvature']
    geom_f = (1.0 + k * y_mid)
    vols_i = geo['length'] * geo['perimeter_inner'] * geom_f * widths

    def dE_analytic_func(y_vec):
        



        
        term_L = amp1 * np.exp(-((y_vec - mu1) ** 2) / (2 * sig1 ** 2))
        grad_L = - (y_vec - mu1) / (sig1 ** 2) * term_L

        
        term_R = amp2 * np.exp(-((y_vec - mu2) ** 2) / (2 * sig2 ** 2))
        grad_R = - (y_vec - mu2) / (sig2 ** 2) * term_R

        return grad_L + grad_R

    
    dE_dy = dE_analytic_func(y_mid)  
    div_E_i = dE_dy + (k * E_i / geom_f) if abs(k) > 1e-9 else dE_dy


    P_avg = state.discharge_result['power_average']
    duty = state.discharge_result.get('duty_cycle', 1e-9) or 1e-3
    P_peak_target = P_avg / duty

    e, eps0 = 1.602e-19, 8.854e-12
    term_A = np.sum(e * vd_i * E_i * vols_i)
    term_B = np.sum(eps0 * div_E_i * vd_i * E_i * vols_i)

    ni0 = (P_peak_target + term_B) / (term_A + 1e-12)
    ne_i = np.maximum(ni0 - (eps0 / e) * div_E_i, 1e16)

    
    sample_rates = batch_data[0]['rates']
    reaction_names = list(sample_rates.keys())
    k_matrix = np.zeros((len(y_mid), len(reaction_names)))
    for i, d in enumerate(batch_data):
        for j, name in enumerate(reaction_names):
            k_matrix[i, j] = d['rates'].get(name, 0.0)

    total_ne_V = np.sum(ne_i * vols_i)
    total_vol = np.sum(vols_i)

    avg_frequencies = {}
    global_k_rates = {}
    P_chem = 0.0

    
    def is_chemical_reaction(meta_data):
        kind = meta_data.get('kind', 'UNKNOWN')
        prod = meta_data.get('product', '').upper()
        thresh = meta_data.get('threshold', 0.0)

        
        if kind in ['IONIZATION', 'ATTACHMENT']:
            return True

        
        if kind == 'EXCITATION':
            
            if '(V' in prod or '(J' in prod or 'VIB' in prod:
                return False
            
            if '*' in prod or '(E)' in prod or 'SIGMA' in prod or 'PI' in prod or 'DISSOC' in prod:
                return True
            
            
            if thresh > 4.0:
                return True
            return False

        return False  

    P_chem = 0.0
    P_vib_rot = 0.0  

    for j, name in enumerate(reaction_names):
        k_col = k_matrix[:, j]
        freq_glob = np.sum(k_col * ne_i * vols_i) / total_vol
        avg_frequencies[name] = freq_glob

        if total_ne_V > 0:
            k_glob = np.sum(k_col * ne_i * vols_i) / total_ne_V
        else:
            k_glob = 0.0
        global_k_rates[name] = k_glob

        meta = reaction_metadata.get(name)
        if meta and meta['threshold'] > 0:
            target_frac = 0.0
            for g, f in run_comp.items():
                if g.upper() in meta['target'].upper(): target_frac = f; break

            
            p_rxn = np.sum(k_col * ne_i * (target_frac * N_density) * vols_i) * meta['threshold'] * e

            
            if is_chemical_reaction(meta):
                P_chem += p_rxn
            else:
                P_vib_rot += p_rxn

    sorted_rxns = sorted(avg_frequencies.items(), key=lambda x: x[1], reverse=True)

    
    total_electron_power = P_chem + P_vib_rot

    if total_electron_power > 0:
        
        chem_efficiency = P_chem / total_electron_power
        
        heating_ratio = 1.0 - chem_efficiency
    else:
        chem_efficiency = 0.0
        heating_ratio = 1.0

    print(f"   [Plasma] Microscopic Integral: P_chem={P_chem:.2e}W, P_vib_rot={P_vib_rot:.2e}W")
    print(f"   [Plasma] Robust Power Split  : Chem={chem_efficiency * 100:.1f}%, Heating={heating_ratio * 100:.1f}%")

    
    
        
        
        

        
        
        
    
        

    
    spatial_dist_list = []
    for i in range(len(y_mid)):
        loc_rates = {name: k_matrix[i, idx] for idx, name in enumerate(reaction_names)}
        loc_freqs = {name: k_matrix[i, idx] * ne_i[i] for idx, name in enumerate(reaction_names)}

        spatial_dist_list.append({
            "index": int(i),  
            "position_m": float(y_mid[i]),  
            "width_m": float(widths[i]),  
            "volume_element": float(vols_i[i]),
            "E_field": float(E_i[i]),
            "n_e": float(ne_i[i]),
            "T_e": float(Te_i[i]),
            
            
            "local_k_rates": loc_rates,
            
        })

    state.plasma_data = {
        "heating_ratio": float(heating_ratio),
        "global_reaction_rates": list(avg_frequencies.items()),
        "spatial_distribution": spatial_dist_list
    }

    return state

























































































































































