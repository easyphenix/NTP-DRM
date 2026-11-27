
import numpy as np
import yaml
import scipy.constants as co
import re






DIRECT_MAPPING = {
    "CH4 -> CH4^+": "E + CH4 => 2 E + CH4^+",
    "CH4 -> H+CH3^+": "E + CH4 => 2 E + H + CH3^+",
    "CH3 -> CH3^+": "E + CH3 => 2 E + CH3^+",
    "CH3 -> CH2^+": "E + CH3 => 2 E + CH2^+ + H",
    "CH2 -> CH2^+": "E + CH2 => 2 E + CH2^+",

    "C2H2 -> C2H2^+": "E + C2H2 => 2 E + C2H2^+",
    "C2H4 -> C2H4^+": "E + C2H4 => 2 E + C2H4^+",
    "C2H6 -> C2H6^+": "E + C2H6 => 2 E + C2H6^+",

    "CO -> CO^+": "E + CO => 2 E + CO^+",
    "CO2 -> CO2^+": "E + CO2 => 2 E + CO2^+",
}





POOL_MAPPING = {
    "k_total_CH4_diss": [
        "CH4 -> CH4*(9eV-dissoc)",
        "CH4 -> CH4*(10eV-dissoc)",
        "CH4 -> CH4*(11eV-dissoc)",
        "CH4 -> CH4*(12eV-dissoc)"
    ],
    "k_total_C2H2_diss": [
        "C2H2 -> C2H2*(5.089eV)",
        "C2H2 -> C2H2*(7.902eV)"
    ],
    "k_total_C2H4_diss": [
        "C2H4 -> C2H4*(3.80eV)",
        "C2H4 -> C2H4*(5.00eV)",
        "C2H4 -> C2H4*(7.00eV)"
    ],
    "k_total_C2H6_diss": [
        "C2H6 -> C2H6*(7.53eV)",
        "C2H6 -> C2H6*(10.12eV)"
    ],
    "k_total_C3H8_diss": [
        "C3H8 -> C3H8(e)(6.72eV)",
        "C3H8 -> C3H8(e)(9.16eV)"
    ],
    "k_total_CO_diss": [
        "CO -> C+O"  
    ],
    "k_total_CO2_diss": [
        "CO2 -> CO2*(7eV)",
        "CO2 -> CO2*(10.5eV)"
    ],
    "k_total_H2_diss": [
        "H2 -> H2*(15.00eV)",
        "H2 -> H2*(16.60eV)"
    ],
}




BRANCHING_MAPPING = {
    "k_total_CH4_diss": [
        {"eq": "E + CH4 => E + CH3 + H", "ratio": 0.760},
        {"eq": "E + CH4 => E + CH2 + H2", "ratio": 0.144},
        {"eq": "E + CH4 => E + CH + H2 + H", "ratio": 0.073},
        {"eq": "E + CH4 => E + C + 2 H2", "ratio": 0.023},
    ],
    "k_total_C2H2_diss": [
        {"eq": "E + C2H2 => E + C2H + H", "ratio": 0.72},
        {"eq": "E + C2H2 => E + 2 CH", "ratio": 0.13},
        {"eq": "E + C2H2 => E + C + CH2", "ratio": 0.15},
    ],
    "k_total_C2H4_diss": [
        {"eq": "E + C2H4 => E + C2H3 + H", "ratio": 0.32},
        {"eq": "E + C2H4 => E + C2H2 + H2", "ratio": 0.24},
        {"eq": "E + C2H4 => E + C2H2 + 2 H", "ratio": 0.16},
        {"eq": "E + C2H4 => E + C2H + H2 + H", "ratio": 0.08},
        {"eq": "E + C2H4 => E + CH3 + CH", "ratio": 0.06},
        {"eq": "E + C2H4 => E + 2 CH2", "ratio": 0.06},
        {"eq": "E + C2H4 => E + CH4 + C", "ratio": 0.08},
    ],
    "k_total_C2H6_diss": [
        {"eq": "E + C2H6 => E + C2H5 + H", "ratio": 0.24},
        {"eq": "E + C2H6 => E + C2H4 + H2", "ratio": 0.46},
        {"eq": "E + C2H6 => E + C2H3 + H2 + H", "ratio": 0.04},
        {"eq": "E + C2H6 => E + C2H2 + 2 H2", "ratio": 0.11},
        {"eq": "E + C2H6 => E + CH4 + CH2", "ratio": 0.07},
        {"eq": "E + C2H6 => E + 2 CH3", "ratio": 0.08},
    ],
    "k_total_C3H8_diss": [
        {"eq": "E + C3H8 => E + nC3H7 + H", "ratio": 0.22},
        {"eq": "E + C3H8 => E + C3H6 + H2", "ratio": 0.34},
        {"eq": "E + C3H8 => E + pC3H4 + 2 H2", "ratio": 0.07},
        {"eq": "E + C3H8 => E + C2H6 + CH2", "ratio": 0.03},
        {"eq": "E + C3H8 => E + C2H5 + CH3", "ratio": 0.04},
        {"eq": "E + C3H8 => E + C2H4 + CH4", "ratio": 0.30},
    ],
    "k_total_CO_diss": [
        {"eq": "E + CO => E + C + O", "ratio": 1.0},
    ],
    "k_total_CO2_diss": [
        {"eq": "E + CO2 => E + CO + O", "ratio": 1.0},
    ],
    "k_total_H2_diss": [
        {"eq": "E + H2 => E + 2 H", "ratio": 1.0},
    ],
}



INTERNAL_REACTIONS = [



{"equation": "E + CH4^+ => CH3 + H", "rate-constant": {"A": 1.231e+17, "b": -0.5, "Ea": 0}, "note": "Original: 1.18e-8 * (Te/300)^-0.50"},




{"equation": "E + CH3^+ => CH + H2", "rate-constant": {"A": 8.219e+16, "b": -0.5, "Ea": 0}, "note": "Original: 7.88e-9 * (Te/300)^-0.50 (Ref 11,51)"},
{"equation": "E + CH3^+ => CH + 2 H", "rate-constant": {"A": 9.387e+16, "b": -0.5, "Ea": 0}, "note": "Original: 9.00e-9 * (Te/300)^-0.50"},
{"equation": "E + CH3^+ => C + H2 + H", "rate-constant": {"A": 1.763e+17, "b": -0.5, "Ea": 0}, "note": "Original: 1.69e-8 * (Te/300)^-0.50"},




{"equation": "E + CH2^+ => CH + H", "rate-constant": {"A": 1.043e+17, "b": -0.5, "Ea": 0}, "note": "Original: 1.00e-8 * (Te/300)^-0.50"},
{"equation": "E + CH2^+ => C + H2", "rate-constant": {"A": 5.027e+16, "b": -0.5, "Ea": 0}, "note": "Original: 4.82e-9 * (Te/300)^-0.50"},




{"equation": "E + C2H6^+ => C2H5 + H", "rate-constant": {"A": 7.588e+17, "b": -0.71, "Ea": 0}, "note": "Original: 2.19e-8 * (Te/300)^-0.71"},
{"equation": "E + C2H6^+ => C2H4 + 2 H", "rate-constant": {"A": 1.164e+18, "b": -0.71, "Ea": 0}, "note": "Original: 3.36e-8 * (Te/300)^-0.71"},
{"equation": "E + C2H5^+ => C2H3 + 2 H", "rate-constant": {"A": 6.653e+17, "b": -0.71, "Ea": 0}, "note": "Original: 1.92e-8 * (Te/300)^-0.71"},
{"equation": "E + C2H5^+ => CH3 + CH2", "rate-constant": {"A": 3.333e+17, "b": -0.71, "Ea": 0}, "note": "Original: 9.62e-9 * (Te/300)^-0.71"},




{"equation": "E + C2H4^+ => C2H2 + 2 H", "rate-constant": {"A": 1.189e+18, "b": -0.71, "Ea": 0}, "note": "Original: 3.43e-8 * (Te/300)^-0.71 (Ref 14)"},
{"equation": "E + C2H4^+ => C2H + H2 + H", "rate-constant": {"A": 1.916e+18, "b": -0.71, "Ea": 0}, "note": "Original: 5.53e-8 * (Te/300)^-0.71"},
{"equation": "E + C2H3^+ => C2H2 + H", "rate-constant": {"A": 4.643e+17, "b": -0.71, "Ea": 0}, "note": "Original: 1.34e-8 * (Te/300)^-0.71"},
{"equation": "E + C2H3^+ => C2H + 2 H", "rate-constant": {"A": 9.494e+17, "b": -0.71, "Ea": 0}, "note": "Original: 2.74e-8 * (Te/300)^-0.71"},




{"equation": "E + C2H2^+ => C2H + H", "rate-constant": {"A": 6.480e+17, "b": -0.71, "Ea": 0}, "note": "Original: 1.87e-8 * (Te/300)^-0.71"},
{"equation": "E + C2H2^+ => 2 CH", "rate-constant": {"A": 1.687e+17, "b": -0.71, "Ea": 0}, "note": "Original: 4.87e-9 * (Te/300)^-0.71"},




{"equation": "E + CO2^+ => CO + O", "rate-constant": {"A": 4.316e+18, "b": -0.5, "Ea": 0}, "note": "Original: 2.15e-3 * Te^-0.50 / Tg. A calculated assuming Tg=1K for reference; adjust for your Tg."},
{"equation": "E + CO2^+ => C + O2", "rate-constant": {"A": 9.997e+18, "b": -0.4, "Ea": 0}, "note": "Original: 1.66e-5 * Te^-0.40"},
{"equation": "E + CO^+ => C + O", "rate-constant": {"A": 3.812e+18, "b": -0.55, "Ea": 0}, "note": "Original: 6.33e-6 * Te^-0.55"},
    ]



def map_reaction_names(state):
    


    import re
    if 'global_reaction_rates' not in state.plasma_data:
        return state

    print(f"   [Mapping] Converting reaction names and applying branching ratios...")

    def apply_mapping(old_rates_dict):
        new_rates_dict = {}
        pool_totals = {}

        for old_name, value in old_rates_dict.items():
            
            
            c_name = re.sub(r'\s*\([\d\.]+\s*eV\)$', '', old_name).strip()

            
            if c_name in DIRECT_MAPPING:
                new_name = DIRECT_MAPPING[c_name]
                new_rates_dict[new_name] = new_rates_dict.get(new_name, 0.0) + value
                continue

            
            for pool_name, bolos_names in POOL_MAPPING.items():
                if c_name in bolos_names:
                    pool_totals[pool_name] = pool_totals.get(pool_name, 0.0) + value
                    break

            

        
        for pool_name, total_rate in pool_totals.items():
            if total_rate > 0 and pool_name in BRANCHING_MAPPING:
                for branch in BRANCHING_MAPPING[pool_name]:
                    eq = branch["eq"]
                    ratio = branch["ratio"]
                    new_rates_dict[eq] = new_rates_dict.get(eq, 0.0) + total_rate * ratio

        return new_rates_dict

    
    global_rates_dict = {k: v for k, v in state.plasma_data['global_reaction_rates']}
    new_global_dict = apply_mapping(global_rates_dict)
    state.plasma_data['global_reaction_rates'] = [[k, v] for k, v in new_global_dict.items()]

    
    if 'spatial_distribution' in state.plasma_data:
        for cell in state.plasma_data['spatial_distribution']:
            if 'local_k_rates' in cell:
                old_dict = cell['local_k_rates']
                cell['local_k_rates'] = apply_mapping(old_dict)

    print(f"   [Mapping] Completed. Kept {len(new_global_dict)} core electron impact reactions.")
    return state




def append_electron_arrhenius_rates(state):
    


    reactions_data = INTERNAL_REACTIONS

    if not reactions_data:
        print("   [Chemistry] No internal reactions defined.")
        return state

    if 'spatial_distribution' not in state.plasma_data:
        return state

    spatial_list = state.plasma_data['spatial_distribution']
    NA = 6.02214076e23
    R_cal = 1.9872042586
    eV_to_K = 11604.525

    
    total_vol = sum(cell['volume_element'] for cell in spatial_list)
    global_freq_accumulators = {rxn['equation']: 0.0 for rxn in reactions_data}

    print(f"   [Chemistry] Processing {len(reactions_data)} extra reactions (Built-in)...")

    for cell in spatial_list:
        vol = cell['volume_element']
        ne = cell['n_e']
        Te_eV = cell['T_e']
        Te_K = max(Te_eV * eV_to_K, 300.0)

        if 'local_k_rates' not in cell: cell['local_k_rates'] = {}

        for rxn in reactions_data:
            eq = rxn['equation']
            params = rxn['rate-constant']
            A_chem = float(params.get('A', 0.0))
            b = float(params.get('b', 0.0))
            Ea = float(params.get('Ea', 0.0))

            if A_chem <= 0: continue

            k_chem = A_chem * (Te_K ** b) * np.exp(-Ea / (R_cal * Te_K))

            
            reactants_part = eq.split('=>')[0]
            tokens = [t.strip() for t in reactants_part.split('+')]
            e_count = 0
            for t in tokens:
                if t == 'E':
                    e_count += 1
                elif 'E' in t and 'HE' not in t and 'BE' not in t:
                    if '2' in t:
                        e_count += 2
                    elif '3' in t:
                        e_count += 3

            if e_count == 1:
                k_si = k_chem * (1e-6 / NA)
                local_freq = k_si * ne
            elif e_count >= 2:
                k_si = k_chem * (1e-12 / (NA ** 2))
                local_freq = k_si * (ne ** 2)
            else:
                k_si = k_chem
                local_freq = k_si

            cell['local_k_rates'][eq] = k_si
            global_freq_accumulators[eq] += local_freq * vol

    
    current_global_rates_dict = dict(state.plasma_data.get('global_reaction_rates', []))
    for rxn in reactions_data:
        eq = rxn['equation']
        avg_freq = global_freq_accumulators[eq] / total_vol if total_vol > 0 else 0.0
        current_global_rates_dict[eq] = avg_freq

    state.plasma_data['global_reaction_rates'] = list(current_global_rates_dict.items())
    return state




def transform_equation_remove_electrons(eq_str):
    



    if '=>' in eq_str:
        separator = '=>'
    elif '<=>' in eq_str:
        separator = '<=>'
    elif '=' in eq_str:
        separator = '='
    else:
        return eq_str

    parts = eq_str.split(separator)
    reactants_str = parts[0].strip()
    products_str = parts[1].strip()

    def parse_side(side_str):
        raw_tokens = re.split(r'\s+\+\s+', side_str)
        parsed = []
        for t in raw_tokens:
            t = t.strip()
            if not t: continue
            match = re.match(r'^([\d\.]+)\s*(.*)', t)
            if match:
                try:
                    num_str = match.group(1)
                    spec_str = match.group(2)
                    if not spec_str:
                        spec_str = num_str; count = 1
                    else:
                        count = float(num_str)
                        if count.is_integer(): count = int(count)
                except:
                    count = 1; spec_str = t
            else:
                count = 1; spec_str = t
            if spec_str: parsed.append({'count': count, 'spec': spec_str})
        return parsed

    reactants = parse_side(reactants_str)
    products = parse_side(products_str)

    left_e_count = 0
    new_reactants = []
    for item in reactants:
        if item['spec'] == 'E':
            left_e_count += item['count']
        else:
            new_reactants.append(item)

    if left_e_count == 0: return eq_str

    right_e_count_initial = sum(item['count'] for item in products if item['spec'] == 'E')
    remove_from_right = min(right_e_count_initial, left_e_count)
    deficit = left_e_count - remove_from_right

    new_products = []
    e_removed_so_far = 0
    for item in products:
        if item['spec'] == 'E':
            remaining = remove_from_right - e_removed_so_far
            if remaining <= 0:
                new_products.append(item)
            else:
                if item['count'] <= remaining:
                    e_removed_so_far += item['count']
                else:
                    new_count = item['count'] - remaining
                    e_removed_so_far += remaining
                    new_products.append({'count': new_count, 'spec': 'E'})
        else:
            new_products.append(item)

    if deficit > 0:
        found_ep = False
        for item in new_products:
            if item['spec'] in ['E^+', 'E+', 'e^+']:
                item['count'] += deficit;
                found_ep = True;
                break
        if not found_ep: new_products.append({'count': deficit, 'spec': 'E^+'})

    def build_str(item_list):
        tokens = []
        for item in item_list:
            c = item['count'];
            s = item['spec']
            if c == 1:
                tokens.append(s)
            else:
                tokens.append(f"{c} {s}")
        return " + ".join(tokens)

    new_lhs = build_str(new_reactants)
    new_rhs = build_str(new_products)
    if not new_lhs.strip(): new_lhs = "M"
    if not new_rhs.strip(): new_rhs = "M"

    return f"{new_lhs} => {new_rhs}"


def generate_mechanism_yaml(state, base_yaml_path="MECH_DRM_TEMP.yaml", output_yaml_path="generated_mechanism_step.yaml", print_output=True):
    import os
    import yaml

    
    if not os.path.exists(base_yaml_path):
        print(f"❌ Error: base mechanism file not found: {base_yaml_path}")
        return None

    with open(base_yaml_path, 'r', encoding='utf-8') as f:
        base_mech = yaml.safe_load(f)

    
    
    
    
    if 'phases' in base_mech:
        for phase in base_mech['phases']:
            if 'species' in phase:
                if isinstance(phase['species'], list) and 'E^+' not in phase['species']:
                    phase['species'].append('E^+')
                elif isinstance(phase['species'], str) and 'E^+' not in phase['species'].split():
                    phase['species'] += ' E^+'

    
    if 'species' in base_mech:
        if not any(s.get('name') == 'E^+' for s in base_mech['species']):
            ep_def = {
                'name': 'E^+',
                'composition': {'E': -1},  
                'thermo': {
                    'model': 'NASA7',
                    'temperature-ranges': [200.0, 1000.0, 6000.0],
                    'data': [
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                    ]
                }
            }
            base_mech['species'].append(ep_def)
    

    
    rates_list = state.plasma_data.get('global_reaction_rates', [])
    if not rates_list:
        print("⚠️ [Post-Process] No electron-impact reactions to merge.")
        return base_yaml_path

    
    yaml_reactions = []
    for eq, val in rates_list:
        
        transformed_eq = transform_equation_remove_electrons(eq)
        rxn_entry = {
            "equation": transformed_eq,
            "rate-constant": {"A": float(f"{val:.6e}"), "b": 0.0, "Ea": 0.0}
        }
        yaml_reactions.append(rxn_entry)

    
    if 'reactions' not in base_mech:
        base_mech['reactions'] = []
    base_mech['reactions'].extend(yaml_reactions)

    
    with open(output_yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(base_mech, f, sort_keys=False, default_flow_style=None)

    if print_output:
        print(f"   🧪 [Mechanism] Injected virtual species E^+ and appended {len(yaml_reactions)} dynamic plasma (electron-impact) reactions.")

    return output_yaml_path