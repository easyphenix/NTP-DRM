import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib
import warnings

warnings.filterwarnings("ignore", category=UserWarning)


EPS_MAP = {'Quartz': 3.8, 'Alumina': 9.8, 'PTFE': 2.1, 'AL2O3': 9.8}





def train_optimized_physics_brain(csv_file="master_all_params_table.csv"):
    df = pd.read_csv(csv_file)

    
    df['Vs_ratio_base'] = 0.8

    
    df['log_K_Vb'] = np.log10(df['Inverted_Vb_V'] / df['Theoretical_Vb_V'])
    df['log_K_Cd'] = np.log10(df['Inverted_Cd_pF'] / df['Theoretical_Cd_pF'])
    df['log_K_Cg'] = np.log10(df['Inverted_Cg_pF'] / df['Theoretical_Cg_pF'])

    real_vs_ratio = df['Inverted_Vs_V'] / df['Inverted_Vb_V']
    df['log_K_Vs'] = np.log10(real_vs_ratio / df['Vs_ratio_base'])

    

    kp_base = 1e6 * (df['Inverted_Cd_pF'] ** -1) + 1000 * df['Inverted_Cd_pF'] / (df['Inverted_Cd_pF'] + 1000)
    df['log_K_kp'] = np.log10(df['Inverted_kp_abs'] / kp_base)

    
    df['log_eps'] = np.log10(df['Material'].map(EPS_MAP).fillna(5.0))

    features = [
        'log_eps',
        'Gap_mm',
        'Frequency_kHz',
        'Peak_to_peak_voltage_kV',
        'Theoretical_Cd_pF'
    ]
    targets = ['log_K_Vb', 'log_K_Cd', 'log_K_Cg', 'log_K_Vs', 'log_K_kp']


    rf_k = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    rf_k.fit(df[features], df[targets])

    r2_score = rf_k.score(df[features], df[targets])
    print("Physical model training complete")

    return rf_k





def get_final_real_params_optimized(material, gap, freq, vpp, cd_t, cg_t, vb_t, model_k):
    log_eps = np.log10(EPS_MAP.get(material, 5.0))

    X_input = pd.DataFrame([{
        'log_eps': log_eps,
        'Gap_mm': gap,
        'Frequency_kHz': freq,
        'Peak_to_peak_voltage_kV': vpp,
        'Theoretical_Cd_pF': cd_t
    }])

    
    preds = model_k.predict(X_input)[0]

    
    Vb_real = vb_t * (10 ** preds[0])
    Cd_real = cd_t * (10 ** preds[1])
    Cg_real = cg_t * (10 ** preds[2])

    vs_ratio_base = 0.8
    Vs_real = Vb_real * (vs_ratio_base * (10 ** preds[3]))

    
    kp_base = 1e6 * (Cd_real ** -1) + 1000 * Cd_real / (Cd_real + 1000)

    kp_real = kp_base * (10 ** preds[4])


    return {
        'Pred_Cd_real': Cd_real,
        'Pred_Cg_real': Cg_real,
        'Pred_Vb_real': Vb_real,
        'Pred_Vs_real': Vs_real,
        'Pred_kp_real': kp_real
    }





if __name__ == "__main__":
    
    model_k = train_optimized_physics_brain()
    joblib.dump(model_k, "Physical_Correction_Brain.joblib")
    print("Saved successfully (in place)")

    
    input_file = "master_all_params_table.csv"
    try:
        df_exp = pd.read_csv(input_file)
        predictions = []


        for _, row in df_exp.iterrows():
            pred = get_final_real_params_optimized(
                row['Material'],
                row['Gap_mm'],
                row['Frequency_kHz'],
                row['Peak_to_peak_voltage_kV'],
                row['Theoretical_Cd_pF'],
                row['Theoretical_Cg_pF'],
                row['Theoretical_Vb_V'],
                model_k  
            )
            predictions.append(pred)

        
        df_preds = pd.DataFrame(predictions)
        df_combined = pd.concat([df_exp, df_preds], axis=1)

        
        output_file = "master_all_params_predictions.csv"
        df_combined.to_csv(output_file, index=False, encoding='utf_8_sig')
        print(f"All-parameter predictions assembled and saved to: {output_file}")

    except FileNotFoundError:
        print(f"⚠️ File {input_file} not found. Check the path.")

    

