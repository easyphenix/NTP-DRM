import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

import joblib



import warnings

warnings.filterwarnings('ignore')













df_combined = pd.read_csv("GRAND_DATABASE_FINAL_COMPLETE.csv")











def calculate_r_time(gap, flow):
    
    length = 50.0  

    
    
    area = np.where(
        gap > 6.0,
        np.pi * ((4.0 + gap) ** 2 - 4.0 ** 2),  
        np.pi * (6.0 ** 2 - (6.0 - gap) ** 2)  
    )

    
    volume_cm3 = area * length / 1000.0

    
    r_time = volume_cm3 / (flow / 60.0)  

    return r_time



df_combined['R_time_s'] = calculate_r_time(df_combined['d_gap_mm'], df_combined['Flow_sccm'])


features = ['V_eff_kV', 'd_gap_mm', 'Flow_sccm', 'P_Setpoint_W', 'ratio', 'sigma_mm', 'R_time_s']
targets = ['Conv_CH4', 'Conv_CO2', 'H2_f', 'CO_f', 'C2H6_f', 'C2H4_f', 'C2H2_f', 'C_f', 'Final_T_K']

df_combined = df_combined[features + targets].dropna().reset_index(drop=True)


X = df_combined[features]
y = df_combined[targets]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


rf_enhanced = RandomForestRegressor(n_estimators=300, random_state=42,max_depth=12, n_jobs=-1)
rf_enhanced.fit(X_train, y_train)




joblib.dump(rf_enhanced, "Enhanced_Chemistry_RF_Model.pkl")
joblib.dump(rf_enhanced, "Enhanced_Chemistry_RF_Model.joblib")

df_combined.to_csv("Combined_Chemical_Database.csv", index=False, encoding='utf_8_sig')

print("✅ Processing complete. Generated:")


print("  - 💾 model files and CSV dataset")