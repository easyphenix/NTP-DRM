import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
import warnings
from sklearn.base import BaseEstimator, RegressorMixin

rdst = 247
test_file = ("test_21.csv")

class SafeResidualModel(BaseEstimator, RegressorMixin):
    def __init__(self, n_estimators=300, max_depth=12, random_state=rdst):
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

warnings.filterwarnings("ignore")



plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


EPS_MAP = {
    'Quartz': 3.8,
    'Alumina': 9.8,
    'AL2O3': 9.8,
    'PTFE': 2.1,
}

if __name__ == "__main__":

    MODEL_FILE = 'Enhanced_Chemistry_RF_Model.joblib'
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Base chemistry model not found: {MODEL_FILE}")

    print("[Step 1] Loading the base chemistry model...")
    rf_chem_base = joblib.load(MODEL_FILE)
    rf_chem_base.n_jobs = 1



    print("\n[Step 2] Reading the physics-aligned table and computing base-chemistry predictions...")
    df = pd.read_csv('training_147.csv')
    K = 2.0375253612021167
    A =0.5291162648775433
    B =1.0132852174194071
    C =0.5016938502157477
    D =1.8665646639304112
    E =0.0314219080967658
    F =1.0625941957969498
    G =-0.3021469941481146

    df['log_eps'] = np.log10(df['Material'].map(EPS_MAP).fillna(5.0))
    epsilon = 1e-6

    epsilon_log = 1e-6
    df['log_Cd'] = np.log10(df['Pred_Cd_real'] + epsilon_log)


    v_eff_original = K * (np.power(df['Sim_power_weighted_Vg_kV'] + epsilon, A)) * (np.power(df['Sim_pulse_duty_pct'] / 100.0 + epsilon, B)) / (np.power(df['Half_cycle_pulse_count_N'] + epsilon, C))

    X_base = pd.DataFrame({
        'V_eff_kV': v_eff_original,
        'd_gap_mm': df['Gap_mm'],
        'Flow_sccm': df['Flow_sccm_x'],
        'P_Setpoint_W': df['Sim_mean_power_W'],
        'ratio': 0.5,
        'sigma_mm': D * np.power(df['Gap_mm'] + epsilon, E) * \
                    np.power(df['log_eps'] + epsilon, F) * \
                    np.power((df['Pred_Cd_real'] / df['Pred_Cg_real']) + epsilon, G),
        'R_time_s': df['R_time_s']
    })


    y_base_pred = rf_chem_base.predict(X_base)[:, :7]

    targets_exp = ['Conv_CH4_exp', 'Conv_CO2_exp', 'H2', 'CO', 'C2H6', 'C2H4', 'C2H2']


    print("\n[Step 3] Training the residual-correction model...")


    df['log_eps'] = np.log10(df['Material'].map(EPS_MAP).fillna(5.0))


    X_res = pd.DataFrame({
        'log_eps': df['log_eps'],
        'Pred_Cd_real': df['Pred_Cd_real'],
        'Pred_Cg_real': df['Pred_Cg_real'],
        'Voltage_kV': df['Peak_to_peak_voltage_kV'],
        'Freq_kHz': df['Frequency_kHz'],
        'Gap_mm': df['Gap_mm'],
        'Flow_sccm': df['Flow_sccm_x'],
        'Pred_Vb_real': df['Pred_Vb_real'],
        'Pred_Vs_real': df['Pred_Vs_real'],
        'Pred_kp_real': df['Pred_kp_real'],
        'P_sim_W': df['Sim_mean_power_W'],
        'Vg_sim_kV': df['Sim_power_weighted_Vg_kV'],
        'Duty_sim': df['Sim_pulse_duty_pct']
    })

    for i, target in enumerate(targets_exp):
        X_res[f'Base_Pred_{target}'] = y_base_pred[:, i]

    Y_exp = df[targets_exp].values
    Y_residuals_true = Y_exp - y_base_pred

    rf_residual = SafeResidualModel(n_estimators=300, max_depth=12, random_state=rdst)
    rf_residual.fit(X_res, Y_residuals_true)

    joblib.dump(rf_residual, "Residual_RF_Model.joblib")




    y_residuals_pred = rf_residual.predict(X_res)


    y_final_pred = y_base_pred + y_residuals_pred





    if not os.path.exists(test_file):
        print(f"⚠️ Test-set file {test_file} not found; skipping test-set validation.")
    else:
        df_test = pd.read_csv(test_file)


        df_test['Conv_CH4_exp'] = 1.0 - 2.0 * df_test['CH4-FID']
        df_test['Conv_CO2_exp'] = 1.0 - 2.0 * df_test['CO2']


        flow_test = df_test.get('Flow_sccm_x', df_test['Flow_sccm'])
        power_test = df_test.get('Sim_mean_power_W', df_test['Sim_mean_power_W'])


        if 'R_time_s' not in df_test.columns:
            Area_mm2 = np.pi * ((4.0 + df_test['Gap_mm']) ** 2 - 16.0)
            Volume_cm3 = Area_mm2 * 50.0 / 1000.0
            df_test['R_time_s'] = Volume_cm3 / (flow_test / 60.0)


        df_test['log_eps'] = np.log10(df_test['Material'].map(EPS_MAP).fillna(5.0))
        epsilon = 1e-6

        v_eff_test = K * (np.power(df_test['Sim_power_weighted_Vg_kV'] + epsilon, A)) * \
                     (np.power(df_test['Sim_pulse_duty_pct'] / 100.0 + epsilon, B)) / \
                     (np.power(df_test['Half_cycle_pulse_count_N'] + epsilon, C))

        epsilon_log = 1e-6
        df_test['log_Cd'] = np.log10(df_test['Pred_Cd_real'] + epsilon_log)




        X_base_test = pd.DataFrame({
            'V_eff_kV': v_eff_test,
            'd_gap_mm': df_test['Gap_mm'],
            'Flow_sccm': flow_test,
            'P_Setpoint_W': power_test,
            'ratio': 0.5,
            'sigma_mm': D * np.power(df_test['Gap_mm'] + epsilon, E) * \
                        np.power(df_test['log_eps'] + epsilon, F) * \
                        np.power((df_test['Pred_Cd_real'] / df_test['Pred_Cg_real']) + epsilon, G),
            'R_time_s': df_test['R_time_s']
        })
        y_base_pred_test = rf_chem_base.predict(X_base_test)[:, :7]


        df_test['log_eps'] = np.log10(df_test['Material'].map(EPS_MAP).fillna(5.0))
        X_res_test = pd.DataFrame({
            'log_eps': df_test['log_eps'],
            'Pred_Cd_real': df_test['Pred_Cd_real'],
            'Pred_Cg_real': df_test['Pred_Cg_real'],
            'Voltage_kV': df_test['Peak_to_peak_voltage_kV'],
            'Freq_kHz': df_test['Frequency_kHz'],
            'Gap_mm': df_test['Gap_mm'],
            'Flow_sccm': flow_test,
            'Pred_Vb_real': df_test['Pred_Vb_real'],
            'Pred_Vs_real': df_test['Pred_Vs_real'],
            'Pred_kp_real': df_test['Pred_kp_real'],
            'P_sim_W': power_test,
            'Vg_sim_kV': df_test['Sim_power_weighted_Vg_kV'],
            'Duty_sim': df_test['Sim_pulse_duty_pct']
        })


        for i, target in enumerate(targets_exp):
            X_res_test[f'Base_Pred_{target}'] = y_base_pred_test[:, i]


        y_residuals_pred_test = rf_residual.predict(X_res_test)


        y_final_pred_test = y_base_pred_test + y_residuals_pred_test
        Y_exp_test = df_test[targets_exp].values

        import os
        import numpy as np
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


        mpl.rcParams['font.family'] = 'sans-serif'
        mpl.rcParams['font.sans-serif'] = ['FangSong', 'STFangsong', 'SimHei']
        mpl.rcParams['axes.unicode_minus'] = False


        mpl.rcParams['mathtext.fontset'] = 'custom'
        mpl.rcParams['mathtext.rm'] = 'Times New Roman'
        mpl.rcParams['mathtext.default'] = 'rm'
        mpl.rcParams['mathtext.it'] = 'Times New Roman:italic'
        mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold'

        mpl.rcParams['xtick.labelsize'] = 20
        mpl.rcParams['ytick.labelsize'] = 20
        mpl.rcParams['axes.linewidth'] = 1.5
        mpl.rcParams['xtick.direction'] = 'in'
        mpl.rcParams['ytick.direction'] = 'in'
        mpl.rcParams['axes.labelsize'] = 22

        mpl.rcParams['xtick.major.pad'] = 8
        mpl.rcParams['ytick.major.pad'] = 8

        legend_font_prop = font_manager.FontProperties( size=13)


        labels_cn = [
            r'$CH_4$ conversion', r'$CO_2$ conversion',
            r'$H_2$ fraction', r'$CO$ fraction',
            r'$C_2H_6$ fraction', r'$C_2H_4$ fraction', r'$C_2H_2$ fraction'
        ]
        tags = ['CH4_Conv', 'CO2_Conv', 'H2_Yield', 'CO_Yield', 'C2H6_Yield', 'C2H4_Yield', 'C2H2_Yield']

        MAT_PALETTE = {
            'Quartz': '#2ca02c', 'Alumina': '#ff7f0e', 'AL2O3': '#ff7f0e',
            'PTFE': '#9467bd',  'Default': '#7f7f7f',
        }



        def get_metrics_text(name, r2, rmse, mae, decimals=2):

            return (f"{name}:\n"
                    '$\mathrm{R^2}$'f"$ = {r2:.3f}$\n"
                    '$\mathrm{RMSE}$'f"$ = {rmse * 100:.{decimals}f}\\%$\n"
                    '$\mathrm{MAE}$'f"$ = {mae * 100:.{decimals}f}\\%$")


        def scatter_by_material(ax, x, y, mats, is_train, mode):
            unique_mats = np.unique(mats)
            for m_name in unique_mats:
                idx = (mats == m_name)
                c = MAT_PALETTE.get(m_name, MAT_PALETTE['Default'])

                if is_train:
                    f_color = 'none' if mode == 'Combined' else c
                    ax.scatter(x[idx] * 100, y[idx] * 100, facecolors=f_color, edgecolors=c,
                               s=45, marker='o', linewidth=1.2, alpha=0.6, label=f'Training-{m_name}', zorder=2)
                else:
                    ax.scatter(x[idx] * 100, y[idx] * 100, color=c, s=60, marker='^',
                               edgecolors='k', linewidth=0.8, alpha=0.9, label=f'Test-{m_name}', zorder=3)



        res_dir = "final_plots"
        os.makedirs(res_dir, exist_ok=True)

        y_true_train, y_final_train = Y_exp, y_final_pred
        mat_train = df['Material'].values
        y_true_test, y_final_test = Y_exp_test, y_final_pred_test
        mat_test = df_test['Material'].values

        for mode in ['Train', 'Test', 'Combined']:
            m_dir = f"{res_dir}/{mode}"
            os.makedirs(m_dir, exist_ok=True)
            for i in range(7):
                fig, ax = plt.subplots(figsize=(7, 7))
                ax.set_box_aspect(1)

                xt, yt = y_true_train[:, i], y_final_train[:, i]
                xv, yv = y_true_test[:, i], y_final_test[:, i]
                r2_tr, rmse_tr, mae_tr = r2_score(xt, yt), np.sqrt(mean_squared_error(xt, yt)), mean_absolute_error(xt,
                                                                                                                    yt)
                r2_te, rmse_te, mae_te = r2_score(xv, yv), np.sqrt(mean_squared_error(xv, yv)), mean_absolute_error(xv,
                                                                                                                    yv)

                if mode == 'Train':
                    scatter_by_material(ax, xt, yt, mat_train, True, mode)
                elif mode == 'Test':
                    scatter_by_material(ax, xv, yv, mat_test, False, mode)
                else:
                    scatter_by_material(ax, xt, yt, mat_train, True, mode)
                    scatter_by_material(ax, xv, yv, mat_test, False, mode)

                v_max = max(np.concatenate([xt, yt, xv, yv]).max() * 1.1, 0.01) * 100
                ax.plot([0, v_max], [0, v_max], color='grey', ls='--', lw=1.5, zorder=1)


                ax.set_xlabel(fr'Measured {labels_cn[i]} $(\%)$')
                ax.set_ylabel(fr'Model-predicted {labels_cn[i]} $(\%)$')


                dec = 3 if i in [4, 5, 6] else 2


                if mode in ['Train', 'Combined']:
                    ax.text(0.04, 0.96, get_metrics_text("Train Set", r2_tr, rmse_tr, mae_tr, dec),
                            transform=ax.transAxes, va='top', fontname='Times New Roman', fontsize=12,
                            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
                if mode in ['Test', 'Combined']:
                    px = 0.25 if mode == 'Combined' else 0.04
                    ax.text(px, 0.96, get_metrics_text("Test Set", r2_te, rmse_te, mae_te, dec),
                            transform=ax.transAxes, va='top', fontname='Times New Roman', fontsize=12,
                            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

                ax.legend(loc='lower right', frameon=False, prop=legend_font_prop, ncol=2)
                ax.set_xlim(0, v_max);
                ax.set_ylim(0, v_max)


                plt.setp(ax.get_xticklabels(), fontname="Times New Roman")
                plt.setp(ax.get_yticklabels(), fontname="Times New Roman")

                plt.savefig(f"{m_dir}/Plot_{tags[i]}.png", dpi=500, bbox_inches='tight')
                plt.close()


        print("Generating collages...")
        COLLAGES = [('1_conversion_1x2.png', [0, 1]), ('2_syngas_1x2.png', [2, 3]), ('3_byproducts_1x3.png', [4, 5, 6])]
        for mode in ['Train', 'Test', 'Combined']:
            c_dir = f"{res_dir}/collages/{mode}"
            os.makedirs(c_dir, exist_ok=True)
            for filename, indices in COLLAGES:
                n = len(indices)
                fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
                if n == 1: axes = [axes]
                p_letters = ['(c)', '(d)', '(c)']
                for idx, i in enumerate(indices):
                    ax = axes[idx]
                    ax.set_box_aspect(1)
                    xt, yt = y_true_train[:, i], y_final_train[:, i]
                    xv, yv = y_true_test[:, i], y_final_test[:, i]
                    r2_tr, rmse_tr, mae_tr = r2_score(xt, yt), np.sqrt(mean_squared_error(xt, yt)), mean_absolute_error(
                        xt, yt)
                    r2_te, rmse_te, mae_te = r2_score(xv, yv), np.sqrt(mean_squared_error(xv, yv)), mean_absolute_error(
                        xv, yv)

                    if mode == 'Train':
                        scatter_by_material(ax, xt, yt, mat_train, True, mode)
                    elif mode == 'Test':
                        scatter_by_material(ax, xv, yv, mat_test, False, mode)
                    else:
                        scatter_by_material(ax, xt, yt, mat_train, True, mode)
                        scatter_by_material(ax, xv, yv, mat_test, False, mode)

                    v_max = max(xt.max(), yt.max(), xv.max(), yv.max()) * 100 * 1.1
                    ax.plot([0, v_max], [0, v_max], color='grey', ls='--', lw=1.5)

                    ax.set_xlabel(fr'Measured {labels_cn[i]} ($\%$)')
                    ax.set_ylabel(fr'Model-predicted {labels_cn[i]} ($\%$)')


                    dec = 3 if i in [4, 5, 6] else 2

                    if mode in ['Train', 'Combined']:
                        ax.text(0.04, 0.96, get_metrics_text("Training set", r2_tr, rmse_tr, mae_tr, dec),
                                transform=ax.transAxes, va='top', fontsize=13)
                    if mode in ['Test', 'Combined']:
                        px = 0.350 if mode == 'Combined' else 0.04
                        ax.text(px, 0.96, get_metrics_text("Test set", r2_te, rmse_te, mae_te, dec),
                                transform=ax.transAxes,
                                va='top', fontsize=13)


                    ax.text(-0.1, 1.02, p_letters[idx], transform=ax.transAxes, fontsize=22,fontname='Times New Roman')

                    ax.set_xlim(0, v_max);
                    ax.set_ylim(0, v_max)

                    ax.legend(loc='lower right', frameon=False, prop=legend_font_prop, ncol=1, handletextpad=0.0,columnspacing=0.1)


                    plt.setp(ax.get_xticklabels(), fontname="Times New Roman")
                    plt.setp(ax.get_yticklabels(), fontname="Times New Roman")

                plt.savefig(f"{c_dir}/{filename}", dpi=500, bbox_inches='tight')
                plt.close()





        mpl.rcParams['font.family'] = 'sans-serif'
        mpl.rcParams['font.sans-serif'] = ['Arial']
        mpl.rcParams['mathtext.fontset'] = 'custom'
        mpl.rcParams['mathtext.rm'] = 'Arial'
        mpl.rcParams['mathtext.it'] = 'Arial:italic'
        mpl.rcParams['mathtext.bf'] = 'Arial:bold'

        legend_font_prop_en = font_manager.FontProperties(family='Arial', size=13)


        labels_en = [
            r'$CH_4$ Conversion', r'$CO_2$ Conversion',
            r'$H_2$ Concentration', r'$CO$ Concentration',
            r'$C_2H_6$ Concentration', r'$C_2H_4$ Concentration', r'$C_2H_2$ Concentration'
        ]



        def scatter_by_material_en(ax, x, y, mats, is_train, mode):
            unique_mats = np.unique(mats)
            for m_name in unique_mats:
                idx = (mats == m_name)
                c = MAT_PALETTE.get(m_name, MAT_PALETTE['Default'])


                en_map = {'Quartz': 'Quartz', 'Alumina': 'Alumina', 'PTFE': 'PTFE',
                          'Quartz': 'Quartz', 'Alumina': 'Alumina', 'PTFE': 'PTFE'}
                m_name_en = en_map.get(m_name, m_name)

                if is_train:
                    f_color = 'none' if mode == 'Combined' else c
                    ax.scatter(x[idx] * 100, y[idx] * 100, facecolors=f_color, edgecolors=c,
                               s=45, marker='o', linewidth=1.2, alpha=0.6, label=f'Train-{m_name_en}', zorder=2)
                else:
                    ax.scatter(x[idx] * 100, y[idx] * 100, color=c, s=60, marker='^',
                               edgecolors='k', linewidth=0.8, alpha=0.9, label=f'Test-{m_name_en}', zorder=3)



        for mode in ['Train', 'Test', 'Combined']:
            c_dir_en = f"{res_dir}/collages_en/{mode}"
            os.makedirs(c_dir_en, exist_ok=True)

            for filename, indices in COLLAGES:
                n = len(indices)
                fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
                if n == 1: axes = [axes]
                p_letters = ['(a)', '(b)', '(c)']

                for idx, i in enumerate(indices):
                    ax = axes[idx]
                    ax.set_box_aspect(1)
                    xt, yt = y_true_train[:, i], y_final_train[:, i]
                    xv, yv = y_true_test[:, i], y_final_test[:, i]

                    r2_tr = r2_score(xt, yt)
                    rmse_tr = np.sqrt(mean_squared_error(xt, yt))
                    mae_tr = mean_absolute_error(xt, yt)

                    r2_te = r2_score(xv, yv)
                    rmse_te = np.sqrt(mean_squared_error(xv, yv))
                    mae_te = mean_absolute_error(xv, yv)

                    if mode == 'Train':
                        scatter_by_material_en(ax, xt, yt, mat_train, True, mode)
                    elif mode == 'Test':
                        scatter_by_material_en(ax, xv, yv, mat_test, False, mode)
                    else:
                        scatter_by_material_en(ax, xt, yt, mat_train, True, mode)
                        scatter_by_material_en(ax, xv, yv, mat_test, False, mode)

                    v_max = max(xt.max(), yt.max(), xv.max(), yv.max()) * 100 * 1.1
                    ax.plot([0, v_max], [0, v_max], color='grey', ls='--', lw=1.5)


                    ax.set_xlabel(fr'Experimental {labels_en[i]} (%)', fontname='Arial', fontsize=20)
                    ax.set_ylabel(fr'Predicted {labels_en[i]} (%)', fontname='Arial', fontsize=20)


                    dec = 3 if i in [4, 5, 6] else 2


                    if mode in ['Train', 'Combined']:
                        ax.text(0.04, 0.96, get_metrics_text("Train set", r2_tr, rmse_tr, mae_tr, dec),
                                transform=ax.transAxes, va='top', fontsize=13, fontname='Arial')
                    if mode in ['Test', 'Combined']:
                        px = 0.350 if mode == 'Combined' else 0.04
                        ax.text(px, 0.96, get_metrics_text("Test set", r2_te, rmse_te, mae_te, dec),
                                transform=ax.transAxes, va='top', fontsize=13, fontname='Arial')


                    ax.text(-0.1, 1.02, p_letters[idx], transform=ax.transAxes, fontsize=20, fontname='Arial')

                    ax.set_xlim(0, v_max)
                    ax.set_ylim(0, v_max)


                    ax.legend(loc='lower right', frameon=False, prop=legend_font_prop_en, ncol=1, handletextpad=0.0,
                              columnspacing=0.1)


                    plt.setp(ax.get_xticklabels(), fontname="Arial", fontsize=18)
                    plt.setp(ax.get_yticklabels(), fontname="Arial", fontsize=18)


                filename_en = filename.replace('.png', '_EN.png')
                plt.savefig(f"{c_dir_en}/{filename_en}", dpi=500, bbox_inches='tight')
                plt.close()




        train_data_dict = {
            'Dataset': ['Train'] * len(mat_train),
            'Material': mat_train
        }
        for i, tag in enumerate(tags):
            train_data_dict[f'{tag}_True'] = y_true_train[:, i]
            train_data_dict[f'{tag}_Pred'] = y_final_train[:, i]


        test_data_dict = {
            'Dataset': ['Test'] * len(mat_test),
            'Material': mat_test
        }
        for i, tag in enumerate(tags):
            test_data_dict[f'{tag}_True'] = y_true_test[:, i]
            test_data_dict[f'{tag}_Pred'] = y_final_test[:, i]


        df_plot_train = pd.DataFrame(train_data_dict)
        df_plot_test = pd.DataFrame(test_data_dict)
        df_plot_all = pd.concat([df_plot_train, df_plot_test], ignore_index=True)


        excel_filename = os.path.join(res_dir, "collages_all_data_points_summary.xlsx")


        try:
            df_plot_all.to_excel(excel_filename, index=False, engine='openpyxl')
        except ImportError:

            excel_filename = excel_filename.replace('.xlsx', '.csv')
            df_plot_all.to_csv(excel_filename, index=False, encoding='utf-8-sig')

