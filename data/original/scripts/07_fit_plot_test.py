import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import os




TRAIN_FILE = "master_all_params_predictions_with_sim_features.csv"  
TEST_FILE = "external_test_predictions_with_sim_features.csv"
OUTPUT_IMAGE = "power_prediction_test.png"





TRUE_COL = 'Power_W'
PRED_COL = 'Sim_mean_power_W'
ERROR_UNIT = 'W'


TRAIN_METRICS = ['R2', 'RMSE']
TEST_METRICS = ['MAPE', 'MAE', 'RMSE']

LABEL_FONT_SIZE = 22
TICK_FONT_SIZE = 20
LEGEND_FONT_SIZE = 20





def set_academic_style():
    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial']
    mpl.rcParams['axes.unicode_minus'] = False
    mpl.rcParams['axes.linewidth'] = 1.5
    mpl.rcParams['xtick.direction'] = 'in'
    mpl.rcParams['ytick.direction'] = 'in'
    mpl.rcParams['xtick.major.width'] = 1.2
    mpl.rcParams['ytick.major.width'] = 1.2
    mpl.rcParams['xtick.labelsize'] = TICK_FONT_SIZE
    mpl.rcParams['ytick.labelsize'] = TICK_FONT_SIZE

    
    mpl.rcParams['mathtext.fontset'] = 'custom'
    mpl.rcParams['mathtext.rm'] = 'Arial'
    mpl.rcParams['mathtext.it'] = 'Arial:italic'
    mpl.rcParams['mathtext.bf'] = 'Arial:bold'
    mpl.rcParams['mathtext.default'] = 'it'  







def generate_metrics_text(y_true, y_pred, metrics_list):
    lines = []



    for m in metrics_list:
        m_upper = m.upper()
        if m_upper == 'R2':
            r2 = r2_score(y_true, y_pred)
            
            lines.append(f"  $\\mathrm{{R^2}} = {r2:.3f}$")

        elif m_upper == 'RMSE':
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            
            lines.append(f"  $\\mathrm{{RMSE}} = {rmse:.2f}$ $\\mathrm{{{ERROR_UNIT}}}$")

        elif m_upper == 'MAE':
            mae = mean_absolute_error(y_true, y_pred)
            
            lines.append(f"  $\\mathrm{{MAE}} = {mae:.2f}$ $\\mathrm{{{ERROR_UNIT}}}$")

        elif m_upper == 'MAPE':
            mask = y_true != 0
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            
            lines.append(f"  $\\mathrm{{MAPE}} = {mape:.2f}$%")

    return "\n".join(lines)





def plot_simple_train_test_fitting(df_train, df_test, x_col, y_col, save_path):
    set_academic_style()

    
    df_train_valid = df_train.dropna(subset=[x_col, y_col]).copy()
    df_test_valid = df_test.dropna(subset=[x_col, y_col]).copy()

    fig, ax = plt.subplots(figsize=(7, 6))

    all_true = pd.concat([df_train_valid[x_col], df_test_valid[x_col]])
    all_pred = pd.concat([df_train_valid[y_col], df_test_valid[y_col]])

    min_val = min(all_true.min(), all_pred.min())
    max_val = max(all_true.max(), all_pred.max()) * 1.1
    plot_min = 0

    
    ax.plot([plot_min, max_val], [plot_min, max_val], color='black', linestyle='-', linewidth=1.5, alpha=0.5, zorder=1)

    
    if not df_train_valid.empty:
        ax.scatter(df_train_valid[x_col], df_train_valid[y_col],
                   color='gray', marker='o', s=40, alpha=0.3, zorder=2, label='Train')

    
    if not df_test_valid.empty:
        ax.scatter(df_test_valid[x_col], df_test_valid[y_col],
                   color='#d62728', marker='o', s=60, alpha=0.9,
                   edgecolors='black', linewidth=0.8, zorder=3, label='Test') 

    
    
    text_test = generate_metrics_text(df_test_valid[x_col], df_test_valid[y_col], TEST_METRICS)
    final_text = text_test

    ax.text(0.05, 0.95, final_text, transform=ax.transAxes,
            fontsize=TICK_FONT_SIZE, fontname='Arial', zorder=4,
            verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    ax.text(-0.1, 1.01, '(b)', transform=ax.transAxes,
            fontsize=LABEL_FONT_SIZE, fontname='Arial')  

    
    mpl.rcParams['mathtext.fontset'] = 'custom'
    mpl.rcParams['mathtext.rm'] = 'Arial'
    mpl.rcParams['mathtext.it'] = 'Arial:italic'
    mpl.rcParams['mathtext.bf'] = 'Arial:bold'
    mpl.rcParams['mathtext.default'] = 'rm'  

    
    ax.set_xlim(plot_min, max_val)
    ax.set_ylim(plot_min, max_val)
    ax.set_xlabel('Experimental Discharge Power ($\mathrm{W}$)', fontname='Arial', fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel('Predicted Discharge Power ($\mathrm{W}$)', fontname='Arial', fontsize=LABEL_FONT_SIZE)



    
    ax.legend(loc='lower right', frameon=False,
              prop={'family': 'Arial', 'size': LEGEND_FONT_SIZE})

    plt.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.12)
    plt.savefig(save_path, dpi=500)
    plt.close()

    print(f"🎉 Combined plot saved to: {save_path}")


if __name__ == "__main__":
    if not os.path.exists(TRAIN_FILE):
        print(f"❌ Training set not found: {TRAIN_FILE}")
    elif not os.path.exists(TEST_FILE):
        print(f"❌ Test set not found: {TEST_FILE}")
    else:
        def load_data(path):
            return pd.read_csv(path) if path.endswith('.csv') else pd.read_excel(path)


        df_train = load_data(TRAIN_FILE)
        df_test = load_data(TEST_FILE)
        plot_simple_train_test_fitting(df_train, df_test, TRUE_COL, PRED_COL, OUTPUT_IMAGE)