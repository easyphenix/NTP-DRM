import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error 
import os





INPUT_FILE = "master_all_params_predictions_with_sim_features.csv"  
OUTPUT_IMAGE = "power_prediction_training.png"


TRUE_COL = 'Power_W'
PRED_COL = 'Sim_mean_power_W'




CATEGORY_COL = 'Material'  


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





def plot_custom_fitting(df, x_col, y_col, cat_col, save_path):
    set_academic_style()

    
    if x_col not in df.columns or y_col not in df.columns:
        print(f"❌ Error: column '{x_col}' or '{y_col}' not found in the table. Check the column names.")
        return

    df_valid = df.dropna(subset=[x_col, y_col, cat_col]).copy()
    
    material_map = {
        'Alumina': 'Alumina',
        'PTFE': 'PTFE',
        'Quartz': 'Quartz'
    }
    df_valid[cat_col] = df_valid[cat_col].replace(material_map)
    if df_valid.empty:
        print("❌ Error: the selected columns contain no valid data (all empty).")
        return

    fig, ax = plt.subplots(figsize=(7, 6))

    
    categories = df_valid[cat_col].unique()
    colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2']
    markers = ['o', 's', '^', 'D', 'v', 'p', '*']

    
    min_val = min(df_valid[x_col].min(), df_valid[y_col].min())
    max_val = max(df_valid[x_col].max(), df_valid[y_col].max()) * 1.1
    
    
    plot_min = 0
    
    ax.plot([plot_min, max_val], [plot_min, max_val], color='black', linestyle='-', linewidth=1.5, alpha=0.5, zorder=1)

    
    for i, cat in enumerate(categories):
        sub_df = df_valid[df_valid[cat_col] == cat]
        ax.scatter(sub_df[x_col], sub_df[y_col],
                   label=str(cat),
                   color=colors[i % len(colors)],
                   marker=markers[i % len(markers)],
                   s=60, alpha=0.85, edgecolors='black', linewidth=0.8, zorder=3)  

    
    r2 = r2_score(df_valid[x_col], df_valid[y_col])
    rmse = np.sqrt(mean_squared_error(df_valid[x_col], df_valid[y_col]))
    mae = mean_absolute_error(df_valid[x_col], df_valid[y_col])  

    
    metrics_text = f'$R^2 = {r2:.3f}$\n$MAE = {mae:.2f}$ W\n$RMSE = {rmse:.2f}$ W'
    metrics_text = f'$\\mathrm{{R^2}} = {r2:.3f}$\n$\\mathrm{{MAE}} = {mae:.2f}$ $\\mathrm{{W}}$\n$\\mathrm{{RMSE}} = {rmse:.2f}$ $\\mathrm{{W}}$'
    ax.text(0.05, 0.76, metrics_text, transform=ax.transAxes,
            fontsize=TICK_FONT_SIZE, fontname='Arial', zorder=4)

    
    ax.set_xlim(plot_min, max_val)
    ax.set_ylim(plot_min, max_val)

    
    
    

    
    
    ax.set_xlabel('Experimental Discharge Power ($\mathrm{W}$)', fontname='Arial', fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel('Predicted Discharge Power ($\mathrm{W}$)', fontname='Arial', fontsize=LABEL_FONT_SIZE)
    ax.text(-0.1, 1.01, '(a)', transform=ax.transAxes,
            fontsize=LABEL_FONT_SIZE, fontname='Arial')  


    
    ax.legend(loc='lower right', frameon=False, edgecolor='lightgray',
              prop={'family': 'Arial', 'size': LEGEND_FONT_SIZE})

    plt.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.12)
    plt.savefig(save_path, dpi=500)


    plt.close()

    print(f"🎉 Plot saved to: {save_path}")





if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"❌ File not found: {INPUT_FILE}. Check the path.")
    else:
        
        if INPUT_FILE.endswith('.csv'):
            df_main = pd.read_csv(INPUT_FILE)
        else:
            df_main = pd.read_excel(INPUT_FILE)

        plot_custom_fitting(df_main, TRUE_COL, PRED_COL, CATEGORY_COL, OUTPUT_IMAGE)