# Figure and data index

Submitted figures (v1.0.0) are stored in `figures/approved/` (graphical abstract in `figures/toc/`). Running `reproduce.py` writes regenerated figures to `build/figures/` and `build/toc/`.

| Figure | Source data | Script / generation |
| --- | --- | --- |
| 1 | `data/processed/master_electrical_168.csv`, `figures/source_data/Fig3b_fixed35_waveform.csv`, and reactor geometry in Methods and Supplementary Fig. 1 | `scripts/figures/plot_fig1.py` |
| 2 | `results/f1_oracle_k/f1_summary.csv`, `figures/source_data/Fig2b_predictions.csv`, and `figures/source_data/Fig2b_same_power_voltage_control.csv` | `scripts/mapping/recalculate.py` and `scripts/figures/plot_fig2.py` |
| 3 | `figures/source_data/Fig3b_fixed35_waveform.csv` and `results/screening_35w/` | `scripts/mapping/screen_35w.py` and `scripts/figures/plot_fig3.py` |
| 4 | Raw waveforms `18.csv`, `18-1.csv`, `18-2.csv`, `PZT.csv`, `data/processed/master_electrical_168.csv`, and `data/figure_replay/pzt_frozen_adapter.json` | `scripts/figures/plot_fig4.py` (verifies against `results/figure_evidence/Fig4_*.csv`) |
| 5 | `figures/source_data/Fig5_fixed29_{states,profiles,kinetics}.csv` | `scripts/mapping/pzt_matched_power.py` (`--with-kinetics` reruns BOLOS) and `scripts/figures/plot_fig5.py` |
| 6 | `figures/source_data/Fig6_sensitivity.csv`, `Fig6_H2_contributions.csv`, and `results/reaction_pathways/` | `scripts/figures/plot_fig6.py` |
| S1 | Experimental apparatus schematic | `scripts/figures/plot_figs1.py` |
| S2 | `FigS2_calibration.csv`, `FigS2_oof.csv`, `results/A2_electrical/`, and `results/A3b_electrical_protocols/` | `scripts/02_electrical_model.py`, `scripts/03b_electrical_protocols.py` |
| S3 | `FigS3_predictions.csv`, `FigS3_metrics.csv`, and `results/A3_chemistry/` | `scripts/03_chemistry_model.py` |
| S4 | `Fig3a_fixed35_baseline.csv` and `Fig3b_fixed35_waveform.csv` | `scripts/figures/plot_fig3.py` |
| S5–S8 | Reaction-network, sensitivity and contribution tables in `figures/archive_data/` | Saved kinetic outputs in `figures/archive_data/` |
| S9 | `FigS9_quartz_sensitivity.csv` | `scripts/figures/plot_fig6.py` |
| S10–S11 | SHAP feature-importance analyses for major and trace species | Bundled supplementary artwork |
| S12–S14 | `figures/archive_data/Fig1_qc.csv`, `Fig1_waveform.csv`, and `results/A2_electrical/` | Electrical diagnostics |
| S15–S18 | Simulator fidelity comparisons and voltage sweep in `figures/archive_data/`, `data/original/legacy/`, and `results/A3_chemistry/` | Simulator evaluation outputs |
| S19 | `figures/archive_data/FigS8_quartz_axial.csv` and `FigS8_pzt_axial.csv` | Axial kinetic profiles |
| TOC | PZT current reconstruction in `results/figure_evidence/Fig4_pzt_reconstruction.csv` | `scripts/figures/draw_toc.py` (`TOC.{png,pdf,svg,tiff}`) |

Additional tables in `figures/source_data/` (`composition_calibration_coefficients.csv`, `pzt_residual_attenuation_scan.csv`, `pzt_residual_attenuation_summary.csv`) store the composition calibration parameters and PZT residual-attenuation scan. Tables under `figures/archive_data/` retain their original export filenames.

The PZT energy scenario pairs the separate 29.05 W waveform and GC composition records under the elemental-balance assumptions in Supplementary Methods M7 (`scripts/12_mass_balance.py`).
