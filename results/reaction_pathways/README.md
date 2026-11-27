# Product pathways and local reaction-rate sensitivities

The three reaction-flux arrays (`quartz_replay.flux.npz`, `width_replay.flux.npz`, `voltage_replay.flux.npz`) store integrated mass-fraction changes across the 16 coupling intervals for the reference quartz case (1.0 mm gap, 35 W) and the two standalone PZT effective-voltage perturbation states (1.278 and 2.296 kV at 12.5 mm gap, 28.7 W, 0.5995 mm field width).

`finite_difference_sensitivity.csv` lists local logarithmic sensitivities for four selected reactions and four outputs evaluated with paired 0.9 / 1.1 rate multipliers, with electron-impact rate coefficients and prescribed fields held fixed within each interval while gas composition and temperature evolve. `sensitivity_step_check.csv` verifies step-size stability using 0.95 / 1.05 multipliers for two electron-impact channels (maximum absolute difference 0.0011).

Fig. 6 and Supplementary Fig. 9 are generated from these files by `scripts/figures/plot_fig6.py`.
