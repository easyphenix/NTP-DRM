# Discharge-to-composition Mapping for Plasma Dry Reforming of Methane

Code and data accompanying the article *Discharge-to-composition Mapping for Plasma Dry Reforming of Methane* by Xinpei Wang, Shi-Ya Tang, Chao Qian and Shaodong Zhou (release v1.0.0).

## Reproducing the results

The reference environment is Python 3.12 on Linux (Arial font is used for the reference figure layout).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c MANIFEST.sha256
python reproduce.py
```

The default command refits the Stage-1 random forest on the 2,264 kinetic simulations, applies the calibrated circuit and composition models, and verifies the held-out alumina predictions. It recomputes the 35 W screening compositions on the supplied electrical grid, the conventional 35 W control, the 29 W PZT residual scan and field profiles, and the elemental-balance energy estimates from the experimental workbook. It also reconstructs the Fig. 4 charge–voltage loops and conduction currents from raw waveforms and renders all six main figures, Supplementary Figs. 1, 4 and 9, and the graphical abstract into `build/`.

```bash
python reproduce.py --figures-only
python reproduce.py --screen median --workers 4
python reproduce.py --screen all --workers 4
```

`--screen median` solves the 120-node central electrical grid (including the 105 nodes with relative permittivity above 100); `--screen all` additionally evaluates the eight electrical-parameter sensitivity cases. Numerical assertions compare regenerated outputs with the reference tables. Because PDF metadata and font rasterization depend on the operating system, exact submitted figures are included under `figures/approved/`.

## Repository layout

| Location | Contents |
| --- | --- |
| `data/raw_1022/` | 816 oscilloscope waveform files with checksums, experimental composition workbook and zero-dimensional solver modules |
| `data/processed/` | Processed tables for the 168 calibration records, 75 additional electrical records and 2,264-state simulation library |
| `data/calibration/`, `data/figure_replay/` | Calibrated circuit parameters, electrical traces, composition-correction parameters and PZT waveform fit inputs |
| `scripts/calibration/`, `scripts/mapping/` | Equivalent-circuit calibration, fixed-power mapping, 35 W design screening and PZT diagnostics |
| `results/screening_35w/` | Electrical and chemical screening tables for the central case and eight sensitivity cases |
| `results/reaction_pathways/` | Finite-difference rate sensitivities and integrated reaction-flux arrays for the PZT and quartz kinetic cases |
| `figures/source_data/` | Source data tables for the main figures, supplementary figures and model diagnostics |
| `figures/archive_data/` | Additional source tables for supplementary experimental and simulation comparisons |
| `figures/approved/`, `figures/toc/` | Main figures, supplementary figures and graphical abstract artwork |

The rate-sensitivity bars in Fig. 6 use the saved finite-difference perturbation outputs, while the H₂ pathway shares are aggregated directly from the included reaction-flux arrays. The 14 mm rows in the 2,264-state simulation library are supplied directly in `data/processed/simdb_2264.csv`. Standalone calibration scripts write intermediate outputs into their working directories; run any custom recalibration in a separate copy.

See [FIGURES.md](FIGURES.md) for the mapping between each figure panel and its source data and plotting script.

## External electron-collision data

The default reproduction uses the supplied simulation library and precomputed electron-energy profiles. To rerun the Fig. 5 BOLOS electron-kinetics calculation from scratch, obtain the Morgan electron-collision dataset directly from [LXCat](https://www.lxcat.net/Morgan) under LXCat access and citation terms. The export used in this work contained 125 collision blocks for CH, CH₂, CH₃, CH₄, CO, CO₂, H₂, H₂O, O₂, C₂H₂, C₂H₄, C₂H₆ and C₃H₈ (retrieved 1 March 2026, SHA-256 below):

```text
f262731343d76e3a5f26ef9d845685c7951a2e11d7dba572033d801bcbf8bbda
```

Provide the local file via `NTP_DRM_COLLISION_FILE` or place it at `data/raw_1022/calc/CROSS_SECTION_DRM.dat`, then run:

```bash
NTP_DRM_COLLISION_FILE=/path/to/CROSS_SECTION_DRM.dat python reproduce.py --with-kinetics
```

See [LICENSE](LICENSE), [REUSE_STATUS.md](REUSE_STATUS.md) and [CITATION.cff](CITATION.cff) for licensing and citation details.
