# Numerical verification summary (v1.0.0)

All reproduction checks were verified on Linux with Python 3.12 and the packages listed in `requirements.txt`. Regenerated figures reproduce the numerical values and layouts of the submitted figures in `figures/approved/`.

| Benchmark | Verified result |
| --- | --- |
| Held-out alumina (69 records) | Applied-voltage CH₄ / CO₂ / H₂ / CO MAEs: 24.98 / 29.03 / 8.17 / 14.79 percentage points; same-power regression-voltage control: 7.87 / 8.57 / 4.12 / 5.02; fixed-power waveform mapping: 6.90 / 7.99 / 3.82 / 4.74. |
| Full 35 W electrical sweep | All 1,080 grid cases evaluated; 1,045 converged cases match reference tables, and 33 unbracketed / 2 unresolved cases match reference status flags. |
| Central 35 W screen | All 120 nodes converged within 0.01 W of 35 W; under ideal coaxial capacitances, the PZT geometry gives 79.49% CH₄ and 85.95% CO₂ conversion (clipped at 2.0 kV). |
| 29 W matched-power comparison | Field profiles and PZT residual-attenuation scan match the saved source tables; with the Morgan LXCat collision file, BOLOS mean-electron-energy profiles match across all 8,194 grid points. |
| Reaction pathways (Fig. 6) | Integrated H₂ flux shares and local logarithmic sensitivities match the source tables. |
| Elemental balance & energy | Pairing the experimental GC workbook and 29.05 W waveform power yields 50.87 sccm estimated syngas flow and 9.52 kWh Nm⁻³ discharge electricity for the PZT scenario. |
