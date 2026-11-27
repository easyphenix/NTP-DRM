"""Reference geometric-prior capacitance and Paschen breakdown expressions.

Cd_theo[pF] = unit(material) * eps_r
    unit = e0 * Sd (dimensionless-normalised); quartz uses a slightly different
    effective-area constant than alumina and PTFE.
Cg_theo[pF] = K_g / gap_mm
Vb_theo[V]  = Paschen: Bpd / (ln(Apd) - ln(ln(1+1/gamma))), gamma = 0.02.

Constants are calibrated on the 168 conventional-dielectric records so downstream
calculations use the same prior basis as the electrical correction factors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

E0 = 8.8541878128e-12


def _paschen(d_mm, a, b):
    d = np.asarray(d_mm, dtype=float) * 1e-3
    return b * d / (np.log(a * d) - np.log(np.log(2.0)))


def fit_constants(master: pd.DataFrame) -> dict:
    eps = {"Quartz": 3.8, "Alumina": 9.8, "PTFE": 2.1}
    unit = (master["theo_Cd_pF"] / master["material"].map(eps)).groupby(master["material"]).median()
    kg = (master["theo_Cg_pF"] * master["gap_mm"]).median()
    pts = master.groupby("gap_mm")["theo_Vb_V"].first()
    popt, _ = curve_fit(_paschen, pts.index.to_numpy(float), pts.to_numpy(float),
                        p0=[1.5e5, 2.26e7], maxfev=100000)
    c = {"cd_unit": {k: float(v) for k, v in unit.items()},
         "default_cd_unit": float(unit[["Alumina", "PTFE"]].median()) if "Alumina" in unit else float(unit.median()),
         "kg_pf_mm": float(kg), "paschen_a": float(popt[0]), "paschen_b": float(popt[1])}
    # exact reproduction check
    cd = master["material"].map(lambda m: c["cd_unit"].get(m, c["default_cd_unit"])) * master["material"].map(eps)
    assert np.allclose(cd, master["theo_Cd_pF"], rtol=1e-9), "prior Cd convention mismatch"
    assert np.allclose(c["kg_pf_mm"] / master["gap_mm"], master["theo_Cg_pF"], rtol=1e-9), "prior Cg mismatch"
    vb = _paschen(master["gap_mm"], c["paschen_a"], c["paschen_b"])
    assert np.allclose(vb, master["theo_Vb_V"], rtol=1e-9), "prior Vb mismatch"
    return c


def priors(material: str, gap_mm: float, eps_r: float, c: dict) -> tuple[float, float, float]:
    cd = c["cd_unit"].get(material, c["default_cd_unit"]) * eps_r
    cg = c["kg_pf_mm"] / gap_mm
    vb = float(_paschen(gap_mm, c["paschen_a"], c["paschen_b"]))
    return cd, cg, vb


def cylindrical_priors(eps_r: float, r_inner_mm: float, r_outer_mm: float,
                       wall_outer_mm: float, length_mm: float) -> tuple[float, float]:
    """Coaxial gas-gap and wall capacitances (pF) for the large PZT fixture."""
    L = length_mm * 1e-3
    cg = E0 * 2 * np.pi * L / np.log(r_outer_mm / r_inner_mm) * 1e12
    cd = E0 * eps_r * 2 * np.pi * L / np.log(wall_outer_mm / r_outer_mm) * 1e12
    return cd, cg
