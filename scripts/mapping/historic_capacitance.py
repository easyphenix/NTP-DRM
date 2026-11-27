"""Coaxial and historical capacitance priors."""

import numpy as np

EPSILON_0_PF_M = 8.8541878128

def coaxial_reference_nodes(rows):
    a, wall, length_m = 4., 3.5, .100
    b = a + rows.gap_mm.to_numpy()
    unit = 2*np.pi*EPSILON_0_PF_M*length_m
    return unit*rows.epsilon.to_numpy()/np.log1p(wall/b), unit/np.log1p(rows.gap_mm.to_numpy()/a)



def historical_prior_nodes(rows, master):
    gas_scale = np.median(master.theo_Cg_pF*master.gap_mm)
    dielectric_constants = master.material.map({"PTFE":2.1,"Quartz":3.8,"Alumina":9.8})
    dielectric_scale = np.median(master.theo_Cd_pF/dielectric_constants)
    return dielectric_scale*rows.epsilon.to_numpy(), gas_scale/rows.gap_mm.to_numpy()

