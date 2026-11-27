"""Geometry-constrained extension of the simulation-library width rule (v1.0.0)."""

import numpy as np

from calibrate_chemical_inputs import field_width

ANCHOR_GAPS_MM = (3., 14.)
# The 4 mm electrode is the wide-gap reference geometry, not a measured
# geometry for the historical 14 mm simulation rows.
ANCHOR_RADII_MM = (3., 4.)
# Empirical field-width coefficients retained from the archived empirical mapping.
WIDTH_SCALE_MM = 1.8665646639304112
WIDTH_GAP_EXPONENT = .0314219080967658
WIDTH_LOG_PERMITTIVITY_EXPONENT = 1.0625941957969498
WIDTH_CAPACITANCE_RATIO_EXPONENT = -.3021469941481146
WIDTH_PEAK_PERMITTIVITY = np.exp(-WIDTH_LOG_PERMITTIVITY_EXPONENT / WIDTH_CAPACITANCE_RATIO_EXPONENT)


def _empirical_material_factor(epsilon):
    return np.log10(epsilon)**WIDTH_LOG_PERMITTIVITY_EXPONENT * epsilon**WIDTH_CAPACITANCE_RATIO_EXPONENT


def coax_field_length(gap_mm, inner_radius_mm):
    r"""Return (integral E dr)^2 / integral E^2 dr for charge-free coaxial E."""
    d, a = np.broadcast_arrays(np.asarray(gap_mm, float), np.asarray(inner_radius_mm, float))
    if np.any(~np.isfinite(d+a) | (d <= 0) | (a <= 0)):
        raise ValueError("Gap and inner electrode radius must be finite and positive.")
    return a * (a+d) * np.log1p(d/a)**2 / d


def width_envelope(library, gap_mm):
    return library.loc[library.d_gap_mm.eq(gap_mm)].groupby("V_eff_kV").sigma_mm.max().sort_index()


def anchored_width(voltage, gap, inner_radius, gap_bounds, radius_bounds, voltage_envelopes):
    """Bound the dimensionless sigma/L0 by endpoint values at common voltages."""
    low, high = voltage_envelopes
    voltage_min = max(low.index[0], high.index[0])
    voltage_max = min(low.index[-1], high.index[-1])
    if np.any(~np.isfinite(voltage) | (voltage < voltage_min) | (voltage > voltage_max)):
        raise ValueError(f"Effective voltage must lie within the common {voltage_min:g}–{voltage_max:g} kV range.")
    d0, d1 = gap_bounds
    endpoint_lengths = coax_field_length(gap_bounds, radius_bounds)
    endpoint_widths = np.array([np.interp(voltage, s.index, s) for s in voltage_envelopes])
    scale0, scale1 = np.log(endpoint_widths / endpoint_lengths[:, None])
    theta = (gap-d0) / (d1-d0)
    return coax_field_length(gap, inner_radius) * np.exp((1-theta)*scale0 + theta*scale1)


def screening_width(library, gap_mm, voltage_kv, inner_radius_mm):
    """Return the archived upper width or a geometry-constrained interpolation to 14 mm."""
    d, v, a = np.broadcast_arrays(np.asarray(gap_mm, float), np.asarray(voltage_kv, float),
                                  np.asarray(inner_radius_mm, float))
    if np.any(~np.isfinite(d+v+a) | (d < 1) | (d > ANCHOR_GAPS_MM[1]) | (a <= 0)):
        raise ValueError("The width rule requires 1–14 mm gaps and positive inner electrode radii.")
    if np.any((v < .4) | (v > 2.)):
        raise ValueError("The simulation library covers effective voltages of 0.4–2.0 kV.")
    wide = d > ANCHOR_GAPS_MM[0]
    sigma = np.empty_like(d)
    if np.any(~wide):
        sigma[~wide] = field_width(library, d[~wide], v[~wide], np.ones(np.count_nonzero(~wide)))
    if np.any(wide):
        envelopes = tuple(width_envelope(library, gap) for gap in ANCHOR_GAPS_MM)
        extrapolated = anchored_width(v[wide], d[wide], a[wide], ANCHOR_GAPS_MM,
                                      ANCHOR_RADII_MM, envelopes)
        if np.any(extrapolated <= 0) or np.any(extrapolated > d[wide]):
            raise ValueError("The projected field width lies outside the specified gas gap.")
        sigma[wide] = extrapolated
    return sigma


def screening_width_ceiling(library, gap_mm, voltage_kv, inner_radius_mm):
    """Extend the sampled upper width continuously over 1–20 mm."""
    d, voltage, radius = np.broadcast_arrays(np.asarray(gap_mm, float), np.asarray(voltage_kv, float),
                                             np.asarray(inner_radius_mm, float))
    if np.any(~np.isfinite(d+voltage+radius) | (d < 1.) | (d > 20.)
              | (voltage < .4) | (voltage > 2.) | (radius <= 0.)):
        raise ValueError("Use 1–20 mm gaps, 0.4–2 kV effective voltages and positive electrode radii.")
    ceiling = np.empty_like(d)
    small = d <= 3.
    ceiling[small] = screening_width(library, d[small], voltage[small], radius[small])
    wide = ~small
    if np.any(wide):
        gap, v, a = d[wide], voltage[wide], radius[wide]
        low, high = (width_envelope(library, anchor) for anchor in ANCHOR_GAPS_MM)
        normalized_low = np.interp(v, low.index, low.to_numpy()) / coax_field_length(3., a)
        normalized_high = np.interp(v, high.index, high.to_numpy()) / coax_field_length(14., 4.)
        weight = np.clip((gap-3.)/11., 0., 1.)
        scale = np.exp((1.-weight)*np.log(normalized_low) + weight*np.log(normalized_high))
        ceiling[wide] = coax_field_length(gap, a) * scale
    if np.any((ceiling <= 0.) | (ceiling >= d)):
        raise ValueError("Projected simulation width must fit inside the gap.")
    return ceiling


def empirical_width_factors(gap_mm, epsilon, capacitance_ratio):
    """Separate the empirical field width into its geometry and material factors."""
    gap, eps, ratio = np.broadcast_arrays(np.asarray(gap_mm, float), np.asarray(epsilon, float),
                                          np.asarray(capacitance_ratio, float))
    if np.any(~np.isfinite(gap+eps+ratio) | (gap <= 0.) | (eps <= 1.) | (ratio <= 0.)):
        raise ValueError("The empirical width mapping requires positive gap and capacitances and εr > 1.")
    geometry = (WIDTH_SCALE_MM * gap**WIDTH_GAP_EXPONENT
                * (ratio/eps)**WIDTH_CAPACITANCE_RATIO_EXPONENT)
    return geometry, _empirical_material_factor(eps)


def unified_field_width(library, gap_mm, voltage_kv, inner_radius_mm, epsilon, cd_pf, cg_pf):
    """Limit the geometric width while preserving the empirical permittivity response."""
    cd, cg = np.broadcast_arrays(np.asarray(cd_pf, float), np.asarray(cg_pf, float))
    if np.any(~np.isfinite(cd+cg) | (cd <= 0.) | (cg <= 0.)):
        raise ValueError("Circuit capacitances must be positive and finite.")
    ceiling = screening_width_ceiling(library, gap_mm, voltage_kv, inner_radius_mm)
    geometry, material = empirical_width_factors(gap_mm, epsilon, cd/cg)
    peak = WIDTH_PEAK_PERMITTIVITY
    retention = _empirical_material_factor(np.maximum(epsilon, peak)) / _empirical_material_factor(peak)
    material_ceiling = ceiling * retention
    raw = geometry * material
    # Limit the envelope by the same declining material factor. A fixed ceiling
    # would erase the empirical permittivity response where small gaps constrain width.
    smaller, larger = np.minimum(raw, material_ceiling), np.maximum(raw, material_ceiling)
    return smaller / (1. + (smaller/larger)**4)**.25
