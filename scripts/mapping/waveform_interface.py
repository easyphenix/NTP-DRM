"""Shared voltage, field-width and composition mapping (v1.0.0)."""

import numpy as np

from fixed_power_screening_core import CHEMISTRY, apply_composition_correction
from fit_unified_chemical_residual import decode_composition, encode_composition
from field_width_model import WIDTH_PEAK_PERMITTIVITY, coax_field_length, unified_field_width

VOLTAGE_RANGE_KV = (.4, 2.)
REFERENCE_GAP_MM = 12.5
REFERENCE_RADIUS_MM = 4.


def effective_voltage(gap_mm, radius_mm, epsilon, weighted_gap_voltage_kv, duty, pulses, voltage_scale):
    """Blend the conventional calibration with the geometry-scaled empirical prior."""
    eps, vg, duty, pulses = np.broadcast_arrays(*(np.asarray(x, float) for x in (
        epsilon, weighted_gap_voltage_kv, duty, pulses,
    )))
    if np.any(~np.isfinite(eps+vg+duty+pulses) | (eps <= 1.) | (vg <= 0.)
              | (duty <= 0.) | (duty > 1.) | (pulses < 1.)):
        raise ValueError("Voltage mapping requires a conducting waveform and εr > 1.")
    if not np.isfinite(voltage_scale) or voltage_scale <= 0.:
        raise ValueError("The conventional voltage coefficient must be positive.")
    blend = np.maximum(0., 1.-WIDTH_PEAK_PERMITTIVITY/eps)**2
    c = CHEMISTRY.HIST_COEFFS
    small = CHEMISTRY.EPS
    legacy = c["K"] * (vg+small)**c["A"] * (duty+small)**c["B"] / (pulses+small)**c["C"]
    field_length_ratio = (coax_field_length(gap_mm, radius_mm)
                          / coax_field_length(REFERENCE_GAP_MM, REFERENCE_RADIUS_MM))
    transfer = np.minimum(field_length_ratio, 1.)
    conventional = voltage_scale * vg
    voltage = (1.-blend)*conventional + blend*legacy*transfer
    return voltage, blend


def corrected_composition(base, calibrated, blend):
    """Apply the conventional residual in log-ratio coordinates with bounded transfer."""
    fitted_weight = 1.-np.asarray(blend)[..., None]
    uncorrected = encode_composition(base)
    correction = encode_composition(calibrated)-uncorrected
    return decode_composition(uncorrected + fitted_weight*correction)


def predict_interface(library, surrogate, coefficients, rows, *, radius_mm, cd_pf, cg_pf):
    """Evaluate the same pathway with the waveform and fixture carried by each row."""
    gap, epsilon, power, flow, residence, vg, duty, pulses = (
        rows[name].to_numpy() for name in (
            "gap_mm", "epsilon", "power_w", "flow_sccm", "residence_time_s", "weighted_gap_voltage_kv",
            "duty_fraction", "pulse_count_per_half_cycle",
        )
    )
    raw_voltage, blend = effective_voltage(gap, radius_mm, epsilon, vg, duty, pulses,
                                            float(coefficients.k_voltage.iloc[0]))
    voltage = np.clip(raw_voltage, *VOLTAGE_RANGE_KV)
    width = unified_field_width(library, gap, voltage, radius_mm, epsilon, cd_pf, cg_pf)
    inputs = np.column_stack((voltage, gap, flow, power, np.full(len(gap), .5), width, residence))
    base = surrogate.predict(inputs)[:, :4]
    calibrated = apply_composition_correction(coefficients, base, inputs)
    corrected = corrected_composition(base, calibrated, blend)
    return inputs, raw_voltage, blend, base, calibrated, corrected
