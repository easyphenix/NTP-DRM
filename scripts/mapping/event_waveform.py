"""Full-cycle power and waveform metrics for the archived PZT drive."""

from pathlib import Path
from ntp_drm_v2 import electrical, priors

ROOT = Path(__file__).resolve().parents[2]
FREQ_HZ = 8500.0

def waveform(voltage, epsilon, gap, breakdown, sustaining):
    cd, cg = (c*1e-12 for c in priors.cylindrical_priors(epsilon,4.,4.+gap,7.5+gap,100.))
    params = (voltage*500, FREQ_HZ, cd, cg, breakdown, sustaining, 1199.75)
    _, trace = electrical.simulate_cycle(params)
    metrics = electrical.cycle_metrics(trace,cd,cg)
    metrics["four_vertex_power_w"] = electrical.four_vertex_power_w(trace,FREQ_HZ,cd,cg)
    metrics["pulse_count_per_half_cycle"] = electrical.half_cycle_pulse_count(trace)
    return metrics

