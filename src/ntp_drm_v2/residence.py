"""Nominal annular inlet volume divided by standard inlet flow."""

import numpy as np


def residence_time_s(gap_mm, flow_sccm, *, length_mm=50.0):
    """Return the nominal residence time in seconds.

    The archived surrogate uses a 6 mm outer radius for gaps below 6 mm
    and a 4 mm inner radius for wider gaps. The latter is a reference
    geometry, including for the historical 14 mm library rows.
    """
    gap = np.asarray(gap_mm)
    flow = np.asarray(flow_sccm)
    if np.any(gap <= 0) or np.any(flow <= 0) or length_mm <= 0:
        raise ValueError("Gap, inlet flow and active length must be positive")
    inner = np.where(gap < 6.0, 6.0 - gap, 4.0)
    outer = inner + gap
    return np.pi * (outer**2 - inner**2) * length_mm * 0.06 / flow
