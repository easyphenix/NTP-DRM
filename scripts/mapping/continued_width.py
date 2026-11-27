"""Continue the library width envelope across gap lengths."""

import numpy as np
from field_width_model import coax_field_length, screening_width, width_envelope

INNER_MM = 4.0

def continued_width(library, gap, voltage):
    """Extend the upper-library rule with explicit assumptions at both limits."""
    small = gap <= 3.
    widths = np.empty_like(gap)
    widths[small] = screening_width(library, gap[small], voltage[small], INNER_MM)
    d = gap[~small]
    v = voltage[~small]
    low, high = (width_envelope(library, anchor) for anchor in (3., 14.))
    anchor_length = coax_field_length([3., 14.], INNER_MM)
    normalized_low = np.interp(v, low.index, low.to_numpy()) / anchor_length[0]
    normalized_high = np.interp(np.maximum(v, .8), high.index, high.to_numpy()) / anchor_length[1]
    theta = np.clip((d-3.)/11., 0., 1.)
    widths[~small] = (coax_field_length(d, INNER_MM)
                      * np.exp((1-theta)*np.log(normalized_low) + theta*np.log(normalized_high)))
    assert np.all((widths > 0.) & (widths < gap))
    return widths

