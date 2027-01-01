"""Graph constraints and the layers that need explicit rotary frequencies."""
import numpy as np

from .graph import frequencies
from .operators import turned_width


def close_rotations(c):
    """A rotary operator cannot identify its base when both rows match within tolerance."""
    return (bool(c.frequency_layers) and turned_width(c, stretched=True) == turned_width(c)
            and np.allclose(c.frequencies, frequencies(c.theta, turned_width(c)), rtol=1e-6, atol=0))


def stretched_layers(c):
    """The layers that turn by frequencies which are not 1 / theta^(2 i / D), as models with a stretched context have them. The operators
    that rotate on a GPU are told theta alone, so these layers get cosine and sine in another way."""
    if c.given_rotation:
        return set(range(c.layers))
    if not c.frequencies:
        return set()
    if c.frequency_layers:
        return set(c.frequency_layers)
    if c.rope_gain == 1 and turned_width(c, stretched=True) == turned_width(c) and np.allclose(c.frequencies, frequencies(c.max_timescale, turned_width(c)), rtol=1e-6, atol=0):
        return set()  # a table that a file holds may differ from the formula in the last digit of 32 bits
    return set(c.frequency_layers or range(c.layers))
