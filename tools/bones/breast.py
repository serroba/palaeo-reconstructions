"""How full a bird's breast is, set by one number on a skin and the bones in it.

**The number** is how many times as much room the skin of the trunk takes as
the hull of its bones. Birds differ widely in it, and bones do not tell it. So
it is chosen, and said.

**Where the room goes.** A bird's back has hardly any flesh on it. Most of the
flesh of its trunk is the muscle of the breast, which hangs on the keel. So
nothing is added over the back, all of it below, and in between ever more.
That is told by how steep the way is from the trunk's middle line to a place.

**How.** What is between the bone and the skin is made thicker, as in
`lean.py`, along the way from the nearest bone. Where there is no flesh to
begin with little is added, so skin that lies on bone stays there. How much
thicker is found by trying, until the whole skin takes the room it should. A
number less than the bird's own draws the breast in.
"""

from __future__ import annotations

import numpy as np

from . import coat, lean
from .mend import Whole
from .simm import Array

# In degrees: how steep the way up is from which on nothing is added, and how steep the way down is from which on all is.
BACK, UNDER = 45.0, -45.0
# Flesh is made at the least and at the most so many times as thick, in logarithms, and the room comes this near to what is asked, in cubic millimetres.
LEAST, MOST, CLOSE = -2.5, 2.5, 1.0


def steep(points: Array, bones: Array, up: float = 1.0) -> Array:
    """How steep the way is to each place from the middle line of a trunk that lies along the third axis, in degrees: 90 over its back and -90 under it. `up` is less than nothing where the second axis runs down."""
    low, high = bones.min(axis=0), bones.max(axis=0)
    across, over = (points[:, n] - 0.5 * (low[n] + high[n]) for n in (0, 1))
    out: Array = np.degrees(np.arctan2(np.sign(up) * over, np.abs(across)))
    return out


def below(slope: Array, first: float = BACK, last: float = UNDER) -> Array:
    """How much of the filling a place gets, by how steep the way to it is."""
    gone = np.clip((first - slope) / (first - last), 0.0, 1.0)
    out: Array = gone * gone * (3.0 - 2.0 * gone)
    return out


def filled(points: Array, faces: Whole, bones: Array, shares: Array, room: float) -> tuple[Array, float]:
    """A skin that takes so much more room, or less, and how many times as thick its flesh is where most is added. `shares` is how much of the filling each place gets."""
    way = lean.under(points, bones).at(points)
    now = coat.volume(points, faces)

    def drawn(grown: float) -> Array:
        return lean.drawn(points, way, shares[:, None], np.array([grown]))

    def short(grown: float) -> float:
        return now + room - coat.volume(drawn(grown), faces)

    low, high = LEAST, MOST
    if short(low) < 0.0 or short(high) > 0.0:
        raise ValueError("the breast cannot be filled or drawn in so far")
    while True:
        middle = 0.5 * (low + high)
        left = short(middle)
        if abs(left) < CLOSE or high - low < 1e-9:
            return drawn(middle), float(np.exp(middle))
        low, high = (middle, high) if left > 0.0 else (low, middle)
