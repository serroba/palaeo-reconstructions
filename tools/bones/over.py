"""How a body goes over its feet through one stride, beside a body that goes at an even pace.

`few` tells a walk in eight numbers and has the body go straight and at an
even pace. Two more things say how it might go instead: how long a stride
takes and how high the weight is. A weight held up by its feet alone hurries
away from each foot and is slowed by the next, and `fall` says by how much.
With a height of nothing it stands over whichever foot is down and crosses to
the next while both are, which is a pose the animal would stay up in at every
moment.

The walk is an even one here: the other foot is half a stride behind this one
and as far to its own side, and each presses at one spot all the time it is
down. The hips are taken to go as the weight does.

It holds for an animal on two legs. One that also stands on its front legs is
not held up by its hind feet alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import fall
from .few import Few, Moment
from .simm import Array

# How many moments of a stride are worked out.
MOMENTS = 400


@dataclass(frozen=True)
class Way:
    """How far the hip is from where an even pace has it, at moments evenly through a stride that begins as this foot comes down: ahead, and out to this foot's side. Nothing on the average while the foot is down."""

    ahead: Array
    out: Array
    # The share of the stride the foot is down.
    down: float

    def at(self, moment: Moment) -> tuple[float, float]:
        """The same when the foot is so far through its time down or in the air."""
        gone = moment.share * self.down if moment.down else self.down + moment.share * (1.0 - self.down)
        # The stride ends as it began, so the first moment is also the one after the last.
        place = gone * len(self.ahead) - 0.5
        before = math.floor(place)
        part = place - before
        one, other = (float((1.0 - part) * row[before % len(row)] + part * row[(before + 1) % len(row)]) for row in (self.ahead, self.out))
        return one, other

    @property
    def spread(self) -> tuple[float, float]:
        """From the least to the most while the foot is down: ahead, and to the side."""
        on = through(len(self.ahead)) < self.down
        return float(np.ptp(self.ahead[on])), float(np.ptp(self.out[on]))


def through(count: int) -> Array:
    """How far through the stride each moment is: the middle of each of so many equal parts."""
    parts: Array = (np.arange(count) + 0.5) / count
    return parts


def pressed(numbers: Few, half: float, count: int = MOMENTS) -> Array:
    """Where the feet press through a stride, ahead of this foot's spot and out to its side of the middle, which is `half` the way between the hips from each.

    A foot that is down for less than half the stride leaves times with none
    down. The weight then goes on as it was going, and the press is taken to
    change feet halfway through, as if each were down for half.
    """
    lasts, line = max(numbers.down, 0.5), numbers.aside + half
    parts = through(count)
    spots = []
    for step in range(-2, 4):
        down = np.abs(parts - 0.5 * numbers.down - 0.5 * step) < 0.5 * lasts
        if down.any():
            spots.append((down, (0.5 * step * numbers.stride, line if step % 2 == 0 else -line)))
    return fall.passed(spots)


def way(numbers: Few, half: float, height: float, seconds: float, count: int = MOMENTS) -> Way:
    """How the hip of a body goes whose weight is at a height and whose stride takes so many seconds. With no height it stands over its feet, and the seconds say nothing."""
    where = pressed(numbers, half, count)
    if height > 0.0:
        where = fall.round_and_round(where, seconds / count, height, (numbers.stride, 0.0))
    parts = through(count)
    on = parts < numbers.down
    ahead = where[:, 0] - numbers.stride * (parts - 0.5 * numbers.down)
    return Way(ahead - ahead[on].mean(), where[:, 1] - where[on, 1].mean(), numbers.down)
