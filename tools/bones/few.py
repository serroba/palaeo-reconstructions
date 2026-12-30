"""An animal's walk told as a handful of numbers, and where they put its body and its foot.

A track gives how far apart a foot's prints are and how far to the side they
lie, and a skeleton how high the hip can stand. The rest of a walk has to be
supposed. Here all of it is eight numbers and two times, the same for an
animal of any line. They can be read from a walk that was recorded, or given
for one that never was.

The body goes straight, level and at an even pace, turned the same way all
along. A foot stays where it is put while it is down. In the air it goes to
its next print, slow at both ends, up and out by one round-topped way. What
a living animal does besides, such as swinging its hips, is left out on
purpose, so that it can be said what leaving it out costs.

Places are told along the ground's axes: ahead, up and to the right, from the
print the foot stands in or comes down in.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import astuple, dataclass

import numpy as np
from numpy.typing import NDArray

from . import swing
from .simm import Array
from .swing import AHEAD, RIGHT, UP

LENGTHS = ("hip", "stride", "aside", "ahead", "lift", "out")


@dataclass(frozen=True)
class Few:
    """The numbers: lengths in metres, or in hip heights once `shared`, and the tilt in degrees."""

    # How high the hip is over where the foot's point stands, and how far the body goes in a whole stride.
    hip: float
    stride: float
    # What share of the stride the foot is down.
    down: float
    # How far to the outside of the hip the foot is set down, and how far ahead of the hip it is halfway through its time down.
    aside: float
    ahead: float
    # How far the front of the body is raised.
    tilt: float
    # How high the foot is lifted, and how far out of its straight way it is carried.
    lift: float
    out: float

    def times(self, by: float) -> Few:
        """The same walk of an animal so many times the size."""
        return Few(**{name: value * by if name in LENGTHS else value for name, value in zip(Few.__dataclass_fields__, astuple(self), strict=True)})

    @property
    def shared(self) -> Few:
        return self.times(1.0 / self.hip)


@dataclass(frozen=True)
class Moment:
    """How far through its time down, or in the air, a foot is."""

    down: bool
    share: float


def eased(share: float) -> float:
    """A way that starts and ends at rest."""
    return share * share * (3.0 - 2.0 * share)


def spans(down: NDArray[np.bool_]) -> list[tuple[bool, int, int]]:
    """Every time a foot is down or in the air in a row of moments: which of the two, its first moment and the one after its last."""
    edges = [0, *(int(k) + 1 for k in np.flatnonzero(np.diff(down))), len(down)]
    return [(bool(down[first]), first, last) for first, last in itertools.pairwise(edges)]


def phases(down: NDArray[np.bool_], stride: float, share: float) -> list[Moment]:
    """How far through its time down or in the air a foot is at each moment, from when it was seen down.

    `stride` is how many moments a stride takes. A time of which the record
    has one end only is taken to last as long as the share of the stride says.
    One it has neither end of is taken to be whole.
    """
    out = []
    for on, first, last in spans(down):
        lasts = stride * (share if on else 1.0 - share)
        if first == 0 and last == len(down):
            begins, lasts = 0.0, float(max(len(down) - 1, 1))
        elif first == 0:
            begins = last - lasts
        else:
            begins = float(first)
            if last < len(down):
                lasts = float(last - first)
        out += [Moment(on, min(max((k - begins) / lasts, 0.0), 1.0)) for k in range(first, last)]
    return out


def level(tilt: float) -> Array:
    """The turn of a body with its front raised so many degrees, in the ground's axes."""
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def tilted(turn: Array) -> float:
    """How many degrees the front of a body turned so is raised."""
    return math.degrees(math.asin(min(max(float(turn[UP, AHEAD]), -1.0), 1.0)))


def places(few: Few, at: Moment, outward: float) -> tuple[Array, Array]:
    """Where the hip and the foot are, from the print the foot stands in, or comes down in next. `outward` is one for a right foot and one less than nothing for a left."""
    going = few.stride * few.down
    hip = np.array([-few.ahead - going * (0.5 - at.share), few.hip, -outward * few.aside])
    foot = np.zeros(3)
    if not at.down:
        hip[AHEAD] = -few.ahead - 0.5 * going - (few.stride - going) * (1.0 - at.share)
        top = math.sin(math.pi * at.share)
        foot = np.array([few.stride * (eased(at.share) - 1.0), few.lift * top, outward * few.out * top])
    return hip, foot


def paced(ahead: Array, stride: float) -> float:
    """How far a body goes from one moment to the next, by how far it goes in a whole stride. A record shorter than one tells only the straight line nearest to it, which a body that hurries and lingers bends a little."""
    whole = round(stride)
    if len(ahead) > whole > 0:
        return float((ahead[whole:] - ahead[:-whole]).mean()) / whole
    return float(np.polyfit(np.arange(len(ahead)), ahead, 1)[0]) if len(ahead) > 1 else 0.0


def read(hip: Array, foot: Array, turns: Sequence[Array], down: NDArray[np.bool_], stride: float, share: float, outward: float) -> Few:
    """The numbers of a recorded walk: from where the hip and the foot were along the ground's axes, how the body was turned in them, when the foot was down, and how many moments a stride takes."""
    at = phases(down, stride, share)
    on = np.flatnonzero(down)
    height = float((hip - foot)[on, UP].mean())
    pace = paced(hip[:, AHEAD], stride)
    # The foot is as far ahead of the hip halfway through as an even pace makes it over all the moments it is down.
    ahead = [foot[k, AHEAD] - hip[k, AHEAD] - pace * stride * share * (0.5 - at[k].share) for k in on]
    ways = swing.swings(foot, down, 1.0, outward) if not down.all() else []
    best = max(ways, key=lambda one: (one.whole, one.last - one.first)) if ways else None
    return Few(
        height, pace * stride, share, outward * float((foot - hip)[on, RIGHT].mean()), float(np.mean(ahead)), float(np.mean([tilted(turn) for turn in turns])),
        best.lift if best else math.nan, best.aside if best else math.nan,
    )
