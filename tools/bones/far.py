"""How long a stride an animal that is only bones can take, by how far its leg reaches.

`few.py` tells a walk as eight numbers and `kin.py` guesses them from an
animal's relatives. A guess may ask for more than the leg can do: an animal
that stands taller has less leg to spare, and sets its foot down less far
ahead. Here the stride is found that the leg can just still take, with every
other number as it is told.

The rule of `legs.py` is asked for the leg at a few moments of the foot's
time down. A stride is within reach if it finds a pose at each of them.
Nothing here knows of any animal.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from . import few, legs, simm
from .few import Few, Moment
from .legs import Leg
from .simm import Array

# The moments of the foot's time down that are asked, its two ends among them, where the leg reaches farthest.
ASKED = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class Bones:
    """An animal's hind leg and nothing of how it walked."""

    leg: Leg
    model: simm.Model
    # Where the hip is in the body's own frame, and that frame's ways ahead, up and to the right, as columns.
    socket: Array
    ways: Array
    # One for a right leg and one less than nothing for a left.
    outward: float


def stands(bones: Bones, numbers: Few, at: Moment) -> tuple[Array, Array]:
    """Where the body and the foot's piece of ground are at a moment, along the ground's axes, from the print the foot stands in or comes down in next."""
    hip, foot = few.places(numbers, at, bones.outward)
    body, ground = np.eye(4), np.eye(4)
    body[:3, :3] = few.level(numbers.tilt) @ bones.ways.T
    body[:3, 3] = hip - body[:3, :3] @ bones.socket
    ground[:3, 3] = foot
    return body, ground


def reaches(bones: Bones, numbers: Few, lean: str = "hips") -> bool:
    """Whether the leg can be posed at every moment that is asked of the foot's time down."""
    toward = legs.leaning(bones.leg, bones.model)[lean]
    return all(legs.posed(bones.leg, bones.model, *stands(bones, numbers, Moment(True, share)), toward).least for share in ASKED)


def longest(can: Callable[[float], bool], low: float, high: float, within: float) -> float:
    """The longest of the strides from `low` to `high` that can be taken, to within so much. Not a number if the shortest cannot, and the longest asked if that still can."""
    if not can(low):
        return math.nan
    if can(high):
        return high
    while high - low > within:
        half = 0.5 * (low + high)
        low, high = (half, high) if can(half) else (low, half)
    return low


def farthest(bones: Bones, numbers: Few, long: float, low: float = 0.3, high: float = 3.5, within: float = 0.005) -> float:
    """The longest stride a leg so many metres long can take with the other numbers as they are, in lengths of the leg."""
    return longest(lambda share: reaches(bones, replace(numbers, stride=share * long)), low, high, within)
