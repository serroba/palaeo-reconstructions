"""A limb of two bones told only where its two ends are: where its middle joint may be, and rules for which of those places it takes.

Everything is along three ways from the near joint: out to the animal's side,
back, and down, as in `tools/bones/tipped.py`.

With both ends held and both bones as long as they are, the middle joint can
only go round a ring about the line between the ends. Where it is on that
ring is one angle, its `swivel`: nought where it is straight behind the line,
or straight ahead of it for a limb that folds the other way, and growing as
it turns out to the side. An alligator's elbow points back and its knee
ahead, so the two are the same limb facing two ways.

The leg rule of `tools/bones/legs.py` can be asked the same: of the places on
the ring, the one at which the near joint's three angles are nearest a pose
leant toward, each as a share of its range.

It knows of no animal.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from . import osim
from .simm import Array

BACK, AHEAD = 1.0, -1.0
# From out, back and down to ahead, up and to the right, in which the hips and shoulders are told.
TURNED = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def ring(far: Array, way: float = BACK) -> tuple[Array, Array, Array]:
    """The way to the far joint, and square to it the way the middle one goes at no swivel and at a quarter of a turn, which is out to the side."""
    along = far / np.linalg.norm(far, axis=-1, keepdims=True)
    to = np.array([0.0, way, 0.0])
    first = to - along * (along @ to)[..., None]
    first /= np.linalg.norm(first, axis=-1, keepdims=True)
    second = np.cross(first, along)
    second = second * np.where(second[..., :1] < 0.0, -1.0, 1.0)
    return along, first, second


def swivel(middle: Array, far: Array, way: float = BACK) -> Array:
    """How far round its ring a middle joint is, in degrees."""
    _, first, second = ring(far, way)
    out: Array = np.degrees(np.arctan2((middle * second).sum(axis=-1), (middle * first).sum(axis=-1)))
    return out


def folded(far: Array, upper: float, lower: float, turn: float | Array, way: float = BACK) -> Array:
    """Where the middle joint is with the far one there and the ring turned so. Of a limb too short to reach, it is on the line, the upper bone's length along it."""
    along, first, second = ring(far, way)
    long = np.linalg.norm(far, axis=-1)
    share = np.clip((upper**2 - lower**2 + long**2) / (2.0 * long), -upper, upper)
    out = np.sqrt(upper**2 - share**2)
    by = np.radians(turn)
    place: Array = along * share[..., None] + out[..., None] * (np.cos(by)[..., None] * first + np.sin(by)[..., None] * second)
    return place


def turns(middle: Array, far: Array, way: float = BACK) -> Array:
    """The near joint's extension, abduction and rotation, as every hip here is told them.

    They say where the plane the limb folds in is: the rotation which way it
    faces, the abduction how far it leans from upright, and the extension how
    far the upper bone swings in it. All are nought for a limb that hangs
    straight down and folds in the plane the animal walks in.
    """
    upper, lower = middle @ TURNED.T, (far - middle) @ TURNED.T
    up = -upper / np.linalg.norm(upper, axis=-1, keepdims=True)
    fold = lower - up * (up * lower).sum(axis=-1, keepdims=True)
    # A limb whose middle joint points back folds its lower bone ahead.
    ahead = way * fold / np.linalg.norm(fold, axis=-1, keepdims=True)
    return np.array([osim.hip_turns(one) for one in np.stack([ahead, up, np.cross(ahead, up)], axis=-1)])


def nearest(far: Array, upper: float, lower: float, low: Array, high: Array, way: float = BACK, every: float = 2.0) -> NDArray[np.float64]:
    """How far round its ring the leg rule puts the middle joint: where the near joint's angles are nearest the middle of their ranges, each as a share of its range."""
    tried = np.arange(-180.0, 180.0, every)
    costs = []
    for one in tried:
        at = turns(folded(far, upper, lower, one, way), far, way)
        costs.append((((at - 0.5 * (low + high)) / (high - low)) ** 2).sum(axis=-1))
    out: Array = tried[np.argmin(costs, axis=0)]
    return out
