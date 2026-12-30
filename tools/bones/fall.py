"""Carry a body over its footsteps as a weight that falls from foot to foot, and find from a whole body's own motion where its feet have to press.

The way ahead is the first axis here, up the second and to the animal's
right the third, in metres and seconds.

A weight held at one height h over the ground and pressed on at a point p of
it is driven away from that point: c'' = (g / h) (c - p). Read the other way
round it says where the weight has to be, c - (h / g) c'' = p, if the feet
are to press where they do. These are the ZMP equations of Kajita and others
(2003), and with moments a fixed time apart they are a row of sums of three
terms. That paper tells of solving them at once for a whole walk, which it
credits to Kagami and others (2000). The weight then moves before the feet
do, as it has to.

With h nothing it says that the weight is where the feet press. That is the
rule the walks of this project were made by, in which every frame is a pose
the body would stay up in.

A real body is not one weight. What each part of it does also has to come
from the ground, and `felt` sums that over the parts, each taken as a point
at its own mass centre.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded

from .simm import Array
from .sway import AHEAD, GRAVITY, RIGHT, UP

GROUND = (AHEAD, RIGHT)


def carried(pressed: Array, step_s: float, height: float, gravity: float = GRAVITY) -> Array:
    """Where a weight at a height is at each moment, ahead and to the right, if its feet press where they are said to and it is still at the first moment and the last."""
    if step_s <= 0.0 or height < 0.0 or gravity <= 0.0:
        raise ValueError("a weight is carried at a height, through moments some time apart, against gravity")
    row = np.asarray(pressed, dtype=np.float64)
    pull = height / gravity / step_s**2
    bands = np.zeros((3, len(row)))
    bands[0, 1:] = bands[2, :-1] = -pull
    bands[1] = 1.0 + 2.0 * pull
    # At either end the moment beyond is the same as the last, which is a body that is not moving.
    bands[1, [0, -1]] = 1.0 + pull
    return np.asarray(solve_banded((1, 1), bands, row))


def round_and_round(pressed: Array, step_s: float, height: float, on: Sequence[float] | Array, gravity: float = GRAVITY) -> Array:
    """The same for one stride of a walk that goes on for ever: the moment after the last is the first again, carried `on` by a stride."""
    if step_s <= 0.0 or height < 0.0 or gravity <= 0.0:
        raise ValueError("a weight is carried at a height, through moments some time apart, against gravity")
    row = np.array(pressed, dtype=np.float64)
    pull, count = height / gravity / step_s**2, len(row)
    sums = np.eye(count) * (1.0 + 2.0 * pull) - pull * (np.roll(np.eye(count), 1, axis=0) + np.roll(np.eye(count), -1, axis=0))
    row[-1] += pull * np.asarray(on, dtype=np.float64)
    row[0] -= pull * np.asarray(on, dtype=np.float64)
    return np.asarray(np.linalg.solve(sums, row))


def felt(masses: Sequence[float] | Array, centres: Array, step_s: float, gravity: float = GRAVITY) -> Array:
    """Where the ground has to press at every moment but the first and the last, ahead and to the right, for parts of these masses to move as they do.

    `centres` holds where each part's mass centre is at each moment. What a
    part's own turning takes is left out.
    """
    if step_s <= 0.0:
        raise ValueError("the moments have to be some time apart")
    mass, there = np.asarray(masses, dtype=np.float64), np.asarray(centres, dtype=np.float64)
    gains = (there[2:] - 2.0 * there[1:-1] + there[:-2]) / step_s**2
    here = there[1:-1]
    lift = mass * (gravity + gains[:, :, UP])
    held = lift.sum(axis=1)
    if (held <= 0.0).any():
        raise ValueError("the body is off the ground, and presses on nothing")
    return np.stack([(lift * here[:, :, axis] - mass * gains[:, :, axis] * here[:, :, UP]).sum(axis=1) / held for axis in GROUND], axis=1)


def passed(spots: Sequence[tuple[NDArray[np.bool_], Sequence[float]]], ease: bool = True) -> Array:
    """Where the feet press if each presses at one spot while it is down alone, and the pressure goes from one spot to the next while two are down.

    `spots` holds for each footfall, in the order they land, when it is down
    and where it presses. At least one has to be down at each moment, and no
    more than two. A record of one stride that begins and ends with two feet
    down has the middle of one such stretch at its ends, seen a part at each.
    """
    down = np.array([one for one, _ in spots], dtype=bool)
    where = np.array([spot for _, spot in spots], dtype=np.float64)
    count = down.sum(axis=0)
    if (count < 1).any() or (count > 2).any():
        raise ValueError("at each moment one foot or two have to be down")
    out = np.empty((down.shape[1], 2))
    alone = count == 1
    out[alone] = where[down[:, alone].argmax(axis=0)]
    edges = np.flatnonzero(np.diff(np.concatenate([[False], ~alone, [False]]).astype(np.int8))).reshape(-1, 2)
    for start, end in edges:
        first, second = np.flatnonzero(down[:, start])
        # How many moments of this stretch lie before the record, and how many after it.
        before = int(edges[-1][1] - edges[-1][0]) if start == 0 and edges[-1][1] == down.shape[1] else 0
        after = int(edges[0][1] - edges[0][0]) if end == down.shape[1] and edges[0][0] == 0 else 0
        share = (before + np.arange(end - start) + 1) / (before + end - start + after + 1)
        if ease:
            share = share * share * (3.0 - 2.0 * share)
        out[start:end] = where[first] + share[:, None] * (where[second] - where[first])
    return out
