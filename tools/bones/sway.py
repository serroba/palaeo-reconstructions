"""How an animal on two legs carries its weight over its feet: how far to each side, how much of the way ahead it goes on one foot, and what a pendulum would do at the same pace.

The way ahead is the first axis here, up the second and to the animal's
right the third, in metres and seconds.

A body on one foot that does nothing but fall away from it is a pendulum
stood on its head. With its weight a height h over a foot a distance d to
the side, d grows as d'' = (g / h) d. If a step takes T seconds and each is
the last one mirrored, the weight is midway between the feet's lines when
the feet change over and nearest a foot half a step later, and the share of
the way from line to line that it covers comes out as 1 - 1 / cosh(T / 2 *
sqrt(g / h)). Nothing in it is fitted. It is the linear inverted pendulum of
walking robots and of Hof's margin of stability, with the foot a point and
the change of feet done at once.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import cosh, sqrt

import numpy as np
from numpy.typing import NDArray

from . import balance
from .simm import Array

GRAVITY = 9.81
AHEAD, UP, RIGHT = 0, 1, 2
SIDES = ("right", "left")
# Feet whose lines are nearer together than this share of the weight's height walk on one line, and nothing is a share of the way between them.
ONE_LINE = 0.05


@dataclass(frozen=True)
class Walked:
    """An animal's weight and feet through a stretch of walking that begins and ends alike."""

    times: Array
    # Where the mass centre is at each moment.
    weight: Array
    # At each moment whether the right foot is down, and the left.
    down: NDArray[np.bool_]
    # How far to the right each foot's line lies, the right foot's first.
    lines: tuple[float, float]
    # For each foot, the points of the ground under it at each moment, ahead and to the right.
    under: tuple[Array, Array]
    # How long each step takes, from one change of feet to the next.
    steps_s: tuple[float, ...]
    # How high the ground is.
    floor: float = 0.0


def beat(height: float, step_s: float, gravity: float = GRAVITY) -> float:
    """How long a step takes, counted in the time a pendulum of that height takes to fall away."""
    if height <= 0.0 or step_s <= 0.0:
        raise ValueError("a pendulum takes a height and a step takes a time")
    return step_s * sqrt(gravity / height)


def pendulum(height: float, step_s: float, gravity: float = GRAVITY) -> float:
    """The share of the way from one foot's line to the other's that a pendulum's weight covers."""
    return 1.0 - 1.0 / cosh(beat(height, step_s, gravity) / 2.0)


def changes(right: Array, left: Array) -> list[int]:
    """The moments at which the force passes from more on one foot to more on the other."""
    more = np.asarray(right) > np.asarray(left)
    return [int(k) + 1 for k in np.flatnonzero(more[1:] != more[:-1])]


def turned(points: Array, way: Sequence[float]) -> Array:
    """Points told along x, up along y, told anew with the way ahead first and the right last."""
    ahead = np.array([way[0], 0.0, way[2]], dtype=np.float64)
    ahead /= np.linalg.norm(ahead)
    up = np.array([0.0, 1.0, 0.0])
    return np.asarray(np.asarray(points, dtype=np.float64) @ np.stack([ahead, up, np.cross(ahead, up)], axis=1))


def inside(walked: Walked) -> Array:
    """How far inside the outline of the feet that are down the weight falls at each moment, less than nothing outside it, and nan with no foot down."""
    out = np.full(len(walked.times), np.nan)
    for k, down in enumerate(walked.down):
        feet = [walked.under[n][k] for n in range(2) if down[n]]
        if feet:
            out[k] = balance.within(walked.weight[k, [AHEAD, RIGHT]], balance.outline(np.vstack(feet)))
    return out


def margins(walked: Walked) -> Array:
    """Hof's margin to the side at each moment with one foot down, and nan at the others: how far the weight, moved on by its own speed over the pendulum's pace, is from the foot's line on the animal's side of it."""
    aside = walked.weight[:, RIGHT]
    pace = sqrt(GRAVITY / (float(walked.weight[:, UP].mean()) - walked.floor))
    on = aside + np.gradient(aside, walked.times) / pace
    out = np.full(len(walked.times), np.nan)
    for n, sign in enumerate((1.0, -1.0)):
        alone = walked.down[:, n] & ~walked.down[:, 1 - n]
        out[alone] = sign * (walked.lines[n] - on[alone])
    return out


def footfalls(walked: Walked) -> list[tuple[int, int, int, Array]]:
    """Each time a foot is down: which foot, the first moment and the last, and the outline under it halfway through."""
    out = []
    for n in range(2):
        edges = np.flatnonzero(np.diff(np.concatenate([[False], walked.down[:, n], [False]]).astype(np.int8)))
        for start, end in edges.reshape(-1, 2):
            out.append((n, int(start), int(end) - 1, balance.outline(walked.under[n][(start + end - 1) // 2])))
    return sorted(out, key=lambda one: one[1:3])


def on_one_foot(walked: Walked) -> tuple[float, float]:
    """The share of the time one foot alone is down, and the share of the way ahead the weight is carried meanwhile."""
    alone = walked.down.sum(axis=1) == 1
    gone, took = np.diff(walked.weight[:, AHEAD]), np.diff(walked.times)
    # What lies between two moments goes half to each.
    part = (alone[1:].astype(np.float64) + alone[:-1]) / 2.0
    return float(part @ took / took.sum()), float(part @ gone / gone.sum())


def summed(walked: Walked) -> dict[str, object]:
    """What the study tells of one animal's walk."""
    aside = walked.weight[:, RIGHT]
    between = walked.lines[0] - walked.lines[1]
    height = float(walked.weight[:, UP].mean()) - walked.floor
    if between < -ONE_LINE * height:
        raise ValueError("the right foot's line has to lie to the right of the left's")
    way = float(walked.weight[-1, AHEAD] - walked.weight[0, AHEAD])
    took = float(walked.times[-1] - walked.times[0])
    far, margin = inside(walked), margins(walked)
    alone = walked.down.sum(axis=1) == 1
    time, gone = on_one_foot(walked)
    step = float(np.mean(walked.steps_s))
    of_each = [pendulum(height, one) for one in walked.steps_s]
    return {
        "speed_m_s": way / took,
        "step_s": step,
        "steps_s": [min(walked.steps_s), max(walked.steps_s)],
        "height_m": height,
        "between_m": between,
        "sway_m": float(np.ptp(aside)),
        "sway_heights": float(np.ptp(aside)) / height,
        "share": float(np.ptp(aside)) / between if between > ONE_LINE * height else None,
        "beat": beat(height, step),
        "pendulum": pendulum(height, step),
        "pendulum_of_each": [min(of_each), max(of_each)],
        # Nought is told as nought, and not as a hair to either side of it.
        "one_foot": {"time": round(time, 6) + 0.0, "way": round(gone, 6) + 0.0},
        "inside": {"one_foot": float(np.mean(far[alone] >= 0.0)), "in_m": [float(part) for part in np.quantile(far[alone], (0.0, 0.5, 1.0))]},
        "least_margin_m": float(np.nanmin(margin)),
    }
