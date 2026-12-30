"""Ask the rule that poses a leg of a living animal's leg that was recorded, and measure how far off it lands.

The rule is told where the animal's body was and where one point of its foot
was, and how far each joint may turn. Its leg is then set beside the
recorded one. Which animal it is comes in only through a `legs.Leg`, so an
animal of either line is asked the same thing and measured the same way.

A pose is told as twelve numbers and then one for each joint: where the hip,
the knee, the ankle and the point the foot stands on are, and how each joint
is turned, in the order the leg names them.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

import numpy as np

from . import legs, simm
from .legs import Leg
from .simm import Array

# The poses the rule may lean toward, as `legs.leaning` tells them.
LEANS = ("upright", "hips", "middle")

T = TypeVar("T")
S = TypeVar("S")


class Recorded(Protocol):
    """What was recorded of a leg: at each moment, where the hip, the knee, the ankle and the foot's point were, and how each joint was turned."""

    @property
    def joints(self) -> Array: ...

    @property
    def angles(self) -> Array: ...


@dataclass(frozen=True)
class Asked:
    """One moment of one leg, and what the rule is told of it."""

    leg: Leg
    model: simm.Model
    body: Array
    ground: Array
    seed: int = 0
    picks: int = 0
    leans: tuple[str, ...] = LEANS
    # How far the pose leant toward is moved in some joints, in degrees.
    moved: tuple[tuple[str, float], ...] = ()


def each(do: Callable[[S], T], jobs: Sequence[S], at_once: int) -> list[T]:
    if at_once <= 1:
        return [do(job) for job in jobs]
    with multiprocessing.get_context("spawn").Pool(at_once) as pool:
        return pool.map(do, jobs, chunksize=max(1, len(jobs) // (4 * at_once)))


def swivel_lift_roll(turn: Array) -> tuple[float, float, float]:
    """The three turns, about up, right and the way walked, that make up a foot's turn on its piece of ground.

    Two sets of three make up any turn: one with the heel short of upright
    and one with it past upright. The one that swivels and rolls the foot
    less is taken, so a heel that goes over the toes is told as that. A foot
    that stands steeply all along is told by `osim.foot_turns` instead.
    """
    lift = float(np.degrees(np.arcsin(np.clip(turn[1, 0], -1.0, 1.0))))
    swivel, roll = (float(np.degrees(one)) for one in (np.arctan2(-turn[2, 0], turn[0, 0]), np.arctan2(-turn[1, 2], turn[1, 1])))
    other = [(one + 180.0) % 360.0 - 180.0 for one in (swivel + 180.0, 180.0 - lift, roll + 180.0)]
    if abs(other[0]) + abs(other[2]) < abs(swivel) + abs(roll):
        swivel, lift, roll = other
    return swivel, lift, roll


def ahead(path: Array) -> Array:
    """The ground's axes under a step: the way the body went, up and to the right."""
    way = path[-1] - path[0]
    way[1] = 0.0
    way = way / np.linalg.norm(way)
    up = np.array([0.0, 1.0, 0.0])
    return np.stack([way, up, np.cross(way, up)], axis=1)


def chosen(count: int, moments: int) -> list[int]:
    """So many moments of a step, evenly from its first to its last."""
    return sorted({round(float(k)) for k in np.linspace(0, count - 1, min(moments, count))})


def lies(job: Asked, values: Mapping[str, float]) -> Array:
    """Where a pose puts the hip, the knee, the ankle and the foot's point, and then how it turns each joint."""
    world = simm.placed(job.model, values, job.leg.body)
    centres = [simm.moved(world[name][None, :3, 3], job.body)[0] for name in (*job.leg.bones, job.leg.ground)]
    return np.concatenate([np.array(centres).ravel(), [values[name] for name in job.leg.joints]])


def answered(job: Asked) -> dict[str, Array]:
    """The leg by the rule with each of the poses it may lean toward, and by no rule. A pose not found is not a number."""
    out: dict[str, Array] = {}
    wide, reached = 12 + len(job.leg.joints), False
    for name in job.leans:
        toward = legs.leaning(job.leg, job.model)[name]
        found = legs.posed(job.leg, job.model, job.body, job.ground, {joint: at + dict(job.moved).get(joint, 0.0) for joint, at in toward.items()})
        out[name] = lies(job, found.values) if found.least else np.full(wide, np.nan)
        reached = reached or found.held
    random = np.random.default_rng(job.seed)
    # Where no start of the rule's reached the foot's place, no pose drawn at random will.
    drawn = [legs.any_pose(job.leg, job.model, job.body, job.ground, random) for _ in range(job.picks if reached else 0)]
    out["none"] = np.array([lies(job, one) for one in drawn if one is not None]).reshape(-1, wide)
    return out


def measures(rows: Array, one: Recorded, k: int) -> Array:
    """For each pose: how far the knee and the ankle lie from the recorded ones, in thighs, how far the thigh is from straight down, and how far each joint is turned from the recording."""
    rows = np.atleast_2d(rows)
    hip, knee, ankle = one.joints[k, :3]
    thigh = float(np.linalg.norm(knee - hip))
    off = [np.linalg.norm(rows[:, 3 * n : 3 * n + 3] - at, axis=1) / thigh for n, at in ((1, knee), (2, ankle))]
    down = np.degrees(np.arccos(np.clip((rows[:, 1] - rows[:, 4]) / thigh, -1.0, 1.0)))
    return np.column_stack([*off, down, rows[:, 12:] - one.angles[k]])


def median(rows: Array) -> list[float]:
    out: list[float] = np.nanmedian(np.atleast_2d(rows), axis=0).tolist()
    return out


def recorded(one: Recorded, k: int) -> Array:
    return np.concatenate([one.joints[k].ravel(), one.angles[k]])
