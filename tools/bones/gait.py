"""Give the walk filmed on one animal to the bones of another, bring it to angles published for that other, and keep its feet where they stand.

**One stride, closed.** A filmed stride never ends quite as it began. What is
left over is spread evenly along it, and only its slow waves are kept, so the
walk can go round. Both legs are given the right one's stride, half a stride
apart, so what the body does must be the same in a mirror half a stride later.

**Brought to published angles.** Where a paper gives how a limb's bones lie as
the foot comes down and as it leaves the ground, each bone is turned in the
upright plane until it lies so at those two moments. Between them the amount
goes gently from the one to the other, and back while the foot is in the air.
What the filmed stride does in between, and to the sides, stays.

**Feet that stay.** Angles from one animal on bones of another's lengths let a
standing foot slide. A straight, even course for the body is fitted, and then
each bone is turned by as little as will put the foot where it stands. With
three bones in a row and a tip of the whole leg to the side there are four
turns for three demands, and the least of all that will do is taken: the
least-norm solution, found again until it holds (Whitney 1969).

Told in a frame of the walk: ahead, up and to the animal's right.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from .simm import Array

Flags = NDArray[np.bool_]
# The other side of the animal.
MIRROR = np.diag([1.0, 1.0, -1.0])
UP, RIGHT, AHEAD = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
# How near a foot is put to its place, in the units it is told in, and after how many rounds that is given up.
NEAR, ROUNDS = 1e-7, 50


def even(values: Array, moments: int, waves: int) -> Array:
    """A stride told at even times, its last row the first one again, made to close and told at so many moments by its slowest waves."""
    many = len(values) - 1
    along = np.linspace(-0.5, 0.5, many + 1).reshape(-1, *[1] * (values.ndim - 1))
    closed = (values - along * (values[-1] - values[0]))[:-1]
    found = np.fft.rfft(closed, axis=0)[: waves + 1] / many
    count = np.arange(waves + 1)
    wave = np.exp(2j * np.pi * np.outer(np.arange(moments) / moments, count)) * np.where(count == 0, 1.0, 2.0)
    out: Array = np.tensordot(wave, found, axes=1).real
    return out


def even_turns(turns: Array, moments: int, waves: int) -> Array:
    """The same for turns, each told from the middle one of them all."""
    each = Rotation.from_matrix(turns)
    middle = each[:-1].mean()
    out: Array = (Rotation.from_rotvec(even((each * middle.inv()).as_rotvec(), moments, waves)) * middle).as_matrix()
    return out


def both_sides(turns: Array) -> Array:
    """The body's turns, midway between what they are and what they are in a mirror half a stride later."""
    one, other = Rotation.from_matrix(turns), Rotation.from_matrix(MIRROR @ np.roll(turns, len(turns) // 2, axis=0) @ MIRROR)
    out: Array = (one * Rotation.from_rotvec(0.5 * (one.inv() * other).as_rotvec())).as_matrix()
    return out


def swayed(path: Array) -> Array:
    """How far the body is up and to the right of its middle course, the same in a mirror half a stride later."""
    late = np.roll(path, len(path) // 2, axis=0)
    out = np.stack([0.5 * (path[:, 0] + late[:, 0]), 0.5 * (path[:, 1] - late[:, 1])], axis=1)
    out[:, 0] -= out[:, 0].mean()
    return out


def below(ways: Array, ahead: float) -> Array:
    """How far a bone points below level, in degrees, seen from the side. `ahead` is 1 for a bone that is told from where it points ahead, and -1 for one that is told from where it points back."""
    out: Array = np.degrees(np.arctan2(-ways[..., 1], ahead * ways[..., 0]))
    return out


def between(before: Array, behind: Array) -> Array:
    """The angle in a joint, in degrees: 180 where the two bones are in one line."""
    one, two = (each / np.linalg.norm(each, axis=-1, keepdims=True) for each in (before, behind))
    out: Array = np.degrees(np.arccos(np.clip(-(one * two).sum(axis=-1), -1.0, 1.0)))
    return out


def standing(moments: int, down: float) -> Flags:
    """At which moments the foot is on the ground, when it comes down at the first and is down for such a share of the stride."""
    return np.arange(moments) / moments <= down


def gently(moments: int, down: float) -> Array:
    """None as the foot comes down, all at the last moment it stands, and back to none in the air, with no sudden start or stop."""
    stands = standing(moments, down)
    last = int(stands.sum()) - 1
    at = np.arange(moments)
    share = np.where(stands, at / last, (moments - at) / (moments - last))
    out: Array = share**2 * (3.0 - 2.0 * share)
    return out


def brought(ways: Array, ahead: float, first: float, last: float, down: float) -> Array:
    """How far to turn a bone at every moment, in degrees about the way to the right, so that it lies as told when the foot comes down and at the last moment it stands."""
    share = gently(len(ways), down)
    now = below(ways, ahead)
    end = int(standing(len(ways), down).sum()) - 1
    start, stop = first - now[0], last - now[end]
    out: Array = -ahead * (start + (stop - start) * share)
    return out


def turned(degrees: Array, axis: Array) -> Array:
    """A turn for every number of degrees, about one axis of length one."""
    out: Array = Rotation.from_rotvec(np.radians(np.atleast_1d(degrees))[:, None] * axis).as_matrix()
    return out


@dataclass(frozen=True)
class Course:
    """The even course a body takes over a standing foot: how long a stride is, how high the body goes over the ground, and how far ahead of it and out to the side the foot's place is as it comes down."""

    stride: float
    high: float
    ahead: float
    out: float

    def place(self, fore: Array, rise: Array) -> Array:
        """Where the end of the leg is asked to be at every moment, seen from the body's course. `fore` and `rise` are how far it goes ahead of and up from its place as the heel lifts."""
        along = np.arange(len(fore)) / len(fore)
        return np.stack([self.ahead - self.stride * along + fore, rise - self.high, np.full(len(fore), self.out)], axis=1)


def course(seen: Array, fore: Array, rise: Array, stands: Flags) -> Course:
    """The course by which the end of the leg, seen from the body, is nearest to standing still while the foot is down."""
    along = np.flatnonzero(stands) / len(stands)
    (stride, ahead), *_ = np.linalg.lstsq(np.stack([-along, np.ones(len(along))], axis=1), (seen[:, 0] - fore)[stands], rcond=None)
    return Course(float(stride), -float((seen[:, 1] - rise)[stands].mean()), float(ahead), float(seen[stands, 2].mean()))


def least(ways: Sequence[Array], wanted: Array) -> Array:
    """The least turns that make a row of bones reach so far, in degrees: each bone's about the way to the right, and then the whole row's about the way ahead."""
    turns = np.zeros(len(ways) + 1)
    for _ in range(ROUNDS):
        tip = Rotation.from_rotvec(turns[-1] * AHEAD).as_matrix()
        flat = [Rotation.from_rotvec(turn * RIGHT).as_matrix() @ way for turn, way in zip(turns, ways, strict=False)]
        reach = tip @ np.sum(flat, axis=0)
        gap = wanted - reach
        if float(np.abs(gap).max()) < NEAR:
            out: Array = np.degrees(turns)
            return out
        moves = np.stack([*(tip @ np.cross(RIGHT, one) for one in flat), np.cross(AHEAD, reach)], axis=1)
        turns = np.linalg.pinv(moves) @ (gap + moves @ turns)
    raise ValueError("the leg does not reach where its foot stands")


def through(turns: Array, down: float) -> Array:
    """Turns found while the foot stands, carried through the air from the last one to the first."""
    stands = standing(len(turns), down)
    last = int(stands.sum()) - 1
    out = turns.copy()
    out[~stands] = turns[0] + gently(len(turns), down)[~stands, None] * (turns[last] - turns[0])
    return out
