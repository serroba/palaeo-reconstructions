"""Lay one bone on another: the turn and shift that bring the surface of the one closest to the surface of the other.

Two deposits can hold the same bone of two animals, each in its own
frame. To say where a thing fixed to the one bone falls on the other, the
one is laid on the other. No point of the one is known to answer a point
of the other, so the method is the one in general use where that is so,
iterative closest point (Besl & McKay 1992). Points spread over the one
surface are each matched to the nearest point of the other. The turn and
shift that bring the matched pairs closest, in the sum of the squares of
what is left between them, are found in one step (Umeyama 1991). The two
steps are repeated until nothing moves. In its trimmed form (Chetverikov,
Stepanov & Krsek 2005) only the closest share of the points is counted at
each step, so a part of the one bone that the other lacks does not pull
the fit.

The method finds a placing near where it starts, which need not be the
closest there is, and it creeps: a sheet laid on a sheet slides a little
at each step, for hundreds of steps, before it stops. So it is started
from many placings and run until nothing moves at all, the closest ending
is taken, and how many startings end at that same placing is told with
it.

The other bone is taken as a set of points and not as a surface. What is
left between the two bones is then never less than how far a point of the
other's surface lies from the nearest of its points, which is for whoever
gives the points to measure and say.

A bone can also be let change size as it is laid. Counting only the
closest share of its points then rewards a smaller bone, which can always
lie closer, so a size found that way is a thing to report and not a
measure of the bone.

Whether a point lies inside a closed surface is told by the surface's
winding number about the point (Jacobson, Kavan & Sorkine-Hornung 2013):
the solid angles that its triangles subtend there, summed, come to one
whole sphere inside the surface and to nothing outside it.

The four papers were not read for this module. Their records were found,
and the module follows the methods as they are generally stated.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .simm import Array
from .straight import part

# The share of a bone's points counted at each step, unless another is asked for.
KEEP = 0.8
# A fit has settled when no point moves by more than this, in metres, from one step to the next.
STILL = 1e-7
# Points whose second spread is under this share of their first lie on one line, and leave the turn about it open.
ON_A_LINE = 1e-9
# A point with a winding number over this is inside.
INSIDE = 0.5


@dataclass(frozen=True)
class Placing:
    """Where a bone is laid: its corners made larger or smaller about nought, turned about nought, and then shifted."""

    turn: Array
    shift: Array
    size: float = 1.0

    def put(self, points: Array) -> Array:
        out: Array = self.size * (np.asarray(points, dtype=np.float64) @ self.turn.T) + self.shift
        return out

    def then(self, after: Placing) -> Placing:
        """This placing with another made after it, as one."""
        return Placing(after.turn @ self.turn, after.size * (after.turn @ self.shift) + after.shift, after.size * self.size)

    def back(self) -> Placing:
        """The placing that undoes this one."""
        return Placing(self.turn.T, -(self.turn.T @ self.shift) / self.size, 1.0 / self.size)


LEFT_ALONE = Placing(np.eye(3), np.zeros(3))


def about(turn: Array) -> Array:
    """A turn as three angles in degrees, about the frame's three axes: its axis, as long as the angle it turns by.

    For a turn of a few degrees the three are near enough how far it turns
    about each axis in its own right.
    """
    turn = np.asarray(turn, dtype=np.float64)
    twice = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
    sine = float(np.linalg.norm(twice)) / 2
    angle = float(np.arctan2(sine, (float(np.trace(turn)) - 1.0) / 2))
    if sine < 1e-12:
        # No turn at all. A half turn has no axis that this can find, and no fit here comes near one.
        return np.zeros(3)
    out: Array = np.degrees(angle) * twice / (2 * sine)
    return out


def halfway(one: Array, other: Array) -> Array:
    """The turn midway between two turns, on the shortest way from the one to the other."""
    out: Array = np.asarray(one, dtype=np.float64) @ part(np.asarray(one, dtype=np.float64).T @ np.asarray(other, dtype=np.float64), 0.5)
    return out


def spread(points: Array, faces: NDArray[np.int64], count: int, seed: int = 0) -> Array:
    """Points spread over a surface, as many on each part as its area asks for, and the same points every time for one seed."""
    corners = np.asarray(points, dtype=np.float64)[np.asarray(faces).astype(np.int64)]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    if count < 1 or not float(area.sum()) > 0:
        raise ValueError("points are spread over a surface that has some area, and at least one of them")
    drawn = np.random.default_rng(seed)
    which = drawn.choice(len(area), size=count, p=area / area.sum())
    u, v = drawn.random(count), drawn.random(count)
    over = u + v > 1
    u[over], v[over] = 1 - u[over], 1 - v[over]
    out: Array = a[which] + u[:, None] * (b - a)[which] + v[:, None] * (c - a)[which]
    return out


def laid(mine: Array, theirs: Array, sized: bool = False) -> Placing:
    """The placing that brings each of `mine` closest to the one of `theirs` it is matched with, in the sum of the squares left.

    The bone is turned and shifted, and with `sized` made larger or
    smaller as well. It is never turned inside out: points that are the
    mirror of their matches are laid as close as a turn can lay them.
    """
    mine, theirs = np.asarray(mine, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
    if mine.shape != theirs.shape or mine.ndim != 2 or mine.shape[1] != 3 or len(mine) < 3:
        raise ValueError("a placing is found from three or more points, each matched with one other")
    middle, their_middle = mine.mean(axis=0), theirs.mean(axis=0)
    out_, their_out = mine - middle, theirs - their_middle
    spreads = np.linalg.svd(out_, compute_uv=False)
    if not spreads[1] > ON_A_LINE * spreads[0]:
        raise ValueError("points on one line leave the turn about that line open")
    left, stretch, right = np.linalg.svd(their_out.T @ out_ / len(mine))
    keep_hand = np.ones(3)
    if np.linalg.det(left) * np.linalg.det(right) < 0:
        keep_hand[-1] = -1.0
    turn = left @ np.diag(keep_hand) @ right
    size = float((stretch * keep_hand).sum() * len(mine) / (out_**2).sum()) if sized else 1.0
    return Placing(turn, their_middle - size * (turn @ middle), size)


class Onto:
    """The bone that another is laid on: points of it, and a way to find the nearest of them to any point."""

    def __init__(self, points: Array) -> None:
        self.points: Array = np.asarray(points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or len(self.points) < 3:
            raise ValueError("a bone to lay another on has three or more points")
        self.tree = cKDTree(self.points)

    def nearest(self, points: Array) -> tuple[Array, NDArray[np.intp]]:
        """How far each point is from the nearest of the bone's points, and which that is."""
        far, which = self.tree.query(np.asarray(points, dtype=np.float64), workers=-1)
        return np.asarray(far, dtype=np.float64), np.asarray(which, dtype=np.intp)


@dataclass(frozen=True)
class Fit:
    """A bone as it ended laid on another."""

    placing: Placing
    # The root of the mean square distance of the share of points counted, in the units of the bones.
    near: float
    # How far every point ends from the nearest point of the other bone, counted or not.
    apart: Array
    steps: int
    settled: bool


def kept(count: int, keep: float) -> int:
    """How many of a bone's points a share of them is."""
    if not 0.0 < keep <= 1.0:
        raise ValueError("the share of points counted is over nought and at most one")
    return max(3, int(keep * count))


def settle(points: Array, onto: Onto, start: Placing = LEFT_ALONE, keep: float = KEEP, sized: bool = False, steps: int = 300, still: float = STILL) -> Fit:
    """Lay a bone's points on another bone from one starting placing, until nothing moves."""
    points = np.asarray(points, dtype=np.float64)
    count = kept(len(points), keep)
    placing, done, settled = start, 0, False
    while done < steps and not settled:
        done += 1
        now = placing.put(points)
        far, which = onto.nearest(now)
        closest = np.argsort(far, kind="stable")[:count]
        placing = laid(points[closest], onto.points[which[closest]], sized)
        settled = float(np.abs(placing.put(points) - now).max()) < still
    apart, _ = onto.nearest(placing.put(points))
    near = float(np.sqrt((np.sort(apart)[:count] ** 2).mean()))
    return Fit(placing, near, apart, done, settled)


def starts(middle: Array, shifts: Sequence[Array], turns: Sequence[Array], first: Placing = LEFT_ALONE) -> list[Placing]:
    """Placings to start from: after a first placing, each turn made about a point, and each shift after each turn."""
    middle = np.asarray(middle, dtype=np.float64)
    out: list[Placing] = []
    for turn in turns:
        turn = np.asarray(turn, dtype=np.float64)
        out.extend(first.then(Placing(turn, middle - turn @ middle + np.asarray(shift, dtype=np.float64))) for shift in shifts)
    return out


def many(points: Array, onto: Onto, starting: Sequence[Placing], keep: float = KEEP, sized: bool = False, steps: int = 300) -> list[Fit]:
    """A bone laid on another from every one of the starting placings, in their order."""
    if not starting:
        raise ValueError("a fit is started from at least one placing")
    return [settle(points, onto, start, keep, sized, steps) for start in starting]


@dataclass(frozen=True)
class Ending:
    """A placing that startings ended at, and how many of them."""

    fit: Fit
    # How many startings carry the probe to within `same` of where this one carries it, this one among them.
    count: int


def endings(fits: Sequence[Fit], probe: Array, same: float = 0.01) -> list[Ending]:
    """The placings that the startings which settled ended at, the closest first.

    `probe` is a point fixed to the bone, such as a joint's centre. The
    fits are gone through from the closest, by the distance of the share
    of points counted. Each is counted with the first ending found so far
    that carries the probe to within `same` of where it carries it, and
    is a new ending if there is none. A fit that did not settle is no
    ending and is left out.
    """
    probe = np.asarray(probe, dtype=np.float64)
    settled = [k for k in range(len(fits)) if fits[k].settled]
    order = sorted(settled, key=lambda k: (fits[k].near, k))
    leaders: list[int] = []
    counts: list[int] = []
    for k in order:
        there = fits[k].placing.put(probe)
        for at, leader in enumerate(leaders):
            if float(np.linalg.norm(fits[leader].placing.put(probe) - there)) <= same:
                counts[at] += 1
                break
        else:
            leaders.append(k)
            counts.append(1)
    return [Ending(fits[leader], count) for leader, count in zip(leaders, counts, strict=True)]


def closed(faces: NDArray[np.int64]) -> int:
    """How many edges of a surface have a triangle on one side only: none, for a surface that is closed."""
    faces = np.asarray(faces).astype(np.int64)
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts == 1).sum())


def winding(points: Array, corners: Array, faces: NDArray[np.int64], at_once: int = 256) -> Array:
    """A surface's winding number about each point: one inside a closed surface that faces outwards, nought outside it."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(corners, dtype=np.float64)[np.asarray(faces).astype(np.int64)]
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    out = np.empty(len(points))
    for first in range(0, len(points), at_once):
        here = points[first : first + at_once, None, :]
        u, v, w = a[None] - here, b[None] - here, c[None] - here
        long_u, long_v, long_w = np.linalg.norm(u, axis=2), np.linalg.norm(v, axis=2), np.linalg.norm(w, axis=2)
        above = np.einsum("ijk,ijk->ij", u, np.cross(v, w))
        below = long_u * long_v * long_w + np.einsum("ijk,ijk->ij", u, v) * long_w + np.einsum("ijk,ijk->ij", v, w) * long_u + np.einsum("ijk,ijk->ij", w, u) * long_v
        out[first : first + at_once] = (2 * np.arctan2(above, below)).sum(axis=1) / (4 * np.pi)
    return out


def inside(points: Array, corners: Array, faces: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Which points lie inside a surface."""
    out: NDArray[np.bool_] = winding(points, corners, faces) > INSIDE
    return out
