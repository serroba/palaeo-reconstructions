"""One animal's bones laid on the same bones of another kind, and how each part must be stretched for it.

A base animal has a skin that hangs on its bones. Another kind has bones of
other lengths and widths. If each of the base's bones can be laid on the other
animal's, the same move and stretch can be given to the flesh round it.

**A bone of a limb** is laid on by closest points, as `laid` does with one size
for the whole bone. From there it is let stretch by itself in every way: at
each round the straight-line map that brings the paired points nearest is found
at once. Which end is which, and how it is rolled, is found by trying sixteen
ways. A stretch found so comes out too small, as a bone that is made smaller
comes nearer to everything. So only its turn is kept. How large the bone is
made, along it and across, is told by the room in the hull of each and by how
that room is spread.

**A backbone** cannot be laid on so. Its vertebrae are like the teeth of a
comb: by closest points alone, one animal's come to lie between the other's,
and the fit then makes their spines shorter to bring them near. So they are
counted, by the tips of their spines, and each is put with the same one of the
other animal. Four things are then read off at each: where its middle is, which
way the line of the middles runs there, and how far the bones reach up, down
and to the sides. A place near the backbone is told by how far along the count
it is and how far it is from the middle, and goes to the same place along the
other's, farther out or nearer in by how the reaches differ.

**How thick** the flesh should be is a question of its own. A bone can be put in
the same place and pointed the same way, and be given another stretch.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
from scipy.spatial import ConvexHull, cKDTree

from .coat import WORKERS, about
from .laid import Laid, lay, matched
from .simm import Array
from .skin import thinned

Whole = NDArray[np.int64]

# The share of the pairs that count, how still a bone is when it is done, in the points' own unit, and how many rounds are tried.
KEEP, STILL, ROUNDS = 0.9, 1e-3, 300
# How many rolls about its length a bone is tried by, each both ways round, and how many corners are enough to tell them apart.
ROLLS, FEW = 8, 400
# In millimetres, for the line through a backbone's middle: how much of it on each side of a place tells its middle, how few corners do not, and how far the line is smoothed.
HALF, FEWEST, SMOOTH = 8.0, 4, 15.0
# In millimetres, for the spines: how thin a slice is, how far to the side of the middle a spine is looked for, how far its outline is smoothed, how far one must stand out, and how close two may be.
THIN, BESIDE, BLUR, STANDS, BETWEEN = 0.8, 6.0, 1.2, 0.8, 6.0
# How many vertebrae the difference between two animals' reaches is evened out over.
EVEN = 5
# How far past its ends a backbone's line is carried on, in millimetres.
PAST = 300.0
UP, DOWN, SIDE = range(3)


def matrix(linear: Array, move: Array) -> Array:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = linear, move
    return out


def moved(points: Array, by: Array) -> Array:
    """Points moved by one map."""
    out: Array = points @ by[:3, :3].T + by[:3, 3]
    return out


def apart(points: Array, onto: Array) -> tuple[float, float]:
    """How far the middle one of some points is from the nearest of others, and the other way about."""
    return float(np.median(cKDTree(onto).query(points)[0])), float(np.median(cKDTree(points).query(onto)[0]))


def even(points: Array, cell: float) -> Array:
    """One corner for every cube of a grid that holds any, so that no part of a bone counts for more by being drawn finer."""
    out: Array = points[thinned(points, cell)]
    return out


# A bone of a limb.


def paired(here: Array, onto: Array, there: cKDTree, keep: float) -> tuple[Whole, Whole]:
    """Which of the points goes with which of the others: every point's nearest and every other's, without the pairs farthest apart."""
    far, which = there.query(here)
    near = far <= np.quantile(far, keep)
    back, whose = cKDTree(here).query(onto)
    close = back <= np.quantile(back, keep)
    return np.r_[np.flatnonzero(near), whose[close]], np.r_[which[near], np.flatnonzero(close)]


def ways(points: Array, onto: Array) -> list[Laid]:
    """First guesses at how a long bone lies on another: its longest way along the other's, either end first, at every roll."""

    def own(cloud: Array) -> tuple[Array, Array, float]:
        spread, axes = np.linalg.eigh(np.cov(cloud.T))
        axes = axes[:, ::-1].copy()
        axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
        return cloud.mean(axis=0), axes, float(np.sqrt(spread[-1]))

    (one, mine, long), (two, theirs, wide) = own(points), own(onto)
    out = []
    for end in (1.0, -1.0):
        for roll in np.arange(ROLLS) * 360.0 / ROLLS:
            turn = theirs @ np.diag([end, 1.0, end]) @ about(np.array([1.0, 0.0, 0.0]), float(roll)) @ mine.T
            out.append(Laid(wide / long, turn, two - wide / long * turn @ one))
    return out


def stretched(points: Array, onto: Array, start: Array, keep: float = KEEP) -> Array:
    """The map that lays a bone on another and stretches it, from a first guess."""
    there, now = cKDTree(onto), start
    for _ in range(ROUNDS):
        here = moved(points, now)
        mine, theirs = paired(here, onto, there, keep)
        found = np.linalg.lstsq(np.c_[points[mine], np.ones(len(mine))], onto[theirs], rcond=None)[0]
        new = matrix(found[:3].T, found[3])
        still = np.abs(moved(points, new) - here).max() < STILL
        now = new
        if still:
            return now
    raise ValueError(f"the bone was still being stretched after {ROUNDS} rounds")


def rounded(points: Array, onto: Array, start: Laid, rounds: int) -> tuple[float, Laid]:
    """A few rounds of closest points with one size, and how far off the bone then is."""
    there, now = cKDTree(onto), start
    for _ in range(rounds):
        mine, theirs = paired(now.at(points), onto, there, KEEP)
        now = matched(points[mine], onto[theirs])
    return sum(apart(now.at(points), onto)), now


def solid(points: Array) -> tuple[float, Array, Array]:
    """What the hull of some points holds, the middle of that room, and how it is spread about its middle."""
    found = ConvexHull(points)
    here = points[found.vertices].mean(axis=0)
    # A pyramid from there to every face. Its spread is that of its four corners, the first of which is nought.
    corners = points[found.simplices] - here
    room = np.abs(np.linalg.det(corners)) / 6.0
    total, sums = room.sum(), corners.sum(axis=1)
    middle = (room[:, None] * sums).sum(axis=0) / (4.0 * total)
    spread = (np.einsum("n,nki,nkj->ij", room, corners, corners) + np.einsum("n,ni,nj->ij", room, sums, sums)) / (20.0 * total)
    return float(total), here + middle, spread - np.outer(middle, middle)


def sized(points: Array, onto: Array, by: Array) -> Array:
    """The same turn as a map gives a bone, with the size that makes the room in its hull lie as that of the other's does."""

    def root(spread: Array) -> Array:
        size, axes = np.linalg.eigh(spread)
        out: Array = (axes * np.sqrt(size)) @ axes.T
        return out

    (_, here, mine), (_, there, theirs) = solid(points), solid(onto)
    left, _, right = np.linalg.svd(np.linalg.inv(root(theirs)) @ by[:3, :3] @ root(mine))
    linear = root(theirs) @ left @ right @ np.linalg.inv(root(mine))
    return matrix(linear, there - linear @ here)


def bone(points: Array, onto: Array) -> tuple[Laid, Array]:
    """How a long bone lies on the same bone of another kind: with one size, and stretched its own way."""

    def few(cloud: Array) -> Array:
        return cloud[:: max(1, len(cloud) // FEW)]

    tried = [rounded(few(points), few(onto), one, 30) for one in ways(points, onto)]
    best = min(tried, key=lambda one: one[0])[1]
    first = lay(points, onto, best, KEEP, True)
    return first, stretched(points, onto, matrix(first.size * first.turn, first.move))


def together(jobs: Sequence[tuple[Array, Array]]) -> list[tuple[Laid, Array]]:
    """Several bones laid on at once."""
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(lambda one: bone(*one), jobs))


def stretches(by: Array, axis: Array) -> tuple[float, float]:
    """How many times as long a map makes a bone along its axis, and how many times as wide across it, by the area of a cut."""
    along = float(np.linalg.norm(by[:3, :3] @ axis) / np.linalg.norm(axis))
    return along, float(np.sqrt(np.linalg.det(by[:3, :3]) / along))


def restretched(by: Array, middle_: Array, axis: Array, along: float, across: float) -> Array:
    """A map that puts the middle of a bone in the same place and points it the same way, with another stretch along it and one across it."""
    way = axis / np.linalg.norm(axis)
    left, _, right = np.linalg.svd(by[:3, :3])
    turn = left @ right
    if np.linalg.det(turn) < 0:
        raise ValueError("a map that turns a bone into its mirror")
    gone, wanted = turn @ way, by[:3, :3] @ way
    wanted = wanted / np.linalg.norm(wanted)
    side = np.cross(gone, wanted)
    far = float(np.linalg.norm(side))
    if far > 1e-9:
        turn = about(side / far, float(np.degrees(np.arctan2(far, gone @ wanted)))) @ turn
    linear = turn @ (across * np.eye(3) + (along - across) * np.outer(way, way))
    return matrix(linear, moved(middle_[None], by)[0] - linear @ middle_)


# A backbone, which lies along the scan's third axis with the head first.


def middles(points: Array, at: Array) -> Array:
    """The line through the middle of a backbone, by the middle one of the corners round each of some places along it, smoothed."""
    line = np.full((len(at), 2), np.nan)
    for row, one in enumerate(at):
        near = np.abs(points[:, 2] - one) < HALF
        if near.sum() >= FEWEST:
            line[row] = np.median(points[near][:, :2], axis=0)
    known = np.isfinite(line[:, 0])
    if not known.any():
        raise ValueError("no backbone along the places asked after")
    step = float(abs(at[0] - at[1]))
    for way in range(2):
        line[:, way] = gaussian_filter1d(np.interp(np.arange(len(at)), np.flatnonzero(known), line[known, way]), SMOOTH / step, mode="nearest")
    return np.column_stack([line, at])


def spines(points: Array, line: Array, up: float) -> Array:
    """The tip of every vertebra's spine, head first: where the backbone, seen from the side, is highest over its middle line. `up` is which way along the second axis is up."""
    over, tips = np.zeros(len(line)), line.copy()
    for row, one in enumerate(line):
        near = points[(np.abs(points[:, 2] - one[2]) < THIN) & (np.abs(points[:, 0] - one[0]) < BESIDE)]
        if len(near):
            best = near[(up * near[:, 1]).argmax()]
            over[row], tips[row] = up * (best[1] - one[1]), best
    step = float(line[0, 2] - line[1, 2])
    peaks, _ = find_peaks(gaussian_filter1d(over, BLUR / step), prominence=STANDS, distance=BETWEEN / step)
    # The highest corner near each peak, as the peak itself was found on a smoothed outline.
    rows = [np.arange(max(0, one - 2), min(len(line), one + 3)) for one in peaks]
    return np.array([tips[near[over[near].argmax()]] for near in rows])


@dataclass(frozen=True)
class Backbone:
    """A backbone told by its vertebrae: the number of each, its middle, three ways there as columns, across, up and ahead, and how far the bones reach up, down and to the sides."""

    number: Array
    line: Array
    ways: Array
    reach: Array

    def __len__(self) -> int:
        return len(self.number)

    def first(self, many: int) -> Backbone:
        return Backbone(self.number[:many], self.line[:many], self.ways[:many], self.reach[:many])

    def count(self, at: Array) -> Array:
        """How far along the count some places along the third axis are."""
        out: Array = np.interp(-at, -self.line[:, 2], self.number)
        return out

    def place(self, number: float) -> float:
        """Where along the third axis a number of the count is."""
        return float(np.interp(number, self.number, self.line[:, 2]))


def backbone(points: Array, up: float, first: int) -> Backbone:
    """Read a backbone. `first` is the number of the vertebra whose spine is found first.

    The second vertebra's spine is a long blade with no one tip, and the
    first's is part of an arch, so the count begins at the third. What lies
    ahead of it is told as one, half way along, and by its front end.
    """
    at = np.arange(points[:, 2].max(), points[:, 2].min(), -1.0)
    line = middles(points, at)
    tips = spines(points, line, up)[3 - first :]
    front, z = float(at[0]), tips[:, 2]
    between = 0.5 * (z[1:] + z[:-1])
    ends = np.r_[front, z[0] + 0.5 * (z[0] - z[1]), between, z[-1] - 0.5 * (z[-2] - z[-1])]
    rows = np.r_[front, 0.5 * (ends[0] + ends[1]), z]
    where = np.column_stack([np.interp(-rows, -at, line[:, way]) for way in range(2)] + [rows])
    off = points[:, :2] - np.column_stack([np.interp(-points[:, 2], -at, line[:, way]) for way in range(2)])
    reach = []
    for high, low in pairwise(ends):
        near = off[(points[:, 2] <= high) & (points[:, 2] > low)]
        reach.append([(up * near[:, 1]).max(), -(up * near[:, 1]).min(), 0.5 * np.ptp(near[:, 0])])
    ahead = -np.gradient(where, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    across = np.cross([0.0, up, 0.0], ahead)
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    number = np.r_[1.0, 1.0 + (front - rows[1]) / (front - z[0]) * 2.0, np.arange(3.0, 3.0 + len(z))]
    return Backbone(number, where, np.stack([across, np.cross(ahead, across), ahead], axis=2), np.array([reach[0], *reach]))


@dataclass(frozen=True)
class Along:
    """How one backbone lies along another: the vertebrae both have, and at each how many times as far from the middle a place is put, up, down and to the sides."""

    own: Backbone
    other: Backbone
    scale: Array

    @property
    def lengths(self) -> Array:
        """How many times as far apart the other's vertebrae are, at each."""
        one, two = (np.linalg.norm(np.gradient(bones.line, bones.number, axis=0), axis=1) for bones in (self.own, self.other))
        out: Array = np.exp(gaussian_filter1d(np.log(two / one), 1.0, mode="nearest"))
        return out

    def at(self, points: Array) -> Array:
        """Where places round the base's backbone go."""
        number, lines, turns, scale = self.own.number, [self.own.line, self.other.line], [self.own.ways, self.other.ways], self.scale
        # Past its ends a backbone runs on straight, at the last vertebra's own stretch.
        far = [PAST, PAST * self.lengths[0]], [PAST, PAST * self.lengths[-1]]
        lines = [np.vstack([line[0] + ahead * way[0, :, 2], line, line[-1] - behind * way[-1, :, 2]]) for line, way, ahead, behind in zip(lines, turns, *far, strict=True)]
        number = np.r_[number[0] - 1.0, number, number[-1] + 1.0]
        turn = np.einsum("nij,nkj->nik", turns[1], turns[0])
        turn, scale = np.concatenate([turn[:1], turn, turn[-1:]]), np.concatenate([scale[:1], scale, scale[-1:]])
        where = np.interp(-points[:, 2], -lines[0][:, 2], number)

        def read(rows: Array) -> Array:
            flat = rows.reshape(len(rows), -1)
            return np.column_stack([np.interp(where, number, one) for one in flat.T]).reshape(len(points), *rows.shape[1:])

        off = points - read(lines[0])
        by = read(scale)
        high = np.einsum("ni,ni->n", off, read(np.concatenate([turns[0][:1], turns[0], turns[0][-1:]]))[:, :, 1]) > 0
        off = off * np.column_stack([by[:, SIDE], np.where(high, by[:, UP], by[:, DOWN]), np.ones(len(points))])
        out: Array = read(lines[1]) + np.einsum("nij,nj->ni", read(turn), off)
        return out

    def scaled(self, up: Array | float, down: Array | float, side: Array | float) -> Along:
        """The same with other sizes."""
        return replace(self, scale=np.stack(np.broadcast_arrays(np.asarray(up, float), down, side, self.own.number)[:3], axis=1).copy())

    def frame(self, at: float) -> tuple[Array, Array]:
        """The middle of the other's backbone where the base's place along the third axis goes, and the way across there."""
        here = np.array([*(np.interp(-at, -self.own.line[:, 2], self.own.line[:, way]) for way in range(2)), at])
        number = self.own.count(np.array([at]))
        way = np.array([np.interp(number, self.other.number, self.other.ways[:, row, 0])[0] for row in range(3)])
        return self.at(here[None])[0], way / np.linalg.norm(way)


def along(own: Backbone, other: Backbone, over: int = EVEN) -> Along:
    """Put each vertebra of one backbone with the same one of another, for as many as both have."""
    many = min(len(own), len(other))
    own, other = own.first(many), other.first(many)
    ratio = np.log(other.reach / own.reach)
    scale = np.exp(gaussian_filter1d(median_filter(ratio, size=(over, 1), mode="nearest"), over / 5.0, axis=0, mode="nearest"))
    return Along(own, other, scale)


def mirror(at: Array, across: Array) -> Array:
    """The mirror through a place, facing a given way."""
    linear = np.eye(3) - 2.0 * np.outer(across, across)
    return matrix(linear, at - linear @ at)


def beyond(points: Array, faces: Whole, at: float) -> float:
    """How much of a closed surface's room lies ahead of a flat cut across the third axis."""
    one, two, three = (points[faces[:, n]] for n in range(3))
    flat = 0.5 * ((two[:, 0] - one[:, 0]) * (three[:, 1] - one[:, 1]) - (two[:, 1] - one[:, 1]) * (three[:, 0] - one[:, 0]))
    high = np.sort(np.stack([one[:, 2], two[:, 2], three[:, 2]], axis=1) - at, axis=1)
    whole = high.mean(axis=1)
    low, mid, top = high.T
    # The mean over a triangle of a height that counts for nothing below the cut: whole, or by the one corner over it, or by the one under it.
    with np.errstate(divide="ignore", invalid="ignore"):
        peak = top**3 / (3.0 * (top - low) * (top - mid))
        pit = whole - low**3 / (3.0 * (low - mid) * (low - top))
    mean = np.where(low >= 0, whole, np.where(top <= 0, 0.0, np.where(mid <= 0, peak, pit)))
    return float((flat * mean).sum())


def outline(points: Array, faces: Whole, at: float) -> Array:
    """Where a surface meets a flat cut across the third axis: two ends for each triangle it goes through."""
    over = points[:, 2] > at
    some = faces[over[faces].any(axis=1) & ~over[faces].all(axis=1)]
    # The corner that is by itself on its side of the cut, and the two others.
    alone = np.where(over[some].sum(axis=1) == 1, over[some].argmax(axis=1), over[some].argmin(axis=1))
    rows = np.arange(len(some))
    tip = points[some[rows, alone]]
    ends = []
    for step in (1, 2):
        other = points[some[rows, (alone + step) % 3]]
        part = (at - tip[:, 2]) / (other[:, 2] - tip[:, 2])
        ends.append((tip + part[:, None] * (other - tip))[:, :2])
    return np.stack(ends, axis=1)
