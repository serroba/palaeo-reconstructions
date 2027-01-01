"""Put the bones of a scan back where they lay, by the corners along their cuts, and lay one neck along another.

The scans' authors turned each animal's bones into one standing pose. Where
they left the skin as it lay in the scanner, the bones are no longer in it. Two
things they published tell where each was.

**A hull.** The hulls of the limbs' bones and of the skull were left with the
skin. A hull's corners are corners of its bone, so the bone goes back onto them
with nothing left over. A bone may have been seen in a mirror for the pose, and
then goes back through one.

**A cut.** `lattice.py` tells how two pieces that were one when they were
traced share the corners along the cut between them, and only where the piece
lay. There it was asked of pieces whose turn was nearly known. Here nothing is:
a grid of voxels can be laid on itself in eight ways, and a piece is tried in
all eight, at every move by whole voxels. So a trunk is found from a thigh bone
that its hull put back, and a neck from the trunk, one piece after another.

**A neck** has no one shape to lay on another's. Its flesh is told by how far
along it lies and how far off the line through the vertebrae, in three ways
that are carried along that line without being rolled about it. If the skull at
its end is then rolled another way, that roll is let in evenly from the trunk
on.

Lengths are in millimetres. A piece's corners are rows, and maps are of four by
four.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull, cKDTree

from . import lattice, mend, tailor
from .coat import WORKERS
from .lattice import Lattice
from .simm import Array

# How many rounds of closest corners a bone is given on its hull, and how many of them, in a hundred, may be another bone's or another version's.
ROUNDS, KEEP = 60, 0.9
# How many of a piece's corners are enough to lay it on the voxels.
ENOUGH = 20_000
# Two corners so near each other are one, once both pieces are on the voxels. `lattice.py` lets them be four times as far, and a trunk then has fifty million pairs by chance.
SAME = 0.001
# How many of the places that share the most corners are held against those next to them.
LIKELY = 400
# How far a place must stand out from those next to it, as `lattice.Places.stands` counts it, and how many times as far as the best at another turn, to be told by more than chance.
SURE, CLEAR = 12.0, 1.5
# A neck's line is told at so many places, and smoothed over so many of them.
PLACES, SMOOTH = 61, 2.0


@dataclass(frozen=True)
class Met:
    """Where a piece lay: the map that puts it there, how many of its corners then fall on the other piece's, how many do at the best place next to it, and how far that stands out."""

    by: Array
    shared: int
    beside: int
    stands: float


def through(turn: Array, move: Array) -> Array:
    return tailor.matrix(turn, move)


def on_hull(points: Array, hull: Array) -> tuple[Array, float]:
    """The map that puts a bone back into its own hull, in a mirror if need be, and how far the hull's corners then are from the bone's, by the middle one."""
    corners = points[ConvexHull(points).vertices]
    near = cKDTree(corners)
    (_, here, mine), (_, there, theirs) = tailor.solid(points), tailor.solid(hull)
    one, two = np.linalg.eigh(mine)[1], np.linalg.eigh(theirs)[1]
    best: tuple[float, Array] | None = None
    for signs in itertools.product((1.0, -1.0), repeat=3):
        turn = two @ np.diag(signs) @ one.T
        flip = np.diag([np.sign(np.linalg.det(turn)), 1.0, 1.0])
        turn, seen = turn @ flip, cKDTree(corners @ flip)
        move = there - turn @ flip @ here
        for _ in range(ROUNDS):
            far, which = seen.query((hull - move) @ turn)
            kept = far <= np.quantile(far, KEEP)
            turn, move = mend.rigid((corners @ flip)[which[kept]], hull[kept])
        by = through(turn @ flip, move)
        off = float(np.median(near.query((hull - by[:3, 3]) @ np.linalg.inv(by[:3, :3]).T)[0]))
        if best is None or off < best[0]:
            best = off, by
    assert best is not None
    return best[1], best[0]


def few(points: Array) -> Array:
    out: Array = points[:: max(1, len(points) // ENOUGH)]
    return out


def settled(points: Array, by: Array, on: Lattice) -> Array:
    """A map that nearly puts a piece back, brought onto the voxels."""
    put = lattice.laid(tailor.moved(few(points), by), on, np.eye(3))
    return through(put.turn, put.move) @ by


def ways(points: Array, on: Lattice, seed: int = 0) -> list[Array]:
    """The eight maps that lay a piece, turned who knows how, on the voxels. Its middle stays where it was, to within a voxel."""
    grid = mend.read_grid(points, tuple(on.voxel), seed, waves=np.eye(3))
    middle = points.mean(axis=0)
    turns = [one @ grid.turn.T for one in mend.alike()]
    return [settled(points, through(turn, middle - turn @ middle), on) for turn in turns]


def met(points: Array, by: Array, other: Array, on: Lattice) -> Met:
    """The move by whole voxels at which a piece, laid on them by a map, shares the most corners with another. It counts as `lattice.shared` does, and asks how many are shared next to a place of the likeliest places alone."""
    here, there = on.told(tailor.moved(points, by)), on.told(other)
    # Two corners can only fall on each other if they are at the same place in their own voxels.
    within = [cKDTree(np.minimum(np.mod(one - on.start, on.voxel), np.nextafter(on.voxel, 0.0)), boxsize=on.voxel) for one in (here, there)]
    pairs = within[0].sparse_distance_matrix(within[1], SAME, output_type="ndarray")
    if not len(pairs):
        return Met(by, 0, 0, 0.0)
    apart = np.rint((there[pairs["j"]] - here[pairs["i"]]) / on.voxel).astype(np.int64)
    low = apart.min(axis=0) - 1
    wide = tuple(apart.max(axis=0) - low + 2)
    number, count = np.unique(np.ravel_multi_index(tuple((apart - low).T), wide), return_counts=True)
    likely = np.argsort(-count, kind="stable")[:LIKELY]
    moves = np.stack(np.unravel_index(number[likely], wide), axis=1)
    beside = np.zeros(len(moves), dtype=np.int64)
    for step in itertools.product((-1, 0, 1), repeat=3):
        if any(step) and np.linalg.norm(step) < lattice.BESIDE:
            asked = np.ravel_multi_index(tuple((moves + step).T), wide)
            at = np.minimum(np.searchsorted(number, asked), len(number) - 1)
            beside = np.maximum(beside, np.where(number[at] == asked, count[at], 0))
    stands = (count[likely] - beside) / np.sqrt(np.maximum(beside, 1))
    best = int(np.argmax(stands))
    return Met(through(np.eye(3), (moves[best] + low) * on.voxel) @ by, int(count[likely][best]), int(beside[best]), float(stands[best]))


def by_cut(points: Array, turned: Sequence[Array], other: Array, on: Lattice) -> tuple[Met, float]:
    """Where a piece lay, told by the cut between it and one that is back, out of all the ways it may be turned; and how far the best place at another turn stands out."""
    with ThreadPoolExecutor(WORKERS) as pool:
        tried = list(pool.map(lambda by: met(points, by, other, on), turned))
    tried.sort(key=lambda one: -one.stands)
    if tried[0].stands < max(SURE, CLEAR * tried[1].stands):
        raise ValueError(f"no place of the piece stands out: the best shares {tried[0].shared} corners and {tried[0].beside} next to it, and the best at another turn {tried[1].shared} and {tried[1].beside}")
    return tried[0], tried[1].stands


def common(points: Array, other: Array) -> Array:
    """The middle of the corners two pieces share."""
    far, _ = cKDTree(other).query(points)
    if not (far < SAME).any():
        raise ValueError("the pieces share no corner")
    out: Array = points[far < SAME].mean(axis=0)
    return out


def slices(points: Array, thick: float = 1.5) -> Array:
    """The line through the middle of a piece of neck that lies along the third axis, its last end first."""
    low, high = points[:, 2].min(), points[:, 2].max()
    out = []
    for at in np.arange(high - 0.5 * thick, low, -0.5 * thick):
        near = points[np.abs(points[:, 2] - at) < 0.5 * thick]
        if len(near) >= tailor.FEWEST:
            out.append([*np.median(near[:, :2], axis=0), at])
    return np.array(out)


# A neck along a neck.


@dataclass(frozen=True)
class Line:
    """A neck's line from the trunk to the skull, by places as far from each other all along, three ways at each as columns, the third of them ahead, and how long it is."""

    at: Array
    ways: Array
    long: float

    def rolled(self, by: Array) -> Line:
        """The same with the ways at each place rolled about the line, by so many radians."""
        c, s, o = np.cos(by), np.sin(by), np.zeros(len(by))
        turn = np.stack([np.stack([c, -s, o], axis=1), np.stack([s, c, o], axis=1), np.stack([o, o, o + 1.0], axis=1)], axis=1)
        return Line(self.at, self.ways @ turn, self.long)


def brought(one: Array, other: Array) -> Array:
    """The least turn that brings one way to another."""
    side, along = np.cross(one, other), float(one @ other)
    flat = np.array([[0.0, -side[2], side[1]], [side[2], 0.0, -side[0]], [-side[1], side[0], 0.0]])
    out: Array = np.eye(3) + flat + flat @ flat / (1.0 + along)
    return out


def line(points: Sequence[Array] | Array, up: Array) -> Line:
    """A smooth line through some places, its ways carried along it unrolled from its first place, where the second of them is as near to `up` as it can be."""

    def evenly(places: Array) -> tuple[Array, float]:
        far = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(places, axis=0), axis=1))]
        return np.column_stack([np.interp(np.linspace(0.0, far[-1], PLACES), far, places[:, way]) for way in range(3)]), float(far[-1])

    # Smoothed before it is measured: the middles of slices jump from side to side, and a line through them as they are is longer than the neck. Beyond each end it goes on as it came, seen through that end, so that the ends stay.
    first, _ = evenly(np.asarray(points, dtype=float))
    wide = int(4 * SMOOTH)
    at, long = evenly(gaussian_filter1d(np.pad(first, ((wide, wide), (0, 0)), mode="reflect", reflect_type="odd"), SMOOTH, axis=0, truncate=4.0)[wide:-wide])
    ahead = np.gradient(at, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    over = up - ahead[0] * (up @ ahead[0])
    over /= np.linalg.norm(over)
    now: Array = np.column_stack([np.cross(over, ahead[0]), over, ahead[0]])
    out = []
    for way in np.asarray(ahead):
        now = brought(now[:, 2], way) @ now
        out.append(now)
    return Line(at, np.array(out), long)


def spread(points: Array, along: Line) -> float:
    """How far a neck's bones reach from its line: the root of the mean square of it, over the corners."""
    return float(np.sqrt(np.mean(cKDTree(along.at).query(points)[0] ** 2)))


def roll(own: Line, other: Line, head: Array) -> float:
    """How far the skull is rolled about the neck's end beyond what the lines carry to it, in radians. `head` is how the skull is turned from the one animal to the other."""
    left = other.ways[-1].T @ head @ own.ways[-1]
    return float(np.arctan2(left[1, 0] - left[0, 1], left[0, 0] + left[1, 1]))


def along(own: Line, other: Line, at: Array, across: float, length: float) -> list[Array]:
    """One map for each of some bones of a neck, told by their middles: from its place on the one line to the same on the other, made so many times as wide and as long."""
    which = cKDTree(own.at).query(at)[1]
    size = np.diag([across, across, length])
    out = []
    for one in which:
        linear = other.ways[one] @ size @ own.ways[one].T
        out.append(through(linear, other.at[one] - linear @ own.at[one]))
    return out
