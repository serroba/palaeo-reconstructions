"""Lay a piece of a traced scan back on the voxels it was traced from, and find where along them it lay.

A surface traced through a scan has its corners on the edges of the scan's
voxels, and many of them in the very middle of one. `mend.py` finds how a
piece that was moved is turned by waves that beat over all its corners. Here
only the corners in the middles are asked, and each is laid on its own. They
fix the turn and the place to the last figure the file was written with.

A piece may then still lie any number of whole voxels from where it was. Two
pieces that were one when they were traced share the corners along the cut
between them, and only where the piece lay do they fall on each other. The
corners in the middles cannot tell, as one bone laid over another like it has
many of those in common. The others can: how far along its edge each is was
told by the scan at that one place, and two of them are as far along only by
chance or if they were the same corner. How many fall on each other is
counted for every place at once.

If the pieces were turned about a joint and not slid, the turns say it again
with no corner asked: the piece must have gone round some line near the
joint, with nothing left along that line.

Lengths are in millimetres. A piece's corners are rows, and a turn acts from
the left: `points @ turn.T + move`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import mend
from .mend import Whole
from .simm import Array

# The middles of a voxel's three edges, in voxels, and the waves that beat over all of them, in waves to a voxel. The slanted waves of `mend.py` count the corners near the ends of an edge against those in its middle, and are drowned where a scan has as many of the one as of the other, as the caiman's bones have.
MIDDLES = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]])
HALVES = np.diag([2.0, 2.0, 2.0])
# How near the middle of an edge a corner counts as being in it, and how far from it one counts as not. The files are written to a thousandth of a millimetre.
ON, OFF = 0.003, 0.02
# How near a corner must be to be used, from the first guess on, and how many times each is asked.
NEARER, ROUNDS = (0.08, 0.05, 0.03, 0.015, 0.006, 0.004, ON, ON), 6
# Two corners so near each other are one.
SAME = 0.004
# Two places nearer each other than this many voxels are next to each other: one along any of a voxel's ways, or one along two of them.
BESIDE = 1.5


@dataclass(frozen=True)
class Lattice:
    """The voxels of a scan: where the corner of one is, and their sides."""

    start: Array
    voxel: Array

    def nearest(self, points: Array) -> tuple[Array, Array]:
        """The middle of an edge that is nearest to each place, and how far it is."""
        at = (points - self.start) / self.voxel
        every = np.stack([(np.rint(at - one) + one) * self.voxel + self.start for one in MIDDLES])
        far = np.linalg.norm(every - points, axis=2)
        which, rows = far.argmin(axis=0), np.arange(len(points))
        return every[which, rows], far[which, rows]

    def share(self, points: Array) -> float:
        """The share of some places that are in the middle of an edge."""
        return float((self.nearest(points)[1] < ON).mean())

    def told(self, points: Array) -> Array:
        """The places that are not in the middle of an edge, each once."""
        once = np.unique(np.round(points, 5), axis=0)
        out: Array = once[self.nearest(once)[1] > OFF]
        return out


def halfway(points: Array, voxel: Array) -> Array:
    """How far some places are from a whole number of half voxels each way, all together, in voxels. Every corner in the middle of an edge is such a number from the corner of a voxel."""
    out: Array = np.angle(mend.beat(points, HALVES / voxel)) / (4.0 * np.pi)
    return out


def begun(points: Array, voxel: Sequence[float]) -> Lattice:
    """The voxels under a piece that was never turned, told by its corners alone."""
    side = np.asarray(voxel, dtype=float)
    # Which half it is, the most corners tell.
    tried = [Lattice((halfway(points, side) + 0.5 * np.array(which)) * side, side) for which in np.ndindex(2, 2, 2)]
    best = max(tried, key=lambda one: int((one.nearest(points)[1] < 0.01).sum()))
    for _ in range(8):
        middle, far = best.nearest(points)
        best = Lattice(best.start + (points - middle)[far < 0.01].mean(axis=0), side)
    return best


@dataclass(frozen=True)
class Put:
    """How a piece is turned and moved, and the share of its corners that are then in the middle of an edge."""

    turn: Array
    move: Array
    share: float

    def of(self, points: Array) -> Array:
        out: Array = points @ self.turn.T + self.move
        return out

    def back(self, points: Array) -> Array:
        """Where places were before."""
        out: Array = (points - self.move) @ self.turn
        return out


def laid(points: Array, lattice: Lattice, turn: Array) -> Put:
    """The turn near to one, and a move by less than a voxel from where that leaves the piece's middle, that lay its corners in the middles of the voxels' edges."""
    middle = points.mean(axis=0)
    first = middle - turn @ middle
    first = first - halfway(points @ turn.T + first - lattice.start, lattice.voxel) * lattice.voxel
    tried = []
    # Half a voxel off, some kinds of edges lie on others. The place that has the most corners is the one.
    for which in np.ndindex(2, 2, 2):
        put = Put(turn, first + 0.5 * np.array(which) * lattice.voxel, 0.0)
        for near in NEARER:
            for _ in range(ROUNDS):
                on, far = lattice.nearest(put.of(points))
                good = far < near
                if good.sum() < 6:
                    break
                put = Put(*mend.rigid(points[good], on[good]), 0.0)
        tried.append(Put(put.turn, put.move, lattice.share(put.of(points))))
    return max(tried, key=lambda one: one.share)


# The joints.


@dataclass(frozen=True)
class Places:
    """Moves of a piece by whole voxels at which any corner falls on another's, how many do at each, and how many at the best of the places next to it."""

    moves: Whole
    count: Whole
    beside: Whole

    @property
    def stands(self) -> Array:
        """How far each place stands out from the best next to it: how many more corners it has, by the root of how many that has, which is about how much a count strays by chance."""
        out: Array = (self.count - self.beside) / np.sqrt(np.maximum(self.beside, 1))
        return out

    def best(self) -> Whole:
        """The places, the one that stands out the most first."""
        return np.asarray(np.lexsort((-self.count, -self.stands)), dtype=np.int64)


def shared(one: Array, other: Array, lattice: Lattice) -> Places:
    """How many corners of a piece fall on another's, at every move by whole voxels at which any does. Both are laid on the voxels, and only corners that are not in the middle of an edge are asked."""
    here, there = lattice.told(one), lattice.told(other)
    # Two corners can only fall on each other if they are at the same place in their own voxels.
    within = [np.minimum(np.mod(each - lattice.start, lattice.voxel), np.nextafter(lattice.voxel, 0.0)) for each in (here, there)]
    near = cKDTree(within[1], boxsize=lattice.voxel).query_ball_point(within[0], SAME)
    many = np.array([len(some) for some in near], dtype=np.int64)
    if not many.sum():
        return Places(np.zeros((0, 3), dtype=np.int64), *(np.zeros(0, dtype=np.int64) for _ in range(2)))
    whose, which = np.repeat(np.arange(len(here)), many), np.concatenate([np.asarray(some, dtype=np.int64) for some in near])
    apart = np.rint((there[which] - here[whose]) / lattice.voxel).astype(np.int64)
    # Each move as one number, with room round it for the places next to it.
    low = apart.min(axis=0) - 1
    wide = apart.max(axis=0) - low + 2
    number, count = np.unique(np.ravel_multi_index(tuple((apart - low).T), tuple(wide)), return_counts=True)
    moves = np.stack(np.unravel_index(number, tuple(wide)), axis=1)
    beside = np.zeros(len(moves), dtype=np.int64)
    for step in np.ndindex(3, 3, 3):
        by = np.array(step) - 1
        if by.any() and np.linalg.norm(by) < BESIDE:
            asked = np.ravel_multi_index(tuple((moves + by).T), tuple(wide))
            at = np.minimum(np.searchsorted(number, asked), len(number) - 1)
            beside = np.maximum(beside, np.where(number[at] == asked, count[at], 0))
    return Places(moves + low, count.astype(np.int64), beside)


@dataclass(frozen=True)
class Hinge:
    """The line a turn goes round, by its way and the place on it that is nearest to one asked after; how far the piece is slid along it, and how far that place is from the one asked."""

    way: Array
    at: Array
    slid: Array
    off: Array


def hinges(turn: Array, moves: Array, near: Array) -> Hinge:
    """The line that a turn with each of some moves goes round. A turn and a move are always a turn about a line and a slide along it."""
    values, ways = np.linalg.eig(turn)
    way = np.real(ways[:, int(np.argmin(np.abs(values - 1.0)))])
    way = way / np.linalg.norm(way)
    slid = moves @ way
    back = np.linalg.pinv(np.eye(3) - turn, rcond=1e-6)
    # What is slid along the line falls away here, as a turn moves nothing along its own line.
    at = near + (moves - (np.eye(3) - turn) @ near) @ back.T
    return Hinge(way, at, slid, np.linalg.norm(at - near, axis=1))
