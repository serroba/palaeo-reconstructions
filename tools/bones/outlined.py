"""Carry skin from a bone to one of which only an outline is known.

A published outline is the convex hull of a bone: the shape a tight cloth round
it would take. It is enough to say where a place on the skin belongs. The place
is told by how far along the bone it is, which way it lies from the middle of
the hull there, and how far outside the hull it is, which is its flesh. On the
other bone it is put as far along, the same way out, and as far outside, the
flesh being thicker by as much as the bone is.

Both bones must be given in the same pose, so that no turn has to be found.

A part that the first animal does not have is made of the hull itself, grown by
an even thickness of flesh.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

from bones.mend import Whole
from bones.simm import Array

# At how many places along a bone its hull is told, in how many ways round each, and how much of each end is taken to be as what is next to it, as a hull closes to a point there.
ALONG, ROUND, END = 41, 72, 0.08
# How often the middle of a slice is found again from what was found before.
AGAIN = 3
# In how many ways a hull is grown.
WAYS = 200


@dataclass(frozen=True)
class Room:
    """A bone's hull along one axis: the two axes across it, which way along it runs, where it begins and how long it is, the middle of every slice, and how far the hull is from there each way round."""

    axis: int
    across: tuple[int, int]
    sign: float
    low: float
    long: float
    end: float
    middle: Array
    reach: Array

    @property
    def wide(self) -> float:
        """How far the hull is from its middle line, all told."""
        return float(np.sqrt((self.reach**2).mean()))

    def along(self, points: Array) -> Array:
        """How far along the bone places are, from nought to one."""
        out: Array = (self.sign * points[:, self.axis] - self.low) / self.long
        return out

    def read(self, at: Array, way: Array) -> tuple[Array, Array]:
        """The middle so far along, and how far the hull is from it in some ways round, in radians."""
        x = (np.clip(at, self.end, 1.0 - self.end) - self.end) / (1.0 - 2.0 * self.end) * (len(self.middle) - 1)
        i = np.clip(x.astype(int), 0, len(self.middle) - 2)
        y = (way % (2.0 * np.pi)) / (2.0 * np.pi) * self.reach.shape[1]
        j = np.floor(y).astype(int) % self.reach.shape[1]
        k = (j + 1) % self.reach.shape[1]
        f, g = x - i, y - np.floor(y)
        reach = (1.0 - f) * ((1.0 - g) * self.reach[i, j] + g * self.reach[i, k]) + f * ((1.0 - g) * self.reach[i + 1, j] + g * self.reach[i + 1, k])
        return (1.0 - f)[:, None] * self.middle[i] + f[:, None] * self.middle[i + 1], reach

    def placed(self, at: Array, across: Array) -> Array:
        """Places told by how far along they are and where across."""
        out = np.empty((len(at), 3))
        out[:, self.axis] = self.sign * (self.low + at * self.long)
        out[:, self.across] = across
        return out

    def ring(self, at: float, many: int = 36) -> Array:
        """Places round the hull at one slice."""
        way = 2.0 * np.pi * np.arange(many) / many
        middle, reach = self.read(np.full(many, at), way)
        return self.placed(np.full(many, at), middle + reach[:, None] * np.column_stack([np.cos(way), np.sin(way)]))


def roomed(points: Array, axis: int, across: tuple[int, int], sign: float = 1.0, end: float = END) -> Room:
    """The hull of a bone that lies along an axis."""
    hull = ConvexHull(points)
    walls, off = hull.equations[:, :3], hull.equations[:, 3]
    along = sign * points[hull.vertices, axis]
    low, long = float(along.min()), float(np.ptp(along))
    way = 2.0 * np.pi * np.arange(ROUND) / ROUND
    out = np.zeros((ROUND, 3))
    out[:, across] = np.column_stack([np.cos(way), np.sin(way)])
    towards = out @ walls.T
    edges = np.concatenate([hull.simplices[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
    one, other = points[edges[:, 0]], points[edges[:, 1]]

    def reach(middle: Array) -> Array:
        room = -(walls @ middle + off)
        far = np.full(towards.shape, np.inf)
        np.divide(room[None], towards, out=far, where=towards > 1e-12)
        found: Array = far.min(axis=1)
        return found

    middles, reaches = [], []
    for at in np.linspace(end, 1.0 - end, ALONG):
        here = sign * (low + at * long)
        a, b = one[:, axis] - here, other[:, axis] - here
        cut = a * b < 0.0
        share = (a[cut] / (a[cut] - b[cut]))[:, None]
        middle = (one[cut] + share * (other[cut] - one[cut])).mean(axis=0)
        # The mean of where its edges are cut is inside the slice. The middle of the slice itself is found from there.
        for _ in range(AGAIN):
            ring = reach(middle)[:, None] * out[:, across]
            after = np.roll(ring, -1, axis=0)
            twice = ring[:, 0] * after[:, 1] - ring[:, 1] * after[:, 0]
            middle[list(across)] += ((ring + after) * twice[:, None]).sum(axis=0) / (3.0 * twice.sum())
        middles.append(middle[list(across)])
        reaches.append(reach(middle))
    return Room(axis, across, sign, low, long, end, np.array(middles), np.array(reaches))


def carried(points: Array, one: Room, other: Room, thick: float | None = None) -> Array:
    """Places about one bone put about another. Flesh is made `thick` times as thick, or as many times as the bone is."""
    thick = other.wide / one.wide if thick is None else thick
    at = one.along(points)
    off = points[:, one.across] - one.read(at, np.zeros(len(points)))[0]
    far, way = np.hypot(off[:, 0], off[:, 1]), np.arctan2(off[:, 1], off[:, 0])
    before = one.read(at, way)[1]
    middle, after = other.read(at, way)
    new = np.where(far < before, far * after / before, after + thick * (far - before))
    return other.placed(at, middle + new[:, None] * np.column_stack([np.cos(way), np.sin(way)]))


def widened(points: Array, room: Room, times: float) -> Array:
    """A bone's own places moved out from its middle line until every slice has so many times the room."""
    at = room.along(points)
    # Out to its very ends, where the slices next to them are taken.
    middle = room.read(at, np.zeros(len(points)))[0]
    return room.placed(at, middle + np.sqrt(times) * (points[:, room.across] - middle))


def _ways() -> Array:
    n = np.arange(WAYS) + 0.5
    down, round_ = np.arccos(1.0 - 2.0 * n / WAYS), np.pi * (1.0 + np.sqrt(5.0)) * n
    return np.column_stack([np.cos(round_) * np.sin(down), np.sin(round_) * np.sin(down), np.cos(down)])


def grown(points: Array, by: float) -> tuple[Array, Whole]:
    """The hull of some places moved out by so much all round, as corners and triangles that face outwards."""
    points = points[ConvexHull(points).vertices]
    if by > 0.0:
        points = (points[:, None] + by * _ways()[None]).reshape(-1, 3)
    hull = ConvexHull(points)
    used, faces = np.unique(hull.simplices, return_inverse=True)
    out, faces = points[used], faces.reshape(hull.simplices.shape).astype(np.int64)
    facing = np.cross(out[faces[:, 1]] - out[faces[:, 0]], out[faces[:, 2]] - out[faces[:, 0]])
    turned = np.einsum("ij,ij->i", facing, hull.equations[:, :3]) < 0.0
    faces[turned] = faces[turned][:, ::-1]
    return out, faces
