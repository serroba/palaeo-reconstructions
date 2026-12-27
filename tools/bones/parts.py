"""Split one scanned mesh into the separate bones it holds, and put a tail's bones in order.

A scan of an articulated skeleton often comes as one file in which each
bone is a surface of its own, touching no other. Welding equal corners and
following shared edges gives the bones back: each connected surface is one
part. Nothing in such a file says which bone a part is, so a tail is sorted
by where its parts lie: the largest part is taken as the hip, the parts
strung out behind it fall into an upper row, the vertebrae, and a lower
row, the chevrons under them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

Array = NDArray[np.float64]

RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])
# Corners nearer than this, in the file's own units, are taken as one.
WELD = 4
# Fewest parts of a row before a curve is put through it.
ENOUGH = 4


@dataclass(frozen=True)
class Part:
    """One connected surface: its corners and its triangles."""

    points: Array
    faces: NDArray[np.int64]

    @property
    def centre(self) -> Array:
        """The middle of the box round the part."""
        middle: Array = (self.points.min(axis=0) + self.points.max(axis=0)) / 2
        return middle

    @property
    def size(self) -> Array:
        """The sides of the box round the part."""
        sides: Array = self.points.max(axis=0) - self.points.min(axis=0)
        return sides


def read_stl(data: bytes) -> Array:
    """The triangles of a binary STL file, as corners: one row of three points each."""
    if len(data) < 84:
        raise ValueError("too short to be a binary STL file")
    count = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + 50 * count:
        raise ValueError(f"not a binary STL file: {count} triangles would take {84 + 50 * count} bytes, not {len(data)}")
    records = np.frombuffer(data, dtype=RECORD, count=count, offset=84)
    corners: Array = records["corners"].astype(np.float64)
    return corners


def split(triangles: Array, decimals: int = WELD) -> list[Part]:
    """The connected surfaces of a triangle soup, largest first."""
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
        raise ValueError("triangles are rows of three points")
    corners, where = np.unique(triangles.reshape(-1, 3).round(decimals), axis=0, return_inverse=True)
    faces = where.reshape(-1, 3)
    ends = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    linked = coo_matrix((np.ones(len(ends), dtype=np.int8), (ends[:, 0], ends[:, 1])), shape=(len(corners), len(corners)))
    count, label = connected_components(linked, directed=False)
    parts: list[Part] = []
    for one in range(count):
        mine = np.flatnonzero(label == one)
        renumbered = np.full(len(corners), -1, dtype=np.int64)
        renumbered[mine] = np.arange(len(mine))
        parts.append(Part(corners[mine], renumbered[faces[label[faces[:, 0]] == one]]))
    return sorted(parts, key=lambda part: -len(part.points))


def closed(part: Part) -> bool:
    """Whether every edge of a part is shared by exactly two of its triangles."""
    faces = part.faces
    ends = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(ends, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def long_axis(parts: Sequence[Part]) -> int:
    """The axis the parts are strung out along."""
    centres = np.array([part.centre for part in parts])
    return int(np.argmax(np.ptp(centres, axis=0)))


def rows(place: Array, height: Array, first: int = 8) -> NDArray[np.bool_]:
    """Sort parts strung along a line into an upper row and a lower one. True is upper.

    Near the hip the two rows are far apart, so the first few parts are
    split at the widest gap in their heights. After that each part goes to
    the row whose last two members point nearer to it, which follows two
    rows that bend and draw together towards the tip.
    """
    if len(place) != len(height):
        raise ValueError("a place and a height for every part")
    if len(place) < first or first < 2 * ENOUGH:
        raise ValueError("too few parts to tell two rows apart")
    order = np.argsort(place)
    start = order[:first]
    sorted_ = np.sort(height[start])
    gap = int(np.argmax(np.diff(sorted_)))
    if not ENOUGH <= gap + 1 <= first - ENOUGH:
        raise ValueError("the first parts do not fall into two rows")
    line = (sorted_[gap] + sorted_[gap + 1]) / 2
    upper = np.zeros(len(place), dtype=np.bool_)
    upper[start] = height[start] > line
    members: dict[bool, list[int]] = {True: [int(k) for k in start if upper[k]], False: [int(k) for k in start if not upper[k]]}

    def pointed(row: list[int], at: float) -> float:
        one, two = row[-2], row[-1]
        return float(height[two] + (height[two] - height[one]) * (at - place[two]) / (place[two] - place[one]))

    for k in (int(k) for k in order[first:]):
        above = abs(float(height[k]) - pointed(members[True], float(place[k])))
        below = abs(float(height[k]) - pointed(members[False], float(place[k])))
        upper[k] = above < below
        members[bool(upper[k])].append(k)
    return upper


@dataclass(frozen=True)
class Tail:
    """A hip and the bones behind it, each row in order from the hip to the tip."""

    hip: Part
    vertebrae: tuple[Part, ...]
    chevrons: tuple[Part, ...]
    along: int
    up: int
    back: float


def tail(parts: Sequence[Part], up: int) -> Tail:
    """The largest part as the hip, and the rest as vertebrae above and chevrons below, hip to tip."""
    if len(parts) < 2 * ENOUGH + 1:
        raise ValueError("too few parts to be a hip and a tail")
    hip, *rest = sorted(parts, key=lambda part: -len(part.points))
    along = long_axis(parts)
    if along == up:
        raise ValueError("the parts are strung out along the axis given as up")
    place = np.array([part.centre[along] for part in rest])
    # Which way the tip lies from the hip along the axis.
    back = 1.0 if float(np.median(place)) > float(hip.centre[along]) else -1.0
    upper = rows(back * place, np.array([part.centre[up] for part in rest]))
    order = np.argsort(back * place)
    vertebrae = tuple(rest[k] for k in order if upper[k])
    chevrons = tuple(rest[k] for k in order if not upper[k])
    return Tail(hip, vertebrae, chevrons, along, up, back)


def strung(parts: Sequence[Part]) -> float:
    """The length of the line through the centres of parts in order."""
    centres = np.array([part.centre for part in parts])
    return float(np.linalg.norm(np.diff(centres, axis=0), axis=1).sum())
