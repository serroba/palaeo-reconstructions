"""Hang a rigged animal's skin on another skeleton's bones, with the shares its rig already gives it.

A rigged skin follows its rig's bones by linear blend skinning: each point
goes where each bone would carry it, and the answers are mixed by the
share each bone holds of that point. Nothing in that asks that the bones
be the rig's own. If each bone of the rig is laid once on the bone of
another skeleton that answers it, and from then on goes where that one
goes, the skin follows the other skeleton. Keeping the old shares and
giving the skin new joints is how Keller and others (2023) put a
measured skeleton inside a body whose shares an earlier rig had set.

**Laying a bone.** A bone of the rig is a line from its joint to the next
one. It is laid on the line between the same two joints of the other
skeleton, joint on joint, stretched along itself until the lengths agree
and left as thick as it was. What is still open, the roll about its own
line, is closed by a direction that both have: the axis the limb folds
about.

**Between two bones.** Where a joint folds, a rig may hold the skin with a
helper that takes half of the fold. Here a helper takes the turn midway
between the turns of the two bones it lies between, and its own joint
stays on the bone behind it.

**Inside or outside.** A point is inside a closed skin if a line from it
to far away goes out through the skin once more than it comes in. That is
the skin's winding number about the point, and for a closed skin it is a
whole number whichever way the line goes. Here every line goes the same
way, which lets each triangle be asked only about the points it can cover.

The module knows of no animal and reads no file. It needs NumPy alone, so
Blender can use it too.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .simm import Array, moved
from .straight import part

Faces = NDArray[np.int64]
# How near two points of a skin must lie, in metres, to be one point that was split.
SPLIT = 1e-6
# The side of a square of the grid that triangles and points are sorted into, in metres.
CELL = 0.03
# A direction shorter than this, once what lies along the bone is taken out of it, says nothing of the bone's roll.
LEAST = 1e-6


@dataclass(frozen=True)
class Line:
    """A bone as the joint it turns about, the joint at its other end, and the way its limb's folding axis points."""

    start: Array
    end: Array
    across: Array

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.asarray(self.end) - np.asarray(self.start)))


def axes(line: Line) -> Array:
    """A bone's own three directions as columns: along it, across it nearest to the folding axis, and square to both."""
    if not line.length > 0:
        raise ValueError("a bone has some length")
    along = (np.asarray(line.end, dtype=np.float64) - line.start) / line.length
    across = np.asarray(line.across, dtype=np.float64) - along * float(along @ line.across)
    size = float(np.linalg.norm(across))
    if size < LEAST:
        raise ValueError("an axis that lies along the bone says nothing of its roll")
    across = across / size
    out: Array = np.column_stack([along, across, np.cross(along, across)])
    return out


def folding(first: Array, middle: Array, last: Array) -> Array:
    """The axis three joints in a row fold about, turned to point to the animal's right, which is up its third axis."""
    axis = np.cross(np.asarray(last) - middle, np.asarray(middle) - first)
    size = float(np.linalg.norm(axis))
    if size < LEAST or axis[2] == 0:
        raise ValueError("three joints in one line, or that fold about an axis with no side to it, have no folding axis")
    out: Array = axis / size * np.sign(axis[2])
    return out


def laid(own: Line, onto: Line) -> Array:
    """The matrix that lays one bone on another: joint on joint, stretched along itself to the other's length, and no thicker."""
    mine, theirs = axes(own), axes(onto)
    out = np.eye(4)
    out[:3, :3] = theirs @ np.diag([onto.length / own.length, 1.0, 1.0]) @ mine.T
    out[:3, 3] = onto.start - out[:3, :3] @ own.start
    return out


def shifted(by: Array) -> Array:
    out = np.eye(4)
    out[:3, 3] = by
    return out


def turn_in(matrix: Array) -> Array:
    """The turn nearest to what a matrix does, with its stretch taken out."""
    left, _, right = np.linalg.svd(np.asarray(matrix, dtype=np.float64)[:3, :3])
    out: Array = left @ np.diag([1.0, 1.0, np.sign(np.linalg.det(left @ right))]) @ right
    return out


def between(before: Array, behind: Array, joint: Array) -> Array:
    """The matrix of a helper at a joint: half way from the turn of the bone before to that of the bone behind, its joint carried by the bone behind."""
    first, second = turn_in(before), turn_in(behind)
    out = np.eye(4)
    out[:3, :3] = first @ part(first.T @ second, 0.5)
    out[:3, 3] = moved(np.asarray(joint, dtype=np.float64)[None], behind)[0] - out[:3, :3] @ joint
    return out


def gathered(shares: Array, bones: Sequence[str], holds: Mapping[str, str], carriers: Sequence[str]) -> Array:
    """The shares of a rig's bones added up for the carriers they go with."""
    if set(bones) != set(holds):
        raise ValueError("every bone of the rig goes with one carrier")
    out = np.zeros((len(shares), len(carriers)))
    for k, name in enumerate(bones):
        out[:, list(carriers).index(holds[name])] += shares[:, k]
    return out


def skinned(points: Array, shares: Array, matrices: Array) -> Array:
    """Where the skin goes: every point carried by each matrix, mixed by its shares."""
    out = shares @ matrices[:, :3, 3]
    for k, matrix in enumerate(matrices):
        mine = np.flatnonzero(shares[:, k])
        out[mine] += shares[mine, k : k + 1] * (points[mine] @ matrix[:3, :3].T)
    return out


def welded(points: Array, faces: Faces, within: float = SPLIT) -> tuple[NDArray[np.int64], Faces]:
    """Points that lie in one place taken as one: the first point of each place, and the triangles by place, without those that come to nothing."""
    _, first, place = np.unique(np.round(np.asarray(points) / within).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    by = place.reshape(-1)[np.asarray(faces).astype(np.int64)]
    whole = (by[:, 0] != by[:, 1]) & (by[:, 1] != by[:, 2]) & (by[:, 2] != by[:, 0])
    return first.astype(np.int64), by[whole].astype(np.int64)


def unmatched(faces: Faces) -> int:
    """How many sides of triangles are not met by another triangle's side that runs the other way: none, for a closed surface that faces one way."""
    if not len(faces):
        return 0
    span = int(faces.max()) + 1
    there = np.concatenate([faces[:, k] * span + faces[:, (k + 1) % 3] for k in range(3)])
    back = np.concatenate([faces[:, (k + 1) % 3] * span + faces[:, k] for k in range(3)])
    # A side is counted once for each triangle that runs along it and taken off once for each that runs back.
    _, which = np.unique(np.concatenate([there, back]), return_inverse=True)
    left = np.bincount(which.reshape(-1), weights=np.repeat([1.0, -1.0], len(there)))
    return int(left[left > 0].sum())


def lids(faces: Faces, count: int) -> tuple[Faces, list[NDArray[np.int64]]]:
    """What closes an open piece of a surface: over each hole a fan of triangles from its rim to a point of its own.

    `count` is how many points the surface has, and the holes' own points are
    numbered from there on. Each hole's rim is given back, for its own point to
    be put in the middle of. Two holes that share a corner are taken as one.
    """
    faces = np.asarray(faces).astype(np.int64)
    there = np.concatenate([faces[:, [k, (k + 1) % 3]] for k in range(3)])
    keys, which = np.unique(np.concatenate([there @ [count, 1], there @ [1, count]]), return_inverse=True)
    left = np.bincount(which.reshape(-1), weights=np.repeat([1.0, -1.0], len(there))).astype(np.int64)
    rim = np.repeat(keys[left > 0], left[left > 0])
    first, second = rim // count, rim % count
    if not len(rim):
        return np.empty((0, 3), dtype=np.int64), []
    used, by = np.unique(np.concatenate([first, second]), return_inverse=True)
    one, other = by.reshape(2, -1)
    # Every corner takes the least number of those before it on the rim, until none changes: one number for each hole, as a rim runs all the way round.
    least = np.arange(len(used))
    while True:
        lower = least.copy()
        np.minimum.at(lower, other, least[one])
        if np.array_equal(lower, least):
            break
        least = lower
    holes, hole = np.unique(least, return_inverse=True)
    fans = np.column_stack([second, first, count + hole[one]]).astype(np.int64)
    return fans, [used[hole == k].astype(np.int64) for k in range(len(holes))]


def around(points: Array, corners: Array, faces: Faces, cell: float = CELL) -> NDArray[np.int64]:
    """How many times a closed surface that faces outwards goes round each point: once for a point inside it and not at all for one outside.

    It counts the triangles above each point, those that face up less those
    that face down. A line that runs along a wall or through a side two
    triangles share is given to one of them only, by which side of the line
    each corner is counted to lie on, so none is counted twice or missed. A
    point on the surface itself may be found on either side of it.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    out = np.zeros(len(points), dtype=np.int64)
    if not len(points):
        return out
    triangles = np.asarray(corners, dtype=np.float64)[np.asarray(faces).astype(np.int64)]
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    least, most = triangles[:, :, :2].min(axis=1), triangles[:, :, :2].max(axis=1)
    near = np.all((most >= low) & (least <= high), axis=1) & (triangles[:, :, 2].max(axis=1) >= points[:, 2].min())
    triangles, least, most = triangles[near], least[near], most[near]
    if not len(triangles):
        return out
    # The squares each triangle's box covers, and the points in each square.
    first = np.floor((np.maximum(least, low) - low) / cell).astype(np.int64)
    last = np.floor((np.minimum(most, high) - low) / cell).astype(np.int64)
    wide = last - first + 1
    count = wide.prod(axis=1)
    which = np.repeat(np.arange(len(triangles)), count)
    step = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    rows = int(np.floor((high[1] - low[1]) / cell)) + 1
    squares = (first[which, 0] + step // wide[which, 1]) * rows + first[which, 1] + step % wide[which, 1]
    own = np.floor((points[:, :2] - low) / cell).astype(np.int64)
    held = own[:, 0] * rows + own[:, 1]
    order = np.argsort(held, kind="stable")
    begin, end = np.searchsorted(held[order], squares, "left"), np.searchsorted(held[order], squares, "right")
    many = end - begin
    pair = np.repeat(which, many)
    point = order[np.arange(int(many.sum())) - np.repeat(np.cumsum(many) - many, many) + np.repeat(begin, many)]
    a, b, c = (triangles[pair, k] for k in range(3))
    at = points[point]

    def winds(one: Array, other: Array) -> NDArray[np.int64]:
        """Which way a side goes past the point as seen from above, and nothing where the point's own level is not between its ends."""
        rises = (one[:, 1] <= at[:, 1]) & (other[:, 1] > at[:, 1])
        falls = (other[:, 1] <= at[:, 1]) & (one[:, 1] > at[:, 1])
        # Both ways round the side is measured from its lower end, so that its two triangles find the same answer.
        lower, upper = np.where(rises[:, None], one, other), np.where(rises[:, None], other, one)
        left = (upper[:, 0] - lower[:, 0]) * (at[:, 1] - lower[:, 1]) - (at[:, 0] - lower[:, 0]) * (upper[:, 1] - lower[:, 1]) > 0
        found: NDArray[np.int64] = np.where(left, rises.astype(np.int64) - falls.astype(np.int64), 0)
        return found

    covers = winds(a, b) + winds(b, c) + winds(c, a)
    over = covers != 0
    a, b, c, at, covers, point = a[over], b[over], c[over], at[over], covers[over], point[over]
    normal = np.cross(b - a, c - a)
    flat = normal[:, 2] == 0
    height = a[:, 2] - np.divide((normal[:, :2] * (at[:, :2] - a[:, :2])).sum(axis=1), normal[:, 2], out=np.zeros(len(a)), where=~flat)
    above = ~flat & (height > at[:, 2])
    np.add.at(out, point[above], covers[above])
    return out


def from_triangles(points: Array, triangles: Array) -> Array:
    """How far each point lies from the nearest of some triangles."""
    a, b, c = triangles[None, :, 0], triangles[None, :, 1], triangles[None, :, 2]
    at = np.asarray(points, dtype=np.float64)[:, None]
    normal = np.cross(b - a, c - a)
    size = np.einsum("ijk,ijk->ij", normal, normal)
    inside = np.broadcast_to(size > 0, (len(points), triangles.shape[0])).copy()
    least = np.full(inside.shape, np.inf)
    for one, other in ((a, b), (b, c), (c, a)):
        side = other - one
        long = np.einsum("ijk,ijk->ij", side, side)
        share = np.clip(np.einsum("ijk,ijk->ij", at - one, side) / np.where(long > 0, long, 1.0), 0.0, 1.0)
        left = at - one - share[..., None] * side
        least = np.minimum(least, np.einsum("ijk,ijk->ij", left, left))
        inside &= np.einsum("ijk,ijk->ij", np.cross(side, at - one), normal) >= 0
    square = np.einsum("ijk,ijk->ij", at - a, normal) ** 2 / np.where(size > 0, size, 1.0)
    out: Array = np.sqrt(np.where(inside, square, least).min(axis=1))
    return out


def off(points: Array, corners: Array, faces: Faces) -> Array:
    """How far each point lies from a surface."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(points):
        return np.zeros(0)
    # No point is farther from the surface than from its nearest corner, so only triangles whose box comes that near any point are asked.
    far = max(float(np.sqrt(((corners - point) ** 2).sum(axis=1).min())) for point in points)
    triangles = corners[faces]
    near = np.all((triangles.max(axis=1) >= points.min(axis=0) - far) & (triangles.min(axis=1) <= points.max(axis=0) + far), axis=1)
    return from_triangles(points, triangles[near])


def thinned(points: Array, cell: float) -> NDArray[np.int64]:
    """The places in a list of points of the first to fall in each cube of a grid, in the order they were listed."""
    if not cell > 0:
        raise ValueError("a cube has a size")
    _, first = np.unique(np.floor(np.asarray(points) / cell).astype(np.int64), axis=0, return_index=True)
    return np.sort(first).astype(np.int64)


def turned_about(joints: Sequence[Array], turns: Sequence[Array], root: Array) -> list[Array]:
    """The matrices of a chain of bones that make given turns about given joints, the first joint carried by the root.

    The turns are each bone's own from where the joints are listed, not from
    the bone before it.
    """
    if len(joints) != len(turns):
        raise ValueError("each bone of a chain turns about one joint")
    out: list[Array] = []
    before = np.asarray(root, dtype=np.float64)
    for joint, turn in zip(joints, turns, strict=True):
        here = np.eye(4)
        here[:3, :3] = np.asarray(turn)[:3, :3]
        here[:3, 3] = moved(np.asarray(joint, dtype=np.float64)[None], before)[0] - here[:3, :3] @ joint
        out.append(here)
        before = here
    return out
