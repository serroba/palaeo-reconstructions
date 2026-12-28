"""Whether the bones of one leg clear the bones of the other in a pose, and by how much.

A pose in which one bone passes through another is not a pose the bones
could take. The published way to sort poses of a joint is to ask a
modelling program for the solid that two bone surfaces share and to throw
the pose out if there is one (Manafzadeh & Padian 2018; Demuth, Rayfield &
Hutchinson 2020, who did it for a hip). Three things are measured here
between a bone of the right leg and a bone of the left, as a pose has
them.

Through. Two closed surfaces share a solid where their triangles cross,
or where one lies wholly inside the other, which no bone here could hold
another doing. So the triangles of one that cross a triangle of the other
are found and counted, by the search and the test `crossing_maths.py`
already has: the boxes round the triangles are swept for the pairs that
touch, and each such pair is read by Möller's (1997) interval test, which
gives the length of the line the two share. A pose with any crossing pair
is one the bones could not take. The lengths summed are how long the line
is along which the two surfaces cut each other.

Two triangles that share less than a floor only graze, and are told apart
and not counted as crossing. Where one surface is the mirror image of the
other, as the model's two legs are, triangles of the two meet at a point
on the plane between them, and the length the test gives for such a pair
is what rounding leaves, some 1e-17 m. Counted, they would make the
number of pairs hang on the machine that counts. The floor is a
micrometre, the least above nothing of the floors the crossing depth
study counted with.

Apart. The least distance from a corner of one bone to a corner of the
other. The surfaces are never farther apart than that, and may be nearer
by about the length of a triangle's side.

Beside. The two bones are looked at from the side, on squares of a set
size, by points laid over every triangle no farther apart than half a
square's side. Where both fall in the same square, the right bone's least sideways
place there less the left bone's greatest is how far apart they are
sideways: more than nothing if the right bone is wholly to the right of
the left one there, less than nothing if they overlap. The least of that
over the squares they share is the pair's sideways gap. A gap of nothing
or more means that every line across the animal meets the left bone
before the right one, so the two cannot touch. A gap below nothing is how
far, at the least, one leg's bones would have to be moved to its own side,
as they are, to pass wholly outside the other's. That is a measure of an
overlap and not a pose: a leg is not moved sideways as it is.

Only the arithmetic is here. Which bones, which poses and what is summed
over a walk belong to the tool that uses this.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import crossing_maths
import numpy as np
from numpy.typing import NDArray

from .simm import Array, moved

if TYPE_CHECKING:
    # Only the tree's name is needed here, so the picture tool can count crossings in Blender, which has no scipy.
    from scipy.spatial import cKDTree

# The side of a square of the side view, in metres.
CELL = 0.02
# How far apart, at the most, the points are that a surface is seen by from the side, as a share of a square's side.
FINE = 0.5
# Which way is sideways.
SIDE = 2
# How long a line two triangles must share, in metres, to be counted as crossing. Two that share less only graze.
FLOOR = 1e-6
# How many squares there may be either way from the middle before two squares would be given one number.
SPAN = 1 << 20


@dataclass(frozen=True)
class Shape:
    """The bones that move as one, as one surface: its corners, its triangles, and points all over it for the side view."""

    corners: Array
    faces: NDArray[np.int64]
    fine: Array

    def at(self, world: Array) -> Shape:
        """The same surface where a matrix puts it."""
        return Shape(moved(self.corners, world), self.faces, moved(self.fine, world))


@dataclass(frozen=True)
class Seen:
    """A surface from the side: the squares its points fall in, and its least and greatest sideways place in each."""

    squares: NDArray[np.int64]
    least: Array
    most: Array


@dataclass(frozen=True)
class Met:
    """A bone of the right leg and a bone of the left in one pose."""

    apart: float
    crossing: int
    cut: float
    beside: float | None
    grazing: int = 0
    longest: float = 0.0


def finer(corners: Array, faces: NDArray[np.int64], within: float = FINE * CELL) -> Array:
    """Points all over a surface, no farther apart than a set length.

    Each side of a triangle is cut into as many equal steps as leave none
    longer than that length, and the triangle is given the points of the
    grid those steps make, its corners among them. A point that two
    triangles share is given once for each.
    """
    if within <= 0.0:
        raise ValueError("points are some length apart")
    triangles = np.asarray(corners, dtype=np.float64)[np.asarray(faces).astype(np.int64)]
    sides = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2).max(axis=1)
    steps = np.maximum(1, np.ceil(sides / within)).astype(np.int64)
    out = [np.empty((0, 3))]
    for count in np.unique(steps):
        first, second = np.meshgrid(np.arange(count + 1), np.arange(count + 1), indexing="ij")
        inside = first + second <= count
        shares = np.stack([first[inside], second[inside], count - first[inside] - second[inside]], axis=1) / count
        out.append(np.einsum("ps,tsd->tpd", shares, triangles[steps == count]).reshape(-1, 3))
    every: Array = np.vstack(out)
    return every


def volume(corners: Array, faces: NDArray[np.int64]) -> float:
    """What a closed surface holds: more than nothing if its triangles face out, less if they face in."""
    a, b, c = (corners[np.asarray(faces).astype(np.int64)[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def joined(meshes: Sequence[tuple[Array, NDArray[np.int64]]]) -> Shape:
    """Several bones as one surface."""
    if not meshes:
        raise ValueError("a surface is made of one bone or more")
    corners, faces, count = [], [], 0
    for points, triangles in meshes:
        points = np.asarray(points, dtype=np.float64)
        triangles = np.asarray(triangles).astype(np.int64)
        if points.ndim != 2 or points.shape[1] != 3 or triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError("a bone is corners in space and triangles of three corners")
        corners.append(points)
        faces.append(triangles + count)
        count += len(points)
    whole, every = np.vstack(corners), np.vstack(faces)
    return Shape(whole, every, finer(whole, every))


def mirrored(shape: Shape, side: int = SIDE) -> Shape:
    """A surface's mirror image across the plane where sideways is nothing, its triangles turned so that they face the way they did."""
    flip = np.ones(3)
    flip[side] = -1.0
    return Shape(shape.corners * flip, shape.faces[:, ::-1].copy(), shape.fine * flip)


def longest(shape: Shape) -> float:
    """The longest side of any triangle of a surface."""
    triangles = shape.corners[shape.faces]
    sides = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    return float(sides.max())


def seen(points: Array, cell: float = CELL, side: int = SIDE) -> Seen:
    """Points from the side: the squares they fall in, and in each the least and the greatest sideways place."""
    if cell <= 0.0:
        raise ValueError("a square of the side view has a size")
    flat = [k for k in range(3) if k != side]
    squares = np.floor(points[:, flat] / cell).astype(np.int64)
    if len(squares) and int(np.abs(squares).max()) >= SPAN // 2:
        raise ValueError("the points lie too far from the middle for squares of this size")
    numbers = (squares[:, 0] + SPAN // 2) * SPAN + (squares[:, 1] + SPAN // 2)
    order = np.argsort(numbers, kind="stable")
    numbers, across = numbers[order], points[order, side]
    found, first = np.unique(numbers, return_index=True)
    if not len(found):
        return Seen(found, np.empty(0), np.empty(0))
    return Seen(found, np.minimum.reduceat(across, first), np.maximum.reduceat(across, first))


def beside(right: Seen, left: Seen) -> float | None:
    """The sideways gap between a right bone and a left one where both are seen in the same square, and None where they share none."""
    _, mine, theirs = np.intersect1d(right.squares, left.squares, assume_unique=True, return_indices=True)
    if not len(mine):
        return None
    return float((right.least[mine] - left.most[theirs]).min())


def touching(one: Shape, other: Shape) -> tuple[Array, Array]:
    """The pairs of triangles, one of each surface, that share any length above nothing: how long each pair's line is, and the first surface's triangle of each pair."""
    mine, theirs = one.corners[one.faces], other.corners[other.faces]
    none = (np.empty(0), np.empty((0, 3, 3)))
    # A triangle can only cross the other surface if its box touches the box round all of that surface.
    mine = mine[np.all((mine.max(axis=1) >= theirs.min(axis=(0, 1))) & (mine.min(axis=1) <= theirs.max(axis=(0, 1))), axis=1)] if len(theirs) else mine[:0]
    theirs = theirs[np.all((theirs.max(axis=1) >= mine.min(axis=(0, 1))) & (theirs.min(axis=1) <= mine.max(axis=(0, 1))), axis=1)] if len(mine) else theirs[:0]
    if not len(mine) or not len(theirs):
        return none
    both = np.concatenate([mine, theirs])
    touching = crossing_maths.boxes_touching(both.min(axis=1), both.max(axis=1))
    across = touching[(touching[:, 0] < len(mine)) & (touching[:, 1] >= len(mine))]
    if not len(across):
        return none
    length, _ = crossing_maths.shared(both[across[:, 0]], both[across[:, 1]])
    found: Array = length[length > 0]
    where: Array = both[across[length > 0, 0]]
    return found, where


def cuts(one: Shape, other: Shape, floor: float = FLOOR) -> tuple[Array, Array]:
    """The pairs of triangles, one of each surface, that share a line longer than a floor: how long each pair's line is, and the first surface's triangle of each pair."""
    if floor < 0.0:
        raise ValueError("a floor is a length, and cannot be less than nothing")
    length, where = touching(one, other)
    kept = length > floor
    found: Array = length[kept]
    there: Array = where[kept]
    return found, there


def crossed(one: Shape, other: Shape, floor: float = FLOOR) -> tuple[int, float]:
    """How many pairs of triangles, one of each surface, share a line longer than a floor, and how long those lines are together."""
    length, _ = cuts(one, other, floor)
    return len(length), float(length.sum())


def marked(film: Mapping[str, Any], walks: Sequence[str]) -> str:
    """One mark for all the poses of some walks, which is another if any of them is."""
    mark = hashlib.sha256()
    for walk in walks:
        mark.update(np.ascontiguousarray(film[f"{walk}.world"], dtype=np.float64).tobytes())
    return mark.hexdigest()


def met(right: Shape, left: Shape, right_seen: Seen, left_seen: Seen, right_tree: cKDTree) -> Met:
    """A right bone and a left bone as a pose has them.

    How far apart, how many of their triangles cross and along how long a
    line, the sideways gap, how many of their triangles only graze, and
    the longest line any two of their triangles share, which says whether
    the two would be counted as crossing with a floor of another size.
    """
    far, _ = right_tree.query(left.corners)
    length, _ = touching(right, left)
    kept = length > FLOOR
    return Met(float(far.min()), int(kept.sum()), float(length[kept].sum()), beside(right_seen, left_seen), int((~kept).sum()), float(length.max(initial=0.0)))
