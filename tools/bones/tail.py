"""Find the two ends of each centrum on a tail's scanned vertebrae, and the joints between them.

A scanned vertebra is one closed surface with nothing in it that says
which part is the centrum. Its two ends are found by what they are: the
largest patch of the bone's surface that faces along the tail, towards the
hip or towards the tip. Processes that reach past an end face the same way
but are smaller, and the sides of the bone face elsewhere.

A joint is put at the midpoint of the space between two centra: midway
between the middles of the two ends that face each other. That is where
bone-only studies put the centre a vertebra turns about when its ends are
flat or hollow (Jones et al. 2021, 2024; Díez Díaz et al. 2025, who follow
van Bijlert et al. 2021 in it), with one axis along the centra, one up and
one across. Those studies first set each pair of vertebrae with their
centra parallel. Here no bone is moved. The joint is where the scan's own
articulation puts that midpoint, and how far the two ends are from
parallel and from in line is given with it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .chain import unit
from .parts import Part

Array = NDArray[np.float64]

# A triangle faces a way when its normal lies within this many degrees of it. An end that is hollow faces less
# squarely than a flat one, so the angle is wide: with a narrow one a hollow end comes apart into pieces, and
# with a wider one the patch runs on to the processes beside it.
FACING = 45.0


@dataclass(frozen=True)
class End:
    """One end of a centrum: a patch of a bone's surface, all of it facing one way along the tail."""

    # The middle of the patch, each triangle counted by its area.
    centre: Array
    # The way the patch faces, out of the bone, each triangle counted by its area.
    normal: Array
    # The radius of the disc that covers as much as the patch does seen along its normal.
    radius: float
    # How much of all the bone's surface facing that way lies in the patch.
    share: float
    # How far the patch's corners lie apart along its normal: nothing for a flat end.
    relief: float
    # Which of the bone's triangles make up the patch.
    faces: NDArray[np.int64]


def facing(part: Part, way: Array, within: float = FACING) -> End:
    """The largest patch of a part's surface that faces a way, its triangles joined through shared corners."""
    way = unit(np.asarray(way, dtype=np.float64))
    corners = part.points[part.faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    flat = area > 0
    normal = np.zeros_like(cross)
    normal[flat] = cross[flat] / (2 * area[flat, None])
    keep = np.flatnonzero(flat & (normal @ way > np.cos(np.radians(within))))
    if len(keep) == 0:
        raise ValueError("no part of the surface faces that way")
    touching = coo_matrix(
        (np.ones(3 * len(keep), dtype=np.int32), (np.repeat(np.arange(len(keep)), 3), part.faces[keep].reshape(-1))),
        shape=(len(keep), len(part.points)),
    ).tocsr()
    count, label = connected_components(touching @ touching.T, directed=False)
    areas = np.bincount(label, weights=area[keep], minlength=count)
    mine = keep[label == int(np.argmax(areas))]
    weight = area[mine]
    centre: Array = (corners[mine].mean(axis=1) * weight[:, None]).sum(axis=0) / weight.sum()
    out = unit((normal[mine] * weight[:, None]).sum(axis=0))
    seen = float((weight * (normal[mine] @ out)).sum())
    along = part.points[np.unique(part.faces[mine])] @ out
    return End(centre, out, float(np.sqrt(seen / np.pi)), float(weight.sum() / areas.sum()), float(along.max() - along.min()), mine)


def nearest(part: Part, end: End, other: Part, other_end: End) -> float:
    """The least distance between a corner of one bone's end and a corner of another's."""
    mine = part.points[np.unique(part.faces[end.faces])]
    theirs = other.points[np.unique(other.faces[other_end.faces])]
    return float(cKDTree(mine).query(theirs)[0].min())


def ends(vertebrae: Sequence[Part], within: float = FACING) -> list[tuple[End, End]]:
    """The front and the back end of each vertebra's centrum, hip to tip.

    Each is found twice. First with the tail's direction taken from the
    bones on either side, then with it taken from the bone's own two ends
    as first found, so that a bone's ends do not hang on where its
    neighbours' processes happen to reach.
    """
    if len(vertebrae) < 2:
        raise ValueError("a tail is two vertebrae or more")
    middles = np.array([one.centre for one in vertebrae])
    found: list[tuple[End, End]] = []
    for k, one in enumerate(vertebrae):
        way = unit(middles[min(k + 1, len(middles) - 1)] - middles[max(k - 1, 0)])
        front, back = facing(one, -way, within), facing(one, way, within)
        if float((back.centre - front.centre) @ way) <= 0:
            raise ValueError(f"vertebra {k + 1}: the end facing the hip is not in front of the end facing the tip")
        way = unit(back.centre - front.centre)
        found.append((facing(one, -way, within), facing(one, way, within)))
    return found
