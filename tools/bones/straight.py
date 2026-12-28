"""Set a chain of bones with the two ends at each joint parallel and in line, or a share of the way there.

Bone-only studies bend a joint from a neutral pose: the two centrum ends
that face each other parallel, and the zygapophyses centred and
overlapping as far as they go (Stevens 2013; Jones et al. 2021, 2024;
Díez Díaz et al. 2025). Their authors set it by hand, a pair of bones at
a time. This sets the first half of it by a rule, from where the ends of
each bone were found and which way each faces, so that what such a rule
does to a scanned tail can be seen and measured. The second half is not
set here. It can only be measured afterwards.

Each bone is moved as a whole and none is reshaped. Hip to tip, a bone is
first carried along with the bone in front of it, which leaves their
joint as the scan has it. The line from the middle of the end in front to
the middle of the bone's own end is then swung on to the way the end in
front faces, which keeps the gap between the two middles, and the bone is
turned about the middle of its own end by the least turn that sets that
end facing straight back at the other. A share of the way is that share
of each of the two angles.

Which way an end faces is measured twice, so that the two answers can be
set beside each other: from the patch's triangles, each counted by its
area, as the joints study measures it, and as the flat sheet that lies
closest to the patch's own outer edge. The first is decided by the
patch's edges alone, whatever lies between them: the triangles of any
surface, each counted by its area and the way it faces, come to what its
outer edge encloses less what the edges of its holes enclose. So an end
with steep parts left out of its patch as holes faces another way by the
first measure than by the second.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import chain
from .bend import about
from .chain import Face, Faced, unit
from .simm import Array

# Two directions nearer to opposite than this, in degrees, have no least turn between them: any axis square to them would do.
OPPOSITE = 1e-6
SHARES = {"half": 0.5, "whole": 1.0}


@dataclass(frozen=True)
class Placed:
    """Where a bone is put: its corners turned about nought and then shifted, from where the scan has them."""

    turn: Array
    shift: Array

    def put(self, points: Array) -> Array:
        out: Array = np.asarray(points, dtype=np.float64) @ self.turn.T + self.shift
        return out

    def carried(self, end: Faced) -> Face:
        """An end of the bone, moved with it."""
        return Face(self.put(end.centre), self.turn @ end.normal)


STILL = Placed(np.eye(3), np.zeros(3))


def face(points: Array, faces: NDArray[np.int64], patch: NDArray[np.int64]) -> Face:
    """The middle of a patch of a surface and the way it faces, each triangle counted by its area."""
    corners = np.asarray(points, dtype=np.float64)[np.asarray(faces)[patch]]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    if not float(area.sum()) > 0:
        raise ValueError("a patch has some area")
    centre: Array = (corners.mean(axis=1) * area[:, None]).sum(axis=0) / area.sum()
    return Face(centre, unit(cross.sum(axis=0)))


def loops(faces: NDArray[np.int64], patch: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """The edges of a patch that one of its triangles has and no other, as the corners of each closed run of them."""
    triangles = np.asarray(faces)[patch]
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    single, counts = np.unique(edges, axis=0, return_counts=True)
    outer = single[counts == 1]
    leader: dict[int, int] = {}

    def lead(corner: int) -> int:
        while leader.setdefault(corner, corner) != corner:
            leader[corner] = leader[leader[corner]]
            corner = leader[corner]
        return corner

    for one, other in outer.tolist():
        leader[lead(one)] = lead(other)
    runs: dict[int, set[int]] = {}
    for one, other in outer.tolist():
        runs.setdefault(lead(one), set()).update((one, other))
    return [np.array(sorted(run), dtype=np.int64) for run in runs.values()]


def edge(points: Array, faces: NDArray[np.int64], patch: NDArray[np.int64], towards: Array) -> Face:
    """The flat sheet closest to a patch's outer edge: its middle, and the way it faces, taken on the side of `towards`.

    A patch with holes in it has an edge round each hole as well. The
    outer edge is taken to be the one that reaches farthest across.
    """
    points = np.asarray(points, dtype=np.float64)
    found = loops(faces, patch)
    if not found:
        raise ValueError("a closed surface has no edge")
    ring = points[max(found, key=lambda run: float(np.ptp(points[run], axis=0).max()))]
    if len(ring) < 3:
        raise ValueError("an edge of three corners or more is needed to lay a sheet on")
    middle: Array = ring.mean(axis=0)
    flat = np.linalg.svd(ring - middle)[2][2]
    return Face(middle, flat if float(flat @ towards) > 0 else -flat)


def between(one: Array, other: Array) -> float:
    """The degrees between two directions."""
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(one, other)), float(one @ other))))


def least(one: Array, other: Array) -> Array:
    """The least turn that takes one direction to another, as a matrix."""
    one, other = unit(np.asarray(one, dtype=np.float64)), unit(np.asarray(other, dtype=np.float64))
    axis = np.cross(one, other)
    size = float(np.linalg.norm(axis))
    if size == 0.0 or between(one, other) > 180.0 - OPPOSITE:
        if float(one @ other) > 0:
            return np.eye(3)
        raise ValueError("two opposite directions have no least turn between them")
    return about(axis, between(one, other))


def angle(turn: Array) -> float:
    """How far a turn turns, in degrees."""
    lean = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
    return float(np.degrees(np.arctan2(np.linalg.norm(lean) / 2, (float(np.trace(turn)) - 1) / 2)))


def part(turn: Array, share: float) -> Array:
    """The same turn about the same axis, a share of the way."""
    lean = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
    if float(np.linalg.norm(lean)) == 0.0:
        if float(np.trace(turn)) > 0:
            return np.eye(3)
        raise ValueError("a half turn has no one axis to take a share of it about")
    return about(lean, share * angle(turn))


@dataclass(frozen=True)
class Move:
    """What sets one joint's two ends parallel and in line, measured with the bone in front left where it is."""

    # Degrees the line between the two middles swings to lie the way the end in front faces.
    swing: float
    # Degrees the bone behind turns about the middle of its own end: how far the two ends are from parallel.
    turn: float
    # How far the middle of the end behind goes, with the gap kept.
    step: float


def move(before: Faced, behind: Faced) -> Move:
    """What it takes at one joint, between the end of the bone in front and the end of the bone behind."""
    reach = behind.centre - before.centre
    gap = float(np.linalg.norm(reach))
    return Move(between(reach, before.normal), between(behind.normal, -before.normal), float(np.linalg.norm(before.centre + gap * before.normal - behind.centre)))


def moves(root: Faced, ends: Sequence[tuple[Faced, Faced]]) -> list[Move]:
    """What it takes at every joint of a chain as it lies: the root's end with the first bone's, then each bone's with the next."""
    backs = [root, *(back for _, back in ends[:-1])]
    return [move(before, front) for before, (front, _) in zip(backs, ends, strict=True)]


def posed(root: Faced, ends: Sequence[tuple[Faced, Faced]], share: float = 1.0) -> list[Placed]:
    """Where the root and each bone behind it go for the ends at every joint to be parallel and in line, or a share of the way.

    `ends` gives the front and the back end of each bone, root to tip, as
    the scan has them. The root is not moved.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError("a share of the way lies between none of it and all of it")
    if share == 0.0:
        # Nothing is worked out, so that nothing is moved by the last bit of a sum.
        return [STILL] * (len(ends) + 1)
    placed = [STILL]
    before = Face(root.centre, root.normal)
    for front, back in ends:
        held = placed[-1]
        carried = held.carried(front)
        reach = carried.centre - before.centre
        gap = float(np.linalg.norm(reach))
        # The middle of the bone's own end goes round the middle of the end in front, the gap kept.
        middle = before.centre + gap * (part(least(reach, before.normal), share) @ unit(reach))
        swung = part(least(carried.normal, -before.normal), share) @ held.turn
        here = Placed(swung, middle - swung @ front.centre)
        placed.append(here)
        before = here.carried(back)
    return placed


def jointed(root: Faced, ends: Sequence[tuple[Faced, Faced]], placed: Sequence[Placed], ups: Array) -> list[chain.Joint]:
    """The joints of a chain where its bones have been put.

    A joint's up is the up it had as the scan lies, carried with the bone
    in front of it, and not the frame's: a chain that has been moved may
    hang any way up.
    """
    if not len(ends) == len(placed) - 1 == len(ups):
        raise ValueError("the root, and then a placing and an up for every bone")
    moved = [(here.carried(front), here.carried(back)) for here, (front, back) in zip(placed[1:], ends, strict=True)]
    lines = [unit(front.centre - back.centre) for front, back in moved]
    backs = [placed[0].carried(root), *(back for _, back in moved[:-1])]
    out = []
    for k, (before, (front, _)) in enumerate(zip(backs, moved, strict=True)):
        fore = lines[0] if k == 0 else lines[k - 1] + lines[k]
        out.append(chain.joint(before, front, fore, placed[k].turn @ np.asarray(ups[k], dtype=np.float64)))
    return out


def closest(mine: Array, theirs: Array) -> float:
    """The least distance between any of some points and any of some others."""
    mine, theirs = np.asarray(mine, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
    least_ = np.inf
    for start in range(0, len(mine), 512):
        gaps = mine[start : start + 512, None, :] - theirs[None, :, :]
        least_ = min(least_, float(np.einsum("ijk,ijk->ij", gaps, gaps).min()))
    return float(np.sqrt(least_))

