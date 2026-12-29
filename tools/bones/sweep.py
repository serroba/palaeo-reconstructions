"""Where a chain of bones goes when all of its joints turn at once, and what it meets first.

The bending studies turned one joint of the tail at a time and added up
what they found. A sum is not a pose. Here every joint is turned together
and each bone is put where the joints in front of it carry it, so the
chain has a shape that can be looked at and measured.

How far each joint turns. Mallison (2011) posed the tail of a stegosaur
with every joint given the same angle, and tried three angles. Here a
joint has an angle of its own, the one it was found to reach when it was
bent alone, and all joints are given the same share of theirs. With a
share of nothing the chain is where the scan has it. With a share of one
every joint is as far round as it went alone. The same angle at every
joint is here as well, to see what the difference is.

The tip. A point fixed in the last bone, the corner of it farthest from
its joint, is followed from share to share. Where it lies farthest to one
side, or highest or lowest, is how far the chain reaches that way.

What it meets. In a pose, two parts of the chain that are not neighbours
are asked whether their surfaces cross, by the triangles of one that cut
triangles of the other, which `clear.py` counts. Mallison writes that with
angles larger than the three tried the spike at the tip of the stegosaur's
tail would hit its trunk, and shows no measure of it. Neighbours are left
out. Their own joint was bent by the studies before,
which watched how much the two overlap, and bones that are scanned and set
together often overlap a little before anything is turned. The first
share at which any two parts cross is looked for on a grid of shares, and
then by halving the step between the grid's last share without a crossing
and its first share with one. A part lying wholly inside another, with no
triangle cut, would not be noticed.

The ground. The least height of any corner in a pose, to be held against
how high the hips stand.

Nothing here says that a tail could do this. An angle is how far a pair
of bones went alone before the bones themselves stopped them. Muscle,
ligament and skin stop a living tail sooner: Arbour (2009) reports from
Dzemski and Christian (2007) that muscles reduced how far a long stretch
of a neck bent to the side.

Only the arithmetic is here. Which chain, which limits and which shares
belong to the tool that uses this.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import clear, simm
from .bend import Way
from .simm import Array

# Parts this many places from each other along the chain, or more, are asked whether they cross. Neighbours are one place apart.
APART = 2
# How far apart the shares are at which a first crossing is looked for, and how closely it is then found.
STEP = 0.01
WITHIN = 0.001
# Two shares this much farther apart than asked for are near enough: a step halved comes to the closeness asked for only as nearly as a machine rounds.
ROUNDED = 1e-12


def shared(limits: Array, share: float) -> Array:
    """Each joint's angle when all are given the same share of how far each went alone."""
    limits = np.asarray(limits, dtype=np.float64)
    if limits.ndim != 1 or not len(limits) or bool(np.any(limits < 0.0)):
        raise ValueError("a limit for every joint, and none below nothing")
    if not 0.0 <= share <= 1.0:
        raise ValueError("a share lies between nothing and one")
    out: Array = share * limits
    return out


def equal(total: float, joints: int) -> Array:
    """Each joint's angle when one turn is spread over the joints alike."""
    if joints < 1 or total < 0.0:
        raise ValueError("a turn of nothing or more, spread over one joint or more")
    out: Array = np.full(joints, total / joints)
    return out


def values(angles: Array, way: Way) -> dict[str, float]:
    """The joint model's numbers for every joint turned one way, each by its own angle."""
    return {f"joint_{joint}_{way.turn}": way.sign * float(angle) for joint, angle in enumerate(angles, start=1)}


def whole(meshes: Sequence[tuple[Array, NDArray[np.int64]]]) -> clear.Shape:
    """The bones that move as one, as one surface. It has no points laid over it, which only the side view of the clearance study needs."""
    corners, faces, start = [], [], 0
    for points, triangles in meshes:
        corners.append(np.asarray(points, dtype=np.float64))
        faces.append(np.asarray(triangles, dtype=np.int64) + start)
        start += len(points)
    if not corners:
        raise ValueError("a part is one bone or more")
    return clear.Shape(np.vstack(corners), np.vstack(faces), np.empty((0, 3)))


@dataclass(frozen=True)
class Chain:
    """A root and the bones behind it, each part one surface in its own frame, and a point fixed in the last part.

    `parts` names the root and then each bone in the order of the chain.
    `tip` is in the last part's frame, where that part's joint is the
    origin.
    """

    model: simm.Model
    parts: tuple[str, ...]
    shapes: tuple[clear.Shape, ...]
    tip: Array

    def placed(self, turns: Mapping[str, float]) -> dict[str, Array]:
        """Where a pose puts each part, as the matrix from the part's frame to the root's."""
        return simm.placed(self.model, turns, self.parts[0])

    def posed(self, turns: Mapping[str, float]) -> list[clear.Shape]:
        """Each part's surface where a pose puts it."""
        placed = self.placed(turns)
        return [shape.at(placed[part]) for part, shape in zip(self.parts, self.shapes, strict=True)]

    def tip_at(self, turns: Mapping[str, float]) -> Array:
        """Where a pose puts the tip."""
        out: Array = simm.moved(self.tip[None, :], self.placed(turns)[self.parts[-1]])[0]
        return out


def chained(model: simm.Model, meshes: Mapping[str, simm.Mesh]) -> Chain:
    """A joint model that is one chain, with the bones each of its segments holds.

    The model's first joint hangs from the root, and each joint after it
    from the bone the joint before carries. The tip is the corner of the
    last part that lies farthest from the last joint.
    """
    if not model.joints:
        raise ValueError("a chain has one joint or more")
    parts = [model.joints[0].parent]
    for joint in model.joints:
        if joint.parent != parts[-1]:
            raise ValueError(f"{joint.name} does not hang from the bone before it, so the model is no chain")
        parts.append(joint.child)
    shapes = []
    for part in parts:
        held = [(np.asarray(meshes[bone].points, dtype=np.float64), np.asarray(meshes[bone].faces, dtype=np.int64)) for bone in model.segments[part].bones]
        shapes.append(whole(held))
    last = shapes[-1].corners
    tip: Array = last[int(np.argmax(np.linalg.norm(last, axis=1)))]
    return Chain(model, tuple(parts), tuple(shapes), tip)


@dataclass(frozen=True)
class Met:
    """Two parts of a chain whose surfaces cross in a pose: which two, how many pairs of their triangles cut each other, and along how long a line."""

    first: int
    second: int
    crossing: int
    cut: float


def meeting(shapes: Sequence[clear.Shape], apart: int = APART, floor: float = clear.FLOOR) -> list[Met]:
    """The parts of a posed chain, `apart` places from each other or more, whose surfaces cross."""
    if apart < 1:
        raise ValueError("two parts are one place apart or more")
    low = np.array([shape.corners.min(axis=0) for shape in shapes])
    high = np.array([shape.corners.max(axis=0) for shape in shapes])
    out = []
    for first in range(len(shapes)):
        for second in range(first + apart, len(shapes)):
            # Two surfaces can only cross if the boxes round them touch.
            if bool(np.all(low[first] <= high[second]) and np.all(low[second] <= high[first])):
                crossing, cut = clear.crossed(shapes[first], shapes[second], floor)
                if crossing:
                    out.append(Met(first, second, crossing, cut))
    return out


def first(found: Callable[[float], bool], step: float = STEP, within: float = WITHIN) -> tuple[float, float] | None:
    """The first share at which something is found: the last share tried at which it was not, and the share at which it is.

    Shares are tried from nothing up to one, `step` apart. Between the
    first of them at which it is found and the one before, the step is
    halved until the two ends are no farther apart than `within`. Nothing
    is returned if it is found at none of the shares tried. Something that
    comes and goes between two shares of the grid is not seen.
    """
    if not 0.0 < within <= step <= 1.0:
        raise ValueError("a step between nothing and one, and a closeness no larger than the step")
    if found(0.0):
        return 0.0, 0.0
    count = round(1.0 / step)
    low = 0.0
    for tried in range(1, count + 1):
        high = tried / count
        if found(high):
            while high - low > within + ROUNDED:
                middle = (low + high) / 2.0
                if found(middle):
                    high = middle
                else:
                    low = middle
            return low, high
        low = high
    return None


def lowest(shapes: Sequence[clear.Shape], up: int = 1) -> float:
    """The least height of any corner of some surfaces."""
    if not shapes:
        raise ValueError("the lowest corner of one surface or more")
    return min(float(shape.corners[:, up].min()) for shape in shapes)


def farthest(path: Array, axis: int) -> int:
    """Which place on a path lies farthest along one axis from where the path starts."""
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2 or not len(path):
        raise ValueError("a path is one place or more")
    return int(np.argmax(np.abs(path[:, axis] - path[0, axis])))
