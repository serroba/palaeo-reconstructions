"""The arithmetic of parting skin that a refit has passed through itself.

A rig moves each point of a skin by the bones that hold it. Two sheets of
skin a hand apart, the inner face of a thigh and the belly beside it, are
held by different bones, and a refit that moves those bones towards each
other takes one sheet through the other. `tools/rex_folds.py` finds where
that has happened and parts the sheets again. This is what it works out.
No Blender in it.

The rule is that near such a place the skin is moved as the space round it
is moved. Every point there takes the mean of the moves of all the skin
that lay near it before the refit, whichever sheet that skin is of. Two
sheets that lay side by side then take nearly the same move, and stay side
by side. Nearly, because each sheet's mean leans to its own move: the
sheets end nearer than they lay, and the reach of the mean must be several
times the distance between them or they still meet. The mean is a
weighted one, each point counted by the area of skin it stands for and by
how near it lay: Shepard's (1968) sum for values scattered in space.

The reach need not be one length. A reach longer than a limb is thick
takes the mean of the moves all round the limb, which is where the limb
went and not how it was narrowed, so a long reach widens a thin limb
again. Each fold can have its own, and a point takes the reach of the fold
it lies nearest.

`area_of` is the area each point stands for. `nearest` is how far each
point lies from the nearest of some others, and `nearest_of` also says
which. `seeded` marks the corners of the triangles in crossing pairs that
another skin does not have, and `grouped` gathers seeds that lie near each
other into folds. `mean_move` is the weighted mean, and `parted` the
change it makes: for each point, how much of the mean it takes and how
far that moves it.

`cut` is where a flat plane meets a skin, as lengths of line to draw.

Every skin here has one point for each place: points that lie in one
place are counted as one first, by `refit_wrap_maths.welded`.
"""

import numpy as np
import numpy.typing as npt
from refit_wrap_maths import beside

Array = npt.NDArray[np.float64]
Faces = npt.NDArray[np.int64]
Pairs = npt.NDArray[np.int64]
Marked = npt.NDArray[np.bool_]
Which = npt.NDArray[np.int64]

# How many points are worked on at once, so that the sums stay small in memory.
AT_ONCE = 128


def area_of(points: Array, faces: Faces) -> Array:
    """The area of skin each point stands for: a third of every triangle it is a corner of."""
    a, b, c = (points[faces[:, corner]] for corner in range(3))
    third = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
    area: Array = np.zeros(len(points))
    for corner in range(3):
        np.add.at(area, faces[:, corner], third)
    return area


def nearest_of(points: Array, some: Array) -> tuple[Array, Which]:
    """How far each point lies from the nearest of some others, and which of them that is."""
    if not len(some):
        raise ValueError("there must be a point to be near")
    far: Array = np.empty(len(points))
    which: Which = np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), AT_ONCE):
        mine = points[start : start + AT_ONCE]
        apart = np.linalg.norm(mine[:, None, :] - some[None, :, :], axis=2)
        which[start : start + AT_ONCE] = apart.argmin(axis=1)
        far[start : start + AT_ONCE] = apart.min(axis=1)
    return far, which


def nearest(points: Array, some: Array) -> Array:
    """How far each point lies from the nearest of some others."""
    return nearest_of(points, some)[0]


def grouped(points: Array, apart: float) -> Which:
    """Which group each point is of, where points near each other are of one group.

    Two points no farther than `apart` from each other are of one group,
    and so are any two joined by a chain of such points. Groups are
    numbered from nothing, in the order of the first point of each.
    """
    if apart < 0:
        raise ValueError("points cannot be less than no distance apart")
    group: Which = np.full(len(points), -1, dtype=np.int64)
    found = 0
    for first in range(len(points)):
        if group[first] >= 0:
            continue
        group[first] = found
        reached = [first]
        while reached:
            at = reached.pop()
            near = np.flatnonzero((group < 0) & (np.linalg.norm(points - points[at], axis=1) <= apart))
            group[near] = found
            reached.extend(int(one) for one in near)
        found += 1
    return group


def seeded(pairs: Pairs, others: Pairs, faces: Faces, count: int) -> Marked:
    """The points that are corners of a triangle in some pair that is not among the others.

    `pairs` and `others` are crossing pairs of the same triangles in two
    skins, each pair with its lower triangle first.
    """
    had = {(int(a), int(b)) for a, b in others}
    fresh = sorted({int(triangle) for a, b in pairs if (int(a), int(b)) not in had for triangle in (a, b)})
    marked: Marked = np.zeros(count, dtype=bool)
    marked[np.unique(faces[fresh])] = True
    return marked


def mean_move(points: Array, move: Array, weight: Array, reach: float | Array, some: npt.NDArray[np.int64]) -> Array:
    """For each of some points, the weighted mean of the moves of all the points within `reach` of it.

    A point's move counts by its `weight` and by how near it lies: wholly
    at no distance, not at all at `reach`, easing between as `beside`
    does. The point itself is always among them, so the mean of a point
    with nothing else in reach is its own move. `move` has a row for each
    point and may hold several moves side by side, three columns each:
    the mean is taken of every column alike.

    `reach` is one length, or a length for each point of the skin: the
    reach of the mean taken at that point.
    """
    each: Array = np.broadcast_to(np.asarray(reach, dtype=np.float64), (len(points),))
    if (each <= 0).any():
        raise ValueError("a reach must have some length")
    out: Array = np.zeros((len(some), move.shape[1]))
    for start in range(0, len(some), AT_ONCE):
        mine = some[start : start + AT_ONCE]
        far = np.linalg.norm(points[mine][:, None, :] - points[None, :, :], axis=2)
        counted = weight[None, :] * beside(far / each[mine][:, None], 1.0)
        out[start : start + AT_ONCE] = counted @ move / counted.sum(axis=1)[:, None]
    return out


def parted(
    points: Array, move: Array, weight: Array, seeds: Marked, reach: float | Array, full: float, fade: float, keeps: Array | None = None
) -> tuple[Array, Array]:
    """The change that parts a moved skin near its seeds, and how much of it each point takes.

    `points` is the skin before the move, where it did not pass through
    itself, and `move` what the refit did to each point: one move, or
    several side by side that are parted alike. A point within `full` of
    a seed takes the mean move of the skin round it in place of its own.
    One beyond `fade` keeps its own. Between, it takes part of each,
    easing as `beside` does. All three lengths are measured in the skin
    as it was before the move, so that two sheets side by side there
    take the same share of the same mean. `reach` is one length or a
    length for each point, as `mean_move` takes it.

    `keeps` is how much of each point is skin that keeps its own shape,
    from nothing to all. Such skin is carried with the space round it
    and no more: the mean replaces the mean of the moves of the skin of
    its own kind within `reach`, counted by `weight` times `keeps`, and
    whatever its own move had beyond that mean it still has. A limb
    thinner than the reach is such skin. The mean of the moves all round
    it is where the limb went, and what is left is how it was narrowed.

    Returns the change to add to the moved skin, and each point's share.
    """
    if not 0 <= full < fade:
        raise ValueError("the share must fall from all to none over some length")
    share: Array = np.zeros(len(points))
    change: Array = np.zeros_like(move, dtype=np.float64)
    if not seeds.any():
        return change, share
    share = beside(np.maximum(nearest(points, points[seeds]) - full, 0.0), fade - full)
    some = np.flatnonzero(share > 0)
    replaced: Array = move[some].copy()
    if keeps is not None:
        kept = np.clip(keeps, 0.0, 1.0)
        own = np.flatnonzero(kept[some] > 0)
        if len(own):
            among = mean_move(points, move, weight * kept, reach, some[own])
            replaced[own] += kept[some[own], None] * (among - move[some[own]])
    change[some] = share[some, None] * (mean_move(points, move, weight, reach, some) - replaced)
    return change, share


def cut(points: Array, faces: Faces, value: float, axis: int = 1) -> tuple[Array, Faces]:
    """Where a flat plane across one axis meets a skin: a length of line for each triangle it passes through.

    Returns the two ends of each length, as points, and the triangle each
    is of. A triangle that only touches the plane with a corner or lies
    in it gives nothing.
    """
    corners = points[faces]
    over = corners[:, :, axis] - value
    through = np.flatnonzero((over.min(axis=1) < 0) & (over.max(axis=1) > 0))
    ends, of = [], []
    for triangle in through:
        found = []
        for first, second in ((0, 1), (1, 2), (2, 0)):
            a, b = over[triangle, first], over[triangle, second]
            if (a < 0) != (b < 0):
                found.append(corners[triangle, first] + a / (a - b) * (corners[triangle, second] - corners[triangle, first]))
        if len(found) == 2:
            ends.append(found)
            of.append(triangle)
    lengths: Array = np.array(ends, dtype=np.float64).reshape(-1, 2, 3)
    return lengths, np.array(of, dtype=np.int64)
