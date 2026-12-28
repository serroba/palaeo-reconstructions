"""Where a socket puts a joint: the sphere that fits the wall of bone round it.

A hip joint's centre is not marked on a bone. The standard proposed for
the hind limbs of archosaurs (Gatesy and others 2022) takes it from the
bone's surface: the part of the pelvis that carried the joint's cartilage
is picked out, a sphere is fitted to it, and the sphere's centre is the
joint's place in the pelvis. In that work the part is picked by hand,
which its authors call a subjective step, and the sphere is fitted by a
program.

Here the part is picked by a rule, since nobody who knows these bones is
at hand, and the rule is this module's own. Seen from a place inside a
socket, the wall is what stands nearest in each direction. So directions
are spread evenly over a sphere, by a golden-angle spiral (the lattice
González 2010 measures areas with), every point of the surface is put in
the cell of the direction it lies nearest, and of each cell the point
nearest to the place is kept. A sphere is fitted to those that lie
within reach, the place is moved to its centre, and that is repeated
until the place moves by less than a millimetre. It need not stay there:
what a place sees changes as it moves, so it is moved some turns more and
how far it strays is told.

The sphere is the one that leaves the least between it and the points, in
the sum of the squares of how far each lies from it. It is started from
trimesh's `fit_nsphere`, which is quick and fits the squares of the
distances, and is then found by SciPy's least squares on the distances
themselves. The two differ where the points cover a small part of a
sphere, and both are told. Only the share of the points that lie nearest
to the sphere is counted, and the sphere is fitted again to that share
until the share stays the same, as in the trimmed fit `fit` lays one bone
on another with. A lip or a strut that is no part of the wall then does
not pull the sphere.

A bone that has only the roof of a socket cannot be asked what a place
inside it sees, when other bone stands beyond the open side. For such a
bone the part is carried over from a bone of the same kind that has been
laid on it: the points of that bone's wall are put where its placing puts
them, and the part is every point of the other surface within a short
way of one of them. How far the sphere then follows the carried points,
and not the surface under them, is found by shifting the carried points
and fitting again.

How much a part of a wall says about a centre depends on how much of a
sphere it covers, so the share of all directions that hold a counted
point is told with every sphere, and the part is cut into wedges round
the line from the centre through its middle, each left out in turn.

An animal's two sides are mirror images of each other, near enough, so a
bone that holds both sides can be asked where it puts a place on its one
side on the other: the one side is mirrored in the plane midway between
them and laid on the other side with `fit`, and the place goes with it.
That asks nothing of any other bone.

Gatesy and others (2022) was read in passages. Of González (2010) only
the record was found.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from trimesh import nsphere

from . import fit
from .simm import Array

# How many directions a place looks in.
DIRECTIONS = 6000
# How far from the place a wall can stand and still be the socket's, in metres.
REACH = 0.30
# The share of a part's points counted in a sphere, unless another is asked for.
KEEP = fit.KEEP
# A point of a surface is under a carried point when it lies within this of it, in metres.
NEAR = 0.02
# A place has settled when it moves by less than this, in metres, from one turn to the next.
STILL = 1e-3
# The most turns a place is moved, how many more it is moved once it has settled, to see how far it still strays, and the most times a share is counted again.
TURNS = 40
AFTER = 10
ROUNDS = 100
# How many wedges a part is cut into.
WEDGES = 8
# A sphere is found from this many points or more.
FEWEST = 4
# The middle of some points is at a centre when it lies within this share of how far the farthest of them is from it.
ON_THE_CENTRE = 1e-9


def directions(count: int = DIRECTIONS) -> Array:
    """Directions spread evenly over a sphere, each one long, by a golden-angle spiral."""
    if count < 1:
        raise ValueError("a place looks in one direction or more")
    step = np.arange(count) + 0.5
    up = 1.0 - 2.0 * step / count
    round_ = np.pi * (1.0 + np.sqrt(5.0)) * step
    flat = np.sqrt(1.0 - up * up)
    out: Array = np.stack([flat * np.cos(round_), up, flat * np.sin(round_)], axis=1)
    return out


def cells(points: Array, place: Array, looking: cKDTree) -> tuple[NDArray[np.int64], Array]:
    """The cell of the direction each point lies in as seen from a place, and how far off it is."""
    off = np.asarray(points, dtype=np.float64) - np.asarray(place, dtype=np.float64)
    far: Array = np.linalg.norm(off, axis=1)
    if not bool(np.all(far > 0.0)):
        raise ValueError("a point at the place itself lies in no direction from it")
    _, cell = looking.query(off / far[:, None])
    return np.asarray(cell, dtype=np.int64), far


def seen(points: Array, place: Array, looking: cKDTree) -> NDArray[np.int64]:
    """Which points of a surface a place sees first: in each direction's cell the one nearest to it. Their numbers, cell by cell."""
    cell, far = cells(points, place, looking)
    order = np.lexsort((far, cell))
    first = np.concatenate([[True], cell[order][1:] != cell[order][:-1]])
    out: NDArray[np.int64] = order[first]
    return out


def covered(points: Array, place: Array, looking: cKDTree) -> float:
    """The share of all directions from a place in which one of the points lies."""
    cell, _ = cells(points, place, looking)
    return len(np.unique(cell)) / looking.n


def squares(points: Array, start: Array | None = None) -> tuple[Array, float]:
    """The sphere trimesh finds: the one that leaves the least between the squares of the points' distances and their mean."""
    centre, radius, _ = nsphere.fit_nsphere(np.asarray(points, dtype=np.float64), prior=start)
    return np.asarray(centre, dtype=np.float64), float(radius)


def nearest(points: Array, start: Array | None = None) -> tuple[Array, float]:
    """The sphere that lies nearest to points: the least sum of the squares of how far each lies from it."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < FEWEST:
        raise ValueError("a sphere is found from four points or more")
    first, _ = squares(points, start)

    def left(centre: Array) -> Array:
        far: Array = np.linalg.norm(points - centre, axis=1)
        # For a centre the radius that leaves the least is the mean distance.
        out: Array = far - far.mean()
        return out

    found = least_squares(left, first, method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    centre: Array = np.asarray(found.x, dtype=np.float64)
    return centre, float(np.linalg.norm(points - centre, axis=1).mean())


@dataclass(frozen=True)
class Sphere:
    """A sphere fitted to a share of some points.

    `kept` says which of the points were counted, `off` how far each of
    them all lies from the sphere, `rounds` how often it was fitted and
    `settled` whether the share counted had stopped changing.
    """

    centre: Array
    radius: float
    kept: NDArray[np.bool_]
    off: Array
    rounds: int
    settled: bool


def sphere(points: Array, keep: float = KEEP, rounds: int = ROUNDS) -> Sphere:
    """The sphere nearest to the share of points that lie nearest to it."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < FEWEST:
        raise ValueError("a sphere is found from four points or more")
    if rounds < 1:
        raise ValueError("a sphere is fitted once or more")
    count = max(FEWEST, fit.kept(len(points), keep))
    use = np.ones(len(points), dtype=np.bool_)
    centre, radius = nearest(points)
    done = 1
    while True:
        off: Array = np.abs(np.linalg.norm(points - centre, axis=1) - radius)
        again = np.zeros(len(points), dtype=np.bool_)
        again[np.argsort(off, kind="stable")[:count]] = True
        if bool(np.all(again == use)) or done >= rounds:
            return Sphere(centre, radius, use, off, done, bool(np.all(again == use)))
        use = again
        centre, radius = nearest(points[use], centre)
        done += 1


class NoWall(ValueError):
    """A place sees no wall within reach."""


@dataclass(frozen=True)
class Wall:
    """The wall a place sees and the sphere fitted to it.

    `points` are those seen within reach from where the place last stood
    and `owner` says which of the surfaces given each is of. `covered` is
    the share of all directions that hold a counted point, `turns` how
    often the place was moved and `settled` whether it had stopped.
    `strays` is the farthest the centre then went from where it stopped
    in the turns made after, and nought when it did not stop.
    """

    sphere: Sphere
    points: Array
    owner: NDArray[np.int64]
    covered: float
    turns: int
    settled: bool
    strays: float


def wall(
    surfaces: Sequence[Array],
    place: Array,
    reach: float = REACH,
    keep: float = KEEP,
    looking: cKDTree | None = None,
    turns: int = TURNS,
    still: float = STILL,
    after: int = AFTER,
) -> Wall:
    """The sphere fitted to what a place sees of some surfaces within reach, the place moved to the sphere's centre until it settles."""
    if reach <= 0.0 or turns < 1 or after < 0:
        raise ValueError("a wall is looked for within some reach of the place, once or more")
    looking = looking or cKDTree(directions())
    every = np.vstack([np.asarray(one, dtype=np.float64) for one in surfaces])
    whose = np.concatenate([np.full(len(one), k, dtype=np.int64) for k, one in enumerate(surfaces)])

    def look(at: Array) -> tuple[NDArray[np.int64], Sphere]:
        first = seen(every, at, looking)
        first = first[np.linalg.norm(every[first] - at, axis=1) < reach]
        if len(first) < FEWEST:
            raise NoWall("the place sees no wall within reach")
        return first, sphere(every[first], keep)

    place = np.asarray(place, dtype=np.float64)
    first, found = look(place)
    done, moved = 1, float(np.linalg.norm(found.centre - place))
    while done < turns and not moved < still:
        place = found.centre
        first, found = look(place)
        done, moved = done + 1, float(np.linalg.norm(found.centre - place))
    strays = 0.0
    if moved < still:
        place = found.centre
        for _ in range(after):
            place = look(place)[1].centre
            strays = max(strays, float(np.linalg.norm(place - found.centre)))
    # Each point seen is the nearest in a direction of its own, so the counted ones fill as many directions as there are of them.
    share = int(found.kept.sum()) / looking.n
    return Wall(found, every[first], whose[first], share, done, moved < still, strays)


def under(surface: Array, carried: Array, near: float = NEAR) -> NDArray[np.int64]:
    """Which points of a surface lie within a short way of any of the points carried on to it. Their numbers, in order."""
    if near <= 0.0:
        raise ValueError("a point is under another within some distance of it")
    far, _ = cKDTree(np.asarray(carried, dtype=np.float64)).query(np.asarray(surface, dtype=np.float64), distance_upper_bound=near)
    out: NDArray[np.int64] = np.flatnonzero(np.isfinite(far))
    return out


def wedges(points: Array, centre: Array, count: int = WEDGES) -> NDArray[np.int64]:
    """Which of so many equal wedges each point lies in, round the line from a centre through the middle of the points."""
    if count < 2:
        raise ValueError("a part is cut into two wedges or more")
    off = np.asarray(points, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
    line = off.mean(axis=0)
    long = float(np.linalg.norm(line))
    # A middle that is off the centre by what rounding leaves is at the centre.
    if not long > ON_THE_CENTRE * float(np.linalg.norm(off, axis=1).max(initial=0.0)):
        raise ValueError("the middle of the points is at the centre, and no line runs through both")
    line = line / long
    # The frame's axis that lies least along the line starts a frame across it.
    across = np.cross(line, np.eye(3)[int(np.argmin(np.abs(line)))])
    across = across / np.linalg.norm(across)
    other = np.cross(line, across)
    round_ = np.arctan2(off @ other, off @ across)
    out: NDArray[np.int64] = np.minimum((count * (round_ + np.pi) / (2 * np.pi)).astype(np.int64), count - 1)
    return out


def mirrored(points: Array, middle: float, across: int = 2) -> Array:
    """Points as their mirror images in the plane that stands at `middle` on one axis."""
    out: Array = np.array(points, dtype=np.float64)
    out[..., across] = 2.0 * middle - out[..., across]
    return out
