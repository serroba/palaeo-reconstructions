"""Bring a belly down to where the hull of its bones says its skin lies: the arithmetic.

`tools/rex_belly.py` runs this inside Blender, whose Python has NumPy and
no SciPy. So the cuts and the reaches that `bodyvolume/direction.py` and
`bodyvolume/direction_rule.py` make with SciPy are made again here
without it, and a test holds the two to the same numbers.

A trunk is cut into slabs across its length. In each slab the hull of
the bones and the skin are known by how far each reaches from the middle
of the hull's outline in each of a ring of directions: the support
function of the least convex outline round it (Schneider 2014). The
third by-direction study learned three factors from three living
animals: the hull's reach times one above its middle, one below and one
to the sides gives the skin's.

Where a skin's lowest point lies above the one those factors give, the
part of the slab below the middle of the hull's outline is made deeper:
every height below that middle is multiplied by one number, the reach
wanted straight down over the reach the skin has. A reach straight down
is a height, so that number brings the lowest point exactly to where it
is wanted, moves nothing at the middle or above it, and moves nothing
sideways. The number is taken between the slabs on either side of a
point, and eases to one beyond the ends of the hull.

The skin that moves is the skin that was measured: a point the body's
own bones hold by OWN or more moves in full, and a limb's skin does not
move. The moves are then evened over the whole skin as the fifth refit
evened its own, by `refit_wrap_maths.evened`: every place's move taken
part of the way to the mean of its neighbours', some times over. That
carries a little of the move a few edges into the limb's skin, so no
step is left where the two meet. Evening takes from the largest moves,
so the number for each slab is found again from what is still missing
until nothing is.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from refit_wrap_maths import evened

Array = npt.NDArray[np.float64]
Index = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]
# A surface ready to be cut: its points and each of its edges once.
Surface = tuple[Array, Index]

# How many slabs a region is cut into and how many directions go round one, as the by-direction studies have them.
SLABS = 20
WAYS = 48
UP, DOWN = WAYS // 4, 3 * WAYS // 4
# A point of the skin counts as the body's own in a measure if the body's bones hold this share of it.
OWN = 0.5


# --- a region laid along its own length --------------------------------------


def leading(points: Array) -> Array:
    """The way some points are spread widest, as a unit vector. Its sign is not settled."""
    _, _, turns = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    found: Array = turns[0]
    return found


def laid(hull: Array, head: Array) -> tuple[Array, Array]:
    """Where a region is laid and how: the middle of its hull's points, and its axes as columns.

    The columns are across, along towards the head, and up. A point `p`
    of the scene is `(p - about) @ axes` in the region's own axes, and a
    move `m` there is `m @ axes.T` in the scene.
    """
    about: Array = hull.mean(axis=0)
    fore = leading(hull)
    if float(fore @ (head - about)) < 0:
        fore = -fore
    up = np.array([0.0, 0.0, 1.0])
    lift = up - fore * float(up @ fore)
    size = float(np.linalg.norm(lift))
    if size < 1e-9:
        raise ValueError("a region that runs straight up has no side called up")
    lift = lift / size
    return about, np.column_stack([np.cross(fore, lift), fore, lift])


def edges_of(faces: Index) -> Index:
    """Each edge of some triangles once, its lower point first."""
    pairs = np.vstack([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]])
    found: Index = np.unique(np.sort(pairs, axis=1), axis=0)
    return found


def own_skin(points: Array, faces: Index, share: Array, least: float = OWN) -> Surface:
    """The part of a skin that is the body's own: the triangles whose three corners the body's bones hold by `least`.

    A point that no such triangle uses is left out. A cut takes every
    point between its two stations, so one left in would count as skin.
    """
    kept = faces[(share >= least)[faces].all(axis=1)]
    used, renumbered = np.unique(kept, return_inverse=True)
    return points[used], edges_of(renumbered.reshape(kept.shape).astype(np.int64))


def crossed(surface: Surface, station: float) -> Array:
    """Where the edges of a surface pass one station along its region, and the points that lie on it."""
    corners, edges = surface
    side = corners[:, 1] - station
    first, second = edges[:, 0], edges[:, 1]
    passes = side[first] * side[second] < 0
    first, second = first[passes], second[passes]
    part = side[first] / (side[first] - side[second])
    met = corners[first] + part[:, None] * (corners[second] - corners[first])
    found: Array = np.vstack([corners[side == 0], met])
    return found


def between(surface: Surface, low: float, high: float) -> Array:
    """What a surface has between two stations along its region, seen flat from its end: across and up."""
    along = surface[0][:, 1]
    held = np.vstack([surface[0][(along >= low) & (along <= high)], crossed(surface, low), crossed(surface, high)])
    found: Array = held[:, (0, 2)]
    return found


# --- how far a slab reaches --------------------------------------------------


def outward(ways: int = WAYS) -> Array:
    """Unit vectors that divide a full turn evenly, the first to the right and going round by way of up."""
    angles = 2 * math.pi * np.arange(ways) / ways
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def reach(flat: Array, round_: Array) -> Array:
    """How far some flat points reach in each of some directions."""
    found: Array = (flat @ round_.T).max(axis=0)
    return found


def outline_middle(flat: Array, sides: int = WAYS) -> Array:
    """The centre of area of the tightest polygon of `sides` sides round some flat points.

    Its sides face half a step round from `outward`, as the by-direction
    studies draw a slab's outline, and each corner is where two
    neighbouring sides meet.
    """
    angles = 2 * math.pi * (np.arange(sides) + 0.5) / sides
    facing = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    reaches = reach(flat, facing)
    before = np.roll(np.arange(sides), 1)
    lines = np.stack([facing[before], facing], axis=1)
    touch = np.stack([reaches[before], reaches], axis=-1)
    ring = np.linalg.solve(lines, touch[..., None])[..., 0]
    x, y = ring[:, 0], ring[:, 1]
    next_x, next_y = np.roll(x, -1), np.roll(y, -1)
    cross = x * next_y - next_x * y
    area = float(cross.sum()) / 2
    size = float(np.ptp(ring, axis=0).max())
    if abs(area) <= 1e-12 * max(size * size, 1e-300):
        centre: Array = ring.mean(axis=0)
        return centre
    return np.array([float(((x + next_x) * cross).sum()), float(((y + next_y) * cross).sum())]) / (6 * area)


@dataclass(frozen=True)
class Cut:
    """A region known by its reaches: one row a slab, tail end first, one column a direction.

    `hull` and `skin` are how far each reaches from the middle of the
    hull's outline. `middle` is where that middle lies, across and up,
    and `bounds` the stations between the slabs, one more than there are
    slabs.
    """

    hull: Array
    skin: Array
    middle: Array
    bounds: Array

    @property
    def length(self) -> Array:
        """How long each slab is."""
        found: Array = np.diff(self.bounds)
        return found


def stations(hulls: Sequence[Surface], count: int = SLABS) -> Array:
    """The stations that cut a region's hulls into `count` slabs of one length."""
    low = min(float(corners[:, 1].min()) for corners, _ in hulls)
    high = max(float(corners[:, 1].max()) for corners, _ in hulls)
    found: Array = np.linspace(low, high, count + 1)
    return found


def hull_cut(hulls: Sequence[Surface], count: int = SLABS, ways: int = WAYS) -> tuple[Array, Array, Array]:
    """A region's hulls by slab: their reaches about the middle of their outline, that middle, and the stations."""
    round_, bounds = outward(ways), stations(hulls, count)
    reaches, middles = [], []
    for at in range(count):
        bone = np.vstack([between(piece, float(bounds[at]), float(bounds[at + 1])) for piece in hulls])
        if len(bone) < 3:
            raise ValueError(f"slab {at} of the region has no hull to measure")
        middle = outline_middle(bone, ways)
        middles.append(middle)
        reaches.append(reach(bone - middle, round_))
    return np.array(reaches), np.array(middles), bounds


def skin_cut(skin: Surface, middles: Array, bounds: Array, ways: int = WAYS) -> Array:
    """A skin's reaches by slab, about the middles of a hull's outlines."""
    round_ = outward(ways)
    reaches = []
    for at, middle in enumerate(middles):
        flesh = between(skin, float(bounds[at]), float(bounds[at + 1]))
        if len(flesh) < 3:
            raise ValueError(f"slab {at} of the region has no skin to measure")
        reaches.append(reach(flesh - middle, round_))
    return np.array(reaches)


def measured(hulls: Sequence[Surface], skin: Surface, count: int = SLABS, ways: int = WAYS) -> Cut:
    """Every slab of a region whose hulls and skin are in its own axes, as the by-direction studies cut one."""
    reaches, middles, bounds = hull_cut(hulls, count, ways)
    return Cut(reaches, skin_cut(skin, middles, bounds, ways), middles, bounds)


def region(
    points: Array,
    faces: Index,
    share: Array,
    hulls: Sequence[Array],
    hull_edges: Sequence[Index],
    head: Array,
    least: float = OWN,
    count: int = SLABS,
    ways: int = WAYS,
) -> Cut:
    """A region of an animal that stands in the scene, cut as the by-direction studies cut one.

    `points`, `hulls` and `head` are in the scene's axes, with Z up, and
    `hull_edges` are each hull's own edges. The skin measured is the
    body's own by `least` of its weight.
    """
    about, axes = laid(np.vstack(hulls), head)
    pieces = [((corners - about) @ axes, edges) for corners, edges in zip(hulls, hull_edges, strict=True)]
    return measured(pieces, own_skin((points - about) @ axes, faces, share, least), count, ways)


# --- the rule ----------------------------------------------------------------


def blend(ways: int = WAYS) -> Array:
    """How much of above, below and the sides each direction takes: a row a direction, summing to one."""
    angles = 2 * math.pi * np.arange(ways) / ways
    rise = np.sin(angles)
    return np.stack([np.clip(rise, 0, None) ** 2, np.clip(-rise, 0, None) ** 2, np.cos(angles) ** 2], axis=1)


def predicted(hull: Array, above: float, below: float, sides: float) -> Array:
    """Where three factors put a skin: the hull's reach times a blend of them by direction."""
    if min(above, below, sides) <= 0:
        raise ValueError("a factor must be more than nothing")
    found: Array = hull * np.exp(blend(hull.shape[-1]) @ np.log(np.array([above, below, sides])))
    return found


# --- the move ----------------------------------------------------------------


def fade(along: Array, bounds: Array, ramp: float) -> Array:
    """One within a region's length, easing to nothing `ramp` beyond either end."""
    if ramp <= 0:
        return ((along >= bounds[0]) & (along <= bounds[-1])).astype(np.float64)
    beyond = np.clip(np.maximum(bounds[0] - along, along - bounds[-1]) / ramp, 0.0, 1.0)
    found: Array = 0.5 * (1.0 + np.cos(math.pi * beyond))
    return found


def deepened(points: Array, cut: Cut, deeper: Array, ramp: float) -> Array:
    """How each point of a region moves when its slabs are made deeper below the middle of the hull's outline.

    `deeper` is one number a slab: what heights below that middle are
    multiplied by. A point takes the number and the middle that lie
    between the slabs on either side of it, and those of the end slab
    beyond the middle of an end slab. It moves straight down, by its own
    depth below the middle times the number less one. A point at the
    middle or above it does not move. The points are in the region's own
    axes and so are the moves.
    """
    slabs = len(deeper)
    place = np.clip((points[:, 1] - cut.bounds[0]) / (cut.bounds[-1] - cut.bounds[0]) * slabs - 0.5, 0.0, slabs - 1.0)
    centres = np.arange(slabs, dtype=np.float64)
    number = np.interp(place, centres, deeper)
    level = np.interp(place, centres, cut.middle[:, 1])
    depth = np.clip(level - points[:, 2], 0.0, None)
    moves = np.zeros_like(points)
    moves[:, 2] = -(number - 1.0) * depth * fade(points[:, 1], cut.bounds, ramp)
    return moves


@dataclass(frozen=True)
class Fit:
    """What a fit found: the move of every point in the scene's axes, and how it went.

    `before` and `after` are the region as the skin stood and as it
    stands moved, and `guess` the reaches the factors give. `asked` says
    which slabs were made deeper, `deeper` by what number each, and
    `left` the largest of what is still missing or over straight down in
    those slabs, as a share of the guess, after each round. The moves
    are those of the round that left least.
    """

    moves: Array
    before: Cut
    after: Cut
    guess: Array
    asked: Mask
    deeper: Array
    left: tuple[float, ...]


def fitted(
    points: Array,
    faces: Index,
    share: Array,
    weld: Array,
    hulls: Sequence[Array],
    hull_edges: Sequence[Index],
    head: Array,
    factors: tuple[float, float, float],
    ramp: float,
    passes: int,
    by: float = 0.5,
    rounds: int = 12,
    near: float = 0.002,
    least: float = OWN,
    count: int = SLABS,
    ways: int = WAYS,
    by_share: bool = False,
) -> Fit:
    """Make a skin's belly as deep as three factors say it is for the hull of its bones.

    `points`, `hulls` and `head` are in the scene's axes, with Z up.
    `share` is how much of each point the body's own bones hold: a
    point they hold by `least` or more is measured and moved, and the
    rest moves only as evening carries. With `by_share` every point
    moves by its share instead, which was tried and not kept. Points
    of the skin that agree in `weld` lie in one place and move as one:
    it is the skin as the file keeps it at rest. `factors` are
    those for above, below and the sides. Only the slabs whose skin does
    not reach as far straight down as the factors give are made deeper.
    The fit ends when what is missing or over there is nowhere more than
    `near` of the guess, or after `rounds`, and keeps the round that
    left least.
    """
    about, axes = laid(np.vstack(hulls), head)
    pieces = [((corners - about) @ axes, edges) for corners, edges in zip(hulls, hull_edges, strict=True)]
    own = (points - about) @ axes
    everywhere = np.ones(len(own), dtype=np.bool_)
    reaches, middles, bounds = hull_cut(pieces, count, ways)
    down = 3 * ways // 4
    before = Cut(reaches, skin_cut(own_skin(own, faces, share, least), middles, bounds, ways), middles, bounds)
    guess = predicted(before.hull, *factors)
    has, wanted = before.skin[:, down], guess[:, down]
    asked: Mask = has < wanted
    if not asked.any():
        raise ValueError("the skin reaches as far straight down as the factors give in every slab")
    trial = np.where(asked, wanted / has, 1.0)
    left: list[float] = []
    moves, after, deeper = np.zeros_like(own), before, trial
    its_own = share[:, None] if by_share else (share >= least)[:, None]
    for _ in range(rounds):
        raw = deepened(own, before, trial, ramp) * its_own
        tried = evened(weld, raw, faces, everywhere, passes, by)
        now = Cut(reaches, skin_cut(own_skin(own + tried, faces, share, least), middles, bounds, ways), middles, bounds)
        off = float(np.abs(now.skin[asked, down] / wanted[asked] - 1.0).max())
        if not left or off < min(left):
            moves, after, deeper = tried, now, trial.copy()
        left.append(off)
        if off <= near:
            break
        trial = np.where(asked, np.maximum(1.0, trial + (wanted - now.skin[:, down]) / has), 1.0)
    return Fit(moves @ axes.T, before, after, guess, asked, deeper, tuple(left))


def lowest(cut: Cut) -> dict[str, float | int]:
    """Where a region's hull reaches lowest, and how far it reaches below the skin there.

    A hull's lowest point is a corner of it, and a corner of a convex
    hull is a point of what it was drawn round. `bone_outside` is
    negative where the skin covers it.
    """
    at = int(np.argmin(cut.middle[:, 1] - cut.hull[:, DOWN]))
    return {
        "slab": at,
        "along": (at + 0.5) / len(cut.hull),
        "skin_over_hull_below": float(cut.skin[at, DOWN] / cut.hull[at, DOWN]),
        "bone_outside": float(cut.hull[at, DOWN] - cut.skin[at, DOWN]),
    }
