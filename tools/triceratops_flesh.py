"""Tell how thick an animal's flesh is over the outlines of its bones, and put it over another's.

A published outline is the convex hull of a part's bones. `tools/bones/outlined.py`
says how far that hull is from the middle of the part, all along it and every way
round. Here the skin is told the same way, and what it is further out is the
flesh, as a share of how wide the bones are. It is evened out along and round, so
that the plates and the folds of one animal's hide are not handed on. Over another
animal's outline of the same part the same shares are laid, all thicker or all
thinner by one number if the part is to hold a given amount.

What comes out is a closed tube for each part. Nothing here reads a file.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from bones.coat import about
from bones.mend import Whole
from bones.outlined import Room
from bones.simm import Array
from numpy.typing import NDArray
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter1d

# At how many places along a part its flesh is told, and in how many ways round.
ALONG, ROUND = 32, 36
# How far it is evened out, in steps along and round.
EVEN = (1.5, 1.5)
# A closed piece of skin has walls where it was cut from the next. In each place the skin is taken to be as far out as nine in ten of its corners there.
OUTER = 0.9
DOWN = np.array([0.0, -1.0, 0.0])


@dataclass(frozen=True)
class Flesh:
    """How far outside its bones' outline a part's skin is, as a share of how wide the outline is: a row for each place along it and a column for each way round. `known` says where there was skin to tell it by."""

    over: Array
    known: NDArray[np.bool_]

    def scaled(self, times: float, least: float = 0.0) -> Flesh:
        """So many times as thick, and nowhere thinner than so much."""
        return Flesh(np.maximum(self.over * times, least), self.known)


def even_(over: float) -> Flesh:
    """A hide as thick everywhere."""
    return Flesh(np.full((ALONG, ROUND), over), np.ones((ALONG, ROUND), dtype=bool))


def ways(many: int = ROUND) -> Array:
    """The middle of every way round, in radians."""
    out: Array = (np.arange(many) + 0.5) / many * 2.0 * np.pi
    return out


def places(many: int = ALONG) -> Array:
    """The middle of every step along, from nought to one."""
    out: Array = (np.arange(many) + 0.5) / many
    return out


def evened(values: Array, known: NDArray[np.bool_], even: tuple[float, float] = EVEN) -> Array:
    """Values evened out along and round, where those that are not known take their neighbours', from as near as there are any."""

    def soft(one: Array, wider: float = 1.0) -> Array:
        out: Array = gaussian_filter1d(gaussian_filter1d(one, wider * even[0], axis=0, mode="nearest"), wider * even[1], axis=1, mode="wrap")
        return out

    if not known.any():
        raise ValueError("nothing of a part's skin is known")
    have, wider = known.copy(), 1.0
    while not have.all():
        weight = soft(have.astype(float), wider)
        new = ~have & (weight > 0.05)
        values = np.where(new, soft(np.where(have, values, 0.0), wider) / np.maximum(weight, 0.05), values)
        have, wider = have | new, 1.5 * wider
    return soft(values)


def told(room: Room, skin: Array, even: tuple[float, float] = EVEN) -> Flesh:
    """A part's flesh, by its bones' outline and the corners of its skin."""
    at = room.along(skin)
    within = (at >= 0.0) & (at <= 1.0)
    skin, at = skin[within], at[within]
    off = skin[:, room.across] - room.read(at, np.zeros(len(at)))[0]
    way = np.arctan2(off[:, 1], off[:, 0]) % (2.0 * np.pi)
    over = (np.hypot(off[:, 0], off[:, 1]) - room.read(at, way)[1]) / room.wide
    cell = np.minimum((at * ALONG).astype(int), ALONG - 1) * ROUND + np.minimum((way / (2.0 * np.pi) * ROUND).astype(int), ROUND - 1)
    order = np.lexsort((over, cell))
    cells, first, count = np.unique(cell[order], return_index=True, return_counts=True)
    out, known = np.zeros(ALONG * ROUND), np.zeros(ALONG * ROUND, dtype=bool)
    out[cells] = over[order][first + np.floor(OUTER * (count - 1)).astype(int)]
    known[cells] = True
    there = known.reshape(ALONG, ROUND)
    return Flesh(evened(out.reshape(ALONG, ROUND), there, even), there)


def mirrored(one: Flesh) -> Flesh:
    """The flesh of a part of the middle, the same on both sides, where the first way round is up or down."""
    return Flesh(0.5 * (one.over + one.over[:, ::-1]), one.known | one.known[:, ::-1])


def reaches(room: Room, flesh: Flesh) -> Array:
    """How far the skin is from the middle, at every place along and every way round. It is never inside the outline."""
    bones = np.stack([room.read(np.full(ROUND, at), ways())[1] for at in places()])
    out: Array = bones + np.maximum(flesh.over, 0.0) * room.wide
    return out


def holds(room: Room, flesh: Flesh | None = None) -> float:
    """How much a part holds under its flesh, or bare, along the whole of its bones."""
    reach = reaches(room, even_(0.0) if flesh is None else flesh)
    return float((reach**2).sum() * np.pi / ROUND * room.long / ALONG)


def filled(room: Room, flesh: Flesh, times: float, least: float = 0.0) -> tuple[Flesh, float]:
    """The flesh made so many times as thick everywhere, but nowhere thinner than so much, that the part holds so many times as much as its outline, and that number."""
    low, high, hide = 0.0, 8.0, least / room.wide
    bones = reaches(room, even_(0.0))

    def held(thick: float) -> float:
        return float(((bones + np.maximum(flesh.scaled(thick, hide).over, 0.0) * room.wide) ** 2).sum())

    want = times * float((bones**2).sum())
    if not held(low) <= want <= held(high):
        raise ValueError("no amount of this flesh fills the part")
    for _ in range(50):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if held(middle) < want else (low, middle)
    return flesh.scaled(0.5 * (low + high), hide), 0.5 * (low + high)


def tube(room: Room, flesh: Flesh, blunt: tuple[float, float] = (0.0, 0.0)) -> tuple[Array, Whole]:
    """The skin of a part as a closed surface of triangles that face outwards. With `blunt`, its first and its last end are drawn in over such shares of its length."""
    reach, at, way = reaches(room, flesh), places(), ways()
    rows = np.concatenate([[0.0], at, [1.0]])
    reach = np.concatenate([reach[:1], reach, reach[-1:]])
    for share, far in zip(blunt, (rows, 1.0 - rows), strict=True):
        if share > 0.0:
            reach = reach * np.sqrt(np.maximum(1.0 - (1.0 - np.minimum(far / share, 1.0)) ** 2, 0.04))[:, None]
    rings = []
    for here, far in zip(rows, reach, strict=True):
        middle = room.read(np.full(ROUND, here), way)[0]
        rings.append(room.placed(np.full(ROUND, here), middle + far[:, None] * np.column_stack([np.cos(way), np.sin(way)])))
    ends = [ring.mean(axis=0, keepdims=True) for ring in (rings[0], rings[-1])]
    points = np.concatenate([*rings, *ends])
    count = len(rings)
    one = np.arange(count - 1)[:, None] * ROUND + np.arange(ROUND)[None]
    beside = np.arange(count - 1)[:, None] * ROUND + (np.arange(ROUND)[None] + 1) % ROUND
    walls = np.concatenate([np.stack([one, beside, beside + ROUND], axis=-1).reshape(-1, 3), np.stack([one, beside + ROUND, one + ROUND], axis=-1).reshape(-1, 3)])
    turn = (np.arange(ROUND) + 1) % ROUND
    first = np.stack([np.full(ROUND, count * ROUND), turn, np.arange(ROUND)], axis=-1)
    last = np.stack([np.full(ROUND, count * ROUND + 1), (count - 1) * ROUND + np.arange(ROUND), (count - 1) * ROUND + turn], axis=-1)
    return points, facing(points, np.concatenate([walls, first, last]).astype(np.int64))


def facing(points: Array, faces: Whole) -> Whole:
    """The same closed surface with its faces outwards."""
    a, b, c = (points[faces[:, n]] for n in range(3))
    out: Whole = faces if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0.0 else faces[:, ::-1]
    return out


# How a limb stands.


def upright(bone: Array, next_: Array, folds: float, right: bool) -> Array:
    """The three ways of a limb's bone as rows: ahead, up along it, and outwards. Which way is ahead is told by the next bone, which folds ahead of it (1) or behind it (-1)."""
    bone = bone / np.linalg.norm(bone)
    ahead = folds * (next_ - (next_ @ bone) * bone)
    ahead = ahead / np.linalg.norm(ahead)
    return np.stack([ahead, -bone, np.cross(ahead, -bone) * (1.0 if right else -1.0)])


def longways(points: Array, towards: Array) -> Array:
    """The way some places are longest, on the side of another place."""
    middle = points.mean(axis=0)
    way: Array = np.linalg.eigh(np.cov((points - middle).T))[1][:, -1]
    return way if way @ (towards - middle) > 0.0 else -way


def swung(onto: Array, start: Array = DOWN) -> Array:
    """The shortest turn that takes one way to another."""
    one, other = start / np.linalg.norm(start), onto / np.linalg.norm(onto)
    axis = np.cross(one, other)
    size = float(np.linalg.norm(axis))
    if size < 1e-12:
        if one @ other < 0.0:
            raise ValueError("a bone cannot be turned right round without saying which way")
        return np.eye(3)
    return about(axis / size, float(np.degrees(np.arctan2(size, one @ other))))


def leaning(degrees: float) -> Array:
    """Straight down, leaning so far that the lower end is ahead."""
    return np.array([np.sin(np.radians(degrees)), -np.cos(np.radians(degrees)), 0.0])


def folded(low: float, out: float, elbow: float) -> tuple[Array, Array]:
    """The way down an upper arm that points back and so many degrees below level with its elbow so far out, and the way down a forearm that does not lean sideways, with so many degrees between the two."""
    a, b = np.radians(low), np.radians(out)
    upper = np.array([-np.cos(a) * np.cos(b), -np.sin(a), np.cos(a) * np.sin(b)])
    # The forearm is (sin g, -cos g, 0), and the angle between it and the way back up the arm is the elbow's.
    far, turn = float(np.hypot(upper[0], upper[1])), float(np.arctan2(-upper[1], -upper[0]))
    share = np.cos(np.radians(elbow)) / far
    if abs(share) > 1.0:
        raise ValueError("no such elbow: the upper arm points too far out")
    lean = float(np.arcsin(share)) + turn
    return upper, np.array([np.sin(lean), -np.cos(lean), 0.0])


def level(height: Callable[[float], float], low: float, high: float) -> float:
    """Where something that falls or rises all the way is nought."""
    first = height(low)
    if first * height(high) > 0.0:
        raise ValueError("it is not nought between the two")
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if height(middle) * first > 0.0 else (low, middle)
    return 0.5 * (low + high)


# A scanned bone under an even skin.


def sown(points: Array, faces: Whole, apart: float) -> Array:
    """Places all over a surface, no further from each other than so much."""
    a, b, c = (points[faces[:, n]] for n in range(3))
    longest = np.max([np.linalg.norm(one - other, axis=1) for one, other in ((a, b), (b, c), (c, a))], axis=0)
    steps = np.maximum(np.ceil(longest / apart).astype(int), 1)
    out = []
    for many in np.unique(steps):
        some = steps == many
        i, j = (one.ravel() for one in np.meshgrid(np.arange(many + 1), np.arange(many + 1), indexing="ij"))
        keep = i + j <= many
        share = np.stack([i[keep], j[keep], many - i[keep] - j[keep]], axis=1) / many
        out.append(np.einsum("kn,mnd->mkd", share, np.stack([a[some], b[some], c[some]], axis=1)).reshape(-1, 3))
    return np.concatenate(out)


def wrapped(clouds: Sequence[Array], cell: float, close: float, over: float) -> tuple[Array, Array]:
    """An even skin so far over some surfaces, with every hollow closed that a ball of a given size does not fit in: how far each point of a grid is outside it, and where the grid begins."""
    points = np.concatenate(list(clouds))
    room = int(np.ceil((close + over) / cell)) + 3
    low = points.min(axis=0) - room * cell
    shape = np.ceil((points.max(axis=0) - low) / cell).astype(int) + room + 1
    empty = np.ones(shape, dtype=bool)
    empty[tuple(np.rint((points - low) / cell).astype(int).T)] = False
    # A hollow right inside a bone is filled.
    near = binary_fill_holes(distance_transform_edt(empty) * cell <= close)
    # It is told from the middle of the nearest empty cell, and the edge is half a cell nearer.
    inside = (distance_transform_edt(np.pad(near, 1))[1:-1, 1:-1, 1:-1] - 0.5) * cell
    return np.where(near, close - over - inside, close - over + 0.5 * cell).astype(np.float32), low


__all__ = ["ALONG", "DOWN", "ROUND", "Flesh", "even_", "evened", "facing", "filled", "folded", "holds", "leaning", "level", "longways", "mirrored", "places", "reaches", "sown", "swung", "told", "tube", "upright", "ways", "wrapped"]
