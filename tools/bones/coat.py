"""Let an animal's own skin be carried by its own bones, with shares that spread from the bones through the flesh, and measure what that does to the skin.

**Shares.** The body is filled with small cubes. A cube that holds bone is
held by that bone alone. Between them the hold spreads as heat does once it
has settled: each cube's share of a bone is the middle of its neighbours'.
Such shares are called harmonic. They lie between none and all, add up to
one, and have no peak away from a bone. Joshi and others (2007) used them to
move a body by a cage about it, and Dionne and de Lasa (2013) spread shares
from bones through a body's cubes by the way there and not straight across.
Here too a foot that leans on a tail takes nothing from it, since two cubes
are neighbours only if the parts of the body they belong to are joined.

**Carrying.** The plain way mixes where each bone would put a place, and is
known to thin a limb that is wrung. The other mixes the bones' turns and
slides themselves, as dual quaternions (Kavan and others 2007), and is known
to bulge where a limb folds. Both are here, to be measured on the same skin.

**A limb that is wrung.** What a hand is turned about its forearm's own line
can be let into the skin little by little from the elbow to the wrist and not
all at the wrist, and what a thigh is turned about its own line likewise from
the knee to the hip. Riggers do it with helpers: bones that go with the long
bone, each turned by a larger part of the twist than the one before it.

**What it does to the skin.** Lines straight up through a closed skin, a
fixed way apart, go in and come out. Between going in and coming out they are
in the body once, and where the skin has gone through itself, twice. That
gives the room the body takes, the room it takes twice, and whether a bone is
still inside.

**A cut across it.** A tail that lay bent and leaning is read from cuts: which
way each cut is longest, and where its middle is so high up that way.

The module knows of no animal and reads no file.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from .simm import Array

Whole = NDArray[np.int64]
Flags = NDArray[np.bool_]
# How near the shares are settled, as a share of what is left to settle.
SETTLED = 1e-6
# How many bones or moments are worked on at once.
WORKERS = 4
# Where the lines up through a skin stand between the corners of its box, in steps, so that none runs along a wall of a box that stands square.
ASIDE = (0.5137, 0.4871)


def halved(faces: Whole) -> Whole:
    """Four-cornered faces as triangles, the first halves and then the second."""
    out: Whole = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
    return out


def volume(points: Array, faces: Whole) -> float:
    """The room inside a closed surface of triangles that faces outwards."""
    a, b, c = (points[faces[:, n]] for n in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


# The shares.


@dataclass(frozen=True)
class Flesh:
    """A body in cubes: where the first one's middle is, their side, which part of the body each belongs to or none, which parts are joined, each cube's row, and the rows of shares."""

    low: Array
    cell: float
    part: Whole
    joined: Flags
    row: Whole
    shares: Array


def spread(low: Array, cell: float, part: Whole, joined: Flags, holder: Whole, many: int) -> Flesh:
    """Fill a body with shares. `part` is less than nothing outside the body, and `holder` is so where there is no bone. A cube that no bone can be reached from gets no share."""
    inside = part >= 0
    row = np.full(part.shape, -1, dtype=np.int64)
    row[inside] = np.arange(int(inside.sum()))
    ones, others = [], []
    for way in range(3):
        at, of = np.moveaxis(row, way, 0), np.moveaxis(part, way, 0)
        one, other, first, second = at[:-1].ravel(), at[1:].ravel(), of[:-1].ravel(), of[1:].ravel()
        meet = (one >= 0) & (other >= 0)
        meet[meet] = joined[first[meet], second[meet]]
        ones += [one[meet], other[meet]]
        others += [other[meet], one[meet]]
    count = int(inside.sum())
    a, b = np.concatenate(ones), np.concatenate(others)
    beside = coo_matrix((np.ones(len(a)), (a, b)), shape=(count, count)).tocsr()
    own = holder[inside]
    held = own >= 0
    _, piece = connected_components(beside, directed=False)
    free = ~held & np.isin(piece, np.unique(piece[held]))
    shares = np.zeros((count, many))
    shares[np.flatnonzero(held), own[held]] = 1.0
    if free.any():
        settle = (diags(np.asarray(beside.sum(axis=1)).ravel()) - beside).tocsr()[free]
        within, given = settle[:, free], beside[free][:, held]
        ease = diags(1.0 / within.diagonal())

        def settled(k: int) -> Array:
            found, left = cg(within, given @ (own[held] == k).astype(float), rtol=SETTLED, M=ease)
            if left:
                raise ValueError(f"the shares of bone {k} did not settle")
            out: Array = np.clip(found, 0.0, 1.0)
            return out

        # Each bone's shares settle by themselves, so some are settled at once.
        with ThreadPoolExecutor(WORKERS) as pool:
            for k, found in enumerate(pool.map(settled, range(many))):
                shares[free, k] = found
        shares[free] /= shares[free].sum(axis=1, keepdims=True)
    return Flesh(low, cell, part, joined, row, shares)


def taken(flesh: Flesh, points: Array, part: Whole) -> Array:
    """The shares at places of the skin, from the cubes round each that belong to a part joined to its own, or from the nearest such cube if there is none."""
    at = (points - flesh.low) / flesh.cell
    first = np.floor(at).astype(np.int64)
    over = at - first
    most = np.array(flesh.part.shape) - 1
    out, whole = np.zeros((len(points), flesh.shares.shape[1])), np.zeros(len(points))
    fed = flesh.shares.sum(axis=1) > 0.5
    for corner in np.ndindex(2, 2, 2):
        cube = first + corner
        there = ((cube >= 0) & (cube <= most)).all(axis=1)
        cube = np.clip(cube, 0, most)
        row, of = flesh.row[tuple(cube.T)], flesh.part[tuple(cube.T)]
        good = there & (row >= 0)
        good[good] = fed[row[good]] & flesh.joined[part[good], of[good]]
        weight = np.prod(np.where(np.array(corner) == 1, over, 1.0 - over), axis=1)
        out[good] += weight[good, None] * flesh.shares[row[good]]
        whole[good] += weight[good]
    bare = whole < 1e-6
    if bare.any():
        cubes = np.argwhere(flesh.row >= 0)
        of = flesh.part[tuple(cubes.T)]
        for one in np.unique(part[bare]):
            mine, near = np.flatnonzero(bare & (part == one)), np.flatnonzero(fed & flesh.joined[one][of])
            _, which = cKDTree(cubes[near]).query(at[mine])
            out[mine], whole[mine] = flesh.shares[near[which]], 1.0
    return out / whole[:, None]


def fewest(shares: Array, keep: int) -> Array:
    """The same shares with only so many of the largest kept at each place, and made to add up to one again."""
    # Of shares that are the same, the first ones are kept.
    order = np.argsort(-shares, axis=1, kind="stable")[:, :keep]
    out = np.zeros_like(shares)
    np.put_along_axis(out, order, np.take_along_axis(shares, order, axis=1), axis=1)
    whole: Array = out / out.sum(axis=1, keepdims=True)
    return whole


# The other way of carrying. The plain one is `skinned` of `skin.py`.


def quaternion(turn: Array) -> Array:
    """A turn as four numbers, the first of them the largest part of a turn of nothing."""
    # The largest of the four is found first, so that no small number is divided by.
    trace = float(np.trace(turn))
    four = np.array([trace, turn[0, 0], turn[1, 1], turn[2, 2]])
    k = int(np.argmax(four))
    if k == 0:
        out = np.array([1.0 + trace, turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
    else:
        i = k - 1
        j, n = (i + 1) % 3, (i + 2) % 3
        out = np.zeros(4)
        out[0], out[1 + i] = turn[n, j] - turn[j, n], 1.0 + 2.0 * turn[i, i] - trace
        out[1 + j], out[1 + n] = turn[j, i] + turn[i, j], turn[n, i] + turn[i, n]
    whole: Array = out / np.linalg.norm(out)
    return whole


def times(one: Array, other: Array) -> Array:
    """Quaternions one after another, the second first."""
    a, u, b, v = one[..., :1], one[..., 1:], other[..., :1], other[..., 1:]
    return np.concatenate([a * b - (u * v).sum(axis=-1, keepdims=True), a * v + b * u + np.cross(u, v)], axis=-1)


def dual(points: Array, shares: Array, matrices: Array) -> Array:
    """Where the skin goes when the bones' turns and slides are mixed as dual quaternions. Each bone's turn is told the way round that is nearer the turn of the bone with the most hold of the place."""
    turns = np.array([quaternion(one[:3, :3]) for one in matrices])
    slides = 0.5 * times(np.concatenate([np.zeros((len(matrices), 1)), matrices[:, :3, 3]], axis=1), turns)
    way = np.where(turns @ turns.T < 0.0, -1.0, 1.0)[shares.argmax(axis=1)] * shares
    real, other = way @ turns, way @ slides
    long = np.linalg.norm(real, axis=1, keepdims=True)
    real, other = real / long, other / long
    a, u, b, v = real[:, :1], real[:, 1:], other[:, :1], other[:, 1:]
    out: Array = points + 2.0 * np.cross(u, np.cross(u, points) + a * points) + 2.0 * (a * v - b * u + np.cross(u, v))
    return out


def twist(turns: Array, axis: Array) -> Array:
    """How many degrees each of a run of turns goes round an axis, once what tips the axis is taken out of it. It is told on from one turn to the next, so that it never jumps."""
    four = np.array([quaternion(one) for one in turns])
    out: Array = np.degrees(np.unwrap(2.0 * np.arctan2(four[:, 1:] @ axis, four[:, 0])))
    return out - 360.0 * np.rint(np.median(out) / 360.0)


def about(axis: Array, angle: float) -> Array:
    """The turn by so many degrees round an axis of length one."""
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    out: Array = np.eye(3) + np.sin(np.radians(angle)) * skew + (1.0 - np.cos(np.radians(angle))) * skew @ skew
    return out


def strung(shares: Array, bone: int, along: Array, helpers: int) -> Array:
    """The shares with one bone's hold strung out over so many helpers, whose columns are put last. `along` is how far along the bone each place is, from none to all: the bone itself holds its near end and the last helper its far end."""
    at = np.clip(along, 0.0, 1.0) * helpers
    out = np.concatenate([shares, np.zeros((len(shares), helpers))], axis=1)
    order = np.array([bone, *range(shares.shape[1], shares.shape[1] + helpers)])
    first = np.minimum(np.floor(at).astype(np.int64), helpers - 1)
    row, own = np.arange(len(shares)), shares[:, bone]
    out[:, bone] = 0.0
    out[row, order[first]] = own * (1.0 - (at - first))
    out[row, order[first + 1]] = own * (at - first)
    return out


# What it does to the skin.


def girth(points: Array) -> float:
    """How far a ring of places is from its own middle."""
    return float(np.linalg.norm(points - points.mean(axis=0), axis=1).mean())


@dataclass(frozen=True)
class Lines:
    """Lines straight up through a closed skin: where the first stands, how far apart they are, and for every crossing, lowest first on each line, its line, its height and how many times the body is there just above it."""

    low: Array
    apart: float
    line: Whole
    high: Array
    times: Whole

    def room(self, least: int) -> float:
        """How much room the skin goes round at least so many times."""
        same = self.line[1:] == self.line[:-1]
        long = np.where(same, self.high[1:] - self.high[:-1], 0.0)
        return float(long[self.times[:-1] >= least].sum() * self.apart**2)

    def within(self, points: Array) -> Whole:
        """How many times the skin goes round each point, as the line nearest it finds."""
        at = np.rint((points[:, [0, 2]] - self.low) / self.apart).astype(np.int64)
        own = at[:, 0] * WIDE + at[:, 1]
        # Crossings and points in one order, by line and then by height.
        order = np.lexsort((np.concatenate([self.high, points[:, 1]]), np.concatenate([self.line, own])))
        place = np.empty(len(order), dtype=np.int64)
        place[order] = np.arange(len(order))
        crossing = order < len(self.high)
        before = np.cumsum(crossing)[place[len(self.high) :]] - 1
        good = (before >= 0) & (self.line[np.maximum(before, 0)] == own)
        return np.where(good, self.times[np.maximum(before, 0)], 0)


# More lines than any one row of them holds.
WIDE = 1 << 20


def lines(points: Array, faces: Whole, apart: float) -> Lines:
    """Stand lines up through a closed skin of triangles that faces outwards. The second axis is up."""
    low = points[:, [0, 2]].min(axis=0) - apart * np.array(ASIDE)
    flat, high = (points[:, [0, 2]][faces] - low) / apart, points[:, 1][faces]
    first, last = np.ceil(flat.min(axis=1)).astype(np.int64), np.floor(flat.max(axis=1)).astype(np.int64)
    wide = np.maximum(last - first + 1, 0)
    count = wide.prod(axis=1)
    which = np.repeat(np.arange(len(faces)), count)
    step = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    at = np.stack([first[which, 0] + step // wide[which, 1], first[which, 1] + step % wide[which, 1]], axis=1)
    a, b, c = (flat[which, n] - at for n in range(3))

    def cross(one: Array, other: Array) -> Array:
        out: Array = one[:, 0] * other[:, 1] - one[:, 1] * other[:, 0]
        return out

    parts = np.stack([cross(b, c), cross(c, a), cross(a, b)], axis=1)
    through = (parts > 0).all(axis=1) | (parts < 0).all(axis=1)
    which, at, parts = which[through], at[through], parts[through]
    whole = parts.sum(axis=1)
    height = (parts * high[which]).sum(axis=1) / whole
    line = at[:, 0] * WIDE + at[:, 1]
    order = np.lexsort((height, line))
    # Seen from above with the third axis to the right of the first, a face that looks down goes round one way and is where a line goes in.
    goes = np.where(whole[order] > 0, 1, -1)
    return Lines(low, apart, line[order], height[order], np.cumsum(goes))


def stretch(points: Array, moved: Array, faces: Whole) -> tuple[Array, Array, Array]:
    """For each triangle its size at rest, and how many times as long it has become the way it grew most and the way it grew least."""
    one, two = points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
    long = np.linalg.norm(one, axis=1)
    size = np.linalg.norm(np.cross(one, two), axis=1)
    good = (long > 0) & (size > 0)
    along, up = np.divide((one * two).sum(axis=1), long, where=good, out=np.zeros(len(long))), np.divide(size, long, where=good, out=np.ones(len(long)))
    new, other = moved[faces[:, 1]] - moved[faces[:, 0]], moved[faces[:, 2]] - moved[faces[:, 0]]
    first = new / np.where(good, long, 1.0)[:, None]
    second = (other - along[:, None] * first) / up[:, None]
    a, b, c = (first**2).sum(axis=1), (first * second).sum(axis=1), (second**2).sum(axis=1)
    middle, half = 0.5 * (a + c), np.sqrt(0.25 * (a - c) ** 2 + b**2)
    return np.where(good, 0.5 * size, 0.0), np.sqrt(middle + half), np.sqrt(np.maximum(middle - half, 0.0))


def share_over(values: Array, weights: Array, least: float) -> float:
    """What share of the weight has a value over so much."""
    return float(weights[values > least].sum() / weights.sum())


# A cut across a long part of it, such as a tail.


def outline(points: Array, faces: NDArray[np.int64], at: float) -> Array:
    """A closed surface cut across its third axis: every triangle's own piece of the cut, begun and ended so that they run one way round."""
    over = points[faces][:, :, 2] >= at
    hit = faces[over.any(axis=1) & ~over.all(axis=1)]
    if not len(hit):
        raise ValueError(f"nothing is cut at {at}")
    here, there = points[hit], points[np.roll(hit, -1, axis=1)]
    low, high = here[:, :, 2] >= at, there[:, :, 2] >= at
    with np.errstate(divide="ignore", invalid="ignore"):
        crossed = here + ((at - here[:, :, 2]) / (there[:, :, 2] - here[:, :, 2]))[:, :, None] * (there - here)
    rows = np.arange(len(hit))
    return np.stack([crossed[rows, np.argmax(~low & high, axis=1)], crossed[rows, np.argmax(low & ~high, axis=1)]], axis=1)[:, :, :2]


def lean(edges: Array, near: float = 0.0) -> tuple[float, float]:
    """How far a cut leans from its second axis towards its first, in degrees, and how much longer it is that way than across. Of its two ways it is the one nearer to a lean of `near`."""
    middle = edges.mean(axis=(0, 1))
    one, two = edges[:, 0] - middle, edges[:, 1] - middle
    twice = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
    area = twice.sum() / 2.0
    heart = (twice[:, None] * (one + two)).sum(axis=0) / (6.0 * area)
    both = one + two
    spread = np.einsum("n,nij->ij", twice, np.einsum("ni,nj->nij", one, one) + np.einsum("ni,nj->nij", two, two) + np.einsum("ni,nj->nij", both, both)) / (24.0 * area) - np.outer(heart, heart)
    size, ways = np.linalg.eigh(spread)
    asked = np.array([np.sin(np.radians(near)), np.cos(np.radians(near))])
    up = int(np.argmax(np.abs(asked @ ways)))
    way = ways[:, up] * np.sign(asked @ ways[:, up])
    return float(np.degrees(np.arctan2(way[0], way[1]))), float(np.sqrt(size[up] / size[1 - up]))


def midway(edges: Array, angle: float, high: float) -> Array:
    """The middle of a cut from side to side, so high in it, both as it leans."""
    up = np.array([np.sin(np.radians(angle)), np.cos(np.radians(angle))])
    across = np.array([up[1], -up[0]])
    level = edges @ up
    at = level.min() + high * (level.max() - level.min())
    hit = (level[:, 0] < at) != (level[:, 1] < at)
    share = (at - level[hit, 0]) / (level[hit, 1] - level[hit, 0])
    side = (edges[hit, 0] + share[:, None] * (edges[hit, 1] - edges[hit, 0])) @ across
    out: Array = at * up + 0.5 * (side.min() + side.max()) * across
    return out
