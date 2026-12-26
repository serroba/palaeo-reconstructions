"""How far two triangles pass through each other: the arithmetic of `tools/crossing_depth.py`.

The motion check asks Blender which triangles of a skin cross, and
counts the pairs. A pair is counted the same whether one triangle goes
through the middle of the other or only grazes its rim, so a count
cannot say which pairs a hair's breadth would undo. This says how long
the line is that two crossing triangles share. No Blender in it.

Two triangles that do not lie in one plane meet, if they meet, along a
piece of the straight line in which their two planes meet. Each
triangle cuts that line in an interval, and what the two intervals have
in common is what the triangles share. That is the interval test of
Möller (1997), *A fast triangle-triangle intersection test*, Journal of
Graphics Tools 2(2), 25–30, used here for the length of what is shared
and not only for whether anything is.

`shared` gives that length for each of many pairs, and says which pairs
lie in one plane, where the test does not apply and no length is given.
`leaning` is the angle between the planes of each pair. `grazing` says
how many of some lengths are shorter than each of some floors, and
`agreeing` sets two lists of pairs beside each other once every pair
shorter than a floor is left out of both. `corners_shared` counts the
corners two triangles have in common, and `sharing_one_corner` lists
every pair of a skin's triangles that have just one, which are few
enough to read one by one where a search has missed some.

`standing_off` says how near a pair comes to not being one: the least
distance from a corner the two do not have in common to the plane of
the other triangle. Two triangles on one corner cross only while both
stand astride the other's plane, so that distance is how far a corner
must move for the crossing to be gone, or to come.

`side_along_side` says whether two triangles on one corner touch along a
side: the least sine of the angle between a side of one from the corner
in common and a side of the other from it, where the two run the same
way. A skin whose point sits part of the way along a side of its
neighbour has such pairs. They share that side's length as a line and
pass through nothing.

`heights_in_singles` and `lost_on_a_corner` are the one piece of
arithmetic in Blender's own test of two triangles that settles whether
its search finds a pair on a corner, written here from a reading of
that test and not copied from it: the height of a corner off the other
triangle's plane, which Blender takes through that triangle's second
corner, works in doubles and rounds to a single. The corner in common
lies in both planes, so its height is whatever the rounding leaves.
Where that is exactly nothing and the corner is second in its own
triangle's list, the test as read gives that triangle no length along
the line the two share, and so no pair. The crossing study asks
Blender's search itself whether that is what it does.

`crossings` is the count the crossing study sets beside Blender's: the
search below for triangles with no corner in common, and every two with
one read for themselves. `pairs_by_the_lengths` is that count with a
floor, and `set_beside` follows two counts through the same frames.

`boxes_touching` and `crossing_apart` are a search of a whole skin that
asks no tree: the triangles' boxes are sorted along the axis they
spread farthest on and swept in that order, which collision detection
calls sweep and prune, and every pair whose boxes touch is read by the
interval test. It is slower than a tree and has nothing to tune.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Faces = npt.NDArray[np.int64]
Pairs = npt.NDArray[np.int64]
Marked = npt.NDArray[np.bool_]

# Two planes are taken to be one where the sine of the angle between them is under this: a millionth of a degree.
FLAT = 2e-8
EDGES = ((0, 1), (1, 2), (2, 0))


def _normals(triangles: Array) -> Array:
    out: Array = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return out


def _interval(heights: Array, along: Array) -> tuple[Array, Array]:
    """Where each triangle cuts the line its plane shares with another: the least and the most place along it.

    `heights` is how far each corner stands off the other plane, with its
    sign, and `along` is each corner's place along the line. A side whose
    ends stand on opposite sides of the plane cuts it once, and a corner
    that stands on the plane is itself a cut. A triangle that does not
    reach the plane gives an interval that is empty: least above most.
    """
    cuts: list[tuple[Marked, Array]] = []
    for first, second in EDGES:
        a, b = heights[:, first], heights[:, second]
        through: Marked = a * b < 0
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(through, a / (a - b), 0.0)
        cuts.append((through, along[:, first] + (along[:, second] - along[:, first]) * share))
    cuts.extend((heights[:, corner] == 0, along[:, corner]) for corner in range(3))
    places: Array = np.stack([where for _, where in cuts]).astype(np.float64)
    valid: Marked = np.stack([cut for cut, _ in cuts]).astype(np.bool_)
    least: Array = np.where(valid, places, np.inf).min(axis=0)
    most: Array = np.where(valid, places, -np.inf).max(axis=0)
    return least, most


def shared(one: Array, other: Array) -> tuple[Array, Marked]:
    """For each pair of triangles, the length of the line they share, and whether they lie in one plane.

    `one` and `other` hold a triangle each for every pair, three corners
    of three numbers. Triangles that do not meet share nothing, and so do
    two that only touch at a point. A pair in one plane is marked and
    given no length, whether or not the two overlap there: what they
    share is then an area and not a line. A triangle with no area has
    no plane, and is given nothing and not marked.
    """
    one, other = np.asarray(one, dtype=np.float64).reshape(-1, 3, 3), np.asarray(other, dtype=np.float64).reshape(-1, 3, 3)
    if len(one) != len(other):
        raise ValueError("a pair needs a triangle from each list")
    mine, theirs = _normals(one), _normals(other)
    size = np.linalg.norm(mine, axis=1) * np.linalg.norm(theirs, axis=1)
    line = np.cross(mine, theirs)
    steep = np.linalg.norm(line, axis=1)
    whole = size > 0
    level = whole & (steep <= FLAT * size)
    # How far each corner of one stands off the plane of the other.
    off_theirs = np.einsum("nci,ni->nc", one - other[:, :1], theirs)
    off_mine = np.einsum("nci,ni->nc", other - one[:, :1], mine)
    start, end = _interval(off_theirs, np.einsum("nci,ni->nc", one, line))
    begin, finish = _interval(off_mine, np.einsum("nci,ni->nc", other, line))
    with np.errstate(divide="ignore", invalid="ignore"):
        length = (np.minimum(end, finish) - np.maximum(start, begin)) / steep
    crossing = whole & ~level & np.isfinite(length) & (length > 0)
    out: Array = np.where(crossing, length, 0.0)
    # Planes that are level with each other and apart never meet: only those with a corner in the other's plane are one plane.
    reach = np.sqrt(np.maximum(np.einsum("ni,ni->n", mine, mine), 1e-300))
    span = np.maximum(np.abs(one - one[:, :1]).max(axis=(1, 2)), np.abs(other - other[:, :1]).max(axis=(1, 2)))
    with np.errstate(divide="ignore", invalid="ignore"):
        apart = np.abs(off_mine).min(axis=1) / reach
    flat: Marked = level & (apart <= FLAT * np.maximum(span, 1e-300))
    return out, flat


def leaning(one: Array, other: Array) -> Array:
    """The angle between the planes of each pair of triangles, in degrees from 0 to 90. A triangle with no area gives 90."""
    mine, theirs = _normals(np.asarray(one, dtype=np.float64).reshape(-1, 3, 3)), _normals(np.asarray(other, dtype=np.float64).reshape(-1, 3, 3))
    size = np.linalg.norm(mine, axis=1) * np.linalg.norm(theirs, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sine = np.where(size > 0, np.linalg.norm(np.cross(mine, theirs), axis=1) / size, 1.0)
        cosine = np.where(size > 0, np.abs(np.einsum("ni,ni->n", mine, theirs)) / size, 0.0)
    out: Array = np.degrees(np.arctan2(sine, cosine))
    return out


def corners_shared(corners: Faces, pairs: Pairs) -> Faces:
    """How many corners the two triangles of each pair have in common: 0 to 3. `corners` gives each triangle's three."""
    found = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if not len(found):
        return np.zeros(0, dtype=np.int64)
    a, b = np.asarray(corners, dtype=np.int64)[found[:, 0]], np.asarray(corners, dtype=np.int64)[found[:, 1]]
    out: Faces = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1).astype(np.int64)
    return out


def standing_off(points: Array, corners: Faces, pairs: Pairs) -> Array:
    """For each pair, the least distance from a corner the two triangles do not have in common to the plane of the other triangle.

    `points` are the skin's places and `corners` each triangle's three.
    Both triangles are asked, and the nearer corner of the four, five or
    six answers. A triangle with no area has no plane, and nothing is
    asked of it: a pair of two such gives infinity.
    """
    found = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if not len(found):
        return np.zeros(0)
    spots, three = np.asarray(points, dtype=np.float64), np.asarray(corners, dtype=np.int64)
    mine_at, theirs_at = three[found[:, 0]], three[found[:, 1]]
    one, other = spots[mine_at], spots[theirs_at]
    out: Array = np.full(len(found), np.inf)
    for this, that, this_at, that_at in ((one, other, mine_at, theirs_at), (other, one, theirs_at, mine_at)):
        normal = _normals(that)
        size = np.linalg.norm(normal, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            off = np.abs(np.einsum("nci,ni->nc", this - that[:, :1], normal)) / size[:, None]
        common = (this_at[:, :, None] == that_at[:, None, :]).any(axis=2)
        out = np.minimum(out, np.where(common | ~np.isfinite(off), np.inf, off).min(axis=1))
    return out


def side_along_side(points: Array, corners: Faces, pairs: Pairs) -> Array:
    """For each pair with one corner in common, the least sine of the angle between a side of one triangle from that corner and a side of the other from it.

    Only two sides that run the same way from the corner are compared:
    two that run opposite ways touch at the corner alone. A pair with no
    such two sides, or with other than one corner in common, or with a
    side of no length at the corner, gives infinity.
    """
    found = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if not len(found):
        return np.zeros(0)
    spots, three = np.asarray(points, dtype=np.float64), np.asarray(corners, dtype=np.int64)
    mine_at, theirs_at = three[found[:, 0]], three[found[:, 1]]
    same = mine_at[:, :, None] == theirs_at[:, None, :]
    one_in_common = same.sum(axis=(1, 2)) == 1
    here, there = same.any(axis=2).argmax(axis=1), same.any(axis=1).argmax(axis=1)
    rows = np.arange(len(found))
    corner = spots[mine_at[rows, here]]
    out: Array = np.full(len(found), np.inf)
    for step in (1, 2):
        for stride in (1, 2):
            mine, theirs = spots[mine_at[rows, (here + step) % 3]] - corner, spots[theirs_at[rows, (there + stride) % 3]] - corner
            long = np.linalg.norm(mine, axis=1) * np.linalg.norm(theirs, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                sine = np.linalg.norm(np.cross(mine, theirs), axis=1) / long
            the_same_way = (np.einsum("ni,ni->n", mine, theirs) > 0) & (long > 0)
            out = np.minimum(out, np.where(the_same_way, sine, np.inf))
    return np.where(one_in_common, out, np.inf)


def heights_in_singles(planes: Array, points: Array) -> Array:
    """The height of each point off its triangle's plane as Blender's test of two triangles works it out, which is not a distance.

    `planes` are n triangles of three corners and `points` n places.
    The plane is taken through the triangle's second corner. Its normal
    is the cross product of the sides from that corner to the first and
    to the third, and the height is the point's dot product with the
    normal less the second corner's. Positions are singles, the sums are
    done in doubles in the order written below, and the answer is
    rounded to a single. It is scaled by twice the triangle's area, so
    only its sign and whether it is exactly nothing mean anything. The
    second corner itself always gives exactly nothing. Another corner of
    the triangle gives what the rounding leaves, which may be nothing.
    """
    flat = np.asarray(planes, dtype=np.float32).astype(np.float64)
    spots = np.asarray(points, dtype=np.float32).astype(np.float64)
    second = flat[:, 1]
    ba, bc = flat[:, 0] - second, flat[:, 2] - second
    across = (ba[:, 1] * bc[:, 2] - ba[:, 2] * bc[:, 1], ba[:, 2] * bc[:, 0] - ba[:, 0] * bc[:, 2], ba[:, 0] * bc[:, 1] - ba[:, 1] * bc[:, 0])
    less = -(across[0] * second[:, 0] + across[1] * second[:, 1] + across[2] * second[:, 2])
    out: Array = ((across[0] * spots[:, 0] + across[1] * spots[:, 1] + across[2] * spots[:, 2]) + less).astype(np.float32)
    return out


def lost_on_a_corner(one: Array, other: Array, at_one: Faces, at_other: Faces) -> Marked:
    """Whether Blender's test, as read, gives a triangle no length along the line two triangles on one corner share.

    `one` and `other` are n triangles each, as their corners are listed,
    and `at_one` and `at_other` say where the corner in common stands in
    each list: 0, 1 or 2. A triangle is given no length where that
    corner is second in its list and its height off the other triangle's
    plane, by `heights_in_singles`, is exactly nothing. Second in both
    lists it always is, since each plane is taken through it.
    """
    mine, theirs = np.asarray(one, dtype=np.float64), np.asarray(other, dtype=np.float64)
    here, there = np.asarray(at_one, dtype=np.int64), np.asarray(at_other, dtype=np.int64)
    rows = np.arange(len(mine))
    common = mine[rows, here] if len(mine) else np.zeros((0, 3))
    out: Marked = ((here == 1) & (heights_in_singles(theirs, common) == 0)) | ((there == 1) & (heights_in_singles(mine, common) == 0))
    return out


def sharing_one_corner(corners: Faces) -> Pairs:
    """Every pair of triangles that have just one corner in common, the lower first, in order.

    `corners` gives each triangle's three. A triangle with two corners
    in one place is in no pair.
    """
    three = np.asarray(corners, dtype=np.int64).reshape(-1, 3)
    whole = (three[:, 0] != three[:, 1]) & (three[:, 1] != three[:, 2]) & (three[:, 0] != three[:, 2])
    faces = np.flatnonzero(whole)
    if not len(faces):
        return np.zeros((0, 2), dtype=np.int64)
    at = np.repeat(faces, 3)
    where = three[faces].reshape(-1)
    order = np.argsort(where, kind="stable")
    at, where = at[order], where[order]
    starts = np.flatnonzero(np.r_[True, where[1:] != where[:-1]])
    ends = np.r_[starts[1:], len(where)]
    found = []
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        if end - start > 1:
            group = at[start:end]
            first, second = np.triu_indices(len(group), k=1)
            found.append(np.stack([group[first], group[second]], axis=1))
    if not found:
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.unique(np.sort(np.concatenate(found), axis=1), axis=0)
    out: Pairs = pairs[corners_shared(three, pairs) == 1]
    return out


def boxes_touching(low: Array, high: Array, most: int = 20_000_000) -> Pairs:
    """Every pair of boxes that touch, the lower-numbered first, in order.

    `low` and `high` give each box's least and most corner. Two boxes
    that share only a face, a side or a corner touch. The boxes are
    sorted by where they begin along the axis they spread farthest on:
    a box can only touch those that begin before it ends, and of those
    the ones it also overlaps on the other two axes. `most` is how many
    pairs are held at once while that is asked.
    """
    low, high = np.asarray(low, dtype=np.float64).reshape(-1, 3), np.asarray(high, dtype=np.float64).reshape(-1, 3)
    if len(low) != len(high):
        raise ValueError("a box needs a least and a most corner")
    if (high < low).any():
        raise ValueError("a box's most corner is under its least")
    count = len(low)
    if count < 2:
        return np.zeros((0, 2), dtype=np.int64)
    axis = int(np.argmax(high.max(axis=0) - low.min(axis=0)))
    others = [other for other in range(3) if other != axis]
    order = np.argsort(low[:, axis], kind="stable")
    begin, end = low[order], high[order]
    # Sorted box i can touch sorted box j > i only if j begins at or before where i ends.
    reach = np.maximum(np.searchsorted(begin[:, axis], end[:, axis], side="right") - np.arange(count) - 1, 0)
    found = []
    start = 0
    while start < count:
        stop = start + max(1, int(np.searchsorted(np.cumsum(reach[start:]), most, side="right")))
        size = reach[start:stop]
        first = np.repeat(np.arange(start, stop), size)
        second = first + 1 + np.arange(int(size.sum())) - np.repeat(np.cumsum(size) - size, size)
        keep = np.ones(len(first), dtype=bool)
        for other in others:
            keep &= (begin[second, other] <= end[first, other]) & (begin[first, other] <= end[second, other])
        found.append(np.stack([order[first[keep]], order[second[keep]]], axis=1))
        start = stop
    pairs = np.sort(np.concatenate(found), axis=1)
    out: Pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    return out


def crossing_apart(points: Array, corners: Faces) -> tuple[Pairs, Array]:
    """Every pair of a skin's triangles with no corner in common that share a line, and the length each shares.

    `points` are the skin's places and `corners` each triangle's three.
    A triangle with two corners in one place is in no pair, and neither
    are two triangles in one plane. The pairs come the lower first, in
    order.
    """
    spots, three = np.asarray(points, dtype=np.float64).reshape(-1, 3), np.asarray(corners, dtype=np.int64).reshape(-1, 3)
    whole = np.flatnonzero((three[:, 0] != three[:, 1]) & (three[:, 1] != three[:, 2]) & (three[:, 0] != three[:, 2]))
    held = spots[three[whole]]
    pairs = whole[boxes_touching(held.min(axis=1), held.max(axis=1))]
    pairs = pairs[corners_shared(three, pairs) == 0]
    length, _ = shared(*of_pairs(spots, three, pairs))
    keep = length > 0
    found: Pairs = pairs[keep]
    lengths: Array = length[keep]
    return found, lengths


def crossings(points: Array, corners: Faces, on_a_corner: Pairs, floor: float) -> tuple[Pairs, Array]:
    """Every pair of a skin's triangles that pass through each other, counted by the lengths with no tree asked, and how far each stands from not being a pair.

    `points` are the skin's places, `corners` each triangle's three and
    `on_a_corner` every two triangles with just one corner in common,
    which `sharing_one_corner` gives once for a skin. Two triangles with
    no corner in common are a pair where they share a line. Two with one
    are a pair where they share more than `floor`. Two with two are
    never one. That is the rule of Blender's own search, which has
    `floor` as the square root of its setting.

    Beside each pair is a length a move of which could undo it: for a
    pair with no corner in common the length it shares, and for a pair
    on a corner how far its nearest far corner stands off the other
    triangle's plane. The pairs come the lower triangle first, in order.
    """
    if floor < 0:
        raise ValueError("a floor is a length, and cannot be less than nothing")
    spots, three = np.asarray(points, dtype=np.float64).reshape(-1, 3), np.asarray(corners, dtype=np.int64).reshape(-1, 3)
    apart, lengths = crossing_apart(spots, three)
    cornered = np.asarray(on_a_corner, dtype=np.int64).reshape(-1, 2)
    reach, _ = shared(*of_pairs(spots, three, cornered))
    cornered = cornered[reach > floor]
    both = np.sort(np.vstack([apart.reshape(-1, 2), cornered.reshape(-1, 2)]), axis=1)
    margin = np.concatenate([lengths, standing_off(spots, three, cornered)])
    order = np.lexsort((both[:, 1], both[:, 0]))
    found: Pairs = both[order]
    undone_by: Array = margin[order]
    return found, undone_by


def pairs_by_the_lengths(points: Array, corners: Faces, on_a_corner: Pairs, floor: float, least: float = 0.0) -> Pairs:
    """The pairs `crossings` finds, with those left out that a move of `least` could undo.

    With `least` above nothing, a pair with no corner in common is left
    out where it shares less than `least`, and a pair on a corner where a
    far corner stands nearer than `least` to the other triangle's plane.
    """
    if least < 0:
        raise ValueError("a floor is a length, and cannot be less than nothing")
    found, undone_by = crossings(points, corners, on_a_corner, floor)
    out: Pairs = found[undone_by >= least] if least > 0 else found
    return out


def set_beside(mine: Sequence[float], theirs: Sequence[float]) -> dict[str, float | int]:
    """Two counts followed through the same frames, set beside each other frame by frame.

    How much each adds up to, in how many frames mine is the larger and
    in how many the smaller, by how much at most either way, and the
    place of the first frame in which mine is largest.
    """
    here, there = np.asarray(mine, dtype=np.float64).reshape(-1), np.asarray(theirs, dtype=np.float64).reshape(-1)
    if not len(here) or len(here) != len(there):
        raise ValueError("two counts set beside each other must have the same frames, and at least one")
    more = here - there
    return {
        "frames": len(here),
        "mine": float(here.sum()),
        "theirs": float(there.sum()),
        "frames_with_more": int((more > 0).sum()),
        "frames_with_fewer": int((more < 0).sum()),
        "most_more_in_a_frame": float(max(more.max(), 0.0)),
        "most_fewer_in_a_frame": float(max(-more.min(), 0.0)),
        "most_of_mine_in_a_frame": float(here.max()),
        "at_most_of_mine": int(here.argmax()),
    }


def of_pairs(points: Array, corners: Faces, pairs: Pairs) -> tuple[Array, Array]:
    """The two triangles of each pair, as `shared` and `leaning` take them."""
    found = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    spots, three = np.asarray(points, dtype=np.float64), np.asarray(corners, dtype=np.int64)
    return spots[three[found[:, 0]]], spots[three[found[:, 1]]]


def grazing(lengths: Array, floors: Sequence[float]) -> dict[str, int]:
    """How many of some lengths are shorter than each floor. A length of nothing is shorter than any floor above nothing."""
    found = np.asarray(lengths, dtype=np.float64).reshape(-1)
    return {f"{floor:g}": int((found < floor).sum()) for floor in floors}


def keyed(pairs: Pairs, lengths: Array) -> dict[tuple[int, int], float]:
    """Each pair with its length, for looking one up."""
    found = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return {(int(a), int(b)): float(length) for (a, b), length in zip(found.tolist(), np.asarray(lengths, dtype=np.float64).reshape(-1).tolist(), strict=True)}


def agreeing(mine: Mapping[tuple[int, int], float], theirs: Mapping[tuple[int, int], float], floor: float) -> dict[str, int]:
    """Two skins' crossing pairs beside each other, with every pair that shares less than `floor` left out of both.

    Each skin gives its pairs with the length each shares in that skin.
    A pair is kept for a skin where its length there is at least the
    floor, and above nothing: with no floor every pair that shares a
    line is kept.
    """
    if floor < 0:
        raise ValueError("a floor is a length")
    here = {pair for pair, length in mine.items() if length >= floor and length > 0}
    there = {pair for pair, length in theirs.items() if length >= floor and length > 0}
    return {"mine": len(here), "theirs": len(there), "both": len(here & there), "only_mine": len(here - there), "only_theirs": len(there - here)}
