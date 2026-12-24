"""A closed solid lofted through rings drawn round one body region's bone hulls.

Published whole-body models of fossil animals place hoops round the skeleton
and loft a surface through them (Bates et al. 2009; Hutchinson et al. 2011).
There each hoop was sized by eye. Here a ring is the tightest polygon round
the cut through a region's bone hulls at its station, with a fixed number
of sides that face the way the bones' own flat faces do. The starting solid
therefore follows from the bones alone. A hypothesis is then one number for
the region: how far every ring is scaled about its own centre.

Each region is lofted on its own and stays a closed solid, as the published
volume method treats it. Neighbouring solids are not joined into one skin,
and where they pass through one another the published way of adding regions
up counts both in full.

Nothing here reads a file or needs Blender. The skeletons stand with X fore
and aft, Y up and Z across the body.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from bodyvolume import surface
from bodyvolume.surface import Array

# Regions published as pieces that lie side by side, such as toes. One ring
# round all of them would fill the gaps between, so they stay separate hulls.
LOOSE = ("Hand", "Pes")
# Sides of every ring, and about how many rings a region starts with.
CORNERS = 48
RINGS = 40
# Faces that look within SAME of one another across the axis count as one
# direction. Two neighbouring sides of a ring face at least LEAST apart.
SAME = math.radians(0.5)
LEAST = math.radians(1.0)
# Shares of a region's length. Piece ends closer together than NEAR are one
# station. A ring holds whatever the bones reach within THIN either side of
# it, so a piece's blunt end is held whole. Rings are added until the
# surface between two of them follows the bones to within FOLLOW, but never
# between two rings that are already within THIN of each other.
NEAR = 1e-6
THIN = 1e-4
FOLLOW = 2e-4


@dataclass(frozen=True)
class Solid:
    """A convex piece of bone hull, as its corners and the edges between them."""

    corners: Array
    edges: NDArray[np.int64]


@dataclass(frozen=True)
class Loft:
    """Rings along one region, low station first, before any hypothesis.

    A ring's corners go round anticlockwise seen from the high end of the
    axis. Every ring lies flat across the axis, and the sides of every ring
    face the same directions, so a corner of one ring answers to the same
    corner of the next.
    """

    axis: int
    stations: Array
    rings: Array
    centres: Array

    @property
    def across(self) -> tuple[int, int]:
        """The two directions a ring lies in, right-handed with the axis."""
        return (self.axis + 1) % 3, (self.axis + 2) % 3

    @property
    def sides(self) -> list[tuple[int, int, int, int]]:
        """The four-sided faces from each ring to the next, facing outward."""
        count, corners = self.rings.shape[:2]
        return [
            (
                low + k,
                low + (k + 1) % corners,
                low + corners + (k + 1) % corners,
                low + corners + k,
            )
            for low in range(0, (count - 1) * corners, corners)
            for k in range(corners)
        ]

    @property
    def caps(self) -> list[tuple[int, ...]]:
        """The face that closes the low end, then the one that closes the high end."""
        count, corners = self.rings.shape[:2]
        return [
            tuple(range(corners - 1, -1, -1)),
            tuple(range((count - 1) * corners, count * corners)),
        ]

    @property
    def faces(self) -> list[tuple[int, ...]]:
        """Every face of the closed solid: the sides, then the two caps."""
        return [*self.sides, *self.caps]


def solid(points: Array) -> Solid:
    """The convex hull of some points, ready to be cut."""
    hull = ConvexHull(points)
    place = np.full(len(points), -1, dtype=np.int64)
    place[hull.vertices] = np.arange(len(hull.vertices))
    corners = place[hull.simplices]
    edges = np.vstack([corners[:, (0, 1)], corners[:, (1, 2)], corners[:, (2, 0)]])
    return Solid(points[hull.vertices], np.unique(np.sort(edges, axis=1), axis=0))


def cut(piece: Solid, axis: int, station: float) -> Array:
    """The corners of the cut through a convex piece at one station.

    A station past either end of the piece gives no points. A station at the
    very end gives the corners that lie there.
    """
    side = piece.corners[:, axis] - station
    first, second = piece.edges[:, 0], piece.edges[:, 1]
    crosses = side[first] * side[second] < 0
    first, second = first[crosses], second[crosses]
    share = side[first] / (side[first] - side[second])
    met = piece.corners[first] + share[:, None] * (
        piece.corners[second] - piece.corners[first]
    )
    return np.vstack([piece.corners[side == 0], met])


def swept(piece: Solid, axis: int, low: float, high: float) -> Array:
    """The corners of the part of a convex piece that lies between two stations."""
    along = piece.corners[:, axis]
    return np.vstack(
        [
            piece.corners[(along >= low) & (along <= high)],
            cut(piece, axis, low),
            cut(piece, axis, high),
        ]
    )


def even(sides: int = CORNERS) -> Array:
    """Directions that divide a full turn evenly, as unit vectors going round."""
    angles = 2 * math.pi * (np.arange(sides) + 0.5) / sides
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def facing(pieces: Sequence[Array], axis: int, sides: int = CORNERS) -> Array:
    """The directions the sides of a region's rings face, as unit vectors going round.

    A full turn is divided into `sides` equal parts and each part gets one
    direction: the one that most of the bones' surface in that part faces,
    seen across the axis. A side of a ring then lies along a flat side of
    the cut, where evenly turned sides would stand off it. A part that no
    face looks into keeps its middle.
    """
    first, second = (axis + 1) % 3, (axis + 2) % 3
    turned, seen = [], []
    for piece in pieces:
        hull = ConvexHull(piece)
        a, b, c = (piece[hull.simplices[:, i]] for i in range(3))
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        flat = (hull.equations[:, :3] * area[:, None])[:, (first, second)]
        turned.append(np.arctan2(flat[:, 1], flat[:, 0]) % (2 * math.pi))
        # How much of the face shows from across the axis.
        seen.append(np.linalg.norm(flat, axis=1))
    angles, weights = np.concatenate(turned), np.concatenate(seen)
    part = 2 * math.pi / sides
    middles = (np.arange(sides) + 0.5) * part
    within = np.floor(angles / part).astype(np.int64) % sides
    chosen, weight = middles.copy(), np.zeros(sides)
    for k in range(sides):
        inside = (within == k) & (weights > 0)
        if not inside.any():
            continue
        # Measured from the middle of the part, so a full turn makes no jump.
        off = (angles[inside] - middles[k] + math.pi) % (2 * math.pi) - math.pi
        order = np.argsort(off)
        off, much = off[order], weights[inside][order]
        for same in np.split(
            np.arange(len(off)), np.nonzero(np.diff(off) > SAME)[0] + 1
        ):
            if much[same].sum() > weight[k]:
                weight[k] = much[same].sum()
                chosen[k] = middles[k] + (off[same] * much[same]).sum() / weight[k]
    # Two sides that face almost the same way would meet far from the bones.
    for k in range(sides):
        after = (k + 1) % sides
        if (chosen[after] - chosen[k]) % (2 * math.pi) < LEAST:
            lighter = k if weight[k] < weight[after] else after
            chosen[lighter] = middles[lighter]
    return np.stack([np.cos(chosen), np.sin(chosen)], axis=1)


def reach(flat: Array, outward: Array) -> Array:
    """How far some flat points reach in each of some directions."""
    found: Array = (flat @ outward.T).max(axis=0)
    return found


def polygon(reaches: Array, outward: Array) -> Array:
    """The polygon whose sides lie at the given reaches, for one ring or many.

    Each side lies on the line that just touches from one direction, and
    each corner is where two neighbouring lines meet. The corners depend on
    the reaches in proportion, so a ring halfway between two others has
    reaches halfway between theirs.
    """
    before = np.roll(np.arange(len(outward)), 1)
    lines = np.stack([outward[before], outward], axis=1)
    touch = np.stack([reaches[..., before], reaches], axis=-1)
    corners: Array = np.linalg.solve(lines, touch[..., None])[..., 0]
    return corners


def around(flat: Array, outward: Array) -> Array:
    """The tightest polygon with sides facing `outward` that holds some flat points.

    One point gives a ring that has shrunk onto it.
    """
    return polygon(reach(flat, outward), outward)


def middle(flat: Array) -> Array:
    """Centre of area of a flat polygon, or of its corners if it has no area."""
    x, y = flat[:, 0], flat[:, 1]
    next_x, next_y = np.roll(x, -1), np.roll(y, -1)
    cross = x * next_y - next_x * y
    area = float(cross.sum()) / 2
    size = float(np.ptp(flat, axis=0).max())
    if abs(area) <= 1e-12 * max(size * size, 1e-300):
        centre: Array = flat.mean(axis=0)
        return centre
    return np.array(
        [float(((x + next_x) * cross).sum()), float(((y + next_y) * cross).sum())]
    ) / (6 * area)


def loft(
    pieces: Sequence[Array], axis: int, rings: int = RINGS, sides: int = CORNERS
) -> Loft:
    """Rings round the bone hulls of one region, along one axis of its pose.

    The sides of the rings face as `facing` finds for these bones. A ring is
    set at every end of a published piece, and the stretches
    between are divided evenly into about `rings` steps in all. More rings
    are then added wherever the surface between two of them would leave the
    bones by more than FOLLOW of the region's length, which happens at the
    blunt ends of the published pieces. A gap between two pieces is bridged
    from the end of one to the start of the next.
    """
    hulls = [solid(piece) for piece in pieces]
    ends = [_span(hull, axis) for hull in hulls]
    low = min(end[0] for end in ends)
    high = max(end[1] for end in ends)
    length = high - low
    thin = THIN * length
    first, second = (axis + 1) % 3, (axis + 2) % 3
    outward = facing(pieces, axis, sides)

    def touching(station: float) -> Array:
        """Reaches of the bones within `thin` of a station, or NaN in a gap."""
        met = [
            swept(hull, axis, station - thin, station + thin)
            for hull, (a, b) in zip(hulls, ends, strict=True)
            if a - thin <= station <= b + thin
        ]
        if not met:
            return np.full(sides, np.nan)
        return reach(np.vstack(met)[:, (first, second)], outward)

    fixed = _apart(sorted({end for pair in ends for end in pair}), NEAR * length)
    step = length / rings
    stations = [
        float(station)
        for a, b in itertools.pairwise(fixed)
        for station in np.linspace(a, b, max(1, math.ceil((b - a) / step)), False)
    ] + [fixed[-1]]
    reaches = {station: touching(station) for station in stations}
    followed: set[tuple[float, float]] = set()
    while True:
        added = []
        for a, b in itertools.pairwise(stations):
            if b - a <= thin or (a, b) in followed:
                continue
            halfway = (a + b) / 2
            true = touching(halfway)
            off = np.abs(true - (reaches[a] + reaches[b]) / 2)
            if float(np.max(off[~np.isnan(off)], initial=0.0)) > FOLLOW * length:
                reaches[halfway] = true
                added.append(halfway)
            else:
                followed.add((a, b))
        if not added:
            break
        stations = sorted(stations + added)
    along = np.array(stations)
    table = np.array([reaches[station] for station in stations])
    # A station in a gap between pieces takes its ring from its neighbours.
    drawn = ~np.isnan(table[:, 0])
    for side in range(sides):
        table[:, side] = np.interp(along, along[drawn], table[drawn, side])
    flat = polygon(table, outward)
    placed = np.empty((len(along), sides, 3))
    placed[:, :, axis] = along[:, None]
    placed[:, :, first] = flat[:, :, 0]
    placed[:, :, second] = flat[:, :, 1]
    centres = np.empty((len(along), 3))
    centres[:, axis] = along
    centres[:, (first, second)] = [middle(ring) for ring in flat]
    return Loft(axis, along, placed, centres)


def _span(piece: Solid, axis: int) -> tuple[float, float]:
    along = piece.corners[:, axis]
    return float(along.min()), float(along.max())


def _apart(values: Sequence[float], least: float) -> list[float]:
    """Sorted values without any that lies within `least` of one already kept.

    The first and the last value are always kept.
    """
    out = [values[0]]
    for value in values[1:-1]:
        if value - out[-1] > least and values[-1] - value > least:
            out.append(value)
    return [*out, values[-1]] if len(values) > 1 else out


def shaped(body: Loft, scale: float = 1.0) -> Array:
    """Every ring corner after each ring is scaled about its own centre.

    A ring keeps its station, so the solid keeps its length and its volume
    goes with the square of the scale.
    """
    grow = np.ones(3)
    grow[list(body.across)] = scale
    centres = body.centres[:, None, :]
    moved: Array = (centres + (body.rings - centres) * grow).reshape(-1, 3)
    return moved


def fitted(body: Loft, target: float) -> float:
    """The scale at which a region's solid holds a target volume."""
    if target <= 0:
        raise ValueError("a target volume must be positive")
    return math.sqrt(target / surface.enclosed(shaped(body), body.faces))


def outside(body: Loft, points: Array, where: Array) -> Array:
    """How far each of some points lies outside a region's solid, 0 if inside.

    `points` are the solid's ring corners, as `shaped` returns them. The
    distance is measured in the plane across the axis through the point,
    against the cut through the solid's triangles there. A point beyond
    either end of the region is measured against that end's cap.
    """
    sides = body.rings.shape[1]
    rings = points.reshape(len(body.stations), sides, 3)
    first, second = body.across
    out = np.zeros(len(where))
    last = len(body.stations) - 2
    for row, point in enumerate(where):
        station = float(point[body.axis])
        slab = int(np.clip(np.searchsorted(body.stations, station) - 1, 0, last))
        low, high = body.stations[slab], body.stations[slab + 1]
        share = float(np.clip((station - low) / (high - low), 0.0, 1.0))
        on_edges = (1 - share) * rings[slab] + share * rings[slab + 1]
        # A side face is split from a corner of the low ring to the next
        # corner of the high ring.
        on_splits = (1 - share) * rings[slab] + share * np.roll(
            rings[slab + 1], -1, axis=0
        )
        outline = np.empty((2 * sides, 2))
        outline[0::2] = on_edges[:, (first, second)]
        outline[1::2] = on_splits[:, (first, second)]
        out[row] = _beyond(outline, point[[first, second]])
    return out


def _beyond(outline: Array, point: Array) -> float:
    """Distance from a flat point to a closed outline, 0 if the point is inside."""
    start, end = outline - point, np.roll(outline, -1, axis=0) - point
    rising = (start[:, 1] > 0) != (end[:, 1] > 0)
    span = np.where(rising, end[:, 1] - start[:, 1], 1.0)
    meets = start[:, 0] - start[:, 1] * (end[:, 0] - start[:, 0]) / span
    if int(np.count_nonzero(rising & (meets > 0))) % 2 == 1:
        return 0.0
    along = end - start
    length = np.einsum("ij,ij->i", along, along)
    share = np.clip(
        -np.einsum("ij,ij->i", start, along) / np.where(length > 0, length, 1.0),
        0.0,
        1.0,
    )
    nearest = start + share[:, None] * along
    return float(np.sqrt(np.einsum("ij,ij->i", nearest, nearest).min()))
