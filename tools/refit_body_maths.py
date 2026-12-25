"""The arithmetic of fitting a rigged model's widths to a skeleton and replanting its feet.

`refit_maths.py` makes a model's segments as long as a skeleton's. This
goes on from there. No Blender in it.

Widths. Two joints are brought sideways to the distance the skeleton has
between them. A trunk is made as narrow as still holds a solid drawn round
its bones: `reach` gives how far out a surface goes where a plane across
the body cuts it, for the skin and for the solid. A limb segment is a tube
of skin round a line of bones: it is narrowed evenly until the skin holds
a volume estimated from those bones. `under` measures that volume on the
skin itself, between the two joints that `between` picks out. A tube is
not made thinner than still covers its bones as well as it did: `worse`
says how much worse they are covered and `thinnest` finds that girth.

Feet. A leg with new lengths does not reach the ground at the old joint
angles. The foot is put back where it was, the hips are set at the height
that leaves each leg as nearly as straight as it was, and the thigh and
the shank are turned to meet at a knee that bends the way it did.

`tools/rex_body.py` measures the model and applies what these functions return.
"""

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
from refit_maths import golden

Array = npt.NDArray[np.float64]
Faces = npt.NDArray[np.int64]

# A leg is never drawn straighter than this share of its full length.
STRAIGHTEST = 0.995


def unit(direction: Array) -> Array:
    """One unit long, the same way."""
    length = float(np.linalg.norm(direction))
    if length <= 0:
        raise ValueError("a direction needs a length")
    return np.asarray(direction, dtype=np.float64) / length


def shaped(
    direction: Array, side: Array, along: float, sideways: float, other: float = 1.0
) -> Array:
    """The 3 by 3 that scales three ways at right angles to one another.

    By `along` in `direction`, by `sideways` in the part of `side` that is
    across it, and by `other` in what is left.
    """
    fore = unit(direction)
    across = np.asarray(side, dtype=np.float64) - float(np.dot(side, fore)) * fore
    if float(np.linalg.norm(across)) < 1e-9:
        raise ValueError("the side lies along the direction")
    across = unit(across)
    third = np.cross(fore, across)
    return (
        along * np.outer(fore, fore)
        + sideways * np.outer(across, across)
        + other * np.outer(third, third)
    )


def shared(lengths: Sequence[float], skeleton: float, scale: float) -> float:
    """One factor for a part measured on both sides: the one that fits their mean length.

    A rig's joints need not be mirror images inside skin that is. A factor
    for each side would then leave one side's skin smaller than the other's.
    """
    if not lengths or min(lengths) <= 0 or skeleton <= 0 or scale <= 0:
        raise ValueError("a part needs a length on each side")
    return skeleton / scale / (sum(lengths) / len(lengths))


def spaced(wanted: float, apart: Array) -> float:
    """How many times as far apart sideways two joints must be to lie `wanted` from each other.

    `apart` runs from one joint to the other and X is sideways. What they
    are apart along the body and in height is kept.
    """
    left = wanted**2 - float(apart[1]) ** 2 - float(apart[2]) ** 2
    if left <= 0 or apart[0] == 0:
        raise ValueError("the joints cannot be brought that close sideways")
    return float(np.sqrt(left)) / abs(float(apart[0]))


def widened(hull: float, estimate: float) -> float:
    """How many times wider a hull of bones is drawn to hold an estimated volume.

    Its length is kept, so the volume grows with the square of this. A
    hull is never drawn narrower than its bones.
    """
    if hull <= 0 or estimate <= 0:
        raise ValueError("a volume must be positive")
    return float(np.sqrt(max(estimate, hull) / hull))


def reach(points: Array, faces: Faces, at: float, along: int = 1, across: int = 0) -> float:
    """How far from the middle a surface goes where the plane `along` = `at` cuts it.

    The largest distance from zero on the `across` axis of any point of the
    cut. Nothing if the plane misses the surface.
    """
    far = 0.0
    for first, second in ((0, 1), (1, 2), (2, 0)):
        a, b = points[faces[:, first]], points[faces[:, second]]
        low, high = a[:, along] - at, b[:, along] - at
        crossing = (low * high <= 0) & (low != high)
        if not crossing.any():
            continue
        part = low[crossing] / (low[crossing] - high[crossing])
        cut = a[crossing, across] + part * (b[crossing, across] - a[crossing, across])
        far = max(far, float(np.abs(cut).max()))
    return far


def between(points: Array, faces: Faces, start: Array, direction: Array, length: float) -> npt.NDArray[np.bool_]:
    """Which triangles lie between two planes across a line: at its start and `length` along it.

    A triangle is placed by its middle.
    """
    way = unit(direction)
    middle = (points[faces[:, 0]] + points[faces[:, 1]] + points[faces[:, 2]]) / 3
    far = (middle - start) @ way
    return np.asarray((far >= 0) & (far <= length), dtype=np.bool_)


def girth(found: float, wanted: float) -> float:
    """How many times as thick a tube becomes to hold `wanted` where it holds `found`."""
    if found <= 0 or wanted <= 0:
        raise ValueError("a volume must be positive")
    return float(np.sqrt(wanted / found))


def worse(
    now: Sequence[tuple[float, float]],
    before: Sequence[tuple[float, float]],
    farther: float,
    more: float,
) -> float:
    """How much worse a skin covers some bones than it did, against what is allowed.

    `now` and `before` give for each side how far the bones stand out of
    the skin and what share of them does. One or more says that on some
    side they stand out farther by `farther`, or that `more` of them do.
    """
    if farther <= 0 or more <= 0 or not now:
        raise ValueError("something has to be allowed, and there has to be a side")
    return max(
        max((far - was_far) / farther, (share - was_share) / more)
        for (far, share), (was_far, was_share) in zip(now, before, strict=True)
    )


def thinnest(
    uncovered: Callable[[float], float], low: float, high: float, allowed: float, steps: int = 14
) -> float:
    """The least girth between `low` and `high` at which a skin leaves its bones uncovered by no more than `allowed`.

    `uncovered` says by how much at a girth, and must not grow as the girth
    does. `low` if that is already thick enough, and `high` if nothing up
    to it is.
    """
    if low >= high or uncovered(low) <= allowed:
        return low
    if uncovered(high) > allowed:
        return high
    for _ in range(steps):
        middle = (low + high) / 2
        if uncovered(middle) <= allowed:
            high = middle
        else:
            low = middle
    return high


def under(points: Array, faces: Faces, start: Array, direction: Array) -> float:
    """The volume between some outward triangles of a skin and a line.

    It is what lies under the triangles, measured straight out from the
    line: the space a closed tube round the line holds, between flat cuts
    across the line at the ends of the patch. For a patch that does not go
    all the way round, it is only the part of the tube under the patch.
    """
    if len(faces) == 0:
        return 0.0
    way = unit(direction)
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    out = ((a + b + c) / 3) - start
    out = out - np.outer(out @ way, way)
    # The flow of a field that points straight out from the line, through
    # each triangle. Half that field has one unit of spread everywhere.
    return float((np.cross(b - a, c - a) * out).sum()) / 4


def swing(start: Array, end: Array) -> Array:
    """The smallest turn that carries one direction onto another, as a 3 by 3."""
    a, b = unit(start), unit(end)
    axis = np.cross(a, b)
    sine, cosine = float(np.linalg.norm(axis)), float(np.dot(a, b))
    if sine < 1e-12:
        if cosine > 0:
            return np.eye(3)
        # Straight back: half a turn about any line across the direction.
        across = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
        across = unit(across)
        return 2 * np.outer(across, across) - np.eye(3)
    axis = axis / sine
    cross = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return np.eye(3) + sine * cross + (1 - cosine) * (cross @ cross)


def straightness(hip: Array, ankle: Array, first: float, second: float) -> float:
    """How far a hip is from its ankle, as a share of the thigh and shank laid end to end."""
    if first <= 0 or second <= 0:
        raise ValueError("a segment needs a length")
    return float(np.linalg.norm(np.asarray(ankle) - np.asarray(hip))) / (first + second)


def bent(hip: Array, ankle: Array, first: float, second: float, pole: Array) -> Array:
    """Where the knee lies for a thigh and a shank of set lengths between a hip and an ankle.

    The knee bends towards `pole`, a direction. A leg too short to reach
    is drawn straight towards the ankle, and one whose ankle is closer than
    its two segments allow is folded as far as it goes.
    """
    span = np.asarray(ankle, dtype=np.float64) - np.asarray(hip, dtype=np.float64)
    reach = float(np.linalg.norm(span))
    if reach <= 0:
        raise ValueError("the hip and the ankle are in the same place")
    line = span / reach
    reach = float(np.clip(reach, abs(first - second), first + second))
    part = (first**2 - second**2 + reach**2) / (2 * reach)
    out = np.asarray(pole, dtype=np.float64) - float(np.dot(pole, line)) * line
    rise = float(np.sqrt(max(first**2 - part**2, 0.0)))
    if rise > 0 and float(np.linalg.norm(out)) < 1e-12:
        raise ValueError("the knee has no side to bend to")
    return np.asarray(hip) + part * line + (rise * unit(out) if rise > 0 else 0.0)


def level(
    hips: Array,
    ankles: Array,
    lengths: Sequence[float],
    wanted: Sequence[float],
    up: Array,
    span: float,
) -> float:
    """How far up to move the hips so each leg is as nearly as straight as wanted.

    `hips` and `ankles` have a row for each leg, `lengths` the thigh and
    shank of each laid end to end, and `wanted` each leg's straightness.
    Looks within `span` either way. If a leg would then be straighter than
    `STRAIGHTEST`, the hips come down until none is.
    """

    def shares(rise: float) -> list[float]:
        return [
            float(np.linalg.norm(ankle - (hip + rise * up))) / length
            for hip, ankle, length in zip(hips, ankles, lengths, strict=True)
        ]

    def amiss(rise: float) -> float:
        return sum((a - b) ** 2 for a, b in zip(shares(rise), wanted, strict=True))

    rise, _ = golden(amiss, -span, span, 60)
    step = span / 2000
    while max(shares(rise)) > STRAIGHTEST and rise > -span:
        rise -= step
    return rise


def fitted(
    measure: Callable[[dict[str, float]], dict[str, float]],
    wanted: dict[str, float],
    power: dict[str, float],
    rounds: int = 12,
    near: float = 1e-4,
) -> tuple[dict[str, float], dict[str, float]]:
    """Factors that bring several measures of a shape to the values wanted.

    `measure` takes a factor for each name and returns what each then
    measures. A measure grows with its factor raised to `power`: 1 for a
    width, 2 for the volume of a tube made thicker. Each round corrects
    every factor by what its own measure still lacks. Returns the factors
    and the last measures.
    """
    factors = dict.fromkeys(wanted, 1.0)
    found = measure(factors)
    for _ in range(rounds):
        if all(abs(found[name] / wanted[name] - 1) <= near for name in wanted):
            break
        for name, value in wanted.items():
            if found[name] <= 0:
                raise ValueError(f"the {name} measures nothing")
            factors[name] *= (value / found[name]) ** (1 / power[name])
        found = measure(factors)
    return factors, found
