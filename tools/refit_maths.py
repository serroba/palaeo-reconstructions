"""The arithmetic of fitting a rigged model's lengths to a skeleton's. No Blender in it.

A model has no real size. One of its lengths, the trunk from hip to shoulder,
is matched to the skeleton's, which gives metres for one file unit. Every
other segment then gets a factor: how many times longer it must become for
its length at that scale to be the skeleton's.

A segment is made longer by stretching everything that follows its joint
along the line to the next joint. What is across that line keeps its size,
so a longer thigh is no thicker. A joint further out is carried along by
the stretches of the joints before it, and the skin follows each joint by
the share of it that the artist painted.

`tools/rex_refit.py` measures the model and applies what these functions return.
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

# Matched joint to joint on each side: `thigh.L` in the model, `thigh` in the skeleton.
SIDED = (
    "thigh",
    "shank",
    "metatarsus",
    "toe",
    "upper_arm",
    "forearm",
    "hand",
)
# A factor outside this range means a wrong measurement, not a proportion.
LEAST, MOST = 0.25, 4.0


def base(model_trunk: float, skeleton_trunk: float) -> float:
    """Metres for one file unit: the scale at which the two trunks are as long."""
    if model_trunk <= 0 or skeleton_trunk <= 0:
        raise ValueError("a trunk needs a length")
    return skeleton_trunk / model_trunk


def straight(model: float, skeleton: float, scale: float) -> float:
    """How many times longer a segment becomes to match the skeleton's at `scale`."""
    if model <= 0 or skeleton <= 0:
        raise ValueError("a segment needs a length")
    return skeleton / scale / model


def chain(skeleton: float, scale: float, kept: float, scaled: float) -> float:
    """The factor for a run of bones when part of the measured path is not theirs.

    The path is `kept + factor * scaled` file units long. `kept` is the part
    no factor reaches, and is negative where the path starts part way along
    the bones.
    """
    if scaled <= 0 or skeleton <= 0:
        raise ValueError("a run of bones needs a length")
    return (skeleton / scale - kept) / scaled


def head(
    model_length: float,
    model_width: float,
    skeleton_length: float,
    skeleton_width: float,
    scale: float,
) -> float:
    """The smallest even scaling at which the head is as long and as wide as the skull.

    A first guess from two boxes. A head this size can still be too narrow
    where the skull is wide, so `smallest` is used where the skull's shape
    is to hand.
    """
    return max(
        straight(model_length, skeleton_length, scale),
        straight(model_width, skeleton_width, scale),
    )


def taper(count: int, end: float) -> list[float]:
    """Girth of each of `count` bones in a row, from 1 at the body to `end` at the head.

    Each bone takes the value at its own middle, so the first is a little
    off 1 and the last a little off `end`.
    """
    if count < 1 or end <= 0:
        raise ValueError("a taper needs bones and a positive end")
    return [1 + (end - 1) * (own + 0.5) / count for own in range(count)]


def part_of(name: str) -> str:
    """`thigh` for `thigh.L`: the skeleton's name for a model's length."""
    return name.partition(".")[0]


def factors(model: Mapping[str, float], skeleton: Mapping[str, float]) -> dict[str, float]:
    """Every segment's factor, and `scale` in metres for one file unit.

    `model` holds lengths in file units and `skeleton` holds metres. A limb's
    length is given for each side, as `thigh.L` and `thigh.R`. The model
    also gives `neck_bones` and `tail_bones`, the lengths its factors scale,
    and `neck_before` and `tail_before`: how far the shoulder lies along the
    neck bones, and how far the hip lies ahead of the first tail bone.
    """
    scale = base(model["trunk"], skeleton["trunk"])
    found = {
        name: straight(length, skeleton[part_of(name)], scale)
        for name, length in model.items()
        if part_of(name) in SIDED and part_of(name) in skeleton
    }
    found["head"] = head(
        model["head_length"],
        model["head_width"],
        skeleton["head_length"],
        skeleton["head_width"],
        scale,
    )
    found["neck"] = chain(
        skeleton["neck"], scale, -model["neck_before"], model["neck_bones"]
    )
    found["tail"] = chain(
        skeleton["tail"], scale, model["tail_before"], model["tail_bones"]
    )
    for name, factor in found.items():
        if not LEAST <= factor <= MOST:
            raise ValueError(f"the {name} would be scaled {factor:.3g} times")
    return {"scale": scale, **found}


def stretch(direction: Array, along: float, across: float = 1.0) -> Array:
    """The 3 by 3 that scales by `along` in one direction and `across` in the others."""
    length = float(np.linalg.norm(direction))
    if length <= 0:
        raise ValueError("a stretch needs a direction")
    unit = np.asarray(direction, dtype=np.float64) / length
    return across * np.eye(3) + (along - across) * np.outer(unit, unit)


def carried(parents: Sequence[int], pivots: Array, stretches: Array) -> Array:
    """Where every joint goes. A joint follows the stretch of the joint it hangs from.

    `parents` gives each joint's parent by its place in the list, -1 for
    none, and every parent comes before its children.
    """
    moved = np.array(pivots, dtype=np.float64)
    for own, parent in enumerate(parents):
        if parent >= own:
            raise ValueError("a joint is listed before the joint it hangs from")
        if parent >= 0:
            moved[own] = moved[parent] + stretches[parent] @ (pivots[own] - pivots[parent])
    return moved


def skinned(
    points: Array, shares: Array, pivots: Array, moved: Array, stretches: Array
) -> Array:
    """Where the skin goes: each point follows every joint by its share of it.

    `shares` has a row for each point and a column for each joint. A point's
    shares need not sum to one: what is left over stays where it was.
    """
    out = points * (1.0 - shares.sum(axis=1, keepdims=True))
    for own in range(len(pivots)):
        mine = np.flatnonzero(shares[:, own])
        if len(mine):
            there = moved[own] + (points[mine] - pivots[own]) @ stretches[own].T
            out[mine] += shares[mine, own : own + 1] * there
    return out


def beyond(points: Array, normals: Array, offsets: Array) -> Array:
    """How far each point lies outside a convex shape. Negative inside.

    The shape is given by its faces: a unit normal pointing out of each and
    how far that face is from the origin along it.
    """
    return np.asarray((points @ normals.T - offsets).max(axis=1), dtype=np.float64)


# The golden section, by which a search for a lowest point narrows each step.
GOLDEN = (5**0.5 - 1) / 2


def golden(value: Callable[[float], float], low: float, high: float, steps: int) -> tuple[float, float]:
    """Where a function with one lowest point is lowest between two ends, and its value there."""
    a, b = high - GOLDEN * (high - low), low + GOLDEN * (high - low)
    at_a, at_b = value(a), value(b)
    for _ in range(steps):
        if at_a < at_b:
            high, b, at_b = b, a, at_a
            a = high - GOLDEN * (high - low)
            at_a = value(a)
        else:
            low, a, at_a = a, b, at_b
            b = low + GOLDEN * (high - low)
            at_b = value(b)
    return (a, at_a) if at_a < at_b else (b, at_b)


def lowest(slopes: Array, heights: Array, span: float) -> tuple[float, float, float]:
    """Where the highest of many sloping planes is lowest, and how high it is there.

    Plane `j` is `slopes[j] @ (u, v) + heights[j]`. The highest of them is
    a bowl with one lowest point, so one search inside another finds it.
    Looks within `span` either way. Returns u, v and the height.
    """

    def along(u: float) -> tuple[float, float]:
        fixed = slopes[:, 0] * u + heights
        return golden(lambda v: float((fixed + slopes[:, 1] * v).max()), -span, span, 40)

    u, _ = golden(lambda u: along(u)[1], -span, span, 40)
    v, height = along(u)
    return u, v, height


def centred(points: Array, inside: Array) -> Array:
    """The slide along Y and Z that puts the middle of a shape's box on a point."""
    middle = (points.max(axis=0) + points.min(axis=0)) / 2
    return np.asarray((inside - middle)[1:], dtype=np.float64)


def settle(
    points: Array, normals: Array, offsets: Array, inside: Array
) -> tuple[float, float, float]:
    """Slide a shape along Y and Z until its farthest point is as little outside a convex one as can be.

    With X across an animal, these are the slides that keep a shape on its
    mid-plane. `inside` is a point within the convex shape, near which the
    search begins. Returns how far along Y, how far along Z, and how far
    the farthest point is then outside. Negative means it fits with that
    much to spare.
    """
    room = offsets - normals @ inside
    if room.min() <= 0:
        raise ValueError("the point the search begins at is not inside the shape")
    first = centred(points, inside)
    begun = points + np.array([0.0, *first])
    span = 4 * (float(np.ptp(points, axis=0).max()) + float(room.max()))
    y, z, left = lowest(normals[:, 1:], (begun @ normals.T).max(axis=0) - offsets, span)
    return float(first[0]) + y, float(first[1]) + z, left


def smallest(points: Array, normals: Array, offsets: Array, inside: Array) -> float:
    """The smallest scaling of a convex shape at which another still fits inside it.

    The other may be slid as `settle` slides it and is not turned. `inside`
    is a point within the convex shape, which is scaled about it. Sliding
    is free, so only how far `inside` lies along X matters to the answer.
    """
    room = offsets - normals @ inside
    if room.min() <= 0:
        raise ValueError("the point the shape is scaled about is not inside it")
    begun = points + np.array([0.0, *centred(points, inside)])
    span = 8 * float(np.ptp(points, axis=0).max())
    reach = ((begun - inside) @ normals.T).max(axis=0)
    return lowest(normals[:, 1:] / room[:, None], reach / room, span)[2]


def off(
    found: Mapping[str, float], wanted: Mapping[str, float], scale: float
) -> dict[str, float]:
    """How far each length of a refitted model is from the skeleton's, as a share."""
    return {
        name: length * scale / wanted[part_of(name)] - 1
        for name, length in found.items()
        if part_of(name) in wanted
    }


def followed(original: Sequence[float], refit: Sequence[float]) -> float:
    """The largest gap between two animals' lowest points over the same frames."""
    if len(original) != len(refit):
        raise ValueError("the two animals were sampled at different frames")
    return max((abs(a - b) for a, b in zip(original, refit, strict=True)), default=0.0)
