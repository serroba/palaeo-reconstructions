"""How far one bone of a chain turns on the bone in front of it before something of the bones stops it.

This is the bending experiment of Jones, Brocklehurst and Pierce (2021),
who call it AutoBend and checked it against the backs of cats and tegus
bent by hand. The bone behind a joint is turned about the joint's centre
half a degree at a time, one way at a time: to either side, down, up, and
rolled either way. After each step three things are looked at, and the
first that has gone too far stops the turn.

Overlap. The two bones may come to lie in the same place. How much of
their surface does is measured, as a share of the surface of the two
bones. Bones that are scanned and set together by hand often overlap a
little before anything is turned, so the turn stops only when the overlap
has grown by more than an allowance over what it was at rest. Their paper
gives the allowance as a share of the bones' surface. That it is counted
from the overlap at rest is how their published code does it.

Squeezing and stretching. Four marks are put on the rim of each of the two
centrum ends that face each other: farthest up, down, right and left. In
life the rims are tied by ligament and the space between holds a disc or a
capsule, so a pair of marks may come only so much nearer than at rest and
go only so much farther. In a bend the pair on the inside is watched for
squeezing and the pair on the outside for stretching. In a roll the four
distances are taken together and watched for stretching.

Their third limit, on how far the facets of the zygapophyses slide over
each other, needs two more marks placed by hand on each joint. It is not
here, and their own trials found it the limit that most often stops a bend
down or up. What this gives for those two ways is therefore too large.
`facets.py` adds it, with marks that are found and not placed.

The answer for one setting is the last angle at which nothing has gone too
far. Their code reports the next step, half a degree on. As they do, the
whole is run eight times, with the gap between the bones a tenth narrower
and a tenth wider, with the smaller and the larger allowance, and with the
rims held a little tighter and a little looser.

Only the arithmetic is here. Measuring how much two surfaces overlap needs
Blender and is done by the tool that uses this.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import chain
from .chain import Shapes
from .simm import Array

# Degrees a bone is turned at a time, and where a turn that nothing stops is given up, as the published code has them.
STEP = 0.5
CAP = 45.0
# The gap between the two bones as a share narrower and wider than it lies, the overlap two bones may gain as a share
# of their surface, and how far a pair of marks may close or open as a share of what lies between them at rest. Each
# pair is the low and the high setting of the published sensitivity trial.
SPACINGS = (-0.1, 0.1)
ALLOWANCES = (0.0025, 0.005)
STRAINS = (0.45, 0.55)
# The marks on the rim of a centrum end, in the order they are kept.
MARKS = ("up", "down", "right", "left")
# What can stop a turn, in the order it is looked at after each step.
STOPS = ("overlap", "squeezed", "stretched", "nothing")
# The four answers kept for each way a joint turns: with every limit, the bones alone, the rims alone, and with the chevrons counted.
KINDS = ("reach", "bones_alone", "rims_alone", "with_chevrons")
# Which column of a joint's axes each turn is about: along the tail, up, across. A turn the positive way about its
# axis, right-handed, is the turn the armature's number of that name makes when it is positive.
ABOUT = {"side": 1, "down": 2, "twist": 0}


@dataclass(frozen=True)
class Way:
    """One of the six ways a bone is turned."""

    name: str
    # The turn of the joint it is, and whether it is that turn's positive way.
    turn: str
    sign: int
    # Which marks lie on the inside of the bend and on the outside. A roll has neither.
    squeezed: int | None
    stretched: int | None
    says: str


WAYS = (
    Way("right", "side", 1, 2, 3, "the tip swings to the animal's right"),
    Way("left", "side", -1, 3, 2, "the tip swings to the animal's left"),
    Way("down", "down", 1, 1, 0, "the tip drops"),
    Way("up", "down", -1, 0, 1, "the tip lifts"),
    Way("roll_right", "twist", 1, None, None, "the top of the bone rolls to the animal's right"),
    Way("roll_left", "twist", -1, None, None, "the top of the bone rolls to the animal's left"),
)


def steps(step: float = STEP, cap: float = CAP) -> int:
    """How many steps there are from rest to where a turn is given up."""
    count = round(cap / step) if step > 0 else 0
    if count < 1 or abs(count * step - cap) > 1e-9:
        raise ValueError("the steps must be of some size and come out even at the cap")
    return count


def about(axis: Array, degrees: float) -> Array:
    """The turn about an axis through nought, right-handed, as a matrix."""
    length = float(np.linalg.norm(axis))
    if length == 0.0:
        raise ValueError("an axis is needed, and this has no length")
    x, y, z = np.asarray(axis, dtype=np.float64) / length
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    angle = np.radians(degrees)
    out: Array = np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * (cross @ cross)
    return out


def turned(points: Array, centre: Array, axis: Array, degrees: float) -> Array:
    """Points turned about an axis through a centre."""
    out: Array = (np.asarray(points, dtype=np.float64) - centre) @ about(axis, degrees).T + centre
    return out


def area(points: Array, faces: NDArray[np.int64]) -> float:
    """The area of a surface of triangles."""
    corners = np.asarray(points, dtype=np.float64)[faces]
    return float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2)


def closed(faces: NDArray[np.int64]) -> bool:
    """Whether every edge of a surface is shared by exactly two of its triangles."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def marks(corners: Array, centre: Array, axes: Array) -> Array:
    """The four corners of a centrum end that lie farthest up, down, right and left of a joint's centre, in that order.

    Up and right are the joint's own: the second and third columns of its
    axes. These are the marks Jones et al. (2021) place by hand at the
    dorsal, ventral, left and right extremes of an endplate.
    """
    if len(corners) < 4:
        raise ValueError("an end has four corners or more")
    from_centre = np.asarray(corners, dtype=np.float64) - centre
    high, right = from_centre @ axes[:, 1], from_centre @ axes[:, 2]
    out: Array = np.asarray(corners, dtype=np.float64)[[int(np.argmax(high)), int(np.argmin(high)), int(np.argmax(right)), int(np.argmin(right))]]
    return out


def apart(front: Array, hind: Array) -> Array:
    """How far each mark on the end in front lies from the same mark on the end behind."""
    out: Array = np.linalg.norm(np.asarray(front) - np.asarray(hind), axis=1)
    if np.any(out == 0.0):
        raise ValueError("two marks that face each other lie in the same place")
    return out


def spaced(share: float, gap: float, fore: Array) -> Array:
    """How far the bone behind a joint is slid along the tail to make the gap wider by a share of itself.

    `fore` points along the tail towards the hip, so a wider gap slides the
    bone the other way. The joint's centre goes half as far, which keeps it
    midway, as the published code keeps its own.
    """
    out: Array = -share * gap * np.asarray(fore, dtype=np.float64)
    return out


def strains(way: Way, front: Array, hind: Array, centre: Array, axes: Array, count: int, step: float = STEP) -> tuple[Array, Array]:
    """How far the rims are squeezed and stretched at each step of a turn, rest first, as shares of what lies between them at rest.

    In a bend the squeeze is of the pair of marks on the inside and the
    stretch of the pair on the outside. In a roll nothing is squeezed, and
    the stretch is of the four distances taken together.
    """
    rest = apart(front, hind)
    squeeze, stretch = np.zeros(count + 1), np.zeros(count + 1)
    for k in range(1, count + 1):
        now = apart(front, turned(hind, centre, axes[:, ABOUT[way.turn]], way.sign * step * k))
        if way.squeezed is None or way.stretched is None:
            stretch[k] = float(now.mean() / rest.mean()) - 1.0
        else:
            squeeze[k] = 1.0 - float(now[way.squeezed] / rest[way.squeezed])
            stretch[k] = float(now[way.stretched] / rest[way.stretched]) - 1.0
    return squeeze, stretch


@dataclass(frozen=True)
class Swept:
    """One turn of one joint one way, as it was measured at every step from rest."""

    # The share of the bones' surface that lies in both bones. It may end early, once it has grown past every allowance.
    overlap: Array
    # How far the rims are squeezed and stretched, to the last step.
    squeeze: Array
    stretch: Array


def reach(swept: Swept, allowance: float | None, strain: float | None, step: float = STEP) -> tuple[float, str]:
    """How far a turn goes before something stops it, and what stops it.

    The answer is the last angle at which nothing has gone too far. After
    each step the overlap is looked at first, then the squeeze, then the
    stretch. A limit given as None is not looked at. A turn that nothing
    stops ends at the last step and is stopped by "nothing".
    """
    if len(swept.squeeze) != len(swept.stretch) or len(swept.overlap) < 1:
        raise ValueError("a turn is measured at rest and at every step")
    for k in range(1, len(swept.squeeze)):
        if allowance is not None:
            if k >= len(swept.overlap):
                raise ValueError("the overlap was not measured far enough to say")
            if swept.overlap[k] - swept.overlap[0] > allowance:
                return step * (k - 1), STOPS[0]
        if strain is not None and swept.squeeze[k] > strain:
            return step * (k - 1), STOPS[1]
        if strain is not None and swept.stretch[k] > strain:
            return step * (k - 1), STOPS[2]
    return step * (len(swept.squeeze) - 1), STOPS[3]


def runs() -> list[tuple[float, float, float]]:
    """The eight settings a joint is bent with: each gap, each allowance and each strain, low and high."""
    return list(product(SPACINGS, ALLOWANCES, STRAINS))


def summed(reached: Sequence[tuple[float, str]]) -> list[float | int]:
    """What several runs of one turn come to: the least, the mean and the greatest, and how many each thing stopped."""
    if not reached:
        raise ValueError("no runs to sum")
    angles = [angle for angle, _ in reached]
    return [min(angles), float(np.mean(angles)), max(angles), *(sum(1 for _, stop in reached if stop == one) for one in STOPS)]


@dataclass(frozen=True)
class Pair:
    """One joint to bend: what is in front of it and behind it, each with its vertebra first, and where its rims are marked."""

    front: tuple[str, ...]
    hind: tuple[str, ...]
    centre: Array
    axes: Array
    gap: float
    front_marks: Array
    hind_marks: Array
    # The area an overlap is given as a share of.
    area: float


def strained(pair: Pair, way: Way, wider: float, count: int, midway: float = 0.5) -> tuple[Array, Array]:
    """How far the rims of a joint are squeezed and stretched at each step of a turn, with its gap changed by a share.

    The bone behind is slid along the tail to change the gap, and the
    joint's centre goes `midway` of the way with it.
    """
    slide = spaced(wider, pair.gap, pair.axes[:, 0])
    return strains(way, pair.front_marks, pair.hind_marks + slide, pair.centre + midway * slide, pair.axes, count)


def rows(turns: Mapping[float, tuple[Swept, Swept]]) -> dict[str, list[float | int]]:
    """What the runs of one way come to, from the turn measured with each gap between the vertebrae alone and with the chevrons.

    With every limit over the eight runs, the bones alone and the rims
    alone over the four that each leaves, and with the chevrons over the
    eight.
    """
    if sorted(turns) != sorted(SPACINGS):
        raise ValueError("a way is measured once with each gap")
    bones = summed([reach(turns[wider][0], allowance, None) for wider in SPACINGS for allowance in ALLOWANCES])
    return {
        "reach": summed([reach(turns[wider][0], allowance, strain) for wider, allowance, strain in runs()]),
        "bones_alone": [*bones[:3], bones[6]],
        "rims_alone": summed([reach(turns[wider][0], None, strain) for wider in SPACINGS for strain in STRAINS])[:3],
        "with_chevrons": summed([reach(turns[wider][1], allowance, strain) for wider, allowance, strain in runs()]),
    }


def ends(data: Mapping[str, Any], holds: Sequence[Sequence[str]]) -> dict[str, tuple[Any, Any]]:
    """The triangles of the front end and the back end of the first bone of each link of a chain. The root has no front end."""
    return {held[0]: (data[f"{held[0]}.front"] if k else None, data[f"{held[0]}.back"]) for k, held in enumerate(holds)}


def pairs(centres: Array, axes: Array, gaps: Sequence[float], holds: Sequence[Sequence[str]], shapes: Shapes, found: Mapping[str, tuple[Any, Any]]) -> list[Pair]:
    """Every joint of a chain as a pair to bend. `found` gives the triangles of each vertebra's front end and back end."""
    if not len(centres) == len(axes) == len(gaps) == len(holds) - 1:
        raise ValueError("a chain has a joint, with its axes and its gap, in front of every link but the first")
    areas = {held[0]: area(*shapes[held[0]]) for held in holds}
    out = []
    for k in range(len(centres)):
        front, hind = holds[k][0], holds[k + 1][0]
        behind = shapes[front][0][np.unique(shapes[front][1][found[front][1]])]
        before = shapes[hind][0][np.unique(shapes[hind][1][found[hind][0]])]
        # The root is no vertebra: the first joint's overlap is a share of the first vertebra's own surface.
        share_of = areas[hind] if k == 0 else (areas[front] + areas[hind]) / 2
        out.append(Pair(tuple(holds[k]), tuple(holds[k + 1]), centres[k], axes[k], float(gaps[k]), marks(behind, centres[k], axes[k]), marks(before, centres[k], axes[k]), share_of))
    return out


def handed(path: Path, table: Mapping[str, Any], same: float) -> tuple[list[Pair], dict[str, tuple[Array, Any]]]:
    """The joints a tail's table tells of as pairs to bend, and the bones, if the file handed over holds the ones the table was written from."""
    centres, axes, holds, shapes = chain.handed(path, np.array([row[:3] for row in table["joints"]]), table["model"]["allow_deg"], same)
    with np.load(path, allow_pickle=False) as data:
        found = ends(data, holds)
    return pairs(centres, axes, [row[3] for row in table["joints"]], holds, shapes, found), shapes


def along(rest: Sequence[Sequence[float]], rows: Mapping[str, Mapping[str, Sequence[Sequence[float]]]], gaps: Sequence[float]) -> dict[str, Any]:
    """What the joints' rows come to along a tail. `rest` and each way's rows have a row to a joint, as `tools/bones_tail_range.py` writes them."""
    if not rest or len(gaps) != len(rest) or any(len(table) != len(rest) for kind in rows.values() for table in kind.values()):
        raise ValueError("every joint has a row at rest, a gap, and a row for every way it turns")
    over = [float(row[0]) for row in rest]
    series: dict[str, Any] = {
        "joints": len(rest),
        "overlap_at_rest": sum(1 for share in over if share > 0),
        "past_the_smaller_allowance_at_rest": sum(1 for share in over if share > ALLOWANCES[0]),
        "past_the_larger_allowance_at_rest": sum(1 for share in over if share > ALLOWANCES[1]),
        "most_overlap_at_rest": [max(over), int(np.argmax(over)) + 1],
        "more_overlap_with_chevrons": sum(1 for row in rest if row[1] > row[0]),
    }
    for kind in KINDS:
        series[f"{kind}_summed"] = {name: [float(sum(row[column] for row in table)) for column in range(3)] for name, table in rows[kind].items()}
    means = {name: [float(row[1]) for row in table] for name, table in rows["reach"].items()}
    series["least_reach"] = {name: [min(mean), int(np.argmin(mean)) + 1] for name, mean in means.items()}
    series["greatest_reach"] = {name: [max(mean), int(np.argmax(mean)) + 1] for name, mean in means.items()}
    series["stopped_by"] = {name: [int(sum(row[column] for row in table)) for column in range(3, 7)] for name, table in rows["reach"].items()}
    series["bones_alone_unstopped"] = {name: int(sum(row[3] for row in table)) for name, table in rows["bones_alone"].items()}
    both = {name: list(zip(rows["with_chevrons"][name], rows["reach"][name], strict=True)) for name in means}
    series["fewer_degrees_with_chevrons"] = {name: sum(1 for with_, without in found if with_[1] < without[1]) for name, found in both.items()}
    # An overlap is counted from what it is at rest, so a chevron that draws out of the bone in front as a joint turns lets the joint turn further.
    series["more_degrees_with_chevrons"] = {name: sum(1 for with_, without in found if with_[1] > without[1]) for name, found in both.items()}
    series["median_reach"] = {name: float(np.median(mean)) for name, mean in means.items()}
    # An animal is the same on both sides, so how far a joint's two sides differ says how far the answer hangs on how the scan lies.
    series["sides_differ"] = {}
    for said, one, other in (("to_the_sides", "right", "left"), ("rolled", "roll_right", "roll_left")):
        if one in means and other in means:
            differ = np.abs(np.array(means[one]) - np.array(means[other]))
            series["sides_differ"][said] = [float(np.median(differ)), float(differ.max()), int(np.argmax(differ)) + 1]
    # Where two marks lie much nearer than the middles of their ends, the ends are not parallel and a small turn is a large share of what lies between them.
    nearest = [min(row[3:]) / gap for row, gap in zip(rest, gaps, strict=True)]
    series["closest_marks_at_rest"] = [float(min(nearest)), int(np.argmin(nearest)) + 1]
    series["median_reach_by_overlap_at_rest"] = {}
    for name, mean in means.items():
        apart_ = [[value for value, share in zip(mean, over, strict=True) if (share == 0) == clear] for clear in (True, False)]
        series["median_reach_by_overlap_at_rest"][name] = [float(np.median(some)) if some else None for some in apart_]
    return series
