"""Made-up legs in SIMM's joint-file format, for the tests and for the tools' tests of themselves.

`LEG` stands on its floor, as a published leg does, so that a tree hung from
its hips walks four joints against the way they run. A second thigh hangs
from the hips by a joint that lists its turns in another order and reverses
one, and a tail by a joint that runs the way it is walked and carries its
translation first.

`PAIR` is two whole legs under one pair of hips, each on a floor of its own
and each the other's mirror image, so that a model can be stood on two
planted feet.

`scanned_tail` is a hip and a tail as a scan gives them: every bone a
closed surface of its own, the vertebrae round bars whose ends are known,
with a chevron hung under each joint. The numbers are nobody's measurements.

`block` is a box with corners all over its faces, so that what is asked of
a surface's corners can be asked of a shape whose answer is known.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from . import simm

AXES = """axis1 1.0 0.0 0.0
axis2 0.0 1.0 0.0
axis3 0.0 0.0 1.0"""

LEG = f"""name Made-up leg

beginsegment floor
endsegment
beginsegment foot
bone foot.asc
endsegment
beginsegment shin
bone shin.asc
endsegment
beginsegment thigh
bone thigh.asc
endsegment
beginsegment hips
bone hips.asc
endsegment
beginsegment thigh_L
bone thigh_L.asc
endsegment
beginsegment tail
bone tail.asc
endsegment

beginjoint sole
segments floor foot
order r1 r3 r2 t
{AXES}
tx constant -0.4
ty constant 0.05
tz constant 0.0
r1 function same(roll)
r2 constant 0.0
r3 constant 0.0
endjoint

beginjoint ankle
segments foot shin
order r3 r1 r2 t
{AXES}
tx constant -0.1
ty constant 0.7
tz constant 0.02
r1 constant 0.0
r2 constant 0.0
r3 function same(ankle_angle)
endjoint

beginjoint knee
segments shin thigh
order r3 r1 r2 t
{AXES}
tx constant 0.0
ty constant 1.2
tz constant 0.0
r1 function same(knee_varus)
r2 constant 0.0
r3 function same(knee_angle)
endjoint

beginjoint hip
segments thigh hips
order r3 r1 r2 t
{AXES}
tx constant 0.0
ty constant 0.0
tz constant -0.05
r1 function same(hip_abduction)
r2 function same(hip_rotation)
r3 function same(hip_extension)
endjoint

beginjoint hip_L
segments thigh_L hips
order r2 r3 r1 t
{AXES}
tx constant 0.0
ty constant 0.0
tz constant 0.15
r1 function other(hip_abduction_L)
r2 constant 0.0
r3 function same(hip_extension_L)
endjoint

beginjoint tail_base
segments hips tail
order t r3 r1 r2
{AXES}
tx constant -0.6
ty constant 0.1
tz constant 0.0
r1 constant 0.0
r2 function same(tail_swing)
r3 function same(tail_angle)
endjoint

begingencoord roll
range -45.0 45.0
endgencoord
begingencoord ankle_angle
range -90.0 0.0
endgencoord
begingencoord knee_varus
range -30.0 0.0
endgencoord
begingencoord knee_angle
range -10.0 90.0
endgencoord
begingencoord hip_abduction
range 0.0 45.0
endgencoord
begingencoord hip_rotation
range -30.0 30.0
endgencoord
begingencoord hip_extension
range -65.0 45.0
endgencoord
begingencoord hip_abduction_L
range 0.0 45.0
endgencoord
begingencoord hip_extension_L
range -65.0 45.0
endgencoord
begingencoord tail_swing
range -20.0 20.0
endgencoord
begingencoord tail_angle
range -10.0 30.0
endgencoord

beginnaturalcubicspline same
(-360.0, -360.0)
(360.0, 360.0)
endnaturalcubicspline

beginnaturalcubicspline other
(-45.0, 45.0)
(45.0, -45.0)
endnaturalcubicspline
"""



def _side(mark: str, right: float, turn: str) -> str:
    """One leg of the pair from its floor up to the hips: its segments, joints and coordinates."""
    segments = "".join(f"beginsegment {name}{mark}\nbone {name}{mark}.asc\nendsegment\n" for name in ("floor", "foot", "shin", "thigh"))
    ranges = (
        ("roll", -45.0, 45.0),
        ("ankle_angle", -90.0, 0.0),
        ("knee_varus", -30.0, 0.0),
        ("knee_angle", -10.0, 90.0),
        ("hip_abduction", 0.0, 45.0),
        ("hip_rotation", -30.0, 30.0),
        ("hip_extension", -65.0, 45.0),
    )
    coordinates = "".join(f"begingencoord {name}{mark}\nrange {low} {high}\nendgencoord\n" for name, low, high in ranges)
    return f"""{segments}
beginjoint sole{mark}
segments floor{mark} foot{mark}
order r1 r3 r2 t
{AXES}
tx constant -0.4
ty constant 0.05
tz constant 0.0
r1 function {turn}(roll{mark})
r2 constant 0.0
r3 constant 0.0
endjoint

beginjoint ankle{mark}
segments foot{mark} shin{mark}
order r3 r1 r2 t
{AXES}
tx constant -0.1
ty constant 0.7
tz constant {0.02 * right}
r1 constant 0.0
r2 constant 0.0
r3 function same(ankle_angle{mark})
endjoint

beginjoint knee{mark}
segments shin{mark} thigh{mark}
order r3 r1 r2 t
{AXES}
tx constant 0.0
ty constant 1.2
tz constant 0.0
r1 function {turn}(knee_varus{mark})
r2 constant 0.0
r3 function same(knee_angle{mark})
endjoint

beginjoint hip{mark}
segments thigh{mark} hips
order r3 r1 r2 t
{AXES}
tx constant 0.0
ty constant 0.0
tz constant {0.05 - 0.1 * right}
r1 function {turn}(hip_abduction{mark})
r2 function {turn}(hip_rotation{mark})
r3 function same(hip_extension{mark})
endjoint

{coordinates}"""


PAIR = f"""name Made-up pair of legs

beginsegment hips
bone hips.asc
endsegment
{_side("", 1.0, "same")}
{_side("_L", -1.0, "mirror")}
beginnaturalcubicspline same
(-360.0, -360.0)
(360.0, 360.0)
endnaturalcubicspline

beginnaturalcubicspline mirror
(-360.0, 360.0)
(360.0, -360.0)
endnaturalcubicspline
"""


def weighing(text: str, masses: Mapping[str, tuple[float, tuple[float, float, float]]]) -> str:
    """A joint file with a mass and a mass centre written into each segment named."""
    for name, (mass, centre) in masses.items():
        head = f"beginsegment {name}\n"
        if text.count(head) != 1:
            raise ValueError(f"{name} is not a segment of this joint file")
        text = text.replace(head, f"{head}mass {mass}\nmasscenter {centre[0]} {centre[1]} {centre[2]}\n")
    return text


# The pair of legs, weighed: heavy hips whose mass centre lies ahead of the joints, and legs that are each other's mirror image.
HEAVY = weighing(
    PAIR,
    {
        "hips": (60.0, (0.3, -0.1, 0.0)),
        **{f"thigh{mark}": (8.0, (0.02, -0.5, 0.01 * side)) for mark, side in (("", 1.0), ("_L", -1.0))},
        **{f"shin{mark}": (3.0, (0.01, 0.6, 0.0)) for mark in ("", "_L")},
        **{f"foot{mark}": (1.0, (0.2, 0.0, 0.0)) for mark in ("", "_L")},
    },
)


def solid(which: int) -> simm.Mesh:
    """A lopsided four-cornered solid, different for each segment, so that a wrong turn of any kind shows."""
    corners = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 0.2]]) + 0.01 * which
    return simm.Mesh(corners, ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)))


# The middle of the made-up hip's end towards its tail.
HIP_END = np.array([0.06, 0.5, 0.0])


def bar(front: NDArray[np.float64], back: NDArray[np.float64], radius: float, hollow: float = 0.0, sides: int = 12) -> NDArray[np.float64]:
    """A round bar from one end to the other as triangles, wound to face outwards, each end sunk to a point this deep."""
    way = (back - front) / np.linalg.norm(back - front)
    one = np.cross(way, [0.0, 0.0, 1.0] if abs(float(way[2])) < 0.9 else [1.0, 0.0, 0.0])
    one = one / np.linalg.norm(one)
    other = np.cross(way, one)
    round_ = [radius * (np.cos(turn) * one + np.sin(turn) * other) for turn in np.linspace(0.0, 2 * np.pi, sides, endpoint=False)]
    fore, aft = [front + spoke for spoke in round_], [back + spoke for spoke in round_]
    sunk_fore, sunk_aft = front + hollow * way, back - hollow * way
    triangles = []
    for k in range(sides):
        after = (k + 1) % sides
        triangles += [(fore[k], fore[after], aft[k]), (fore[after], aft[after], aft[k]), (sunk_fore, fore[after], fore[k]), (sunk_aft, aft[k], aft[after])]
    return np.array(triangles, dtype=np.float64)


def tail_pieces(count: int = 7) -> tuple[dict[str, NDArray[np.float64]], list[tuple[NDArray[np.float64], NDArray[np.float64], float, float]]]:
    """A made-up hip, vertebrae and chevrons, each as triangles under its name, and each vertebra's ends as it was made.

    The tail runs back along X, droops and swings a little to one side, and
    its bones shrink towards the tip. Every vertebra's front end is hollow
    and its back end flat, and a chevron hangs under every joint between
    two vertebrae. What is known of each vertebra is the middle of the rim
    of its front end, the middle of its back end, its radius and how deep
    its front end is sunk. The hip's end towards the tail is at `HIP_END`.
    """
    pieces = {"hip": bar(np.array([0.9, 0.5, 0.0]), HIP_END, 0.2, sides=40)}
    made = []
    front = np.array([0.0, 0.5, 0.0])
    for k in range(count):
        way, next_way = (np.array([-1.0, -0.04 * n, 0.03 * n]) / np.linalg.norm([-1.0, -0.04 * n, 0.03 * n]) for n in (k, k + 1))
        long, radius = 0.4 - 0.03 * k, 0.12 - 0.01 * k
        back = front + long * way
        made.append((front, back, radius, 0.3 * radius))
        one = bar(front, back, radius, sides=12)
        # The front end is sunk on the bar itself: the first fan of its triangles is moved, the back one left flat.
        one[2::4, 0] = front + 0.3 * radius * way
        pieces[f"vertebra_{k + 1}"] = one
        between = (way + next_way) / np.linalg.norm(way + next_way)
        if k < count - 1:
            # A chevron: a small four-cornered solid hung under the joint behind this vertebra.
            top = back + 0.02 * between - np.array([0.0, 1.4 * radius, 0.0])
            corners = [top, top + [0.03, -0.1, 0.0], top + [-0.03, -0.1, 0.02], top + [-0.03, -0.1, -0.02]]
            pieces[f"chevron_{k + 1}"] = np.array([[corners[a], corners[b], corners[c]] for a, b, c in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))])
        front = back + 0.04 * between
    return pieces, made


def scanned_tail(count: int = 7) -> tuple[NDArray[np.float64], list[tuple[NDArray[np.float64], NDArray[np.float64], float, float]]]:
    """The made-up tail as a scan gives one: a single soup of triangles with nothing named, and each vertebra's ends as it was made."""
    pieces, made = tail_pieces(count)
    return np.concatenate(list(pieces.values())), made


def block(low: tuple[float, float, float], high: tuple[float, float, float], parts: int = 4) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """A box as a closed surface: each face cut into so many squares a side, each square into two triangles that face out. Its corners and its triangles."""
    first, last = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    numbered: dict[tuple[int, ...], int] = {}
    triangles: list[list[int]] = []

    def corner(axis: int, end: int, across: int, up: int) -> int:
        place = [0, 0, 0]
        place[axis] = end
        place[(axis + 1) % 3], place[(axis + 2) % 3] = across, up
        return numbered.setdefault(tuple(place), len(numbered))

    for axis in range(3):
        for end in (0, parts):
            for across in range(parts):
                for up in range(parts):
                    a, b, c, d = (corner(axis, end, across + i, up + j) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1)))
                    # Seen from outside the far face runs the one way round and the near face the other.
                    triangles += [[a, b, c], [a, c, d]] if end else [[a, c, b], [a, d, c]]
    corners = first + (last - first) * np.array(sorted(numbered, key=numbered.__getitem__), dtype=np.float64) / parts
    return corners, np.array(triangles, dtype=np.int64)
