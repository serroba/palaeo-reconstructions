"""Made-up legs in SIMM's joint-file format, for the tests and for the tools' tests of themselves.

`LEG` stands on its floor, as a published leg does, so that a tree hung from
its hips walks four joints against the way they run. A second thigh hangs
from the hips by a joint that lists its turns in another order and reverses
one, and a tail by a joint that runs the way it is walked and carries its
translation first.

`PAIR` is two whole legs under one pair of hips, each on a floor of its own
and each the other's mirror image, so that a model can be stood on two
planted feet. The numbers are nobody's measurements.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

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
