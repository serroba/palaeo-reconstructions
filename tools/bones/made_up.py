"""A made-up leg in SIMM's joint-file format, for the tests and for the armature tool's test of itself.

It stands on its floor, as a published leg does, so that a tree hung from
its hips walks four joints against the way they run. A second thigh hangs
from the hips by a joint that lists its turns in another order and reverses
one, and a tail by a joint that runs the way it is walked and carries its
translation first. The numbers are nobody's measurements.
"""

from __future__ import annotations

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


def solid(which: int) -> simm.Mesh:
    """A lopsided four-cornered solid, different for each segment, so that a wrong turn of any kind shows."""
    corners = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 0.2]]) + 0.01 * which
    return simm.Mesh(corners, ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)))
