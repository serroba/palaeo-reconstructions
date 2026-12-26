"""What a knee turned out beside the body asks of a leg's joints, in the terms joints are described in.

The knee searches turn a leg about the line from its hip to its ankle and
leave the foot where it was. Papers on how a leg moves do not speak of
that line. They speak of abduction, which is a bone standing out
sideways from the plane a hinge would keep it in, and of rotation of a
bone about its own length. The arithmetic here reads both from a rig's
joints and bones, so that a turn found for a skin can be set beside what
is published for a joint.

Plain numpy on arrays, with no Blender, so that it can be tested on
made-up legs. Every angle given out is in degrees.

**Abduction** is measured against an axis the bone above carries. For a
thigh that axis is the line through the two hips, which the pelvis
carries with it, and the angle is the one by which the thigh, from hip
to knee, stands out of the plane across that line. It needs no word on
which way is up or forward. `off_the_hinge` is the same angle for any
axis, so that a foot can be asked how far it leans out of the plane its
ankle would keep it in were the ankle a hinge.

**A joint's three angles** follow the joint coordinate system that
studies of moving joints report in: one axis that the bone above
carries, about which the joint flexes, the length of the bone below,
about which that bone rotates, and a floating axis square to both. The
flexion is read about the first, the abduction is the angle by which the
bone below leaves the plane across the first, and the rotation is read
about the bone's own length. `joint_angles` gives the three.

**A turn split in two** is the swing-twist decomposition of a rotation,
which is in every text on rotations: a turn of a bone is one turn about
the bone's own length followed by one that swings its length from where
it pointed to where it points. It is a second way to say how much of a
turn is about a bone's length, with no axis chosen for the joint, and is
used here to check the first.

**The nearest turn** to a matrix that is nearly one is its polar part,
from the singular value decomposition, which is in every text on
matrices. A rig holds a bone's axes to single precision, so a bone's
stance is read through it.

**How far a joint is from a hinge** follows from what a hinge is: its
axis is one line in both the bones it joins. Let each bone carry the
axis from where it lay before a turn. A joint that has only flexed has
both bones still agreeing on where it lies, and one that has turned any
other way has them `off_its_axis` by the angle between the two places,
which is the swing of the joint's turn about its hinge, by the same
split as above. A bone spun about its own length carries the axis round
a circle across that length, so the nearest a spin can bring the two
places is the angle by which one of them leans out of that circle's
plane, and `least_off_its_axis` gives it with the spin that reaches it.
Where the bone above was turned about a known line and the bone below
stayed, Rodrigues' formula for a turned line gives that lean from the
turn alone, and `least_foretold` is that: a second way to the same
number, which reads no stance.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

# How far from one a bone's stretch may be and its stance still be read as a turn.
SLACK = 1e-3
# A bone's own length, in its own axes: the second of the three.
LENGTH = (0.0, 1.0, 0.0)


def unit(line: Array) -> Array:
    """A direction, as a length of one. A line of no length has none."""
    found = np.asarray(line, dtype=np.float64).reshape(3)
    length = float(np.linalg.norm(found))
    if length <= 0:
        raise ValueError("a line of no length points nowhere")
    out: Array = found / length
    return out


def outward(hip: Array, other_hip: Array) -> Array:
    """Sideways and away from the body, for the leg whose hip is given first: along the line through the two hips."""
    return unit(np.asarray(hip, dtype=np.float64) - np.asarray(other_hip, dtype=np.float64))


def hinge(above: Array, below: Array) -> Array:
    """The axis a hinge between two bones would turn about: across them both. `above` runs from the joint up its bone and `below` from the joint down its."""
    return unit(np.cross(np.asarray(above, dtype=np.float64), np.asarray(below, dtype=np.float64)))


def off_the_hinge(axis: Array, bone: Array) -> float:
    """By how many degrees a bone leans out of the plane across an axis, towards the way the axis points. Nothing where the bone lies in that plane."""
    return math.degrees(math.asin(float(np.clip(np.dot(unit(bone), unit(axis)), -1.0, 1.0))))


def between(one: Array, other: Array) -> float:
    """The angle between two directions, in degrees: 0 to 180."""
    return math.degrees(math.acos(float(np.clip(np.dot(unit(one), unit(other)), -1.0, 1.0))))


def wrapped(degrees: float) -> float:
    """An angle told the shorter way round: from -180 up to 180."""
    return (degrees + 180.0) % 360.0 - 180.0


def about_an_axis(first: Array, second: Array, axis: Array) -> float:
    """The angle in degrees from one direction to another as seen along an axis, by the right hand: each is first laid flat in the plane across the axis."""
    line = unit(axis)
    flat = [np.asarray(one, dtype=np.float64) - float(np.dot(one, line)) * line for one in (first, second)]
    return math.degrees(math.atan2(float(np.dot(np.cross(unit(flat[0]), unit(flat[1])), line)), float(np.dot(unit(flat[0]), unit(flat[1])))))


def joint_angles(first: Array, long: Array, across: Array, reference: Array) -> tuple[float, float, float]:
    """A joint's flexion, abduction and rotation, in degrees, by a joint coordinate system.

    `first` is the axis the joint flexes about, carried by the bone
    above. `long` is the length of the bone below, from the joint down
    the bone. The floating axis lies square to both. `reference` is any
    direction the bone above carries that is not along `first`, and
    `across` any direction the bone below carries that is not along its
    length: flexion is read about `first` from the reference to the
    floating axis, and rotation about `long` from the floating axis to
    `across`, each by the right hand. Abduction is the angle by which
    the bone below leaves the plane across `first`, towards the way
    `first` points. A bone that lies along the first axis has no
    floating axis, and is refused.

    Which directions are chosen as `reference` and `across` shifts
    flexion and rotation by a fixed amount each, so two stances of one
    joint are compared by the difference of their angles.
    """
    floating = unit(np.cross(unit(long), unit(first)))
    return about_an_axis(reference, floating, first), off_the_hinge(first, long), about_an_axis(floating, across, long)


def bone_at(first: Array, reference: Array, flexion: float, abduction: float, rotation: float) -> tuple[Array, Array]:
    """Where three angles put the bone below a joint: its length and the direction across it, each of length one.

    The other way round from `joint_angles`, with the same `first` and
    `reference`: the stance that has those three angles. The three say
    all there is to say of a joint's turn, so a stance read as angles
    and set again from them is the stance it was.
    """
    axis = unit(first)
    flat = np.asarray(reference, dtype=np.float64) - float(np.dot(reference, axis)) * axis
    floating = _about(axis, flexion) @ unit(flat)
    lean = math.radians(abduction)
    long: Array = math.sin(lean) * axis + math.cos(lean) * np.cross(axis, floating)
    across: Array = _about(long, rotation) @ floating
    return long, across


def _about(axis: Array, degrees: float) -> Array:
    """A turn by an angle about a direction of length one, as a 3 by 3."""
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    out: Array = np.eye(3) + math.sin(math.radians(degrees)) * cross + (1 - math.cos(math.radians(degrees))) * (cross @ cross)
    return out


def abduction(hip: Array, knee: Array, other_hip: Array) -> float:
    """By how many degrees a thigh stands out sideways from the body.

    The thigh is the line from hip to knee. The angle is taken against
    the plane across the line through the two hips, and is more than
    nothing where the knee lies farther out than its hip and less where
    it lies in under the body.
    """
    return off_the_hinge(outward(hip, other_hip), np.asarray(knee, dtype=np.float64) - np.asarray(hip, dtype=np.float64))


def out_by(hip: Array, point: Array, other_hip: Array) -> float:
    """How far out sideways a point of a leg lies from its hip, along the line through the two hips. Less than nothing is in under the body."""
    return float(np.dot(np.asarray(point, dtype=np.float64) - np.asarray(hip, dtype=np.float64), outward(hip, other_hip)))


def turn_of(stance: Array, slack: float = SLACK) -> Array:
    """The turn nearest a bone's stance: its three axes as the columns of a 3 by 3, made square to one another and of length one.

    A rig holds a bone's axes to single precision, and a clip may stretch
    a bone by a hair. The nearest turn is the polar part of the matrix,
    from its singular value decomposition. A stance that is stretched by
    more than `slack`, or mirrored, is refused.
    """
    left, stretch, right = np.linalg.svd(np.asarray(stance, dtype=np.float64).reshape(3, 3))
    out: Array = left @ right
    if float(np.linalg.det(out)) < 0 or float(np.abs(stretch - 1.0).max()) > slack:
        raise ValueError("the stance is more than a turn: the bone is stretched or mirrored")
    return out


def turn_between(before: Array, after: Array, slack: float = SLACK) -> Array:
    """The turn that takes a bone from one stance to another, as a 3 by 3, both stances given in one space with a bone's three axes as columns."""
    out: Array = turn_of(after, slack) @ turn_of(before, slack).T
    return out


def as_four(turn: Array) -> tuple[float, Array]:
    """A turn as a quaternion: its real part, never less than nothing, and its three others."""
    m = np.asarray(turn, dtype=np.float64).reshape(3, 3)
    # Shepperd's choice of the largest of four, so that no small number is divided by.
    trace = float(np.trace(m))
    picks = [trace, float(m[0, 0]), float(m[1, 1]), float(m[2, 2])]
    best = int(np.argmax(picks))
    if best == 0:
        w = math.sqrt(max(1.0 + trace, 0.0)) / 2
        x, y, z = (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)
    else:
        i = best - 1
        j, k = (i + 1) % 3, (i + 2) % 3
        own = math.sqrt(max(1.0 + m[i, i] - m[j, j] - m[k, k], 0.0)) / 2
        three = [0.0, 0.0, 0.0]
        three[i] = own
        three[j] = (m[j, i] + m[i, j]) / (4 * own)
        three[k] = (m[k, i] + m[i, k]) / (4 * own)
        w = (m[k, j] - m[j, k]) / (4 * own)
        x, y, z = three
    rest: Array = np.array([x, y, z], dtype=np.float64)
    if w < 0:
        w, rest = -w, -rest
    return float(w), rest


def angle_of(turn: Array) -> float:
    """By how many degrees a turn turns, about whatever line it turns about: 0 to 180."""
    w, rest = as_four(turn)
    return math.degrees(2 * math.atan2(float(np.linalg.norm(rest)), w))


def swing_twist(turn: Array, along: Array) -> tuple[float, float]:
    """A bone's turn split in two: degrees about its own length, and degrees by which its length has swung.

    `along` is the way the bone points before the turn. The twist is
    signed by the right hand about that direction and lies between -180
    and 180. The swing is the angle between where the bone pointed and
    where it points, 0 to 180. A turn about the bone's own length is all
    twist, and one about a line across it is all swing.
    """
    axis = unit(along)
    w, rest = as_four(turn)
    twist = wrapped(math.degrees(2 * math.atan2(float(np.dot(rest, axis)), w)))
    now = np.asarray(turn, dtype=np.float64).reshape(3, 3) @ axis
    swing = math.degrees(math.acos(float(np.clip(np.dot(axis, now), -1.0, 1.0))))
    return twist, swing


def turns_front_out(along: Array, front: Array, out: Array) -> int:
    """Whether a twist by the right hand about a bone's length turns the bone's front outward: 1, or -1 where it turns it in towards the body.

    `front` is the way the animal faces and `out` is sideways and away
    from the body. A bone that points straight forward or straight out
    has no front to turn that way, and is refused.
    """
    goes = float(np.dot(np.cross(unit(along), unit(front)), unit(out)))
    if abs(goes) < 1e-9:
        raise ValueError("a twist about this bone turns its front neither out nor in")
    return 1 if goes > 0 else -1


def foretold(given: float, between: float) -> tuple[float, float]:
    """What a turn about one line is, split about another: the size of the twist and of the swing, in degrees.

    `given` is the turn in degrees and `between` the angle in degrees
    from the line turned about to the bone's own length. The twist is
    2 atan(tan(given / 2) cos(between)), and the swing is
    2 asin(sin(given / 2) sin(between)).
    """
    half, lean = math.radians(given) / 2, math.radians(between)
    return math.degrees(2 * math.atan(math.tan(half) * math.cos(lean))), math.degrees(2 * math.asin(math.sin(half) * math.sin(lean)))


def carried(before: Array, after: Array, line: Array, spin: float = 0.0) -> Array:
    """Where a bone carries a line, once it has gone from one stance to another and been spun about its own length.

    `before` and `after` are the bone's stances in one space, its three
    axes as columns with its length second, and `line` is a direction in
    that space that the bone takes with it. `spin` is a further turn of
    the bone about its own length, in degrees by the right hand, made
    once it stands as `after`. The line comes back with a length of one.
    """
    out: Array = turn_of(after) @ _about(np.array(LENGTH), spin) @ turn_of(before).T @ unit(line)
    return out


def off_its_axis(above: tuple[Array, Array], below: tuple[Array, Array], axis: Array, spin: float = 0.0) -> float:
    """How far a joint is from having turned as a hinge about an axis, in degrees: nothing for one that has only flexed.

    `above` and `below` are the two bones the joint joins, each as its
    stance before and after. `axis` is where the hinge's line lay before.
    A hinge's line is fixed in both bones, so each bone is let carry it,
    and the answer is the angle between the two places it then lies.
    `spin` is a further turn of the bone above about its own length.
    """
    return between(carried(*above, axis, spin), carried(*below, axis))


def least_off_its_axis(above: tuple[Array, Array], below: tuple[Array, Array], axis: Array) -> tuple[float, float]:
    """The spin of the bone above about its own length that leaves a joint nearest a hinge, and how far from one it is then: both in degrees.

    The spin is by the right hand about the bone above's length as it
    stands after, and is the one `off_its_axis` takes. As that bone
    spins it carries the axis round a cone about its own length, and the
    bone below holds the axis in one place. The two come nearest where
    they lie to one side of that length, and are then apart by the
    difference of the angles by which each leans out of the plane
    across it. No spin brings them nearer. An axis that either bone
    carries along the bone above's length has no side to lie to, and is
    refused.
    """
    length: Array = turn_of(above[1])[:, 1]
    mine, wanted = carried(*above, axis), carried(*below, axis)
    flat = [line - float(np.dot(line, length)) * length for line in (mine, wanted)]
    if min(float(np.linalg.norm(line)) for line in flat) < 1e-9:
        raise ValueError("the axis lies along the bone above, and no spin of that bone moves it")
    return about_an_axis(mine, wanted, length), abs(off_the_hinge(length, wanted) - off_the_hinge(length, mine))


def least_foretold(given: float, line: Array, length: Array, axis: Array) -> float:
    """The least a joint can be left off its axis by a turn of the bone above it, foretold from the turn alone: in degrees.

    The bone above is turned by `given` degrees about `line`, by the
    right hand, and the bone below stays. `length` is the way the bone
    above runs before the turn and `axis` the joint's axis then. Spinning
    the bone above about its own length cannot change how far the axis
    the bone below holds leans out of the plane across it, so that lean
    is the least, and Rodrigues' formula for a turned line gives it with
    no stance read. For an axis square to the bone, and a line in the
    plane through the bone square to the axis, its sine is the turn's
    sine times the sine of the angle between bone and line: a bone that
    runs along the line it is turned about asks nothing of the joint
    below, and one that leans from it asks more the farther it leans.
    """
    about, bone, held = unit(line), unit(length), unit(axis)
    turn = math.radians(given)
    lean = (
        math.cos(turn) * float(np.dot(held, bone))
        + math.sin(turn) * float(np.dot(held, np.cross(about, bone)))
        + (1.0 - math.cos(turn)) * float(np.dot(about, bone)) * float(np.dot(about, held))
    )
    return abs(math.degrees(math.asin(max(-1.0, min(1.0, lean)))))
