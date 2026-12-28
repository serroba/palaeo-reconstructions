"""Set a jointed model's two hip joints a chosen distance apart, and carry another frame's bones on its pelvis.

A SIMM joint file hangs both legs of an animal from one segment, each by a
joint that holds the leg's first segment at a fixed place in that segment's
frame. How far apart those two places lie across the animal is a pair of
numbers in the file. Where another specimen says the hips were further
apart or nearer, the model can be given that distance: each joint is moved
by the same amount, out from the place midway between them or in towards
it, and nothing else of the file is changed.

Nothing here knows which way the file's axes run or which sign its joints
are written with. Where a joint holds its segment is read from the model
placed at rest, a joint is moved by trying it, and a joint whose number
does not move its segment straight across is refused.

A joint file also gives each segment a mass centre, and it can put the
centre of the segment the legs hang from to one side of the place midway
between the hips. `centred` puts it across at that place. That is a change
to what the file says and is for showing what the file's choice does.

`riding` is how another animal's bones, in a frame of their own, are drawn
on the model: turned back by a turn that takes the model's frame to theirs,
with one of their points put at one of the model's.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import simm
from .simm import Array

# The moves of a joint that shift it, and the axis of a frame each shifts along.
SHIFTS = ("tx", "ty", "tz")
ACROSS = "tz"
# How near to one a metre of a joint's move has to move its segment, and how far apart two places have to be to be told apart, in metres.
EXACT = 1e-9


def along(move: str) -> int:
    """The axis a move shifts along."""
    if move not in SHIFTS:
        raise ValueError(f"{move} is not a move that shifts a joint: one of {', '.join(SHIFTS)}")
    return SHIFTS.index(move)


def held(model: simm.Model, name: str) -> simm.Joint:
    """A joint of the model, by name."""
    for joint in model.joints:
        if joint.name == name:
            return joint
    raise ValueError(f"{name} is no joint of this model")


def hang(model: simm.Model, right: str, left: str) -> tuple[str, str, str]:
    """The segment two joints both hang a segment from, and the segment each of them hangs from it."""
    one, two = held(model, right), held(model, left)
    shared = {one.parent, one.child} & {two.parent, two.child}
    if right == left or len(shared) != 1:
        raise ValueError(f"{right} and {left} do not hang two segments from one third")
    (both,) = shared
    return both, next(name for name in (one.parent, one.child) if name != both), next(name for name in (two.parent, two.child) if name != both)


def places(model: simm.Model, right: str, left: str) -> tuple[Array, Array]:
    """Where each joint holds its segment's own origin, at rest, in the frame of the segment both hang from."""
    both, one, two = hang(model, right, left)
    world = simm.placed(model, None, both)
    return world[one][:3, 3].copy(), world[two][:3, 3].copy()


def apart(model: simm.Model, right: str, left: str, move: str = ACROSS) -> float:
    """How far apart two joints hold their segments, along the axis a move shifts along."""
    axis = along(move)
    one, two = places(model, right, left)
    return abs(float(two[axis] - one[axis]))


def middle(model: simm.Model, right: str, left: str, move: str = ACROSS) -> float:
    """Where midway between the two joints lies along that axis, in the frame of the segment both hang from."""
    axis = along(move)
    one, two = places(model, right, left)
    return float(one[axis] + two[axis]) / 2


def shifted(model: simm.Model, name: str, move: str, by: float) -> simm.Model:
    """The model with one joint's move made larger by so much."""
    along(move)
    joint = held(model, name)
    now = joint.moves[move]
    if now.function is not None:
        raise ValueError(f"{name}'s {move} follows a coordinate and is not one number to change")
    moves = {**joint.moves, move: replace(now, constant=now.constant + by)}
    return replace(model, joints=tuple(replace(one, moves=moves) if one.name == name else one for one in model.joints))


def spread(model: simm.Model, to: float, right: str, left: str, move: str = ACROSS) -> simm.Model:
    """The model with its two joints `to` apart: each moved by the same amount, out from the place midway between them or in towards it."""
    axis = along(move)
    if not to > 0:
        raise ValueError("two joints are set some way apart: more than nought")
    one, two = places(model, right, left)
    gap = float(two[axis] - one[axis])
    if abs(gap) <= EXACT:
        raise ValueError(f"{right} and {left} hold their segments at one place along {move}, so neither is to a side of the other")
    side = 1.0 if gap > 0 else -1.0
    midway = float(one[axis] + two[axis]) / 2
    out = model
    for which, (name, at, want) in enumerate(((right, one, midway - side * to / 2), (left, two, midway + side * to / 2))):
        # What a metre of this joint's move does to where it holds its segment.
        moved = places(shifted(out, name, move, 1.0), right, left)[which] - at
        rate = float(moved[axis])
        rest = np.delete(moved, axis)
        if abs(abs(rate) - 1.0) > EXACT or float(np.abs(rest).max()) > EXACT:
            raise ValueError(f"{name}'s {move} does not move its segment straight along that axis")
        out = shifted(out, name, move, (want - float(at[axis])) / rate)
    return out


def centred(model: simm.Model, right: str, left: str, move: str = ACROSS) -> simm.Model:
    """The model with the mass centre of the segment both joints hang from put midway between them along that axis."""
    axis = along(move)
    both, _, _ = hang(model, right, left)
    segment = model.segments[both]
    if not segment.mass > 0:
        raise ValueError(f"{both} is given no mass, so it has no mass centre to put anywhere")
    centre = list(segment.centre)
    centre[axis] = middle(model, right, left, move)
    return replace(model, segments={**model.segments, both: replace(segment, centre=(centre[0], centre[1], centre[2]))})


def turning(about: Array) -> Array:
    """The turn that three angles in degrees stand for: about the axis they point along, by as many degrees as they are long."""
    about = np.asarray(about, dtype=np.float64)
    if about.shape != (3,):
        raise ValueError("a turn is given as three angles, one about each axis")
    angle = float(np.linalg.norm(about))
    if angle == 0.0:
        return np.eye(3)
    x, y, z = about / angle
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    out: Array = np.eye(3) + np.sin(np.radians(angle)) * cross + (1.0 - np.cos(np.radians(angle))) * (cross @ cross)
    return out


def riding(turn: Array, theirs: Array, ours: Array) -> Array:
    """The matrix that brings a place in another frame into ours: turned back by `turn`, which takes our frame's directions to theirs, with their point `theirs` put at our point `ours`."""
    turn = np.asarray(turn, dtype=np.float64)
    if turn.shape != (3, 3) or not np.allclose(turn @ turn.T, np.eye(3), atol=1e-9) or np.linalg.det(turn) < 0:
        raise ValueError("a frame is turned by a turn: three by three, and neither stretched nor mirrored")
    out: Array = np.eye(4)
    out[:3, :3] = turn.T
    out[:3, 3] = np.asarray(ours, dtype=np.float64) - turn.T @ np.asarray(theirs, dtype=np.float64)
    return out
