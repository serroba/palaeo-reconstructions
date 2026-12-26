"""Turn a knee out beside a body: the arithmetic `tools/rex_knees.py` leaves to no one else.

A leg whose hip and ankle are set has one freedom left. Its knee may lie
anywhere on a circle about the line from the hip to the ankle, and the
angle round that circle is the swivel angle of Tolani, Goswami and
Badler (2000). Turning the thigh and the shank as one about that line
moves the knee and nothing else: the hip stays, the ankle stays, the
knee keeps its bend, and a foot that is turned back by as much stays
where it was.

A thigh may also be held to a limit: `stands_out` says how far it
stands out sideways from the body with its knee turned by an angle,
which is the hip's abduction, and `farthest` gives the largest angle
that keeps it within a limit.

Nothing here knows of Blender. A turn is a 4 by 4 matrix that takes a
point written as a column to where the turn puts it, the way Blender
writes one. Angles are in radians and follow the right hand about the
line from its first point to its second.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def about(first: Array, second: Array, angle: float) -> Array:
    """The turn by an angle about the line from one point to another."""
    start = np.asarray(first, dtype=np.float64)
    line = np.asarray(second, dtype=np.float64) - start
    length = float(np.linalg.norm(line))
    if length <= 0:
        raise ValueError("a line needs two different points")
    x, y, z = line / length
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    turn = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)
    out: Array = np.eye(4)
    out[:3, :3] = turn
    out[:3, 3] = start - turn @ start
    return out


def own(pose: Array, turn: Array) -> Array:
    """A turn of the whole rig's space as one bone's own axes see it.

    A bone that stands at `pose` and is to be turned by `turn` has its own
    keyed turn followed by this one. For a bone that is to stay where it
    is while the bone it hangs from is turned, give the turn undone.
    """
    seen: Array = np.linalg.inv(np.asarray(pose, dtype=np.float64)) @ np.asarray(turn, dtype=np.float64) @ np.asarray(pose, dtype=np.float64)
    return seen


def bow(hip: Array, ankle: Array, knee: Array) -> Array:
    """From the line between a hip and an ankle straight out to the knee."""
    start = np.asarray(hip, dtype=np.float64)
    line = np.asarray(ankle, dtype=np.float64) - start
    length = float(np.linalg.norm(line))
    if length <= 0:
        raise ValueError("the hip and the ankle are in the same place")
    line = line / length
    reach = np.asarray(knee, dtype=np.float64) - start
    out: Array = reach - float(np.dot(reach, line)) * line
    return out


def outward(hip: Array, ankle: Array, knee: Array, side: Array) -> int:
    """Which way about the line from hip to ankle takes the knee towards `side`: 1, or -1 for the other way.

    A small turn about the line moves the knee across both the line and
    its own bow. A knee that lies on the line, or one that a turn would
    move neither towards the side nor away from it, has no way out.
    """
    line = np.asarray(ankle, dtype=np.float64) - np.asarray(hip, dtype=np.float64)
    goes = float(np.dot(np.cross(line, bow(hip, ankle, knee)), np.asarray(side, dtype=np.float64)))
    if abs(goes) < 1e-12:
        raise ValueError("the knee has no way out to that side")
    return 1 if goes > 0 else -1


def moved(hip: Array, ankle: Array, knee: Array, angle: float) -> float:
    """How far a turn by an angle about the line from hip to ankle carries the knee: the chord of its circle."""
    return float(2 * np.linalg.norm(bow(hip, ankle, knee)) * abs(np.sin(angle / 2)))


def _out(hip: Array, ankle: Array, knee: Array, other_hip: Array) -> tuple[float, float, float]:
    """Three numbers a, b and c: with its knee turned outward by an angle, a thigh stands out by the angle whose sine is a + b cos(angle) + c sin(angle).

    The line from hip to knee is the part of it along the line from hip
    to ankle, which a turn leaves, and the bow, which a turn carries
    round. Each is asked how far it reaches towards the side: away from
    the other hip. Outward is the way that takes the knee to that side,
    so c is never less than nothing.
    """
    start = np.asarray(hip, dtype=np.float64)
    side = start - np.asarray(other_hip, dtype=np.float64)
    reach = np.asarray(knee, dtype=np.float64) - start
    line = np.asarray(ankle, dtype=np.float64) - start
    if float(np.linalg.norm(side)) <= 0 or float(np.linalg.norm(reach)) <= 0:
        raise ValueError("the two hips are in one place, or the hip and the knee are")
    side = side / float(np.linalg.norm(side))
    out = bow(hip, ankle, knee)
    along = reach - out
    across = np.cross(line / float(np.linalg.norm(line)), out)
    length = float(np.linalg.norm(reach))
    return float(np.dot(along, side)) / length, float(np.dot(out, side)) / length, abs(float(np.dot(across, side))) / length


def stands_out(hip: Array, ankle: Array, knee: Array, other_hip: Array, angle: float = 0.0) -> float:
    """How far a thigh stands out sideways from the body, in degrees, with its knee turned outward by an angle in radians.

    It is the angle by which the line from hip to knee stands out of the
    plane across the line through the two hips: the hip's abduction.
    More than nothing where the knee lies farther out than its hip. A
    knee with no way out cannot be turned outward, and is refused for
    any angle but none.
    """
    a, b, c = _out(hip, ankle, knee, other_hip)
    if angle and c < 1e-12:
        raise ValueError("the knee has no way out to that side")
    return float(np.degrees(np.arcsin(np.clip(a + b * np.cos(angle) + c * np.sin(angle), -1.0, 1.0))))


def farthest(hip: Array, ankle: Array, knee: Array, other_hip: Array, limit: float, most: float) -> float:
    """The largest angle, in degrees and no more than `most`, by which a knee may be turned outward with its thigh held to a limit.

    The thigh stands no farther out than `limit` degrees at that angle
    and at every smaller one. A thigh that stands out past the limit
    before its knee is turned may not be turned at all, and gets
    nothing. One that the whole of `most` leaves within the limit gets
    `most`.
    """
    if most < 0:
        raise ValueError("a knee cannot be turned by less than nothing")
    a, b, c = _out(hip, ankle, knee, other_hip)
    held = float(np.sin(np.radians(limit)))

    def over(angle: float) -> float:
        return a + b * float(np.cos(np.radians(angle))) + c * float(np.sin(np.radians(angle))) - held

    if over(0.0) > 0:
        return 0.0
    # The sine of how far the thigh stands out is one wave of the angle, so a twentieth of a degree cannot step over a crossing and back.
    steps = np.linspace(0.0, most, max(2, int(np.ceil(most / 0.05)) + 1))
    past = a + b * np.cos(np.radians(steps)) + c * np.sin(np.radians(steps)) - held > 0
    if not past.any():
        return float(most)
    first = int(np.argmax(past))
    low, high = float(steps[first - 1]), float(steps[first])
    for _ in range(60):
        middle = (low + high) / 2
        if over(middle) > 0:
            high = middle
        else:
            low = middle
    return low


def least(counts: Sequence[float], allowed: float) -> int:
    """The first of some counts that is no more than what is allowed, or else the first of the fewest."""
    if not len(counts):
        raise ValueError("there is nothing to choose from")
    for at, count in enumerate(counts):
        if count <= allowed:
            return at
    return int(np.argmin(np.asarray(counts, dtype=np.float64)))


def eased(needed: Sequence[float], reach: int, around: bool) -> Array:
    """What each frame needs, made to rise and fall gently and never to fall short.

    Each frame first takes the most that any frame within `reach` of it
    needs, and then the mean of that over the same frames. The mean of
    those is never less than what the frame itself needs. `around` says
    the last frame is followed by the first again; otherwise the frames
    before the first and after the last need nothing.
    """
    if reach < 0:
        raise ValueError("a reach cannot be less than nothing")
    given = np.asarray(needed, dtype=np.float64)
    if (given < 0).any():
        raise ValueError("a frame cannot need less than nothing")
    count = len(given)
    if not count or not reach:
        return given.copy()

    def spread(values: Array) -> Array:
        """Each frame beside the frames within reach of it. A clip that ends comes back shorter by a reach at each end."""
        if around:
            return np.stack([np.roll(values, shift) for shift in range(-reach, reach + 1)])
        return np.stack([values[shift : len(values) - 2 * reach + shift] for shift in range(2 * reach + 1)])

    # A clip that ends is followed out past each end, so that the frames there count what the last frames need.
    start = given if around else np.concatenate([np.zeros(2 * reach), given, np.zeros(2 * reach)])
    most: Array = spread(start).max(axis=0)
    out: Array = spread(most).mean(axis=0)
    return out


def between(values: Sequence[float], times: Sequence[float], length: float | None = None) -> Array:
    """What whole frames hold, read at any moments: straight lines between one frame and the next.

    `values` are for frames 0, 1, 2 and so on. With a `length`, the clip
    comes round to its first frame again at that moment, which need not
    be a whole frame; without one, a moment past the last frame takes the
    last frame's.
    """
    held = np.asarray(values, dtype=np.float64)
    if not len(held):
        raise ValueError("there are no frames to read")
    frames = np.arange(len(held), dtype=np.float64)
    asked = np.asarray(times, dtype=np.float64)
    if length is not None and length <= frames[-1]:
        raise ValueError("a clip cannot come round before its last frame")
    out: Array = np.interp(asked, frames, held) if length is None else np.interp(asked % length, np.append(frames, length), np.append(held, held[0]))
    return out


def same_side(turns: Array) -> Array:
    """A run of turns written as four numbers each, every one on the side of the one before it.

    Four numbers and their negatives are one turn. Between two keys a
    player draws straight lines from number to number, so two keys on
    opposite sides would take the bone the long way round.
    """
    out: Array = np.array(turns, dtype=np.float64)
    for at in range(1, len(out)):
        if float(np.dot(out[at], out[at - 1])) < 0:
            out[at] = -out[at]
    return out
