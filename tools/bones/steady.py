"""Hold a head still at the end of a neck while the body walks on under it.

**The head.** Many birds that walk hold the head still over the ground for a
part of every step, and then thrust it ahead to where it is held next. Told how
long a step is and for which share of it the head is held, that is a course
with nothing left to choose but how the thrust goes. It goes as smoothly as
can be from rest to rest, or, where a living head starts more sharply than it
comes to rest, with its first half hurried by one number.

**The neck.** Seen from the side it is a row of lengths with a joint before
each. Every joint has a middle and a reach each way, in degrees, more than
nothing where the head's end goes up. Of all the ways the row can lie with its
far end where the head is, the one is taken whose joints are nearest to their
middles, each told in its own reach, with none beyond it. That is a choice and
not a law: no muscle is asked. What it finds can be held to pictures of living
animals, which is the reason to find it so rather than draw it.

**The frames.** A neck that lay bent aside and wrung in a scanner must be laid
out before it can be bent again. Each length is given the way it points and
the way its back faces. The back's way is carried along the neck from the body
without being wrung, and what is then missing at the head is wrung in only
where the joints let it.

It knows of no animal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .simm import Array

Flags = NDArray[np.bool_]

# How near the far end is put to its place and how far it is moved in one round at most, both as shares of the row, and in how many rounds at most.
NEAR, LEAP, ROUNDS = 1e-6, 0.05, 200
# In how many steps the pull on the far end is sought in each round, and how often a step that makes it worse is halved.
SOUGHT, HALVED = 30, 12
# What is still to go must shrink by this share in a step, or in a round, or it is given up as out of reach.
SHRINKS = 1e-3


def thrust(share: Array, sharp: float = 1.0) -> Array:
    """How much of a way is gone at each share of its time, from rest to rest with no sudden push. Less than one for `sharp` has it start sooner and come to rest more slowly."""
    at = np.clip(share, 0.0, 1.0) ** sharp
    out: Array = at**3 * (10.0 - 15.0 * at + 6.0 * at**2)
    return out


def held(moments: int, steps: int, step: float, share: float, begins: float, sharp: float = 1.0) -> tuple[Array, Flags]:
    """How far ahead the head is at each moment of a stride of so many steps, and when it is held still. It is held for such a share of each step, and a thrust begins so far into a step, as a share of it."""
    if not 0.0 <= share < 1.0:
        raise ValueError("a head cannot be held for the whole of a step and still get on")
    at = steps * np.arange(moments) / moments - begins
    whole = np.floor(at)
    gone = at - whole
    along: Array = step * (whole + thrust(gone / (1.0 - share), sharp))
    return along, gone >= 1.0 - share


@dataclass(frozen=True)
class Neck:
    """A row of lengths, from the body to the head: how long each is, and the middle and the reach of the joint before it, in degrees."""

    long: Array
    middle: Array
    reach: Array

    def __post_init__(self) -> None:
        if not len(self.long) == len(self.middle) == len(self.reach):
            raise ValueError("every length needs one joint before it")
        if (self.reach <= 0.0).any() or (self.long <= 0.0).any():
            raise ValueError("a length or the reach of a joint is not more than nothing")


def along(neck: Neck, base: Array, bends: Array) -> Array:
    """Where the joints and the far end are, ahead and up of the first joint, at every moment. `base` is how steeply the body before the neck points up."""
    ways = np.radians(base[:, None] + np.cumsum(bends, axis=1))
    steps = neck.long[:, None] * np.stack([np.cos(ways), np.sin(ways)], axis=-1)
    return np.concatenate([np.zeros((len(base), 1, 2)), np.cumsum(steps, axis=1)], axis=1)


def used(neck: Neck, bends: Array) -> Array:
    """How much of its reach every joint uses: none at its middle, and one at its end."""
    out: Array = (bends - neck.middle) / neck.reach
    return out


def eased(neck: Neck, ways: Array, need: Array, push: Array) -> tuple[Array, Array]:
    """The bends nearest to their middles that add up to `need` when each degree of a joint goes so far, none beyond its reach, and the pull on the far end that holds them there, sought from `push`.

    The bends follow from the pull, two numbers at every moment, which is found
    by Newton's steps. A joint at the end of its reach gives no more.
    """
    weigh, low, high = neck.reach**2, neck.middle - neck.reach, neck.middle + neck.reach
    still = 1e-9 * float(neck.long.sum()) ** 2 * np.eye(2)

    def found(asked: Array) -> tuple[Array, Array, Array]:
        plain = neck.middle + weigh * np.einsum("knd,kd->kn", ways, asked)
        bends = np.clip(plain, low, high)
        return bends, (plain > low) & (plain < high), need - np.einsum("kn,knd->kd", bends, ways)

    bends, free, gap = found(push)
    for _ in range(SOUGHT):
        pull = np.einsum("kn,knd,kne->kde", np.where(free, weigh, 0.0), ways, ways) + still
        step = np.linalg.solve(pull, gap[..., None])[..., 0]
        far = np.linalg.norm(gap, axis=1)
        after, loose, left = found(push + step)
        for _ in range(HALVED):
            worse = np.linalg.norm(left, axis=1) > far
            if not worse.any():
                break
            step[worse] *= 0.5
            after, loose, left = found(push + step)
        push, bends, free, gap = push + step, after, loose, left
        near = np.linalg.norm(gap, axis=1)
        if not ((near > 1e-3 * NEAR * float(neck.long.sum())) & (near < (1.0 - SHRINKS) * far)).any():
            break
    return bends, push


def bent(neck: Neck, base: Array, goal: Array, begin: Array | None = None) -> tuple[Array, Flags]:
    """The bends at every moment that put the far end at `goal` with every joint as near its middle as can be, and whether the end got there.

    The row begins with every joint at its middle, or as `begin` has it, which
    is sooner done where that is an answer for a place near by. Its far end is brought to
    its place in short moves. For each the row is taken to move in straight
    lines, and the bends asked for anew.
    """
    total = float(neck.long.sum())
    bends, push = np.tile(neck.middle, (len(base), 1)) if begin is None else begin, np.zeros((len(base), 2))
    before = np.full((len(base), 1), np.inf)
    for _ in range(ROUNDS):
        places = along(neck, base, bends)
        gap = goal - places[:, -1]
        far = np.linalg.norm(gap, axis=1, keepdims=True)
        if not ((far < NEAR * total) | (far < (1.0 - SHRINKS) * before)).any():
            break
        before = far
        arms = places[:, -1:] - places[:, :-1]
        # How the far end goes as each joint goes up by a degree.
        ways = np.radians(np.stack([-arms[..., 1], arms[..., 0]], axis=-1))
        move = gap * np.minimum(1.0, LEAP * total / np.maximum(far, 1e-300))
        wanted, push = eased(neck, ways, move + np.einsum("kn,knd->kd", bends, ways), push)
        most = float(np.abs(wanted - bends).max())
        bends = wanted
        if most < 1e-9:
            break
    there: Flags = np.linalg.norm(goal - along(neck, base, bends)[:, -1], axis=1) < NEAR * total
    return bends, there


def effort(neck: Neck, bends: Array) -> float:
    """How far from their middles the joints are, as the root of the mean over all of them and all moments, in shares of their reach."""
    return float(np.sqrt((used(neck, bends) ** 2).mean()))


def repeat(values: Array, step: float, least: float, most: float) -> tuple[float, float]:
    """After how long something told at even steps comes again, sought between two lengths, and how strongly, where one is wholly."""
    window = 2 * round(0.5 * (least + most) / step) + 1
    wide = np.pad(values, window // 2, mode="edge")
    waves = values - np.convolve(wide, np.ones(window) / window, "valid")
    size = float(waves @ waves)
    # What is left of a row with no waves is only its rounding.
    if size <= 1e-20 * float(values @ values):
        raise ValueError("there are no waves in what is asked")
    far = np.arange(round(least / step), round(most / step) + 1)
    far = far[far < len(values)]
    like = np.array([float(waves[:-n] @ waves[n:]) for n in far]) / size
    best = int(np.argmax(like))
    return float(far[best] * step), float(like[best])


def evenly(points: Array, count: int) -> Array:
    """A line through some places, told again by so many lengths that are as long as each other, measured along it."""
    far = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    at = np.linspace(0.0, far[-1], count + 1)
    return np.column_stack([np.interp(at, far, points[:, n]) for n in range(points.shape[1])])


def turned(one: Array, other: Array) -> Array:
    """The least turn that brings one way, of length one, to another."""
    axis, along_ = np.cross(one, other), float(one @ other)
    if along_ < -1.0 + 1e-9:
        raise ValueError("a length points straight back along the one before it")
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    out: Array = np.eye(3) + skew + skew @ skew / (1.0 + along_)
    return out


def frames(joints: Array, body: Array, head: Array, lets: Array) -> tuple[Array, float]:
    """For every length of a line, the way it points, the way its back faces and the way to its side, as the columns of a turn, and how far the line is wrung in all, in degrees.

    `body` and `head` have the same three ways of what is before the line and
    behind it. `lets` is how much of the wringing each joint lets in, from the
    one at the body to the one at the head, which is one more than there are
    lengths.
    """
    ways = np.diff(joints, axis=0)
    ways = ways / np.linalg.norm(ways, axis=1, keepdims=True)
    if len(lets) != len(ways) + 1:
        raise ValueError("the wringing must be told for every joint, the head's too")
    plain, last = [], body
    for way in ways:
        last = turned(last[:, 0], way) @ last
        plain.append(last)
    there = turned(last[:, 0], head[:, 0]) @ last
    wrung = float(np.degrees(np.arctan2(there[:, 2] @ head[:, 1], there[:, 1] @ head[:, 1])))
    given = wrung * np.cumsum(lets)[:-1] / np.sum(lets)
    out = []
    for one, angle in zip(plain, np.radians(given), strict=True):
        c, s = np.cos(angle), np.sin(angle)
        out.append(np.column_stack([one[:, 0], c * one[:, 1] + s * one[:, 2], c * one[:, 2] - s * one[:, 1]]))
    return np.array(out), wrung
