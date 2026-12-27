"""Weigh a model read from a SIMM joint file, and say whether its weight falls over what it stands on.

A joint file gives a segment a mass and says where its mass centre lies in
the segment's own frame. Placed by its coordinates, the model then has one
mass centre of its own: each segment's, weighted by its mass.

Whether something standing still stays standing is the oldest test in
legged machines, McGhee and Frank's of 1968: the point of the ground under
the mass centre has to lie inside the support polygon, the outline round
everything that touches the ground. It is a test of statics. It says
nothing of a body that is moving, of the forces at its joints or of whether
muscle could hold the pose, and it is necessary for standing and not enough
for it.

`touching` says what of a foot is on the ground, from the centres of its
joints and not from its bones. With both feet side by side the outline is
taken along one direction at a time: how far the point under the mass
centre lies inside the stretch of ground the feet cover, along the way the
animal faces or across it. With the feet apart, or one of them lifted,
`outline` is the polygon itself and `within` how far inside it a point of
the ground lies, which robotics calls the static stability margin.

`moment` is what a solver needs to move the weight: mass times distance
along a direction, summed down one leg, and how fast that changes with each
coordinate. `tools/bones/stand.py` takes it as something to make least.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from . import simm, stand
from .simm import Array
from .stand import Link

# How far above where it rests a joint of the toe may lie and the toe behind it still count as lying on the ground, in the model's units.
FLAT = 1e-3
# Twice the area of a triangle of three points of the ground below which they are taken to lie in one line.
IN_LINE = 1e-12

Carried = tuple[tuple[simm.Segment, Link], ...]


def weighed(model: simm.Model, world: Mapping[str, Array]) -> tuple[float, Array]:
    """The mass of the segments placed, and where their one mass centre lies."""
    total = 0.0
    summed = np.zeros(3)
    for name, at in world.items():
        one = model.segments[name]
        total += one.mass
        summed += one.mass * simm.moved(np.array([one.centre], dtype=np.float64), at)[0]
    if total <= 0.0:
        raise ValueError("the segments placed have no mass, so they have no mass centre")
    return total, summed / total


def carried(model: simm.Model, root: str, end: str) -> Carried:
    """The segments on the way from `root` to `end`, `root` left out, each with the joint that leads to it."""
    return tuple((model.segments[joint.child if forward else joint.parent], (joint, forward)) for joint, forward in stand.chain(model, root, end))


def moment(model: simm.Model, at: Array, load: Carried, values: Mapping[str, float], along: Sequence[float]) -> tuple[float, dict[str, float]]:
    """Mass times distance along a direction, summed over the segments carried, and how fast it changes with each coordinate, per degree.

    `at` is where the segment the load hangs from stands, and the distance
    is measured in the frame it stands in.
    """
    # A row that, set against a point of the frame `at` leads from, gives how far along the direction it lies.
    way = np.array(along, dtype=np.float64) @ at[:3, :]
    total = 0.0
    grows: dict[str, float] = {}
    walked = stand.running(stand.crossed(model, [link for _, link in load], values))
    for (one, _), (across, change) in zip(load, walked, strict=True):
        if not one.mass:
            continue
        centre = np.array([*one.centre, 1.0])
        total += one.mass * float(way @ across @ centre)
        for name, grown in change.items():
            grows[name] = grows.get(name, 0.0) + one.mass * float(way @ grown @ centre)
    return total, grows


def touching(model: simm.Model, world: Mapping[str, Array], rest: Mapping[str, Array], marks: Sequence[str], flat: float = FLAT) -> Array:
    """The points of one foot that are on the ground: the centres of the joints named, from the ground up.

    The first two always count: the segment between them is the one joined
    to the ground, and it lies on it whatever the pose. Each later one
    counts only while it, and every one before it, is no farther than
    `flat` above where it rests, which is while the segment that ends at it
    still lies on the ground too.
    """
    if len(marks) < 2:
        raise ValueError("a foot touches the ground along a segment, which takes two joints to say")
    joints = {joint.name: joint for joint in model.joints}
    out = []
    for k, name in enumerate(marks):
        here = simm.centre(model, joints[name], world)
        if k >= 2 and here[1] - simm.centre(model, joints[name], rest)[1] > flat:
            break
        out.append(here)
    return np.array(out)


def inside(at: float, stretch: Sequence[float]) -> float:
    """How far inside a stretch a place lies: to its nearer end, and less than nothing when it is outside."""
    low, high = min(stretch), max(stretch)
    return min(at - low, high - at)


def covered(points: Array, along: Sequence[float]) -> tuple[float, float]:
    """The stretch points cover along a direction: the least and the greatest distance along it."""
    far = np.asarray(points, dtype=np.float64) @ np.array(along, dtype=np.float64)
    return float(far.min()), float(far.max())


def outline(points: Array) -> Array:
    """The support polygon: the corners of the smallest outline round points of the ground, in order round it.

    Each point is two numbers, how far forward and how far to the side.
    Points that all lie in one line give its two ends, and one point gives
    itself: an outline with no area.
    """
    flat = sorted({(float(forward), float(aside)) for forward, aside in np.asarray(points, dtype=np.float64).reshape(-1, 2)})
    if len(flat) <= 2:
        return np.array(flat, dtype=np.float64).reshape(-1, 2)

    def half(row: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        kept: list[tuple[float, float]] = []
        for here in row:
            while len(kept) >= 2 and (kept[-1][0] - kept[-2][0]) * (here[1] - kept[-2][1]) - (kept[-1][1] - kept[-2][1]) * (here[0] - kept[-2][0]) <= IN_LINE:
                kept.pop()
            kept.append(here)
        return kept

    # Andrew's monotone chain: the lower side from left to right, then the upper side back.
    return np.array(half(flat)[:-1] + half(flat[::-1])[:-1], dtype=np.float64)


def within(at: Sequence[float] | Array, corners: Array) -> float:
    """How far inside an outline a point of the ground lies: its distance to the nearest side, and less than nothing outside.

    An outline with no area has no inside, so on a line or a point the
    answer is nothing at best: the distance from it, counted below nothing.
    """
    here = np.asarray(at, dtype=np.float64)
    round_it = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if not len(round_it):
        raise ValueError("an outline takes at least one point")
    starts, ends = round_it, np.roll(round_it, -1, axis=0)
    sides = ends - starts
    long = np.maximum((sides * sides).sum(axis=1), 1e-300)
    share = np.clip(((here - starts) * sides).sum(axis=1) / long, 0.0, 1.0)
    away = float(np.linalg.norm(here - (starts + share[:, None] * sides), axis=1).min())
    if len(round_it) < 3:
        return -away
    # Inside, the point is on the same hand of every side, whichever way round the corners are given.
    left = sides[:, 0] * (here[1] - starts[:, 1]) - sides[:, 1] * (here[0] - starts[:, 0])
    return away if bool((left >= 0.0).all() or (left <= 0.0).all()) else -away
