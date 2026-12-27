"""Plan an armature from a SIMM joint file: one bone to a segment, turned where and as the joint file turns it.

A SIMM model is a tree of segments from whichever one its authors held
still. An armature is a tree too, but from the segment an animator holds:
for a leg, the pelvis. The joints between the segments are the same joints
either way, since a joint says where two segments lie to one another and
not which of them is still.

`plan` walks the joints from a chosen root and gives each segment a bone:

- its head at the centre of the joint to its parent, which must be the
  segment's own origin;
- its axes the segment's own under other names, so that the bone's Y runs
  down the segment toward the next joint, as an armature's bones do. Where
  a joint's three axes are tilted from its frame's but square to one
  another, as a tail's are that follow its curve, the bone's axes are the
  joint's;
- three turns about those axes, in the order that brings the segment to
  where the joint file puts it. Each turn is a straight line of one
  coordinate between the ends of the range its authors gave, and stays at
  those ends beyond them.

`posed` then stands the bones as an armature does, parent before child, so
a plan can be checked against the reader with no armature built.

What an armature of turning bones cannot hold is refused and not
approximated: a joint that slides as it turns, one that does not turn about
the origin of the segment hung from it, one already turned at rest, one
whose axes are neither its frame's own nor square to one another, and
joints that close a loop.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from . import simm
from .simm import Array

AXES = "XYZ"
FORE, LAST = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
# How long a bone is drawn when no one bone follows it, in the model's units.
LEAF = 0.3
EXACT = 1e-9


@dataclass(frozen=True)
class Turn:
    """One turn of a bone about one of its own axes: degrees at each end of a coordinate's range."""

    axis: int
    coordinate: str | None = None
    low: tuple[float, float] = (0.0, 0.0)
    high: tuple[float, float] = (0.0, 0.0)
    rest: float = 0.0


@dataclass(frozen=True)
class Bone:
    """A segment as an armature holds it, standing at rest."""

    name: str
    parent: str | None
    joint: str | None
    head: Array
    # Columns: the bone's own X, Y and Z at rest, in the frame the model stands in.
    axes: Array
    # Columns: the same three, in the segment's frame.
    within: Array
    length: float
    # In the order they are applied.
    turns: tuple[Turn, ...]

    @property
    def mode(self) -> str:
        """The order of the turns as an armature names it, first applied first."""
        return "".join(AXES[turn.axis] for turn in self.turns) or AXES


def own_axis(vector: Array) -> tuple[int, float]:
    """Which of a frame's axes a direction is, and whether it runs along it or against it."""
    unit = vector / np.linalg.norm(vector)
    index = int(np.argmax(np.abs(unit)))
    if abs(abs(float(unit[index])) - 1.0) > EXACT:
        raise ValueError("a direction that is not one of its frame's own axes")
    return index, float(np.sign(unit[index]))


def laid(joint: simm.Joint | None) -> Array:
    """The three directions a segment's bone may run along and turn about, as columns, in the segment's frame.

    They are the frame's own axes when the joint's are, as every joint's of
    a published leg are. A joint whose axes are tilted from its frame's but
    square to one another gives its own.
    """
    if joint is None:
        return np.eye(3)
    axes = np.array(joint.axes, dtype=np.float64).T
    axes = axes / np.linalg.norm(axes, axis=0)
    if all(abs(float(np.abs(axes[:, k]).max()) - 1.0) <= EXACT for k in range(3)):
        return np.eye(3)
    if float(np.abs(axes.T @ axes - np.eye(3)).max()) > EXACT:
        raise ValueError(f"the joint {joint.name} turns about axes that are neither its frame's own nor square to one another")
    return axes


def pointing(own: Array, way: Array, but: Array | None = None) -> Array:
    """Whichever of three directions runs nearest a way, turned to point along it. One of them can be left out."""
    near = np.abs(way @ own)
    if but is not None:
        near[int(np.argmax(np.abs(but @ own)))] = -1.0
    index = int(np.argmax(near))
    out: Array = (1.0 if float(way @ own[:, index]) >= 0 else -1.0) * own[:, index] + 0.0
    return out


def tree(model: simm.Model, root: str) -> list[tuple[str, str | None, simm.Joint | None, bool]]:
    """Each segment with the one it hangs from, the joint between them and whether the joint runs that way."""
    if root not in model.segments:
        raise ValueError(f"{root} is no segment of this model")
    found: list[tuple[str, str | None, simm.Joint | None, bool]] = [(root, None, None, False)]
    reached = {root}
    waiting = list(model.joints)
    while waiting:
        left = []
        for joint in waiting:
            if joint.parent in reached and joint.child in reached:
                raise ValueError(f"the joint {joint.name} closes a loop, which a tree of bones cannot hold")
            if joint.parent in reached:
                found.append((joint.child, joint.parent, joint, True))
                reached.add(joint.child)
            elif joint.child in reached:
                found.append((joint.parent, joint.child, joint, False))
                reached.add(joint.parent)
            else:
                left.append(joint)
        if len(left) == len(waiting):
            break
        waiting = left
    missing = sorted(set(model.segments) - reached)
    if missing:
        raise ValueError(f"no joint reaches {', '.join(missing)} from {root}")
    return found


def turns(model: simm.Model, joint: simm.Joint, name: str, within: Array, forward: bool) -> tuple[Turn, ...]:
    """The turns that bring a segment across a joint, about the bone's own axes, first applied first."""
    for word in ("tx", "ty", "tz"):
        if joint.moves[word].function is not None:
            raise ValueError(f"the joint {joint.name} slides as it turns, which turning bones cannot hold")
    if joint.order[0 if forward else -1] != "t":
        raise ValueError(f"the joint {joint.name} does not turn about the origin of {name}, the segment hung from it")
    words = [word for word in joint.order if word != "t"]
    # Walked against, a joint is undone: its turns the other way and in the other order.
    direction = 1.0 if forward else -1.0
    found = []
    for word in reversed(words) if forward else words:
        one = joint.moves[word]
        if abs(simm.value(model, one, {})) > EXACT:
            raise ValueError(f"the joint {joint.name} is turned at rest, so its bone has no rest to turn from")
        try:
            index, sign = own_axis(within.T @ np.array(joint.axes[int(word[1]) - 1], dtype=np.float64))
        except ValueError as error:
            raise ValueError(f"the joint {joint.name} turns about {error}") from error
        if one.coordinate is None:
            found.append(Turn(index))
            continue
        told = model.coordinates[one.coordinate]
        low, high = (direction * sign * simm.value(model, one, {told.name: end}) for end in (told.low, told.high))
        found.append(Turn(index, told.name, (told.low, low), (told.high, high), told.default))
    if len({turn.axis for turn in found}) != 3:
        raise ValueError(f"two turns of the joint {joint.name} share an axis")
    return tuple(found)


def plan(model: simm.Model, root: str, stand: str | None = None, leaf: Array | None = None) -> tuple[Bone, ...]:
    """A bone for every segment, parents first, hung from `root` and standing at rest in `stand`'s frame.

    A bone with one bone hung from it runs to that bone's joint. Any other
    has nothing to run to, and runs the way and the length of `leaf`, given
    in its own segment's frame: forward by `LEAF` unless told otherwise.
    """
    leaf = FORE * LEAF if leaf is None else np.asarray(leaf, dtype=np.float64)
    rest = simm.placed(model, None, stand or root)
    hung = tree(model, root)
    after: dict[str, list[str]] = {name: [] for name, *_ in hung}
    for name, parent, *_ in hung:
        if parent is not None:
            after[parent].append(name)
    bones = []
    for name, parent, joint, forward in hung:
        frame, head = rest[name][:3, :3], rest[name][:3, 3]
        own = laid(joint)
        along, length = pointing(own, leaf), float(np.linalg.norm(leaf))
        if len(after[name]) == 1:
            # Down the segment toward the next joint, along whichever of its own axes runs nearest.
            reach = frame.T @ (rest[after[name][0]][:3, 3] - head)
            nearest = pointing(own, reach)
            if abs(float(reach @ nearest)) > EXACT:
                along, length = nearest, abs(float(reach @ nearest))
        up = pointing(own, FORE if abs(float(along[2])) > 0.5 else LAST, but=along)
        within = np.stack([np.cross(along, up), along, up], axis=1)
        bones.append(
            Bone(
                name,
                parent,
                joint.name if joint else None,
                np.array(head, dtype=np.float64),
                frame @ within,
                within,
                length,
                turns(model, joint, name, within, forward) if joint else (),
            )
        )
    return tuple(bones)


def turned(turn: Turn, values: Mapping[str, float]) -> float:
    """How far a turn has gone, in degrees: a straight line between the range's ends, and held at them beyond."""
    if turn.coordinate is None:
        return 0.0
    (x0, y0), (x1, y1) = turn.low, turn.high
    if x1 <= x0:
        return y0
    at = min(max(values.get(turn.coordinate, turn.rest), x0), x1)
    return y0 + (y1 - y0) * (at - x0) / (x1 - x0)


def basis(bone: Bone, values: Mapping[str, float]) -> Array:
    """A bone's turn from rest, about its own axes: its turns one after another."""
    out = np.eye(4)
    for turn in bone.turns:
        axis = (float(turn.axis == 0), float(turn.axis == 1), float(turn.axis == 2))
        out = simm.turn(axis, turned(turn, values)) @ out
    return out


def resting(bone: Bone) -> Array:
    """The 4 by 4 matrix from a bone's own frame to the frame the model stands in, at rest."""
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = bone.axes, bone.head
    return out


def posed(bones: tuple[Bone, ...], values: Mapping[str, float] | None = None) -> dict[str, Array]:
    """Every bone's matrix to the standing frame, as an armature works it out: parent before child."""
    given = values or {}
    rests = {bone.name: resting(bone) for bone in bones}
    out: dict[str, Array] = {}
    for bone in bones:
        if bone.parent is None:
            out[bone.name] = rests[bone.name] @ basis(bone, given)
        else:
            out[bone.name] = out[bone.parent] @ np.linalg.inv(rests[bone.parent]) @ rests[bone.name] @ basis(bone, given)
    return out


def segments(bones: tuple[Bone, ...], values: Mapping[str, float] | None = None) -> dict[str, Array]:
    """Every segment's matrix to the standing frame, read back from its bone."""
    out = {}
    stood = posed(bones, values)
    for bone in bones:
        inside = np.eye(4)
        inside[:3, :3] = bone.within
        out[bone.name] = stood[bone.name] @ np.linalg.inv(inside)
    return out
