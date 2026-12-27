"""The joints of a chain of bones, and the chain as a model the joint-file reader can pose.

A published leg comes with a joint file. A scanned tail comes with none:
where each of its bones turns on the one in front has to be measured from
the bones. A joint is put midway between the two ends that face each
other, with one axis along the chain there, one up and one across. Once
measured, the chain is put in the same form as the leg, a segment to a
bone and a joint in front of each, so that the one reader and the one
armature builder move both.

Every segment's frame has the axes of the frame the chain was measured in
and its origin at the joint in front of it. A joint carries its segment to
its centre and then turns it three ways about the joint's own axes, which
follow the chain and so are tilted from the frame's: to the side about the
joint's up, down about its across, and a twist about the way the chain
runs there.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from . import simm
from .simm import Array


class Faced(Protocol):
    """One end of a bone: where its middle is and which way it faces, out of the bone."""

    @property
    def centre(self) -> Array: ...

    @property
    def normal(self) -> Array: ...


@dataclass(frozen=True)
class Face:
    """An end of a bone given outright."""

    centre: Array
    normal: Array


def unit(vector: Array) -> Array:
    """A vector's direction."""
    length = float(np.linalg.norm(vector))
    if length == 0.0:
        raise ValueError("a direction is needed, and this has no length")
    out: Array = vector / length
    return out


@dataclass(frozen=True)
class Joint:
    """Where one bone of a tail turns on the bone in front of it."""

    centre: Array
    # Columns, square to one another: along the tail towards the hip, up, and across to the animal's right.
    axes: Array
    # Between the middles of the two ends that face each other.
    gap: float
    # Degrees between those two ends: nothing when they are parallel.
    wedge: float
    # How far the middle of the end behind lies to the side of the end in front, seen along the tail.
    aside: float


def joint(before: Faced, behind: Faced, fore: Array, up: Array) -> Joint:
    """The joint between the back end of one centrum and the front end of the next.

    Its centre is midway between the middles of the two ends. `fore` is
    the way the tail runs there, towards the hip. The joint's own up is the
    given up made square to it, and across is square to both.
    """
    fore = unit(fore)
    lift = np.asarray(up, dtype=np.float64) - float(up @ fore) * fore
    lift = unit(lift)
    step = behind.centre - before.centre
    aside = step - float(step @ fore) * fore
    wedge = float(np.degrees(np.arccos(np.clip(-float(before.normal @ behind.normal), -1.0, 1.0))))
    return Joint((before.centre + behind.centre) / 2, np.stack([fore, lift, np.cross(fore, lift)], axis=1), float(np.linalg.norm(step)), wedge, float(np.linalg.norm(aside)))


def joints(hip: Faced, found: Sequence[tuple[Faced, Faced]], up: Array) -> list[Joint]:
    """A joint in front of every vertebra, hip to tip: the first with the hip, the rest with the vertebra before.

    Each centrum's own line runs from its back end to its front end. The
    tail runs at a joint the way the two lines either side of it do, taken
    together. The hip gives no line of its own, so the first joint takes the
    first vertebra's.
    """
    lines = [unit(front.centre - back.centre) for front, back in found]
    return [joint(hip, found[0][0], lines[0], up), *(joint(found[k - 1][1], found[k][0], lines[k - 1] + lines[k], up) for k in range(1, len(found)))]


def bends(found: Sequence[tuple[Faced, Faced]], turning: Sequence[Joint]) -> list[tuple[float, float]]:
    """How far the chain is already bent at each joint but the first as it lies: degrees down and degrees to the right.

    The bend at a joint is the turn from the line of the centrum in front
    to the line of the centrum behind, read about the joint's own axes. The
    first joint has no centrum in front of it, so it has no bend.
    """
    if len(found) != len(turning):
        raise ValueError("a joint in front of every bone")
    backward = [unit(back.centre - front.centre) for front, back in found]
    out = []
    for k in range(1, len(found)):
        fore, lift, across = turning[k].axes.T
        before, after = backward[k - 1], backward[k]
        down = np.arctan2(-float(after @ lift), -float(after @ fore)) - np.arctan2(-float(before @ lift), -float(before @ fore))
        right = np.arctan2(float(after @ across), -float(after @ fore)) - np.arctan2(float(before @ across), -float(before @ fore))
        out.append((float(np.degrees(down)), float(np.degrees(right))))
    return out


# The three turns of a joint in the order they are made, the joint's axis each is about, and which way is positive.
TURNS = (
    ("side", 1, "the tip swings to the animal's right"),
    ("down", 2, "the tip drops"),
    ("twist", 0, "the top of the bone rolls to the animal's right"),
)
SAME = "same"


def model(name: str, root: str, bones: Sequence[str], centres: Array, axes: Array, holds: Sequence[Sequence[str]], allow: float) -> simm.Model:
    """A root and a chain of bones behind it, each turning on the one in front.

    `centres[k]` is the joint in front of `bones[k]` and `axes[k]` its axes
    as columns: along the chain towards the root, up, and across. `holds`
    names what is drawn with the root and then with each bone. Every turn
    is given the same allowance either way, in degrees. It is what the
    model may be tried through, and says nothing of how far a joint could
    turn.
    """
    if not (len(bones) == len(centres) == len(axes) == len(holds) - 1):
        raise ValueError("a centre and three axes for every bone, and what is drawn with the root and with each bone")
    if allow <= 0:
        raise ValueError("an allowance is a number of degrees above nought")
    segments = {root: simm.Segment(root, tuple(holds[0]), 0.0)}
    joints, coordinates = [], {}
    before, origin = root, np.zeros(3)
    for k, bone in enumerate(bones):
        if float(np.abs(axes[k].T @ axes[k] - np.eye(3)).max()) > 1e-12 or float(np.linalg.det(axes[k])) < 0:
            raise ValueError(f"the axes of the joint in front of {bone} are not three directions square to one another, right-handed")
        segments[bone] = simm.Segment(bone, tuple(holds[k + 1]), 0.0)
        step = centres[k] - origin
        moves = {word: simm.Move(constant=float(step[index])) for index, word in enumerate(("tx", "ty", "tz"))}
        for index, (turn, _, _) in enumerate(TURNS, start=1):
            told = f"joint_{k + 1}_{turn}"
            coordinates[told] = simm.Coordinate(told, -allow, allow, 0.0)
            moves[f"r{index}"] = simm.Move(function=SAME, coordinate=told)
        about = tuple((float(axes[k][0, column]), float(axes[k][1, column]), float(axes[k][2, column])) for _, column, _ in TURNS)
        joints.append(simm.Joint(f"joint_{k + 1}", before, bone, ("t", "r1", "r2", "r3"), about, moves))
        before, origin = bone, centres[k]
    return simm.Model(name, segments, tuple(joints), coordinates, {SAME: ((-360.0, -360.0), (360.0, 360.0))})


def origins(centres: Array) -> Array:
    """Where each segment's frame has its origin: the root's where the chain was measured from, each bone's at its joint."""
    out: Array = np.vstack([np.zeros(3), centres])
    return out


Shapes = Mapping[str, tuple[Array, Any]]


def handed(path: Path, joints: Array, allow: float, same: float) -> tuple[Array, Array, list[list[str]], dict[str, tuple[Array, Any]]]:
    """The joints and bones handed over in a file, if they are the ones a table tells of.

    The file holds the joints' centres and axes, what is drawn with the
    root and with each bone, the allowance, and every bone's corners and
    faces where the scan has them. It is refused if a centre lies farther
    than `same` from the table's or the allowance is another.
    """
    with np.load(path, allow_pickle=False) as data:
        centres, axes, given = data["centres"], data["axes"], float(data["allow"])
        holds: list[list[str]] = json.loads(str(data["holds"]))
        shapes = {name: (data[f"{name}.points"], data[f"{name}.faces"]) for held in holds for name in held}
    if centres.shape != np.shape(joints) or float(np.abs(centres - joints).max()) > same or given != allow:
        raise ValueError(f"the joints in {path.name} are not the ones the table holds")
    return centres, axes, holds, shapes


def jointed(name: str, centres: Array, axes: Array, holds: Sequence[Sequence[str]], allow: float, shapes: Shapes) -> tuple[simm.Model, dict[str, simm.Mesh]]:
    """The chain as a model, and each bone's mesh moved into the frame of the segment that holds it."""
    made = model(name, holds[0][0], [held[0] for held in holds[1:]], centres, axes, holds, allow)
    starts = origins(centres)
    meshes = {
        bone: simm.Mesh(shapes[bone][0] - starts[index], tuple(tuple(int(corner) for corner in face) for face in shapes[bone][1]))
        for index, held in enumerate(holds)
        for bone in held
    }
    return made, meshes


def astray(made: simm.Model, meshes: Mapping[str, simm.Mesh], shapes: Shapes, root: str) -> float:
    """How far any corner, put at rest by the reader of joint files, lies from where it was handed over."""
    placed = simm.placed(made, None, root)
    return max(float(np.abs(simm.moved(meshes[bone].points, placed[segment.name]) - shapes[bone][0]).max()) for segment in made.segments.values() for bone in segment.bones)
