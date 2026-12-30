"""Read an OpenSim musculoskeletal model into the terms of `simm`: its bodies, its joints and its markers, and the motions played on it.

OpenSim keeps a model as XML. A `CustomJoint` joins a frame fixed in one body
to a frame fixed in another by three turns, each about an axis carried along
by the turns before it, and a slide told in the first frame. A frame fixed
in a body is a slide and three such turns about X, Y and Z. So a joint here
becomes two of `simm`'s: one that never moves, from the body to the frame
fixed in it, and one that does, and every solver written for the published
Tyrannosaurus leg can be asked of this one unchanged.

Only what the published alligator legs hold is read. A joint of another
kind, a function that is not a straight line, and a frame that is set off
from the body a joint moves are refused and not guessed at. Muscles and the
surfaces they wrap round are passed over. A coordinate the file locks is
kept where the file rests it, and is no coordinate of the model read.

Angles are degrees here, as they are in `simm` and in the motion files.
OpenSim itself was not run. `tools/bones_gator.py` holds this reading to the
authors' own: it fits the filmed markers afresh and comes to their angles.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import asin, atan2, degrees

import numpy as np

from . import simm
from .simm import Array, Coordinate, Joint, Mesh, Model, Move, Segment

# How a frame fixed in a body, and an OpenSim joint, are multiplied out: the slide, then the turns.
ORDER = ("t", "r1", "r2", "r3")
SQUARE = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
SLIDES = ("tx", "ty", "tz")
STILL = {word: Move() for word in (*SLIDES, "r1", "r2", "r3")}
# What a frame fixed in a body is called: the joint it belongs to, and this.
AT = " at"
# And the two frames a hip is told between once it is told as the Tyrannosaurus file tells its own: one fixed in the body and one in the thigh.
SOCKET, HANGING = " socket", " hanging"


@dataclass(frozen=True)
class Drawn:
    """A mesh file drawn with a body, and how it is stretched along the body's axes."""

    file: str
    scale: tuple[float, float, float]


@dataclass(frozen=True)
class Read:
    """A model, the mesh files each body carries, and the markers fixed in its bodies."""

    model: Model
    drawn: Mapping[str, tuple[Drawn, ...]]
    markers: Mapping[str, tuple[str, Array]]


@dataclass(frozen=True)
class Motion:
    """A table of numbers in time: what each column is called, and one row for each moment."""

    names: tuple[str, ...]
    times: Array
    rows: Array

    def column(self, name: str) -> Array:
        return np.asarray(self.rows[:, self.names.index(name)], dtype=np.float64)


def told(element: ET.Element, tag: str) -> str:
    """The words of a tag, which has to be there."""
    text = element.findtext(tag)
    if text is None or not text.strip():
        raise ValueError(f"{element.tag} {element.get('name')} has no {tag}")
    return text.strip()


def three(element: ET.Element, tag: str) -> tuple[float, float, float]:
    a, b, c = (float(word) for word in told(element, tag).split())
    return a, b, c


def last(path: str) -> str:
    """The name a path ends in."""
    return path.rsplit("/", 1)[-1]


def line(axis: ET.Element) -> tuple[float, float]:
    """The slope and the start of the straight line a move is read from. A constant is a line with no slope."""
    slope = 1.0
    here = axis
    while True:
        found = [child for child in here if child.tag not in ("coordinates", "axis", "scale")]
        if len(found) != 1:
            raise ValueError(f"{axis.get('name')} is a function of {len(found)} parts")
        one = found[0]
        if one.tag == "MultiplierFunction":
            slope *= float(told(one, "scale"))
            here = one
        elif one.tag == "function":
            here = one
        elif one.tag == "LinearFunction":
            a, b = (float(word) for word in told(one, "coefficients").split())
            return slope * a, slope * b
        elif one.tag == "Constant":
            return 0.0, slope * float(told(one, "value"))
        else:
            raise ValueError(f"{axis.get('name')} is a {one.tag}, and only straight lines are read")


def joint(element: ET.Element) -> tuple[list[Joint], list[Coordinate], dict[str, tuple[tuple[float, float], ...]]]:
    """An OpenSim joint as two of `simm`'s, the coordinates that are free in it and the lines they are read from."""
    name = str(element.get("name"))
    if element.tag != "CustomJoint":
        raise ValueError(f"the joint {name} is a {element.tag}, and only a CustomJoint is read")
    frames = {str(one.get("name")): one for one in element.iter("PhysicalOffsetFrame")}
    before, behind = (frames[told(element, f"socket_{side}_frame")] for side in ("parent", "child"))
    if any(three(behind, "translation")) or any(three(behind, "orientation")):
        raise ValueError(f"the joint {name} meets {last(told(behind, 'socket_parent'))} at a frame set off from it, which is not read")
    fixed = dict(zip((*SLIDES, "r1", "r2", "r3"), (*three(before, "translation"), *(degrees(turn) for turn in three(before, "orientation"))), strict=True))
    coordinates: list[Coordinate] = []
    rests: dict[str, float] = {}
    for one in element.iter("Coordinate"):
        word = str(one.get("name"))
        low, high = (float(end) for end in told(one, "range").split())
        rests[word] = float(told(one, "default_value"))
        if told(one, "locked") != "true":
            coordinates.append(Coordinate(word, low, high, rests[word]))
    free = {one.name for one in coordinates}
    moves: dict[str, Move] = {}
    axes: dict[str, tuple[float, float, float]] = {}
    lines: dict[str, tuple[tuple[float, float], ...]] = {}
    turning: set[str] = set()
    for one in element.iter("TransformAxis"):
        kind, number = str(one.get("name"))[:-1], int(str(one.get("name"))[-1])
        word = f"r{number}" if kind == "rotation" else SLIDES[number - 1]
        axes[word] = three(one, "axis")
        slope, start = line(one)
        reads = (one.findtext("coordinates") or "").strip()
        of = 1.0 if kind == "translation" else degrees(1.0)
        if reads and slope and reads in free:
            # A turn's coordinate is told in radians in the file and in degrees here, so its slope stays as it is.
            lines[f"{name}.{word}"] = ((0.0, start * of), (1.0, start * of + slope))
            moves[word] = Move(function=f"{name}.{word}", coordinate=reads)
            if kind == "rotation":
                turning.add(reads)
        else:
            moves[word] = Move(constant=of * (start + slope * rests.get(reads, 0.0)))
    if tuple(axes.get(word) for word in SLIDES) != SQUARE:
        raise ValueError(f"the joint {name} slides along axes that are not X, Y and Z, which is not read")
    joints = [
        Joint(name + AT, last(told(before, "socket_parent")), name + AT, ORDER, SQUARE, {word: Move(constant=amount) for word, amount in fixed.items()}),
        Joint(name, name + AT, last(told(behind, "socket_parent")), ORDER, (axes["r1"], axes["r2"], axes["r3"]), moves),
    ]
    return joints, [replace(one, low=degrees(one.low), high=degrees(one.high), default=degrees(one.default)) if one.name in turning else one for one in coordinates], lines


def read(text: str | bytes) -> Read:
    """An OpenSim model file."""
    data = text.encode() if isinstance(text, str) else text
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError("an OpenSim model declares no document type and no entities, and this file does")
    top = ET.fromstring(data)
    whole = top.find("Model")
    if top.tag != "OpenSimDocument" or whole is None:
        raise ValueError("not an OpenSim model file")
    segments = {"ground": Segment("ground", (), 0.0)}
    drawn: dict[str, tuple[Drawn, ...]] = {}
    for body in whole.iter("Body"):
        name = str(body.get("name"))
        drawn[name] = tuple(Drawn(told(mesh, "mesh_file"), three(mesh, "scale_factors")) for mesh in body.iter("Mesh"))
        segments[name] = Segment(name, tuple(one.file for one in drawn[name]), float(told(body, "mass")), three(body, "mass_center"))
    joints: list[Joint] = []
    coordinates: dict[str, Coordinate] = {}
    functions: dict[str, tuple[tuple[float, float], ...]] = {}
    held = whole.find("JointSet/objects")
    for element in [] if held is None else held:
        pair, free, lines = joint(element)
        joints += pair
        segments[pair[0].child] = Segment(pair[0].child, (), 0.0)
        coordinates.update({one.name: one for one in free})
        functions.update(lines)
    for one in joints:
        for end in (one.parent, one.child):
            if end not in segments:
                raise ValueError(f"the joint {one.name} joins {end}, which is no body")
    markers = {str(one.get("name")): (last(told(one, "socket_parent_frame")), np.array(three(one, "location"))) for one in whole.iter("Marker")}
    return Read(Model(str(whole.get("name")), segments, tuple(joints), coordinates, functions), drawn, markers)


def motion(text: str) -> Motion:
    """A motion file: its header up to `endheader`, a row of names and a row of numbers for each moment."""
    rows = text.replace("\r", "").split("\n")
    end = next((k for k, row in enumerate(rows) if row.strip() == "endheader"), None)
    if end is None:
        raise ValueError("a motion file has a header that ends, and this has none")
    if not any(row.replace(" ", "").strip() == "inDegrees=yes" for row in rows[:end]):
        raise ValueError("the motion file does not say its angles are degrees")
    names = rows[end + 1].split()
    numbers = np.array([[float(word) for word in row.split()] for row in rows[end + 2 :] if row.strip()], dtype=np.float64)
    if names[:1] != ["time"] or numbers.ndim != 2 or numbers.shape[1] != len(names):
        raise ValueError("the motion file's rows are not as wide as its names")
    return Motion(tuple(names[1:]), numbers[:, 0], numbers[:, 1:])


def filmed(text: str) -> tuple[tuple[str, ...], Array]:
    """A marker file: the markers' names, and where each was at each moment, in metres."""
    rows = text.replace("\r", "").split("\n")
    told_as = dict(zip(rows[1].split("\t"), rows[2].split("\t"), strict=False))
    scale = {"mm": 0.001, "m": 1.0}[told_as["Units"].strip()]
    names = tuple(word.strip() for word in rows[3].split("\t")[2:] if word.strip())
    found = [[float(word) for word in row.split("\t")[2 : 2 + 3 * len(names)]] for row in rows[4:] if row.split("\t")[0].strip().isdigit()]
    out = np.array(found, dtype=np.float64).reshape(-1, len(names), 3) * scale
    if len(out) != int(told_as["NumFrames"]):
        raise ValueError(f"the marker file says {told_as['NumFrames']} moments and holds {len(out)}")
    return names, out


def read_mesh(text: str, scale: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Mesh:
    """A Wavefront mesh file's corners and faces, stretched along each axis."""
    points: list[list[float]] = []
    faces: list[tuple[int, ...]] = []
    for row in text.split("\n"):
        words = row.split()
        if words[:1] == ["v"]:
            points.append([float(word) for word in words[1:4]])
        elif words[:1] == ["f"]:
            faces.append(tuple(int(word.split("/")[0]) - 1 for word in words[1:]))
    if not points or not faces or min(map(min, faces)) < 0 or max(map(max, faces)) >= len(points):
        raise ValueError("a mesh file whose faces name corners it does not hold")
    return Mesh(np.array(points, dtype=np.float64) * np.array(scale), tuple(faces))


def ranged(model: Model, ranges: Mapping[str, tuple[float, float]]) -> Model:
    """The same model with other ranges for some of its coordinates."""
    for name in ranges:
        if name not in model.coordinates:
            raise ValueError(f"{name} is no coordinate of this model")
    return replace(model, coordinates={name: replace(one, low=ranges[name][0], high=ranges[name][1]) if name in ranges else one for name, one in model.coordinates.items()})


def fixed_turn(turn: Array) -> dict[str, Move]:
    """A turn that never changes, as the three moves of a joint about X, Y and Z in that order."""
    second = degrees(asin(min(1.0, max(-1.0, float(turn[0, 2])))))
    first, third = degrees(atan2(-turn[1, 2], turn[2, 2])), degrees(atan2(-turn[0, 1], turn[0, 0]))
    return {"r1": Move(first), "r2": Move(second), "r3": Move(third)}


def hung(model: Model, hip: str, socket: Array, thigh: Array, turns: tuple[str, str, str]) -> Model:
    """The model with its hip told as the published Tyrannosaurus file tells its own, whatever its file did.

    `socket` holds the ways ahead, up and to the right of the body as the
    columns of a turn in the body's own frame, and `thigh` the same of the
    thigh as it hangs straight down. `turns` names the extension, the
    abduction and the rotation. With all three at nought the two agree. The
    joint is the Tyrannosaurus file's: from the thigh to the body, an
    extension about the way to the right, an abduction about the way ahead
    and a rotation about up, each of them that many degrees.
    """
    own = next(one for one in model.joints if one.name == hip)
    seat = next(one for one in model.joints if one.child == own.parent)
    gone = {one.coordinate for one in own.moves.values() if one.coordinate}
    at = simm.across(model, seat, {})[:3, 3]
    body, bone = seat.parent, own.child
    joints = (
        Joint(hip + SOCKET, body, hip + SOCKET, ORDER, SQUARE, {**STILL, **{word: Move(float(part)) for word, part in zip(SLIDES, at, strict=True)}, **fixed_turn(socket)}),
        Joint(hip + HANGING, bone, hip + HANGING, ORDER, SQUARE, {**STILL, **fixed_turn(thigh)}),
        Joint(hip, hip + HANGING, hip + SOCKET, ("r3", "r1", "r2", "t"), SQUARE, {**STILL, **{word: Move(function="same", coordinate=name) for word, name in zip(("r3", "r1", "r2"), turns, strict=True)}}),
    )
    segments = {name: one for name, one in model.segments.items() if name != own.parent}
    return replace(
        model,
        segments={**segments, **{hip + mark: Segment(hip + mark, (), 0.0) for mark in (SOCKET, HANGING)}},
        joints=(*(one for one in model.joints if one is not own and one is not seat), *joints),
        coordinates={**{name: one for name, one in model.coordinates.items() if name not in gone}, **{name: Coordinate(name, -180.0, 180.0, 0.0) for name in turns}},
        functions={**model.functions, "same": ((0.0, 0.0), (1.0, 1.0))},
    )


def hip_turns(turn: Array) -> tuple[float, float, float]:
    """The extension, the abduction and the rotation that turn a thigh so in its socket, the abduction short of a right angle."""
    abduction = degrees(asin(min(1.0, max(-1.0, float(turn[1, 2])))))
    return degrees(atan2(-turn[1, 0], turn[1, 1])), abduction, degrees(atan2(-turn[0, 2], turn[2, 2]))


def standing(model: Model, foot: str, point: Array, name: str, turns: tuple[str, str, str]) -> Model:
    """The model with a piece of ground under a point of its foot, on which the foot may swivel, lift and roll.

    The ground's own axes are the way walked, up and to the right. `turns`
    names the swivel about up, the lift of the heel about the axis to the
    right and the roll about the way walked, applied in that order.
    """
    x, y, z = (-float(part) for part in point)
    moves = {**STILL, "tx": Move(x), "ty": Move(y), "tz": Move(z), **{f"r{k + 1}": Move(function="same", coordinate=turn) for k, turn in enumerate(turns)}}
    on = Joint(name, name, foot, ("r1", "r2", "r3", "t"), ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)), moves)
    return replace(
        model,
        segments={**model.segments, name: Segment(name, (), 0.0)},
        joints=(*model.joints, on),
        coordinates={**model.coordinates, **{turn: Coordinate(turn, -180.0, 180.0, 0.0) for turn in turns}},
        functions={**model.functions, "same": ((0.0, 0.0), (1.0, 1.0))},
    )
