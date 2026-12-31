"""Read an OpenSim musculoskeletal model into the terms of `simm`: its bodies, its joints and its markers, and the motions played on it.

OpenSim keeps a model as XML. A `CustomJoint` joins a frame fixed in one body
to a frame fixed in another by three turns, each about an axis carried along
by the turns before it, and a slide told in the first frame. A frame fixed
in a body is a slide and three such turns about X, Y and Z. So a joint here
becomes two of `simm`'s: one that never moves, from the body to the frame
fixed in it, and one that does, and every solver written for the published
Tyrannosaurus leg can be asked of this one unchanged. Where the joint's
centre is set off from the body it moves, as it is to leave room for
cartilage, a third joint holds that frame in the moved body.

Files are laid out in two ways. The newer lists its joints together and
names the frames they join. The older keeps each joint inside the body it
moves. Both are read, and a file in which no joint is found is refused.

Only what the published alligator and tinamou legs hold is read. A joint of
another kind, a function that is not a straight line and a slide that is not
along the frame's own axes are refused and not guessed at. Muscles and the
surfaces they wrap round are passed over. A coordinate the file locks is
kept where the file rests it, and is no coordinate of the model read.

Angles are degrees here, as they are in `simm` and in the motion files.
OpenSim itself was not run. `tools/bones_gator.py` holds this reading to the
authors' own: it fits the filmed markers afresh and comes to their angles.
"""

from __future__ import annotations

import re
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
# What the frames a joint joins are called: the joint, and this for the one in the body before it, and this for the one in the body it moves where that is set off from the body.
AT, IN = " at", " in"
# And the two frames a hip is told between once it is told as the Tyrannosaurus file tells its own: one fixed in the body and one in the thigh.
SOCKET, HANGING = " socket", " hanging"
# And the frame of a foot as it lies flat, at the point it stands on.
FLAT = " flat"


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


@dataclass(frozen=True)
class Frame:
    """A frame fixed in a body: the body, how far along its axes and how far turned about them, in radians."""

    body: str
    slide: tuple[float, float, float]
    turn: tuple[float, float, float]

    @property
    def moves(self) -> dict[str, Move]:
        return {word: Move(constant=amount) for word, amount in zip((*SLIDES, "r1", "r2", "r3"), (*self.slide, *(degrees(turn) for turn in self.turn)), strict=True)}


def joined(element: ET.Element, inside: str | None) -> tuple[Frame, Frame]:
    """The two frames a joint joins, the one in the body before it first. `inside` is the body an older file keeps the joint in."""
    if inside is not None:
        if told(element, "reverse") != "false":
            raise ValueError(f"the joint {element.get('name')} is told in reverse, which is not read")
        return Frame(told(element, "parent_body"), three(element, "location_in_parent"), three(element, "orientation_in_parent")), Frame(inside, three(element, "location"), three(element, "orientation"))
    frames = {str(one.get("name")): one for one in element.iter("PhysicalOffsetFrame")}
    before, behind = (frames[told(element, f"socket_{side}_frame")] for side in ("parent", "child"))
    return Frame(last(told(before, "socket_parent")), three(before, "translation"), three(before, "orientation")), Frame(last(told(behind, "socket_parent")), three(behind, "translation"), three(behind, "orientation"))


def along(name: str, axis: tuple[float, float, float]) -> tuple[str, float]:
    """The slide an axis is, and which way along it."""
    for word, square in zip(SLIDES, SQUARE, strict=True):
        for way in (1.0, -1.0):
            if axis == tuple(way * part for part in square):
                return word, way
    raise ValueError(f"the joint {name} slides along an axis that is not X, Y or Z, which is not read")


def joint(element: ET.Element, inside: str | None = None) -> tuple[list[Joint], list[Coordinate], dict[str, tuple[tuple[float, float], ...]]]:
    """An OpenSim joint as two or three of `simm`'s, the coordinates that are free in it and the lines they are read from."""
    name = str(element.get("name"))
    if element.tag != "CustomJoint":
        raise ValueError(f"the joint {name} is a {element.tag}, and only a CustomJoint is read")
    before, behind = joined(element, inside)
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
        word, way = (f"r{number}", 1.0) if kind == "rotation" else along(name, three(one, "axis"))
        if word in axes:
            raise ValueError(f"the joint {name} slides twice along one axis, which is not read")
        axes[word] = three(one, "axis")
        slope, start = (way * part for part in line(one))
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
    if len(axes) != len(STILL):
        raise ValueError(f"the joint {name} has {len(axes)} axes, and six are read")
    off = any(behind.slide) or any(behind.turn)
    joints = [
        Joint(name + AT, before.body, name + AT, ORDER, SQUARE, before.moves),
        Joint(name, name + AT, name + IN if off else behind.body, ORDER, (axes["r1"], axes["r2"], axes["r3"]), moves),
    ]
    if off:
        joints.append(Joint(name + IN, behind.body, name + IN, ORDER, SQUARE, behind.moves))
    return joints, [replace(one, low=degrees(one.low), high=degrees(one.high), default=degrees(one.default)) if one.name in turning else one for one in coordinates], lines


def meshes(body: ET.Element) -> tuple[Drawn, ...]:
    """The mesh files drawn with a body, in either layout."""
    out = [Drawn(told(mesh, "mesh_file"), three(mesh, "scale_factors")) for mesh in body.iter("Mesh")]
    seen = body.find("VisibleObject")
    held = None if seen is None else seen.find("GeometrySet/objects")
    if seen is not None and held is not None:
        whole = three(seen, "scale_factors")
        for one in held:
            if any(float(part) for part in (*told(seen, "transform").split(), *told(one, "transform").split())):
                raise ValueError(f"{told(one, 'geometry_file')} is drawn set off from {body.get('name')}, which is not read")
            a, b, c = (part * size for part, size in zip(three(one, "scale_factors"), whole, strict=True))
            out.append(Drawn(told(one, "geometry_file"), (a, b, c)))
    return tuple(out)


def read(text: str | bytes) -> Read:
    """An OpenSim model file, of either layout."""
    data = text.encode() if isinstance(text, str) else text
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError("an OpenSim model declares no document type and no entities, and this file does")
    # OpenSim writes one tag, of a contact force, with two colons in its name, which no XML may have.
    top = ET.fromstring(re.sub(rb"(</?\w+)::", rb"\1.", data))
    whole = top.find("Model")
    if top.tag != "OpenSimDocument" or whole is None:
        raise ValueError("not an OpenSim model file")
    segments = {"ground": Segment("ground", (), 0.0)}
    drawn: dict[str, tuple[Drawn, ...]] = {}
    for body in whole.iter("Body"):
        name = str(body.get("name"))
        if name == "ground":
            continue
        drawn[name] = meshes(body)
        segments[name] = Segment(name, tuple(one.file for one in drawn[name]), float(told(body, "mass")), three(body, "mass_center"))
    joints: list[Joint] = []
    coordinates: dict[str, Coordinate] = {}
    functions: dict[str, tuple[tuple[float, float], ...]] = {}
    held = whole.find("JointSet/objects")
    found: list[tuple[ET.Element, str | None]] = [(one, None) for one in ([] if held is None else held)]
    found += [(one, str(body.get("name"))) for body in whole.iter("Body") for one in body.findall("Joint/*")]
    if not found:
        raise ValueError("no joint is found in this model file, in either of the layouts that are read")
    for element, inside in found:
        pieces, free, lines = joint(element, inside)
        joints += pieces
        for one in pieces:
            if one.name != element.get("name"):
                segments[one.child] = Segment(one.child, (), 0.0)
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
    # SIMM's own header counts its columns and rows and says nothing of degrees, which are all SIMM has. OpenSim's says so.
    counts = {words[0]: int(words[1]) for words in (row.split() for row in rows[:end]) if len(words) == 2 and words[0] in ("datacolumns", "datarows")}
    if len(counts) != 2 and not any(row.replace(" ", "").strip() == "inDegrees=yes" for row in rows[:end]):
        raise ValueError("the motion file does not say its angles are degrees")
    names = rows[end + 1].split()
    numbers = np.array([[float(word) for word in row.split()] for row in rows[end + 2 :] if row.strip()], dtype=np.float64)
    if names[:1] != ["time"] or numbers.ndim != 2 or numbers.shape[1] != len(names):
        raise ValueError("the motion file's rows are not as wide as its names")
    if counts and (counts["datarows"], counts["datacolumns"]) != numbers.shape:
        raise ValueError(f"the motion file says {counts['datarows']} rows of {counts['datacolumns']} and holds {numbers.shape[0]} of {numbers.shape[1]}")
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
    """A Wavefront mesh file's corners and faces, stretched along each axis. A corner told by a number below nought is counted back from the last one named so far."""
    points: list[list[float]] = []
    faces: list[tuple[int, ...]] = []
    for row in text.split("\n"):
        words = row.split()
        if words[:1] == ["v"]:
            points.append([float(word) for word in words[1:4]])
        elif words[:1] == ["f"]:
            corners = [int(word.split("/")[0]) for word in words[1:]]
            faces.append(tuple(one - 1 if one > 0 else len(points) + one if one < 0 else -1 for one in corners))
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


def sided(side: int) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """The axes a leg's turns are told about: a left leg's are a right leg's in a mirror, so that outward is outward on both."""
    return (float(side), 0.0, 0.0), (0.0, float(side), 0.0), (0.0, 0.0, 1.0)


def hung(model: Model, hip: str, socket: Array, thigh: Array, turns: tuple[str, str, str], side: int = 1) -> Model:
    """The model with its hip told as the published Tyrannosaurus file tells its own, whatever its file did.

    `socket` holds the ways ahead, up and to the right of the body as the
    columns of a turn in the body's own frame, and `thigh` the same of the
    thigh as it hangs straight down. `turns` names the extension, the
    abduction and the rotation. With all three at nought the two agree. The
    joint is the Tyrannosaurus file's: from the thigh to the body, an
    extension about the way to the right, an abduction about the way ahead
    and a rotation about up, each of them that many degrees. `side` is 1 for
    a right leg and -1 for a left one.
    """
    own = next(one for one in model.joints if one.name == hip)
    seat = next(one for one in model.joints if one.child == own.parent)
    gone = {one.coordinate for one in own.moves.values() if one.coordinate}
    at = simm.across(model, seat, {})[:3, 3]
    body, bone = seat.parent, own.child
    joints = (
        Joint(hip + SOCKET, body, hip + SOCKET, ORDER, SQUARE, {**STILL, **{word: Move(float(part)) for word, part in zip(SLIDES, at, strict=True)}, **fixed_turn(socket)}),
        Joint(hip + HANGING, bone, hip + HANGING, ORDER, SQUARE, {**STILL, **fixed_turn(thigh)}),
        Joint(hip, hip + HANGING, hip + SOCKET, ("r3", "r1", "r2", "t"), sided(side), {**STILL, **{word: Move(function="same", coordinate=name) for word, name in zip(("r3", "r1", "r2"), turns, strict=True)}}),
    )
    segments = {name: one for name, one in model.segments.items() if name != own.parent}
    return replace(
        model,
        segments={**segments, **{hip + mark: Segment(hip + mark, (), 0.0) for mark in (SOCKET, HANGING)}},
        joints=(*(one for one in model.joints if one is not own and one is not seat), *joints),
        coordinates={**{name: one for name, one in model.coordinates.items() if name not in gone}, **{name: Coordinate(name, -180.0, 180.0, 0.0) for name in turns}},
        functions={**model.functions, "same": ((0.0, 0.0), (1.0, 1.0))},
    )


def hip_turns(turn: Array, side: int = 1) -> tuple[float, float, float]:
    """The extension, the abduction and the rotation that turn a thigh so in its socket, the abduction short of a right angle."""
    abduction = degrees(asin(min(1.0, max(-1.0, float(turn[1, 2])))))
    return degrees(atan2(-turn[1, 0], turn[1, 1])), side * abduction, side * degrees(atan2(-turn[0, 2], turn[2, 2]))


def foot_turns(turn: Array, side: int = 1) -> tuple[float, float, float]:
    """The swivel, the lift and the roll that turn a steep foot so on its piece of ground, as `standing` has them given `flat`."""
    lift, roll, swivel = (-one for one in hip_turns(turn, side))
    return swivel, lift, roll


def standing(model: Model, foot: str, point: Array, name: str, turns: tuple[str, str, str], flat: Array | None = None, side: int = 1) -> Model:
    """The model with a piece of ground under a point of its foot, on which the foot may swivel, lift and roll.

    The ground's own axes are the way walked, up and to the right. `turns`
    names the swivel about up, the lift of the heel about the axis to the
    right and the roll about the way walked, applied in that order. With all
    three at nought the foot's own axes lie along the ground's. A heel that
    is raised is lifted by less than nought.

    A foot that stands steeply cannot be told so: where it is upright, its
    swivel and its roll are one turn. Given `flat`, the ways ahead, up and to
    the right of the foot as it lies flat, as the columns of a turn in its
    own frame, those are what lie along the ground's axes at nought, and the
    lift is applied last, as a hip's extension is. `side` is as `hung` has it.
    """
    if flat is not None:
        frame = foot + FLAT
        still = {**STILL, **{word: Move(float(part)) for word, part in zip(SLIDES, point, strict=True)}, **fixed_turn(flat)}
        lain = replace(model, segments={**model.segments, frame: Segment(frame, (), 0.0)}, joints=(*model.joints, Joint(frame, foot, frame, ORDER, SQUARE, still)))
        swivel, lift, roll = turns
        about = {**STILL, **{word: Move(function="same", coordinate=turn) for word, turn in (("r2", swivel), ("r1", roll), ("r3", lift))}}
        return grounded(lain, Joint(name, name, frame, ("r2", "r1", "r3", "t"), sided(side), about), turns)
    x, y, z = (-float(part) for part in point)
    moves = {**STILL, "tx": Move(x), "ty": Move(y), "tz": Move(z), **{f"r{k + 1}": Move(function="same", coordinate=turn) for k, turn in enumerate(turns)}}
    about_x, about_y, about_z = sided(side)
    return grounded(model, Joint(name, name, foot, ("r1", "r2", "r3", "t"), (about_y, about_z, about_x), moves), turns)


def grounded(model: Model, on: Joint, turns: tuple[str, str, str]) -> Model:
    """The model with a joint from its foot to a new piece of ground, turned by three new coordinates."""
    return replace(
        model,
        segments={**model.segments, on.parent: Segment(on.parent, (), 0.0)},
        joints=(*model.joints, on),
        coordinates={**model.coordinates, **{turn: Coordinate(turn, -180.0, 180.0, 0.0) for turn in turns}},
        functions={**model.functions, "same": ((0.0, 0.0), (1.0, 1.0))},
    )
