"""Read a SIMM musculoskeletal model: its bone meshes and its joint file, and place the bones.

SIMM keeps a musculoskeletal model as plain text. A bone file holds one
mesh in the frame of the segment it belongs to. A joint file names the
segments, says which bones each carries, and joins pairs of segments with
joints. A joint is three rotations about given axes and one translation,
applied in a stated order, each either a constant or a function of one
named coordinate.

Only what a published model needs to be placed is read: segments, joints,
coordinates and functions. Muscles, cameras and materials are passed over.

How a joint is read here was first inferred, as the reading under which
the published Tyrannosaurus leg holds together, and `centre` is the test of
that: with `order r3 r1 r2 t`, a point `c` in the child's frame lies at
`R3 R1 R2 (c + t)` in the parent's. The parent's origin is then the one
point that stays where it is in both frames at every angle, which is what a
joint centre is. Read the other way, with the translation outside the
rotations, the knee would turn about the hip.

It has since been checked against the source of the SIMM importer that
OpenSim 4.1 ships, `OpenSim/Utilities/simmToOpenSim`: `convert.c` builds a
joint from row vectors, each rotation carrying the axes along and the
translation taken along the axes as they stand at its turn, which is the
product above written the other way round; angles are degrees; a rotation
is counter-clockwise seen down its axis; and `function.c` carries a
function past its last point at its end slope. `tests/test_bones_rig.py`
writes that way of composing out again and holds this reader to it in all
24 orders. SIMM itself was not run, and its manual was not read.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

MOVES = ("tx", "ty", "tz", "r1", "r2", "r3")
# How far a bone file's own stated box may lie from the box round its points.
BOX = 1e-5


@dataclass(frozen=True)
class Mesh:
    """One bone: its corners in its segment's frame, and its faces."""

    points: Array
    faces: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Segment:
    """A rigid part of the model and the bone files drawn with it."""

    name: str
    bones: tuple[str, ...]
    mass: float
    # Where the file puts the segment's mass centre, in the segment's own frame.
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Move:
    """One translation or rotation of a joint: a constant, or a function of a coordinate."""

    constant: float = 0.0
    function: str | None = None
    coordinate: str | None = None


@dataclass(frozen=True)
class Joint:
    """A joint from one segment, the parent, to another, the child."""

    name: str
    parent: str
    child: str
    order: tuple[str, ...]
    axes: tuple[tuple[float, float, float], ...]
    moves: Mapping[str, Move]


@dataclass(frozen=True)
class Coordinate:
    """A named angle or distance the model can be posed by, and the range its authors gave it."""

    name: str
    low: float
    high: float
    default: float


@dataclass(frozen=True)
class Model:
    """A joint file: segments, joints, coordinates and the functions between them."""

    name: str
    segments: Mapping[str, Segment]
    joints: tuple[Joint, ...]
    coordinates: Mapping[str, Coordinate]
    functions: Mapping[str, tuple[tuple[float, float], ...]]


def read_bone(text: str) -> Mesh:
    """A bone file in SIMM's plain format: a count line, a box, corners with normals, then faces."""
    lines = [line for line in text.replace("\r", "").split("\n") if line.strip()]
    if not lines or lines[0].strip() != "NORM_ASCII":
        raise ValueError("not a SIMM bone file: it does not begin NORM_ASCII")
    corners, sides = (int(word) for word in lines[1].split())
    if len(lines) < 3 + corners + sides:
        raise ValueError(f"the bone file ends early: {len(lines)} lines for {corners} corners and {sides} faces")
    box = np.array(lines[2].split(), dtype=np.float64)
    rows = np.array([line.split() for line in lines[3 : 3 + corners]], dtype=np.float64)
    if rows.shape != (corners, 6):
        raise ValueError("a corner needs three coordinates and a normal")
    points = np.ascontiguousarray(rows[:, :3])
    faces: list[tuple[int, ...]] = []
    for line in lines[3 + corners : 3 + corners + sides]:
        count, *indices = (int(word) for word in line.split())
        if count != len(indices) or count < 3:
            raise ValueError(f"a face says {count} corners and lists {len(indices)}")
        if min(indices) < 0 or max(indices) >= corners:
            raise ValueError("a face names a corner the file does not hold")
        faces.append(tuple(indices))
    stated = box.reshape(3, 2)
    found = np.stack([points.min(axis=0), points.max(axis=0)], axis=1)
    if box.shape != (6,) or float(np.abs(stated - found).max()) > BOX:
        raise ValueError("the bone file's own box is not the box round its corners")
    return Mesh(points, tuple(faces))


def blocks(text: str, kind: str) -> list[tuple[str, list[str]]]:
    """Every `begin<kind> name ... end<kind>` of a joint file, as its name and its lines."""
    plain = re.sub(r"/\*.*?\*/", " ", text.replace("\r", ""), flags=re.DOTALL)
    found = re.findall(rf"^begin{kind}[ \t]+(\S+)[^\n]*\n(.*?)^end{kind}\b", plain, flags=re.DOTALL | re.MULTILINE)
    return [(name, [line.strip() for line in body.split("\n") if line.strip()]) for name, body in found]


def move(words: list[str]) -> Move:
    """`constant 0.68` or `function f4(knee_angle)`."""
    if words[0] == "constant":
        return Move(constant=float(words[1]))
    if words[0] == "function":
        matched = re.fullmatch(r"(\w+)\((\w+)\)", "".join(words[1:]))
        if matched:
            return Move(function=matched.group(1), coordinate=matched.group(2))
    raise ValueError(f"a joint's move is neither a constant nor a function: {' '.join(words)}")


def read_joints(text: str) -> Model:
    """The segments, joints, coordinates and functions of a SIMM joint file."""
    named = re.search(r"^name[ \t]+(.+)$", re.sub(r"/\*.*?\*/", " ", text.replace("\r", ""), flags=re.DOTALL), flags=re.MULTILINE)
    segments: dict[str, Segment] = {}
    for name, lines in blocks(text, "segment"):
        bones = tuple(line.split()[1] for line in lines if line.split()[0] == "bone")
        mass = next((float(line.split()[1]) for line in lines if line.split()[0] == "mass"), 0.0)
        put = next((line.split()[1:] for line in lines if line.split()[0] == "masscenter"), ["0", "0", "0"])
        if len(put) != 3:
            raise ValueError(f"the segment {name} gives its mass centre {len(put)} numbers, not three")
        segments[name] = Segment(name, bones, mass, (float(put[0]), float(put[1]), float(put[2])))
    joints: list[Joint] = []
    for name, lines in blocks(text, "joint"):
        told = {line.split()[0]: line.split()[1:] for line in lines}
        missing = [word for word in ("segments", "order", "axis1", "axis2", "axis3", *MOVES) if word not in told]
        if missing:
            raise ValueError(f"the joint {name} does not give {', '.join(missing)}")
        parent, child = told["segments"]
        for end in (parent, child):
            if end not in segments:
                raise ValueError(f"the joint {name} joins {end}, which is no segment")
        order = tuple(told["order"])
        if sorted(order) != ["r1", "r2", "r3", "t"]:
            raise ValueError(f"the joint {name} has the order {' '.join(order)}")
        axes = tuple((float(a), float(b), float(c)) for a, b, c in (told[f"axis{k}"] for k in (1, 2, 3)))
        joints.append(Joint(name, parent, child, order, axes, {word: move(told[word]) for word in MOVES}))
    coordinates: dict[str, Coordinate] = {}
    for name, lines in blocks(text, "gencoord"):
        told = {line.split()[0]: line.split()[1:] for line in lines}
        low, high = (float(word) for word in told["range"])
        default = float(told["default_value"][0]) if "default_value" in told else min(max(0.0, low), high)
        coordinates[name] = Coordinate(name, low, high, default)
    functions: dict[str, tuple[tuple[float, float], ...]] = {}
    for name, lines in blocks(text, "naturalcubicspline"):
        pairs = re.findall(r"\(\s*([-+.\deE]+)\s*,\s*([-+.\deE]+)\s*\)", " ".join(lines))
        functions[name] = tuple((float(x), float(y)) for x, y in pairs)
    for joint in joints:
        for word, one in joint.moves.items():
            if one.function is not None and (one.function not in functions or one.coordinate not in coordinates):
                raise ValueError(f"{joint.name}'s {word} names {one.function}({one.coordinate}), which the file does not define")
    return Model(named.group(1).strip() if named else "", segments, tuple(joints), coordinates, functions)


def value(model: Model, one: Move, values: Mapping[str, float]) -> float:
    """What a move comes to when the coordinates have the given values. Angles are in degrees."""
    if one.function is None or one.coordinate is None:
        return one.constant
    points = model.functions[one.function]
    if len(points) != 2:
        raise ValueError(f"{one.function} has {len(points)} points: only a straight line through two is read")
    (x0, y0), (x1, y1) = points
    at = values.get(one.coordinate, model.coordinates[one.coordinate].default)
    return y0 + (y1 - y0) * (at - x0) / (x1 - x0)


def turn(axis: tuple[float, float, float], degrees: float) -> Array:
    """The 4 by 4 matrix that turns a point about an axis through the origin, counter-clockwise seen down it."""
    unit = np.array(axis, dtype=np.float64)
    unit = unit / np.linalg.norm(unit)
    x, y, z = (float(part) for part in unit)
    c, s = cos(radians(degrees)), sin(radians(degrees))
    out = np.eye(4)
    out[:3, :3] = np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ]
    )
    return out


def shift(by: tuple[float, float, float]) -> Array:
    """The 4 by 4 matrix that moves a point by a given step."""
    out = np.eye(4)
    out[:3, 3] = by
    return out


def across(model: Model, joint: Joint, values: Mapping[str, float]) -> Array:
    """Where a point of the child's frame lies in the parent's: the joint's moves multiplied in its order."""
    amounts = {word: value(model, one, values) for word, one in joint.moves.items()}
    out = np.eye(4)
    for word in joint.order:
        if word == "t":
            out = out @ shift((amounts["tx"], amounts["ty"], amounts["tz"]))
        else:
            out = out @ turn(joint.axes[int(word[1]) - 1], amounts[word])
    return out


def placed(model: Model, values: Mapping[str, float] | None = None, root: str = "ground") -> dict[str, Array]:
    """Every segment joined to the root, as the matrix from its own frame to the root's."""
    given = values or {}
    for name, at in given.items():
        if name not in model.coordinates:
            raise ValueError(f"{name} is no coordinate of this model")
        low, high = model.coordinates[name].low, model.coordinates[name].high
        if not low <= at <= high:
            raise ValueError(f"{name} = {at} is outside the range its authors gave, {low} to {high}")
    if root not in model.segments:
        raise ValueError(f"{root} is no segment of this model")
    world: dict[str, Array] = {root: np.eye(4)}
    waiting = list(model.joints)
    while waiting:
        left = []
        for joint in waiting:
            if joint.parent in world and joint.child not in world:
                world[joint.child] = world[joint.parent] @ across(model, joint, given)
            elif joint.child in world and joint.parent not in world:
                world[joint.parent] = world[joint.child] @ np.linalg.inv(across(model, joint, given))
            elif joint.parent not in world:
                left.append(joint)
        if len(left) == len(waiting):
            break
        waiting = left
    return world


def centre(model: Model, joint: Joint, world: Mapping[str, Array]) -> Array:
    """A joint's centre: the point that keeps its place in both segments' frames whatever the angles."""
    if joint.order[-1] == "t":
        return np.array(world[joint.parent][:3, 3], dtype=np.float64)
    if joint.order[0] == "t":
        return np.array(world[joint.child][:3, 3], dtype=np.float64)
    raise ValueError(f"the joint {joint.name} translates between its rotations, and has no one centre")


def moved(points: Array, matrix: Array) -> Array:
    """Points of a segment's frame, in the frame a matrix leads to."""
    out: Array = points @ matrix[:3, :3].T + matrix[:3, 3]
    return out
