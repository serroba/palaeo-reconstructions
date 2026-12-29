"""Draw the scanned tail swung as a chain: where its tip goes, where it first passes through itself, and where the ground is.

    blender --background --python tools/bones_tail_sweep_view.py -- --publish docs/bones/v14 --film

Reads the table `tools/bones_tail_sweep.py` wrote, the limits it read and
the joints and shapes `tools/bones_tail.py` wrote. Three pictures:

- from above, the tail where its tip is farthest out to each side, the
  tip's path from no share of the joints' limits to all of it, the tip
  where two parts that are not neighbours first cross, and the tip
  farthest out with one angle at every joint;
- from the right side, the tail where it first reaches the ground swung
  down and where its tip is highest swung up, with the two ground lines;
- from above, the tail at the share of its limits at which it first
  passes through itself to each side, the two parts that cross in red.

The scene is saved, opened again and held against the table before
anything is drawn: every part of every posed tail, every mark of a path
and every dot and line. What was looked at is written beside the pictures.
With `--film` the four swings are filmed from rest to the whole of the
mean limits and back. The film's own tails are made when it is drawn and
are not part of what is held against the table.

Every joint is turned at once and by the same share of its own limit.
That is a rule, and no way a tail is known to have been held. Nothing but
bone is here: see `tools/bones/sweep.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_tail_sweep as tool
import bones_view as view
import bpy
import numpy as np
from bones import bend, chain, simm, sweep
from bones.made_up import block
from bones_tail_range_view import SPECIMEN, emptied, framed
from bones_view import BLUE, BONE, FPS, INK, PALE, RED, SOFT, TAIL_CREDIT
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v14" / "sweep.json"
DRAWN = "drawn.json"
OWN = "Swung here by a rule, every joint by one share of its own limit · bone alone · not reviewed by a specialist"
WAY = {one.name: one for one in bend.WAYS}
# Which picture a swing is seen in: the sides from above, down and up from the right side.
SEEN_FROM = {"right": "above", "left": "above", "down": "side", "up": "side"}
PICTURE = {"above": "Sides", "side": "Ups"}
# The model's axes in Blender's, X forward, Y up and Z right becoming X forward, Z up and Y left, and that turned to look down from above.
TURNED = {
    "side": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    "above": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
}
# How far a mark stands towards the camera from the bones it is drawn over.
NEARER = 20.0
# How close a thing must stand to where the table has it, in metres.
EXACT = 1e-5
# How many letters of the words under a title fit across a picture.
WIDE = 146


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=tool.SHAPES, help="the bones and ends tools/bones_tail.py wrote with --build")
    parser.add_argument("--joints", type=Path, default=tool.JOINTS)
    parser.add_argument("--sides", type=Path, default=tool.SIDES, help="the table of the bends to the sides")
    parser.add_argument("--ups", type=Path, default=tool.UPS, help="the table of the bends down and up")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v14" / "views")
    parser.add_argument("--scene", type=Path, default=ROOT / "build" / "bones" / "v14" / "sweep.blend", help="where the scene is saved before it is checked")
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP, and what was checked")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--seconds", type=float, default=2.0, help="how long the film gives each of the four swings")
    parser.add_argument("--self-test", action="store_true", help="stage a made-up chain, and spoil the saved scene twelve ways, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def frame(seen: str, across: float = 0.0, depth: float = 0.0, up: float = 0.0) -> np.ndarray:
    """The matrix from the model's frame to the picture's, for one view moved to its place."""
    out = np.eye(4)
    out[:3, :3] = TURNED[seen]
    out[:3, 3] = (across, depth, up)
    return out


def turned(own: Mapping[str, Mapping[str, Any]], way: str, share: float) -> dict[str, float]:
    """Every joint's number for one way at a share of its own mean limit."""
    return sweep.values(sweep.shared(own[way][tool.MAIN], share), WAY[way])


class Copy:
    """One copy of the tail's parts in the picture, each part a Blender object named by its place in the chain."""

    def __init__(self, prefix: str, tail: sweep.Chain, meshes: dict[str, Any], into: Any, placing: np.ndarray, colour: Callable[[int], Any]) -> None:
        self.tail, self.placing, self.things = tail, placing, []
        for k, (part, shape) in enumerate(zip(tail.parts, tail.shapes, strict=True)):
            if part not in meshes:
                mesh = bpy.data.meshes.new(part)
                mesh.from_pydata(np.asarray(shape.corners).tolist(), [], np.asarray(shape.faces).astype(int).tolist())
                mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
                mesh.update()
                meshes[part] = mesh
            thing = bpy.data.objects.new(f"{prefix}.{k}", meshes[part])
            # A part turned a quarter of the way round has its turn kept as three angles only to about a hundredth of a millimetre at its far end. Kept as four numbers it is kept ten times closer.
            thing.rotation_mode = "QUATERNION"
            thing.color = colour(k)
            into.objects.link(thing)
            self.things.append(thing)
        self.pose({})

    def pose(self, turns: Mapping[str, float]) -> None:
        placed = self.tail.placed(turns)
        for part, thing in zip(self.tail.parts, self.things, strict=True):
            thing.matrix_world = Matrix((self.placing @ placed[part]).tolist())


def marks(name: str, points: np.ndarray, size: float, colour: Any, into: Any) -> Any:
    """A small eight-sided mark at each of some places of the picture, all in one object."""
    tips = size * np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [0, 0, 1.0], [0, 0, -1.0]])
    sides = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    corners = (points[:, None, :] + tips[None, :, :]).reshape(-1, 3)
    faces = (sides[None, :, :] + 6 * np.arange(len(points))[:, None, None]).reshape(-1, 3)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners.tolist(), [], faces.tolist())
    thing = bpy.data.objects.new(name, mesh)
    thing.color = colour
    into.objects.link(thing)
    return thing


def origin(name: str, across: float, up: float, into: Any) -> None:
    thing = bpy.data.objects.new(name, None)
    thing.location = (across, 0.0, up)
    into.objects.link(thing)


def credits(left: float, top: float, into: Any, size: float) -> None:
    for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
        view.words(credit, left, top - 1.5 * size * k, size, into, SOFT)


def headed(title: str, said: list[str], left: float, top: float, unit: float, into: Any) -> float:
    """A title and what is said under it, set above a picture's top. The height they take is handed back."""
    lines = [line for part in said for line in textwrap.wrap(part, WIDE)]
    view.words(title, left, top + (1.6 * len(lines) + 2.6) * unit, 1.75 * unit, into)
    for k, line in enumerate(lines):
        view.words(line, left, top + (1.6 * (len(lines) - k) - 0.4) * unit, 0.93 * unit, into, SOFT)
    return (1.6 * len(lines) + 5.4) * unit


def spread(tail: sweep.Chain, placing: np.ndarray, poses: list[Mapping[str, float]], more: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The least and the greatest of every corner of some poses of the tail, and of some other places of the model, in the picture's axes."""
    found = [shape.corners for turns in poses for shape in tail.posed(turns)]
    if more is not None and len(more):
        found.append(np.asarray(more, dtype=np.float64).reshape(-1, 3))
    points = np.concatenate(found) @ placing[:3, :3].T + placing[:3, 3]
    return points.min(axis=0), points.max(axis=0)


def bone(k: int) -> Any:
    return PALE if k == 0 else BONE


def pale(k: int) -> Any:
    return PALE


def swung(seen: str, ways: tuple[str, str], table: Mapping[str, Any], tail: sweep.Chain, own: Mapping[str, Mapping[str, Any]], meshes: dict[str, Any]) -> tuple[float, float, float, float]:
    """One picture of two swings: the tail at rest, a pose each way, each tip's path, and the dots and lines. Its box is handed back."""
    name = PICTURE[seen]
    into = view.group(name)
    origin(f"{name}.Origin", 0.0, 0.0, into)
    rest = np.asarray(table["tail"]["tip_m"], dtype=np.float64)
    near = frame(seen, depth=-NEARER)
    Copy(f"{name}.Rest", tail, meshes, into, frame(seen, depth=2.0), pale)
    poses: list[Mapping[str, float]] = [{}]
    drawn: dict[str, tuple[str, Any]] = {}
    paths = []
    low, high = spread(tail, frame(seen), [{}])
    size = float(high[0] - low[0]) / 260
    for depth, way in zip((0.0, -2.0), ways, strict=True):
        told = table["ways"][way]
        # Swung down, the pose drawn is the one that first reaches the ground with the hips as walked, where there is one.
        ground = told[tool.MAIN]["ground"]["walked"] if way == "down" else None
        kind, at = ("Ground", ground) if ground is not None else ("Far", told[tool.MAIN]["farthest"])
        drawn[way] = (kind, at)
        turns = turned(own, way, at["share"])
        poses.append(turns)
        Copy(f"{name}.{kind}.{way}", tail, meshes, into, frame(seen, depth=depth), bone).pose(turns)
        path = rest + np.asarray(told["path_m"], dtype=np.float64)
        paths.append(path)
        marks(f"{name}.Path.{way}", path @ near[:3, :3].T + near[:3, 3], size, INK, into)
        for what, where, colour in (("Meets", told[tool.MAIN]["meets"], RED), ("Equal", told["equal"]["farthest"], BLUE)):
            if where is not None:
                paths.append(rest + np.asarray(where["tip_moved_m"], dtype=np.float64)[None, :])
                place = (rest + np.asarray(where["tip_moved_m"])) @ near[:3, :3].T + near[:3, 3] - [0.0, 2.0, 0.0]
                view.ball(f"{name}.{what}.{way}", place.tolist(), 2.6 * size, colour, into)
    # The picture takes in every pose, every place on a path and every dot.
    low, high = spread(tail, frame(seen), poses, np.concatenate(paths))
    left, right, foot, top = float(low[0]) - 0.3, float(high[0]) + 0.3, float(low[2]) - 0.15, float(high[2]) + 0.15
    unit = (right - left) / 60
    one, other = (table["ways"][way] for way in ways)
    far = [told[tool.MAIN]["farthest"] for told in (one, other)]
    equal = [told["equal"]["farthest"] for told in (one, other)]
    if seen == "above":
        met = [told[tool.MAIN]["meets"] for told in (one, other)]
        crossing = (
            "Nothing crosses to either side."
            if met[0] is None and met[1] is None
            else "Red: the tip where two parts that are not neighbours first pass through each other, " + " and ".join(f"{way} with {at['turned_deg']:.0f}°" for way, at in zip(ways, met, strict=True) if at is not None) + "."
        )
        said = (
            "Every joint is turned by the same share of its own limit, the mean of its runs with the chevrons counted. Dots: where the tip "
            f"goes from no share to all of it, in {tool.STEPS} steps. Drawn: the tail where its tip is farthest out, {far[0]['reach_m']:.2f} m to the right with the joints "
            f"turned {far[0]['turned_deg']:.0f}° in all and {far[1]['reach_m']:.2f} m to the left with {far[1]['turned_deg']:.0f}°. {crossing} "
            f"Blue: the tip farthest out with one angle at every joint, {equal[0]['reach_m']:.2f} m and {equal[1]['reach_m']:.2f} m."
        )
        lines = [
            said,
            "From above · the animal's left is up · pale: the tail as the scan has it · bone alone, and no leg or body for the tail to meet",
        ]
        title = "The scanned tail swung to each side, every joint at once"
    else:
        above = table["tail"]["rest_above_ground_m"]
        for which, said in (("walked", "ground, hips as walked"), ("at_rest", "ground, legs straight")):
            level = float(table["plan"]["ground_m"][which])
            view.bar(f"{name}.Line.{which}", left, right, level - 0.012, level + 0.012, 4.0, SOFT, into)
            view.words(said, right, level + 0.3 * unit, 0.85 * unit, into, SOFT, align="RIGHT")
            foot = min(foot, level - 2.0 * unit)
        kind, at = drawn[ways[0]]
        down = f"where a corner of it first lies below the ground with the hips as the leg model walked, the joints turned {at['turned_deg']:.0f}° in all" if kind == "Ground" else f"where its tip is lowest, the joints turned {at['turned_deg']:.0f}° in all"
        said = (
            "Every joint is turned by the same share of its own limit, the mean of its runs with the limit on the zygapophyses. Dots: where "
            f"the tip goes from no share to all of it, in {tool.STEPS} steps. Drawn down: the tail {down}. "
            f"Drawn up: the tail where its tip is highest, {far[1]['reach_m']:.2f} m up with the joints turned {far[1]['turned_deg']:.0f}°. Blue: the tip lowest and highest with one angle at every joint. "
            f"The lines are the ground with the hips as the leg model walked and with its legs straight, {above['walked']:.2f} m and {above['at_rest']:.2f} m under the tail at rest, "
            "below hip joint centres carried here from another animal."
        )
        lines = [
            said,
            "From the right side · pale: the tail as the scan has it · bone alone",
        ]
        title = "The scanned tail swung down and up, every joint at once"
    head = headed(title, lines, left, top, unit, into)
    credits(left, foot - 2.0 * unit, into, 0.75 * unit)
    return left - unit, right + unit, foot - 5.8 * unit, top + head


def crossed(table: Mapping[str, Any], tail: sweep.Chain, own: Mapping[str, Mapping[str, Any]], meshes: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """The picture of the tail where it first passes through itself to each side. Its box is handed back, or nothing where it never does."""
    into = view.group("Meets")
    ways = [way for way in ("right", "left") if table["ways"][way][tool.MAIN]["meets"] is not None]
    if not ways:
        return None
    seen, across = "above", 0.0
    left = top = foot = None
    spans = []
    for way in ways:
        at = table["ways"][way][tool.MAIN]["meets"]
        turns = turned(own, way, at["share"])
        low, high = spread(tail, frame(seen), [turns])
        across += 0.0 if left is None else -float(low[0]) + 0.5
        origin(f"Meets.{way}.Origin", across, 0.0, into)
        red = {int(part) for pair in at["parts"] for part in pair[:2]}
        Copy(f"Meets.{way}", tail, meshes, into, frame(seen, across=across), lambda k, red=red: RED if k in red else bone(k)).pose(turns)
        left = float(low[0]) + across if left is None else left
        top, foot = float(high[2]) if top is None else max(top, float(high[2])), float(low[2]) if foot is None else min(foot, float(low[2]))
        spans.append((float(low[0]) + across, way, at))
        across += float(high[0])
    left, right = left - 0.3, across + 0.3
    # The picture is no narrower than its words.
    right = max(right, left + 7.4)
    unit = (right - left) / 60
    for start, way, at in spans:
        view.words(f"to the {way} · {at['turned_deg']:.0f}° in all · {100 * at['share']:.0f}% of each joint's own limit", start, foot - 1.8 * unit, 0.93 * unit, into)
    told = " and ".join(f"the hip and the part behind joint {max(int(at['parts'][0][0]), int(at['parts'][0][1]))} swung to the {way}" if 0 in at["parts"][0][:2] else f"parts {at['parts'][0][0]} and {at['parts'][0][1]} swung to the {way}" for _, way, at in spans)
    far = [table["ways"][way][tool.MAIN]["farthest"]["turned_deg"] for way in ways]
    said = (
        "The tail swung until two parts of it that are not neighbours first pass through each other, every joint turned by the same share of "
        f"its own mean limit. In red, the two parts: {told}. "
        "The tip is farthest out long before, with the joints turned " + " and ".join(f"{turn:.0f}°" for turn in far) + " in all."
    )
    lines = [
        said,
        "From above · the animal's left is up · bone alone, and no leg or body for the tail to meet",
    ]
    head = headed("Where the swung tail first passes through itself", lines, left, top, unit, into)
    credits(left, foot - 4.4 * unit, into, 0.75 * unit)
    return left - unit, right + unit, foot - 8.2 * unit, top + head


def stage(table: Mapping[str, Any], tail: sweep.Chain, own: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Everything the pictures show, staged in an empty scene. The pictures' boxes are handed back."""
    emptied()
    meshes: dict[str, Any] = {}
    boxes = {
        "sides": swung("above", ("right", "left"), table, tail, own, meshes),
        "ups": swung("side", ("down", "up"), table, tail, own, meshes),
        "meets": crossed(table, tail, own, meshes),
    }
    return {"boxes": {name: box for name, box in boxes.items() if box is not None}}


# What follows checks the saved scene, and uses none of the functions above that place a thing.


def placed(seen: str, at: Any) -> tuple[float, float]:
    """Where a place of the scan's frame falls in a view, across and up, before the view is moved: written out view by view."""
    x, y, z = (float(one) for one in np.asarray(at, dtype=np.float64).reshape(3))
    return {"side": (x, y), "above": (x, -z)}[seen]


def found(name: str) -> Any:
    thing = bpy.data.objects.get(name)
    if thing is None:
        raise KeyError(name)
    return thing


def stands(thing: Any) -> tuple[float, float]:
    return float(thing.matrix_world.translation[0]), float(thing.matrix_world.translation[2])


def corner(thing: Any, at: Any) -> tuple[float, float]:
    """Where a place of a thing's own frame stands in the picture."""
    there = thing.matrix_world @ Vector([float(one) for one in at])
    return float(there[0]), float(there[2])


def same_colour(thing: Any, colour: Any) -> bool:
    return bool(np.allclose(list(thing.color), list(colour), atol=1e-6))


def held_up(table: Mapping[str, Any], tail: sweep.Chain, own: Mapping[str, Mapping[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    """What in the scene is not as the table has it, and what was looked at."""
    faults: list[str] = []
    looked: dict[str, Any] = {"tails": 0, "parts": 0, "path_marks": 0, "dots": 0, "lines": 0, "red_parts": 0}
    rest = np.asarray(table["tail"]["tip_m"], dtype=np.float64)
    last = len(tail.parts) - 1

    def off(there: tuple[float, float], base: tuple[float, float], seen: str, place: Any) -> bool:
        wanted = placed(seen, place)
        return math.hypot(there[0] - base[0] - wanted[0], there[1] - base[1] - wanted[1]) > EXACT

    def copy(prefix: str, base: tuple[float, float], seen: str, turns: Mapping[str, float], moved: Any) -> None:
        """One tail: every part corner for corner and where the pose puts it, and its tip where the table has it."""
        looked["tails"] += 1
        posed = tail.posed(turns)
        for k, (shape, there) in enumerate(zip(tail.shapes, posed, strict=True)):
            thing = found(f"{prefix}.{k}")
            looked["parts"] += 1
            if len(thing.data.vertices) != len(shape.corners) or len(thing.data.polygons) != len(shape.faces):
                faults.append(f"{prefix}.{k}: not the part it is named for, corner for corner")
                continue
            for index in (0, len(shape.corners) // 2):
                if off(corner(thing, thing.data.vertices[index].co), base, seen, there.corners[index]):
                    faults.append(f"{prefix}.{k}: the part is not where its pose puts it")
                    break
        if off(corner(found(f"{prefix}.{last}"), tail.tip), base, seen, rest + np.asarray(moved, dtype=np.float64)):
            faults.append(f"{prefix}: the tip is not where the table has it")

    for seen, name in PICTURE.items():
        base = stands(found(f"{name}.Origin"))
        copy(f"{name}.Rest", base, seen, {}, np.zeros(3))
        for way in (one for one, where in SEEN_FROM.items() if where == seen):
            told = table["ways"][way]
            ground = told[tool.MAIN]["ground"]["walked"] if way == "down" else None
            kind, at = ("Ground", ground) if ground is not None else ("Far", told[tool.MAIN]["farthest"])
            copy(f"{name}.{kind}.{way}", base, seen, turned(own, way, at["share"]), at["tip_moved_m"])
            path = found(f"{name}.Path.{way}")
            corners = np.array([list(path.matrix_world @ one.co) for one in path.data.vertices]).reshape(-1, 6, 3).mean(axis=1) if len(path.data.vertices) % 6 == 0 else np.empty((0, 3))
            looked["path_marks"] += len(corners)
            if len(corners) != len(told["path_m"]):
                faults.append(f"{name}.Path.{way}: {len(corners)} marks are on the path and the table has {len(told['path_m'])} places")
            elif any(off((float(mark[0]), float(mark[2])), base, seen, rest + np.asarray(moved)) for mark, moved in zip(corners, told["path_m"], strict=True)):
                faults.append(f"{name}.Path.{way}: a mark of the path is not where the table has the tip")
            for what, where in (("Meets", told[tool.MAIN]["meets"]), ("Equal", told["equal"]["farthest"])):
                dot = bpy.data.objects.get(f"{name}.{what}.{way}")
                if (dot is None) != (where is None):
                    faults.append(f"{name}.{what}.{way}: a dot is drawn where the table has none, or none where it has one")
                elif dot is not None:
                    looked["dots"] += 1
                    if off(stands(dot), base, seen, rest + np.asarray(where["tip_moved_m"])):
                        faults.append(f"{name}.{what}.{way}: the dot is not where the table has the tip")
        if seen == "side":
            for which, level in table["plan"]["ground_m"].items():
                line = found(f"{name}.Line.{which}")
                heights = [float((line.matrix_world @ one.co)[2]) for one in line.data.vertices]
                looked["lines"] += 1
                if abs(sum(heights) / len(heights) - base[1] - float(level)) > EXACT:
                    faults.append(f"{name}.Line.{which}: the ground is not drawn where the table has it")
    for way in ("right", "left"):
        at = table["ways"][way][tool.MAIN]["meets"]
        if at is None:
            if bpy.data.objects.get(f"Meets.{way}.0") is not None:
                faults.append(f"Meets.{way}: a tail is drawn that passes through itself where the table has none")
            continue
        base = stands(found(f"Meets.{way}.Origin"))
        copy(f"Meets.{way}", base, "above", turned(own, way, at["share"]), at["tip_moved_m"])
        red = {int(part) for pair in at["parts"] for part in pair[:2]}
        looked["red_parts"] += len(red)
        faults += [f"Meets.{way}.{k}: the part does not wear the colour the table gives it" for k in range(len(tail.parts)) if same_colour(found(f"Meets.{way}.{k}"), RED) != (k in red)]
    return faults, looked


# The self-test's made-up chain.

LONG = 1.0
COUNT = 8


def made() -> tuple[dict[str, Any], sweep.Chain, dict[str, dict[str, Any]]]:
    """A wide block and eight bars behind it, limits by which the bars close on the block to each side, and the table the study finds for them."""
    bones = [f"bone_{k + 1}" for k in range(COUNT)]
    centres = np.array([[-LONG * k, 0.0, 0.0] for k in range(COUNT)])
    model = chain.model("a made-up chain", "root", bones, centres, np.stack([np.eye(3)] * COUNT), [["root"], *[[one] for one in bones]], bend.CAP)

    def mesh(low: tuple[float, float, float], high: tuple[float, float, float]) -> simm.Mesh:
        points, faces = block(low, high, 2)
        return simm.Mesh(points, tuple(tuple(int(one) for one in face) for face in faces))

    meshes = {"root": mesh((0.05, -0.3, -0.8), (0.6, 0.3, 0.8)), **{one: mesh((-0.95, -0.05, -0.05), (-0.05, 0.05, 0.05)) for one in bones[:-1]}}
    meshes[bones[-1]] = mesh((-0.95, -0.05, -0.05), (-0.05, 0.06, 0.07))
    tail = sweep.chained(model, meshes)
    down = np.array([2.0, 2.0, 2.0, 2.0, 10.0, 20.0, 30.0, 40.0])
    own = {
        "right": {"least": np.full(COUNT, 38.0), "mean": np.full(COUNT, 43.0), "most": np.full(COUNT, 45.0)},
        "left": {"least": np.full(COUNT, 37.0), "mean": np.full(COUNT, 43.5), "most": np.full(COUNT, 45.0)},
        "down": {"least": down - 2.0, "mean": down, "most": np.minimum(45.0, down + 4.0)},
        "up": {"least": np.full(COUNT, 28.0), "mean": np.full(COUNT, 30.0), "most": np.full(COUNT, 34.0)},
    }
    table = tool.study(tail, own, {"walked": -1.88, "at_rest": -3.38}, 0.05, 0.005)
    return table, tail, own


def self_test() -> None:
    """Stage a made-up chain, see the saved scene held up, and see each of twelve spoiled scenes noticed."""
    table, tail, own = made()
    ways = table["ways"]
    if ways["right"]["mean"]["meets"] is None or ways["left"]["mean"]["meets"] is None or ways["down"]["mean"]["ground"]["walked"] is None:
        raise SystemExit("bones tail sweep view self-test: the made-up chain does not close on itself and reach the ground, so nothing of that would be staged")

    def moved(name: str, by: tuple[float, float, float]) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(name)
            thing.location = [thing.location[k] + by[k] for k in range(3)]

        return spoil

    def coloured(name: str, colour: Any) -> Callable[[], None]:
        def spoil() -> None:
            found(name).color = colour

        return spoil

    def fewer(name: str, corners_gone: int, faces_gone: int) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(name)
            corners = [list(one.co) for one in thing.data.vertices][corners_gone:]
            sides = [[k - corners_gone for k in face.vertices] for face in thing.data.polygons if min(face.vertices) >= corners_gone][faces_gone:]
            mesh = bpy.data.meshes.new("Fewer")
            mesh.from_pydata(corners, [], sides)
            thing.data = mesh

        return spoil

    def gone(name: str) -> Callable[[], None]:
        def spoil() -> None:
            bpy.data.objects.remove(found(name))

        return spoil

    spoiled: dict[str, tuple[Callable[[], None] | None, str | None]] = {
        "as staged": (None, None),
        "a part of a swung tail moved": (moved("Sides.Far.right.5", (0.0, 0.0, 0.02)), "Sides.Far.right.5: the part is not where its pose puts it"),
        "the last part of a swung tail moved": (moved(f"Ups.Far.up.{COUNT}", (0.02, 0.0, 0.0)), "Ups.Far.up: the tip is not where the table has it"),
        "the hip moved under a tail at rest": (moved("Ups.Rest.0", (0.0, 0.0, -0.02)), "Ups.Rest.0: the part is not where its pose puts it"),
        "a face gone from a part": (fewer("Sides.Rest.2", 0, 1), "Sides.Rest.2: not the part it is named for"),
        "a mark gone from a path": (fewer("Sides.Path.left", 6, 0), "Sides.Path.left: 20 marks are on the path"),
        "a path moved": (moved("Ups.Path.down", (0.0, 0.0, 0.02)), "Ups.Path.down: a mark of the path"),
        "a crossing's dot moved": (moved("Sides.Meets.left", (0.02, 0.0, 0.0)), "Sides.Meets.left: the dot is not where"),
        "a crossing's dot gone": (gone("Sides.Meets.right"), "Sides.Meets.right: a dot is drawn where the table has none, or none"),
        "the dot of one angle at every joint moved": (moved("Ups.Equal.down", (0.0, 0.0, 0.02)), "Ups.Equal.down: the dot is not where"),
        "a ground line moved": (moved("Ups.Line.walked", (0.0, 0.0, 0.05)), "Ups.Line.walked: the ground is not drawn where"),
        "a part that crosses not in red": (coloured("Meets.right.0", BONE), "Meets.right.0: the part does not wear"),
        "a part that does not cross in red": (coloured("Meets.left.3", RED), "Meets.left.3: the part does not wear"),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "made.blend")
        stage(table, tail, own)
        bpy.ops.wm.save_as_mainfile(filepath=path)
        for said, (spoil, wanted) in spoiled.items():
            bpy.ops.wm.open_mainfile(filepath=path)
            if spoil is not None:
                spoil()
                bpy.context.view_layer.update()
            faults, looked = held_up(table, tail, own)
            if wanted is None and faults:
                raise SystemExit(f"bones tail sweep view self-test: the scene {said} is not held up: {faults[0]}")
            if wanted is None:
                # A tail at rest and one swung each way in each of two pictures, and one where it crosses to each side: eight tails of nine parts.
                # A path of 21 marks each way, a crossing's dot each side, a dot of one angle each way, two ground lines, two red parts each side.
                wanted_looked = {"tails": 8, "parts": 8 * (COUNT + 1), "path_marks": 4 * (tool.STEPS + 1), "dots": 2 + 4, "lines": 2, "red_parts": 4}
                if looked != wanted_looked:
                    raise SystemExit(f"bones tail sweep view self-test: {looked} was looked at in the scene {said}, which holds {wanted_looked}")
            if wanted is not None and not any(wanted in fault for fault in faults):
                raise SystemExit(f"bones tail sweep view self-test: {said}, and it was not noticed")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoiled) - 1, "blender": bpy.app.version_string}))


def film(args: argparse.Namespace, table: Mapping[str, Any], tail: sweep.Chain, own: Mapping[str, Mapping[str, Any]]) -> tuple[Path, int]:
    """The four swings, each from rest to the whole of the mean limits and back."""
    scene = bpy.context.scene
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    each = round(args.seconds * FPS)
    made_ = 0
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    rest = np.asarray(table["tail"]["tip_m"], dtype=np.float64)
    meshes: dict[str, Any] = {}
    for seen, ways, said in (
        ("above", ("right", "left"), "The scanned tail swung to each side, every joint at once"),
        ("side", ("down", "up"), "The scanned tail swung down and up, every joint at once"),
    ):
        paths = np.concatenate([rest + np.asarray(table["ways"][way]["path_m"]) for way in ways])
        low, high = spread(tail, frame(seen), [{}, *[turned(own, way, share) for way in ways for share in (0.25, 0.5, 0.75, 1.0)]], paths)
        if seen == "side":
            low[2] = min(low[2], min(table["plan"]["ground_m"].values()) - 0.2)
        # The words take the top and the foot of the frame: the bones are given the band between them.
        across = max(float(high[0] - low[0]) / 0.9, float(high[2] - low[2]) / 0.62)
        half = across / 2
        shot = view.group(f"Film.{seen}")
        data = bpy.data.cameras.new(shot.name)
        data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", across, 0.1, 200.0
        camera = bpy.data.objects.new(shot.name, data)
        camera.location, camera.rotation_euler = (float(low[0] + high[0]) / 2, -60.0, float(low[2] + high[2]) / 2 + 0.06 * across), (math.radians(90), 0, 0)
        shot.objects.link(camera)
        view.caption(said, camera, -half * 0.93, half * 0.88, across * 0.03, shot)
        now = view.caption("", camera, -half * 0.93, half * 0.80, across * 0.0245, shot)
        state = {colour: view.caption("", camera, -half * 0.93, half * 0.725, across * 0.0245, shot, colour) for colour in (SOFT, RED)}
        view.caption(
            "from above · the animal's left is up · pale: the tail as the scan has it" if seen == "above" else "from the right side · the lines: the ground, hips as walked and legs straight",
            camera, -half * 0.93, half * 0.655, across * 0.0195, shot, SOFT,
        )
        view.caption("a rule, and no way a tail is known to have been held · bone alone, and no leg or body", camera, -half * 0.93, half * 0.59, across * 0.0195, shot, SOFT)
        for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
            view.caption(credit, camera, -half * 0.93, -half * (0.84 + 0.045 * k), across * 0.0118, shot, SOFT)
        if seen == "side":
            for level in table["plan"]["ground_m"].values():
                view.bar("Film.Line", float(low[0]) - across, float(high[0]) + across, float(level) - 0.012, float(level) + 0.012, 4.0, SOFT, shot)
        Copy(f"Film.{seen}.Rest", tail, meshes, shot, frame(seen, depth=2.0), pale)
        moving = Copy(f"Film.{seen}.Swung", tail, meshes, shot, frame(seen), bone)
        view.only(shot)
        scene.camera = camera
        for way in ways:
            told = table["ways"][way][tool.MAIN]
            where = f"to the {way}" if seen == "above" else way
            # What a swing passes on its way, and at which share of the limits.
            passed = [(told["meets"]["share"], "two parts that are not neighbours pass through each other")] if told["meets"] is not None else []
            passed += [(at["share"], f"below the ground, {which}") for which, at in zip(("hips as walked", "legs straight"), told["ground"].values(), strict=True) if at is not None]
            for step in range(each):
                # There and back at one rate.
                share = 1.0 - abs(2.0 * step / (each - 1) - 1.0)
                moving.pose(turned(own, way, share))
                now.data.body = f"now {100 * share:.0f}% of each joint's own limit {where} · {share * told['turned_deg']:.0f}° in all"
                over = [text for at, text in passed if share >= at]
                state[RED].data.body = over[-1] if over else ""
                state[SOFT].data.body = "" if over else "clear of itself and of the ground"
                made_ += 1
                scene.render.filepath = str(frames / f"{made_:04d}.png")
                bpy.ops.render.render(write_still=True)
    out = args.out / "tail-sweep.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%04d.png"), "-frames:v", str(made_),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(out)],
        check=True,
    )
    return out, made_


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    tail = tool.read(args.shapes, json.loads(args.joints.read_text(encoding="utf-8")))
    own = tool.limits({"sides": json.loads(args.sides.read_text(encoding="utf-8")), "ups": json.loads(args.ups.read_text(encoding="utf-8"))}, len(tail.parts) - 1)
    staged = stage(table, tail, own)
    args.scene.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.scene))
    bpy.ops.wm.open_mainfile(filepath=str(args.scene))
    faults, looked = held_up(table, tail, own)
    if faults:
        raise SystemExit("bones tail sweep view: the saved scene is not as the table has it: " + "; ".join(faults[:5]))
    args.out.mkdir(parents=True, exist_ok=True)
    pictures = {}
    for name, group in (("sides", "Sides"), ("ups", "Ups"), ("meets", "Meets")):
        if name not in staged["boxes"]:
            continue
        view.only(bpy.data.collections[group])
        pictures[name] = args.out / f"{name}.png"
        framed(name.title(), pictures[name], tuple(staged["boxes"][name]), 1400, args.publish / f"{name}.webp" if args.publish else None)
    told = {
        "about": "what tools/bones_tail_sweep_view.py found when it opened its saved scene again and set every part, mark, dot and line against the table",
        "version": table["version"],
        "blender": bpy.app.version_string,
        "faults": len(faults),
        **looked,
    }
    if args.publish:
        (args.publish / DRAWN).write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
    shown = {"pictures": {name: str(path) for name, path in pictures.items()}, **told}
    if args.film:
        out, count = film(args, table, tail, own)
        shown |= {"film": str(out), "frames": count}
    print(json.dumps(shown))


if __name__ == "__main__":
    main()
