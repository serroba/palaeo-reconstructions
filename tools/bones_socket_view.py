"""Draw the spheres fitted to the hip sockets of the published leg model and of the scanned hip.

    blender --background --python tools/bones_socket_view.py -- --publish docs/bones/v13 --film
    blender --background --factory-startup --python-exit-code 1 --python tools/bones_socket_view.py -- --self-test

Reads the table and the counted points `tools/bones_socket.py` wrote, and
the bones `tools/bones_inventory.py` wrote. Two pictures:

- the leg model's two sockets, each from its own side, with the points of
  the wall that were counted, the sphere fitted to them and the joint
  file's hip joint centre;
- the scanned hip from the right, from the left and from the front, with
  the part of each roof that was counted, the sphere fitted to it, the
  centre Bones V10 carried there and every centre found with what was
  tried.

With `--film` the scanned hip is turned once around.

Nothing is drawn before it is checked. The scene is saved and opened
again, and every mark in it is set against the table by arithmetic of its
own: each centre and each circle has to stand where the table has it in
the frame of the bone drawn in that view, each circle has to be as wide
as its sphere, each coloured part has to hold the faces that were counted
and no others, and each has to wear its own side's colour. `--self-test`
needs no deposit: it stages made-up bones, sees the saved scene held up,
and spoils it eleven ways to see each noticed.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_view as view
import bpy
import numpy as np
from bones_tail_range_view import emptied, framed
from bones_view import BLUE, BONE, FPS, INK, LEG_CREDIT, PALE, RED, SOFT, TAIL_CREDIT

ROOT = Path(__file__).resolve().parents[1]
# The names tools/bones_socket.py uses. It is not read in here, since it needs a library that Blender's Python lacks.
SHAPES = ROOT / "build" / "bones" / "v1" / "bones.npz"
KEPT = ROOT / "build" / "bones" / "v13" / "socket.npz"
TABLES = ROOT / "docs" / "bones" / "v13"
MAIN = "socket.json"
DRAWN = "drawn.json"
HIP = "tail.hip.1"
PUBIS = "leg.pubis3.asc"
MODEL = {"right": ("leg.ilium_R3.asc", PUBIS, "leg.ischium_R3.asc"), "left": ("leg.ilium_L3.asc", PUBIS, "leg.ischium_L3.asc")}
PARTS = ("ilium", "pubis", "ischium")
SIDES = ("right", "left")
ANIMALS = "Leg model of MOR 555 · scanned hip of RGM.792000 · the bones of two animals"
OWN = "Spheres fitted here by a rule · no cartilage · not reviewed by a specialist"
SIDE_COLOUR = {"right": BLUE, "left": RED}
ISCHIUM = (0.86, 0.52, 0.08, 1.0)
PART_COLOUR = {"pubis": (0.20, 0.55, 0.30, 1.0), "ischium": ISCHIUM}
# Each way of looking, as the turn that brings it in front of the camera: across the picture, up it, and towards the eye.
SEEN = {
    "side": np.eye(3),
    "left": np.diag([-1.0, 1.0, -1.0]),
    "front": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
}
# Which side's socket each way of looking at the scan shows.
SHOWS = {"side": ("right",), "left": ("left",), "front": SIDES}
OWN_WAY = {"right": "side", "left": "left"}
# How far towards the eye each kind of mark is moved, in metres, so that no bone hides it.
PUSHED, RING_AT, TRIED_AT, DOT_AT = 1.6, 2.6, 2.7, 2.8
# A mark stands where the table has it when it is within this, in metres.
EXACT = 1e-5
ROUND = 96


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones tools/bones_inventory.py wrote with --build")
    parser.add_argument("--kept", type=Path, default=KEPT, help="the counted points tools/bones_socket.py wrote")
    parser.add_argument("--tables", type=Path, default=TABLES, help="the folder with the table of the sockets")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v13" / "views")
    parser.add_argument("--scene", type=Path, default=ROOT / "build" / "bones" / "v13" / "socket.blend", help="where the scene is saved before it is checked")
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP, and what was checked")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--seconds", type=float, default=8.0, help="how long the film is")
    parser.add_argument("--self-test", action="store_true", help="stage made-up bones, and spoil the saved scene eleven ways, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def seen(points: Any, way: str, across: float = 0.0, up: float = 0.0, towards: float = 0.0) -> np.ndarray:
    """Points as one way of looking has them, moved across and up the picture and towards the eye."""
    out: np.ndarray = np.asarray(points, dtype=np.float64).reshape(-1, 3) @ SEEN[way].T + np.array([across, up, towards])
    return out


def ring(name: str, centre: np.ndarray, radius: float, thick: float, colour: Any, into: Any, plane: tuple[int, int] = (0, 1)) -> Any:
    """A flat circle of some thickness about a place, in the plane of two of the axes."""
    angle = 2 * math.pi * np.arange(ROUND) / ROUND
    points = np.tile(np.asarray(centre, dtype=np.float64), (2 * ROUND, 1))
    for k, reach in enumerate((radius - thick / 2, radius + thick / 2)):
        points[k * ROUND : (k + 1) * ROUND, plane[0]] += reach * np.cos(angle)
        points[k * ROUND : (k + 1) * ROUND, plane[1]] += reach * np.sin(angle)
    step = np.arange(ROUND)
    after = (step + 1) % ROUND
    faces = np.stack([step, after, after + ROUND, step + ROUND], axis=1)
    return view.solid(name, points, faces, colour, into)


def marks(name: str, points: np.ndarray, size: float, colour: Any, into: Any) -> Any:
    """A small eight-sided mark at each of some places, all in one object."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tips = size * np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [0, 0, 1.0], [0, 0, -1.0]])
    sides = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    corners = (points[:, None, :] + tips[None, :, :]).reshape(-1, 3)
    faces = (sides[None, :, :] + 6 * np.arange(len(points))[:, None, None]).reshape(-1, 3)
    return view.solid(name, corners, faces, colour, into)


def dot(name: str, at: np.ndarray, radius: float, colour: Any, into: Any) -> Any:
    return view.ball(name, view.blender(np.asarray(at, dtype=np.float64).reshape(1, 3))[0].tolist(), radius, colour, into)


def origin(name: str, across: float, up: float, into: Any) -> None:
    """An empty thing where a view's nought stands, so that whoever checks the scene can find the view's frame in it."""
    thing = bpy.data.objects.new(name, None)
    thing.location = view.blender(np.array([[across, up, 0.0]]))[0].tolist()
    into.objects.link(thing)


def counted_faces(faces: np.ndarray, corners: np.ndarray, count: int) -> np.ndarray:
    """Which faces of a surface have every corner among those counted."""
    held = np.zeros(count, dtype=bool)
    held[np.asarray(corners, dtype=np.int64)] = True
    out: np.ndarray = held[faces].all(axis=1)
    return out


def credits(left: float, foot: float, into: Any, size: float) -> None:
    for k, credit in enumerate((ANIMALS, f"{LEG_CREDIT} · {TAIL_CREDIT}", OWN)):
        view.words(credit, left, foot - 1.5 * size * k, size, into, SOFT)


def reach(points: np.ndarray, way: str) -> tuple[np.ndarray, np.ndarray]:
    there = seen(points, way)
    return there.min(axis=0), there.max(axis=0)


def stage_model(table: Mapping[str, Any], kept: Mapping[str, Any], shapes: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """The leg model's two sockets, each from its own side. The box of the picture is handed back."""
    into = view.group("Model")
    boxes = {side: reach(np.vstack([shapes[f"{name}.points"] for name in MODEL[side]]), OWN_WAY[side]) for side in SIDES}
    gap = 0.12
    at = {"right": (-float(boxes["right"][0][0]), -float(boxes["right"][0][1]))}
    wide = float(boxes["right"][1][0] - boxes["right"][0][0])
    at["left"] = (wide + gap - float(boxes["left"][0][0]), -float(boxes["left"][0][1]))
    right = wide + gap + float(boxes["left"][1][0] - boxes["left"][0][0])
    top = max(float(boxes[side][1][1] - boxes[side][0][1]) for side in SIDES)
    unit = right / 62
    for side in SIDES:
        way, (across, up) = OWN_WAY[side], at[side]
        origin(f"Model.{side}.Origin", across, up, into)
        for name, part in zip(MODEL[side], PARTS, strict=True):
            view.solid(f"Model.{side}.Bone.{part}", seen(shapes[f"{name}.points"], way, across, up), np.asarray(shapes[f"{name}.faces"]), PALE if part == "ilium" else BONE, into)
        wall, counted, owner = kept[f"model.{side}.wall"], np.asarray(kept[f"model.{side}.counted"], dtype=bool), kept[f"model.{side}.owner"]
        for k, part in enumerate(PARTS):
            mine = wall[counted & (owner == k)]
            if len(mine):
                marks(f"Model.{side}.Counted.{part}", seen(mine, way, across, up, PUSHED), 0.0035, SIDE_COLOUR[side] if part == "ilium" else PART_COLOUR[part], into)
        if (~counted).any():
            marks(f"Model.{side}.Left out", seen(wall[~counted], way, across, up, PUSHED), 0.0025, SOFT, into)
        centre, radius = kept[f"model.{side}.centre"], float(kept[f"model.{side}.radius"])
        ring(f"Model.{side}.Ring", seen(centre, way, across, up, RING_AT)[0], radius, 0.004, SIDE_COLOUR[side], into)
        dot(f"Model.{side}.File", seen(kept[f"model.{side}.file"], way, across, up, DOT_AT), 0.011, INK, into)
        dot(f"Model.{side}.Sphere", seen(centre, way, across, up, DOT_AT + 0.05), 0.007, SIDE_COLOUR[side], into)
        told = table["model"][side]
        low, high = boxes[side]
        x = across + float(low[0])
        view.words(f"{side} socket, from the {side}", x, up + float(high[1]) + 3.4 * unit, 1.1 * unit, into)
        view.words(f"sphere of radius {told['radius_m']:.3f} m · the file's centre {told['from_file_cm']['length']:.1f} cm from its centre", x, up + float(high[1]) + 1.9 * unit, 0.85 * unit, into, SOFT)
        counts = told["counted_of"]
        view.words(f"counted: {counts['ilium']} points of the ilium, {counts['ischium']} of the ischium, {counts['pubis']} of the pubis", x, up + float(high[1]) + 0.6 * unit, 0.85 * unit, into, SOFT)
    view.words("The published leg model's hip joint centres in their own sockets", 0.0, top + 13.4 * unit, 1.75 * unit, into)
    view.words("Pale and bone colour: the ilium, pubis and ischium of each side of the leg model. Small marks: what the joint file's hip joint", 0.0, top + 11.2 * unit, unit, into, SOFT)
    view.words("centre sees first in each direction, blue or red on the ilium, orange on the ischium, grey where the point was left out as", 0.0, top + 9.8 * unit, unit, into, SOFT)
    view.words("too far from the sphere. The circle is the sphere fitted to the marks counted, its centre the small coloured dot. The dark", 0.0, top + 8.4 * unit, unit, into, SOFT)
    view.words("dot is the hip joint centre the joint file gives.", 0.0, top + 7.0 * unit, unit, into, SOFT)
    credits(0.0, -2.0 * unit, into, 0.75 * unit)
    return (-unit, right + unit, -6.4 * unit, top + 16.6 * unit)


def stage_scan(table: Mapping[str, Any], kept: Mapping[str, Any], shapes: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """The scanned hip from the right, from the left and from the front. The box of the picture is handed back."""
    into = view.group("Scan")
    corners, faces = np.asarray(shapes[f"{HIP}.points"], dtype=np.float64), np.asarray(shapes[f"{HIP}.faces"])
    boxes = {way: reach(corners, way) for way in SEEN}
    gap = 0.16
    tall = {way: float(boxes[way][1][1] - boxes[way][0][1]) for way in SEEN}
    at = {"side": (-float(boxes["side"][0][0]), -float(boxes["side"][0][1]))}
    at["left"] = (-float(boxes["left"][0][0]), at["side"][1] - tall["left"] - gap)
    at["front"] = (-float(boxes["front"][0][0]), at["left"][1] - tall["front"] - gap)
    right = float(boxes["side"][1][0] - boxes["side"][0][0])
    top = tall["side"]
    foot = at["front"][1] + float(boxes["front"][0][1])
    unit = right / 62
    said = {"side": "from the right side · front to the right", "left": "from the left side · front to the left", "front": "from the front · the animal's right on the left"}
    # A circle can reach past the bone it is drawn on, and the picture is made wide and tall enough to hold every one.
    edges = [seen(kept[f"scan.{side}.centre"], way, *at[way])[0, :2] - float(kept[f"scan.{side}.radius"]) for way in SEEN for side in SHOWS[way]]
    left, foot = min(0.0, *(float(edge[0]) for edge in edges)), min(foot, *(float(edge[1]) for edge in edges))
    for way, (across, up) in at.items():
        origin(f"Scan.{way}.Origin", across, up, into)
        view.solid(f"Scan.{way}.Hip", seen(corners, way, across, up), faces, PALE, into)
        view.words(said[way], left, up + float(boxes[way][1][1]) + 0.5 * unit, 0.85 * unit, into, SOFT)
        for side in SHOWS[way]:
            mine = counted_faces(faces, kept[f"scan.{side}.corners"], len(corners))
            view.solid(f"Scan.{way}.Wall.{side}", seen(corners, way, across, up, PUSHED), faces[mine], SIDE_COLOUR[side], into)
            centre, radius = kept[f"scan.{side}.centre"], float(kept[f"scan.{side}.radius"])
            ring(f"Scan.{way}.Ring.{side}", seen(centre, way, across, up, RING_AT)[0], radius, 0.005, SIDE_COLOUR[side], into)
            marks(f"Scan.{way}.Tried.{side}", seen(kept[f"scan.{side}.tried"], way, across, up, TRIED_AT), 0.005, SOFT, into)
            dot(f"Scan.{way}.Carried.{side}", seen(kept[f"scan.{side}.file"], way, across, up, DOT_AT), 0.013, INK, into)
            dot(f"Scan.{way}.Roof.{side}", seen(centre, way, across, up, DOT_AT + 0.05), 0.009, SIDE_COLOUR[side], into)
        if "left" in SHOWS[way]:
            ring(f"Scan.{way}.Image", seen(kept["scan.image"], way, across, up, DOT_AT + 0.1)[0], 0.02, 0.005, INK, into)
    both, scan = table["both"], table["scan"]
    apart = both["apart_m"]
    # Beside the view from the front: what the two sides say together.
    x = at["front"][0] + float(boxes["front"][1][0]) + 2.5 * unit
    z = at["front"][1] + float(boxes["front"][1][1]) - 1.5 * unit
    lines = [
        (f"right: the roof's centre lies {scan['right']['from_carried_file_cm']['length']:.1f} cm from the carried centre", BLUE),
        (f"left: the roof's centre lies {scan['left']['from_carried_file_cm']['length']:.1f} cm from the carried centre", RED),
        (f"the roofs' centres are {apart['scan_roofs']:.2f} m apart,", INK),
        (f"{apart['scan_roofs_tried'][0]:.2f} to {apart['scan_roofs_tried'][1]:.2f} m over what was tried", INK),
        (f"the carried centres are {apart['carried_file']:.2f} m apart,", INK),
        (f"the model's own {apart['model_file']:.2f} m", INK),
        ("open ring: where the scan's right side, mirrored and", SOFT),
        ("laid on its left, puts the right carried centre", SOFT),
    ]
    for k, (line, colour) in enumerate(lines):
        view.words(line, x, z - 1.7 * unit * k, 0.95 * unit, into, colour)
    view.words("Where the scanned hip's own sockets put the hip joints", left, top + 11.6 * unit, 1.75 * unit, into)
    view.words("Pale: the scanned hip, its vertebrae and both ilia in one surface, with no pubis or ischium. Blue and red: the part of each", left, top + 9.4 * unit, unit, into, SOFT)
    view.words("socket's roof that a sphere was fitted to, drawn in front of the bone. Circle: that sphere. Coloured dot: its centre. Dark", left, top + 8.0 * unit, unit, into, SOFT)
    view.words("dot: the leg model's hip joint centre as Bones V10 carried it there. Small grey marks: the centre found with each other", left, top + 6.6 * unit, unit, into, SOFT)
    view.words("share of points, each other distance, the part shifted 3 cm each of six ways, and each wedge of the roof left out.", left, top + 5.2 * unit, unit, into, SOFT)
    credits(left, foot - 2.2 * unit, into, 0.75 * unit)
    return (left - unit, right + unit, foot - 6.6 * unit, top + 14.8 * unit)


def stage_film(table: Mapping[str, Any], kept: Mapping[str, Any], shapes: Mapping[str, Any]) -> tuple[float, np.ndarray]:
    """The scanned hip with its roofs and centres, hung on a pivot to be turned. How wide the film looks and the pivot's place are handed back."""
    into = view.group("Film")
    corners, faces = np.asarray(shapes[f"{HIP}.points"], dtype=np.float64), np.asarray(shapes[f"{HIP}.faces"])
    middle = (corners.min(axis=0) + corners.max(axis=0)) / 2
    pivot = bpy.data.objects.new("Film.Pivot", None)
    pivot.location = view.blender(middle[None])[0].tolist()
    into.objects.link(pivot)
    before = set(into.objects)
    roofs = np.zeros(len(faces), dtype=bool)
    for side in SIDES:
        mine = counted_faces(faces, kept[f"scan.{side}.corners"], len(corners))
        roofs |= mine
        view.solid(f"Film.Wall.{side}", corners - middle, faces[mine], SIDE_COLOUR[side], into)
        centre, radius = np.asarray(kept[f"scan.{side}.centre"], dtype=np.float64) - middle, float(kept[f"scan.{side}.radius"])
        for k, plane in enumerate(((0, 1), (1, 2), (0, 2))):
            ring(f"Film.Ring.{side}.{k}", centre, radius, 0.004, SIDE_COLOUR[side], into, plane)
        dot(f"Film.Carried.{side}", np.asarray(kept[f"scan.{side}.file"], dtype=np.float64) - middle, 0.016, INK, into)
        dot(f"Film.Roof.{side}", centre, 0.012, SIDE_COLOUR[side], into)
    view.solid("Film.Hip", corners - middle, faces[~roofs], PALE, into)
    for thing in set(into.objects) - before:
        thing.parent = pivot
    return float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0))) / 0.92, middle


def stage(table: Mapping[str, Any], kept: Mapping[str, Any], shapes: Mapping[str, Any]) -> dict[str, Any]:
    """Everything that is drawn, staged in an empty scene. The pictures' boxes and the film's width are handed back."""
    emptied()
    boxes = {"model": stage_model(table, kept, shapes), "socket": stage_scan(table, kept, shapes)}
    across, middle = stage_film(table, kept, shapes)
    return {"boxes": boxes, "film": {"across": across, "middle": middle.tolist()}}


# What follows checks the saved scene, and uses none of the functions above that place a mark.


def placed(way: str, at: Any) -> tuple[float, float]:
    """Where a place of the bone's frame falls in a view, across and up, before the view is moved: written out way by way."""
    x, y, z = (float(one) for one in np.asarray(at, dtype=np.float64).reshape(3))
    return {"side": (x, y), "left": (-x, y), "front": (-z, y)}[way]


def found(name: str) -> Any:
    thing = bpy.data.objects.get(name)
    if thing is None:
        raise KeyError(name)
    return thing


def stands(thing: Any) -> tuple[float, float]:
    """Where a thing stands in the picture, across and up: for a mesh the middle of its corners, for anything else its own place."""
    if thing.type == "MESH" and thing.name.split(".")[2] in ("Ring", "Image"):
        corners = np.array([list(thing.matrix_world @ corner.co) for corner in thing.data.vertices])
        return float(corners[:, 0].mean()), float(corners[:, 2].mean())
    return float(thing.matrix_world.translation[0]), float(thing.matrix_world.translation[2])


def wide(thing: Any) -> float:
    """How wide a circle is: how far its corners lie from their middle, at the mean."""
    corners = np.array([list(thing.matrix_world @ corner.co) for corner in thing.data.vertices])[:, [0, 2]]
    return float(np.linalg.norm(corners - corners.mean(axis=0), axis=1).mean())


def same_colour(thing: Any, colour: Any) -> bool:
    return bool(np.allclose(list(thing.color), list(colour), atol=1e-6))


def held_up(table: Mapping[str, Any], kept: Mapping[str, Any], shapes: Mapping[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """What in the scene is not as the table has it, and what was looked at."""
    faults: list[str] = []
    looked = {"marks": 0, "roof_faces": {}, "model_points": {}}

    def at(name: str, base: tuple[float, float], way: str, place: Any, what: str) -> None:
        there, wanted = stands(found(name)), placed(way, place)
        looked["marks"] += 1
        if math.hypot(there[0] - base[0] - wanted[0], there[1] - base[1] - wanted[1]) > EXACT:
            faults.append(f"{name}: {what} does not stand where the table has it")

    corners, faces = np.asarray(shapes[f"{HIP}.points"], dtype=np.float64), np.asarray(shapes[f"{HIP}.faces"])
    sample = np.linspace(0, len(corners) - 1, 40).astype(int)
    for way, sides in SHOWS.items():
        base = stands(found(f"Scan.{way}.Origin"))
        hip = found(f"Scan.{way}.Hip")
        if len(hip.data.vertices) != len(corners) or len(hip.data.polygons) != len(faces):
            faults.append(f"Scan.{way}.Hip: not the scanned hip, corner for corner")
        else:
            for k in sample:
                there, wanted = hip.matrix_world @ hip.data.vertices[int(k)].co, placed(way, corners[k])
                if math.hypot(there[0] - base[0] - wanted[0], there[2] - base[1] - wanted[1]) > EXACT:
                    faults.append(f"Scan.{way}.Hip: the bone is not in the frame its marks are in")
                    break
        for side in sides:
            told = table["scan"][side]
            at(f"Scan.{way}.Carried.{side}", base, way, told["carried"]["file_centre"], "the carried centre")
            at(f"Scan.{way}.Roof.{side}", base, way, told["roof"]["centre"], "the roof's centre")
            at(f"Scan.{way}.Ring.{side}", base, way, told["roof"]["centre"], "the circle")
            circle, wall = found(f"Scan.{way}.Ring.{side}"), found(f"Scan.{way}.Wall.{side}")
            if abs(wide(circle) - told["roof"]["radius_m"]) > EXACT:
                faults.append(f"Scan.{way}.Ring.{side}: the circle is not as wide as the sphere")
            held = np.zeros(len(corners), dtype=bool)
            held[np.asarray(kept[f"scan.{side}.corners"], dtype=np.int64)] = True
            wanted_faces = int(sum(1 for face in faces if held[face[0]] and held[face[1]] and held[face[2]]))
            looked["roof_faces"][side] = wanted_faces
            if len(wall.data.polygons) != wanted_faces:
                faults.append(f"Scan.{way}.Wall.{side}: {len(wall.data.polygons)} faces are coloured and {wanted_faces} were counted")
            for thing, what in ((wall, "the roof"), (circle, "the circle"), (found(f"Scan.{way}.Roof.{side}"), "the roof's centre")):
                if not same_colour(thing, SIDE_COLOUR[side]):
                    faults.append(f"{thing.name}: {what} does not wear the {side} side's colour")
            if len(found(f"Scan.{way}.Tried.{side}").data.vertices) != 6 * len(told["tried"]):
                faults.append(f"Scan.{way}.Tried.{side}: not one mark for each centre tried")
        if "left" in sides:
            at(f"Scan.{way}.Image", base, way, table["both"]["mirrored"][table["plan"]["mirrored"]["drawn_row"]]["carried_file"]["image"], "the image of the right centre")
    for side in SIDES:
        way, told = OWN_WAY[side], table["model"][side]
        base = stands(found(f"Model.{side}.Origin"))
        at(f"Model.{side}.File", base, way, told["file_centre"], "the file's centre")
        at(f"Model.{side}.Sphere", base, way, told["centre"], "the sphere's centre")
        at(f"Model.{side}.Ring", base, way, told["centre"], "the circle")
        if abs(wide(found(f"Model.{side}.Ring")) - told["radius_m"]) > EXACT:
            faults.append(f"Model.{side}.Ring: the circle is not as wide as the sphere")
        looked["model_points"][side] = {}
        for part in PARTS:
            thing = bpy.data.objects.get(f"Model.{side}.Counted.{part}")
            drawn = 0 if thing is None else len(thing.data.vertices) // 6
            looked["model_points"][side][part] = drawn
            if drawn != told["counted_of"][part]:
                faults.append(f"Model.{side}.Counted.{part}: {drawn} points are marked and {told['counted_of'][part]} were counted")
    for side in SIDES:
        told = table["scan"][side]
        for name, place in ((f"Film.Carried.{side}", told["carried"]["file_centre"]), (f"Film.Roof.{side}", told["roof"]["centre"])):
            there = found(name).matrix_world.translation
            x, y, z = (float(one) for one in place)
            looked["marks"] += 1
            # Before the film turns it, the hip stands in the scan's own frame: forward, to the left, and up.
            if math.dist((there[0], there[1], there[2]), (x, -z, y)) > EXACT:
                faults.append(f"{name}: not where the table has it in the film")
    return faults, looked


# The self-test's made-up bones.


def cap(centre: Any, radius: float, lean: float, rows: int = 10, around: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Part of a sphere above its centre, leaning to one side: its corners and faces."""
    points = [np.array([0.0, radius, 0.0])]
    for row in range(1, rows + 1):
        polar = math.radians(70.0) * row / rows
        points += [radius * np.array([math.sin(polar) * math.cos(2 * math.pi * k / around), math.cos(polar), math.sin(polar) * math.sin(2 * math.pi * k / around)]) for k in range(around)]
    tilt = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(lean), -math.sin(lean)], [0.0, math.sin(lean), math.cos(lean)]])
    faces = [(0, 1 + (k + 1) % around, 1 + k) for k in range(around)]
    for row in range(rows - 1):
        a, b = 1 + row * around, 1 + (row + 1) * around
        for k in range(around):
            faces += [(a + k, a + (k + 1) % around, b + k), (a + (k + 1) % around, b + (k + 1) % around, b + k)]
    return np.array(points) @ tilt.T + np.asarray(centre, dtype=np.float64), np.array(faces)


def made() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """A made-up table, counted points and bones: two caps for a scanned hip and three small caps a side for a model."""
    centres = {"right": np.array([0.62, 0.11, 0.17]), "left": np.array([0.70, 0.13, -0.18])}
    radii = {"right": 0.15, "left": 0.16}
    shapes: dict[str, Any] = {}
    kept: dict[str, Any] = {}
    table: dict[str, Any] = {"model": {}, "scan": {}}
    held, faces, start = [], [], 0
    for side, sign in (("right", 1), ("left", -1)):
        points, sides = cap(centres[side], radii[side], sign * 0.5)
        held.append(points)
        faces.append(sides + start)
        # The middle rows of the cap are the part counted.
        kept[f"scan.{side}.corners"] = start + np.arange(1, 1 + 6 * 24)
        start += len(points)
        tried = centres[side] + 0.01 * np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [-1.0, -1.0, 0]])
        carried = centres[side] + np.array([-0.015, 0.004, 0.01 * sign])
        kept.update({f"scan.{side}.centre": centres[side], f"scan.{side}.radius": np.array(radii[side]), f"scan.{side}.file": carried, f"scan.{side}.tried": tried})
        table["scan"][side] = {
            "carried": {"file_centre": carried.tolist()},
            "roof": {"centre": centres[side].tolist(), "radius_m": radii[side]},
            "from_carried_file_cm": {"length": 100 * float(np.linalg.norm(carried - centres[side]))},
            "tried": [{"centre": one.tolist()} for one in tried],
        }
        own = np.array([-0.77, 3.22, 0.02 if sign > 0 else -0.18])
        wall, owner = [], []
        for k, name in enumerate(MODEL[side]):
            bone, bone_faces = cap(own + np.array([0.05 * (k - 1), 0.0, 0.0]), 0.12 + 0.01 * k, sign * 0.4, rows=4, around=10)
            shapes[f"{name}.points"], shapes[f"{name}.faces"] = bone, bone_faces
            if k != 1:
                wall.append(bone[: 12 + 4 * k])
                owner += [k] * (12 + 4 * k)
        every = np.vstack(wall)
        counted = np.ones(len(every), dtype=bool)
        counted[::5] = False
        file = own + np.array([0.01, -0.005, 0.0])
        kept.update({f"model.{side}.wall": every, f"model.{side}.counted": counted, f"model.{side}.owner": np.array(owner), f"model.{side}.centre": own, f"model.{side}.radius": np.array(0.13), f"model.{side}.file": file})
        table["model"][side] = {
            "file_centre": file.tolist(),
            "centre": own.tolist(),
            "radius_m": 0.13,
            "from_file_cm": {"length": 100 * float(np.linalg.norm(file - own))},
            "counted_of": {part: int((counted & (np.array(owner) == k)).sum()) for k, part in enumerate(PARTS)},
        }
    shapes[f"{HIP}.points"], shapes[f"{HIP}.faces"] = np.vstack(held), np.vstack(faces)
    image = centres["left"] + np.array([-0.03, 0.01, 0.005])
    kept["scan.image"] = image
    apart = float(np.linalg.norm(centres["right"] - centres["left"]))
    table["both"] = {"apart_m": {"scan_roofs": apart, "scan_roofs_tried": [apart - 0.03, apart + 0.04], "carried_file": apart + 0.02, "model_file": 0.2}, "mirrored": [{"carried_file": {"image": image.tolist()}}]}
    table["plan"] = {"mirrored": {"drawn_row": 0}}
    return table, kept, shapes


def self_test() -> None:
    """Stage made-up bones, see the saved scene held up, and see each of eleven spoiled scenes noticed."""
    table, kept, shapes = made()

    def moved(name: str, by: tuple[float, float, float]) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(name)
            thing.location = [thing.location[k] + by[k] for k in range(3)]

        return spoil

    def widened(name: str) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(name)
            middle = np.mean([list(corner.co) for corner in thing.data.vertices], axis=0)
            for corner in thing.data.vertices:
                corner.co = (middle + 1.1 * (np.array(corner.co) - middle)).tolist()

        return spoil

    def swapped() -> None:
        found("Scan.front.Wall.right").color, found("Scan.front.Wall.left").color = RED, BLUE

    def fewer(name: str) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(name)
            corners = [list(corner.co) for corner in thing.data.vertices]
            sides = [list(face.vertices) for face in thing.data.polygons][1:]
            mesh = bpy.data.meshes.new("Fewer")
            mesh.from_pydata(corners, [], sides)
            thing.data = mesh

        return spoil

    def unmarked(name: str) -> Callable[[], None]:
        def spoil() -> None:
            # Each point is marked with six corners: the first mark is taken away.
            thing = found(name)
            corners = [list(corner.co) for corner in thing.data.vertices][6:]
            sides = [[k - 6 for k in face.vertices] for face in thing.data.polygons if min(face.vertices) >= 6]
            mesh = bpy.data.meshes.new("Unmarked")
            mesh.from_pydata(corners, [], sides)
            thing.data = mesh

        return spoil

    spoiled: dict[str, tuple[Callable[[], None] | None, str | None]] = {
        "as staged": (None, None),
        "a roof's centre moved": (moved("Scan.front.Roof.right", (0.02, 0.0, 0.0)), "Scan.front.Roof.right"),
        "a circle made wider": (widened("Scan.side.Ring.right"), "Scan.side.Ring.right: the circle is not as wide"),
        "two roofs in each other's colour": (swapped, "colour"),
        "a counted face missing": (fewer("Scan.left.Wall.left"), "faces are coloured"),
        "a bone moved under its marks": (moved("Scan.left.Hip", (0.0, 0.0, 0.01)), "not in the frame"),
        "a face gone from the bone": (fewer("Scan.front.Hip"), "Scan.front.Hip: not the scanned hip"),
        "a model's centre moved": (moved("Model.left.File", (0.0, 0.0, -0.015)), "Model.left.File"),
        "a model's circle made wider": (widened("Model.right.Ring"), "Model.right.Ring: the circle is not as wide"),
        "a counted point of the model not marked": (unmarked("Model.right.Counted.ilium"), "points are marked"),
        "a centre tried not marked": (unmarked("Scan.side.Tried.right"), "not one mark for each centre tried"),
        "a centre moved in the film": (moved("Film.Carried.right", (0.0, 0.02, 0.0)), "in the film"),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "made.blend")
        stage(table, kept, shapes)
        bpy.ops.wm.save_as_mainfile(filepath=path)
        for said, (spoil, wanted) in spoiled.items():
            bpy.ops.wm.open_mainfile(filepath=path)
            if spoil is not None:
                spoil()
                bpy.context.view_layer.update()
            faults, looked = held_up(table, kept, shapes)
            if wanted is None and faults:
                raise SystemExit(f"bones socket view self-test: the scene {said} is not held up: {faults[0]}")
            if wanted is None:
                # A centre, its circle and the carried centre for each side a view shows, the right centre's image where the left side shows,
                # three marks on each view of the model and two for each side in the film.
                marks = sum(3 * len(sides) + ("left" in sides) for sides in SHOWS.values()) + 3 * len(SIDES) + 2 * len(SIDES)
                if looked["marks"] != marks:
                    raise SystemExit(f"bones socket view self-test: {looked['marks']} marks were looked at in the scene {said}, which holds {marks}")
                for side in SIDES:
                    coloured = len(found(f"Scan.front.Wall.{side}").data.polygons)
                    if looked["roof_faces"][side] != coloured or looked["model_points"][side] != table["model"][side]["counted_of"]:
                        raise SystemExit(f"bones socket view self-test: what is told of the {side} side is not what the scene {said} holds")
            if wanted is not None and not any(wanted in fault for fault in faults):
                raise SystemExit(f"bones socket view self-test: {said}, and it was not noticed")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoiled) - 1, "blender": bpy.app.version_string}))


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    table = json.loads((args.tables / MAIN).read_text(encoding="utf-8"))
    with np.load(args.kept, allow_pickle=False) as found_, np.load(args.shapes, allow_pickle=False) as bones:
        kept = {name: np.asarray(found_[name]) for name in found_.files if name.startswith(("scan.", "model."))}
        wanted = [f"{HIP}.points", f"{HIP}.faces"] + [f"{name}.{what}" for names in MODEL.values() for name in names for what in ("points", "faces")]
        shapes = {name: np.asarray(bones[name]).astype(np.int64) if name.endswith(".faces") else np.asarray(bones[name]) for name in dict.fromkeys(wanted)}
    staged = stage(table, kept, shapes)
    args.scene.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.scene))
    bpy.ops.wm.open_mainfile(filepath=str(args.scene))
    faults, looked = held_up(table, kept, shapes)
    if faults:
        raise SystemExit("bones socket view: the saved scene is not as the table has it: " + "; ".join(faults[:5]))
    args.out.mkdir(parents=True, exist_ok=True)
    pictures = {}
    for name, group in (("model", "Model"), ("socket", "Scan")):
        view.only(bpy.data.collections[group])
        pictures[name] = args.out / f"{name}.png"
        framed(name.title(), pictures[name], tuple(staged["boxes"][name]), 1400, args.publish / f"{name}.webp" if args.publish else None)
    told = {
        "about": "what tools/bones_socket_view.py found when it opened its saved scene again and set every mark against the table",
        "version": table["version"],
        "blender": bpy.app.version_string,
        "faults": len(faults),
        **looked,
    }
    if args.publish:
        (args.publish / DRAWN).write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
    if not args.film:
        print(json.dumps({"pictures": {name: str(path) for name, path in pictures.items()}, **told}))
        return

    # The film: the scanned hip turned once around.
    scene = bpy.context.scene
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    each = round(args.seconds * FPS)
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    shot, pivot = bpy.data.collections["Film"], found("Film.Pivot")
    across, middle = float(staged["film"]["across"]), np.asarray(staged["film"]["middle"])
    half = across / 2
    data = bpy.data.cameras.new("Film")
    data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", across, 0.1, 200.0
    camera = bpy.data.objects.new("Film", data)
    camera.location, camera.rotation_euler = (float(middle[0]), -60.0, float(middle[1]) + 0.05 * across), (math.radians(90), 0, 0)
    shot.objects.link(camera)
    apart = table["both"]["apart_m"]
    view.caption("Where the scanned hip's own sockets put the hip joints", camera, -half * 0.93, half * 0.88, across * 0.03, shot)
    view.caption(f"the roofs' centres are {apart['scan_roofs']:.2f} m apart · the carried centres {apart['carried_file']:.2f} m · the model's own {apart['model_file']:.2f} m", camera, -half * 0.93, half * 0.80, across * 0.0215, shot, BLUE)
    view.caption("the hip turns once around and nothing else moves · blue and red: the part of each roof a sphere was fitted to", camera, -half * 0.93, half * 0.725, across * 0.0195, shot, SOFT)
    view.caption("three circles: that sphere · coloured dot: its centre · dark dot: the leg model's hip joint centre as carried here", camera, -half * 0.93, half * 0.66, across * 0.0195, shot, SOFT)
    for k, credit in enumerate((ANIMALS, f"{LEG_CREDIT} · {TAIL_CREDIT}", OWN)):
        view.caption(credit, camera, -half * 0.93, -half * (0.84 + 0.045 * k), across * 0.0118, shot, SOFT)
    view.only(shot)
    scene.camera = camera
    for step in range(each):
        pivot.rotation_euler = (0.0, 0.0, 2 * math.pi * step / each)
        scene.render.filepath = str(frames / f"{step + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    film = args.out / "socket.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%04d.png"), "-frames:v", str(each),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(film)],
        check=True,
    )
    print(json.dumps({"pictures": {name: str(path) for name, path in pictures.items()}, "film": str(film), "frames": each, **told}))


if __name__ == "__main__":
    main()
