"""Draw the scanned alligator's thigh played from a recorded stride, under the thigh of Alligator V7: two pictures and, with --film, the stride.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_thigh_view.py -- --publish docs/bones/v38 --film

It reads what `tools/bones_thigh.py` wrote, and nothing is worked out here.
Each recorded moment is keyed as a frame, the tail and the muscles as shape
keys. The scene is saved, opened again and everything held against the arrays.
It fails if a muscle or the thigh goes through a bone, or a muscle through the
other, at any recorded moment.

The second picture is which way the knee folds and how long the short muscle
is through the time the foot is down.

`--self-test` stages made-up boxes, spoils the saved scene and the chart and
looks whether it is noticed, with no scan. The film needs ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_sway_view import mesh_of, ribbon
from bones_view import BONE, INK, SOFT
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v38" / "thigh.json"
OUT = ROOT / "build" / "bones" / "v38"
STRIDE = OUT / "stride.npz"
OLD, RECORDED = "v7", "recorded"
WAYS = {OLD: (paint("#257de0"), "Alligator V7: a mean of published angles"), RECORDED: (paint("#e8662a"), "One stride as it was recorded")}
MUSCLES = {"brevis": paint("#8e3b46"), "longus": paint("#c99aa1")}
# How the animal's ahead, its left and up are laid on the page, whose own axes are across, into it and up.
LAID = {"side": np.eye(3), "behind": np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])}
SEEN = {"side": "from its right side", "behind": "from behind"}
# The page: how large a millimetre is, and where the right hip is in each picture.
SIZE = 0.04
AT = {(OLD, "side"): (0.0, 8.35), (OLD, "behind"): (5.3, 8.35), (RECORDED, "side"): (0.0, 2.2), (RECORDED, "behind"): (5.3, 2.2)}
PARTS = {"side": ("trunk", "tail", *MUSCLES, "thigh", "pointer"), "behind": ("trunk", "thigh", "pointer")}
# The pointer at the knee: how long and how thick, in millimetres.
LONG, THICK = 34.0, 2.2
LEFT = -6.0
BOX = (-6.25, 8.45, -2.95, 12.85)
FILM, SHEETS = (1080, 1160), (1440, 1548)
# So many moments to the second, and so many times over. Twenty would be as fast as the animal went.
PACE = (10, 3)
DRAWN = 51
EXACT = 5e-4
GRID, PALER = paint("#c9cbcf"), paint("#b9b5ab")
CREDIT = "Bones: Macaulay and others 2023, CC BY 4.0 · Stride: Iijima, Blob and Hutchinson 2025, figshare 28485011, CC BY 4.0 by its DOI record"
OWN = "The stride was fitted to markers on the skin, not seen by X-ray · muscles and tail are this project's estimates · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--stride", type=Path, default=STRIDE, help="the stride tools/bones_thigh.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The stride.


def things() -> Iterator[tuple[str, str, str, str]]:
    """Everything on the page: its name, whose pose it takes, how it is seen and which part it is."""
    for way in WAYS:
        for seen, parts in PARTS.items():
            for part in parts:
                yield f"{way}.{seen}.{part}", way, seen, part


def pointer(held: Mapping[str, Any]) -> tuple[Any, Any]:
    """A rod from the knee the way it folds, as the scan has it."""
    way = held["folds"] / np.linalg.norm(held["folds"])
    one = np.cross(way, held["knee"] - held["head"])
    one /= np.linalg.norm(one)
    two = np.cross(way, one)
    ring = [THICK * (math.cos(a) * one + math.sin(a) * two) for a in np.arange(8) * math.pi / 4]
    points = np.array([held["knee"] + by * way + at for by in (0.0, LONG) for at in ring])
    sides = [[n, (n + 1) % 8, 8 + (n + 1) % 8, 8 + n] for n in range(8)]
    return points, [*sides, list(range(7, -1, -1)), list(range(8, 16))]


def shape(held: Mapping[str, Any], way: str, part: str) -> tuple[Any, Any]:
    """A part's corners, at every moment if it changes its shape, and its faces."""
    if part == "pointer":
        points, faces = pointer(held)
        return points[None], faces
    if part == "thigh":
        return held["thigh.points"][None], held["thigh.faces"]
    if part in MUSCLES:
        return held[f"{way}.{part}"], held[f"{part}.faces"]
    return held[f"{part}.points"], held[f"{part}.faces"]


def colour_of(way: str, part: str) -> Any:
    return WAYS[way][0] if part in ("thigh", "pointer") else MUSCLES.get(part, BONE)


def onto(way: str, seen: str, held: Mapping[str, Any], part: str, k: int) -> Any:
    """The matrix from the scan to the page at one moment. The thigh and its pointer turn about the middle of the hip."""
    turn, move = np.eye(3), np.zeros(3)
    if part in ("thigh", "pointer"):
        turn = held[f"{way}.turn"][k]
        move = held["socket"] - turn @ held["head"]
    page = SIZE * LAID[seen]
    out = np.eye(4)
    out[:3, :3] = page @ turn
    out[:3, 3] = page @ (move - held["socket"]) + [AT[way, seen][0], 0.0, AT[way, seen][1]]
    return out


def stage(held: Mapping[str, Any]) -> None:
    """Everything on the page, keyed at every recorded moment."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, group = bpy.context.scene, view.group("Stride")
    count = len(held["share"])
    meshes: dict[tuple[str, str], Any] = {}
    for name, way, seen, part in things():
        whose = way if part in MUSCLES else ""
        if (whose, part) not in meshes:
            frames, faces = shape(held, way, part)
            mesh = mesh_of(f"{whose}.{part}", frames[0], faces)
            if len(frames) > 1:
                holder = bpy.data.objects.new("holder", mesh)
                for k, points in enumerate(frames):
                    holder.shape_key_add(name=f"{k + 1}", from_mix=False).data.foreach_set("co", np.asarray(points, dtype=np.float32).ravel())
                keys = mesh.shape_keys
                keys.use_relative = False
                for k, block in enumerate(keys.key_blocks):
                    block.interpolation = "KEY_LINEAR"
                    keys.eval_time = block.frame
                    keys.keyframe_insert("eval_time", frame=k + 1)
                bpy.data.objects.remove(holder)
            meshes[whose, part] = mesh
        thing = bpy.data.objects.new(name, meshes[whose, part])
        thing.color, thing.rotation_mode = colour_of(way, part), "QUATERNION"
        group.objects.link(thing)
        for k in range(count if part in ("thigh", "pointer") else 1):
            thing.location, thing.rotation_quaternion, thing.scale = Matrix(onto(way, seen, held, part, k).tolist()).decompose()
            for path in ("location", "rotation_quaternion"):
                thing.keyframe_insert(path, frame=k + 1)
    scene.frame_start, scene.frame_end = 1, count
    bpy.context.view_layer.update()


def held_up(held: Mapping[str, Any]) -> tuple[list[str], int]:
    """What in the open scene is not as the arrays have it, over every moment, and how many places were looked at."""
    faults: list[str] = []
    looked = 0
    wanted = list(things())
    if len([one for one in bpy.data.objects if one.type == "MESH"]) != len(wanted):
        faults.append("the scene does not hold as many things as were staged")
    there = {}
    for name, way, seen, part in wanted:
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        frames, faces = shape(held, way, part)
        if len(thing.data.vertices) != frames.shape[1] or len(thing.data.polygons) != len(faces):
            faults.append(f"{name}: not the shape it is named for, corner for corner")
            continue
        if max(abs(float(one) - float(two)) for one, two in zip(thing.color, colour_of(way, part), strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        there[name] = (thing, way, seen, part, frames)
    for k in range(len(held["share"])):
        bpy.context.scene.frame_set(k + 1)
        graph = bpy.context.evaluated_depsgraph_get()
        for name, (thing, way, seen, part, frames) in there.items():
            now = thing.evaluated_get(graph)
            points, page = frames[min(k, len(frames) - 1)], onto(way, seen, held, part, k)
            marks = [(now.matrix_world @ now.data.vertices[n].co, page[:3, :3] @ points[n] + page[:3, 3]) for n in (0, len(points) // 3, len(points) - 1)]
            looked += len(marks)
            if any(math.dist(at, mark) > EXACT for at, mark in marks):
                faults.append(f"{name}: not where the stride puts it at moment {k + 1}")
    return faults, looked


def saved(held: Mapping[str, Any], path: Path) -> int:
    """Stage the stride, save it, open it again with scripts off and hold everything against the arrays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stage(held)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    faults, looked = held_up(held)
    if faults:
        raise SystemExit(f"bones thigh view: {len(faults)} faults in the saved scene, the first: {faults[0]}")
    return looked


def crossings(held: Mapping[str, Any], way: str) -> dict[str, int]:
    """How many pairs of faces go through each other over the whole stride, in the scan's own millimetres."""

    def tree(part: str, k: int) -> Any:
        frames, faces = shape(held, way, part)
        points = np.asarray(frames[min(k, len(frames) - 1)], dtype=float)
        if part == "thigh":
            points = (points - held["head"]) @ held[f"{way}.turn"][k].T + held["socket"]
        return BVHTree.FromPolygons(points.tolist(), np.asarray(faces).tolist(), all_triangles=True)

    out = {"thigh and trunk": 0, "muscle and bone": 0, "muscle and muscle": 0}
    trunk = tree("trunk", 0)
    for k in range(len(held["share"])):
        thigh, tail, one, two = (tree(part, k) for part in ("thigh", "tail", *MUSCLES))
        out["thigh and trunk"] += len(thigh.overlap(trunk))
        out["muscle and bone"] += sum(len(muscle.overlap(bone)) for muscle in (one, two) for bone in (trunk, thigh, tail))
        out["muscle and muscle"] += len(one.overlap(two))
    return out


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse a stride whose thighs are not as far apart, or whose short muscle is not as long, when the foot comes down and when it goes up, as the table drawn beside it says."""
    air = int(held["air"])
    if (air, len(held["share"]) - air) != (table["stride"]["moments"]["air"], table["stride"]["moments"]["ground"]):
        raise SystemExit("bones thigh view: the stride does not have the table's moments")
    for k, n in ((air, 0), (-1, -1)):
        apart = math.degrees(math.acos(min(1.0, (float(np.sum(held[f"{OLD}.turn"][k] * held[f"{RECORDED}.turn"][k])) - 1.0) / 2.0)))
        if abs(apart - table["turned"]["through"][n]) > 0.1:
            raise SystemExit("bones thigh view: the thighs are not as far apart as the table says")
        for way in WAYS:
            if abs(float(held[f"{way}.brevis.length"][k]) - table["muscle"]["brevis"]["through"][way][n]) > 0.1:
                raise SystemExit(f"bones thigh view: the short muscle of {way} is not as long as the table says")


def told_now(held: Mapping[str, Any], way: str, k: int) -> list[str]:
    """What is written beside a thigh at one moment."""
    long = float(held[f"{way}.brevis.length"][k])
    return [f"knee folds {float(held[f'{way}.fold'][k]):.0f}° back of straight down", f"short muscle {abs(long):.0f}% {'longer' if long >= 0 else 'shorter'} than in the scan"]


def clocked(held: Mapping[str, Any], k: int) -> str:
    air = int(held["air"])
    return "Foot in the air. V7 has no swing and plays its step backward." if k < air else f"Foot on the ground, {100 * float(held['share'][k]):.0f}% of the way through"


def lettered(into: Any) -> None:
    """The words that stay through the film."""
    view.words("The recorded thigh turns over. V7's did not", LEFT, 12.2, 0.52, into)
    view.words("The same scanned bones. The rod at the knee points the way the knee folds.", LEFT, 11.8, 0.29, into, SOFT)
    for way, (colour, said) in WAYS.items():
        for seen, words in SEEN.items():
            x, z = AT[way, seen]
            view.words(words, LEFT if seen == "side" else x - 2.6, z + 1.95, 0.26, into, SOFT)
        view.words(said, LEFT, AT[way, "side"][1] + 2.35, 0.38, into, colour)
    view.words("Dark red: the short muscle from thigh to tail. Pale: the long one.", LEFT, -1.75, 0.27, into)
    view.words("The film runs half as fast as life. The last tenth of a second of the swing was not recorded.", LEFT, -2.1, 0.27, into)
    view.words(CREDIT, LEFT, -2.45, 0.17, into, SOFT)
    view.words(OWN, LEFT, -2.7, 0.17, into, SOFT)


def live(held: Mapping[str, Any], k: int, into: Any) -> None:
    """The words of one moment."""
    for way in WAYS:
        x, z = LEFT, AT[way, "side"][1]
        for n, said in enumerate(told_now(held, way, k)):
            view.words(said, x, z - 2.75 - 0.36 * n, 0.29, into)
    view.words(clocked(held, k), LEFT, 11.35, 0.29, into)


def filmed(held: Mapping[str, Any], path: Path, shown: tuple[Any, ...]) -> Path:
    """The stride drawn once and played over and over."""
    scene = bpy.context.scene
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    now = view.group("Now")
    scene.display.render_aa = "8"
    width, high = FILM
    scene.camera = view.side_camera("Film", *BOX, width, high)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = width, high
    for k in range(len(held["share"])):
        scene.frame_set(k + 1)
        for thing in list(now.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        live(held, k, now)
        view.only(*shown, now)
        scene.render.filepath = str(folder / f"{k + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    rate, times = PACE
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-stream_loop", str(times - 1), "-framerate", str(rate), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The chart: to the left which way the knee folds, to the right how long the short muscle is, both through the time the foot is down.
WIDE, RISE = 5.6, 5.0
FOLDS, LENGTHS = 0.0, 7.4
MOST = 180.0
SHORT, TALL = -20.0, 50.0
SHEET = (-0.95, 13.6)
# So many pieces of a line between two of its points, or it would thin where it turns.
FINE = 8


def rows(table: Mapping[str, Any]) -> dict[str, tuple[Any, Any, float]]:
    """Every line of the chart: its points on the page, its colour and how thick it is."""

    def line(at: float, values: Any, low: float, high: float) -> Any:
        last = len(values) - 1
        n = np.linspace(0.0, last, FINE * last + 1)
        return np.stack([at + WIDE * n / last, RISE * (np.interp(n, np.arange(last + 1), values) - low) / (high - low)], axis=1)

    out = {f"step.{name}": (line(FOLDS, one["fold"], 0.0, MOST), PALER, 0.035) for name, one in table["steps"].items()}
    for way, (colour, _) in WAYS.items():
        out[f"fold.{way}"] = (line(FOLDS, table["fold"][way], 0.0, MOST), colour, 0.085)
        out[f"length.{way}"] = (line(LENGTHS, table["muscle"]["brevis"]["through"][way], SHORT, TALL), colour, 0.085)
    return out


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left = SHEET[0] + 0.15
    view.words("Late in a step the thigh turns over, and V7's did not", left, RISE + 1.65, 0.4, into)
    keys = ((RECORDED, WAYS[RECORDED][0], "the recorded stride", 0.0), (OLD, WAYS[OLD][0], "Alligator V7", 3.0), ("rest", PALER, f"{len(table['steps'])} other recorded steps of the same animal", 5.1))
    for name, colour, said, x in keys:
        view.ball(f"key.{name}", (left + 0.1 + x, 0.0, RISE + 1.27), 0.1, colour, into)
        view.words(said, left + 0.32 + x, RISE + 1.2, 0.2, into)
    for at, said in ((FOLDS, "which way the knee folds, turned about the thigh"), (LENGTHS, "how much longer the short muscle is than in the scan")):
        view.words(said, at - 0.75, RISE + 0.45, 0.2, into)
        for share, words in ((0.0, "foot down"), (0.5, "halfway"), (1.0, "foot up")):
            view.words(words, at + WIDE * share, -0.36, 0.18, into, QUIET, "CENTER")
    for n, words in enumerate(("down", "45°", "tailward", "135°", "up")):
        z = RISE * n / 4
        view.bar("Rule", FOLDS, FOLDS + WIDE, z - 0.008, z + 0.008, 6.0, GRID if n else INK, into)
        view.words(words, FOLDS - 0.1, z - 0.06, 0.17, into, QUIET, "RIGHT")
    for value in range(int(SHORT), int(TALL) + 1, 10):
        z = RISE * (value - SHORT) / (TALL - SHORT)
        view.bar("Rule", LENGTHS, LENGTHS + WIDE, z - 0.008, z + 0.008, 6.0, GRID if value else INK, into)
        view.words(f"{value:+d}%" if value else "0", LENGTHS - 0.1, z - 0.06, 0.17, into, QUIET, "RIGHT")
    for name, (path, colour, wide) in rows(table).items():
        depth = 4.0 if name.startswith("step") else 0.0
        line = bpy.data.objects.new(f"line.{name}", mesh_of(name, *ribbon(np.stack([path[:, 0], np.full(len(path), depth), path[:, 1]], axis=1), wide)))
        line.color = colour
        into.objects.link(line)
    view.words("The muscle's length is what this project's own muscle does in each pose. No muscle was measured.", left, -0.85, 0.2, into)
    view.words(CREDIT, left, -1.2, 0.13, into, QUIET)
    view.words("Not reviewed by a specialist", left, -1.42, 0.13, into, QUIET)
    return (*SHEET, -1.65, RISE + 2.3)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table."""
    faults = []
    for name, (wanted, colour, _) in rows(table).items():
        line = bpy.data.objects.get(f"line.{name}")
        if line is None:
            faults.append(f"no line.{name}")
            continue
        if max(abs(float(a) - float(b)) for a, b in zip(line.color, colour, strict=True)) > 1e-4:
            faults.append(f"line.{name}: not in its colour")
        got = np.array([tuple(line.matrix_world @ one.co) for one in line.data.vertices])[:, [0, 2]]
        if len(got) != 2 * len(wanted) or float(np.abs(0.5 * (got[: len(wanted)] + got[len(wanted) :]) - wanted).max()) > 1e-4:
            faults.append(f"line.{name}: does not go through its points")
        if wanted[:, 1].min() < 0.0 or wanted[:, 1].max() > RISE:
            faults.append(f"line.{name}: off the chart")
    return faults


def fresh(table: Mapping[str, Any]) -> tuple[Any, tuple[float, float, float, float]]:
    """The chart by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Chart")
    box = charted(table, group)
    bpy.context.view_layer.update()
    return group, box


# The self-test.


def made() -> tuple[dict[str, Any], dict[str, Any]]:
    """Four moments of a made-up stride of boxes, the first in the air, and the table that goes with it."""
    box = np.array([[x, y, z] for x in (0.0, 20.0) for y in (0.0, -30.0) for z in (0.0, 10.0)])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6]])
    held: dict[str, Any] = {
        "air": np.array(1), "share": np.array([1.0, 0.0, 0.5, 1.0]), "socket": np.array([10.0, -20.0, 5.0]), "head": np.array([10.0, -21.0, 5.0]),
        "knee": np.array([10.0, -81.0, 5.0]), "folds": np.array([-1.0, 0.0, 0.0]),
    }  # fmt: skip
    for n, part in enumerate(("thigh", "trunk", "tail", *MUSCLES)):
        points = np.vstack([box * (1.0 + 0.1 * n), np.full((n + 1, 3), float(n))])
        held[f"{part}.faces"] = faces
        bent = np.array([points + [0.0, 3.0 * k, 0.0] for k in range(4)])
        if part in MUSCLES:
            held[f"{OLD}.{part}"], held[f"{RECORDED}.{part}"] = bent, bent + [0.0, 0.0, 5.0]
        else:
            held[f"{part}.points"] = points if part == "thigh" else points[None] if part == "trunk" else bent
    for way, by in ((OLD, 0.1), (RECORDED, 0.5)):
        turns = [[[math.cos(by * k), -math.sin(by * k), 0.0], [math.sin(by * k), math.cos(by * k), 0.0], [0.0, 0.0, 1.0]] for k in range(4)]
        held[f"{way}.turn"], held[f"{way}.fold"], held[f"{way}.brevis.length"] = np.array(turns), 40.0 * np.arange(4), 10.0 * by * np.arange(4)
    fold = {OLD: [10.0, 20.0, 40.0], RECORDED: [20.0, 60.0, 140.0]}
    return held, {
        "stride": {"moments": {"air": 1, "ground": 3}}, "turned": {"through": [math.degrees(0.4), 0.0, math.degrees(1.2)]}, "fold": fold, "steps": {"a": {"fold": [10.0, 90.0, 120.0]}},
        "muscle": {"brevis": {"through": {OLD: [1.0, 2.0, 3.0], RECORDED: [5.0, 10.0, 15.0]}}},
    }  # fmt: skip


def tested() -> dict[str, int]:
    """The made-up stride and its chart, whole and spoiled."""

    def thing(name: str) -> Any:
        # Asked for each time, since what is held of one scene is gone with it.
        return bpy.data.objects[name]

    def nudged(name: str, path: str, part: int, by: float) -> None:
        one = thing(name)
        bpy.context.scene.frame_set(2)
        getattr(one, path)[part] += by
        one.keyframe_insert(path, frame=2)

    def bent(name: str, moment: int) -> None:
        thing(name).data.shape_keys.key_blocks[moment - 1].data[0].co.y += 1.0

    def late(name: str) -> None:
        keys = thing(name).data.shape_keys
        keys.eval_time = keys.key_blocks[0].frame
        keys.keyframe_insert("eval_time", frame=3)

    held, table = made()
    as_told(table, held)
    wrong: dict[str, Callable[[Any], None]] = {
        "moments": lambda one: one["stride"]["moments"].update(air=2),
        "a first turn": lambda one: one["turned"]["through"].__setitem__(0, 24.0),
        "a last turn": lambda one: one["turned"]["through"].__setitem__(2, 67.0),
        "a length": lambda one: one["muscle"]["brevis"]["through"][RECORDED].__setitem__(2, 14.0),
        "V7's length": lambda one: one["muscle"]["brevis"]["through"][OLD].__setitem__(0, 2.0),
    }
    for said, spoil in wrong.items():
        other = json.loads(json.dumps(table))
        spoil(other)
        try:
            as_told(other, held)
        except SystemExit:
            continue
        raise SystemExit(f"bones thigh view self-test: {said} not as told, and it was not noticed")
    if told_now(held, RECORDED, 2) != ["knee folds 80° back of straight down", "short muscle 10% longer than in the scan"] or clocked(held, 2) != "Foot on the ground, 50% of the way through" or "air" not in clocked(held, 0):
        raise SystemExit("bones thigh view self-test: a moment is not told as it is")
    # The made-up boxes all lie over one another. Put apart, nothing crosses, and one of them moved back crosses one other.
    pulled = {name: held[name] + [0.0, 0.0, 100.0 * n] if n else held[name] for n, name in enumerate(("trunk.points", "tail.points", f"{RECORDED}.brevis", f"{RECORDED}.longus"))}
    clear = held | pulled | {"socket": held["socket"] + [0.0, 0.0, 1000.0]}
    clean = {"thigh and trunk": 0, "muscle and bone": 0, "muscle and muscle": 0}
    if crossings(clear, RECORDED) != clean:
        raise SystemExit(f"bones thigh view self-test: things that lie apart were said to cross: {crossings(clear, RECORDED)}")
    onto_other = {
        "thigh and trunk": {"socket": held["socket"]},
        "muscle and bone": {f"{RECORDED}.brevis": pulled["tail.points"] + 1.0},
        "muscle and muscle": {f"{RECORDED}.brevis": pulled[f"{RECORDED}.longus"][:, : held[f"{RECORDED}.brevis"].shape[1]] + 1.0},
    }
    for said, change in onto_other.items():
        if [name for name, count in crossings(clear | change, RECORDED).items() if count] != [said]:
            raise SystemExit(f"bones thigh view self-test: {said} cross, and it was not noticed")
    # Each way six things from the side and three from behind, three corners of each at four moments.
    places = 2 * 9 * 3 * 4
    spoils: dict[str, Callable[[], None]] = {
        "the thigh moved": lambda: nudged("recorded.side.thigh", "location", 0, 0.01),
        "the thigh turned": lambda: nudged("v7.behind.thigh", "rotation_quaternion", 2, 0.05),
        "a pointer turned": lambda: nudged("recorded.side.pointer", "rotation_quaternion", 1, 0.05),
        "the trunk raised": lambda: nudged("v7.side.trunk", "location", 2, 0.01),
        "a muscle bent": lambda: bent("recorded.side.brevis", 3),
        "the tail bent": lambda: bent("v7.side.tail", 4),
        "a muscle late": lambda: late("v7.side.longus"),
        "a thing gone": lambda: bpy.data.objects.remove(thing("v7.behind.pointer"), do_unlink=True),
        "a thigh in the other's colour": lambda: setattr(thing("v7.side.thigh"), "color", WAYS[RECORDED][0]),
        "a muscle in place of another": lambda: setattr(thing("v7.side.brevis"), "data", thing("v7.side.longus").data),
        "one thing more": lambda: bpy.context.scene.collection.objects.link(thing("v7.side.trunk").copy()),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "stride.blend"
        if saved(held, path) != places:
            raise SystemExit("bones thigh view self-test: not every place was looked at")
        for said, spoil in spoils.items():
            bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
            spoil()
            faults = held_up(held)[0]
            wanted = {"a thing gone": "no v7.behind.pointer", "a muscle in place of another": "v7.side.brevis: not the shape it is named for, corner for corner"}.get(said)
            if not faults or (wanted and wanted not in faults):
                raise SystemExit(f"bones thigh view self-test: {said}, and it was not noticed")
    # At the third moment the recorded thigh is turned one radian to the left. Its knee is 60 from the head, which is in the middle of the hip.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    stage(held)
    bpy.context.scene.frame_set(3)
    for seen, across in (("side", 60 * math.sin(1.0)), ("behind", 60 * math.cos(1.0))):
        at = thing(f"recorded.{seen}.thigh").matrix_world @ Matrix.Translation(held["knee"].tolist()).translation
        x, z = AT[RECORDED, seen]
        if math.hypot(at.x - x - SIZE * across, at.z - z) > 1e-4:
            raise SystemExit(f"bones thigh view self-test: the knee is at {at.x:.4f}, {at.z:.4f} on the page")
    fresh(table)
    if misdrawn(table):
        raise SystemExit(f"bones thigh view self-test: the chart is not as its table: {misdrawn(table)[0]}")
    got = {name: 0.5 * (thing(name).data.vertices[2 * FINE].co + thing(name).data.vertices[4 * FINE + 1].co) for name in ("line.fold.recorded", "line.length.recorded")}
    if math.hypot(got["line.fold.recorded"].x - WIDE, got["line.fold.recorded"].z - RISE * 140 / 180) > 1e-4 or math.hypot(got["line.length.recorded"].x - LENGTHS - WIDE, got["line.length.recorded"].z - RISE * 0.5) > 1e-4:
        raise SystemExit("bones thigh view self-test: a line does not end at its place")
    chart: dict[str, Callable[[], None]] = {
        "a line moved": lambda: setattr(thing("line.fold.v7").location, "z", 0.1),
        "a line bent": lambda: setattr(thing("line.length.recorded").data.vertices[1].co, "z", 0.0),
        "another step moved": lambda: setattr(thing("line.step.a").location, "x", 0.1),
        "a line in another colour": lambda: setattr(thing("line.fold.recorded"), "color", WAYS[OLD][0]),
        "a line gone": lambda: bpy.data.objects.remove(thing("line.length.v7"), do_unlink=True),
    }
    for said, spoil in chart.items():
        fresh(table)
        spoil()
        bpy.context.view_layer.update()
        if len(misdrawn(table)) != 1:
            raise SystemExit(f"bones thigh view self-test: {said} on the chart, and it was not noticed: {misdrawn(table)}")
    tall = json.loads(json.dumps(table))
    tall["fold"][RECORDED][2], tall["muscle"]["brevis"]["through"][OLD][0] = 190.0, -30.0
    fresh(tall)
    if misdrawn(tall) != ["line.length.v7: off the chart", "line.fold.recorded: off the chart"]:
        raise SystemExit(f"bones thigh view self-test: lines off the chart, and it was not noticed: {misdrawn(tall)}")
    return {"places_held": places, "wrong_tables_noticed": len(wrong), "spoiled_scenes_noticed": len(spoils), "spoiled_charts_noticed": len(chart) + 1}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.stride, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    as_told(table, held)
    through = crossings(held, RECORDED)
    if any(through.values()):
        raise SystemExit(f"bones thigh view: something goes through something else in the recorded stride: {through}")
    said: dict[str, Any] = {"crossings": through, "places_held": saved(held, args.out / "thigh.blend"), "pictures": []}
    stride, told, now = bpy.data.collections["Stride"], view.group("Words"), view.group("Moment")
    lettered(told)
    bpy.context.scene.frame_set(DRAWN + 1)
    live(held, DRAWN, now)
    view.only(stride, told, now)
    view.draw(views / "stride.png", view.side_camera("First", *BOX, *SHEETS), *SHEETS, args.publish / "stride.webp" if args.publish else None)
    said["pictures"].append(str(views / "stride.png"))
    if args.film:
        said["film"] = str(filmed(held, args.out / "recorded-thigh.mp4", (stride, told)))
    group, box = fresh(table)
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones thigh view: {faults[0]}")
    step.flat(group, box, views / "turned.png", args.publish / "turned.webp" if args.publish else None)
    said["pictures"].append(str(views / "turned.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
