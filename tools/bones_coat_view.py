"""Draw a scanned alligator walking in its own skin, with its own bones inside: a rig, two pictures and, with --film, the walk.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_coat_view.py -- --publish docs/bones/v39 --film

It reads what `tools/bones_coat.py` wrote, and nothing is worked out here.
The skin and the skeleton hang on one armature, whose bones lie in the scan
as they lay in the animal and are keyed at each moment of a stride. The scene
is saved, opened again, and every corner of the skin and of the bones that
Blender puts somewhere is held against the arrays.

The second picture is the right wrist carried in three ways, and how thick
each joint stays.

`--self-test` stages a made-up limb, spoils the saved scene and the chart and
looks whether it is noticed, with no scan. The film needs ffmpeg.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones import skin
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_view import BONE, INK, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v39" / "coat.json"
OUT = ROOT / "build" / "bones" / "v39"
COAT = OUT / "coat.npz"
BLEND, DUAL, STRUNG = "blend", "dual", "strung"
WAYS = {BLEND: (paint("#257de0"), "Mixed the plain way"), DUAL: (paint("#8a8578"), "Mixed as dual quaternions"), STRUNG: (paint("#e8662a"), "The plain way, with helpers along the limbs")}
JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
SKIN, CLEAR = paint("#7d8a78"), (*paint("#7d8a78")[:3], 0.28)
# From ahead, up and to the right, as the walk is told, to Blender's axes.
UPRIGHT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def seen_from(round_: float, over: float) -> Any:
    """The turn that shows the animal from so many degrees round towards its head and so many from above, to a camera on its right side."""
    a, b = math.radians(round_), math.radians(over)
    level = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    tip = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(b), -math.sin(b)], [0.0, math.sin(b), math.cos(b)]])
    return tip @ level


# Each time the animal is on the page: how it is turned, how much larger than a hundredth of life in millimetres, where its hip is over, and whether the skin is clear and the bones are drawn.
VIEWS: dict[str, tuple[Any, float, tuple[float, float], bool]] = {
    "near": (seen_from(38.0, 24.0), 1.24, (0.05, 7.55), False),
    "through": (seen_from(0.0, 0.0), 0.86, (0.65, 2.3), True),
}
BOX = (-6.0, 5.2, -0.6, 12.35)
LEFT = -5.75
MILLIMETRES = 0.01
EXACT = 2e-4
DRAWN = 4
FILM, SHEETS = (1080, 1248), (1440, 1664)
PACE = (24, 6)
MARKS = 3
GRID = paint("#d9dbde")


@dataclass(frozen=True)
class Page:
    """How an animal is put on the page: what it is called, each time it is there, the page's edges, where its left margin is, and the colour of its skin, whole and clear.

    The marks on the ground are strips so long to each side of the middle, none of them lower on the page than `floor`, and ticks as far as `ticks`, which is the right margin if nothing is said.
    """

    name: str
    views: Mapping[str, tuple[Any, float, tuple[float, float], bool]]
    box: tuple[float, float, float, float]
    left: float
    skin: Any
    clear: Any
    strips: float = 150.0
    floor: float = -math.inf
    ticks: float | None = None


PAGE = Page("Alligator", VIEWS, BOX, LEFT, SKIN, CLEAR)
CREDIT = "Skin and bones: Macaulay and others 2023, CC BY 4.0 · Walk: Iijima and others 2021 and 2025, figshare 16669747 and 28485011, CC BY 4.0"
OWN = "Made up from the middle of other alligators' steps, not a recording of this one · the colour is chosen · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--coat", type=Path, default=COAT, help="the skin, its shares and its bones, as tools/bones_coat.py wrote them")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage a made-up limb, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The rig.


def square(turn: Any) -> Any:
    out = np.eye(4)
    out[:3, :3] = turn
    return out


def holder(held: Mapping[str, Any], name: str, k: int, page: Page = PAGE) -> Any:
    """The matrix that brings the walk, in Blender's axes and in millimetres, to its place on the page, going along with the body."""
    turn, larger, at, _ = page.views[name]
    size = MILLIMETRES * larger
    out = np.eye(4)
    out[:3, :3] = turn * size
    gone = float(held["stride"]) * k / held["moves"].shape[1]
    # The ground, and not the hip, is where the page says.
    out[:3, 3] = [at[0], 0.0, at[1]] - out[:3, :3] @ [gone, 0.0, -float(held["sole"])]
    return out


def rests(held: Mapping[str, Any]) -> Any:
    """Every bone's place in the scan, along itself from where it begins, as Blender has a bone lie along its own second axis."""
    out = []
    for head, tail in zip(held["heads"] @ UPRIGHT.T, held["tails"] @ UPRIGHT.T, strict=True):
        along = (tail - head) / np.linalg.norm(tail - head)
        across = np.cross(along, [0.0, 0.0, 1.0] if abs(along[2]) < 0.9 else [1.0, 0.0, 0.0])
        across /= np.linalg.norm(across)
        rest = np.eye(4)
        rest[:3, :3], rest[:3, 3] = np.stack([across, along, np.cross(across, along)], axis=1), head
        out.append(rest)
    return np.array(out)


def posed(held: Mapping[str, Any], k: int) -> Any:
    """What carries every bone from the scan to the walk, both in Blender's axes."""
    return square(UPRIGHT) @ held["moves"][:, k] @ square(UPRIGHT).T


def rigged(held: Mapping[str, Any], into: Any, called: str) -> Any:
    """The armature, with every bone where it lay in the scan and keyed to go where the walk has it."""
    names, parents, rest = [str(one) for one in held["names"]], held["parents"], rests(held)
    data = bpy.data.armatures.new(called)
    data.display_type = "STICK"
    rig = bpy.data.objects.new(called, data)
    into.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for n, name in enumerate(names):
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = (0.0, 0.0, 0.0), (0.0, float(np.linalg.norm(held["tails"][n] - held["heads"][n])), 0.0)
        bone.matrix = Matrix(rest[n].tolist())
    for name, parent in zip(names, parents, strict=True):
        if parent >= 0:
            data.edit_bones[name].parent = data.edit_bones[names[parent]]
    bpy.ops.object.mode_set(mode="OBJECT")
    # A bone's own part of a pose is what is left once its parent has carried it.
    alone = [np.linalg.inv(rest[n]) if parent < 0 else np.linalg.inv(rest[n]) @ rest[parent] for n, parent in enumerate(parents)]
    for k in range(held["moves"].shape[1]):
        there = posed(held, k) @ rest
        for n, name in enumerate(names):
            bone = rig.pose.bones[name]
            above = np.eye(4) if parents[n] < 0 else np.linalg.inv(there[parents[n]])
            bone.rotation_mode = "QUATERNION"
            place, turn, _ = Matrix((alone[n] @ above @ there[n]).tolist()).decompose()
            before = bone.rotation_quaternion.copy()
            bone.location, bone.rotation_quaternion = place, turn if k == 0 or before.dot(turn) >= 0 else -turn
            for path in ("location", "rotation_quaternion"):
                bone.keyframe_insert(path, frame=k + 1)
    return rig


def surfaced(name: str, points: Any, faces: Any) -> Any:
    """A mesh in Blender's axes, in the scan's pose."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((points @ UPRIGHT.T).tolist(), [], faces.tolist())
    mesh.polygons.foreach_set("use_smooth", [name.endswith("skin")] * len(faces))
    return mesh


def followed(thing: Any, shares: Any, names: list[str], rig: Any) -> None:
    """Give a surface its shares and let it follow the rig."""
    for n, name in enumerate(names):
        group = thing.vertex_groups.new(name=name)
        for at in np.flatnonzero(shares[:, n]):
            group.add([int(at)], float(shares[at, n]), "REPLACE")
    thing.parent = rig
    follow = thing.modifiers.new("Follow", "ARMATURE")
    follow.object, follow.use_vertex_groups, follow.use_bone_envelopes = rig, True, False


def stage(held: Mapping[str, Any], page: Page = PAGE) -> None:
    """The rig, its skin and its skeleton, once for each time it is on the page."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, into = bpy.context.scene, view.group("Animal")
    names = [str(one) for one in held["names"]]
    count = held["moves"].shape[1]
    whose = np.zeros((len(held["bones.whose"]), len(names)))
    whose[np.arange(len(whose)), held["bones.whose"]] = 1.0
    first = None
    for name, (_, _, _, clear) in page.views.items():
        place = bpy.data.objects.new(f"{name}.place", None)
        place.rotation_mode = "QUATERNION"
        into.objects.link(place)
        if first is None:
            rig = rigged(held, into, page.name)
            coat = bpy.data.objects.new("skin", surfaced("skin", held["points"], held["faces"]))
            solid = bpy.data.objects.new("bones", surfaced("bones", held["bones.points"], held["bones.faces"]))
            for thing, shares in ((coat, held["shares"]), (solid, whose)):
                into.objects.link(thing)
                followed(thing, shares, names, rig)
            first = rig, coat, solid
        else:
            # The same rig, meshes and keys, seen another way.
            rig = first[0].copy()
            coat, solid = first[1].copy(), first[2].copy()
            for thing in (rig, coat, solid):
                into.objects.link(thing)
            for thing in (coat, solid):
                thing.parent, thing.modifiers["Follow"].object = rig, rig
        rig.name, coat.name, solid.name = f"{name}.rig", f"{name}.skin", f"{name}.bones"
        rig.parent, rig.hide_render = place, True
        coat.color, solid.color = page.clear if clear else page.skin, BONE
        solid.hide_render = solid.hide_viewport = not clear
        for k in range(count):
            place.location, place.rotation_quaternion, place.scale = Matrix(holder(held, name, k, page).tolist()).decompose()
            place.keyframe_insert("location", frame=k + 1)
    scene.frame_start, scene.frame_end = 1, count
    bpy.context.view_layer.update()


def told(thing: Any) -> Any:
    """Where Blender has every corner of a surface, on the page."""
    graph = bpy.context.evaluated_depsgraph_get()
    own = thing.evaluated_get(graph)
    mesh = own.to_mesh()
    out = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", out)
    world = np.array(own.matrix_world)
    own.to_mesh_clear()
    return out.reshape(-1, 3).astype(np.float64) @ world[:3, :3].T + world[:3, 3]


def held_up(held: Mapping[str, Any], every: int = 1, page: Page = PAGE) -> tuple[list[str], int]:
    """What in the open scene is not as the arrays have it, at every so many moments, and how many corners were looked at."""
    faults: list[str] = []
    looked = 0
    names = [str(one) for one in held["names"]]
    hung = {name: "" if parent < 0 else names[parent] for name, parent in zip(names, held["parents"], strict=True)}
    wanted = {f"{name}.{kind}" for name in page.views for kind in ("skin", "bones")}
    if {one.name for one in bpy.data.objects if one.type == "MESH"} != wanted:
        return ["the scene does not hold the skins and the skeletons that were staged"], 0
    for name, (_, _, _, clear) in page.views.items():
        rig = bpy.data.objects.get(f"{name}.rig")
        if rig is None or {bone.name: bone.parent.name if bone.parent else "" for bone in rig.data.bones} != hung:
            return [f"{name}: the rig's bones are not the ones told, or hang from others"], looked
        for kind, colour in (("skin", page.clear if clear else page.skin), ("bones", BONE)):
            thing = bpy.data.objects[f"{name}.{kind}"]
            points, faces = (held["points"], held["faces"]) if kind == "skin" else (held["bones.points"], held["bones.faces"])
            if len(thing.data.vertices) != len(points) or len(thing.data.polygons) != len(faces):
                faults.append(f"{name}.{kind}: not the surface it is named for")
            if max(abs(float(one) - float(two)) for one, two in zip(thing.color, colour, strict=True)) > 1e-4:
                faults.append(f"{name}.{kind}: not in its colour")
            if thing.hide_render != (kind == "bones" and not clear):
                faults.append(f"{name}.{kind}: shown or hidden the wrong way")
    if faults:
        return faults, looked
    own = held["bones.whose"]
    for k in range(0, held["moves"].shape[1], every):
        bpy.context.scene.frame_set(k + 1)
        matrices = held["moves"][:, k]
        there = {"skin": skin.skinned(held["points"], held["shares"].astype(np.float64), matrices), "bones": np.einsum("nij,nj->ni", matrices[own][:, :3, :3], held["bones.points"]) + matrices[own][:, :3, 3]}
        for name, (_, _, _, clear) in page.views.items():
            place = holder(held, name, k, page) @ square(UPRIGHT)
            for kind in ("skin", "bones") if clear else ("skin",):
                found, meant = told(bpy.data.objects[f"{name}.{kind}"]), there[kind] @ place[:3, :3].T + place[:3, 3]
                looked += len(meant)
                far = float(np.linalg.norm(found - meant, axis=1).max())
                if far > EXACT:
                    faults.append(f"{name}.{kind}: {far:.4f} from where the walk has it at moment {k + 1}")
    return faults, looked


def saved(held: Mapping[str, Any], path: Path, every: int = 1, page: Page = PAGE) -> int:
    """Stage the walk, save it, open it again with scripts off and hold the skin and the bones against the arrays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stage(held, page)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    faults, looked = held_up(held, every, page)
    if faults:
        raise SystemExit(f"bones coat view: {len(faults)} faults in the saved scene, the first: {faults[0]}")
    return looked


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse a skin that is not the one the table drawn beside it was written with."""
    if len(held["points"]) != table["skin"]["corners"] or len(held["faces"]) != table["skin"]["faces"]:
        raise SystemExit("bones coat view: the skin is not the one the table was written with")
    low, high = table["ground"]["sole"]
    if not low - 0.1 <= float(held["sole"]) <= high + 0.1:
        raise SystemExit("bones coat view: the ground is not where the table has it")


# The page.


def marks(held: Mapping[str, Any], k: int, into: Any, page: Page = PAGE) -> None:
    """Marks still on the ground, a third of a stride apart so that one stride runs into the next: strips across it where it is seen from above, and ticks where it is seen from the side."""
    apart, side = float(held["stride"]) / MARKS, page.strips
    end = page.box[1] - 0.25 if page.ticks is None else page.ticks
    for name, (_, _, (_, low), clear) in page.views.items():
        place = holder(held, name, k, page)
        for n in range(-6, 7):
            corners = np.array([[apart * n + x, y, -float(held["sole"])] for x, y in ((-1.2, -side), (1.2, -side), (1.2, side), (-1.2, side))]) @ place[:3, :3].T + place[:3, 3]
            if clear:
                x = float(corners[:, 0].mean())
                if page.left < x < end:
                    view.bar("Mark", x - 0.012, x + 0.012, low - 0.13, low, 29.0, SOFT, into)
                continue
            if corners[:, 2].min() < page.floor:
                continue
            mesh = bpy.data.meshes.new("Mark")
            mesh.from_pydata((corners + [0.0, 6.0, 0.0]).tolist(), [], [(0, 1, 2, 3)])
            thing = bpy.data.objects.new("Mark", mesh)
            thing.color = GRID
            into.objects.link(thing)


def lettered(table: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    best = table["ways"][STRUNG]
    view.words("An alligator walks in its own scanned skin", LEFT, 11.75, 0.47, into)
    view.words("The skin and the bones are from one scan. The bones carry the skin, and nothing was modelled by hand.", LEFT, 11.4, 0.205, into, SOFT)
    view.words("The same moment with the skin made clear", LEFT, 4.45, 0.26, into)
    z = VIEWS["through"][2][1]
    view.bar("Ground", LEFT, BOX[1] - 0.25, z - 0.02, z, 30.0, SOFT, into)
    view.words(f"The body keeps {100 * best['room'][0]:.0f}% of its volume. At most {100 * best['out'][1]:.1f}% of the points on its bones come out of the skin;", LEFT, 1.35, 0.205, into)
    view.words(f"{100 * table['scan']['out']:.1f}% do in the scan, most of them of the teeth, the tail and the toes. The joints thin to {100 * min(low for low, _ in best['girth'].values()):.0f}% at worst.", LEFT, 1.03, 0.205, into)
    view.words("Supposed: the left legs mirror the right; back and neck are stiff; the tail, bent in the scan, is held straight; no muscle swells.", LEFT, 0.6, 0.205, into)
    view.words(CREDIT, LEFT, 0.05, 0.14, into, SOFT)
    view.words(OWN, LEFT, -0.2, 0.14, into, SOFT)


def filmed(held: Mapping[str, Any], path: Path, shown: tuple[Any, ...]) -> Path:
    """One stride drawn once and played over and over."""
    scene = bpy.context.scene
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    ground = view.group("Marks")
    width, high = FILM
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *BOX, width, high)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = width, high
    for k in range(held["moves"].shape[1]):
        scene.frame_set(k + 1)
        for thing in list(ground.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        marks(held, k, ground)
        view.only(*shown, ground)
        scene.render.filepath = str(folder / f"{k + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    rate, times = PACE
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-stream_loop", str(times - 1), "-framerate", str(rate), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The chart: a row for each joint, and in it a bar for each way from the least to the most of its girth.
WIDE, LEAST, MOST = 8.6, 0.5, 1.2
ROW, THICK = 0.78, 0.15


def across(value: float) -> float:
    return WIDE * (value - LEAST) / (MOST - LEAST)


def bars(table: Mapping[str, Any]) -> dict[str, tuple[float, float, float, Any]]:
    """Every bar of the chart: where it begins and ends, how high it is, and its colour."""
    out = {}
    for n, joint in enumerate(JOINTS):
        for m, (way, (colour, _)) in enumerate(WAYS.items()):
            low, high = table["ways"][way]["girth"][joint]
            # A joint that never changes still has a bar to be seen.
            out[f"bar.{way}.{joint}"] = (across(low) - 0.02, across(high) + 0.02, ROW * (len(JOINTS) - n - 0.5) + 0.2 * (1 - m), colour)
    return out


def charted(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, top = -1.5, ROW * len(JOINTS)
    view.words("A wrist that is wrung needs help", left, top + 4.75, 0.38, into)
    view.words("The hand lies palm up in the scan and is turned flat to walk. The same wrist at the same moment, carried three ways", left, top + 4.42, 0.175, into, QUIET)
    for n, (way, (colour, said)) in enumerate(WAYS.items()):
        x = left + 1.75 + 3.45 * n
        put(f"near.{way}", held[f"near.{way}"], held, (x, top + 2.5), colour, into)
        view.words(said, x - 1.65, top + 1.27, 0.165, into)
        view.bar("Key", x - 1.65, x - 0.95, top + 1.15, top + 1.19, 2.0, colour, into)
    view.words("How thick each joint stays through a stride, beside the scan", left, top + 0.45, 0.22, into)
    for value in (0.6, 0.8, 1.0, 1.2):
        view.bar("Rule", across(value) - 0.008, across(value) + 0.008, 0.0, top + 0.1, 6.0, INK if value == 1.0 else GRID, into)
        view.words(f"{100 * value:.0f}%", across(value), -0.27, 0.17, into, QUIET, "CENTER")
    for n, joint in enumerate(JOINTS):
        view.words(joint, -0.15, ROW * (len(JOINTS) - n - 0.5) - 0.06, 0.2, into, INK, "RIGHT")
    for name, (x0, x1, z, colour) in bars(table).items():
        view.bar(name, x0, x1, z - 0.5 * THICK, z + 0.5 * THICK, 2.0, colour, into)
    view.words("Each bar runs from the thinnest to the thickest of twelve moments: how far the skin that both bones hold is from its own middle.", left, -0.65, 0.16, into, QUIET)
    view.words("Skin and bones: Macaulay and others 2023, CC BY 4.0 · Dual quaternions: Kavan and others 2007, doi:10.1145/1230100.1230107", left, -0.95, 0.115, into, QUIET)
    view.words("No measurement of how a living alligator's skin twists was found or used · not reviewed by a specialist", left, -1.13, 0.115, into, QUIET)
    return (left - 0.2, 9.0, -1.35, top + 5.3)


def put(name: str, points: Any, held: Mapping[str, Any], at: tuple[float, float], colour: Any, into: Any) -> None:
    """The skin round the right wrist, larger, seen from its own side and a little from above."""
    near = held["near.skin"] & (np.linalg.norm(points - held["near.wrist"], axis=1) < REACH)
    faces = held["faces"][near[held["faces"]].all(axis=1)]
    used, new = np.unique(faces, return_inverse=True)
    turn = seen_from(-18.0, 14.0) @ UPRIGHT
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(((points[used] - held["near.wrist"]) @ turn.T * CLOSE + [at[0], 10.0, at[1]]).tolist(), [], new.reshape(faces.shape).tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    thing = bpy.data.objects.new(name, mesh)
    thing.color = colour
    into.objects.link(thing)


# How much of the skin round the wrist is drawn, in millimetres, and how large.
REACH, CLOSE = 48.0, 0.033


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table."""
    faults = []
    for name, (x0, x1, z, colour) in bars(table).items():
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        at = np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]
        if np.abs(at.min(axis=0) - [x0, z - 0.5 * THICK]).max() > 1e-3 or np.abs(at.max(axis=0) - [x1, z + 0.5 * THICK]).max() > 1e-3:
            faults.append(f"{name}: not at its place")
        if max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        if not 0.0 <= x0 <= x1 <= WIDE:
            faults.append(f"{name}: off the chart")
    for way, (colour, _) in WAYS.items():
        thing = bpy.data.objects.get(f"near.{way}")
        if thing is None or max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) > 1e-4:
            faults.append(f"near.{way}: not there, or not in its colour")
    return faults


def fresh(table: Mapping[str, Any], held: Mapping[str, Any]) -> tuple[Any, tuple[float, float, float, float]]:
    """The chart by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Chart")
    box = charted(table, held, group)
    bpy.context.view_layer.update()
    return group, box


# The self-test.


def made() -> dict[str, Any]:
    """A made-up limb of two bones and a trunk in a skin of one long box, at three moments."""
    along = np.linspace(0.0, 90.0, 10)
    ring = np.array([[-8.0, -8.0], [8.0, -8.0], [8.0, 8.0], [-8.0, 8.0]])
    points = np.array([[a, y, z] for a in along for y, z in ring])
    faces = np.array([[4 * n + m, 4 * n + (m + 1) % 4, 4 * n + 4 + (m + 1) % 4, 4 * n + 4 + m] for n in range(9) for m in range(4)])
    shares = np.zeros((len(points), 3))
    for n, a in enumerate(points[:, 0]):
        shares[n] = [max(0.0, 1.0 - a / 45.0), 1.0 - abs(a - 45.0) / 45.0, max(0.0, a / 45.0 - 1.0)]
    bones = np.array([[x + 30.0 * n, y, z] for n in range(3) for x, y, z in ((2.0, -1.0, -1.0), (28.0, 1.0, -1.0), (28.0, -1.0, 1.0))])
    moves = np.tile(np.eye(4), (3, 3, 1, 1))
    for k in range(3):
        for n in range(3):
            # One bone goes past half round, where the numbers of its turn change their signs.
            c, s = math.cos((1.7 if n == 1 else 0.6) * k * (n > 0)), math.sin((1.7 if n == 1 else 0.6) * k * (n > 0))
            moves[n, k, :3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]] if n < 2 else [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
            moves[n, k, :3, 3] = [20.0 * k, 50.0 + n, 3.0 * n]
    held = {
        "points": points, "faces": faces, "shares": shares.astype(np.float32), "names": np.array(["trunk", "right.a", "right.b"]), "parents": np.array([-1, 0, 1]), "moves": moves, "stride": np.array(60.0),
        "sole": np.array(2.0), "heads": np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [60.0, 0.0, 0.0]]), "tails": np.array([[30.0, 0.0, 0.0], [60.0, 0.0, 0.0], [88.0, 3.0, 4.0]]),
        "bones.points": bones, "bones.faces": np.arange(9).reshape(3, 3), "bones.whose": np.repeat(np.arange(3), 3), "near.wrist": np.array([45.0, 0.0, 0.0]), "near.skin": points[:, 0] > 5.0,
    }  # fmt: skip
    return held | {f"near.{way}": points for way in WAYS}


def tested() -> dict[str, int]:
    """The made-up limb and a made-up chart, whole and spoiled."""

    def thing(name: str) -> Any:
        return bpy.data.objects[name]

    def nudged(bone: str, path: str, part: int, by: float) -> None:
        one = thing("near.rig").pose.bones[bone]
        bpy.context.scene.frame_set(2)
        getattr(one, path)[part] += by
        one.keyframe_insert(path, frame=2)

    def moved(name: str, by: float) -> None:
        thing(name).data.vertices[7].co.x += by

    held = made()
    table = {"skin": {"corners": 40, "faces": 36}, "ground": {"sole": [1.9, 2.1]}, "ways": {way: {"girth": {joint: [0.6 + 0.05 * n, 0.9 + 0.02 * m] for n, joint in enumerate(JOINTS)}} for m, way in enumerate(WAYS)}}
    as_told(table, held)
    for wrong in (table | {"skin": {"corners": 41, "faces": 36}}, table | {"skin": {"corners": 40, "faces": 35}}, table | {"ground": {"sole": [2.5, 3.0]}}, table | {"ground": {"sole": [1.0, 1.5]}}):
        try:
            as_told(wrong, held)
        except SystemExit:
            continue
        raise SystemExit("bones coat view self-test: a skin that is not as told, and it was not noticed")
    # At three moments the skin's forty corners twice, and the bones' nine where they are drawn.
    places = 3 * (2 * 40 + 9)
    spoils: dict[str, Callable[[], None]] = {
        "a bone moved": lambda: nudged("right.b", "location", 0, 1.0),
        "a bone turned": lambda: nudged("right.a", "rotation_quaternion", 2, 0.05),
        "the trunk moved": lambda: nudged("trunk", "location", 1, 1.0),
        "a corner of the skin moved": lambda: moved("near.skin", 1.0),
        "a corner of a bone moved": lambda: moved("through.bones", 1.0),
        "a share changed": lambda: thing("near.skin").vertex_groups["right.b"].add([5], 0.5, "REPLACE"),
        "a skin that follows another way": lambda: setattr(thing("through.skin").modifiers["Follow"], "use_deform_preserve_volume", True),
        "a skin that follows nothing": lambda: setattr(thing("near.skin").modifiers["Follow"], "object", None),
        "a view moved": lambda: setattr(thing("through.place"), "scale", (0.012, 0.0112, 0.0112)),
        "a skin gone": lambda: bpy.data.objects.remove(thing("near.skin"), do_unlink=True),
        "a clear skin made solid": lambda: setattr(thing("through.skin"), "color", SKIN),
        "bones shown under a solid skin": lambda: setattr(thing("near.bones"), "hide_render", False),
        "a bone called by another's name": lambda: setattr(thing("near.rig").data.bones["right.a"], "name", "right.c"),
        "one skin more": lambda: bpy.context.scene.collection.objects.link(thing("near.skin").copy()),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "walk.blend"
        if saved(held, path) != places:
            raise SystemExit("bones coat view self-test: not every corner was looked at")
        for said, spoil in spoils.items():
            bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
            spoil()
            bpy.context.view_layer.update()
            if not held_up(held)[0]:
                raise SystemExit(f"bones coat view self-test: {said}, and it was not noticed")
    # The trunk's own corner at 0, -8, -8 is carried whole by the trunk: 40 ahead, 42 up and 8 to the left at the last moment, when the body has gone 40, over ground 2 under the walk's own.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    stage(held)
    bpy.context.scene.frame_set(3)
    at, larger = told(thing("through.skin"))[0], VIEWS["through"][1] * MILLIMETRES
    if math.dist(at, (VIEWS["through"][2][0], 8.0 * larger, VIEWS["through"][2][1] + 44.0 * larger)) > 1e-4:
        raise SystemExit(f"bones coat view self-test: a corner of the skin is at {at} on the page")
    # Between two moments no bone goes the long way round.
    turns = []
    for k in range(3):
        bpy.context.scene.frame_set(k + 1)
        turns.append([bone.rotation_quaternion.copy() for bone in thing("near.rig").pose.bones])
    if min(one.dot(two) for first, second in itertools.pairwise(turns) for one, two in zip(first, second, strict=True)) < 0:
        raise SystemExit("bones coat view self-test: a bone goes the long way round between two moments")
    fresh(table, held)
    if misdrawn(table):
        raise SystemExit(f"bones coat view self-test: the chart is not as its table: {misdrawn(table)[0]}")
    at = [min((thing("bar.blend.shoulder").matrix_world @ one.co)[way] for one in thing("bar.blend.shoulder").data.vertices) for way in (0, 2)]
    # A tenth over the left edge of seven tenths, and the first of six rows with its bar two tenths over the row's middle.
    if math.dist(at, (8.6 / 7.0 - 0.02, 5.5 * 0.78 + 0.2 - 0.075)) > 1e-3:
        raise SystemExit(f"bones coat view self-test: a bar begins at {at} on the chart")
    end = max((thing("bar.blend.shoulder").matrix_world @ one.co).x for one in thing("bar.blend.shoulder").data.vertices)
    if abs(end - (8.6 * 4.0 / 7.0 + 0.02)) > 1e-3:
        raise SystemExit(f"bones coat view self-test: a bar ends at {end} on the chart")
    chart: dict[str, Callable[[], None]] = {
        "a bar moved": lambda: setattr(thing("bar.dual.hip").location, "x", thing("bar.dual.hip").location.x + 0.05),
        "a bar raised": lambda: setattr(thing("bar.dual.hip").location, "z", thing("bar.dual.hip").location.z + 0.05),
        "a bar in another colour": lambda: setattr(thing("bar.strung.knee"), "color", INK),
        "a bar gone": lambda: bpy.data.objects.remove(thing("bar.blend.wrist"), do_unlink=True),
        "a wrist gone": lambda: bpy.data.objects.remove(thing("near.dual"), do_unlink=True),
        "a wrist in another colour": lambda: setattr(thing("near.strung"), "color", WAYS[BLEND][0]),
    }
    for said, spoil in chart.items():
        fresh(table, held)
        spoil()
        bpy.context.view_layer.update()
        if len(misdrawn(table)) != 1:
            raise SystemExit(f"bones coat view self-test: {said} on the chart, and it was not noticed: {misdrawn(table)}")
    thin = json.loads(json.dumps(table))
    thin["ways"][BLEND]["girth"]["wrist"][0] = 0.45
    fresh(thin, held)
    if misdrawn(thin) != ["bar.blend.wrist: off the chart"]:
        raise SystemExit("bones coat view self-test: a bar off the chart, and it was not noticed")
    return {"corners_held": places, "spoiled_scenes_noticed": len(spoils), "spoiled_charts_noticed": len(chart) + 1}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.coat, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    as_told(table, held)
    said: dict[str, Any] = {"corners_held": saved(held, args.out / "walk.blend", 4), "pictures": []}
    animal, letters, ground = bpy.data.collections["Animal"], view.group("Words"), view.group("Print")
    lettered(table, letters)
    bpy.context.scene.frame_set(DRAWN + 1)
    marks(held, DRAWN, ground)
    view.only(animal, letters, ground)
    view.draw(views / "coat.png", view.side_camera("First", *BOX, *SHEETS), *SHEETS, args.publish / "coat.webp" if args.publish else None)
    said["pictures"].append(str(views / "coat.png"))
    if args.film:
        said["film"] = str(filmed(held, args.out / "own-skin.mp4", (animal, letters)))
    group, box = fresh(table, held)
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones coat view: {faults[0]}")
    step.flat(group, box, views / "joints.png", args.publish / "joints.webp" if args.publish else None)
    said["pictures"].append(str(views / "joints.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
