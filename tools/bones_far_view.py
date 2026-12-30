"""Draw an alligator's hind legs enlarged to Deinosuchus and walked at two heights, and how long a step a leg can take: two pictures and, with --film, the walk.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_far_view.py -- --publish docs/bones/v33 --film

It reads what `tools/bones_far.py` wrote, and nothing is worked out here. Each
walk is shown whole from the side, and its hips and legs nearer from the side
and from behind. The hips stay over one place on the page and the ground goes
by. Every bone is keyed at every moment, and the saved scene is opened again
and held against the arrays.

`--self-test` stages made-up boxes, spoils the saved scene and looks at the
chart's marks, with no deposit. The film needs ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_few_view import CREDITS, ring
from bones_recorded_view import LAID, QUIET
from bones_stand_view import paint
from bones_sway_view import mesh_of, ribbon
from bones_view import BONE, INK, PALE, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v33" / "far.json"
OUT = ROOT / "build" / "bones" / "v33"
POSES = OUT / "deinosuchus.npz"
LOW, HIGH, LINE = "low", "high", "line"
# Each walk's near leg, its far leg, and what it is.
WAYS = {LOW: (paint("#257de0"), paint("#a3c8f3"), "Hips as low as the middle alligator's"), HIGH: (paint("#e8662a"), paint("#f5bfa3"), "Hips as high as the largest alligator's")}
SIDES = ("right", "left")
# Where the middle of the hips is over the ground in each picture, and how large a metre is drawn there.
AT = {
    (LOW, "whole"): (3.0, 8.0), (HIGH, "whole"): (3.0, 5.45), (LOW, "side"): (0.0, 2.6), (HIGH, "side"): (5.0, 2.6), (LOW, "behind"): (0.0, 0.0), (HIGH, "behind"): (5.0, 0.0),
}  # fmt: skip
SIZE = {"whole": 1.1, "side": 1.75, "behind": 1.75}
SEEN = {"whole": "side", "side": "side", "behind": "behind"}
BOX = (-2.6, 7.6, -1.45, 11.3)
FRAMES, LOOPS = 30, 4
EXACT = 6e-5
GRID, REACH = paint("#c9cbcf"), paint("#6f7680")


@dataclass(frozen=True)
class Thing:
    """One mesh on the page: whose walk it is of, in which picture, on which side, which of the leg's bodies, and its kind."""

    way: str
    seen: str
    side: str
    body: str
    kind: str

    @property
    def name(self) -> str:
        return f"{self.way}.{self.seen}.{self.side}.{self.kind}.{self.body}"

    @property
    def mesh(self) -> str:
        return f"{self.kind}.{self.body}.{'left' if self.side == 'left' else 'right'}"

    @property
    def colour(self) -> Any:
        if self.kind == "skin":
            return PALE
        return BONE if self.side == "middle" else WAYS[self.way][SIDES.index(self.side)]


def legs_of(held: Mapping[str, Any]) -> list[str]:
    """The bodies of a leg from the thigh down, in the order the arrays have them."""
    return [str(name) for name in held["bodies"]][1:]


def things(held: Mapping[str, Any]) -> list[Thing]:
    """Everything on the page."""
    body = str(held["bodies"][0])
    out = []
    for way, seen in AT:
        out.append(Thing(way, seen, "middle", body, "bone"))
        out += [Thing(way, seen, side, name, "bone") for side in SIDES for name in legs_of(held)]
        if seen == "whole":
            out.append(Thing(way, seen, "middle", body, "skin"))
    return out


def meshed(held: Mapping[str, Any], thing: Thing) -> tuple[Any, Any]:
    """A thing's corners and faces. A left bone is the right one's mirror in its own frame."""
    points, faces = step.merged(held, thing.kind, thing.body)
    return (points * [1.0, 1.0, -1.0], faces[:, ::-1]) if thing.side == "left" else (points, faces)


def onto(way: str, seen: str) -> Any:
    """The matrix from metres ahead, up and to the right of the ground under the hips to the page."""
    out = np.eye(4)
    out[:3, :3] = LAID[SEEN[seen]] * SIZE[seen]
    out[:3, 3] = [AT[way, seen][0], 0.0, AT[way, seen][1]]
    return out


def placed(held: Mapping[str, Any], thing: Thing, k: int) -> Any:
    """Where a thing is on the page at a moment."""
    at = held[f"{thing.way}.body"] if thing.side == "middle" else held[f"{thing.way}.{thing.side}"][k, legs_of(held).index(thing.body)]
    return onto(thing.way, thing.seen) @ at


def stage(held: Mapping[str, Any]) -> None:
    """Both walks, with every bone keyed at every moment."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Animals")
    meshes: dict[str, Any] = {}
    moments = len(held[f"{LOW}.gone"])
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, moments
    for one in things(held):
        if one.mesh not in meshes:
            points, faces = meshed(held, one)
            meshes[one.mesh] = bpy.data.meshes.new(one.mesh)
            meshes[one.mesh].from_pydata(points.tolist(), [], faces.tolist())
        thing = bpy.data.objects.new(one.name, meshes[one.mesh])
        thing.color, thing.rotation_mode = one.colour, "QUATERNION"
        group.objects.link(thing)
        for k in range(moments if one.side != "middle" else 1):
            where, turn, scale = Matrix(placed(held, one, k).tolist()).decompose()
            thing.location, thing.rotation_quaternion, thing.scale = where, turn, scale
            if one.kind == "skin":
                # The rest of the animal goes behind its legs.
                thing.location.y += 20.0
            if one.side != "middle":
                for path in ("location", "rotation_quaternion"):
                    thing.keyframe_insert(path, frame=k + 1)
    bpy.context.view_layer.update()


def faults_of(held: Mapping[str, Any]) -> tuple[list[str], int]:
    """What in the open scene is not as the arrays have it, over every moment, and how many places were looked at."""
    faults: list[str] = []
    looked, wanted = 0, things(held)
    if len([one for one in bpy.data.objects if one.type == "MESH"]) != len(wanted):
        faults.append("the scene does not hold as many bones as were staged")
    corners = {one.mesh: meshed(held, one) for one in {one.mesh: one for one in wanted}.values()}
    there = {one.name: bpy.data.objects.get(one.name) for one in wanted}
    for one in wanted:
        thing = there[one.name]
        if thing is None:
            faults.append(f"no {one.name}")
            continue
        points, faces = corners[one.mesh]
        if len(thing.data.vertices) != len(points) or len(thing.data.polygons) != len(faces):
            faults.append(f"{one.name}: not the bone it is named for, corner for corner")
        if max(abs(float(a) - float(b)) for a, b in zip(thing.color, one.colour, strict=True)) > 1e-4:
            faults.append(f"{one.name}: not in the colour of what it stands for")
    for k in range(len(held[f"{LOW}.gone"])):
        bpy.context.scene.frame_set(k + 1)
        for one in wanted:
            thing, points = there[one.name], corners[one.mesh][0]
            if thing is None or len(thing.data.vertices) != len(points):
                continue
            sheet = placed(held, one, k)
            for n in (0, len(points) // 3, len(points) - 1):
                at, should = np.array(thing.matrix_world @ thing.data.vertices[n].co), sheet[:3, :3] @ points[n] + sheet[:3, 3]
                looked += 1
                # Across the page and up it. How far into it a thing lies is not seen.
                if math.hypot(at[0] - should[0], at[2] - should[2]) > EXACT:
                    faults.append(f"{one.name}: not where the pose puts it at moment {k + 1}")
                    break
    return faults, looked


def saved(held: Mapping[str, Any], path: Path) -> int:
    """Stage the walks, save them, open them again with scripts off and hold every bone against the arrays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stage(held)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    faults, looked = faults_of(held)
    if faults:
        raise SystemExit(f"bones far view: {len(faults)} faults in the saved scene, the first: {faults[0]}")
    return looked


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse walks that are not of the table they are drawn beside."""
    for way in WAYS:
        told, gone = table["deinosuchus"][way], held[f"{way}.gone"]
        stride = float(gone[1] - gone[0]) * len(gone)
        hip = float((held[f"{way}.right"][0, 0, :3, 3])[1])
        if abs(stride - told["stride_m"]) > 1e-3 or abs(hip - told["hip_m"]) > 1e-3:
            raise SystemExit(f"bones far view: the {way} walk is not the table's")


def lettered(table: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    animal = table["deinosuchus"]
    view.words("An alligator's leg at the size of Deinosuchus", -2.35, 10.8, 0.36, into)
    view.words("Nobody has seen one walk. Its walk is guessed from eight living alligators, with steps as long as its leg reaches.", -2.35, 10.48, 0.165, into, SOFT)
    for way, (colour, _, said) in WAYS.items():
        z = AT[way, "whole"][1]
        view.words(said, -2.35, z + 1.75, 0.25, into, colour)
        view.words(f"{100 * animal[way]['hip_m']:.0f} cm up, one step {0.5 * animal[way]['stride_m']:.2f} m", -2.35, z + 1.47, 0.155, into, SOFT)
        for seen, words in (("side", "nearer, from its right side"), ("behind", "from behind")):
            view.words(words, AT[way, seen][0] - 2.35, AT[way, seen][1] + 1.95, 0.15, into, SOFT)
        for seen in SIZE:
            x, z = AT[way, seen]
            wide = (-2.35, 7.35) if seen == "whole" else (x - 2.35, x + 2.35)
            view.bar("Ground", *wide, z - 0.02, z, 30.0, SOFT, into)
    view.words("The marks on the ground are one step apart. How high it stood and how fast it went are not known.", -2.35, -0.62, 0.155, into)
    view.words("These are not a Deinosuchus's bones: the authors enlarged an alligator's. Only the hind legs are posed.", -2.35, -0.88, 0.155, into)
    view.words(f"{CREDITS['alligator']} · not reviewed by a specialist", -2.35, -1.12, 0.09, into, SOFT)


def filmed(held: Mapping[str, Any], path: Path, shown: Sequence[Any]) -> Path:
    """The walk, one stride drawn once and shown several times over, with the ground's marks going by a step apart."""
    scene = bpy.context.scene
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    ground = view.group("Marks")
    scene.display.render_aa = "8"
    width, high = 1080, 1350
    camera = view.side_camera("Film", *BOX, width, high)
    scene.render.image_settings.file_format = "PNG"
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = width, high
    for k in range(len(held[f"{LOW}.gone"])):
        scene.frame_set(k + 1)
        marked(held, k, ground)
        view.only(*shown, ground)
        scene.render.filepath = str(folder / f"{k + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-stream_loop", str(LOOPS - 1), "-framerate", str(FRAMES), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


def marks(held: Mapping[str, Any], way: str, seen: str, k: int) -> list[float]:
    """How far across the page the ground's marks are at a moment: a step apart, and as far back as the hips have gone."""
    x, gone = AT[way, seen][0], held[f"{way}.gone"]
    left, right = (-2.35, 7.35) if seen == "whole" else (x - 2.35, x + 2.35)
    apart = 0.5 * float(gone[1] - gone[0]) * len(gone) * SIZE[seen]
    every = (x + n * apart - float(gone[k]) * SIZE[seen] for n in range(-12, 24))
    return [at for at in every if left < at < right]


def marked(held: Mapping[str, Any], k: int, into: Any) -> None:
    """The ground's marks at a moment, in place of the last one's."""
    for thing in list(into.objects):
        bpy.data.objects.remove(thing, do_unlink=True)
    for (way, seen), (_, z) in AT.items():
        for at in marks(held, way, seen, k) if seen != "behind" else ():
            view.bar("Mark", at - 0.012, at + 0.012, z - 0.14, z, 29.0, SOFT, into)


# The chart: how long a stride a leg can take over how high its hip is.
ACROSS, RISE, FLOOR = 13.0, 3.0, 0.3
SHEET = (-1.35, 9.75)


def spot(hip: float, stride: float) -> tuple[float, float]:
    return ACROSS * (hip - FLOOR), RISE * stride


def spots(table: Mapping[str, Any]) -> dict[str, tuple[float, float, str]]:
    """Every dot of the chart: where it is and what kind."""
    out = {name: (*spot(one["hip"], one["stride"]), "took") for name, one in table["living"].items() if name != "tinamou.run"}
    return out | {way: (*spot(table["deinosuchus"][way]["hip"], table["deinosuchus"][way]["stride"]), way) for way in (LOW, HIGH, LINE)}


def curve(table: Mapping[str, Any]) -> Any:
    """The longest stride at each height, as points on the page."""
    return np.array([spot(float(hip), stride) for hip, stride in table["curve"].items() if stride is not None])


def inked(kind: str) -> Any:
    return {"took": INK, LOW: WAYS[LOW][0], HIGH: WAYS[HIGH][0], LINE: INK}[kind]


def dotted(name: str, x: float, z: float, kind: str, into: Any) -> None:
    """A dot: hollow for a living animal, full for the enlarged leg, and a cross where it does not walk."""
    if kind == "took":
        ring(name, (x, 3.0, z), inked(kind), into)
    elif kind == LINE:
        crossed(name, x, z, into)
    else:
        view.ball(name, (x, 3.0, z), 0.13, inked(kind), into)


def crossed(name: str, x: float, z: float, into: Any) -> None:
    arm, thin = 0.13, 0.03
    corners = [(a * c - b * s, 0.0, a * s + b * c) for c, s in ((math.sqrt(0.5), math.sqrt(0.5)), (math.sqrt(0.5), -math.sqrt(0.5))) for a, b in ((-arm, -thin), (arm, -thin), (arm, thin), (-arm, thin))]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], [(0, 1, 2, 3), (4, 5, 6, 7)])
    thing = bpy.data.objects.new(name, mesh)
    thing.location, thing.color = (x, 3.0, z), inked(LINE)
    into.objects.link(thing)


LABELS = {"Flounder": ("140 kg alligator", 0.22, 0.0), "tinamou.walk": ("tinamou, a bird", 0.22, 0.0)}


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, right, high = 0.0, spot(0.95, 0.0)[0], RISE * 2.5
    view.words("The taller a leg stands, the shorter the step it can take", left - 1.1, high + 1.35, 0.36, into)
    view.words("A whole stride over how high the hip is, both as shares of the leg's own length", left - 1.1, high + 1.02, 0.17, into, QUIET)
    keys = (("took", "a living animal, as it walked", 0.0), (LOW, "Deinosuchus, hips low", 3.15), (HIGH, "hips high", 5.65), (LINE, "at the height its size gives: a shuffle", 7.0))
    for kind, said, x in keys:
        dotted(f"key.{kind}", left - 1.0 + x, high + 0.55, kind, into)
        view.words(said, left - 0.8 + x, high + 0.49, 0.17, into)
    for n in range(6):
        z = RISE * 0.5 * n
        view.bar("Rule", left, right, z - 0.008, z + 0.008, 6.0, GRID, into)
        view.words(f"{0.5 * n:.1f}", left - 0.12, z - 0.06, 0.17, into, QUIET, "RIGHT")
    for n in range(3, 10):
        x = spot(0.1 * n, 0.0)[0]
        view.bar("Tick", x - 0.008, x + 0.008, -0.1, 0.0, 6.0, INK, into)
        view.words(f"{0.1 * n:.1f}", x, -0.33, 0.17, into, QUIET, "CENTER")
    view.words("how high the hip is over the foot. A dead straight leg is 1.", 0.5 * (left + right), -0.65, 0.17, into, QUIET, "CENTER")
    path = curve(table)
    line = bpy.data.objects.new("curve", mesh_of("curve", *ribbon(np.stack([path[:, 0], np.zeros(len(path)), path[:, 1]], axis=1), 0.05)))
    line.location, line.color = (0.0, 5.0, 0.0), REACH
    into.objects.link(line)
    view.words("the longest the enlarged leg reaches", *spot(0.625, 1.78), 0.17, into, REACH)
    for name, (x, z, kind) in spots(table).items():
        dotted(name, x, z, kind, into)
        if name in LABELS:
            said, over, up = LABELS[name]
            view.words(said, x + over, z - 0.06 + up, 0.17, into, QUIET)
    view.words("The line is told the eight alligators' other numbers. Dots above it stepped farther than the rule thinks their leg reaches.", left - 1.1, -1.1, 0.17, into)
    view.words(f"{CREDITS['alligator']} · {CREDITS['tinamou']}", left - 1.1, -1.37, 0.09, into, QUIET)
    view.words("Not reviewed by a specialist", left - 1.1, -1.52, 0.09, into, QUIET)
    return (*SHEET, -1.77, high + 1.9)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table: dots by place, colour and kind, and the line by its points."""
    faults = []
    for name, (x, z, kind) in spots(table).items():
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        at = thing.matrix_world.translation
        if math.hypot(at.x - x, at.z - z) > 1e-4:
            faults.append(f"{name}: not at its place")
        if max(abs(float(a) - float(b)) for a, b in zip(thing.color, inked(kind), strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        # A ring has no corner nearer its middle than its hole, a cross eight corners, and a ball neither.
        nearest, corners = min(math.hypot(one.co.x, one.co.z) for one in thing.data.vertices), len(thing.data.vertices)
        if (kind == LINE) != (corners == 8) or (kind == "took") != (corners != 8 and nearest > 0.05):
            faults.append(f"{name}: not the kind of dot it should be")
        if not SHEET[0] + 0.13 < x < SHEET[1] - 0.13:
            faults.append(f"{name}: off the chart's edge")
    line, wanted = bpy.data.objects.get("curve"), curve(table)
    if line is None:
        return [*faults, "no curve"]
    corners = np.array([tuple(line.matrix_world @ one.co) for one in line.data.vertices])[:, [0, 2]]
    if len(corners) != 2 * len(wanted) or np.abs(0.5 * (corners[: len(wanted)] + corners[len(wanted) :]) - wanted).max() > 1e-4:
        faults.append("the curve does not go through its points")
    return faults


def fresh(table: Mapping[str, Any]) -> tuple[Any, tuple[float, float, float, float]]:
    """The chart by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Chart")
    box = charted(table, group)
    bpy.context.view_layer.update()
    return group, box


# The self-test's made-up legs and table.


def made() -> dict[str, Any]:
    """Boxes on a body and two legs, at four moments of two walks."""
    square = np.array([[x, y, z] for x in (0.0, 0.8) for y in (-0.1, 0.1) for z in (-0.1, 0.15)])
    sides = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    bodies = ("Body", "Thigh", "Shank")
    out: dict[str, Any] = {"bodies": np.array(bodies)}
    for b, body in enumerate(bodies):
        out[f"bone.{body}.a.points"], out[f"bone.{body}.a.faces"] = square * (1 + 0.1 * b), sides[b:]
    out["skin.Body.a.points"], out["skin.Body.a.faces"] = square * 3, sides
    for w, way in enumerate(WAYS):
        body = np.eye(4)
        body[:3, 3] = [0.1, 1.0 + 0.2 * w, 0.0]
        rows = np.zeros((2, 4, 2, 4, 4))
        for s in range(2):
            for k in range(4):
                here = body @ np.array(Matrix.Translation((0.0, 0.0, 0.3 - 0.6 * s)))
                for b in range(2):
                    here = here @ np.array(Matrix.Rotation(0.4 * b + 0.3 * k + 0.5 * s + 0.1 * w, 4, (0.3, 0.2, 1.0)))
                    rows[s, k, b] = here
                    here = here @ np.array(Matrix.Translation((0.5, 0.0, 0.0)))
        out |= {f"{way}.body": body, f"{way}.right": rows[0], f"{way}.left": rows[1], f"{way}.gone": np.arange(4) * 0.25 * (1 + w)}
    return out


def tabled() -> dict[str, Any]:
    """A made-up table for the chart."""
    return {
        "living": {"small": {"hip": 0.4, "stride": 2.0}, "Flounder": {"hip": 0.7, "stride": 2.2}, "tinamou.walk": {"hip": 0.8, "stride": 1.2}, "tinamou.run": {"hip": 0.6, "stride": 2.1}},
        "curve": {"0.30": 2.2, "0.50": 1.9, "0.70": 1.5, "0.90": 0.6, "0.95": None},
        "deinosuchus": {way: {"hip": 0.5 + 0.2 * n, "stride": 1.9 - 0.6 * n, "stride_m": 1.0 + n, "hip_m": 1.0 + 0.2 * n} for n, way in enumerate((LOW, HIGH, LINE))},
    }


def self_test() -> None:
    held, table = made(), tabled()

    def thing(name: str) -> Any:
        # Asked for each time, since what is held of one scene is gone with it.
        return bpy.data.objects[name]

    def nudged(name: str, path: str, part: int, by: float) -> Callable[[], None]:
        def spoil() -> None:
            bpy.context.scene.frame_set(3)
            getattr(thing(name), path)[part] += by
            if thing(name).animation_data:
                thing(name).keyframe_insert(path, frame=3)

        return spoil

    spoiled: dict[str, tuple[Callable[[], None] | None, str | None]] = {
        "as staged": (None, None),
        "a shank moved at one moment": (nudged("high.side.right.bone.Shank", "location", 0, 0.01), "high.side.right.bone.Shank: not where the pose puts it at moment 3"),
        "a far thigh turned at one moment": (nudged("low.behind.left.bone.Thigh", "rotation_quaternion", 1, 0.05), "low.behind.left.bone.Thigh: not where"),
        "the rest of the animal moved": (nudged("low.whole.middle.skin.Body", "location", 2, 0.02), "low.whole.middle.skin.Body: not where"),
        "a far leg not mirrored": (lambda: setattr(thing("low.side.left.bone.Thigh"), "data", thing("low.side.right.bone.Thigh").data), "low.side.left.bone.Thigh: not where"),
        "a leg in the other walk's colour": (lambda: setattr(thing("low.side.right.bone.Thigh"), "color", WAYS[HIGH][0]), "low.side.right.bone.Thigh: not in the colour"),
        "a shank in place of a thigh": (lambda: setattr(thing("high.whole.right.bone.Thigh"), "data", thing("high.whole.right.bone.Shank").data), "high.whole.right.bone.Thigh: not the bone"),
        "one bone too many": (lambda: bpy.context.scene.collection.objects.link(bpy.data.objects.new("stray", thing("low.side.right.bone.Thigh").data)), "as many bones"),
        "a bone gone": (lambda: bpy.data.objects.remove(thing("low.side.right.bone.Shank"), do_unlink=True), "no low.side.right.bone.Shank"),
    }
    # Two walks, each three times five meshes and one skin, three corners at four moments.
    places = 2 * 16 * 3 * 4
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "made.blend")
        stage(held)
        bpy.ops.wm.save_as_mainfile(filepath=path)
        for said, (spoil, wanted) in spoiled.items():
            bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
            if spoil is not None:
                spoil()
                bpy.context.view_layer.update()
            faults, looked = faults_of(held)
            if wanted is None and (faults or looked != places):
                raise SystemExit(f"bones far view self-test: the scene {said} is not held up: {faults[:1]}, {looked} places looked at")
            if wanted is not None and not any(wanted in fault for fault in faults):
                raise SystemExit(f"bones far view self-test: {said}, and it was not noticed: {faults[:2]}")
    # By hand: the hip of the low walk's right leg is 0.1 m ahead, 1 m up and 0.3 m to the right. From the side, 1.75 units to the metre from (0, 2.6). From behind its right is to the right.
    near = Thing(LOW, "side", "right", "Thigh", "bone")
    for one, x, z in ((near, 0.175, 4.35), (Thing(LOW, "behind", "right", "Thigh", "bone"), 0.525, 1.75), (Thing(HIGH, "whole", "left", "Thigh", "bone"), 3.11, 6.77)):
        at = placed(held, one, 0)[:3, 3]
        if math.hypot(at[0] - x, at[2] - z) > 1e-6:
            raise SystemExit(f"bones far view self-test: {one.name} is at {at[0]:.4f}, {at[2]:.4f}")
    # A shank goes with its moment and not with the first one's.
    for k in range(4):
        at, should = placed(held, Thing(HIGH, "side", "left", "Shank", "bone"), k)[:3, 3], held[f"{HIGH}.left"][k, 1, :3, 3]
        if math.hypot(at[0] - 5.0 - 1.75 * should[0], at[2] - 2.6 - 1.75 * should[1]) > 1e-6:
            raise SystemExit(f"bones far view self-test: a shank is at {at[0]:.4f}, {at[2]:.4f} at moment {k + 1}")
    if not (placed(held, near, 0)[1, 3] < placed(held, Thing(LOW, "side", "left", "Thigh", "bone"), 0)[1, 3]):
        raise SystemExit("bones far view self-test: the right leg is not the near one from the right side")
    if near.colour != WAYS[LOW][0] or Thing(HIGH, "side", "left", "Thigh", "bone").colour != WAYS[HIGH][1] or Thing(LOW, "side", "middle", "Body", "bone").colour != BONE:
        raise SystemExit("bones far view self-test: a bone is not in the colour of its walk and side")
    # The low walk's stride is a metre and the high one's two. From the side a metre is 1.75 units, so the low walk's marks are 0.875 apart, one of them under the hips as the foot comes down, and a quarter of a stride on they are 0.4375 farther back.
    for way, k, first, apart, many in ((LOW, 0, -1.75, 0.875, 5), (LOW, 1, -2.1875, 0.875, 6), (HIGH, 0, 5.0 - 1.75, 1.75, 3), (HIGH, 3, 5.0 - 0.875, 1.75, 2)):
        got = marks(held, way, "side", k)
        if len(got) != many or max(abs(at - first - n * apart) for n, at in enumerate(got)) > 1e-9:
            raise SystemExit(f"bones far view self-test: the {way} walk's marks at moment {k + 1} are at {got}")
    as_told(table, held)
    for by, name in ((0.01, "hip_m"), (0.01, "stride_m")):
        other = json.loads(json.dumps(table))
        other["deinosuchus"][HIGH][name] += by
        try:
            as_told(other, held)
        except SystemExit:
            continue
        raise SystemExit(f"bones far view self-test: a walk with another {name}, and it was not noticed")
    fresh(table)
    if misdrawn(table):
        raise SystemExit(f"bones far view self-test: the chart is not as its table: {misdrawn(table)[0]}")
    # A hip of 0.7 is 13 times 0.4 across, a stride of 2.2 three times that up.
    for name, x, z in (("Flounder", 5.2, 6.6), (LOW, 2.6, 5.7), (LINE, 7.8, 2.1)):
        at = thing(name).matrix_world.translation
        if math.hypot(at.x - x, at.z - z) > 1e-4:
            raise SystemExit(f"bones far view self-test: {name} is at {at.x:.4f}, {at.z:.4f} on the chart")
    spoils: dict[str, Callable[[], None]] = {
        "a dot moved": lambda: setattr(thing("small"), "location", thing(HIGH).location),
        "a dot in another's colour": lambda: setattr(thing(LOW), "color", thing(HIGH).color),
        "a hollow dot filled": lambda: setattr(thing("small"), "data", thing(LOW).data),
        "a cross made a dot": lambda: setattr(thing(LINE), "data", thing(LOW).data),
        "a dot gone": lambda: bpy.data.objects.remove(thing("Flounder"), do_unlink=True),
        "the curve moved": lambda: setattr(thing("curve").location, "z", 0.05),
        "the curve gone": lambda: bpy.data.objects.remove(thing("curve"), do_unlink=True),
    }
    for said, spoil in spoils.items():
        fresh(table)
        spoil()
        bpy.context.view_layer.update()
        if len(misdrawn(table)) != 1:
            raise SystemExit(f"bones far view self-test: {said} on the chart, and it was not noticed: {misdrawn(table)}")
    wide = json.loads(json.dumps(table))
    wide["living"]["small"]["hip"] = 1.2
    fresh(wide)
    if [one for one in misdrawn(wide) if "edge" not in one] or not misdrawn(wide):
        raise SystemExit("bones far view self-test: a dot off the chart's edge, and it was not noticed")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoiled) - 1 + 2 + len(spoils) + 1, "blender": bpy.app.version_string}))


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="the walks tools/bones_far.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and look at the chart, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.poses, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    as_told(table, held)
    said: dict[str, Any] = {"places_held": saved(held, args.out / "deinosuchus.blend"), "pictures": []}
    animals, told, ground = bpy.data.collections["Animals"], view.group("Words"), view.group("Marks now")
    lettered(table, told)
    # A quarter of a stride in, when one foot is well down and the other is about to lift.
    k = len(held[f"{LOW}.gone"]) // 4
    bpy.context.scene.frame_set(k + 1)
    marked(held, k, ground)
    view.only(animals, told, ground)
    view.draw(views / "deinosuchus.png", view.side_camera("First", *BOX, 1440, 1800), 1440, 1800, args.publish / "deinosuchus.webp" if args.publish else None)
    said["pictures"].append(str(views / "deinosuchus.png"))
    if args.film:
        said["film"] = str(filmed(held, args.out / "two-heights.mp4", (animals, told)))
    group, box = fresh(table)
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones far view: {faults[0]}")
    step.flat(group, box, views / "reach.png", args.publish / "reach.webp" if args.publish else None)
    said["pictures"].append(str(views / "reach.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
