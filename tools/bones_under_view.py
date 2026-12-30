"""Draw a two-legged animal's feet set under its weight: a living bird's, and the Tyrannosaurus's for four places its weight and its press may have been.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_under_view.py -- --publish docs/bones/v30 --film

It reads what `tools/bones_under.py` wrote and works nothing out. The page has
the walk in use and three others on the same feet, from the right, each with a
line dropped from its weight to the ground. Every bone and every weight is
keyed, and the saved scene is opened again and held against the arrays before
anything is drawn. Two charts have where a bird's feet are set and how far the
Tyrannosaurus's knee goes for each published weight.

`--self-test` stages made-up walks and made-up tables, whole and spoiled, with
nothing built.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_view as view
import bpy
import numpy as np
from bones_few_view import ROUND, ring
from bones_recorded_view import NONE, QUIET, flat
from bones_stand_view import paint
from bones_view import BONE, INK, PALE, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v30" / "under.json"
OUT = ROOT / "build" / "bones" / "v30"
POSES, SHAPES = OUT / "under.npz", ROOT / "build" / "bones" / "v24" / "fall.npz"
BLUE, ORANGE = paint("#257de0"), paint("#e8662a")
PALER = paint("#cfd1d5")
OWN, BACK, LIGHT, SUE = "own", "pressed farther back", "MOR 555 lightest", "Sue lightest"
# Where each walk's hip is over the page, its colour and its name.
PANELS = {
    OWN: ((-2.5, 5.3), BLUE, "As it walks now"),
    BACK: ((2.5, 5.3), ORANGE, "Pressing farther back"),
    LIGHT: ((-2.5, 0.0), ORANGE, "Lightest flesh on these bones"),
    SUE: ((2.5, 0.0), ORANGE, "Weight where Sue's lightest has it"),
}
SCALE, BOX = 1.08, (-5.1, 5.1, -1.35, 11.4)
RIGHT, LEFT = ("femur", "tibiotarsus", "meta", "pes"), ("femur_L", "tibiotarsus_L", "meta_L", "pes_L")
HIP, PELVIS = "femur", "pelvis"
# The page's axes, across, into it and up, from ahead, up and to the right.
LAID = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
EXACT = 5e-5
# How much slower than it goes the film is, and how many strides it has.
SLOWER, TIMES = 2, 3
GAITS = {"walk": "Bird, walking", "run": "Bird, running"}
LONG, WIDE, HIGH = 18.0, 8.6, 11.0
CREDITS = f"{view.LEG_CREDIT} · Weights: Hutchinson and others 2011, doi:10.1371/journal.pone.0026037, CC BY"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="what tools/bones_under.py wrote for this tool")
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones, from tools/bones_fall.py")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up walks and tables and spoil them, with nothing built")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def fail(message: str) -> None:
    raise SystemExit(f"bones under view: {message}")


def opened(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as held:
        return {name: held[name] for name in held.files}


def bones_of(shapes: Mapping[str, Any]) -> dict[str, tuple[str, Any]]:
    """Every bone that is drawn, with the segment that carries it and its colour, or none for the colour of its walk."""
    out: dict[str, tuple[str, Any]] = {name: (name, None) for name in RIGHT}
    out |= {name: (name, BONE) for name in LEFT}
    return out | {str(name): (PELVIS, PALE) for name in shapes["hips"]}


def onto(held: Mapping[str, Any], walk: str, k: int) -> np.ndarray:
    """The matrix from a walk's own axes to its panel at one moment, following the hip along the ground."""
    order = [str(name) for name in held["segments"]]
    (x, z), *_ = PANELS[walk]
    hip = np.array(held[f"{walk}.world"][k, order.index(HIP), :3, 3])
    hip[1] = 0.0
    out = np.eye(4)
    out[:3, :3] = SCALE * LAID
    out[:3, 3] = np.array([x, 0.0, z]) - out[:3, :3] @ hip
    return out


def stage(held: Mapping[str, Any], shapes: Mapping[str, Any]) -> None:
    """Every bone and weight of the four walks, keyed at every moment."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    order = [str(name) for name in held["segments"]]
    group = view.group("Walks")
    meshes = {}
    for name in bones_of(shapes):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(shapes[f"shape.{name}.corners"].tolist(), [], shapes[f"shape.{name}.faces"].tolist())
        meshes[name] = mesh
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, len(held[f"{OWN}.world"])
    for walk, (_, colour, _) in PANELS.items():
        things = {}
        for name, (segment, own) in bones_of(shapes).items():
            thing = bpy.data.objects.new(f"{walk}.{name}", meshes[name])
            thing.color, thing.rotation_mode = own or colour, "QUATERNION"
            group.objects.link(thing)
            things[segment, name] = thing
        # Nearer than any bone, so that the leg does not hide it.
        ball = view.ball(f"{walk}.weight", (0, 0, 0), 0.11, INK, group)
        line = view.bar(f"{walk}.line", -0.012, 0.012, -1.0, 0.0, 0.0, INK, group)
        for k in range(len(held[f"{walk}.world"])):
            sheet = onto(held, walk, k)
            for (segment, _), thing in things.items():
                where, turn, scale = Matrix((sheet @ held[f"{walk}.world"][k, order.index(segment)]).tolist()).decompose()
                thing.location, thing.rotation_quaternion, thing.scale = where, turn, scale
                for path in ("location", "rotation_quaternion", "scale"):
                    thing.keyframe_insert(path, frame=k + 1)
            x, _, z = sheet[:3, :3] @ held[f"{walk}.weight"][k] + sheet[:3, 3]
            ball.location = line.location = (x, -6.0, z)
            line.scale = (1.0, 1.0, z - PANELS[walk][0][1])
            ball.keyframe_insert("location", frame=k + 1)
            for path in ("location", "scale"):
                line.keyframe_insert(path, frame=k + 1)
    bpy.context.view_layer.update()


def held_up(held: Mapping[str, Any], shapes: Mapping[str, Any]) -> Iterator[str]:
    """What in the open scene is not as the arrays have it, over every moment."""
    order = [str(name) for name in held["segments"]]
    bones = bones_of(shapes)
    wanted = {f"{walk}.{name}" for walk in PANELS for name in (*bones, "weight", "line")}
    there = {one.name for one in bpy.data.objects if one.type == "MESH"}
    if there != wanted:
        yield f"the scene does not hold what was staged: {min(there ^ wanted)}"
        return
    for walk, (_, colour, _) in PANELS.items():
        for name, (_, own) in bones.items():
            thing = bpy.data.objects[f"{walk}.{name}"]
            corners = shapes[f"shape.{name}.corners"]
            if len(thing.data.vertices) != len(corners) or len(thing.data.polygons) != len(shapes[f"shape.{name}.faces"]):
                yield f"{thing.name}: not the bone it is named for"
                return
            if max(abs(a - b) for a, b in zip(thing.color, own or colour, strict=True)) > 1e-4:
                yield f"{thing.name}: not in its colour"
    for k in range(len(held[f"{OWN}.world"])):
        bpy.context.scene.frame_set(k + 1)
        for walk, ((_, ground), *_) in PANELS.items():
            sheet = onto(held, walk, k)
            for name, (segment, _) in bones.items():
                thing, corners = bpy.data.objects[f"{walk}.{name}"], shapes[f"shape.{name}.corners"]
                world = sheet @ held[f"{walk}.world"][k, order.index(segment)]
                for n in (0, len(corners) // 3, len(corners) - 1):
                    is_at, goes = np.array(thing.matrix_world @ thing.data.vertices[n].co), world[:3, :3] @ corners[n] + world[:3, 3]
                    if np.hypot(is_at[0] - goes[0], is_at[2] - goes[2]) > EXACT:
                        yield f"{thing.name}: not where the pose puts it at moment {k + 1}"
                        break
            goes = sheet[:3, :3] @ held[f"{walk}.weight"][k] + sheet[:3, 3]
            ball, line = (bpy.data.objects[f"{walk}.{what}"] for what in ("weight", "line"))
            if np.hypot(ball.matrix_world.translation.x - goes[0], ball.matrix_world.translation.z - goes[2]) > EXACT:
                yield f"{ball.name}: not where the weight is at moment {k + 1}"
            ends = [(line.matrix_world @ corner.co) for corner in line.data.vertices]
            if max(abs(np.mean([one.x for one in ends]) - goes[0]), abs(min(one.z for one in ends) - ground), abs(max(one.z for one in ends) - goes[2])) > EXACT:
                yield f"{line.name}: does not hang from the weight to the ground at moment {k + 1}"


def halfway(held: Mapping[str, Any]) -> int:
    """The moment halfway through the longest time the right foot is on the ground."""
    down = np.flatnonzero(held[f"{OWN}.down"][:, 0])
    run = max(np.split(down, np.flatnonzero(np.diff(down) > 1) + 1), key=len)
    return int(run[len(run) // 2])


def lettered(table: Mapping[str, Any], into: Any) -> None:
    walks, presses = table["tyrannosaurus"]["walks"], table["tyrannosaurus"]["presses"]
    view.words("Where was a Tyrannosaurus's weight?", -4.9, 10.93, 0.36, into)
    view.words("The same feet, four times. The black line hangs from the weight. The right leg is coloured, the left is not.", -4.9, 10.63, 0.165, into, QUIET)
    for walk, ((x, z), colour, says) in PANELS.items():
        one = walks[walk]
        view.words(says, x - 2.4, z + 4.75, 0.23, into, colour)
        view.words(f"weight {one['weight']:.2f} m ahead of the hip" + (f", hips {100 * one['lower']:.0f} cm lower" if one["lower"] else ""), x - 2.4, z + 4.47, 0.16, into, QUIET)
        if walk in (OWN, BACK):
            pressed = presses["press"] - one["back"]
            view.words(f"foot presses {100 * pressed / presses['toes']:.0f}% of the way along its toes", x - 2.4, z + 4.25, 0.16, into, QUIET)
        else:
            view.words(f"standing knee {100 * one['knee_m']:.0f} cm from where it is now", x - 2.4, z + 4.25, 0.16, into, QUIET)
        view.bar("Ground", x - 2.4, x + 2.4, z - 0.02, z, 30.0, SOFT, into)
    view.words("Nobody knows which is right. All four keep their balance.", -4.9, -0.75, 0.18, into)
    view.words(CREDITS, -4.9, -1.0, 0.108, into, QUIET)
    view.words("Not reviewed by a specialist", -4.9, -1.17, 0.108, into, QUIET)


def birds(table: Mapping[str, Any]) -> dict[str, tuple[float, float, Any, bool]]:
    """Each dot of the birds' chart: where it is, its colour and whether it is hollow."""
    out = {}
    for n, gait in enumerate(GAITS):
        one, z = table["bird"][gait]["set"], -0.95 * n
        out |= {f"{gait}.leg{k}": (LONG * at, z, NONE, True) for k, at in enumerate(one["legs"])}
        out |= {f"{gait}.lent": (LONG * one["lent"], z, ORANGE, True), f"{gait}.recorded": (LONG * one["recorded"], z, BLUE, False), f"{gait}.weighed": (LONG * one["weighed"], z, ORANGE, False)}
    return out


def weights(table: Mapping[str, Any]) -> dict[str, tuple[float, float, Any, bool]]:
    """Each dot of the Tyrannosaurus's chart."""
    out = {}
    for name, one in table["tyrannosaurus"]["walks"].items():
        ours = name in (OWN, BACK)
        hollow = name == BACK or "most" in name
        out[f"rex.{name}"] = (WIDE * one["weight"], HIGH * one.get("knee_m", 0.0), BLUE if ours else ORANGE, hollow)
    return out


def dotted(dots: Mapping[str, tuple[float, float, Any, bool]], into: Any) -> None:
    for n, (name, (x, z, colour, hollow)) in enumerate(dots.items()):
        if hollow:
            ring(name, (x, -0.1 * n, z), colour, into)
        else:
            view.ball(name, (x, -0.1 * n, z), 0.12, colour, into)


def keyed(entries: Mapping[str, tuple[Any, bool]], x: float, z: float, apart: float, into: Any) -> None:
    for n, (says, (colour, hollow)) in enumerate(entries.items()):
        dotted({f"key.{says}": (x, z - apart * n, colour, hollow)}, into)
        view.words(says, x + 0.24, z - apart * n - 0.06, 0.18, into)


def charted_birds(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """Where a living bird sets its feet, and where its weight says it does."""
    view.words("Can the weight tell where a bird sets its feet?", -2.95, 2.62, 0.36, into)
    view.words("How far ahead of the hip the base of the toes is, halfway through the foot's time on the ground, in hip heights.", -2.95, 2.29, 0.17, into, QUIET)
    keyed({"as filmed, the middle of both legs": (BLUE, False), "worked out from the weight of its parts": (ORANGE, False)}, -2.85, 1.84, 0.36, into)
    keyed({"as filmed, each leg": (NONE, True), "as our T. rex sets its own": (ORANGE, True)}, 2.35, 1.84, 0.36, into)
    for k in range(-1, 7):
        share = 0.05 * k
        view.bar("Rule", LONG * share - 0.008, LONG * share + 0.008, -1.4, 0.55, 6.0, INK if not k else PALER, into)
        view.words(f"{share:.2f}" if k else "under the hip", LONG * share, -1.68, 0.17, into, QUIET, "CENTER")
    for n, says in enumerate(GAITS.values()):
        view.words(says, -1.25, -0.95 * n - 0.06, 0.2, into, INK, "RIGHT")
    dotted(birds(table), into)
    knee = {gait: table["bird"][gait]["knee"] for gait in GAITS}
    view.words("The knee is then this far off, in lengths of the thigh, walking and running:", -2.95, -2.2, 0.18, into)
    for n, (says, way) in enumerate((("each leg set as filmed", "own"), ("set by the weight", "weighed"), ("set as our T. rex sets its own", "lent"))):
        view.words(says, -2.95, -2.55 - 0.3 * n, 0.18, into, QUIET)
        view.words(f"{knee['walk'][way]:.2f} and {knee['run'][way]:.2f}", 1.2, -2.55 - 0.3 * n, 0.18, into)
    view.words("Two birds, one stride of each, taken to press halfway along the longest toe. Bishop and others 2021, CC BY 4.0 · Not reviewed by a specialist", -2.95, -3.6, 0.12, into, QUIET)
    return (-3.2, 6.6, -3.85, 3.2)


def charted_weights(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """How far the Tyrannosaurus's knee goes for each place its weight may have been."""
    top = HIGH * 0.45
    view.words("What not knowing the weight does to the knee", -1.0, top + 1.95, 0.36, into)
    view.words("Up: how far the standing knee is from where it is now, in cm. Across: how far ahead of the hip the weight is, in m.", -1.0, top + 1.62, 0.17, into, QUIET)
    keyed({"our T. rex as it walks now": (BLUE, False), "the same, pressing farther back": (BLUE, True)}, -0.9, top + 1.2, 0.36, into)
    keyed({"four adults, lightest and heaviest flesh": (ORANGE, False), "the same four, weight pushed to either end": (ORANGE, True)}, 4.1, top + 1.2, 0.36, into)
    low, high = table["missed"]
    view.bar("Band", -0.3, WIDE * 1.25, HIGH * low, HIGH * high, 9.0, paint("#e4e5e8"), into)
    view.words("how far off the rule itself puts a walking animal's knee", WIDE * 1.24, HIGH * high - 0.24, 0.16, into, QUIET, "RIGHT")
    for k in range(5):
        view.bar("Rule", -0.3, WIDE * 1.25, HIGH * 0.1 * k - 0.007, HIGH * 0.1 * k + 0.007, 6.0, INK if not k else PALER, into)
        view.words(f"{10 * k}", -0.42, HIGH * 0.1 * k - 0.06, 0.18, into, QUIET, "RIGHT")
    for k in range(7):
        view.words(f"{0.2 * k:g}" if k else "at the hip", WIDE * 0.2 * k, -0.88, 0.18, into, QUIET, "CENTER")
    ends = [WIDE * at for at in table["tyrannosaurus"]["likeliest"]]
    view.bar("Likeliest", *ends, -0.29, -0.21, 5.0, ORANGE, into)
    view.words("where its authors find it likeliest", ends[0], -0.54, 0.16, into, QUIET)
    dotted(weights(table), into)
    walks = table["tyrannosaurus"]["walks"]
    for name, says, across, up, how in ((OWN, "now", -0.22, -0.31, "RIGHT"), (SUE, "Sue, lightest", 0.22, -0.3, "LEFT"), ("Sue most ahead", "Sue, as far ahead as it goes", -0.24, -0.06, "RIGHT")):
        x, z, *_ = weights(table)[f"rex.{name}"]
        view.words(says, x + across, z + up, 0.17, into, INK, how)
    reached = sum(not one["lower"] for one in walks.values())
    view.words(f"Every one of them walks. {reached} of {len(walks)} do with the hips as high as now; the others hold them 5 to {100 * max(one['lower'] for one in walks.values()):.0f} cm lower.", -1.0, -1.36, 0.18, into)
    view.words(CREDITS, -1.0, -1.68, 0.115, into, QUIET)
    view.words("Not reviewed by a specialist", -1.0, -1.86, 0.115, into, QUIET)
    return (-1.25, 11.1, -2.11, top + 2.5)


def misdrawn(dots: Mapping[str, tuple[float, float, Any, bool]]) -> Iterator[str]:
    """What of the open chart is not where the table has it, not in its colour, or hollow where it should not be."""
    for name, (x, z, colour, hollow) in dots.items():
        thing = bpy.data.objects.get(name)
        if thing is None:
            yield f"no {name}"
            continue
        at = thing.matrix_world.translation
        if abs(at.x - x) > 1e-5 or abs(at.z - z) > 1e-5:
            yield f"{name}: not at its place"
        if max(abs(a - b) for a, b in zip(thing.color, colour, strict=True)) > 1e-4:
            yield f"{name}: not in its colour"
        if (len(thing.data.polygons) == ROUND and min(corner.co.length for corner in thing.data.vertices) > 0.07) != hollow:
            yield f"{name}: hollow, or full, and should not be"


CHARTS: dict[str, tuple[Callable[[Mapping[str, Any]], dict[str, tuple[float, float, Any, bool]]], Callable[[Mapping[str, Any], Any], tuple[float, float, float, float]]]] = {
    "birds": (birds, charted_birds),
    "weights": (weights, charted_weights),
}


def with_told(table: Mapping[str, Any]) -> dict[str, Any]:
    """The table with what the chart sets beside it, from Bones V29: how far off the rule puts a walking bird's knee and an alligator's, told eight numbers, brought to the Tyrannosaurus's thigh, in metres."""
    few = json.loads((ROOT / "docs" / "bones" / "v29" / "few.json").read_text(encoding="utf-8"))
    missed = [few["legs"][f"{kind}.down"]["told"]["knee"] * float(table["tyrannosaurus"]["thigh"]) for kind in ("tinamou.walk", "alligator")]
    return {**table, "missed": missed}


def filmed(held: Mapping[str, Any], out: Path) -> Path:
    """Every moment of one stride, drawn once and shown a few times over."""
    scene = bpy.context.scene
    folder = out / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    size = (1080, 1350)
    camera = view.side_camera("Film", *BOX, *size)
    scene.display.render_aa = "8"
    scene.render.image_settings.file_format = "PNG"
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = size
    order = [str(name) for name in held["segments"]]
    marks = view.group("Marks")
    for k in range(len(held[f"{OWN}.world"])):
        scene.frame_set(k + 1)
        for thing in list(marks.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        for walk, ((x, z), *_) in PANELS.items():
            hip = float(held[f"{walk}.world"][k, order.index(HIP), 0, 3])
            # A mark on the ground every half metre, still while the hip goes over it.
            for n in range(int(np.ceil(2 * (hip - 2.2 / SCALE))), int(np.floor(2 * (hip + 2.2 / SCALE))) + 1):
                view.bar("Mark", x + SCALE * (n / 2 - hip) - 0.012, x + SCALE * (n / 2 - hip) + 0.012, z - 0.14, z, 29.0, SOFT, marks)
        view.only(*(bpy.data.collections[name] for name in ("Walks", "Words", "Marks")))
        scene.render.filepath = str(folder / f"{k + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    rate = 1.0 / float(held["step_s"]) / SLOWER
    path = out / "under-the-weight.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-stream_loop", str(TIMES - 1), "-framerate", f"{rate:.3f}", "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The self-test's made-up walks and table.


def made() -> tuple[dict[str, Any], dict[str, Any]]:
    """Boxes for bones, at four moments of four walks."""
    square = np.array([[x, y, z] for x in (-0.1, 0.1) for y in (-0.6, 0.0) for z in (-0.1, 0.15)])
    sides = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    hips = ("ilium",)
    shapes: dict[str, Any] = {"hips": np.array(hips)}
    for n, name in enumerate((*RIGHT, *LEFT, *hips)):
        shapes[f"shape.{name}.corners"], shapes[f"shape.{name}.faces"] = square * (1 + 0.05 * n), sides
    order = sorted((*RIGHT, *LEFT, PELVIS))
    held: dict[str, Any] = {"segments": np.array(order), "step_s": np.array(0.01)}
    for w, walk in enumerate(PANELS):
        world = np.tile(np.eye(4), (4, len(order), 1, 1))
        for k in range(4):
            for n, name in enumerate(order):
                world[k, n] = np.array(Matrix.Translation((0.3 * k + 0.05 * w, 2.0 - 0.15 * n, 0.2 if name.endswith("_L") else -0.2)) @ Matrix.Rotation(0.2 * k + 0.1 * n, 4, (0.1, 0.2, 1.0)))
        held[f"{walk}.world"] = world
        held[f"{walk}.weight"] = np.array([[0.33 * k + 0.4 + 0.1 * w, 2.2 - 0.02 * k, 0.0] for k in range(4)])
        held[f"{walk}.down"] = np.array([[1, 0], [1, 0], [1, 1], [0, 1]])
    return held, shapes


def made_table() -> dict[str, Any]:
    walks = {OWN: {"weight": 0.4, "lower": 0.0}, BACK: {"weight": 0.42, "lower": 0.05, "knee_m": 0.1}}
    walks |= {f"{who} {which}": {"weight": 0.2 * n + 0.05 * k, "lower": 0.1 * n, "knee_m": 0.1 * n + 0.01 * k} for k, who in enumerate(("MOR 555", "Sue")) for n, which in enumerate(("most behind", "heaviest", "lightest", "most ahead"))}
    bird = {gait: {"set": {"recorded": 0.2 - 0.05 * n, "legs": [0.1, 0.25], "weighed": 0.15 + 0.05 * n, "lent": -0.03}, "knee": {"own": 0.1, "weighed": 0.2, "lent": 0.5}} for n, gait in enumerate(GAITS)}
    return {"bird": bird, "tyrannosaurus": {"walks": walks, "likeliest": [0.38, 0.58]}, "missed": [0.2, 0.35]}


def self_test() -> None:
    """The made-up walks and charts, whole and spoiled."""
    held, shapes = made()

    def at_a_key(name: str, path: str, part: int, by: float) -> Callable[[], None]:
        def spoil() -> None:
            thing = bpy.data.objects[name]
            bpy.context.scene.frame_set(3)
            getattr(thing, path)[part] += by
            thing.keyframe_insert(path, frame=3)

        return spoil

    def coloured(name: str, colour: Any) -> Callable[[], None]:
        def spoil() -> None:
            bpy.data.objects[name].color = colour

        return spoil

    def swapped(name: str, like: str) -> Callable[[], None]:
        def spoil() -> None:
            bpy.data.objects[name].data = bpy.data.objects[like].data

        return spoil

    def gone(name: str) -> Callable[[], None]:
        def spoil() -> None:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

        return spoil

    def closed(name: str) -> Callable[[], None]:
        def spoil() -> None:
            for corner in bpy.data.objects[name].data.vertices[:ROUND]:
                corner.co *= 0.1

        return spoil

    def unfaced() -> None:
        thing = bpy.data.objects[f"{OWN}.meta"]
        mesh = bpy.data.meshes.new("Holed")
        mesh.from_pydata([list(one.co) for one in thing.data.vertices], [], [list(one.vertices) for one in thing.data.polygons][1:])
        thing.data = mesh

    spoils: dict[str, tuple[Callable[[], None], str]] = {
        "a shank moved at one moment": (at_a_key(f"{SUE}.tibiotarsus", "location", 0, 0.01), f"{SUE}.tibiotarsus: not where"),
        "a hip bone turned at one moment": (at_a_key(f"{OWN}.ilium", "rotation_quaternion", 1, 0.05), f"{OWN}.ilium: not where"),
        "a weight raised at one moment": (at_a_key(f"{LIGHT}.weight", "location", 2, 0.01), f"{LIGHT}.weight: not where"),
        "a line off its weight": (at_a_key(f"{BACK}.line", "location", 0, 0.01), f"{BACK}.line: does not hang"),
        "a line short of the ground": (at_a_key(f"{BACK}.line", "scale", 2, -0.05), f"{BACK}.line: does not hang"),
        "a leg in another walk's colour": (coloured(f"{OWN}.femur", ORANGE), f"{OWN}.femur: not in its colour"),
        "a left leg in its walk's colour": (coloured(f"{OWN}.femur_L", BLUE), f"{OWN}.femur_L: not in its colour"),
        "a face gone from a bone": (unfaced, f"{OWN}.meta: not the bone"),
        "a bone gone": (gone(f"{SUE}.pes"), f"what was staged: {SUE}.pes"),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "made.blend")
        stage(held, shapes)
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
        faults = list(held_up(held, shapes))
        if faults:
            fail(f"self-test: the scene as staged is not held up: {faults[0]}")
        # Worked out by hand: at the third moment the second walk's weight is 0.51 ahead of its hip and 2.16 up.
        bpy.context.scene.frame_set(3)
        at = bpy.data.objects[f"{BACK}.weight"].matrix_world.translation
        if abs(at.x - (2.5 + 1.08 * 0.51)) > 1e-5 or abs(at.z - (5.3 + 1.08 * 2.16)) > 1e-5:
            fail(f"self-test: a weight is at {at.x:.3f}, {at.z:.3f}")
        # Ahead is to the page's right, and the animal's right is nearer.
        if not (onto(held, OWN, 0)[0, 0] > 0 and onto(held, OWN, 0)[1, 2] < 0 and np.linalg.det(onto(held, OWN, 0)[:3, :3]) > 0):
            fail("self-test: the page is not laid as it says, or is a mirror")
        if halfway(held) != 1:
            fail("self-test: the moment that is drawn is not halfway through the foot's time down")
        for says, (spoil, wanted) in spoils.items():
            bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
            spoil()
            bpy.context.view_layer.update()
            faults = list(held_up(held, shapes))
            if not any(wanted in fault for fault in faults):
                fail(f"self-test: {says}, and it was not noticed: {faults[:1]}")
    table = made_table()
    # The running bird's foot by its weight, 0.2 hip heights ahead, in the second row; and Sue's lightest, 0.45 m and 0.21 m.
    by_hand = {"birds": ("run.weighed", 3.6, -0.95), "weights": ("rex.Sue lightest", 3.87, 2.31)}
    chart_spoils = {
        "birds": {"a dot moved": at_a_key("walk.recorded", "location", 0, 0.01), "a dot in another's colour": coloured("run.weighed", BLUE), "a hollow dot closed": closed("walk.leg1"), "a dot gone": gone("run.lent")},
        "weights": {"a dot raised": at_a_key("rex.Sue heaviest", "location", 2, 0.01), "a hollow dot filled": swapped("rex.MOR 555 most ahead", "rex.own"), "ours in the others' colour": coloured("rex.own", ORANGE)},
    }
    for name, (dots, drawn) in CHARTS.items():

        def fresh(drawn: Callable[[Mapping[str, Any], Any], tuple[float, float, float, float]] = drawn) -> None:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            view.studio()
            drawn(table, view.group("Chart"))
            bpy.context.view_layer.update()

        fresh()
        faults = list(misdrawn(dots(table)))
        if faults:
            fail(f"self-test: the chart of {name} is not as its table: {faults[0]}")
        one, x, z = by_hand[name]
        at = bpy.data.objects[one].matrix_world.translation
        if abs(at.x - x) > 1e-5 or abs(at.z - z) > 1e-5:
            fail(f"self-test: {one} is at {at.x:.3f}, {at.z:.3f}")
        for says, spoil in chart_spoils[name].items():
            fresh()
            spoil()
            bpy.context.view_layer.update()
            if not list(misdrawn(dots(table))):
                fail(f"self-test: {says}, and it was not noticed")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoils) + sum(len(one) for one in chart_spoils.values()), "blender": bpy.app.version_string}))


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    table = with_told(json.loads(args.table.read_text(encoding="utf-8")))
    held, shapes = opened(args.poses), opened(args.shapes)
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    stage(held, shapes)
    blend = args.out / "under.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend), use_scripts=False)
    faults = list(held_up(held, shapes))
    if faults:
        fail(f"{len(faults)} faults in the saved scene, the first: {faults[0]}")
    lettered(table, view.group("Words"))
    bpy.context.scene.frame_set(1 + halfway(held))
    view.only(*(bpy.data.collections[name] for name in ("Walks", "Words")))
    size = (1440, 1800)
    view.draw(views / "legs.png", view.side_camera("First", *BOX, *size), *size, args.publish / "legs.webp" if args.publish else None)
    said: dict[str, Any] = {"moments": len(held[f"{OWN}.world"]), "pictures": [str(views / "legs.png")]}
    if args.film:
        said["film"] = str(filmed(held, args.out))
    for name, (dots, drawn) in CHARTS.items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        view.studio()
        chart = view.group("Chart")
        # The studio brightens thin things and blurs the edges of wide ones, and a chart is only flat colours.
        bpy.context.scene.display.shading.show_cavity = False
        box = drawn(table, chart)
        bpy.context.view_layer.update()
        faults = list(misdrawn(dots(table)))
        if faults:
            fail(f"the chart of {name} is not as its table: {faults[0]}")
        flat(chart, box, views / f"{name}.png", args.publish / f"{name}.webp" if args.publish else None)
        said["pictures"].append(str(views / f"{name}.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
