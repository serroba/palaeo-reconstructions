"""Draw a living alligator's recorded hind leg with the pose rule's leg over it: two pictures and, with --film, the step.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_gator_view.py -- --publish docs/bones/v19 --film

It reads what `tools/bones_gator.py` wrote of the one step recorded with its
swing: the bones, and where each lies at each moment, as recorded and by the
rule leant two ways. Nothing is worked out here. The bones are staged four
times over, from the side and from behind for each way of leaning, each
moment is keyed as a frame, the scene is saved and opened again with scripts
off, and every bone is held against the arrays before anything is drawn.

The page follows the hip, so the ground slides under it. A length on it is
told in the animal's own thighs, and the whole animal at the top is drawn
smaller, with its body stiff, only to say which leg this is.

`--self-test` stages made-up boxes and spoils the saved scene, with no
deposit. The film needs ffmpeg. Only recorded moments are drawn, twenty to
the second, played at half speed.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_view as view
import bpy
import numpy as np
from bones_stand_view import paint
from bones_view import BONE, INK, PALE, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v19" / "gator.json"
POSES = ROOT / "build" / "bones" / "v19" / "poses.npz"
OUT = ROOT / "build" / "bones" / "v19"
CREDIT = "Alligator: Iijima, Blob and Hutchinson 2025, figshare 28485011, CC BY 4.0 by its DOI record"
OWN = "The recorded leg is fitted to markers on the skin, not seen by X-ray · not reviewed by a specialist"
# The two ways of leaning that are drawn, with the colour and the words of each, and a pose picked by no rule.
LEANS = {"upright": (paint("#e8662a"), "The T. rex rule as written"), "hips": (paint("#257de0"), "The same, leg let out at the hip")}
NONE = paint("#8a8578")
# Small words, dark enough to read where nothing shades them.
QUIET = paint("#565a61")
VIEWS = {"side": "from its right side", "behind": "from behind"}
# How the way walked, up and the animal's right are laid on the page, whose own axes are across, into it and up.
LAID = {"side": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]), "behind": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])}
# Where the hip's place on the ground lies in each picture, in thighs, and how much smaller the whole animal is drawn.
AT = {("upright", "side"): (0.0, 4.1), ("hips", "side"): (5.0, 4.1), ("upright", "behind"): (-0.7, 0.0), ("hips", "behind"): (4.3, 0.0)}
WHOLE, WHOLE_AT = 0.5, (2.9, 8.0)
EXACT = 2e-5
SPEED, RATE, TIMES = 0.5, 20, 2


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="what tools/bones_gator.py wrote of the step")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes and spoil the saved scene, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def merged(held: Mapping[str, Any], kind: str, body: str) -> tuple[Any, Any]:
    """Every mesh a body carries, as one."""
    points, faces, count = [], [], 0
    for name in sorted(one for one in held if one.startswith(f"{kind}.{body}.") and one.endswith(".points")):
        points.append(held[name])
        faces.append(held[name.replace(".points", ".faces")] + count)
        count += len(held[name])
    return np.concatenate(points), np.concatenate(faces)


def onto(held: Mapping[str, Any], seen: str, at: tuple[float, float], size: float, k: int) -> Any:
    """The matrix from the deposit's own axes to a place on the page at one moment, following the hip."""
    thigh = float(np.linalg.norm(held["recorded.joints"][0, 1] - held["recorded.joints"][0, 0]))
    hip = np.array(held["recorded.joints"][k, 0])
    hip[1] = 0.0
    turn = LAID[seen] @ held["ground"][k, :3, :3].T * (size / thigh)
    out = np.eye(4)
    out[:3, :3] = turn
    out[:3, 3] = np.array([at[0], 0.0, at[1]]) - turn @ hip
    return out


def staged(held: Mapping[str, Any]) -> list[tuple[str, str, int, str, str, tuple[float, float], float]]:
    """Every thing on the page: its name, whose pose it takes, which body it is, its kind, how it is seen, where and how large."""
    bodies = [str(name) for name in held["bodies"]]
    out = []
    for (lean, seen), at in AT.items():
        for b, body in enumerate(bodies):
            out.append((f"{lean}.{seen}.recorded.{body}", "recorded", b, "bone", seen, at, 1.0))
            # The body is where the rule was told, so there is one of it.
            if b:
                out.append((f"{lean}.{seen}.rule.{body}", lean, b, "bone", seen, at, 1.0))
    out += [(f"whole.recorded.{body}", "recorded", b, "bone", "side", WHOLE_AT, WHOLE) for b, body in enumerate(bodies) if b]
    out.append(("whole.skin", "recorded", 0, "skin", "side", WHOLE_AT, WHOLE))
    return out


def colour_of(name: str) -> Any:
    lean, *rest = name.split(".")
    return PALE if name == "whole.skin" else LEANS[lean][0] if "rule" in rest else BONE


def stage(held: Mapping[str, Any]) -> None:
    """Every bone on the page, keyed at every recorded moment."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    bodies = [str(name) for name in held["bodies"]]
    meshes = {}
    for kind, name in [*(("bone", body) for body in bodies), ("skin", bodies[0])]:
        points, faces = merged(held, kind, name)
        mesh = bpy.data.meshes.new(f"{kind}.{name}")
        mesh.from_pydata(points.tolist(), [], faces.tolist())
        meshes[kind, name] = mesh
    groups = {name: view.group(name) for name in ("Legs", "Whole")}
    scene = bpy.context.scene
    moments = len(held["times"])
    scene.frame_start, scene.frame_end = 1, moments
    for name, whose, b, kind, seen, at, size in staged(held):
        thing = bpy.data.objects.new(name, meshes[kind, bodies[b]])
        thing.color, thing.rotation_mode = colour_of(name), "QUATERNION"
        groups["Whole" if name.startswith("whole") else "Legs"].objects.link(thing)
        for k in range(moments):
            place = Matrix((onto(held, seen, at, size, k) @ held[f"{whose}.world"][k, b]).tolist())
            where, turn, scale = place.decompose()
            # The skin of the whole animal goes behind its leg.
            thing.location, thing.rotation_quaternion, thing.scale = where + (Matrix.Translation((0, 20, 0)).translation if kind == "skin" else Matrix.Translation((0, 0, 0)).translation), turn, scale
            for path in ("location", "rotation_quaternion"):
                thing.keyframe_insert(path, frame=k + 1)
    bpy.context.view_layer.update()


def found(name: str) -> Any:
    thing = bpy.data.objects.get(name)
    if thing is None:
        raise SystemExit(f"bones gator view: the saved scene has no {name}")
    return thing


def held_up(held: Mapping[str, Any]) -> tuple[list[str], int]:
    """What in the open scene is not as the arrays have it, over every moment, and how many places were looked at."""
    faults: list[str] = []
    looked = 0
    bodies = [str(name) for name in held["bodies"]]
    things = staged(held)
    if len([one for one in bpy.data.objects if one.type == "MESH"]) != len(things):
        faults.append("the scene does not hold as many bones as were staged")
    corners = {(kind, body): merged(held, kind, body) for kind, body in [*(("bone", body) for body in bodies), ("skin", bodies[0])]}
    for name, _, b, kind, *_ in things:
        thing = found(name)
        points, faces = corners[kind, bodies[b]]
        if len(thing.data.vertices) != len(points) or len(thing.data.polygons) != len(faces):
            faults.append(f"{name}: not the bone it is named for, corner for corner")
        if max(abs(float(one) - float(two)) for one, two in zip(thing.color, colour_of(name), strict=True)) > 1e-4:
            faults.append(f"{name}: not in the colour of what it stands for")
    for k in range(len(held["times"])):
        bpy.context.scene.frame_set(k + 1)
        for name, whose, b, kind, seen, at, size in things:
            thing = found(name)
            points, _ = corners[kind, bodies[b]]
            if len(thing.data.vertices) != len(points):
                continue
            page, world = onto(held, seen, at, size, k), held[f"{whose}.world"][k, b]
            for n in (0, len(points) // 3, len(points) - 1):
                there = np.array(thing.matrix_world @ thing.data.vertices[n].co)
                wanted = page[:3, :3] @ (world[:3, :3] @ points[n] + world[:3, 3]) + page[:3, 3]
                looked += 1
                # Across the page and up it. How far into it a thing lies is not seen.
                if math.hypot(there[0] - wanted[0], there[2] - wanted[2]) > EXACT * 3:
                    faults.append(f"{name}: not where the pose puts it at moment {k + 1}")
                    break
            # The hip, the knee and the ankle came by another way than the bones' own places, and are where the thigh, the shank and the foot begin.
            joint = {"Thigh_proximal": 0, "Crus": 1, "Pes_digit": 2}.get(bodies[b])
            if joint is not None:
                mark = held[f"{whose}.joints"][k, joint]
                wanted, there = page[:3, :3] @ mark + page[:3, 3], np.array(thing.matrix_world.translation)
                looked += 1
                if math.hypot(there[0] - wanted[0], there[2] - wanted[2]) > EXACT * 3:
                    faults.append(f"{name}: does not begin at its joint at moment {k + 1}")
    return faults, looked


def lettered(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    steps = table["steps"]
    view.words("Our T. rex leg rule, tried on a living alligator", -2.35, 10.75, 0.36, into)
    view.words("Bone-coloured: the leg as recorded. Coloured: where the rule puts it, told only where the hip and the foot are.", -2.35, 10.42, 0.165, into, SOFT)
    for lean, (colour, said) in LEANS.items():
        x = AT[lean, "side"][0] - 2.35
        view.words(said, x, 7.32, 0.25, into, colour)
        view.words(f"knee {steps[lean]['knee']:.2f} thigh-lengths off over {table['asked']['steps']} steps", x, 7.04, 0.165, into, SOFT)
        for seen, words in VIEWS.items():
            view.words(words, x, AT[lean, seen][1] + 2.55, 0.15, into, SOFT)
            view.bar("Ground", x, x + 4.7, AT[lean, seen][1] - 0.02, AT[lean, seen][1], 30.0, SOFT, into)
    view.words(f"A pose picked by no rule at all is {steps['none']['knee']:.2f} thigh-lengths off. The thigh is {1000 * table['swing']['thigh_m']:.0f} mm long.", -2.35, -0.8, 0.165, into)
    view.words(CREDIT, -2.35, -1.06, 0.115, into, SOFT)
    view.words(OWN, -2.35, -1.23, 0.115, into, SOFT)


BOX = (-2.6, 7.6, -1.45, 11.3)


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture: for each animal, how far off the knee is by the rule each way and by none."""
    steps, animals = table["steps"], table["steps"]["animals"]
    long = 16.0
    ways = (("none", NONE, "a pose picked by no rule"), ("upright", LEANS["upright"][0], "the T. rex rule as written"), ("hips", LEANS["hips"][0], "the same, leg let out at the hip"))
    view.words("An alligator's leg needs letting out at the hip", -2.6, 6.75, 0.36, into)
    view.words("How far the knee is put from the recorded knee, in lengths of the animal's own thigh. Nearer nought is better.", -2.6, 6.42, 0.17, into, QUIET)
    for (way, colour, said), x in zip((ways[1], ways[2], ways[0]), (-2.5, 0.75, 4.55), strict=True):
        view.ball(f"key.{way}", (x, 0.0, 5.92), 0.1, colour, into)
        view.words(f"{said}: {steps[way]['knee']:.2f}", x + 0.19, 5.86, 0.17, into)
    for k, share in enumerate((0.0, 0.1, 0.2, 0.3, 0.4, 0.5)):
        view.bar("Rule", long * share - 0.008, long * share + 0.008, -0.05, 5.3, 6.0, INK if not k else paint("#c9cbcf"), into)
        view.words(f"{share:g}", long * share, -0.32, 0.17, into, QUIET, "CENTER")
    for row, one in enumerate(animals.values()):
        z = 4.9 - 0.64 * row
        weight = one["weight_kg"]
        said = f"{weight:.0f} kg" if weight >= 10 else f"{weight:.1f} kg" if weight >= 1 else f"{1000 * weight:.0f} g"
        view.words(said, -1.05, z - 0.06, 0.2, into, INK, "RIGHT")
        view.words(f"{one['steps']} step{'s' if one['steps'] > 1 else ''}", -0.25, z - 0.05, 0.16, into, QUIET, "RIGHT")
        view.bar("Row", long * min(one[way] for way, _, _ in ways), long * max(one[way] for way, _, _ in ways), z - 0.014, z + 0.014, 5.0, paint("#aeb1b7"), into)
        for depth, (way, colour, _) in enumerate(ways):
            view.ball(f"{way}.{row}", (long * one[way], -0.5 * depth, z), 0.12, colour, into)
    view.words(f"Eight alligators, lightest first, {table['asked']['steps']} steps. Each is told only how the other seven use their joints.", -2.6, -0.75, 0.17, into)
    view.words(f"The recording itself is only good to about {steps['loose']['knee']:.1f} of a thigh at the knee.", -2.6, -1.0, 0.17, into)
    view.words(CREDIT, -2.6, -1.3, 0.125, into, QUIET)
    view.words(OWN, -2.6, -1.49, 0.125, into, QUIET)
    return (-2.85, 8.75, -1.75, 7.35)


# The self-test's made-up leg.


def made() -> dict[str, Any]:
    """Five boxes in a row on turning joints, at four moments, with what the study would have written of them."""
    square = np.array([[x, y, z] for x in (0.0, 0.8) for y in (-0.1, 0.1) for z in (-0.1, 0.15)])
    sides = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    bodies = ["Body", "Thigh_proximal", "Thigh_distal", "Crus", "Pes_digit"]
    out: dict[str, Any] = {"bodies": np.array(bodies), "times": np.arange(4) * 0.05, "air": np.array(1)}
    for b, body in enumerate(bodies):
        out[f"bone.{body}.a.points"], out[f"bone.{body}.a.faces"] = square * (1 + 0.1 * b), sides
    out["bone.Pes_digit.b.points"], out["bone.Pes_digit.b.faces"] = square + [0.0, 0.3, 0.0], sides
    out["skin.Body.a.points"], out["skin.Body.a.faces"] = square * 3, sides
    way = np.array([[-0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, -0.8]]).T
    ground = np.tile(np.eye(4), (4, 1, 1))
    ground[:, :3, :3] = way
    out["ground"] = ground
    for w, whose in enumerate(("recorded", "upright", "hips", "middle")):
        world, joints = np.tile(np.eye(4), (4, 5, 1, 1)), np.zeros((4, 4, 3))
        for k in range(4):
            here = np.eye(4)
            here[:3, 3] = [-0.1 * k, 2.0, 0.3]
            world[k, 0] = here
            for b in range(1, 5):
                turn = Matrix.Rotation(0.5 * b + 0.3 * k + (0.2 * w if b > 1 else 0.0), 4, (0.3, 0.2, 1.0))
                here = here @ np.array(turn)
                world[k, b] = here
                here = here @ np.array(Matrix.Translation((0.5, 0.0, 0.0)))
            joints[k] = [world[k, 1, :3, 3], world[k, 3, :3, 3], world[k, 4, :3, 3], here[:3, 3]]
        out[f"{whose}.world"], out[f"{whose}.joints"] = world, joints
    return out


def self_test() -> None:
    """Stage the made-up leg, see the saved scene held up, and see each spoiled scene noticed."""
    held = made()

    def at_a_key(name: str, path: str, part: int, by: float) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(name)
            bpy.context.scene.frame_set(3)
            place = getattr(thing, path)
            place[part] += by
            thing.keyframe_insert(path, frame=3)

        return spoil

    def painted(name: str, colour: Any) -> Callable[[], None]:
        def spoil() -> None:
            found(name).color = colour

        return spoil

    def swapped(name: str, other: str) -> Callable[[], None]:
        def spoil() -> None:
            found(name).data = found(other).data

        return spoil

    def gone(name: str) -> Callable[[], None]:
        def spoil() -> None:
            bpy.data.objects.remove(found(name), do_unlink=True)

        return spoil

    def holed(name: str) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(name)
            mesh = bpy.data.meshes.new("Holed")
            mesh.from_pydata([list(one.co) for one in thing.data.vertices], [], [list(one.vertices) for one in thing.data.polygons][1:])
            thing.data = mesh

        return spoil

    def another() -> None:
        thing = bpy.data.objects.new("stray", found("whole.skin").data)
        bpy.context.scene.collection.objects.link(thing)

    spoiled: dict[str, tuple[Callable[[], None] | None, str | None]] = {
        "as staged": (None, None),
        "a rule's shank moved at one moment": (at_a_key("hips.side.rule.Crus", "location", 0, 0.01), "hips.side.rule.Crus: not where the pose puts it at moment 3"),
        "a recorded thigh turned at one moment": (at_a_key("upright.behind.recorded.Thigh_proximal", "rotation_quaternion", 1, 0.05), "upright.behind.recorded.Thigh_proximal: not where"),
        "a foot off its ankle": (at_a_key("upright.side.rule.Pes_digit", "location", 2, 0.01), "upright.side.rule.Pes_digit: does not begin at its joint"),
        "the skin stretched": (at_a_key("whole.skin", "scale", 0, 0.05), "whole.skin: not where"),
        "a rule's leg in the other's colour": (painted("hips.behind.rule.Crus", LEANS["upright"][0]), "hips.behind.rule.Crus: not in the colour"),
        "a foot in place of a shank": (swapped("hips.side.recorded.Crus", "hips.side.recorded.Pes_digit"), "hips.side.recorded.Crus: not the bone"),
        "a face gone from a bone": (holed("whole.recorded.Crus"), "whole.recorded.Crus: not the bone"),
        "one bone too many": (another, "as many bones"),
        "a bone gone": (gone("upright.side.rule.Thigh_distal"), "has no upright.side.rule.Thigh_distal"),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "made.blend")
        stage(held)
        bpy.ops.wm.save_as_mainfile(filepath=path)
        for said, (spoil, wanted) in spoiled.items():
            bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
            if spoil is not None:
                spoil()
                bpy.context.view_layer.update()
            try:
                faults, looked = held_up(held)
            except SystemExit as stopped:
                faults, looked = [str(stopped)], 0
            if wanted is None:
                # Four times nine bones, four of the whole animal's leg and its skin, at four moments, three corners of each; and three bones of each of nine legs at their joints.
                if faults or looked != 4 * (41 * 3 + 9 * 3):
                    raise SystemExit(f"bones gator view self-test: the scene {said} is not held up: {faults[:1]}, {looked} places looked at")
            elif not any(wanted in fault for fault in faults):
                raise SystemExit(f"bones gator view self-test: {said}, and it was not noticed: {faults[:2]}")
    # The staging and the check above share these, so they are asked by another way: two meshes made one, the colours, and a thigh as long as it is told and under the hip's place.
    points, faces = merged(held, "bone", "Pes_digit")
    if len(points) != 16 or sorted(set(faces[12:].ravel().tolist())) != list(range(8, 16)) or faces[:12].max() != 7:
        raise SystemExit("bones gator view self-test: two meshes of one body are not made one")
    painted_as = {"upright.side.rule.Crus": LEANS["upright"][0], "hips.behind.rule.Crus": LEANS["hips"][0], "hips.side.recorded.Crus": BONE, "whole.recorded.Crus": BONE, "whole.skin": PALE}
    if any(colour_of(name) != colour for name, colour in painted_as.items()):
        raise SystemExit("bones gator view self-test: a bone is not in the colour of its way of leaning")
    # The made-up thigh is not one bone, so its length changes, and the page keeps to the first moment's.
    bones = held["recorded.joints"][:, 1] - held["recorded.joints"][:, 0]
    first = float(np.linalg.norm(bones[0]))
    for k in range(4):
        frame = onto(held, "behind", (3.0, -2.0), 0.5, k)
        hip, knee = (frame[:3, :3] @ held["recorded.joints"][k, n] + frame[:3, 3] for n in (0, 1))
        off = (hip[0] - 3.0, hip[2] + 2.0 - 0.5 * held["recorded.joints"][k, 0, 1] / first, np.linalg.norm(knee - hip) - 0.5 * np.linalg.norm(bones[k]) / first)
        if max(abs(float(one)) for one in off) > 1e-9:
            raise SystemExit("bones gator view self-test: the leg is not as large as it is told, or not under the hip's place")
    # The page's axes: ahead is to the right from the side, the animal's right is nearer; from behind its right is to the right and ahead is away.
    page = onto(held, "side", (0.0, 0.0), 1.0, 0)[:3, :3] @ held["ground"][0, :3, :3]
    behind = onto(held, "behind", (0.0, 0.0), 1.0, 0)[:3, :3] @ held["ground"][0, :3, :3]
    if not (page[0, 0] > 0 and page[1, 2] < 0 and page[2, 1] > 0 and behind[0, 2] > 0 and behind[1, 0] > 0 and behind[2, 1] > 0):
        raise SystemExit("bones gator view self-test: the page is not laid as it says")
    if min(np.linalg.det(page), np.linalg.det(behind)) <= 0:
        raise SystemExit("bones gator view self-test: the page is a mirror")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoiled) - 1, "blender": bpy.app.version_string}))


def filmed(table: Mapping[str, Any], held: Mapping[str, Any], out: Path, shown: Sequence[Any]) -> Path:
    """The step, every recorded moment once, played at half speed and twice over."""
    scene = bpy.context.scene
    moments, air = len(held["times"]), int(held["air"])
    folder = out / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    live = view.group("Live")
    now = view.words("", 4.35, 8.05, 0.2, live)
    ground = view.group("Marks")
    thigh = table["swing"]["thigh_m"]
    scene.display.render_aa = "8"
    width, high = 1080, 1350
    camera = view.side_camera("Film", *BOX, width, high)
    scene.render.image_settings.file_format = "PNG"
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = width, high
    first = held["recorded.joints"][0, 0]
    for k in range(moments):
        scene.frame_set(k + 1)
        now.data.body = "foot in the air" if k < air else "foot on the ground"
        for thing in list(ground.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        # Marks a thigh apart, still on the ground, so that the hip is seen to pass over them.
        gone = float((held["recorded.joints"][k, 0] - first) @ held["ground"][k, :3, 0]) / thigh
        for lean in LEANS:
            x, z = AT[lean, "side"]
            for n in range(-10, 16):
                if abs(n - gone + 0.0) < 2.3:
                    view.bar("Mark", x + n - gone - 0.012, x + n - gone + 0.012, z - 0.14, z, 29.0, SOFT, ground)
        view.only(*shown, live, ground)
        scene.render.filepath = str(folder / f"{k + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    made_ = out / "gator.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-stream_loop", str(TIMES - 1), "-framerate", str(int(RATE * SPEED)), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(made_)],
        check=True,
    )  # fmt: skip
    return made_


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    with np.load(args.poses, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    swing = table["swing"]
    if len(held["times"]) != sum(swing["moments"].values()) or int(held["air"]) != swing["moments"]["air"]:
        raise SystemExit("bones gator view: the poses are not the ones the table was written with")
    thighs = np.linalg.norm(held["recorded.joints"][:, 1] - held["recorded.joints"][:, 0], axis=1)
    for lean in LEANS:
        off = np.linalg.norm(held[f"{lean}.joints"][:, 1] - held["recorded.joints"][:, 1], axis=1) / thighs
        if abs(float(np.nanmedian(off[int(held["air"]) :])) - swing["ground"][lean]) > 1e-3:
            raise SystemExit(f"bones gator view: the {lean} poses are not as far off as the table says")
    args.out.mkdir(parents=True, exist_ok=True)
    stage(held)
    path = args.out / "gator.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    faults, looked = held_up(held)
    if faults:
        raise SystemExit(f"bones gator view: {len(faults)} faults in the saved scene, the first: {faults[0]}")
    scene = bpy.context.scene
    legs, whole = (bpy.data.collections[name] for name in ("Legs", "Whole"))
    told = view.group("Words")
    lettered(table, held, told)
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    # Halfway through the part of the step with the foot on the ground.
    scene.frame_set(1 + (int(held["air"]) + len(held["times"])) // 2)
    view.only(legs, whole, told)
    view.draw(views / "leg.png", view.side_camera("First", *BOX, 1440, 1800), 1440, 1800, args.publish / "leg.webp" if args.publish else None)
    chart = view.group("Chart")
    box = charted(table, chart)
    view.only(chart)
    lit = (scene.display.shading.light, scene.display.shading.cavity_type)
    scene.display.shading.light = "FLAT"
    width = 1500
    high = 2 * round(width * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(views / "animals.png", view.side_camera("Second", *box, width, high), width, high, args.publish / "animals.webp" if args.publish else None)
    scene.display.shading.light, scene.display.shading.cavity_type = lit
    said = {"scene": str(path), "places_held": looked, "pictures": [str(views / "leg.png"), str(views / "animals.png")]}
    if args.film:
        said["film"] = str(filmed(table, held, args.out, (legs, whole, told)))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
