"""Stage a recorded step of a living animal's leg with the pose rule's leg over it, for the tools that draw one.

A page shows the same step four times: from the side and from behind, for
each of two ways of posing it, with the whole animal small above them. The
bones and where each lies at each moment come from a study's arrays and
nothing is worked out here. Each moment is keyed as a frame, and every bone
of the saved scene can be held against the arrays again.

`tools/bones_gator_view.py` and `tools/bones_bird_view.py` say what is on
their pages, and `tools/bones_few_view.py` what is on its two. `self_test` stages made-up boxes for either and spoils the saved
scene. It runs inside Blender. The film needs ffmpeg.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bones_view as view
import bpy
import numpy as np
from bones_stand_view import paint
from bones_view import BONE, PALE, SOFT
from mathutils import Matrix

# The two ways of leaning that are drawn, with the colour and the words of each, and a pose picked by no rule.
LEANS = {"upright": (paint("#e8662a"), "The T. rex rule as written"), "hips": (paint("#257de0"), "The same, leg let out at the hip")}
NONE = paint("#8a8578")
# Small words, dark enough to read where nothing shades them.
QUIET = paint("#565a61")
# How the way walked, up and the animal's right are laid on the page, whose own axes are across, into it and up.
LAID = {"side": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]), "behind": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])}
VIEWS = {"side": "from its right side", "behind": "from behind"}
EXACT = 2e-5


@dataclass(frozen=True)
class Page:
    """What is where: the hip's place on the ground in each picture, in thighs, and the whole animal's and how much smaller it is drawn."""

    # What the tool calls itself when it stops.
    tool: str
    at: Mapping[tuple[str, str], tuple[float, float]]
    whole: float
    whole_at: tuple[float, float]
    # The bodies that begin at the hip, the knee and the ankle, and all of them in order from the body down.
    begins: tuple[str, str, str]
    bodies: tuple[str, ...]
    # How many of them the rule places. The rule may say nothing of the toes.
    ruled: int
    # The two ways that are drawn, with the colour and the words of each.
    ways: Mapping[str, tuple[Any, str]] = field(default_factory=lambda: dict(LEANS))
    # Those of them that were told the animal's body was where it was not, so that it is drawn as well.
    moved: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        at = [self.bodies.index(name) for name in self.begins]
        if at != sorted(at) or not 0 < at[0] <= at[-1] < self.ruled:
            raise SystemExit(f"{self.tool}: the thigh, the shank and the foot are not named from the hip down, or the rule does not place them all")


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


def staged(page: Page, held: Mapping[str, Any]) -> list[tuple[str, str, int, str, str, tuple[float, float], float]]:
    """Every thing on the page: its name, whose pose it takes, which body it is, its kind, how it is seen, where and how large."""
    bodies = [str(name) for name in held["bodies"]]
    out = []
    for (lean, seen), at in page.at.items():
        for b, body in enumerate(bodies):
            out.append((f"{lean}.{seen}.recorded.{body}", "recorded", b, "bone", seen, at, 1.0))
            # The body is where the rule was told, so there is one of it unless the rule was told wrong.
            if (b > 0 or lean in page.moved) and b < page.ruled:
                out.append((f"{lean}.{seen}.rule.{body}", lean, b, "bone", seen, at, 1.0))
    out += [(f"whole.recorded.{body}", "recorded", b, "bone", "side", page.whole_at, page.whole) for b, body in enumerate(bodies) if b]
    out.append(("whole.skin", "recorded", 0, "skin", "side", page.whole_at, page.whole))
    return out


def colour_of(page: Page, name: str) -> Any:
    way, *rest = name.split(".")
    return PALE if name == "whole.skin" else page.ways[way][0] if "rule" in rest else BONE


def stage(page: Page, held: Mapping[str, Any]) -> None:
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
    for name, whose, b, kind, seen, at, size in staged(page, held):
        thing = bpy.data.objects.new(name, meshes[kind, bodies[b]])
        thing.color, thing.rotation_mode = colour_of(page, name), "QUATERNION"
        groups["Whole" if name.startswith("whole") else "Legs"].objects.link(thing)
        for k in range(moments):
            place = Matrix((onto(held, seen, at, size, k) @ held[f"{whose}.world"][k, b]).tolist())
            where, turn, scale = place.decompose()
            # The skin of the whole animal goes behind its leg.
            thing.location, thing.rotation_quaternion, thing.scale = where + (Matrix.Translation((0, 20, 0)).translation if kind == "skin" else Matrix.Translation((0, 0, 0)).translation), turn, scale
            for path in ("location", "rotation_quaternion"):
                thing.keyframe_insert(path, frame=k + 1)
    bpy.context.view_layer.update()


def found(page: Page, name: str) -> Any:
    thing = bpy.data.objects.get(name)
    if thing is None:
        raise SystemExit(f"{page.tool}: the saved scene has no {name}")
    return thing


def held_up(page: Page, held: Mapping[str, Any]) -> tuple[list[str], int]:
    """What in the open scene is not as the arrays have it, over every moment, and how many places were looked at."""
    faults: list[str] = []
    looked = 0
    bodies = [str(name) for name in held["bodies"]]
    things = staged(page, held)
    if len([one for one in bpy.data.objects if one.type == "MESH"]) != len(things):
        faults.append("the scene does not hold as many bones as were staged")
    corners = {(kind, body): merged(held, kind, body) for kind, body in [*(("bone", body) for body in bodies), ("skin", bodies[0])]}
    for name, _, b, kind, *_ in things:
        thing = found(page, name)
        points, faces = corners[kind, bodies[b]]
        if len(thing.data.vertices) != len(points) or len(thing.data.polygons) != len(faces):
            faults.append(f"{name}: not the bone it is named for, corner for corner")
        if max(abs(float(one) - float(two)) for one, two in zip(thing.color, colour_of(page, name), strict=True)) > 1e-4:
            faults.append(f"{name}: not in the colour of what it stands for")
    for k in range(len(held["times"])):
        bpy.context.scene.frame_set(k + 1)
        for name, whose, b, kind, seen, at, size in things:
            thing = found(page, name)
            points, _ = corners[kind, bodies[b]]
            if len(thing.data.vertices) != len(points):
                continue
            sheet, world = onto(held, seen, at, size, k), held[f"{whose}.world"][k, b]
            for n in (0, len(points) // 3, len(points) - 1):
                there = np.array(thing.matrix_world @ thing.data.vertices[n].co)
                wanted = sheet[:3, :3] @ (world[:3, :3] @ points[n] + world[:3, 3]) + sheet[:3, 3]
                looked += 1
                # Across the page and up it. How far into it a thing lies is not seen.
                if math.hypot(there[0] - wanted[0], there[2] - wanted[2]) > EXACT * 3:
                    faults.append(f"{name}: not where the pose puts it at moment {k + 1}")
                    break
            # The hip, the knee and the ankle came by another way than the bones' own places, and are where the thigh, the shank and the foot begin.
            joint = page.begins.index(bodies[b]) if bodies[b] in page.begins else None
            if joint is not None:
                mark = held[f"{whose}.joints"][k, joint]
                wanted, there = sheet[:3, :3] @ mark + sheet[:3, 3], np.array(thing.matrix_world.translation)
                looked += 1
                if math.hypot(there[0] - wanted[0], there[2] - wanted[2]) > EXACT * 3:
                    faults.append(f"{name}: does not begin at its joint at moment {k + 1}")
    return faults, looked


def saved(page: Page, held: Mapping[str, Any], path: Path) -> int:
    """Stage the step, save it, open it again with scripts off and hold every bone against the arrays. How many places were looked at."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stage(page, held)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    faults, looked = held_up(page, held)
    if faults:
        raise SystemExit(f"{page.tool}: {len(faults)} faults in the saved scene, the first: {faults[0]}")
    return looked


def as_told(page: Page, held: Mapping[str, Any], moments: Any, knees: Mapping[str, float]) -> None:
    """Refuse poses that are not as far off, over some moments, as the table they are drawn beside says."""
    thighs = np.linalg.norm(held["recorded.joints"][:, 1] - held["recorded.joints"][:, 0], axis=1)
    for lean, knee in knees.items():
        off = np.linalg.norm(held[f"{lean}.joints"][:, 1] - held["recorded.joints"][:, 1], axis=1) / thighs
        if abs(float(np.nanmedian(off[moments])) - knee) > 1e-3:
            raise SystemExit(f"{page.tool}: the {lean} poses are not as far off as the table says")


def flat(chart: Any, box: tuple[float, float, float, float], path: Path, webp: Path | None) -> None:
    """Draw a chart by itself, with no light on it."""
    scene = bpy.context.scene
    view.only(chart)
    lit = (scene.display.shading.light, scene.display.shading.cavity_type)
    scene.display.shading.light = "FLAT"
    width = 1500
    high = 2 * round(width * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(path, view.side_camera("Second", *box, width, high), width, high, webp)
    scene.display.shading.light, scene.display.shading.cavity_type = lit


def filmed(page: Page, held: Mapping[str, Any], path: Path, shown: Sequence[Any], box: tuple[float, float, float, float], said: tuple[Callable[[int], str], float, float], pace: tuple[int, int]) -> Path:
    """The step, every moment kept drawn once, so many to the second and so many times over. `said` is what is written at each moment, and where."""
    scene = bpy.context.scene
    moments = len(held["times"])
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    live = view.group("Live")
    tell, across, high_up = said
    now = view.words("", across, high_up, 0.2, live)
    ground = view.group("Marks")
    thigh = float(np.linalg.norm(held["recorded.joints"][0, 1] - held["recorded.joints"][0, 0]))
    scene.display.render_aa = "8"
    width, high = 1080, 1350
    camera = view.side_camera("Film", *box, width, high)
    scene.render.image_settings.file_format = "PNG"
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = width, high
    first = held["recorded.joints"][0, 0]
    for k in range(moments):
        scene.frame_set(k + 1)
        now.data.body = tell(k)
        for thing in list(ground.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        # Marks a thigh apart, still on the ground, so that the hip is seen to pass over them.
        gone = float((held["recorded.joints"][k, 0] - first) @ held["ground"][k, :3, 0]) / thigh
        for lean in page.ways:
            x, z = page.at[lean, "side"]
            for n in range(-10, 16):
                if abs(n - gone) < 2.3:
                    view.bar("Mark", x + n - gone - 0.012, x + n - gone + 0.012, z - 0.14, z, 29.0, SOFT, ground)
        view.only(*shown, live, ground)
        scene.render.filepath = str(folder / f"{k + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    rate, times = pace
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-stream_loop", str(times - 1), "-framerate", str(rate), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The self-test's made-up leg.


def made(page: Page) -> dict[str, Any]:
    """Five boxes in a row on turning joints, at four moments, with what the study would have written of them."""
    square = np.array([[x, y, z] for x in (0.0, 0.8) for y in (-0.1, 0.1) for z in (-0.1, 0.15)])
    sides = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    bodies, foot = page.bodies, page.begins[2]
    out: dict[str, Any] = {"bodies": np.array(bodies), "times": np.arange(4) * 0.05}
    for b, body in enumerate(bodies):
        out[f"bone.{body}.a.points"], out[f"bone.{body}.a.faces"] = square * (1 + 0.1 * b), sides
    out[f"bone.{foot}.b.points"], out[f"bone.{foot}.b.faces"] = square + [0.0, 0.3, 0.0], sides
    out["skin.Body.a.points"], out["skin.Body.a.faces"] = square * 3, sides
    way = np.array([[-0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, -0.8]]).T
    ground = np.tile(np.eye(4), (4, 1, 1))
    ground[:, :3, :3] = way
    out["ground"] = ground
    for w, whose in enumerate(("recorded", *page.ways)):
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
            joints[k] = [*(world[k, bodies.index(name), :3, 3] for name in page.begins), here[:3, 3]]
        out[f"{whose}.world"], out[f"{whose}.joints"] = world if whose == "recorded" else world[:, : page.ruled], joints
    return out


def self_test(page: Page, places: int) -> None:
    """Stage the made-up leg, see the saved scene held up, and see each spoiled scene noticed. `places` is how many places of it are to be looked at."""
    held = made(page)
    thigh, shank, foot = page.begins
    one, other = page.ways

    def at_a_key(name: str, path: str, part: int, by: float) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(page, name)
            bpy.context.scene.frame_set(3)
            place = getattr(thing, path)
            place[part] += by
            thing.keyframe_insert(path, frame=3)

        return spoil

    def painted(name: str, colour: Any) -> Callable[[], None]:
        def spoil() -> None:
            found(page, name).color = colour

        return spoil

    def swapped(name: str, other: str) -> Callable[[], None]:
        def spoil() -> None:
            found(page, name).data = found(page, other).data

        return spoil

    def gone(name: str) -> Callable[[], None]:
        def spoil() -> None:
            bpy.data.objects.remove(found(page, name), do_unlink=True)

        return spoil

    def holed(name: str) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(page, name)
            mesh = bpy.data.meshes.new("Holed")
            mesh.from_pydata([list(one.co) for one in thing.data.vertices], [], [list(one.vertices) for one in thing.data.polygons][1:])
            thing.data = mesh

        return spoil

    def another() -> None:
        thing = bpy.data.objects.new("stray", found(page, "whole.skin").data)
        bpy.context.scene.collection.objects.link(thing)

    spoiled: dict[str, tuple[Callable[[], None] | None, str | None]] = {
        "as staged": (None, None),
        "a rule's shank moved at one moment": (at_a_key(f"{other}.side.rule.{shank}", "location", 0, 0.01), f"{other}.side.rule.{shank}: not where the pose puts it at moment 3"),
        "a recorded thigh turned at one moment": (at_a_key(f"{one}.behind.recorded.{thigh}", "rotation_quaternion", 1, 0.05), f"{one}.behind.recorded.{thigh}: not where"),
        "a foot off its ankle": (at_a_key(f"{one}.side.rule.{foot}", "location", 2, 0.01), f"{one}.side.rule.{foot}: does not begin at its joint"),
        "the skin stretched": (at_a_key("whole.skin", "scale", 0, 0.05), "whole.skin: not where"),
        "a rule's leg in the other's colour": (painted(f"{other}.behind.rule.{shank}", page.ways[one][0]), f"{other}.behind.rule.{shank}: not in the colour"),
        "a foot in place of a shank": (swapped(f"{other}.side.recorded.{shank}", f"{other}.side.recorded.{foot}"), f"{other}.side.recorded.{shank}: not the bone"),
        "a face gone from a bone": (holed(f"whole.recorded.{shank}"), f"whole.recorded.{shank}: not the bone"),
        "one bone too many": (another, "as many bones"),
        "a bone gone": (gone(f"{one}.side.rule.{shank}"), f"has no {one}.side.rule.{shank}"),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "made.blend")
        stage(page, held)
        bpy.ops.wm.save_as_mainfile(filepath=path)
        for said, (spoil, wanted) in spoiled.items():
            bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
            if spoil is not None:
                spoil()
                bpy.context.view_layer.update()
            try:
                faults, looked = held_up(page, held)
            except SystemExit as stopped:
                faults, looked = [str(stopped)], 0
            if wanted is None:
                if faults or looked != places:
                    raise SystemExit(f"{page.tool} self-test: the scene {said} is not held up: {faults[:1]}, {looked} places looked at")
            elif not any(wanted in fault for fault in faults):
                raise SystemExit(f"{page.tool} self-test: {said}, and it was not noticed: {faults[:2]}")
    # The staging and the check above share these, so they are asked by another way: two meshes made one, the colours, and a thigh as long as it is told and under the hip's place.
    points, faces = merged(held, "bone", foot)
    if len(points) != 16 or sorted(set(faces[12:].ravel().tolist())) != list(range(8, 16)) or faces[:12].max() != 7:
        raise SystemExit(f"{page.tool} self-test: two meshes of one body are not made one")
    painted_as = {f"{one}.side.rule.{shank}": page.ways[one][0], f"{other}.behind.rule.{shank}": page.ways[other][0], f"{other}.side.recorded.{shank}": BONE, f"whole.recorded.{shank}": BONE, "whole.skin": PALE}
    if any(colour_of(page, name) != colour for name, colour in painted_as.items()):
        raise SystemExit(f"{page.tool} self-test: a bone is not in the colour of its way")
    # The made-up thigh is not one bone, so its length changes, and the page keeps to the first moment's.
    bones = held["recorded.joints"][:, 1] - held["recorded.joints"][:, 0]
    first = float(np.linalg.norm(bones[0]))
    for k in range(4):
        frame = onto(held, "behind", (3.0, -2.0), 0.5, k)
        hip, knee = (frame[:3, :3] @ held["recorded.joints"][k, n] + frame[:3, 3] for n in (0, 1))
        off = (hip[0] - 3.0, hip[2] + 2.0 - 0.5 * held["recorded.joints"][k, 0, 1] / first, np.linalg.norm(knee - hip) - 0.5 * np.linalg.norm(bones[k]) / first)
        if max(abs(float(one)) for one in off) > 1e-9:
            raise SystemExit(f"{page.tool} self-test: the leg is not as large as it is told, or not under the hip's place")
    # The page's axes: ahead is to the right from the side, the animal's right is nearer; from behind its right is to the right and ahead is away.
    side = onto(held, "side", (0.0, 0.0), 1.0, 0)[:3, :3] @ held["ground"][0, :3, :3]
    behind = onto(held, "behind", (0.0, 0.0), 1.0, 0)[:3, :3] @ held["ground"][0, :3, :3]
    if not (side[0, 0] > 0 and side[1, 2] < 0 and side[2, 1] > 0 and behind[0, 2] > 0 and behind[1, 0] > 0 and behind[2, 1] > 0):
        raise SystemExit(f"{page.tool} self-test: the page is not laid as it says")
    if min(np.linalg.det(side), np.linalg.det(behind)) <= 0:
        raise SystemExit(f"{page.tool} self-test: the page is a mirror")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoiled) - 1, "blender": bpy.app.version_string}))
