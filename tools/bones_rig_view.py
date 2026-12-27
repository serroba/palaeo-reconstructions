"""Draw the armature `tools/bones_rig.py` saved: two pictures and, with --film, a film of each joint turning.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_rig_view.py -- --blend build/bones/v2/leg.blend

The saved file is opened as it is and nothing in it is changed or saved.
Every pose drawn is the armature's own: a coordinate is set on it, Blender
works the bones out through the drivers, and what is drawn is where the
bone meshes then stand.

The first picture is the armature at rest from the side, with the centre of
each joint of the right leg marked and the coordinates that turn it listed
with their ranges. The second shows, for each of those coordinates but the
one that turns the ground, the leg at each end of its range over the leg at
rest.

The film keys one coordinate at a time from rest to one end of its range,
to the other and back, at an even rate, with the pelvis held still. It is
the published joints turning through the published ranges and nothing
else: no gait, and no pose anyone measured.

Every number written on a picture is read from the saved table. The film
needs ffmpeg.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_view as view
import bpy
import numpy as np
from bones_view import BONE, FPS, INK, LEG_CREDIT, PALE, RED, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v2" / "rig.json"
BLEND = ROOT / "build" / "bones" / "v2" / "leg.blend"
ARMATURE = "Legs"
# The leg at the low end of a coordinate's range and at the high end.
LOW = (0.42, 0.60, 0.86, 1.0)
HIGH = (0.92, 0.60, 0.36, 1.0)
OWN = "Built here from the published joint file, nothing fitted · not reviewed by a specialist"
# The joints of the right leg, from the pelvis down.
JOINTS = ("hip", "knee", "ankle", "mtp", "phalanx_1", "foot")
SAID = {"mtp": "toe base", "phalanx_1": "toe joint", "foot": "ground"}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--blend", type=Path, default=BLEND, help="the armature tools/bones_rig.py saved")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v2" / "views")
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--seconds", type=float, default=2.5, help="how long the film gives each coordinate")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def degrees(value: float) -> str:
    return f"{round(value)}°".replace("-", "−")


def span(one: dict[str, Any]) -> str:
    return f"{degrees(one['range'][0])} to {degrees(one['range'][1])}"


def set_to(legs: bpy.types.Object, coordinates: dict[str, Any], values: dict[str, float]) -> None:
    """Set every coordinate of the armature, the ones not named to rest, and let Blender work the bones out."""
    for name, one in coordinates.items():
        legs[name] = float(values.get(name, one["rest"]))
    legs.update_tag()
    bpy.context.view_layer.update()


def stood(names: list[str]) -> dict[str, tuple[np.ndarray, list[tuple[int, ...]]]]:
    """Where the named bone meshes stand now, as corners in the world and faces."""
    graph = bpy.context.evaluated_depsgraph_get()
    out = {}
    for name in names:
        thing = bpy.data.objects[name].evaluated_get(graph)
        corners = np.empty(len(thing.data.vertices) * 3, dtype=np.float32)
        thing.data.vertices.foreach_get("co", corners)
        world = np.array(thing.matrix_world)
        out[name] = (corners.reshape(-1, 3).astype(np.float64) @ world[:3, :3].T + world[:3, 3], [tuple(face.vertices) for face in thing.data.polygons])
    return out


def cast(shapes: dict[str, tuple[np.ndarray, list[tuple[int, ...]]]], colour, into, about: np.ndarray, shift, facing: bool) -> None:
    """Still copies of bone meshes, moved to a panel, turned to face the camera if asked."""
    quarter = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for name, (corners, faces) in shapes.items():
        placed = (corners - about) @ quarter.T + about if facing else corners
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata((placed + np.array(shift)).tolist(), [], [list(face) for face in faces])
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
        thing = bpy.data.objects.new(name, mesh)
        thing.color = colour
        into.objects.link(thing)


def below(bones: dict[str, Any], top: str) -> list[str]:
    """A bone and every bone hung from it."""
    out = [top]
    for name, one in bones.items():
        if one["hangs_from"] in out and name not in out:
            out.append(name)
    return out


def meshes(bones: dict[str, Any], names: list[str]) -> list[str]:
    return [Path(held).stem for name in names for held in bones[name]["holds"]]


def main() -> None:
    args = arguments()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    bones, coordinates, check = table["rig"]["bones"], table["rig"]["coordinates"], table["check"]
    bpy.ops.wm.open_mainfile(filepath=str(args.blend), use_scripts=False)
    legs = bpy.data.objects[ARMATURE]
    everything = meshes(bones, list(bones))
    if sorted(everything) != sorted(thing.name for thing in bpy.data.objects if thing.type == "MESH") or len(legs.data.bones) != len(bones):
        raise SystemExit("bones rig view: the file handed over is not the one the table describes")
    scene = view.studio()
    args.out.mkdir(parents=True, exist_ok=True)
    hung = {one["joint"]: name for name, one in bones.items() if one["joint"]}
    right = below(bones, hung["hip"])
    left = [name for name in bones if name not in right and bones[name]["hangs_from"] is not None]
    for name in meshes(bones, left):
        bpy.data.objects[name].color = PALE
    shown = {name: one for name, one in coordinates.items() if one["joint"] in JOINTS}
    of_joint = {joint: [name for name, one in shown.items() if one["joint"] == joint] for joint in JOINTS}
    heads = {one["joint"]: np.array(one["head"]) for one in bones.values() if one["joint"] in JOINTS}
    hip = heads["hip"]
    worst = max(check["worst_m"].values())
    agreed = "none more than a hundredth of a millimetre" if worst < 1e-5 else f"the farthest {1000 * worst:.2g} mm"
    tried = sum(check["poses"].values())

    # The first picture: the armature at rest, its joints marked.
    set_to(legs, coordinates, {})
    first = view.group("Armature")
    view.bar("Ground", -2.3, 1.0, -0.012, 0.0, 2.0, SOFT, first)
    line = 3.72
    for number, joint in enumerate(JOINTS, start=1):
        at = heads[joint]
        view.ball(f"Centre {joint}", (float(at[0]), -4.0, float(at[1])), 0.045, RED, first)
        # Each number stands clear of the bones: beside the leg's long joints, under the ground line for the foot's.
        beside = {"hip": -0.46, "knee": -0.19, "ankle": -0.19}.get(joint)
        where = (float(at[0]) - 0.04, -0.27) if beside is None else (float(at[0]) + beside, float(at[1]) - 0.06)
        view.words(str(number), where[0], where[1], 0.15, first, INK, y=-4.2)
        view.words(f"{number}   {SAID.get(joint, joint)}", 1.15, line, 0.15, first)
        line -= 0.21
        for name in of_joint[joint]:
            view.words(f"{name}   {span(shown[name])}", 1.42, line, 0.115, first, SOFT)
            line -= 0.17
        line -= 0.12
    view.words(f"The published leg as an armature: {check['bones']} bones turned by {check['numbers']} coordinates", -2.25, 4.62, 0.19, first)
    view.words("A bone's head is its joint's centre. Each coordinate keeps its published name and range.", -2.25, 4.37, 0.13, first, SOFT)
    view.words("Pelvis and hind legs of MOR 555 · Hutchinson et al. 2005", -2.25, 4.17, 0.13, first, SOFT)
    view.words(f"In the reopened file, at {tried} poses, every corner of every bone mesh lies where the joint file puts it,", -2.25, -0.50, 0.115, first)
    view.words(f"{agreed}. The ground turns under the foot by toe_roll; the pelvis is held.", -2.25, -0.68, 0.115, first)
    for k, credit in enumerate((LEG_CREDIT, OWN)):
        view.words(credit, -2.25, -0.90 - 0.13 * k, 0.085, first, SOFT)
    view.only(first)
    view.draw(args.out / "rig.png", view.side_camera("First", -2.4, 4.3, -1.25, 4.95, 1500, 1390), 1500, 1390, args.publish / "rig.webp" if args.publish else None)

    # The second picture: the leg at each end of each coordinate's range, over the leg at rest.
    second = view.group("Ranges")
    # Flexion first, since it is seen from the side, then what is seen from the front; each from the hip down.
    panels = sorted(
        (name for name in shown if shown[name]["joint"] != "foot"),
        key=lambda name: (shown[name]["turns"][0] != "Z", JOINTS.index(shown[name]["joint"])),
    )
    wide, tall = 7.0, 5.3
    still = [name for name in everything if name not in meshes(bones, right)]
    for k, name in enumerate(panels):
        one = shown[name]
        shift = np.array([(k % 2) * wide, 0.0, -(k // 2) * tall])
        facing = one["turns"][0] != "Z"
        about = np.array([hip[0], -hip[2], hip[1]])
        moving = meshes(bones, below(bones, one["bone"]))
        set_to(legs, coordinates, {})
        cast(stood(still), PALE, second, about, shift, facing)
        cast(stood(meshes(bones, right)), BONE, second, about, shift, facing)
        ends = [(end, colour) for end, colour in zip(one["range"], (LOW, HIGH), strict=True) if end != one["rest"]]
        for end, colour in ends:
            set_to(legs, coordinates, {name: end})
            cast(stood(moving), colour, second, about, shift, facing)
        x0, z0 = float(shift[0]) + hip[0] - 3.3, float(shift[2])
        view.words(name, x0, z0 + 4.25, 0.26, second)
        view.words(("from the front · " if facing else "from the side · ") + span(one), x0, z0 + 3.92, 0.19, second, SOFT)
        for row, (end, colour) in enumerate([(one["rest"], BONE), *ends]):
            view.bar("Key", x0, x0 + 0.24, z0 + 3.52 - 0.3 * row, z0 + 3.72 - 0.3 * row, -3.0, colour, second)
            view.words(f"at {degrees(end)}", x0 + 0.36, z0 + 3.53 - 0.3 * row, 0.19, second, SOFT)
    set_to(legs, coordinates, {})
    left_edge, rows = hip[0] - 3.5, math.ceil(len(panels) / 2)
    top = 4.9
    view.words("The published joints at the ends of their published ranges", left_edge + 0.2, top + 0.62, 0.36, second)
    view.words("Each panel turns one coordinate of the right leg and holds the rest at zero. The pelvis is held still, and the left leg, paler, is not moved.", left_edge + 0.2, top + 0.22, 0.2, second, SOFT)
    bottom = -(rows - 1) * tall - 0.55
    for k, credit in enumerate((LEG_CREDIT, OWN)):
        view.words(credit, left_edge + 0.2, bottom - 0.28 * k, 0.17, second, SOFT)
    for thing in bpy.data.objects:
        if thing.name in everything and thing.users_collection[0] not in (first, second):
            thing.hide_render = True
    view.only(second)
    width = 1500
    box = (left_edge, left_edge + 2 * wide, bottom - 0.6, top + 1.25)
    height = 2 * round(width * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(args.out / "ranges.png", view.side_camera("Second", *box, width, height), width, height, args.publish / "ranges.webp" if args.publish else None)
    pictures = [str(args.out / "rig.png"), str(args.out / "ranges.png")]
    if not args.film:
        print(json.dumps({"pictures": pictures}))
        return

    # The film: one coordinate at a time, keyed on the armature and worked out by its drivers.
    for thing in bpy.data.objects:
        if thing.name in everything:
            thing.hide_render = False
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("*.png"):
        old.unlink()
    each = round(args.seconds * FPS)
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    across_view = 7.4
    aim = (float(hip[0]) - 0.15, 0.0, 1.95)
    cameras = {}
    for facing in (False, True):
        shot = view.group("Film from the front" if facing else "Film from the side")
        data = bpy.data.cameras.new(shot.name)
        data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", across_view, 0.1, 200.0
        camera = bpy.data.objects.new(shot.name, data)
        camera.location = (60.0, -float(hip[2]), aim[2]) if facing else (aim[0], -60.0, aim[2])
        camera.rotation_euler = (math.radians(90), 0, math.radians(90) if facing else 0)
        shot.objects.link(camera)
        half = across_view / 2
        title = view.caption("", camera, -half * 0.93, half * 0.88, across_view * 0.034, shot)
        now = view.caption("", camera, -half * 0.93, half * 0.775, across_view * 0.034, shot, RED)
        view.caption("A published joint turned through its published range · the pelvis is held still · not a gait", camera, -half * 0.93, half * 0.685, across_view * 0.0225, shot, SOFT)
        for k, credit in enumerate((LEG_CREDIT, OWN)):
            view.caption(credit, camera, -half * 0.93, -half * (0.90 + 0.045 * k), across_view * 0.0125, shot, SOFT)
        balls = {joint: view.ball(f"Now {joint}", (0, 0, 0), 0.05, RED, shot) for joint in JOINTS[:-1]}
        cameras[facing] = (shot, camera, title, now, balls)
    order = panels
    for k, name in enumerate(order):
        one, start = shown[name], 1 + k * each
        low, high = one["range"]
        # From rest to the nearer end, to the other and back, at one rate throughout.
        stops = [one["rest"], *sorted((low, high), key=lambda end: abs(end - one["rest"])), one["rest"]]
        stops = [stop for index, stop in enumerate(stops) if index == 0 or stop != stops[index - 1]]
        travel = [abs(b - a) for a, b in itertools.pairwise(stops)]
        at = [start + (each - 1) * sum(travel[:index]) / sum(travel) for index in range(len(stops))]
        # Before its first key and after its last a coordinate stays at rest, so each is keyed only in its own turn.
        for frame, stop in zip(at, stops, strict=True):
            legs[name] = float(stop)
            legs.keyframe_insert(f'["{name}"]', frame=frame)
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    names = {bone: one["joint"] for bone, one in bones.items() if one["joint"] in JOINTS[:-1]}
    count = 0
    for k, name in enumerate(order):
        one = shown[name]
        facing = one["turns"][0] != "Z"
        shot, camera, title, now, balls = cameras[facing]
        view.only(shot)
        scene.camera = camera
        title.data.body = f"{name}   {span(one)}"
        for step in range(each):
            scene.frame_set(1 + k * each + step)
            graph = bpy.context.evaluated_depsgraph_get()
            posed = legs.evaluated_get(graph)
            now.data.body = f"now {degrees(float(posed[name]))}"
            for bone, joint in names.items():
                head = posed.pose.bones[bone].head
                balls[joint].location = (head[0] + 4.0, head[1], head[2]) if facing else (head[0], head[1] - 4.0, head[2])
            count += 1
            scene.render.filepath = str(frames / f"{count:04d}.png")
            bpy.ops.render.render(write_still=True)
    film = args.out / "joints.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(film)],
        check=True,
    )
    print(json.dumps({"pictures": pictures, "film": str(film), "frames": count}))


if __name__ == "__main__":
    main()
