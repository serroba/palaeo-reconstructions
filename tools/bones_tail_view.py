"""Draw the scanned tail's joints, the ends they were measured from, and the armature bent at them.

    blender --background --python tools/bones_tail_view.py -- --publish docs/bones/v6 --film

Reads the table and the shapes `tools/bones_tail.py` wrote and the
armature `tools/bones_tail_rig.py` saved. Three pictures:

- the tail from its right side and from above, with a mark at every joint;
- eight of its vertebrae, each drawn alone from in front and from behind,
  with the two patches taken as the ends of its centrum coloured;
- the armature with every joint turned by the same small angle, to each
  side and down and up, over the tail as it lies.

With `--film` the same bends are filmed, and then one joint is turned
alone through its allowance. The bends show what the armature does. They
are not a range of motion: how far a joint could turn is not measured.
"""

from __future__ import annotations

import argparse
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
from bones_rig_view import HIGH, LOW, stood
from bones_view import BLUE, BONE, CHEVRON, FPS, INK, PALE, RED, SOFT, TAIL_CREDIT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v6" / "tail.json"
RIG = ROOT / "docs" / "bones" / "v6" / "rig.json"
SHAPES = ROOT / "build" / "bones" / "v6" / "tail.npz"
BLEND = ROOT / "build" / "bones" / "v6" / "tail.blend"
ARMATURE = "Tail"
OWN = "Joints measured here from the scan, no bone moved · not reviewed by a specialist"
SPECIMEN = "Hip and tail of RGM.792000, with elements from BHI 3033 that the mesh does not mark"
# The vertebrae drawn alone in the second picture.
SHOWN = (1, 3, 6, 10, 16, 24, 32, 41)
# The turn given to every joint at once in the third picture and the film, in degrees.
EACH = 1.0
# The joint turned by itself at the end of the film.
ALONE = 10
# Seen from above in a picture drawn from the side: a quarter turn about the line the tail runs along.
ABOVE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--blend", type=Path, default=BLEND, help="the armature tools/bones_tail_rig.py saved")
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones and ends tools/bones_tail.py wrote with --build")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--rig", type=Path, default=RIG)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v6" / "views")
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--seconds", type=float, default=4.0, help="how long the film gives each of its three parts")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def tone(name: str) -> Any:
    return CHEVRON if name.startswith("chevron") else PALE if name == "hip" else BONE


def set_to(tail: bpy.types.Object, numbers: list[str], values: dict[str, float]) -> None:
    """Set every number of the armature, the ones not named to nought, and let Blender work the bones out."""
    for name in numbers:
        tail[name] = float(values.get(name, 0.0))
    tail.update_tag()
    bpy.context.view_layer.update()


def cast(shapes: dict[str, tuple[np.ndarray, list[tuple[int, ...]]]], colour: Any, into: Any, turn: np.ndarray | None = None, lift: float = 0.0) -> None:
    """Still copies of bone meshes, turned if asked and lifted to a panel. `colour` is one colour or a rule from a name."""
    for name, (corners, faces) in shapes.items():
        placed = (corners if turn is None else corners @ turn.T) + np.array([0.0, 0.0, lift])
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(placed.tolist(), [], [list(face) for face in faces])
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
        thing = bpy.data.objects.new(name, mesh)
        thing.color = colour(name) if callable(colour) else colour
        into.objects.link(thing)


def turned(about_up: float, about_across: float) -> np.ndarray:
    """A turn about the upright and then a tilt towards the eye, in the model's axes."""
    a, b = math.radians(about_up), math.radians(about_across)
    spin = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])
    tilt = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(b), -math.sin(b)], [0.0, math.sin(b), math.cos(b)]])
    out: np.ndarray = tilt @ spin
    return out


def tip(tail: bpy.types.Object, last: str) -> np.ndarray:
    """Where the head of the last bone is now, in the model's axes."""
    head = tail.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones[last].head
    return np.array([head[0], head[2], -head[1]])


def main() -> None:
    args = arguments()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    rig = json.loads(args.rig.read_text(encoding="utf-8"))
    series, check = table["series"], rig["check"]
    bpy.ops.wm.open_mainfile(filepath=str(args.blend), use_scripts=False)
    tail = bpy.data.objects[ARMATURE]
    everything = sorted(thing.name for thing in bpy.data.objects if thing.type == "MESH")
    numbers = [f"joint_{n}_{turn}" for n in range(1, series["joints"] + 1) for turn, _, _ in table["model"]["turns"]]
    if len(everything) != check["meshes"] or len(tail.data.bones) != check["bones"] or any(name not in tail for name in numbers):
        raise SystemExit("bones tail view: the file handed over is not the one the tables describe")
    moving = [name for name in everything if name != "hip"]
    last = rig["rig"]["tip_moves"]["head_of"]
    scene = view.studio()
    args.out.mkdir(parents=True, exist_ok=True)
    centres = np.array([row[:3] for row in table["joints"]])
    left = -6.42
    worst = max(check["worst_m"].values())
    tried = sum(check["poses"].values())

    # The first picture: the tail as it lies, from the side and from above, a mark at every joint.
    set_to(tail, numbers, {})
    rest = stood(everything)
    first = view.group("Joints")
    above_at = -1.55
    cast(rest, tone, first)
    cast(rest, tone, first, ABOVE, above_at)
    for number, (x, y, z) in enumerate(centres.tolist(), start=1):
        view.ball(f"Joint {number}", (x, -4.0, y), 0.027, RED, first)
        view.ball(f"Joint {number} from above", (x, -4.0, above_at - z), 0.027, RED, first)
        if number in (1, 5, 10, 15, 20, 25, 30, 35, 41):
            view.words(str(number), x, above_at + 0.4, 0.15, first, INK, align="CENTER")
    view.words(f"A joint in front of each of the tail's {series['vertebrae']} vertebrae", left, 1.92, 0.29, first)
    view.words("Each joint is midway between the two centrum ends that face each other: the midpoint", left, 1.58, 0.165, first, SOFT)
    view.words("of the space between the centra (Jones et al. 2021, 2024; Díez Díaz et al. 2025).", left, 1.36, 0.165, first, SOFT)
    view.words("No bone is moved from where its authors articulated it.", left, 1.14, 0.165, first, SOFT)
    view.words("from the right side", left, 0.72, 0.15, first)
    view.words("from above · the animal's left is up · joints numbered from the hip", left, above_at + 0.68, 0.15, first)
    view.words(
        f"{series['joints']} joints, {series['along_the_joints']:.2f} m along them. Gaps between the middles of facing ends: {100 * series['gap_share']:.0f}% of the tail",
        left, above_at - 0.72, 0.165, first,
    )
    view.words("behind the first vertebra. The middle of a hollow end lies inside the hollow, so a gap is", left, above_at - 0.94, 0.165, first)
    view.words(f"not a thickness of cartilage. {series['chevrons']} chevrons, each drawn with the vertebra behind its joint.", left, above_at - 1.16, 0.165, first)
    for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
        view.words(credit, left, above_at - 1.48 - 0.17 * k, 0.115, first, SOFT)
    for thing in bpy.data.objects:
        if thing.name in everything and thing.users_collection[0] is not first:
            thing.hide_render = True
    view.only(first)
    box = (left - 0.15, 1.72, above_at - 2.05, 2.35)
    width = 1600
    height = 2 * round(width * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(args.out / "joints.png", view.side_camera("First", *box, width, height), width, height, args.publish / "joints.webp" if args.publish else None)

    # The second picture: eight vertebrae alone, the patches taken as the ends of their centra coloured.
    second = view.group("Ends")
    wide, tall = 2.3, 1.72
    with np.load(args.shapes, allow_pickle=False) as data:
        for k, number in enumerate(SHOWN):
            name = f"vertebra_{number}"
            points, faces = data[f"{name}.points"], data[f"{name}.faces"]
            front, back = data[f"{name}.front"], data[f"{name}.back"]
            plain = np.setdiff1d(np.arange(len(faces)), np.concatenate([front, back]))
            middle = (points.min(axis=0) + points.max(axis=0)) / 2
            scale = 0.92 / float((points.max(axis=0) - points.min(axis=0)).max())
            x0, z0 = (k % 4) * wide, -(k // 4) * tall
            for side, spin in enumerate((-55.0, 55.0)):
                placed = (points - middle) @ turned(spin, 14.0).T * scale + np.array([x0 + 0.55 + 1.08 * side, z0 + 0.62, 0.0])
                for part, colour in ((plain, BONE), (front, RED), (back, BLUE)):
                    view.solid(f"{name} {side}", placed, faces[part], colour, second)
            row = table["vertebrae"][number - 1]
            view.words(f"vertebra {number}", x0, z0 + 1.36, 0.15, second)
            view.words(f"centrum {100 * row[8]:.1f} cm between its ends", x0, z0 + 1.19, 0.105, second, SOFT)
    top = 1.75
    view.words("The two ends of each centrum, as found on the scan", 0.0, top + 0.62, 0.27, second)
    view.words("An end is the largest patch of a vertebra's surface that faces along the tail. Eight of the 41, each drawn alone", 0.0, top + 0.34, 0.145, second, SOFT)
    view.words("at its own size, from in front and from behind.", 0.0, top + 0.15, 0.145, second, SOFT)
    bottom = -tall - 0.1
    for k, (colour, said) in enumerate(((RED, "front end, towards the hip"), (BLUE, "back end, towards the tip"))):
        view.bar("Key", 3.4 * k, 3.4 * k + 0.2, bottom - 0.02, bottom + 0.14, -3.0, colour, second)
        view.words(said, 3.4 * k + 0.3, bottom, 0.15, second)
    steady = table["steady"]
    moved = max(one["farthest_share_of_radius"] for one in steady.values())
    view.words(
        f"A triangle faces along the tail within {table['rule']['facing_deg']:.0f}°. With {' or '.join(f'{float(other):.0f}°' for other in steady)} no joint moves by more than {100 * moved:.0f}% of the radius of its smaller end.",
        0.0, bottom - 0.3, 0.13, second, SOFT,
    )
    for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
        view.words(credit, 0.0, bottom - 0.55 - 0.16 * k, 0.105, second, SOFT)
    view.only(second)
    box = (-0.2, 4 * wide - 0.1, bottom - 1.05, top + 1.05)
    height = 2 * round(width * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(args.out / "ends.png", view.side_camera("Second", *box, width, height), width, height, args.publish / "ends.webp" if args.publish else None)

    # The third picture: every joint turned by the same small angle, over the tail as it lies.
    third = view.group("Bent")
    above_at, side_at = 3.2, -1.75
    cast(rest, tone, third, ABOVE, above_at)
    cast(rest, tone, third, None, side_at)
    home = tip(tail, last)
    swung = {}
    for turn, where, lift in (("side", ABOVE, above_at), ("down", None, side_at)):
        for sign, colour in ((1.0, HIGH), (-1.0, LOW)):
            set_to(tail, numbers, {name: sign * EACH for name in numbers if name.endswith(turn)})
            cast(stood(moving), colour, third, where, lift)
            swung[turn, sign] = tip(tail, last) - home
    set_to(tail, numbers, {})
    aside, down = abs(float(swung["side", 1.0][2])), abs(float(swung["down", 1.0][1]))
    view.words(f"Every joint turned by the same {EACH:g}°", left, above_at + 3.22, 0.3, third)
    view.words("What the armature does. Not a range of motion: how far a joint could turn is not measured.", left, above_at + 2.9, 0.165, third, SOFT)
    view.words(f"from above · the animal's left is up · the tip swings {aside:.2f} m each way", left, above_at + 2.5, 0.165, third)
    view.words(f"from the right side · the tip drops {down:.2f} m and rises {abs(float(swung['down', -1.0][1])):.2f} m", left, side_at + 2.55, 0.165, third)
    keys = (
        (above_at + 2.2, ((HIGH, f"{EACH:g}° to the animal's right at each joint"), (BONE, "as it lies"), (LOW, f"{EACH:g}° to its left"))),
        (side_at + 2.25, ((HIGH, f"{EACH:g}° down at each joint"), (BONE, "as it lies"), (LOW, f"{EACH:g}° up"))),
    )
    for z, row in keys:
        x = left
        for colour, said in row:
            view.bar("Key", x, x + 0.2, z - 0.02, z + 0.14, -3.0, colour, third)
            view.words(said, x + 0.3, z, 0.15, third, SOFT)
            x += 0.5 + 0.085 * len(said)
    foot = side_at - 2.25
    agreed = "none more than a hundredth of a millimetre" if worst < 1e-5 else f"the farthest {1000 * worst:.2g} mm"
    view.words(f"{check['bones']} bones turned by {check['numbers']} numbers, three to a joint. In the reopened file, at {tried} poses,", left, foot, 0.15, third)
    view.words(f"every corner of every bone lies where the joints put it, {agreed}.", left, foot - 0.2, 0.15, third)
    for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
        view.words(credit, left, foot - 0.5 - 0.17 * k, 0.115, third, SOFT)
    view.only(third)
    box = (left - 0.15, 1.72, foot - 1.05, above_at + 3.7)
    wide_px = 1400
    height = 2 * round(wide_px * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(args.out / "bent.png", view.side_camera("Third", *box, wide_px, height), wide_px, height, args.publish / "bent.webp" if args.publish else None)
    pictures = [str(args.out / name) for name in ("joints.png", "ends.png", "bent.png")]
    if not args.film:
        print(json.dumps({"pictures": pictures}))
        return

    # The film: the same bends, worked out by the armature's drivers frame by frame, then one joint alone.
    for thing in bpy.data.objects:
        if thing.name in everything:
            thing.hide_render = False
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    across, aim = 8.9, -2.35
    half = across / 2
    cameras = {}
    for from_above in (True, False):
        shot = view.group("Film from above" if from_above else "Film from the side")
        data = bpy.data.cameras.new(shot.name)
        data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", across, 0.1, 200.0
        camera = bpy.data.objects.new(shot.name, data)
        camera.location = (aim, 0.0, 60.0) if from_above else (aim, -60.0, 0.15)
        camera.rotation_euler = (0, 0, 0) if from_above else (math.radians(90), 0, 0)
        shot.objects.link(camera)
        title = view.caption("", camera, -half * 0.93, half * 0.88, across * 0.03, shot)
        now = view.caption("", camera, -half * 0.93, half * 0.785, across * 0.03, shot, RED)
        view.caption("What the armature does · not a range of motion, and not a gait", camera, -half * 0.93, half * 0.70, across * 0.0215, shot, SOFT)
        view.caption("from above · the animal's left is up" if from_above else "from the right side", camera, -half * 0.93, half * 0.63, across * 0.0215, shot, SOFT)
        for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
            view.caption(credit, camera, -half * 0.93, -half * (0.84 + 0.045 * k), across * 0.0135, shot, SOFT)
        cameras[from_above] = (shot, camera, title, now)
    mark = view.ball("The joint turned alone", (float(centres[ALONE - 1][0]), -float(centres[ALONE - 1][2]), 4.0), 0.06, RED, cameras[True][0])
    each = round(args.seconds * FPS)
    parts = (
        (True, [name for name in numbers if name.endswith("side")], EACH, f"Every joint turned to the side, to {EACH:g}° each way", "to the animal's right", "to its left"),
        (False, [name for name in numbers if name.endswith("down")], EACH, f"Every joint turned down and up, to {EACH:g}° each way", "down", "up"),
        (True, [f"joint_{ALONE}_side"], float(rig["rig"]["allow_deg"]), f"Joint {ALONE} alone, through the {rig['rig']['allow_deg']:g}° it is allowed for trying", "to the animal's right", "to its left"),
    )
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    count = 0
    for index, (from_above, names, most, said, one_way, other_way) in enumerate(parts):
        shot, camera, title, now = cameras[from_above]
        view.only(shot)
        scene.camera = camera
        title.data.body = said
        mark.hide_render = index != 2
        for step in range(each):
            # From rest to one end, to the other and back, at one rate throughout.
            part = 4.0 * step / (each - 1)
            value = most * (part if part <= 1 else 2 - part if part <= 3 else part - 4)
            set_to(tail, numbers, {name: value for name in names})
            moved_ = tip(tail, last) - home
            far = float(moved_[2]) if from_above else -float(moved_[1])
            way = one_way if value >= 0 else other_way
            now.data.body = f"now {abs(value):.2f}° {way} · the tip {abs(far):.2f} m {way}"
            count += 1
            scene.render.filepath = str(frames / f"{count:04d}.png")
            bpy.ops.render.render(write_still=True)
    set_to(tail, numbers, {})
    film = args.out / "tail.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%04d.png"), "-frames:v", str(count),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(film)],
        check=True,
    )
    print(json.dumps({"pictures": pictures, "film": str(film), "frames": count}))


if __name__ == "__main__":
    main()
