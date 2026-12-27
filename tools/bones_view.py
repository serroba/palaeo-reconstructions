"""Draw the bones `tools/bones_inventory.py` placed: two pictures and, with --film, a short film.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_view.py -- --bones build/bones/v1/bones.npz --hulls hulls.npz

The first picture shows what the two deposits hold, each as its authors
placed it and both at one scale: the hip and tail of one specimen from the
side, and the pelvis and hind legs of another from the side and from the
front. The second sets the published leg, with its joint centres marked,
beside the hulls the refits use, with the joints the first refit's rule
gave them, level at the ankle.

The film turns once round the leg, then swings to either side of the hip
and tail and back, since a tail seen end on shows little. Nothing in it
moves but the camera.

Every number written on a picture is read from the saved table, and the run
fails if the bones handed to it are not the ones the table counts. Nothing
is saved but the pictures. The film needs ffmpeg.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v1" / "bones.json"
BONE = (0.86, 0.82, 0.72, 1.0)
PALE = (0.93, 0.91, 0.86, 1.0)
CHEVRON = (0.70, 0.66, 0.58, 1.0)
HULL = (0.62, 0.70, 0.80, 1.0)
INK = (0.10, 0.11, 0.13, 1.0)
SOFT = (0.36, 0.38, 0.42, 1.0)
RED = (0.80, 0.16, 0.14, 1.0)
BLUE = (0.13, 0.34, 0.72, 1.0)
PAPER = (0.945, 0.95, 0.955)
LEG_CREDIT = "Leg: Hutchinson et al., figshare 4982492, CC BY 4.0 by its DOI record"
TAIL_CREDIT = "Hip and tail: van Bijlert et al. 2021, figshare 14387081, CC BY 4.0"
HULL_CREDIT = "Hulls: Dempsey 2025, CC BY 4.0"
OWN = "Drawn here, nothing fitted · not reviewed by a specialist"
# Each picture credits what it shows.
BOTH = (f"{LEG_CREDIT} · {TAIL_CREDIT}", OWN)
BESIDE = (f"{LEG_CREDIT} · {HULL_CREDIT}", OWN)
FPS = 24


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bones", type=Path, required=True, help="bones.npz from tools/bones_inventory.py --build")
    parser.add_argument("--hulls", type=Path, required=True, help="hulls.npz from tools/bodyvolume/lengths.py --build")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v1" / "views")
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--seconds", type=float, default=7.0, help="how long each turn of the film takes")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def blender(points: np.ndarray) -> np.ndarray:
    """Points with X forward, Y up and Z to the right, in Blender's axes: X forward, Z up, Y to the left."""
    return np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)


def solid(name: str, points: np.ndarray, faces: np.ndarray, colour, into) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(blender(points).tolist(), [], faces.astype(int).tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    thing = bpy.data.objects.new(name, mesh)
    thing.color = colour
    into.objects.link(thing)
    return thing


def group(name: str) -> bpy.types.Collection:
    made = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(made)
    return made


def ball(name: str, at, radius: float, colour, into) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    rings, around = 12, 24
    points = [(0.0, 0.0, radius)]
    for ring in range(1, rings):
        polar = math.pi * ring / rings
        points += [
            (radius * math.sin(polar) * math.cos(2 * math.pi * k / around), radius * math.sin(polar) * math.sin(2 * math.pi * k / around), radius * math.cos(polar))
            for k in range(around)
        ]
    points.append((0.0, 0.0, -radius))
    faces = [(0, 1 + k, 1 + (k + 1) % around) for k in range(around)]
    for ring in range(rings - 2):
        a, b = 1 + ring * around, 1 + (ring + 1) * around
        faces += [(a + k, b + k, b + (k + 1) % around, a + (k + 1) % around) for k in range(around)]
    last, a = len(points) - 1, 1 + (rings - 2) * around
    faces += [(last, a + (k + 1) % around, a + k) for k in range(around)]
    mesh.from_pydata(points, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    thing = bpy.data.objects.new(name, mesh)
    thing.location = at
    thing.color = colour
    into.objects.link(thing)
    return thing


def bar(name: str, x0: float, x1: float, z0: float, z1: float, y: float, colour, into) -> bpy.types.Object:
    """A flat strip facing the side camera."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [], [(0, 1, 2, 3)])
    thing = bpy.data.objects.new(name, mesh)
    thing.color = colour
    into.objects.link(thing)
    return thing


def words(text: str, x: float, z: float, size: float, into, colour=INK, align: str = "LEFT", y: float = -3.0) -> bpy.types.Object:
    """A line of text standing upright, facing the side camera."""
    curve = bpy.data.curves.new("Words", "FONT")
    curve.body, curve.size, curve.align_x = text, size, align
    thing = bpy.data.objects.new("Words", curve)
    thing.location, thing.rotation_euler = (x, y, z), (math.radians(90), 0, 0)
    thing.color = colour
    into.objects.link(thing)
    return thing


def caption(text: str, camera, x: float, y: float, size: float, into, colour=INK) -> bpy.types.Object:
    """A line of text that stays in front of a camera with no perspective."""
    curve = bpy.data.curves.new("Caption", "FONT")
    curve.body, curve.size = text, size
    thing = bpy.data.objects.new("Caption", curve)
    thing.parent, thing.location, thing.color = camera, (x, y, -1.0), colour
    into.objects.link(thing)
    return thing


def side_camera(name: str, x0: float, x1: float, z0: float, z1: float, width: int, height: int) -> bpy.types.Object:
    """A camera with no perspective on the animal's right side, framing a box of the picture plane."""
    data = bpy.data.cameras.new(name)
    data.type, data.clip_start, data.clip_end = "ORTHO", 0.1, 200.0
    # The scale is the picture's longer side.
    wide, tall = x1 - x0, z1 - z0
    data.ortho_scale = max(wide, tall * width / height) if width >= height else max(tall, wide * height / width)
    camera = bpy.data.objects.new(name, data)
    camera.location, camera.rotation_euler = ((x0 + x1) / 2, -60.0, (z0 + z1) / 2), (math.radians(90), 0, 0)
    bpy.context.scene.collection.objects.link(camera)
    return camera


def only(*shown) -> None:
    """Draw the given collections and no other."""
    for one in bpy.context.scene.collection.children:
        one.hide_render = one not in shown


def draw(path: Path, camera, width: int, height: int, webp: Path | None = None) -> None:
    scene = bpy.context.scene
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    if webp is not None:
        scene.render.image_settings.file_format = "WEBP"
        scene.render.image_settings.quality = 90
        scene.render.filepath = str(webp)
        bpy.ops.render.render(write_still=True)
        scene.render.image_settings.file_format = "PNG"


def studio() -> bpy.types.Scene:
    """Set the scene to draw plain solids on paper, each in its object's colour."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light, scene.display.shading.color_type = "STUDIO", "OBJECT"
    scene.display.shading.show_cavity, scene.display.shading.cavity_type = True, "BOTH"
    scene.display.shading.show_shadows = False
    scene.display.render_aa = "16"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Paper")
    scene.world.color = PAPER
    scene.render.film_transparent = False
    return scene


def main() -> None:
    args = arguments()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    held = np.load(args.bones)
    hulls = np.load(args.hulls)
    leg, tail, beside = table["leg"], table["tail"], table["beside"]
    counted = {kind: len({name.split(".")[2] for name in held.files if name.startswith(f"tail.{kind}.")}) for kind in ("vertebra", "chevron")}
    if counted != {"vertebra": tail["vertebrae"], "chevron": tail["chevrons"]}:
        raise SystemExit(f"bones view: the bones handed over are not the table's: {counted}")
    legs = sorted(name.split(".points")[0][4:] for name in held.files if name.startswith("leg.") and name.endswith(".points"))
    if len(legs) != sum(one["kind"] == "bone" and one["segment"] is not None for one in leg["bone_files"].values()):
        raise SystemExit("bones view: the leg's bones are not the table's")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = studio()
    args.out.mkdir(parents=True, exist_ok=True)

    centres = {name[7:]: held[name] for name in held.files if name.startswith("centre.")}
    right = [name for name in legs if not name.endswith("_L.asc") and "_L" not in name]

    def leg_in(into, names, shift=(0.0, 0.0, 0.0), turned: float = 0.0, colour=BONE) -> None:
        for name in names:
            thing = solid(name, held[f"leg.{name}.points"], held[f"leg.{name}.faces"], colour, into)
            thing.location, thing.rotation_euler = shift, (0, 0, turned)

    def tail_in(into, shift) -> None:
        for kind, colour in (("hip", PALE), ("vertebra", BONE), ("chevron", CHEVRON)):
            for name in sorted(n for n in held.files if n.startswith(f"tail.{kind}.") and n.endswith(".points")):
                thing = solid(name, held[name], held[name.replace(".points", ".faces")], colour, into)
                thing.location = shift

    # The first picture: what the two deposits hold.
    first = group("Deposits")
    front_of_hip = max(float(held[name][:, 0].max()) for name in held.files if name.startswith("tail.hip.") and name.endswith(".points"))
    tail_in(first, (3.0 - front_of_hip, 0.0, 4.75))
    leg_in(first, legs, shift=(3.0, 0.0, 0.0))
    # The same leg again, turned to face the camera.
    hip_x = float(centres["hip"][0])
    for name in legs:
        thing = solid(name + ".front", held[f"leg.{name}.points"] - (hip_x, 0, 0), held[f"leg.{name}.faces"], BONE, first)
        thing.location, thing.rotation_euler = (-0.2, 0.0, 0.0), (0, 0, math.radians(-90))
    bar("Ground", -4.9, 3.5, -0.012, 0.0, 2.0, SOFT, first)
    bar("Metre", -4.5, -3.5, 0.50, 0.53, -3.0, INK, first)
    words("1 m", -4.5, 0.60, 0.16, first)
    series = tail["series"]
    words(f"Hip and tail of RGM.792000: {tail['vertebrae']} vertebrae and {tail['chevrons']} chevrons, each a separate bone", -4.7, 5.95, 0.20, first)
    words(f"The tip lies {series['tip_behind_front_of_hip_part']:.2f} m behind the front of the hip part · van Bijlert et al. 2021", -4.7, 5.68, 0.15, first, SOFT)
    words("Pelvis and hind legs of MOR 555", -4.7, 3.55, 0.20, first)
    words(f"{len(legs)} bone meshes and a joint file · Hutchinson et al. 2005", -4.7, 3.28, 0.15, first, SOFT)
    words("from the front", -0.2, -0.36, 0.15, first, SOFT, "CENTER")
    words(f"hips {beside['hips_apart']['model']:.2f} m apart", -0.2, -0.58, 0.15, first, SOFT, "CENTER")
    words("from the side", 2.3, -0.36, 0.15, first, SOFT, "CENTER")
    words(f"hip {leg['joint_to_joint']['hip_above_ground']:.2f} m up", 2.3, -0.58, 0.15, first, SOFT, "CENTER")
    words("Each as its authors placed it, in its own frame, at one scale. Nothing is fitted.", -4.7, -0.95, 0.13, first, SOFT)
    for k, line in enumerate(BOTH):
        words(line, -4.7, -1.17 - 0.14 * k, 0.085, first, SOFT)
    only(first)
    draw(args.out / "deposits.png", side_camera("First", -4.95, 3.55, -1.5, 6.3, 1800, 1620), 1800, 1620, args.publish / "deposits.webp" if args.publish else None)

    # The second picture: the published joints beside the rule's.
    second = group("Joints")
    leg_in(second, [name for name in right if name != "toe3.asc"] + ["toe3.asc"])
    marks = {"hip": centres["hip"], "knee": centres["knee"], "ankle": centres["ankle"], "toe base": centres["mtp"]}
    for name, at in marks.items():
        ball(f"Centre {name}", (float(at[0]), -4.0, float(at[1])), 0.045, RED, second)
    saved = json.loads((ROOT / "species" / "tyrannosaurus-rex" / "reviews" / "refit-v1" / "skeleton.json").read_text(encoding="utf-8"))["joints"]
    lift = float(centres["ankle"][1]) - saved["ankle"][1]
    across = 2.15 - saved["hip"][0] + float(centres["hip"][0])
    for name in sorted(n for n in hulls.files if n.endswith(".points") and n.split(".")[0] in ("Thigh", "Shank", "MT", "Pes")):
        thing = solid(name, hulls[name], hulls[name.replace(".points", ".faces")], HULL, second)
        thing.location = (across, 0.0, lift)
    for name, key in (("hip", "hip"), ("knee", "knee"), ("ankle", "ankle"), ("toe base", "toe_base")):
        ball(f"Rule {name}", (saved[key][0] + across, -4.0, saved[key][1] + lift), 0.045, BLUE, second)
    left_x, right_x = float(centres["hip"][0]), saved["hip"][0] + across
    for name in ("hip", "knee", "ankle"):
        level = float(marks[name][1])
        bar(f"Level {name}", left_x - 1.15, right_x + 1.0, level - 0.004, level + 0.004, -3.5, SOFT, second)
        words(name, left_x - 1.15, level + 0.04, 0.11, second, SOFT, y=-3.6)
    j, h = leg["joint_to_joint"], beside
    for name, top, bottom in (("thigh", "hip", "knee"), ("shank", "knee", "ankle"), ("metatarsus", "ankle", "toe base")):
        middle = float(marks[top][1] + marks[bottom][1]) / 2
        words(f"{j[name]:.2f} m", left_x + 0.9, middle, 0.15, second, RED, "CENTER", y=-3.6)
        key = {"thigh": "hip", "shank": "knee", "metatarsus": "ankle"}[name], {"thigh": "knee", "shank": "ankle", "metatarsus": "toe_base"}[name]
        words(f"{h[name]['hulls']:.2f} m", right_x + 0.62, (saved[key[0]][1] + saved[key[1]][1]) / 2 + lift, 0.15, second, BLUE, "CENTER", y=-3.6)
    words("Published joint centres", left_x, 4.48, 0.17, second, RED, "CENTER")
    words("MOR 555, Hutchinson et al. 2005", left_x, 4.26, 0.12, second, SOFT, "CENTER")
    words("The refits' joints", right_x, 4.48, 0.17, second, BLUE, "CENTER")
    words("by the first refit's rule on the hulls", right_x, 4.26, 0.12, second, SOFT, "CENTER")
    low = beside["shank"]["joint_to_joint"] - beside["shank"]["hulls"]
    high = beside["hip_to_ankle"]["hulls"] - beside["hip_to_ankle"]["joint_to_joint"]
    foot = left_x - 1.15
    words(f"Set level at the ankle, the rule's knee lies {100 * low:.1f} cm below the published one and its hip {100 * high:.1f} cm above.", foot, -0.98, 0.105, second)
    words("The hulls' toes hang straight down. The model's lie flat.", foot, -1.15, 0.095, second, SOFT)
    for k, line in enumerate(BESIDE):
        words(line, foot, -1.30 - 0.10 * k, 0.062, second, SOFT)
    only(second)
    draw(args.out / "joints.png", side_camera("Second", foot - 0.1, right_x + 1.15, -1.55, 4.8, 1500, 1620), 1500, 1620, args.publish / "joints.webp" if args.publish else None)

    if not args.film:
        print(json.dumps({"pictures": [str(args.out / "deposits.png"), str(args.out / "joints.png")]}))
        return

    # The film: once round the leg, once round the hip and tail.
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("*.png"):
        old.unlink()
    turn = round(args.seconds * FPS)
    shots = []
    # How far round the camera stands at each part of a shot: once round the leg, and to either side of the tail and back.
    round_once = lambda part: 2 * math.pi * part
    to_and_fro = lambda part: math.radians(65) * math.sin(2 * math.pi * part)
    for label, about, across_view, fill, lines, swing in (
        ("leg", (float(centres["hip"][0]) - 0.1, 0.09, 1.85), 5.6, lambda into: leg_in(into, legs),
         ("Pelvis and hind legs of MOR 555, as its authors placed them", "Every joint coordinate at zero · only the camera moves"), round_once),
        ("tail", (front_of_hip - 3.8, 0.0, 0.25), 8.6, lambda into: tail_in(into, (0.0, 0.0, 0.0)),
         (f"Hip and tail of RGM.792000: {tail['vertebrae']} vertebrae and {tail['chevrons']} chevrons", "Each bone a separate surface, as scanned · only the camera moves"), to_and_fro),
    ):
        shot = group(f"Film {label}")
        fill(shot)
        pivot = bpy.data.objects.new(f"Pivot {label}", None)
        pivot.location, pivot.rotation_euler = about, (math.radians(-10), 0, 0)
        scene.collection.objects.link(pivot)
        data = bpy.data.cameras.new(f"Round {label}")
        data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", across_view, 0.1, 200.0
        camera = bpy.data.objects.new(f"Round {label}", data)
        camera.parent, camera.location, camera.rotation_euler = pivot, (0.0, -60.0, 0.0), (math.radians(90), 0, 0)
        shot.objects.link(camera)
        half = across_view / 2
        caption(lines[0], camera, -half * 0.93, half * 0.88, across_view * 0.030, shot)
        caption(lines[1], camera, -half * 0.93, half * 0.80, across_view * 0.022, shot, SOFT)
        for k, line in enumerate(BOTH):
            caption(line, camera, -half * 0.93, -half * (0.90 + 0.045 * k), across_view * 0.0125, shot, SOFT)
        shots.append((shot, pivot, camera, swing))
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    count = 0
    for shot, pivot, camera, swing in shots:
        only(shot)
        scene.camera = camera
        for step in range(turn):
            pivot.rotation_euler = (math.radians(-10), 0, swing(step / turn))
            count += 1
            scene.render.filepath = str(frames / f"{count:04d}.png")
            bpy.ops.render.render(write_still=True)
    film = args.out / "bones.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(film)],
        check=True,
    )
    print(json.dumps({"film": str(film), "frames": count}))


if __name__ == "__main__":
    main()
