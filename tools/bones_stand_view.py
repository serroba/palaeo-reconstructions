"""Draw the standing poses `tools/bones_stand_play.py` saved: two pictures and, with --film, a film of the pelvis moving over planted feet.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_stand_view.py -- --publish docs/bones/v3 --film

The saved file is opened as it is, with scripts off, and nothing in it is
changed or saved. Every pose drawn is a frame of that file: the frame is
set, Blender works the bones out, and what is drawn is where the bone
meshes then stand.

The first picture is the poses the table names, each from the side or from
the front, with the places the feet are planted marked. The second is the
map of where the hips can go, drawn to scale behind the legs.

The film plays the file's own frames from the side and from the front at
once. It shows a pelvis moved by hand over two feet that do not move. It is
not a gait, and no pose in it was measured.

Every number written on a picture is read from the saved tables. The film
needs ffmpeg.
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
from bones_rig_view import ARMATURE, cast, degrees, stood
from bones_view import BONE, FPS, INK, LEG_CREDIT, PALE, RED, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v3" / "stand.json"
PLAYED = ROOT / "docs" / "bones" / "v3" / "played.json"
BLEND = ROOT / "build" / "bones" / "v3" / "stand.blend"
OWN = "Poses solved here from the published joints and ranges · geometry only · not reviewed by a specialist"
# The joints that fold a leg, and the ones that take it out of its plane, as they are said on a picture.
FOLD = {"hip_extension": "hip", "knee_angle": "knee", "ankle_angle": "ankle", "mtp_angle": "toe base"}
SIDEWAYS = {"toe_roll": "toe roll", "knee_varus": "knee varus", "hip_abduction": "hip abduction", "hip_rotation": "hip rotation"}
# The poses of the first picture: its name in the table, whether it is seen from the front, and what is said of it.
PANELS = (
    ("rest", False, "As the file rests it"),
    ("folded", False, "Folded: nearest the middle of the folding ranges"),
    ("nearest_rest", False, "The same hips, nearest rest"),
    ("low", False, "Low"),
    ("forward", False, "Hips forward"),
    ("back", False, "Hips back"),
    ("right", True, "Hips to its right, from the front"),
    ("left", True, "Hips to its left, from the front"),
)


def paint(colour: str) -> tuple[float, float, float, float]:
    """A colour written as it is to be seen, as the numbers Blender wants: it stores a colour before the screen's curve is applied."""
    seen = [int(colour[k : k + 2], 16) / 255 for k in (1, 3, 5)]
    stored = [part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in seen]
    return (stored[0], stored[1], stored[2], 1.0)


# The colours of the map: found in the leg's own plane, and found only out of it. They are drawn without shading, so they are seen as written.
IN_PLANE, OUT_OF_PLANE = paint("#257de0"), paint("#f47230")
PLATE = (*view.PAPER, 1.0)
# The legs behind the map, as a quiet shape: the near leg and the pelvis, and the far leg.
NEAR, FAR = paint("#cbc2b0"), paint("#e3ded3")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--blend", type=Path, default=BLEND, help="the file tools/bones_stand_play.py saved")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--played", type=Path, default=PLAYED)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v3" / "views")
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def metres(value: float, places: int = 2) -> str:
    return f"{value:.{places}f}".replace("-", "−")


def slab(name: str, x0: float, x1: float, y0: float, y1: float, thick: float, colour: Any, into: Any) -> Any:
    """A flat piece of ground whose top is at no height, seen as a line from the side and from the front."""
    mesh = bpy.data.meshes.new(name)
    corners = [(x, y, z) for z in (-thick, 0.0) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    mesh.from_pydata(corners, [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    thing = bpy.data.objects.new(name, mesh)
    thing.color = colour
    into.objects.link(thing)
    return thing


def angles(values: dict[str, float], said: dict[str, str], left: bool = False) -> str:
    return " · ".join(f"{word} {degrees(values[name + ('_L' if left else '')])}" for name, word in said.items())


def main() -> None:
    args = arguments()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    played = json.loads(args.played.read_text(encoding="utf-8"))["played"]
    bpy.ops.wm.open_mainfile(filepath=str(args.blend), use_scripts=False)
    legs, scene = bpy.data.objects[ARMATURE], bpy.context.scene
    everything = [thing.name for thing in bpy.data.objects if thing.type == "MESH"]
    if scene.frame_end != played["frames"] or len(everything) != played["meshes"] or played["film"][1] != table["film"]["frames"]:
        raise SystemExit("bones stand view: the file handed over is not the one the tables describe")
    view.studio()
    args.out.mkdir(parents=True, exist_ok=True)
    moved = table["stance"]["moved"]
    hip = np.array(table["stance"]["rests_at"])
    feet = [np.array(at) for at in table["stance"]["planted"].values()]
    # Between the feet, in Blender's axes: the model's right is Blender's −Y.
    middle = -float(np.mean([at[2] for at in feet]))
    left = [name for name in everything if bpy.data.objects[name].parent_bone.endswith("_L")]
    right = [name for name in everything if name not in left]
    poses, own, reach, edges, film = table["poses"], table["own_height"], table["reach"], table["edges"], table["film"]
    check = played["worst_m"]
    kept = f"{1e6 * check['planted']:.1f} micrometres" if check["planted"] >= 5e-8 else "a tenth of a micrometre"

    def at_frame(frame: int) -> None:
        scene.frame_set(frame)
        bpy.context.view_layer.update()

    # The first picture: the named poses, two to a row.
    first = view.group("Poses")
    wide, tall, centre = 6.4, 5.4, -0.6
    for k, (name, facing, said) in enumerate(PANELS):
        one = poses[name]
        shift = np.array([(k % 2) * wide, 0.0, -(k // 2) * tall])
        about = np.array([centre, middle, 0.0])
        at_frame(played["poses"][name])
        shapes = stood(everything)
        cast({part: shapes[part] for part in left}, PALE, first, about, shift, facing)
        cast({part: shapes[part] for part in right}, BONE, first, about, shift, facing)
        x0, z0 = float(shift[0]) + centre, float(shift[2])
        view.bar("Ground", x0 - (1.6 if facing else 2.7), x0 + (1.6 if facing else 2.7), -0.02, 0.0, 2.0, SOFT, first).location = (0.0, 0.0, z0)
        for foot in feet:
            across = x0 + (-foot[2] - middle) if facing else float(shift[0]) + foot[0]
            view.ball("Planted", (across, -4.0, z0), 0.05, RED, first)
        view.words(said, x0 - 2.95, z0 + 4.62, 0.21, first)
        height, ahead, aside = hip[1] + one["by"][1], one["by"][0], one["by"][2]
        where = f"hips {metres(height)} m up"
        if abs(ahead) > 0.005:
            where += f" · {metres(abs(ahead))} m {'forward' if ahead > 0 else 'back'}"
        if abs(aside) > 0.005:
            where += f" · {metres(abs(aside))} m to its {'right' if aside > 0 else 'left'}"
        view.words(where, x0 - 2.95, z0 + 4.36, 0.15, first, SOFT)
        if facing:
            view.words("right leg: " + angles(one["values"], SIDEWAYS), x0 - 2.95, z0 + 4.14, 0.125, first, SOFT)
            view.words("left leg: " + angles(one["values"], SIDEWAYS, True), x0 - 2.95, z0 + 3.94, 0.125, first, SOFT)
        else:
            view.words(angles(one["values"], FOLD), x0 - 2.95, z0 + 4.14, 0.15, first, SOFT)
    rows = math.ceil(len(PANELS) / 2)
    edge, top, bottom = centre - 3.05, 5.0, -(rows - 1) * tall - 0.45
    view.words("The published leg on two planted feet", edge, top + 0.72, 0.34, first)
    view.words("The pelvis is put somewhere and each leg takes the pose, inside the published ranges, that keeps its foot where it is planted.", edge, top + 0.40, 0.165, first, SOFT)
    view.words(f"Red marks where the feet are planted. In the saved file, reopened, both stay within {kept} of there through {played['frames']} frames.", edge, top + 0.17, 0.165, first, SOFT)
    said = (
        "Many poses hold the same feet, so a rule has to choose. The second and third panels have the same hips: one rule folds the knee forward, the other bends it back to its end.",
        "Geometry only. Nothing here weighs the animal or asks whether a pose would keep it up, and no pose was measured.",
        LEG_CREDIT,
        OWN,
    )
    for k, line in enumerate(said):
        view.words(line, edge, bottom - 0.24 * k, 0.15 if k < 2 else 0.125, first, INK if k < 2 else SOFT)
    for name in everything:
        bpy.data.objects[name].hide_render = True
    view.only(first)
    box = (edge - 0.25, edge - 0.25 + 2 * wide + 0.3, bottom - 0.95, top + 1.25)
    width = 1500
    height = 2 * round(width * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(args.out / "stand.png", view.side_camera("First", *box, width, height), width, height, args.publish / "stand.webp" if args.publish else None)

    # The second picture: where the hips can go, to scale over the legs. It is drawn without shading, so that each colour is seen as written:
    # no light, and of the two ways of marking hollows only the one that follows a surface's creases, since the other brightens anything in the open.
    second = view.group("Reach")
    scene.display.shading.light, scene.display.shading.cavity_type = "FLAT", "SCREEN"
    cell = reach["cell_m"]
    nothing = np.zeros(3)
    at_frame(played["poses"]["folded"])
    shapes = stood(everything)
    cast({part: shapes[part] for part in left}, FAR, second, nothing, nothing, False)
    cast({part: shapes[part] for part in right}, NEAR, second, nothing, nothing, False)
    # Each place is a small square in front of the bones, so that neither hides the other.
    for down, row in enumerate(reach["rows"]):
        for along, mark in enumerate(row):
            if mark == ".":
                continue
            x, z = hip[0] + (reach["across"][0] + along) * cell, hip[1] + (reach["high"][1] - down) * cell
            half = 0.3 * cell
            view.bar("Place", x - half, x + half, z - half, z + half, -3.0, IN_PLANE if mark == "#" else OUT_OF_PLANE, second)
    span = (hip[0] + reach["across"][0] * cell, hip[0] + reach["across"][1] * cell)
    view.bar("Ground", span[0] - 0.2, span[1] + 0.2, -0.02, 0.0, 1.9, SOFT, second)
    for foot in feet:
        view.ball("Planted", (float(foot[0]), -4.0, 0.0), 0.05, RED, second)
    for label, drop, wide_m in (("hips as the file rests them", 0.0, 1.62), ("hips of the legs drawn, folded", own["drop_m"], 1.78)):
        x, z = float(hip[0]), float(hip[1]) - drop
        view.ball("Hips", (x, -4.0, z), 0.05, INK, second)
        view.bar("Plate", x + 0.09, x + 0.13 + wide_m, z - 0.035, z + 0.135, -4.1, PLATE, second)
        view.words(label, x + 0.12, z + 0.005, 0.125, second, INK, y=-4.2)
    left_edge, top = span[0] - 0.35, hip[1] + reach["high"][1] * cell + 0.2
    lowest = edges["down"]
    view.words("Where the hips can go with both feet planted", left_edge, top + 1.84, 0.3, second)
    for k, line in enumerate(
        (
            "Each square is a place for the hips, a tenth of a metre from the next, with the pelvis level",
            "and midway between the feet. It is drawn where a pose inside the published ranges was found",
            "that keeps both feet where they are planted, which the red mark shows.",
        )
    ):
        view.words(line, left_edge, top + 1.54 - 0.22 * k, 0.15, second, SOFT)
    for k, (colour, text) in enumerate(
        (
            (IN_PLANE, f"found with each leg in its own plane: {reach['held']['in_plane']} places"),
            (OUT_OF_PLANE, f"found only by taking a leg out of its plane: {reach['held']['every'] - reach['held']['in_plane']} more, along the inner rim"),
        )
    ):
        view.bar("Key", left_edge, left_edge + 0.13, top + 0.72 - 0.26 * k, top + 0.85 - 0.26 * k, -3.0, colour, second)
        view.words(text, left_edge + 0.25, top + 0.72 - 0.26 * k, 0.15, second)
    notes = (
        f"Straight down the hips go {metres(lowest['in_plane']['reached'])} m below rest in the leg's plane, and {metres(lowest['every']['reached'])} m out of it.",
        "A blank is a search that found no pose, not a proof that there is none.",
        "Geometry only. Balance is not considered, and most of these places would not keep the animal up.",
        LEG_CREDIT,
        OWN,
    )
    for k, line in enumerate(notes):
        view.words(line, left_edge, -0.42 - 0.24 * k, 0.15 if k < 3 else 0.125, second, INK if k < 3 else SOFT)
    view.only(second)
    box = (left_edge - 0.25, span[1] + 0.6, -0.42 - 0.24 * len(notes) - 0.05, top + 2.35)
    height = 2 * round(width * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(args.out / "reach.png", view.side_camera("Second", *box, width, height), width, height, args.publish / "reach.webp" if args.publish else None)
    scene.display.shading.light, scene.display.shading.cavity_type = "STUDIO", "BOTH"
    pictures = [str(args.out / "stand.png"), str(args.out / "reach.png")]
    if not args.film:
        print(json.dumps({"pictures": pictures}))
        return

    # The film: the file's own frames, from the side and from the front at once.
    for name in everything:
        bpy.data.objects[name].hide_render = False
    for name in left:
        bpy.data.objects[name].color = PALE
    tall_m, aim = 6.4, 2.05
    sizes = {False: (840, 720), True: (440, 720)}
    shots = {}
    for facing, (across_px, up_px) in sizes.items():
        shot = view.group("Film from the front" if facing else "Film from the side")
        data = bpy.data.cameras.new(shot.name)
        data.type, data.clip_start, data.clip_end = "ORTHO", 0.1, 200.0
        # The scale is the picture's longer side.
        half_wide = tall_m * across_px / up_px / 2
        data.ortho_scale = max(tall_m, 2 * half_wide)
        camera = bpy.data.objects.new(shot.name, data)
        camera.location = (60.0, middle, aim) if facing else (centre, -60.0, aim)
        camera.rotation_euler = (math.radians(90), 0, math.radians(90) if facing else 0)
        shot.objects.link(camera)
        half = tall_m / 2
        left_at = -half_wide * 0.93
        now = None
        if facing:
            view.caption("from the front", camera, left_at, half * 0.875, 0.2, shot, SOFT)
        else:
            view.caption("Both feet planted, the pelvis moved", camera, left_at, half * 0.875, 0.27, shot)
            now = view.caption("", camera, left_at, half * 0.755, 0.27, shot, RED)
            view.caption("Each frame is a pose solved inside the published ranges · balance is not considered · not a gait", camera, left_at, half * 0.665, 0.15, shot, SOFT)
            for k, credit in enumerate((LEG_CREDIT, OWN)):
                view.caption(credit, camera, left_at, -half * (0.87 + 0.06 * k), 0.105, shot, SOFT)
        for foot in feet:
            view.ball("Planted", (4.0, -float(foot[2]), 0.0) if facing else (float(foot[0]), -4.0, 0.0), 0.05, RED, shot)
        shots[facing] = (shot, camera, now, across_px, up_px)
    ground = view.group("Ground")
    slab("Ground", centre - 3.4, centre + 3.4, middle - 1.7, middle + 1.7, 0.03, SOFT, ground)
    # What is being done at each frame, from the stops of the table.
    doing = [film["stops"][0]["says"]]
    for stop in film["stops"][1:]:
        doing += [stop["says"]] * round(stop["seconds"] * film["fps"])
    if len(doing) != film["frames"]:
        raise SystemExit("bones stand view: the film's stops do not make up its frames")
    folders = {facing: args.out / ("front" if facing else "side") for facing in sizes}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.png"):
            old.unlink()
    scene.render.image_settings.file_format = "PNG"
    scene.display.render_aa = "8"
    for frame in range(1, film["frames"] + 1):
        at_frame(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        # To the millimetre first, so that a height the table gives as 3.225 m is not written one way here and another on the picture.
        up = round(float(legs.evaluated_get(graph).pose.bones[moved].head[2]), 3)
        for facing, (shot, camera, now, across_px, up_px) in shots.items():
            if now is not None:
                now.data.body = f"{doing[frame - 1]} · hips {metres(up)} m up"
            view.only(shot, ground)
            scene.camera = camera
            scene.render.resolution_x, scene.render.resolution_y = across_px, up_px
            scene.render.filepath = str(folders[facing] / f"{frame:04d}.png")
            bpy.ops.render.render(write_still=True)
    made = args.out / "stand.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y",
         "-framerate", str(FPS), "-start_number", "1", "-i", str(folders[False] / "%04d.png"),
         "-framerate", str(FPS), "-start_number", "1", "-i", str(folders[True] / "%04d.png"),
         "-filter_complex", "hstack=inputs=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(made)],
        check=True,
    )
    print(json.dumps({"pictures": pictures, "film": str(made), "frames": film["frames"]}))


if __name__ == "__main__":
    main()
