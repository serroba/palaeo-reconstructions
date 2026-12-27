"""Draw where the published leg's weight falls: two pictures and, with --film, a film of the weight leaving the feet and coming back.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_balance_view.py -- --publish docs/bones/v4 --film

The file `tools/bones_stand_play.py` saved from this study's poses is opened
as it is, with scripts off, and nothing in it is changed or saved. Every
pose drawn is a frame of that file. What is drawn over it is read from the
tables: the mass centre as a dot, a line from it straight down, and on the
ground the stretch the feet touch in that pose. The mark where the line
meets the ground is blue while it falls inside that stretch and orange when
it falls outside, and the words beside it say which.

The first picture is this study's named poses. The second is the map of
where the hips can be with the weight over the feet, drawn to scale behind
the legs. The film moves the hips forward, back and down and shows the
weight leave the feet and return. It is a body standing still at each
frame, not a gait, and no pose in it was measured.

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
from bones_rig_view import cast, stood
from bones_stand_view import FAR, NEAR, PLATE, metres, paint, slab
from bones_view import BONE, FPS, INK, LEG_CREDIT, PALE, RED, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v4" / "balance.json"
PLAYED = ROOT / "docs" / "bones" / "v4" / "played.json"
BLEND = ROOT / "build" / "bones" / "v4" / "balance.blend"
POSES = ROOT / "build" / "bones" / "v4" / "film.json"
OWN = "Masses and mass centres as the joint file gives them · standing still only · not reviewed by a specialist"
# Over the feet and off them.
OVER, OFF = paint("#257de0"), paint("#f47230")
# The map: over the feet in every pose found, in some pose, only with the toes flat, and in none. It is drawn without shading, so they are seen as written.
EVERY, SOME, FLAT, NONE = paint("#0f3f8c"), paint("#257de0"), paint("#7eb1ee"), paint("#a39d90")
# The poses of the first picture: its name in the table, whether it is seen from the front, and what is said of it.
PANELS = (
    ("rest", False, "As the file rests it"),
    ("rest", True, "The same, from the front"),
    ("steadiest", False, "Folded, the weight over the middle of the feet"),
    ("lowest", False, "As low as the hips go"),
    ("forward_edge", False, "The farthest forward with the weight over the feet"),
    ("back_edge_flat", False, "The farthest back, toes flat"),
    ("back_edge", False, "The farthest back on the part of the toe always down"),
    ("too_far", False, "A place the legs reach and the weight does not allow"),
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--blend", type=Path, default=BLEND, help="the file tools/bones_stand_play.py saved from this study's poses")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--played", type=Path, default=PLAYED)
    parser.add_argument("--poses", type=Path, default=POSES, help="the film's poses, each weighed")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v4" / "views")
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def falls(one: dict[str, Any]) -> str:
    """Where a pose's weight falls, in words."""
    inside = one["inside_m"]
    if 0.0 <= inside < 0.005:
        return "weight at the edge of what the feet touch"
    if inside >= 0.0:
        return f"weight {metres(inside)} m inside what the feet touch"
    return f"weight {metres(-inside)} m {'ahead of' if one['weight'][0] > one['covers'][1] else 'behind'} what the feet touch"


def weight_marks(one: dict[str, Any], x0: float, z0: float, into: Any, depth: float = -4.0) -> None:
    """From the side: the stretch the feet touch, the mass centre, the line down from it and where that meets the ground."""
    back, front = one["covers"]
    ahead, up = one["weight"][0], one["weight"][1]
    view.bar("Touched", x0 + back, x0 + front, z0 - 0.11, z0 - 0.04, depth, OVER, into)
    view.bar("Line", x0 + ahead - 0.008, x0 + ahead + 0.008, z0, z0 + up, depth, INK, into)
    view.ball("Mass centre", (x0 + ahead, depth - 0.2, z0 + up), 0.075, INK, into)
    view.ball("Falls", (x0 + ahead, depth - 0.2, z0), 0.065, OVER if one["inside_m"] >= 0.0 else OFF, into)


def main() -> None:
    args = arguments()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    played = json.loads(args.played.read_text(encoding="utf-8"))["played"]
    bpy.ops.wm.open_mainfile(filepath=str(args.blend), use_scripts=False)
    scene = bpy.context.scene
    everything = [thing.name for thing in bpy.data.objects if thing.type == "MESH"]
    if scene.frame_end != played["frames"] or len(everything) != played["meshes"] or played["film"][1] != table["film"]["frames"]:
        raise SystemExit("bones balance view: the file handed over is not the one the tables describe")
    view.studio()
    args.out.mkdir(parents=True, exist_ok=True)
    hip = np.array(table["stance"]["rests_at"])
    feet = [np.array(at) for at in table["stance"]["planted"].values()]
    # Between the feet, in Blender's axes: the model's right is Blender's −Y.
    middle = -float(np.mean([at[2] for at in feet]))
    left = [name for name in everything if bpy.data.objects[name].parent_bone.endswith("_L")]
    right = [name for name in everything if name not in left]
    poses, weight, side, chart, edges, film = table["poses"], table["weight"], table["sideways"], table["map"], table["edges"], table["film"]
    own = edges["at_own_height"]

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
        view.words(said, x0 - 2.95, z0 + 4.62, 0.21, first)
        height, ahead = hip[1] + one["by"][1], one["by"][0]
        where = f"hips {metres(height)} m up"
        if abs(ahead) > 0.005:
            where += f" · {metres(abs(ahead))} m {'forward' if ahead > 0 else 'back'}"
        if facing:
            # Seen from the front the animal's right is on the left of the picture.
            across = [x0 - at - middle for at in side["feet_z"]]
            mark = x0 - one["weight"][2] - middle
            view.bar("Touched", min(across), max(across), z0 - 0.11, z0 - 0.04, -4.0, OVER, first)
            view.bar("Line", mark - 0.008, mark + 0.008, z0, z0 + one["weight"][1], -4.0, INK, first)
            view.ball("Mass centre", (mark, -4.2, z0 + one["weight"][1]), 0.075, INK, first)
            view.ball("Falls", (mark, -4.2, z0), 0.065, OVER if one["side_inside_m"] >= 0.0 else OFF, first)
            view.words(where, x0 - 2.95, z0 + 4.36, 0.15, first, SOFT)
            view.words(f"weight {metres(-side['inside_m'])} m outside the line of the left foot", x0 - 2.95, z0 + 4.14, 0.15, first, SOFT)
            view.words(f"the feet's lines are {metres(side['feet_z'][1] - side['feet_z'][0])} m apart: the file as it is given", x0 - 2.95, z0 + 3.94, 0.125, first, SOFT)
        else:
            weight_marks(one, float(shift[0]), z0, first)
            view.words(where, x0 - 2.95, z0 + 4.36, 0.15, first, SOFT)
            view.words(falls(one) + (" · toes flat" if one["toes_flat"] else " · back of the toes lifted"), x0 - 2.95, z0 + 4.14, 0.15, first, SOFT)
    rows = math.ceil(len(PANELS) / 2)
    edge, top, bottom = centre - 3.05, 5.0, -(rows - 1) * tall - 0.45
    view.words("Where the published leg's weight falls", edge, top + 0.72, 0.34, first)
    view.words(
        f"The joint file gives its segments {weight['total_kg']:,.0f} kg. The dot is their one mass centre, and the line drops from it to the ground.", edge, top + 0.40, 0.165, first, SOFT
    )
    view.words("The blue bar is the stretch of ground the feet touch in that pose. The mark is blue while the weight falls inside it and orange when it does not.", edge, top + 0.17, 0.165, first, SOFT)
    said = (
        "Standing still only. Nothing here asks what force a joint or a muscle would need, and no pose was measured.",
        "Across the animal the file does not agree with itself, so balance is judged along the way it faces and not across.",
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
    view.draw(args.out / "weight.png", view.side_camera("First", *box, width, height), width, height, args.publish / "weight.webp" if args.publish else None)

    # The second picture: where the hips can be with the weight over the feet, to scale over the legs, without shading.
    second = view.group("Map")
    scene.display.shading.light, scene.display.shading.cavity_type = "FLAT", "SCREEN"
    cell = chart["cell_m"]
    lit = ("STUDIO", "BOTH")
    nothing = np.zeros(3)
    steady = poses["steadiest"]
    at_frame(played["poses"]["steadiest"])
    shapes = stood(everything)
    cast({part: shapes[part] for part in left}, FAR, second, nothing, nothing, False)
    cast({part: shapes[part] for part in right}, NEAR, second, nothing, nothing, False)
    colours = {"#": EVERY, "o": SOME, "f": FLAT, "-": NONE}
    for down, row in enumerate(chart["rows"]):
        for along, mark in enumerate(row):
            if mark not in colours:
                continue
            x, z = hip[0] + (chart["across"][0] + along) * cell, hip[1] + (chart["high"][1] - down) * cell
            # A place where no pose keeps the weight up is a small mark, so that the others stand out without their colour.
            half = (0.13 if mark == "-" else 0.36) * cell
            view.bar("Place", x - half, x + half, z - half, z + half, -3.0, colours[mark], second)
    span = (hip[0] + chart["across"][0] * cell, hip[0] + chart["across"][1] * cell)
    view.bar("Ground", span[0] - 0.2, span[1] + 0.2, -0.02, 0.0, 1.9, SOFT, second)
    view.bar("Touched", table["feet"]["toes_m"][0], table["feet"]["toes_m"][1], -0.11, -0.04, -3.0, OVER, second)
    for foot in feet:
        view.ball("Planted", (float(foot[0]), -4.0, 0.0), 0.05, RED, second)
    for label, by, wide_m in (("hips as the file rests them", (0.0, 0.0), 1.62), ("hips of the legs drawn", (steady["by"][0], steady["by"][1]), 1.26)):
        x, z = float(hip[0]) + by[0], float(hip[1]) + by[1]
        view.ball("Hips", (x, -4.0, z), 0.05, INK, second)
        view.bar("Plate", x + 0.5, x + 0.54 + wide_m, z - 0.035, z + 0.135, -4.1, PLATE, second)
        view.bar("Lead", x, x + 0.5, z + 0.045, z + 0.055, -4.1, INK, second)
        view.words(label, x + 0.53, z + 0.005, 0.125, second, INK, y=-4.2)
    left_edge, top = span[0] - 0.35, hip[1] + chart["high"][1] * cell + 0.2
    view.words("Where the hips can be with the weight over the feet", left_edge, top + 2.36, 0.3, second)
    for k, line in enumerate(
        (
            "Each mark is a place for the hips, a tenth of a metre from the next, where the standing study found",
            "a pose that keeps both feet planted. Many poses hold the same feet and put the weight in different",
            "places, so three are found at each: the weight farthest back, farthest forward and nearest the middle.",
        )
    ):
        view.words(line, left_edge, top + 2.06 - 0.22 * k, 0.15, second, SOFT)
    keys = (
        (EVERY, 0.36, f"over the part of the toes that is always down, in every pose found: {chart['every_pose']} places"),
        (SOME, 0.36, f"over it in some pose found: {chart['some_pose_on_pes']} more"),
        (FLAT, 0.36, f"over the feet only with the toes flat: {chart['only_toes_flat']} more"),
        (NONE, 0.13, f"the feet are held and no pose found keeps the weight over them: {chart['no_pose']} places"),
    )
    for k, (colour, size, text) in enumerate(keys):
        z = top + 1.3 - 0.26 * k
        half = size * cell
        view.bar("Key", left_edge + 0.065 - half, left_edge + 0.065 + half, z + 0.065 - half, z + 0.065 + half, -3.0, colour, second)
        view.words(text, left_edge + 0.25, z, 0.15, second)
    notes = (
        f"At the height of the legs drawn the hips go {metres(own['forward']['on_pes'])} m forward and {metres(own['back']['toes_flat'])} m back with the weight over the feet.",
        f"The feet stay planted {metres(own['forward']['reach_m'])} m forward and {metres(own['back']['reach_m'])} m back.",
        "A mark of balance is a pose found and weighed. Every pose and no pose are a search's answers.",
        "The blue bar is the ground the feet touch with the toes flat, and the red mark is where they are planted.",
        "Standing still only, and judged along the way the animal faces. Across it the file does not agree with itself.",
        LEG_CREDIT,
        OWN,
    )
    for k, line in enumerate(notes):
        view.words(line, left_edge, -0.5 - 0.24 * k, 0.15 if k < 5 else 0.125, second, INK if k < 5 else SOFT)
    view.only(second)
    box = (left_edge - 0.25, span[1] + 0.6, -0.5 - 0.24 * len(notes) - 0.05, top + 2.87)
    height = 2 * round(width * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(args.out / "balance.png", view.side_camera("Second", *box, width, height), width, height, args.publish / "balance.webp" if args.publish else None)
    scene.display.shading.light, scene.display.shading.cavity_type = lit
    pictures = [str(args.out / "weight.png"), str(args.out / "balance.png")]
    if not args.film:
        print(json.dumps({"pictures": pictures}))
        return

    # The film: the file's own frames from the side, with the weight marked from the table of weighed poses.
    weighed = json.loads(args.poses.read_text(encoding="utf-8"))
    if weighed["version"] != table["version"] or len(weighed["frames"]) != film["frames"]:
        raise SystemExit("bones balance view: the film's poses are not the ones the table was written with")
    for name in everything:
        bpy.data.objects[name].hide_render = False
    for name in left:
        bpy.data.objects[name].color = PALE
    tall_m, aim, across_px, up_px = 5.6, 2.2, 1280, 720
    half_wide, half = tall_m * across_px / up_px / 2, tall_m / 2
    shot = view.group("Film")
    data = bpy.data.cameras.new("Film")
    data.type, data.clip_start, data.clip_end = "ORTHO", 0.1, 200.0
    data.ortho_scale = max(tall_m, 2 * half_wide)
    camera = bpy.data.objects.new("Film", data)
    camera.location = (centre + 0.4, -60.0, aim)
    camera.rotation_euler = (math.radians(90), 0, 0)
    shot.objects.link(camera)
    left_at = -half_wide * 0.95
    view.caption("Where the weight falls as the hips move", camera, left_at, half * 0.875, 0.25, shot)
    now = view.caption("", camera, left_at, half * 0.755, 0.25, shot)
    told = view.caption("", camera, left_at, half * 0.645, 0.25, shot)
    view.caption("The dot is the mass centre, the blue bar the ground the feet touch · each frame is a body standing still · not a gait", camera, left_at, half * 0.55, 0.14, shot, SOFT)
    for k, credit in enumerate((LEG_CREDIT, OWN)):
        view.caption(credit, camera, left_at, -half * (0.87 + 0.06 * k), 0.1, shot, SOFT)
    for foot in feet:
        view.ball("Planted", (float(foot[0]), -4.0, 0.0), 0.05, RED, shot)
    ground = view.group("Ground")
    slab("Ground", centre - 5.2, centre + 5.8, middle - 1.7, middle + 1.7, 0.03, SOFT, ground)
    live = view.group("Weight")
    doing = [film["stops"][0]["says"]]
    for stop in film["stops"][1:]:
        doing += [stop["says"]] * round(stop["seconds"] * film["fps"])
    if len(doing) != film["frames"]:
        raise SystemExit("bones balance view: the film's stops do not make up its frames")
    folder = args.out / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    scene.render.image_settings.file_format = "PNG"
    scene.display.render_aa = "8"
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = across_px, up_px
    for frame, one in enumerate(weighed["frames"], start=1):
        at_frame(frame)
        for thing in list(live.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        weight_marks(one, 0.0, 0.0, live)
        now.data.body = f"{doing[frame - 1]} · hips {metres(float(hip[1]) + one['by'][1])} m up"
        told.data.body = falls(one)
        view.only(shot, ground, live)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    made = args.out / "balance.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(made)],
        check=True,
    )
    print(json.dumps({"pictures": pictures, "film": str(made), "frames": film["frames"]}))


if __name__ == "__main__":
    main()
