"""Draw the published leg walking with its weight over the feet that are down: two pictures and, with --film, the walk.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_step_view.py -- --publish docs/bones/v5 --film

The file `tools/bones_stand_play.py` saved from this study's poses is opened
as it is, with scripts off, and nothing in it is changed or saved. Every
pose drawn is a frame of that file. What is drawn over it is read from the
tables: the mass centre as a dot, a line from it straight down, and under
the ground line the feet seen from above, with the outline round the feet
that are down and the point the weight falls on.

Seen from above, the feet are drawn wider apart than they are, by the
number the picture states, because they are 0.16 m apart and a walk is
metres long. Along the way the animal faces, the view from above lines up
with the view from the side.

The first picture is six moments of the walk. The second is the whole walk
from above, with the longest step found at each height of the hips. The
film is the walk. Every frame of it is a pose the body would stay in if it
stopped there. It is not how an animal walks, and nothing in it was
measured.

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
from bones_stand_view import metres, paint, slab
from bones_view import BONE, FPS, INK, LEG_CREDIT, PALE, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v5" / "step.json"
PLAYED = ROOT / "docs" / "bones" / "v5" / "played.json"
BLEND = ROOT / "build" / "bones" / "v5" / "step.blend"
POSES = ROOT / "build" / "bones" / "v5" / "film.json"
OWN = "Masses as the joint file gives them · every frame a pose that would stay up if it stopped · not how an animal walks · not reviewed by a specialist"
# Over the feet that are down, and off them.
OVER, OFF = paint("#257de0"), paint("#f47230")
# Seen from above: the outline round the feet that are down, a foot that is carried, and where the pelvis goes.
ROUND, CARRIED, PELVIS = paint("#c9ddf6"), paint("#b9b4a8"), paint("#8a8578")
# How many times wider apart the feet are drawn from above than they are.
WIDER = 4.0
# How far outside a line with no width the weight may lie and still be on it, in metres: what the study allows.
ON = 1e-5
NAMES = {"ground": "right", "ground2": "left"}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--blend", type=Path, default=BLEND, help="the file tools/bones_stand_play.py saved from this study's poses")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--played", type=Path, default=PLAYED)
    parser.add_argument("--poses", type=Path, default=POSES, help="the walk's poses, each weighed")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v5" / "views")
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def flat(name: str, corners: list[tuple[float, float]], y: float, colour: Any, into: Any) -> Any:
    """A flat shape facing the side camera, from its corners in order."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x, y, z) for x, z in corners], [], [tuple(range(len(corners)))])
    thing = bpy.data.objects.new(name, mesh)
    thing.color = colour
    into.objects.link(thing)
    return thing


def stroke(name: str, start: tuple[float, float], end: tuple[float, float], thick: float, y: float, colour: Any, into: Any) -> Any:
    """A straight line of some thickness facing the side camera."""
    along = np.subtract(end, start)
    long = float(np.linalg.norm(along))
    side = np.array([0.0, 0.5 * thick]) if long < 1e-9 else 0.5 * thick * np.array([-along[1], along[0]]) / long
    corners = [tuple(np.add(start, side)), tuple(np.add(end, side)), tuple(np.subtract(end, side)), tuple(np.subtract(start, side))]
    return flat(name, [(float(x), float(z)) for x, z in corners], y, colour, into)


def standing_on(one: dict[str, Any]) -> str:
    """Which feet are down, in words."""
    down = one["down"]
    return "both feet down" if len(down) == 2 else f"on the {NAMES.get(down[0], down[0])} foot"


def falls(one: dict[str, Any]) -> str:
    """Where a frame's weight falls, in words."""
    if len(one["down"]) == 2:
        if one["inside_m"] < 0.005:
            return "weight at the edge of the outline of both feet"
        return f"weight {metres(one['inside_m'])} m inside the outline of both feet"
    if one["inside_m"] >= -ON:
        return f"weight on the line of the {NAMES.get(one['down'][0], one['down'][0])} foot, {metres(one['along_m'])} m from its nearer end"
    return f"weight {metres(-one['inside_m'], 3)} m off the line of the {NAMES.get(one['down'][0], one['down'][0])} foot"


def over_feet(one: dict[str, Any]) -> bool:
    return bool(one["inside_m"] >= -ON)


def from_side(one: dict[str, Any], x0: float, z0: float, into: Any, depth: float = -4.0) -> None:
    """From the side: under each foot that is down the stretch it touches, the mass centre, the line down from it and where that meets the ground."""
    for foot in one["down"]:
        ends = [point[0] for point in one["lines"][foot]]
        view.bar("Touched", x0 + min(ends), x0 + max(ends), z0 - 0.11, z0 - 0.04, depth, OVER, into)
    ahead, up = one["weight"][0], one["weight"][1]
    view.bar("Line", x0 + ahead - 0.008, x0 + ahead + 0.008, z0, z0 + up, depth, INK, into)
    view.ball("Mass centre", (x0 + ahead, depth - 0.2, z0 + up), 0.075, INK, into)
    view.ball("Falls", (x0 + ahead, depth - 0.2, z0), 0.065, OVER if over_feet(one) else OFF, into)


def from_above(one: dict[str, Any], x0: float, base: float, into: Any, depth: float = -4.0, wider: float = WIDER) -> None:
    """From above, lined up along with the view from the side: each foot's line, the outline round the feet that are down, and where the weight falls.

    The animal's left is up the picture, and across is drawn `wider` times as wide as it is.
    """

    def at(point: list[float]) -> tuple[float, float]:
        return (x0 + point[0], base - wider * point[1])

    if len(one["outline"]) >= 3:
        flat("Outline", [at(point) for point in one["outline"]], depth + 0.2, ROUND, into)
    for foot, points in one["lines"].items():
        down = foot in one["down"]
        stroke("Foot", at(points[0]), at(points[-1]), 0.05 if down else 0.03, depth + 0.1, INK if down else CARRIED, into)
    view.ball("Falls", (x0 + one["weight"][0], depth - 0.2, base - wider * one["weight"][2]), 0.06, OVER if over_feet(one) else OFF, into)


def main() -> None:
    args = arguments()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    played = json.loads(args.played.read_text(encoding="utf-8"))["played"]
    walked = json.loads(args.poses.read_text(encoding="utf-8"))
    walk, film, height, feet_told = table["walk"], table["film"], table["height"], table["feet"]
    if walked["version"] != table["version"] or len(walked["frames"]) != film["frames"]:
        raise SystemExit("bones step view: the walk's poses are not the ones the table was written with")
    frames = walked["frames"]
    bpy.ops.wm.open_mainfile(filepath=str(args.blend), use_scripts=False)
    scene = bpy.context.scene
    everything = [thing.name for thing in bpy.data.objects if thing.type == "MESH"]
    if scene.frame_end != played["frames"] or len(everything) != played["meshes"] or played["film"] != [1, film["frames"]]:
        raise SystemExit("bones step view: the file handed over is not the one the tables describe")
    view.studio()
    args.out.mkdir(parents=True, exist_ok=True)
    hip = np.array(table["stance"]["rests_at"])
    across = [at[2] for at in table["stance"]["planted"].values()]
    # Between the feet, in Blender's axes: the model's right is Blender's −Y.
    middle = -float(np.mean(across))
    left = [name for name in everything if bpy.data.objects[name].parent_bone.endswith("_L")]
    right = [name for name in everything if name not in left]
    moves = walk["moves"]
    ends = list(np.cumsum([1] + [move["frames"] for move in moves]))
    step, apart = walk["step_m"], abs(across[0] - across[1])
    wider_said = f"Seen from above the feet are drawn {WIDER:g} times as far apart as they are, which is {metres(apart)} m."

    def at_frame(frame: int) -> None:
        scene.frame_set(frame)
        bpy.context.view_layer.update()

    def midway(move: int) -> int:
        """The frame at the middle of a move, counted from one."""
        return int(ends[move] + moves[move]["frames"] // 2)

    # The first picture: six moments of the walk, two to a row, each from the side and from above.
    shown = (
        (1, "Standing, the weight between the feet"),
        (int(ends[1]), "The weight brought over the right foot"),
        (midway(1), "The left foot carried forward, half a step"),
        (int(ends[3]), "The weight brought over the left foot"),
        (midway(3), "The right foot carried through, a whole step"),
        (int(ends[-1]), f"Standing again, {metres(walk['travelled_m'])} m on"),
    )
    first = view.group("Moments")
    wide, tall = 6.6, 6.5
    for k, (frame, said) in enumerate(shown):
        one = frames[frame - 1]
        at_frame(frame)
        shapes = stood(everything)
        pelvis = float(hip[0]) + one["by"][0]
        shift = np.array([(k % 2) * wide - pelvis, 0.0, -(k // 2) * tall])
        nothing = np.zeros(3)
        cast({part: shapes[part] for part in left}, PALE, first, nothing, shift, False)
        cast({part: shapes[part] for part in right}, BONE, first, nothing, shift, False)
        x0, z0 = float(shift[0]), float(shift[2])
        panel = (k % 2) * wide
        view.bar("Ground", panel - 2.9, panel + 2.9, -0.02, 0.0, 2.0, SOFT, first).location = (0.0, 0.0, z0)
        from_side(one, x0, z0, first)
        from_above(one, x0, z0 - 0.75 - WIDER * apart, first)
        view.words(said, panel - 2.95, z0 + 4.62, 0.21, first)
        view.words(f"frame {frame} of {film['frames']} · {standing_on(one)}", panel - 2.95, z0 + 4.36, 0.15, first, SOFT)
        view.words(falls(one), panel - 2.95, z0 + 4.14, 0.15, first, SOFT)
    rows = math.ceil(len(shown) / 2)
    edge, top, bottom = -3.05, 5.0, -(rows - 1) * tall - 1.75
    view.words("A walk the published leg could stop in at any frame", edge, top + 0.72, 0.34, first)
    view.words(
        f"Steps of {metres(step)} m with the hips {metres(height['hip_height_m'], 3)} m up. The dot is the mass centre, and the line drops from it to the ground.", edge, top + 0.40, 0.165, first, SOFT
    )
    view.words(
        "Under each pose the feet are seen from above: a dark line is a foot that is down, a pale one a foot that is carried, and the dot is where the weight falls.",
        edge,
        top + 0.17,
        0.165,
        first,
        SOFT,
    )
    said_below = (
        "With both feet down the weight falls inside the outline round them. Before a foot is lifted the weight is brought over the other foot, and it stays there.",
        f"{wider_said} A foot here is a line with no width, so on one foot the weight is on that line.",
        LEG_CREDIT,
        OWN,
    )
    for k, line in enumerate(said_below):
        view.words(line, edge, bottom - 0.24 * k, 0.15 if k < 2 else 0.125, first, INK if k < 2 else SOFT)
    for name in everything:
        bpy.data.objects[name].hide_render = True
    view.only(first)
    box = (edge - 0.25, edge - 0.25 + 2 * wide + 0.3, bottom - 0.95, top + 1.25)
    width = 1500
    high = 2 * round(width * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(args.out / "step.png", view.side_camera("First", *box, width, high), width, high, args.publish / "step.webp" if args.publish else None)

    # The second picture: the whole walk from above, and the longest step found at each height of the hips. Drawn without shading.
    second = view.group("Plan")
    lit = (scene.display.shading.light, scene.display.shading.cavity_type)
    scene.display.shading.light, scene.display.shading.cavity_type = "FLAT", "SCREEN"
    # Along the walk the page is drawn twice the size of the first picture, and across it four times that again.
    along, wider = 2.0, 8.0
    start, end = along * (feet_told["pes_m"][0] - 0.3), along * (walk["travelled_m"] + 0.3)

    def plan(point: list[float]) -> tuple[float, float]:
        return (along * point[0], -wider * point[1])

    # Where each foot stands while it is down and not moving: its line at the end of each move.
    for number in [0, *ends[1:]]:
        one = frames[max(int(number) - 1, 0)]
        for foot in one["down"]:
            points = one["lines"][foot]
            stroke("Footfall", plan(points[0]), plan(points[-1]), 0.06, -3.0, INK, second)
    lowest = 0.0
    for one in frames:
        both = len(one["down"]) == 2
        pelvis = plan([float(hip[0]) + one["by"][0], float(np.mean(across)) + one["by"][2]])
        lowest = min(lowest, pelvis[1])
        view.ball("Pelvis", (pelvis[0], -3.4, pelvis[1]), 0.016, PELVIS, second)
        fell = plan([one["weight"][0], one["weight"][2]])
        view.ball("Weight", (fell[0], -3.6, fell[1]), 0.024 if both else 0.034, OVER, second)
    for foot, z in zip(table["stance"]["planted"], across, strict=True):
        view.words(f"{NAMES.get(foot, foot)} foot", start - 0.05, -wider * z - 0.05, 0.13, second, INK, align="RIGHT")
    view.words("pelvis", start - 0.05, lowest + 0.3, 0.13, second, SOFT, align="RIGHT")
    view.bar("Scale", 0.0, along, lowest - 0.33, lowest - 0.29, -3.0, INK, second)
    view.words("one metre along the walk", along + 0.08, lowest - 0.36, 0.13, second, SOFT)
    left_edge, top = start - 0.85, -wider * min(across) + 0.3
    view.words("The whole walk from above", left_edge, top + 1.3, 0.3, second)
    lines = (
        f"The animal faces right and its left is up the page. Across, the page is drawn {wider / along:g} times as wide as it is along: the feet are {metres(apart)} m apart.",
        "Dark lines are where a foot stands. Blue dots are where the weight falls at each frame, larger while one foot is in the air.",
        f"Grey dots are the point of the pelvis midway between the hips. It stays {metres(film['pelvis_right_m'][0])} to {metres(film['pelvis_right_m'][1])} m to the right of where it rests,",
        "because the file puts the body's mass centre to the left of its hips.",
    )
    for k, line in enumerate(lines):
        view.words(line, left_edge, top + 0.98 - 0.22 * k, 0.15, second, SOFT)
    # The longest step at each height of the hips, as bars to the same scale along.
    longest = sorted(table["longest"].values(), key=lambda one: one["drop_m"])
    base = lowest - 1.05
    view.words("The longest step found at each height of the hips", left_edge, base + 0.2, 0.19, second)
    for k, one in enumerate(longest):
        z = base - 0.2 - 0.3 * k
        view.words(f"hips {metres(float(hip[1]) - one['drop_m'], 3)} m up", left_edge, z - 0.05, 0.14, second, INK)
        view.bar("Longest", 0.0, along * one["step_m"], z - 0.07, z + 0.07, -3.0, OVER, second)
        note = f"{metres(one['step_m'])} m" + (" · the height of the walk" if abs(one["drop_m"] - height["drop_m"]) < 1e-9 else "")
        view.words(note, along * one["step_m"] + 0.08, z - 0.05, 0.14, second, INK)
    notes = (
        f"A step is from one foot to the other with both down. The walk takes steps of {metres(step)} m, {100 * walk['share']:.0f}% of the longest found at its height.",
        "The longest step is the longest for which every pose tried of a whole stride was found, each one standing still with its weight over the feet that are down.",
        LEG_CREDIT,
        OWN,
    )
    low = base - 0.2 - 0.3 * len(longest) - 0.15
    for k, line in enumerate(notes):
        view.words(line, left_edge, low - 0.24 * k, 0.15 if k < 2 else 0.125, second, INK if k < 2 else SOFT)
    view.only(second)
    box = (left_edge - 0.25, max(end, left_edge + 9.9) + 0.25, low - 0.24 * len(notes) - 0.05, top + 1.81)
    high = 2 * round(width * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(args.out / "walk.png", view.side_camera("Second", *box, width, high), width, high, args.publish / "walk.webp" if args.publish else None)
    scene.display.shading.light, scene.display.shading.cavity_type = lit
    pictures = [str(args.out / "step.png"), str(args.out / "walk.png")]
    if not args.film:
        print(json.dumps({"pictures": pictures}))
        return

    # The film: the file's own frames from the side, with the weight marked and the feet seen from above under the ground line.
    for name in everything:
        bpy.data.objects[name].hide_render = False
    for name in left:
        bpy.data.objects[name].color = PALE
    # A square frame, so that on a phone held upright the legs are as large as the screen allows. It shows from 2.3 m under the ground to 4.8 m over it.
    low_m, high_m, across_px, up_px = -2.3, 4.8, 1080, 1080
    tall_m, aim = high_m - low_m, 0.5 * (high_m + low_m)
    half_wide = tall_m * across_px / up_px / 2
    shot = view.group("Film")
    data = bpy.data.cameras.new("Film")
    data.type, data.clip_start, data.clip_end = "ORTHO", 0.1, 200.0
    data.ortho_scale = max(tall_m, 2 * half_wide)
    camera = bpy.data.objects.new("Film", data)
    # Midway between the back of the pelvis when the walk begins and the front of it when the walk ends.
    camera.location = (float(hip[0]) + 0.5 * walk["travelled_m"] + 0.25, -60.0, aim)
    camera.rotation_euler = (math.radians(90), 0, 0)
    shot.objects.link(camera)
    left_at = -half_wide * 0.93
    view.caption("A walk that could stop at any frame", camera, left_at, 4.42 - aim, 0.22, shot)
    now = view.caption("", camera, left_at, 4.1 - aim, 0.22, shot)
    told = view.caption("", camera, left_at, 3.8 - aim, 0.22, shot)
    small = (
        "Every frame is a pose that would stay up if it stopped. It is not how an animal walks.",
        "The pelvis is kept level, and the lifted foot is carried level.",
        f"Under the ground line: the feet from above, drawn {WIDER:g} times as far apart as they are.",
    )
    for k, line in enumerate(small):
        view.caption(line, camera, left_at, -1.5 - 0.18 * k - aim, 0.13, shot, SOFT)
    for k, credit in enumerate((LEG_CREDIT, OWN)):
        view.caption(credit, camera, left_at, -2.05 - 0.13 * k - aim, 0.085, shot, SOFT)
    ground = view.group("Ground")
    centre = float(camera.location[0])
    slab("Ground", centre - 6.4, centre + 6.4, middle - 1.7, middle + 1.7, 0.03, SOFT, ground)
    live = view.group("Weight")
    trail = view.group("Trail")
    doing = ["standing"]
    for move in moves:
        doing += [move["says"]] * move["frames"]
    if len(doing) != film["frames"]:
        raise SystemExit("bones step view: the walk's moves do not make up its frames")
    base = -0.55 - WIDER * apart
    folder = args.out / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    scene.render.image_settings.file_format = "PNG"
    scene.display.render_aa = "8"
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = across_px, up_px
    for frame, one in enumerate(frames, start=1):
        at_frame(frame)
        for thing in list(live.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        from_side(one, 0.0, 0.0, live)
        from_above(one, 0.0, base, live)
        # Where the weight has fallen so far, seen from above.
        view.ball("Fell", (one["weight"][0], -3.9, base - WIDER * one["weight"][2]), 0.016, OVER, trail)
        now.data.body = f"{doing[frame - 1]} · {standing_on(one)}"
        told.data.body = falls(one)
        view.only(shot, ground, live, trail)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    made = args.out / "step.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(made)],
        check=True,
    )
    print(json.dumps({"pictures": pictures, "film": str(made), "frames": film["frames"]}))


if __name__ == "__main__":
    main()
