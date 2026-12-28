"""Draw the published leg walked at the scanned hip's width, with the scanned hip and tail riding on its pelvis, and film the walks side by side.

Run from the repository root, after `tools/bones_inventory.py --build` and
`tools/bones_hip_walk.py` have written the bones and the walks' poses:

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_hip_walk_view.py -- --publish docs/bones/v11 --film

Every walk is drawn from the matrices the walking tool wrote, one for each
segment at each frame, so nothing is solved here. A bone is drawn in its
segment's own frame and its segment is moved, and the scanned hip and tail
are put on the pelvis by the one matrix the table gives.

Four walks are set side by side, seen from in front and played together:
the leg as published, then with its hips at the scanned width, then with
its pelvis's mass centre on the midline as well, then with its feet on one
line as well. Over them the last is seen from the side, with the scanned
hip and tail, kept in place while the ground goes by. The first picture is
one frame of that film. The second sets the five tracks side by side.

The scene is saved, opened again and checked against the matrices before
anything is drawn from it, so what is drawn is what the saved file holds.
Needs Blender, and ffmpeg for the film.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_view as view
import bpy
import numpy as np
from bones_view import BONE, FPS, INK, LEG_CREDIT, PALE, SOFT, TAIL_CREDIT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v11" / "walk.json"
POSES = ROOT / "build" / "bones" / "v11" / "film.npz"
SHAPES = ROOT / "build" / "bones" / "v1" / "bones.npz"
BLEND = ROOT / "build" / "bones" / "v11" / "walk.blend"
OUT = ROOT / "build" / "bones" / "v11" / "views"
ANIMALS = "Legs of MOR 555 · hip and tail of RGM.792000, with elements from BHI 3033 that the mesh does not mark · the bones of two animals"
OWN = "Hips set apart and feet set in here by a rule · every frame a pose that would stay up if it stopped · not how an animal walks · not reviewed by a specialist"
# The scanned hip and tail, a cooler grey than the legs, and the marks for the mass centre and the place under it.
SCAN = (0.70, 0.76, 0.82, 1.0)
WEIGHT = (0.13, 0.34, 0.72, 1.0)
# From the model's axes, X forward, Y up and Z to the right, to Blender's: X forward, Z up, Y to the left.
TO_BLENDER = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
# The four walks of the film, in the order each adds one change to the one before, and what is said over each.
FILMED = (
    ("file", "As published", "hips {hips} m apart"),
    ("wide.0", "Hips as wide as", "the scanned hip, {hips} m"),
    ("wide_midline.0", "and the mass centre", "on the midline"),
    ("wide_midline.{last}", "and both feet", "on one line"),
)
# How far apart the film's four walks stand, how wide and tall the film is in pixels, and what it shows in metres.
PITCH = 1.4
FILM_PX = (1080, 1856)
EDGE, FOOT, TOP = 3.0, -1.4, 8.9
# The walk seen from the side: how much smaller it is drawn, how high its ground line is and where its hips are kept.
SIDE_SCALE, SIDE_UP, SIDE_AT = 0.62, 4.85, 1.45
# How near the saved file's segments have to be to the matrices they were set from, in metres.
SAVED = 1e-4
# How far under the ground line a tick starts and ends, and how far towards the camera marks and words are drawn: nearer than any bone comes.
TICK = (0.13, 0.03)
NEAR = -30.0


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="the walks' poses, from tools/bones_hip_walk.py")
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="bones.npz from tools/bones_inventory.py --build")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the scene is saved before it is drawn")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP, and what the saved scene was found to hold")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def moved(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Points taken through a matrix."""
    out: np.ndarray = points @ matrix[:3, :3].T + matrix[:3, 3]
    return out


def shift(x: float, y: float, z: float, size: float = 1.0) -> np.ndarray:
    """A matrix that makes a thing so many times its size and then moves it, in Blender's axes."""
    out = np.diag([size, size, size, 1.0])
    out[:3, 3] = (x, y, z)
    return out


# A quarter turn about the upright that brings what faced along X to face the camera, which looks along Y.
FACING = np.array([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def metres(value: float, places: int = 2) -> str:
    return f"{value:.{places}f}"


def mesh_of(name: str, points: np.ndarray, faces: np.ndarray) -> bpy.types.Mesh:
    """A mesh of points given in the model's axes."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(view.blender(points).tolist(), [], faces.astype(int).tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    return mesh


def parts(shapes: Any, poses: Any) -> tuple[dict[str, list[bpy.types.Mesh]], dict[str, bpy.types.Mesh], str]:
    """Each segment's bones in the segment's own frame, and the scanned hip and tail in the pelvis's frame."""
    order = list(poses["segments"])
    pelvis = str(poses["pelvis"][0])
    leg: dict[str, list[bpy.types.Mesh]] = {name: [] for name in order}
    for bone, segment in zip(poses["bones"], poses["bone_segment"], strict=True):
        key = f"leg.{bone}"
        # The deposit's stand-in shapes, which are not bones, were not written.
        if f"{key}.points" in shapes.files:
            back = np.linalg.inv(poses["rest"][order.index(str(segment))])
            leg[str(segment)].append(mesh_of(str(bone), moved(shapes[f"{key}.points"], back), shapes[f"{key}.faces"]))
    onto = poses["scan_to_pelvis"]
    names = sorted(name[: -len(".points")] for name in shapes.files if name.startswith("tail.") and name.endswith(".points"))
    hip = [name for name in names if name.startswith("tail.hip.")]
    rest = [name for name in names if name not in hip]
    scan = {}
    for label, group in (("hip", hip), ("tail", rest)):
        points, faces, count = [], [], 0
        for name in group:
            points.append(moved(shapes[f"{name}.points"], onto))
            faces.append(shapes[f"{name}.faces"].astype(int) + count)
            count += len(points[-1])
        scan[label] = mesh_of(f"scan.{label}", np.concatenate(points), np.concatenate(faces))
    return leg, scan, pelvis


def stage(
    name: str,
    world: np.ndarray,
    order: Sequence[str],
    where: Callable[[int], np.ndarray],
    leg: dict[str, list[bpy.types.Mesh]],
    scan: Sequence[bpy.types.Mesh],
    pelvis: str,
    into: Any,
    frames: Sequence[int],
    played: bool,
) -> dict[str, np.ndarray]:
    """One walk drawn somewhere: a handle for each segment with its bones hung on it, set at one frame or at every frame. What each handle was set to comes back."""
    held: dict[str, np.ndarray] = {}
    for at, segment in enumerate(order):
        shown = list(scan) if segment == pelvis and scan else leg[segment]
        if not shown:
            continue
        handle = bpy.data.objects.new(f"{name}.{segment}", None)
        handle.rotation_mode = "QUATERNION"
        handle.empty_display_size = 0.05
        into.objects.link(handle)
        for mesh in shown:
            thing = bpy.data.objects.new(f"{name}.{mesh.name}", mesh)
            thing.parent = handle
            thing.color = SCAN if mesh.name.startswith("scan.") else (PALE if segment.endswith("_L") else BONE)
            into.objects.link(thing)
        set_to = np.array([where(frame) @ TO_BLENDER @ world[frame, at] @ TO_BLENDER.T for frame in frames])
        held[handle.name] = set_to
        for frame, matrix in zip(frames, set_to, strict=True):
            handle.matrix_basis = Matrix(matrix.tolist())
            if played:
                handle.keyframe_insert(data_path="location", frame=frame + 1)
                handle.keyframe_insert(data_path="rotation_quaternion", frame=frame + 1)
                handle.keyframe_insert(data_path="scale", frame=frame + 1)
    return held


def marks(name: str, weight: np.ndarray, where: Callable[[int], np.ndarray], size: float, into: Any, frames: Sequence[int], played: bool) -> None:
    """A ball at the mass centre and a tick under the ground line at the place under it, at one frame or at every frame."""
    ball = view.ball(f"{name}.weight", (0.0, 0.0, 0.0), 0.045 * size, WEIGHT, into)
    under = view.bar(f"{name}.under", -0.012 * size, 0.012 * size, -TICK[0] * size, -TICK[1] * size, 0.0, WEIGHT, into)
    for frame in frames:
        at = where(frame) @ TO_BLENDER @ np.array([*weight[frame], 1.0])
        down = where(frame) @ TO_BLENDER @ np.array([weight[frame][0], 0.0, weight[frame][2], 1.0])
        # Both are drawn in front of the bones, towards the camera.
        ball.location = (float(at[0]), NEAR, float(at[2]))
        under.location = (float(down[0]), NEAR, float(down[2]))
        if played:
            ball.keyframe_insert(data_path="location", frame=frame + 1)
            under.keyframe_insert(data_path="location", frame=frame + 1)


def main() -> None:
    args = arguments()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    poses = np.load(args.poses, allow_pickle=False)
    shapes = np.load(args.shapes, allow_pickle=False)
    cases, series, riding = table["cases"], table["track"]["series"], table["riding"]
    count = cases["file"]["film"]["frames"]
    if list(poses["walks"]) != table["film"]["walks"] or poses["file.world"].shape[0] != count or not np.allclose(poses["scan_to_pelvis"], riding["scan_to_pelvis"], atol=1e-6):
        raise SystemExit("bones hip walk view: the walks' poses are not the ones the table was written with")
    tracks = series["wide_midline"]["walks"]
    if any(one["gave_out"] for one in tracks) or f"wide_midline.{len(tracks) - 1}" not in table["film"]["walks"]:
        raise SystemExit("bones hip walk view: a walk the pictures show was not found")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = view.studio()
    scene.frame_start, scene.frame_end, scene.render.fps = 1, count, FPS
    args.out.mkdir(parents=True, exist_ok=True)
    order = [str(name) for name in poses["segments"]]
    leg, scan, pelvis = parts(shapes, poses)
    hips_told, moves = table["hips"], cases["file"]["walk"]["moves"]
    every = list(range(count))
    # The frame the pictures show: the weight over the right foot and the left foot midway through its first swing.
    still = moves[0]["frames"] + moves[1]["frames"] // 2
    held: dict[str, np.ndarray] = {}

    def feet_middle(lines: dict[str, float]) -> float:
        return sum(lines.values()) / len(lines)

    def in_front(at_x: float, middle: float, up: float = 0.0) -> Callable[[int], np.ndarray]:
        """Facing the camera, with the place midway between the feet at a place across the picture."""
        return lambda _: shift(at_x + middle, 0.0, up) @ FACING

    def carried_bar(at_x: float, sides: list[float], up: float, into: Any, size: float = 0.105) -> None:
        """How far the pelvis goes from side to side, as a bar over a walk seen from in front, where the animal's right is on the left."""
        view.bar("Carried", at_x - sides[1], at_x - sides[0], up - 0.018, up + 0.018, NEAR, WEIGHT, into)
        view.words(f"pelvis carried {metres(sides[1] - sides[0])} m", at_x, up + 0.07, size, into, WEIGHT, align="CENTER", y=NEAR)

    def foot_ticks(at_x: float, apart: float, up: float, into: Any) -> None:
        """Each foot's line as a dark tick under the ground line."""
        for side in (-1.0, 1.0):
            view.bar("Foot line", at_x + side * apart / 2 - 0.006, at_x + side * apart / 2 + 0.006, up - TICK[0], up - TICK[1], NEAR + 1.0, INK, into)

    # The film's scene: four walks from in front, and the last of them from the side over them.
    film = view.group("Film")
    last = len(tracks) - 1
    for k, (walk, first, second) in enumerate(FILMED):
        walk = walk.format(last=last)
        case = cases[walk.split(".")[0]]
        at_x = (k - (len(FILMED) - 1) / 2) * PITCH
        where = in_front(at_x, feet_middle(case["feet"]["lines_z"]))
        told = case["film"] if "." not in walk or walk.endswith(".0") else tracks[last]
        held.update(stage(f"front{k}", poses[f"{walk}.world"], order, where, leg, [] if walk == "file" else [scan["hip"]], pelvis, film, every, True))
        marks(f"front{k}", poses[f"{walk}.weight"], where, 1.0, film, every, True)
        view.bar("Midline", at_x - 0.004, at_x + 0.004, 0.0, 3.75, 6.0, SOFT, film)
        carried_bar(at_x, told["pelvis_right_m"], 3.86, film)
        view.words(first, at_x, -0.34, 0.115, film, INK, align="CENTER", y=NEAR)
        view.words(second.format(hips=metres(case["hips_m"])), at_x, -0.52, 0.115, film, INK, align="CENTER", y=NEAR)
        feet = abs(case["feet"]["lines_z"]["ground"] - case["feet"]["lines_z"]["ground2"]) if told is case["film"] else tracks[last]["track_m"]
        foot_ticks(at_x, feet, 0.0, film)
        view.words(f"feet {metres(feet)} m apart", at_x, -0.7, 0.105, film, SOFT, align="CENTER", y=NEAR)
    view.bar("Ground", -EDGE + 0.15, EDGE - 0.15, -0.025, 0.0, 6.0, SOFT, film)
    side_walk = f"wide_midline.{last}"
    hip_rests = float(poses["rest"][order.index(pelvis)][0, 3] + riding["pelvis_point"][0])
    by = poses[f"{side_walk}.by"]

    def from_side(frame: int) -> np.ndarray:
        """From the animal's right, smaller, with the hips kept at one place across the picture."""
        return shift(SIDE_AT - SIDE_SCALE * (hip_rests + float(by[frame][0])), 0.0, SIDE_UP, SIDE_SCALE)

    held.update(stage("side", poses[f"{side_walk}.world"], order, from_side, leg, [scan["hip"], scan["tail"]], pelvis, film, every, True))
    marks("side", poses[f"{side_walk}.weight"], from_side, SIDE_SCALE, film, every, True)
    view.bar("Ground", -EDGE + 0.15, EDGE - 0.15, SIDE_UP - 0.02, SIDE_UP, 6.0, SOFT, film)
    # Marks on the ground half a metre apart, which go by as the walk goes forward.
    ground = bpy.data.objects.new("side.ground", None)
    film.objects.link(ground)
    for k in range(-24, 25):
        tick = view.bar("Tick", SIDE_SCALE * 0.5 * k - 0.006, SIDE_SCALE * 0.5 * k + 0.006, SIDE_UP + 0.0, SIDE_UP + 0.07, 6.0, SOFT, film)
        tick.parent = ground
    for frame in every:
        ground.location = (SIDE_AT - SIDE_SCALE * (hip_rests + float(by[frame][0])), 0.0, 0.0)
        ground.keyframe_insert(data_path="location", frame=frame + 1)
    left = -EDGE + 0.18
    view.words("The published legs at the scanned hip's width", left, TOP - 0.42, 0.25, film, y=NEAR)
    lines = (
        f"The joint file holds the hips {metres(hips_told['file_m'])} m apart. Its hip bones, laid on a scanned hip, put them {metres(hips_told['scanned_m'])} m apart.",
        "Top: the last of the four walks from the side, with the scanned hip and tail riding on the pelvis.",
        f"Its hips are kept in place and the ground goes by, marked every half metre. Drawn at {SIDE_SCALE:g} of the size below.",
        "Below: four walks from in front, each with one more change. The animal's right is on your left.",
        "Blue ball: the mass centre. Blue tick under the ground: the place under it. Dark ticks: the feet's lines.",
        "Blue bar: how far the pelvis goes from side to side.",
    )
    for k, line in enumerate(lines):
        view.words(line, left, TOP - 0.72 - 0.19 * k, 0.118, film, SOFT, y=NEAR)
    now = view.words("", left, SIDE_UP - 0.48, 0.14, film, INK, y=NEAR)
    now.name = "Now"
    for k, credit in enumerate((f"{LEG_CREDIT} · {TAIL_CREDIT}", ANIMALS, OWN)):
        view.words(credit, left, -0.94 - 0.13 * k, 0.078, film, SOFT, y=NEAR)
    camera = view.side_camera("Film", -EDGE, EDGE, FOOT, TOP, *FILM_PX)
    camera.name = "Film"

    # The second picture's scene: the five tracks from in front at one frame.
    plan = view.group("Tracks")
    wide = len(tracks) * PITCH
    for k, one in enumerate(tracks):
        at_x = (k - (len(tracks) - 1) / 2) * PITCH
        where = in_front(at_x, feet_middle(cases["wide_midline"]["feet"]["lines_z"]), -20.0)
        stage(f"track{k}", poses[f"wide_midline.{k}.world"], order, where, leg, [scan["hip"]], pelvis, plan, [still], False)
        marks(f"track{k}", poses[f"wide_midline.{k}.weight"], where, 1.0, plan, [still], False)
        view.bar("Midline", at_x - 0.004, at_x + 0.004, -20.0, -16.25, 6.0, SOFT, plan)
        carried_bar(at_x, one["pelvis_right_m"], -16.14, plan)
        said = "feet under the hips" if k == 0 else ("feet on one line" if one["track_m"] == 0 else "feet set in")
        foot_ticks(at_x, one["track_m"], -20.0, plan)
        view.words(said, at_x, -20.34, 0.115, plan, INK, align="CENTER", y=NEAR)
        view.words(f"{metres(one['track_m'])} m apart", at_x, -20.52, 0.115, plan, INK, align="CENTER", y=NEAR)
        knees = max(-one["joints"][name]["used"][0] for name in ("knee_varus", "knee_varus_L"))
        hip_out = max(one["joints"][name]["used"][1] for name in ("hip_abduction", "hip_abduction_L"))
        view.words(f"a knee bent in up to {knees:.1f}°", at_x, -20.7, 0.1, plan, SOFT, align="CENTER", y=NEAR)
        view.words(f"a hip out up to {hip_out:.1f}°", at_x, -20.86, 0.1, plan, SOFT, align="CENTER", y=NEAR)
    view.bar("Ground", -wide / 2, wide / 2, -20.025, -20.0, 6.0, SOFT, plan)
    plan_left = -wide / 2 + 0.05
    view.words("The feet set towards one line", plan_left, -14.92, 0.25, plan, y=NEAR)
    plan_lines = (
        f"The legs with their hips {metres(hips_told['scanned_m'])} m apart and the mass centre on the midline, at one frame of five walks:",
        "the weight over the right foot and the left foot carried. From left to right each foot is set further in.",
        "Seen from in front, so the animal's right is on your left. The dark ticks are the feet's lines.",
        "The file lets a hip swing the leg out to the side and not in, so a leg reaches in by bending at the knee.",
    )
    for k, line in enumerate(plan_lines):
        view.words(line, plan_left, -15.22 - 0.19 * k, 0.118, plan, SOFT, y=NEAR)
    for k, credit in enumerate((f"{LEG_CREDIT} · {TAIL_CREDIT}", ANIMALS, OWN)):
        view.words(credit, plan_left, -21.12 - 0.13 * k, 0.078, plan, SOFT, y=NEAR)
    plan_box = (-wide / 2 - 0.15, wide / 2 + 0.15, -21.55, -14.5)
    plan_px = (1500, 2 * round(1500 * (plan_box[3] - plan_box[2]) / (plan_box[1] - plan_box[0]) / 2))
    view.side_camera("Tracks", *plan_box, *plan_px).name = "TracksCamera"

    # Saved, opened again and held against the matrices before anything is drawn.
    args.blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.blend))
    bpy.ops.wm.open_mainfile(filepath=str(args.blend), use_scripts=False)
    scene = bpy.context.scene
    checked = sorted({0, still, count // 2, count - 1})
    worst = 0.0
    for frame in checked:
        scene.frame_set(frame + 1)
        bpy.context.view_layer.update()
        for name, set_to in held.items():
            worst = max(worst, float(np.abs(np.array(bpy.data.objects[name].matrix_world) - set_to[frame]).max()))
    if worst > SAVED or scene.frame_end != count:
        raise SystemExit(f"bones hip walk view: opened again, the saved file's segments are up to {worst:.3g} m from where they were set")
    film, plan = bpy.data.collections["Film"], bpy.data.collections["Tracks"]
    now = bpy.data.objects["Now"]
    doing = ["standing"]
    for move in moves:
        doing += [move["says"]] * move["frames"]
    if len(doing) != count:
        raise SystemExit("bones hip walk view: the walk's moves do not make up its frames")

    def at_frame(frame: int) -> None:
        scene.frame_set(frame + 1)
        now.data.body = f"frame {frame + 1} of {count} · {doing[frame]}"
        bpy.context.view_layer.update()

    at_frame(still)
    view.only(film)
    width = 1500
    high = 2 * round(width * FILM_PX[1] / FILM_PX[0] / 2)
    view.draw(args.out / "walks.png", bpy.data.objects["Film"], width, high, args.publish / "walks.webp" if args.publish else None)
    view.only(plan)
    view.draw(args.out / "tracks.png", bpy.data.objects["TracksCamera"], *plan_px, args.publish / "tracks.webp" if args.publish else None)
    drawn = {
        "about": "what the picture tool found when it opened its saved scene again, before it drew anything from it: how many segments it held"
        " against the matrices the walking tool wrote, at which frames, the most any was off in metres, and how far off stops the tool",
        "version": table["version"],
        "blender": bpy.app.version_string,
        "walks": [walk.format(last=last) for walk, _, _ in FILMED],
        "from_the_side": side_walk,
        "pictures_show_frame": still + 1,
        "frames": count,
        "reopened": {"segments": len(held), "at_frames": [frame + 1 for frame in checked], "worst_m": float(f"{worst:.2g}"), "stops_above_m": SAVED},
    }
    if args.publish:
        (args.publish / "drawn.json").write_text(json.dumps(drawn, indent=2) + "\n", encoding="utf-8")
    said: dict[str, Any] = {"pictures": [str(args.out / "walks.png"), str(args.out / "tracks.png")], "blend": str(args.blend), **drawn}
    del said["about"]
    if not args.film:
        print(json.dumps(said))
        return
    folder = args.out / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    view.only(film)
    scene.render.image_settings.file_format = "PNG"
    scene.display.render_aa = "8"
    scene.camera = bpy.data.objects["Film"]
    scene.render.resolution_x, scene.render.resolution_y = FILM_PX
    for frame in every:
        at_frame(frame)
        scene.render.filepath = str(folder / f"{frame + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    made = args.out / "hip-walk.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(made)],
        check=True,
    )
    print(json.dumps({**said, "film": str(made), "frames": count}))


if __name__ == "__main__":
    main()
