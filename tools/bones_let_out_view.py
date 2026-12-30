"""Draw the published legs walking with the hip let out by four amounts, with every bone that passes through another marked, and film the four side by side.

Run from the repository root, after `tools/bones_let_out.py` has written the
walks and what they cross:

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_let_out_view.py -- --publish docs/bones/v21 --film

Nothing is solved or measured for the pictures. The legs are staged,
coloured, saved, opened again and held against the matrices, the measures
and Blender's own search for triangles that overlap by the clearance
study's own picture tool (`tools/bones_clear_view.py`), whose self-test
covers it. Amber is a bone of a leg that passes through a bone of the
pelvis, and red one that passes through the other leg.

The first picture is one frame of the film: four walks from in front, by how
far the hip is let out, with a strip over them for each. The second is
three of them standing before the first step, larger.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_clear_view as clearing
import bones_view as view
import bpy
import numpy as np
from bones import clear
from bones_clear_view import AMBER, DOWN, FACING, FAINT, NEAR, RED, Staged, shift
from bones_view import FPS, INK, LEG_CREDIT, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v21" / "let_out.json"
POSES = ROOT / "build" / "bones" / "v21" / "let_out.npz"
BLEND = ROOT / "build" / "bones" / "v21" / "let_out.blend"
OUT = ROOT / "build" / "bones" / "v21" / "views"
OWN = "Hips set as wide as a scanned hip has them · every frame a pose that would stay up if it stopped · not how an animal walks · not reviewed by a specialist"
# The four rules in the order of how far out they lean the hip, and how the feet are set in what is drawn.
LEANS = (("upright", "The rule as written"), ("tinamou", "As far as the tinamou"), ("own", "By its own file"), ("alligator", "As far as the alligator"))
TRIO = ("upright", "own", "alligator")
FEET = "under"
# The film, in pixels and in metres, how far apart its walks stand, and its strips.
FILM_PX = (1080, 1620)
EDGE, FOOT, TOP = 3.0, -1.2, 7.8
PITCH = 1.4
STRIP = (-2.75, 2.75)
STRIP_UP, STRIP_PITCH, STRIP_TALL = 4.4, 0.5, 0.2
# The second picture: how far under the film it is drawn, and where across it its three pairs of legs stand.
CLOSE_UP = -20.0
CLOSE = (-1.35, 0.0, 1.35)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="every walk's poses and measures, from tools/bones_let_out.py")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the scene is saved before it is drawn")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def worst(held: Any, down: Any) -> int:
    """The middle of the longest run of frames, with one foot down, in which a leg passes through the pelvis: the frame the pictures show."""
    runs = clearing.stretches((np.asarray(held) & ~np.asarray(down)).tolist())
    if not runs:
        raise SystemExit("bones let out view: with the rule as written no leg passes through the pelvis on one foot, so there is nothing to show")
    first, after = max(runs, key=lambda run: run[1] - run[0])
    return (first + after - 1) // 2


def miscoloured(staged: Sequence[Staged], held: Any, pelvis: str, frames: Sequence[int]) -> str | None:
    """The first bone of the open scene that is marked where its walk's measures have it pass through nothing, or is not where they do.

    The shared check holds a bone against the colour it was given. This holds
    it against the walk it is said to be, so one walk's marks cannot stand on
    another's bones.
    """
    for frame in frames:
        bpy.context.scene.frame_set(frame + 1)
        for one in staged:
            through = {
                bone for pairs, key in (("pairs", "crossing"), ("pelvis_pairs", f"{pelvis}.crossing")) for pair, count in zip(held[pairs], held[f"{one.walk}.{key}"][frame], strict=True) if count > 0 for bone in str(pair).split("/")
            }
            for bone, name in one.things.items():
                shade = np.array(bpy.data.objects[name].color)
                if any(float(np.abs(shade - mark).max()) < clearing.SHADE for mark in (AMBER, RED)) != (bone in through):
                    return f"{one.walk} frame {frame + 1}: the {bone} is not marked as it was measured"
    return None


def main() -> None:
    args = arguments()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    held = np.load(args.poses, allow_pickle=False)
    names = [str(name) for name in held["walks"]]
    mark = clear.marked(held, names)
    if mark != table["source"]["poses_sha256"] or str(held["marked"]) != mark:
        raise SystemExit("bones let out view: the walks' poses are not the ones the table was written from")
    if any(f"{lean}.{FEET}" not in names for lean, _ in LEANS):
        raise SystemExit("bones let out view: a walk the pictures show was not found")
    count = table["walks"][f"{LEANS[0][0]}.{FEET}"]["frames"]
    order, pelvis = [str(name) for name in held["segments"]], str(held["pelvis"][0])
    parts, hips = [str(name) for name in held["parts"]], [str(name) for name in held["hips"]]
    crossing = {lean: {key: (np.asarray(held[f"{lean}.{FEET}.{name}"]) > 0).any(axis=1) for key, name in (("legs", "crossing"), ("pelvis", f"{pelvis}.crossing"))} for lean, _ in LEANS}
    down = {lean: np.asarray(held[f"{lean}.{FEET}.down"], dtype=bool).all(axis=1) for lean, _ in LEANS}
    for lean, _ in LEANS:
        told = table["walks"][f"{lean}.{FEET}"]
        if any(int(crossing[lean][key].sum()) != told["crossing"][key] for key in ("legs", "pelvis")) or told["frames"] != count:
            raise SystemExit(f"bones let out view: the measures of {lean} are not the ones its table counts")
    shown = worst(crossing[TRIO[0]]["pelvis"], down[TRIO[0]])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = view.studio()
    scene.frame_start, scene.frame_end, scene.render.fps = 1, count, FPS
    args.out.mkdir(parents=True, exist_ok=True)
    meshes = {name: clearing.mesh_of(name, held[f"shape.{name}.corners"], held[f"shape.{name}.faces"]) for name in (*parts, *hips)}
    colours = {lean: clearing.shades(held, f"{lean}.{FEET}", parts, hips) for lean, _ in LEANS}
    every = list(range(count))
    left = -EDGE + 0.18

    def set_up(name: str, lean: str, where: np.ndarray, into: Any, frames: Sequence[int], played: bool) -> Staged:
        walk = f"{lean}.{FEET}"
        return clearing.stage(name, walk, held[f"{walk}.world"], order, where, meshes, hips, pelvis, colours[lean], into, frames, played)

    def let_out(lean: str) -> str:
        """How far out the rule leans the hip and how far out it goes, which the planted feet keep far less."""
        joints = table["walks"][f"{lean}.{FEET}"]["joints"]
        most = max(joints[name]["used"][1] for name in ("hip_abduction", "hip_abduction_L"))
        return f"leans to {round(table['leans'][lean]['hip_abduction'], 1):g}°, opens up to {most:.0f}°"

    def credits(up: float, into: Any) -> None:
        for k, line in enumerate((LEG_CREDIT, OWN)):
            view.words(line, left, up - 0.13 * k, 0.074, into, SOFT, y=NEAR)

    # The film's scene: the four walks from in front, and a strip for each over them.
    film = view.group("Film")
    staged = []
    span = (STRIP[1] - STRIP[0]) / count
    for k, (lean, said) in enumerate(LEANS):
        at_x = (k - (len(LEANS) - 1) / 2) * PITCH
        # The place midway between the feet's lines is where the model has nothing across, give or take what its pelvis is set to one side.
        middle = float(np.mean([held["rest"][order.index(f"femur{side}")][clear.SIDE, 3] for side in ("", "_L")]))
        staged.append(set_up(f"front{k}", lean, shift(at_x + middle, 0.0, 0.0) @ FACING, film, every, True))
        told = table["walks"][f"{lean}.{FEET}"]["crossing"]
        view.words(said, at_x, -0.34, 0.118, film, INK, align="CENTER", y=NEAR)
        view.words(let_out(lean), at_x, -0.51, 0.095, film, SOFT, align="CENTER", y=NEAR)
        view.words(f"through the hip bones: {told['pelvis']}", at_x, -0.68, 0.1, film, SOFT, align="CENTER", y=NEAR)
        low = STRIP_UP + (len(LEANS) - 1 - k) * STRIP_PITCH
        view.words(f"{said} · {let_out(lean)} · {told['pelvis']} of {count} frames", STRIP[0], low + STRIP_TALL + 0.05, 0.105, film, INK, y=NEAR)
        view.bar("Strip", STRIP[0], STRIP[1], low, low + STRIP_TALL, 6.0, FAINT, film)
        # Each layer is drawn half a centimetre nearer than the one under it, as in the clearance study.
        for held_, lane, depth, colour in ((down[lean], (0.0, STRIP_TALL), 5.995, DOWN), (crossing[lean]["legs"], (0.12, 0.17), 5.99, RED), (crossing[lean]["pelvis"], (0.03, 0.17), 5.985, AMBER)):
            for first, after in clearing.stretches(held_.tolist()):
                view.bar("Run", STRIP[0] + first * span, STRIP[0] + after * span, low + lane[0], low + lane[1], depth, colour, film)
    view.bar("Ground", -EDGE + 0.15, EDGE - 0.15, -0.025, 0.0, 6.0, SOFT, film)
    cursor = view.bar("Cursor", -0.007, 0.007, STRIP_UP - 0.06, STRIP_UP + (len(LEANS) - 1) * STRIP_PITCH + STRIP_TALL + 0.03, 5.98, INK, film)
    cursor.name = "Cursor"
    for frame in every:
        cursor.location = (STRIP[0] + (frame + 0.5) * span, 0.0, 0.0)
        cursor.keyframe_insert(data_path="location", frame=frame + 1)
    view.words("T. rex, its legs let out at the hip", left, TOP - 0.42, 0.25, film, y=NEAR)
    for k, line in enumerate(
        (
            "One walk, four rules for the hip. Seen from in front, its right on your left.",
            "Amber: a leg bone and a hip bone passing through each other, which real bones cannot do.",
            "The strips: each walk from first frame to last, amber where that happens. Darker grey: both feet down.",
        )
    ):
        view.words(line, left, TOP - 0.7 - 0.19 * k, 0.116, film, SOFT, y=NEAR)
    credits(FOOT + 0.2, film)
    view.side_camera("Film", -EDGE, EDGE, FOOT, TOP, *FILM_PX).name = "Film"

    # The second picture's scene: standing before the first step by three of the rules, from in front.
    close = view.group("Close")
    stills = []
    edge = CLOSE[-1] + 0.8
    for at_x, lean in zip(CLOSE, TRIO, strict=True):
        world = held[f"{lean}.{FEET}.world"][0]
        middle = float(np.mean([world[order.index(f"femur{end}")][clear.SIDE, 3] for end in ("", "_L")]))
        stills.append(set_up(f"close.{lean}", lean, shift(at_x + middle, 0.0, CLOSE_UP) @ FACING, close, [0], False))
        knees = [float(np.mean([held[f"{one}.{FEET}.world"][0][order.index(f"tibiotarsus{end}")][clear.SIDE, 3] * sign for end, sign in (("", 1.0), ("_L", -1.0))])) for one in (lean, TRIO[0])]
        moved = "the walk so far" if lean == TRIO[0] else f"each knee {100 * (knees[0] - knees[1]):.0f} cm farther out"
        view.words(dict(LEANS)[lean], at_x, CLOSE_UP - 0.26, 0.11, close, INK, align="CENTER", y=NEAR)
        view.words(moved, at_x, CLOSE_UP - 0.42, 0.092, close, SOFT, align="CENTER", y=NEAR)
    view.bar("Ground", -edge + 0.12, edge - 0.12, CLOSE_UP - 0.02, CLOSE_UP, 6.0, SOFT, close)
    top = CLOSE_UP + 4.75
    view.words("Standing, by three rules for the hip", -edge + 0.14, top - 0.33, 0.19, close, y=NEAR)
    view.words("Before the first step, from in front. The feet are planted in the same places.", -edge + 0.14, top - 0.54, 0.088, close, SOFT, y=NEAR)
    view.words("Amber: a leg bone and a hip bone passing through each other.", -edge + 0.14, top - 0.69, 0.088, close, SOFT, y=NEAR)
    for k, line in enumerate((LEG_CREDIT, "Hips set as wide as a scanned hip has them · not reviewed by a specialist")):
        view.words(line, -edge + 0.14, CLOSE_UP - 0.62 - 0.1 * k, 0.058, close, SOFT, y=NEAR)
    box = (-edge, edge, CLOSE_UP - 0.82, top)
    close_px = (1500, 2 * round(1500 * (box[3] - box[2]) / (box[1] - box[0]) / 2))
    view.side_camera("Close", *box, *close_px).name = "CloseCamera"

    # Saved, opened again and held against the matrices, the measures and Blender's own search before anything is drawn.
    clearing.saved_and_opened(args.blend)
    scene = bpy.context.scene
    checked = sorted({0, shown, count // 2, count - 1})
    found = clearing.held_up(staged, held, checked, checked)
    whys = [clearing.failing(found), *(clearing.failing(clearing.held_up([one], held, [0], [0])) for one in stills), miscoloured(staged, held, pelvis, checked), miscoloured(stills, held, pelvis, [0])]
    if any(whys) or scene.frame_end != count:
        raise SystemExit(f"bones let out view: opened again, {next((why for why in whys if why), 'the scene has not the walk\'s frames')}")
    film, close = bpy.data.collections["Film"], bpy.data.collections["Close"]
    scene.frame_set(shown + 1)
    view.only(film)
    view.draw(args.out / "walks.png", bpy.data.objects["Film"], 1500, 2 * round(1500 * FILM_PX[1] / FILM_PX[0] / 2), args.publish / "walks.webp" if args.publish else None)
    view.only(close)
    view.draw(args.out / "close.png", bpy.data.objects["CloseCamera"], *close_px, args.publish / "close.webp" if args.publish else None)
    said_ = {"blender": bpy.app.version_string, "frame_shown": shown + 1, "pairs_asked": found["pairs_asked"], "worst_m": found["worst_m"], "differ": found["differ"], "blend": str(args.blend)}
    if args.film:
        folder = args.out / "frames"
        folder.mkdir(parents=True, exist_ok=True)
        view.only(film)
        scene.render.image_settings.file_format = "PNG"
        scene.display.render_aa = "8"
        scene.camera = bpy.data.objects["Film"]
        scene.render.resolution_x, scene.render.resolution_y = FILM_PX
        for frame in every:
            scene.frame_set(frame + 1)
            scene.render.filepath = str(folder / f"{frame + 1:04d}.png")
            bpy.ops.render.render(write_still=True)
        made = args.out / "let_out.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(folder / "%04d.png"), "-frames:v", str(count)]
            + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(made)],
            check=True,
        )
        said_["film"] = str(made)
    print(json.dumps(said_))


if __name__ == "__main__":
    main()
