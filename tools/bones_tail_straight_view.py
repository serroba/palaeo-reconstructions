"""Draw what setting the scanned tail's joints straight by a rule does to the tail, and how far it then bends.

    blender --background --python tools/bones_tail_straight_view.py -- --publish docs/bones/v9 --film

Reads the tables `tools/bones_tail_straight.py` wrote, the tables the
range and facets tools wrote of the tail as the scan has it and of the
two posed tails, and the bones and joints `tools/bones_tail.py` wrote.
Three pictures:

- the tail as the scan has it, with its joints set half of the way and
  all of the way to parallel ends, from the right side at one scale;
- how far the two ends at each joint are from parallel by each of the two
  measures of an end, and how far each vertebra's own two ends close
  towards each other below or above;
- how far the joints bend, summed along the tail, from each of the three
  poses.

With `--film` the tail is filmed going from where the scan has it to all
of the way and back. The poses in between are the rule's and no way a
tail was held.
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

import bones_tail_straight as tool
import bones_view as view
import bpy
import numpy as np
from bones import straight
from bones_tail_range_view import GRID, SPECIMEN, emptied, framed, tone
from bones_view import BLUE, FPS, INK, PALE, SOFT, TAIL_CREDIT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs" / "bones" / "v9"
RANGE = ROOT / "docs" / "bones" / "v7" / "range.json"
FACETS = ROOT / "docs" / "bones" / "v8" / "facets.json"
OWN = "Posed here by a rule, to see what the rule does · not known to be a pose a tail was held in · not reviewed by a specialist"
# The three poses, lightest to darkest by how far the rule has been followed.
LIGHT = (0.56, 0.70, 0.91, 1.0)
GREY = (0.62, 0.64, 0.68, 1.0)
AMBER = (0.95, 0.65, 0.0, 1.0)
POSES = (("as the scan has it", 0.0, GREY), ("half of the way", 0.5, LIGHT), ("all of the way", 1.0, BLUE))
# The animal's axes in Blender's: X forward, Z up, Y to the left.
SEEN = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=tool.SHAPES, help="the bones and ends tools/bones_tail.py wrote with --build")
    parser.add_argument("--joints", type=Path, default=tool.JOINTS)
    parser.add_argument("--tables", type=Path, default=TABLES, help="the folder with the tables of the straightening and of the posed tails bent")
    parser.add_argument("--range", type=Path, default=RANGE, help="the range table of the tail as the scan has it")
    parser.add_argument("--facets", type=Path, default=FACETS, help="the facets table of the tail as the scan has it")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v9" / "views")
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--seconds", type=float, default=8.0, help="how long the film is")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def credits(left: float, top: float, into: Any, size: float) -> None:
    for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
        view.words(credit, left, top - 1.5 * size * k, size, into, SOFT)


def seated(placed: straight.Placed, depth: float = 0.0) -> Matrix:
    """Where Blender puts a bone that has been placed, with the picture's depth added: farther from the camera when greater."""
    out = np.eye(4)
    out[:3, :3] = SEEN @ placed.turn @ SEEN.T
    out[:3, 3] = SEEN @ placed.shift + [0.0, depth, 0.0]
    return Matrix(out.tolist())


class Copy:
    """One copy of the tail's bones in the picture, each a Blender object that a placing moves."""

    def __init__(self, found: tool.Tail, colour: Any, into: Any, depth: float, hip: bool = True) -> None:
        self.depth = depth
        self.held: list[list[Any]] = []
        for k, link in enumerate(found.holds):
            things = []
            for name in link:
                if k or hip:
                    thing = view.solid(name, found.shapes[name][0], found.shapes[name][1], colour(name) if callable(colour) else colour, into)
                    things.append(thing)
            self.held.append(things)

    def place(self, placed: list[straight.Placed]) -> None:
        for things, here in zip(self.held, placed, strict=True):
            for thing in things:
                thing.matrix_world = seated(here, self.depth)


def reach(found: tool.Tail, placed: list[straight.Placed]) -> tuple[np.ndarray, np.ndarray]:
    """The least and the greatest of every corner of a placed tail, in the picture's axes: forward and up."""
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    for k, link in enumerate(found.holds):
        for name in link:
            points = placed[k].put(found.shapes[name][0])[:, :2]
            low, high = np.minimum(low, points.min(axis=0)), np.maximum(high, points.max(axis=0))
    return low, high


def axis(x0: float, z0: float, wide: float, scale: float, top: float, tick: float, into: Any, below: float = 0.0) -> None:
    """A chart's line at nought and its grid, with the degrees written at its left."""
    view.bar("Line", x0, x0 + wide, z0 - 0.004, z0 + 0.004, 0.0, INK, into)
    view.words("0°", x0 - 0.06, z0 - 0.035, 0.1, into, SOFT, align="RIGHT")
    for sign, far in ((1, top), (-1, below)):
        for k in range(1, int(far / tick) + 1):
            height = z0 + sign * k * tick * scale
            view.bar("Grid", x0, x0 + wide, height - 0.002, height + 0.002, 0.2, GRID, into)
            view.words(f"{sign * k * tick:.0f}°", x0 - 0.06, height - 0.035, 0.1, into, SOFT, align="RIGHT")


def numbered(count: int, x0: float, step: float, z: float, into: Any) -> None:
    for number in (1, *range(5, count + 1, 5), count):
        view.words(str(number), x0 + (number - 0.5) * step, z, 0.1, into, SOFT, align="CENTER")


def summed(told: dict[str, Any], bent: dict[str, Any]) -> dict[str, list[float]]:
    """The least, the mean and the greatest sum along a tail for each way: to the sides from its range table, down and up from its facets table."""
    return {**{way: told["series"]["reach_summed"][way] for way in ("right", "left")}, **{way: bent["series"]["reach_summed"][way] for way in ("down", "up")}}


def main() -> None:
    args = arguments()
    joints = json.loads(args.joints.read_text(encoding="utf-8"))
    main_ = json.loads((args.tables / tool.MAIN).read_text(encoding="utf-8"))
    found = tool.read(args.shapes, joints)
    root, ends = tool.ends(found, tool.POSED_BY)
    series, posed = main_["series"], main_["posed"][tool.POSED_BY]
    count = series["joints"]
    emptied()
    args.out.mkdir(parents=True, exist_ok=True)

    # The first picture: the tail as the scan has it, half of the way and all of the way, laid over one another.
    first = view.group("Posed")
    placings = [straight.posed(root, ends, share) for _, share, _ in POSES]
    boxes = [reach(found, placed) for placed in placings]
    low, high = np.min([one for one, _ in boxes], axis=0), np.max([one for _, one in boxes], axis=0)
    Copy(found, lambda name: PALE if name == "hip" else GREY, first, 2.0).place(placings[0])
    for (_, _, colour), placed, depth in zip(POSES[1:], placings[1:], (0.0, -2.0), strict=True):
        Copy(found, colour, first, depth, hip=False).place(placed)
    unit = float(high[0] - low[0]) / 60
    left, top = float(low[0]), float(high[1])
    for k, ((said, _, colour), placed, name) in enumerate(zip(POSES, placings, ("as_it_lies", "half", "whole"), strict=True)):
        # Each tail is named at its tip, and again in a key with what it comes to.
        tip = placed[-1].put(ends[-1][1].centre[None])[0]
        told = posed[name]
        view.words(said, float(tip[0]) + unit, float(tip[1]) + (2.2 if name == "as_it_lies" else -1.6) * unit, 1.05 * unit, first)
        x, z = left + 31.0 * unit, top - (14.0 + 3.4 * k) * unit
        view.bar("Key", x, x + 0.9 * unit, z, z + 0.9 * unit, 0.0, colour, first)
        view.words(said, x + 1.5 * unit, z + 0.05 * unit, 1.05 * unit, first)
        moved = "as its authors put it together" if name == "as_it_lies" else f"tip moved {told['tip_moves']:.1f} m · last vertebra turned {told['last_vertebra_turned']:.0f}°"
        view.words(f"{moved} · bent down {told['bent_down'][0]:.0f}° in all", x + 1.5 * unit, z - 1.35 * unit, 0.85 * unit, first, SOFT)
    view.words("The scanned tail with its joints set straight by a rule", left, top + 9.4 * unit, 1.75 * unit, first)
    view.words("Hip to tip, each vertebra is moved as a whole until its front end is parallel to the back end of the vertebra in front and in line with it,", left, top + 7.2 * unit, unit, first, SOFT)
    view.words(f"the gap between them kept. The ends at a joint are {series['turn']['area'][0]:.1f}° from parallel at the median as the scan's authors put the tail together, and", left, top + 5.8 * unit, unit, first, SOFT)
    view.words(f"{series['close_below']} of the {series['vertebrae']} vertebrae have their own two ends closer together below than above, so the rule curls the tail under itself.", left, top + 4.4 * unit, unit, first, SOFT)
    view.words("This is what the rule does to these ends as they were found. It is not known to be a pose a tail was held in. From the right side, at one scale.", left, top + 3.0 * unit, unit, first, SOFT)
    foot = float(low[1])
    credits(left, foot - 4.6 * unit, first, 0.75 * unit)
    view.only(first)
    framed("First", args.out / "posed.png", (left - unit, float(high[0]) + unit, foot - 8.4 * unit, top + 12.4 * unit), 1400, args.publish / "posed.webp" if args.publish else None)
    pictures = [str(args.out / "posed.png")]

    # The second picture: how far the ends at each joint are from parallel by each measure, and how each vertebra's own two ends close.
    second = view.group("Ends")
    wide, x0, tall = 8.2, 0.0, 1.5
    step = wide / count
    margin = x0 - 0.45
    upper, lower = 2.5, 0.0
    scale = tall / 25.0
    axis(x0, upper, wide, scale, 25.0, 5.0, second)
    for joint, (area, edge) in enumerate(zip(main_["moves"]["area"], main_["moves"]["edge"], strict=True), start=1):
        middle = x0 + (joint - 0.5) * step
        view.bar("Bar", middle - 0.3 * step, middle + 0.3 * step, upper, upper + float(area[1]) * scale, -0.1, BLUE, second)
        view.bar("Tick", middle - 0.45 * step, middle + 0.45 * step, upper + float(edge[1]) * scale - 0.011, upper + float(edge[1]) * scale + 0.011, -0.3, INK, second)
    numbered(count, x0, step, upper - 0.2, second)
    view.words("What the rule has to go on: the ends of the centra", margin, upper + tall + 0.95, 0.24, second)
    view.words("How far the two ends that face each other at each joint are from parallel, as the scan lies", x0, upper + tall + 0.34, 0.15, second)
    view.bar("Key", x0, x0 + 0.12, upper + tall + 0.1, upper + tall + 0.22, 0.0, BLUE, second)
    view.words("an end's direction from its triangles, each counted by its area", x0 + 0.17, upper + tall + 0.11, 0.1, second)
    view.bar("Key", x0 + 4.0, x0 + 4.12, upper + tall + 0.149, upper + tall + 0.171, 0.0, INK, second)
    view.words("the same from the flat sheet closest to the end's outer edge", x0 + 4.17, upper + tall + 0.11, 0.1, second)
    half = 1.0
    scale = half / 15.0
    axis(x0, lower, wide, scale, 15.0, 5.0, second, below=15.0)
    for number, row in enumerate(main_["ends"], start=1):
        middle = x0 + (number - 0.5) * step
        value = max(-15.0, min(15.0, float(row[4])))
        view.bar("Bar", middle - 0.3 * step, middle + 0.3 * step, *sorted((lower, lower + value * scale)), -0.1, BLUE if value > 0 else AMBER, second)
    numbered(count, x0, step, lower - half - 0.26, second)
    view.words("How far each vertebra's own two ends close towards each other", x0, lower + half + 0.34, 0.15, second)
    view.bar("Key", x0, x0 + 0.12, lower + half + 0.1, lower + half + 0.22, 0.0, BLUE, second)
    view.words(f"closer together below: {series['close_below']} vertebrae", x0 + 0.17, lower + half + 0.11, 0.1, second)
    view.bar("Key", x0 + 4.0, x0 + 4.12, lower + half + 0.1, lower + half + 0.22, 0.0, AMBER, second)
    view.words(f"closer together above: {series['close_above']} vertebrae", x0 + 4.17, lower + half + 0.11, 0.1, second)
    view.words("joint, and the vertebra behind it, numbered from the hip", x0 + wide / 2, lower - half - 0.5, 0.1, second, SOFT, align="CENTER")
    at = lower - half - 0.85
    differ, own = series["turn_measures_differ"], series["own_ends_from_parallel"]
    view.words(
        f"At the median a joint's ends are {series['turn']['area'][0]:.1f}° from parallel by the one measure and {series['turn']['edge'][0]:.1f}° by the other,"
        f" and the two measures give answers {differ[0]:.1f}° apart, {differ[1]:.1f}° at joint {differ[2]}.",
        margin, at, 0.125, second,
    )
    view.words(f"A vertebra's own two ends are {own['area'][0]:.1f}° from parallel at the median by the first measure, and a bar below the line is a vertebra whose ends close above.", margin, at - 0.2, 0.125, second)
    view.words(
        f"The closing below sums to {series['close_below_summed']:.0f}° along the tail. It is the front ends that lean, by {series['front_ends_lean'][0]:.0f}° in all, and the back ends by {abs(series['back_ends_lean'][0]):.1f}°"
        f"{' the other way' if series['back_ends_lean'][0] < 0 else ''}.",
        margin, at - 0.4, 0.125, second,
    )
    view.words(f"Followed all of the way, the rule bends the tail down by {posed['whole']['bent_down'][0]:.0f}°.", margin, at - 0.6, 0.125, second)
    credits(margin, at - 0.9, second, 0.095)
    view.only(second)
    framed("Second", args.out / "ends.png", (x0 - 0.6, x0 + wide + 0.2, at - 1.4, upper + tall + 1.35), 1400, args.publish / "ends.webp" if args.publish else None)
    pictures.append(str(args.out / "ends.png"))

    # The third picture: how far the joints bend, summed along the tail, from each pose.
    tables = [(json.loads(args.range.read_text(encoding="utf-8")), json.loads(args.facets.read_text(encoding="utf-8")))]
    tables += [(json.loads((args.tables / f"{name}-range.json").read_text(encoding="utf-8")), json.loads((args.tables / f"{name}-facets.json").read_text(encoding="utf-8"))) for name in straight.SHARES]
    sums = [summed(told, bent) for told, bent in tables]
    third = view.group("Bent")
    wide, tall = 8.2, 3.0
    top_deg = 100.0 * math.ceil(max(one[way][2] for one in sums for way in one) / 100.0)
    scale = tall / top_deg
    axis(0.0, 0.0, wide, scale, top_deg, 100.0, third)
    ways = (("right", "to the right"), ("left", "to the left"), ("down", "down"), ("up", "up"))
    each = wide / len(ways)
    for g, (way, says) in enumerate(ways):
        for p, ((_, _, colour), one) in enumerate(zip(POSES, sums, strict=True)):
            least, mean, greatest = (float(value) for value in one[way])
            middle = (g + 0.5) * each + (p - 1) * 0.5
            view.bar("Bar", middle - 0.21, middle + 0.21, 0.0, mean * scale, -0.1, colour, third)
            view.bar("Span", middle - 0.012, middle + 0.012, least * scale, greatest * scale, -0.2, INK, third)
            # A half goes up, as the pages write a sum.
            view.words(f"{math.floor(mean + 0.5):.0f}°", middle, greatest * scale + 0.06, 0.11, third, align="CENTER")
        view.words(says, (g + 0.5) * each, -0.24, 0.13, third, align="CENTER")
    x = 0.0
    for said, _, colour in POSES:
        view.bar("Key", x, x + 0.12, tall + 0.3, tall + 0.42, 0.0, colour, third)
        view.words(said, x + 0.17, tall + 0.31, 0.1, third)
        x += 0.45 + 0.058 * len(said)
    view.words("How far the tail's joints bend, summed along the tail, from each pose", 0.0, tall + 1.06, 0.24, third)
    view.words("Each joint is bent alone by the experiment of Jones et al. (2021), as in the two studies before: a bar is the mean of a joint's runs summed over the", -0.45, tall + 0.78, 0.125, third, SOFT)
    view.words(f"{count} joints, and the line through it the least and the greatest. Bends down and up have the limit on the zygapophyses, on marks found from the bones.", -0.45, tall + 0.6, 0.125, third, SOFT)
    found_sides = [bent["series"]["sides_found"] for _, bent in tables]
    view.words(
        "A pair of marks was found on both sides, one side and neither side of " + ", ".join(f"{both}, {one} and {none} joints {said}" for (both, one, none), (said, _, _) in zip(found_sides, POSES, strict=True)) + ".",
        -0.45, -0.62, 0.115, third,
    )
    credits(-0.45, -0.9, third, 0.095)
    view.only(third)
    framed("Third", args.out / "bent.png", (-0.6, wide + 0.2, -1.4, tall + 1.5), 1400, args.publish / "bent.webp" if args.publish else None)
    pictures.append(str(args.out / "bent.png"))
    if not args.film:
        print(json.dumps({"pictures": pictures}))
        return

    # The film: the tail going from where the scan has it to all of the way and back.
    scene = bpy.context.scene
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    each_ = round(args.seconds * FPS)
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    across = max(float(high[0] - low[0]) / 0.9, float(high[1] - low[1]) / 0.62)
    half_ = across / 2
    shot = view.group("Film")
    data = bpy.data.cameras.new("Film")
    data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", across, 0.1, 200.0
    camera = bpy.data.objects.new("Film", data)
    camera.location, camera.rotation_euler = (float(low[0] + high[0]) / 2, -60.0, float(low[1] + high[1]) / 2 + 0.06 * across), (math.radians(90), 0, 0)
    shot.objects.link(camera)
    view.caption("The scanned tail with its joints set straight by a rule", camera, -half_ * 0.93, half_ * 0.88, across * 0.03, shot)
    now = view.caption("", camera, -half_ * 0.93, half_ * 0.785, across * 0.03, shot, BLUE)
    view.caption("each vertebra moved until its front end is parallel to the end in front of it · from the right side", camera, -half_ * 0.93, half_ * 0.70, across * 0.0195, shot, SOFT)
    view.caption("grey: the tail as the scan's authors put it together · blue: not known to be a pose a tail was held in", camera, -half_ * 0.93, half_ * 0.63, across * 0.0195, shot, SOFT)
    for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
        view.caption(credit, camera, -half_ * 0.93, -half_ * (0.84 + 0.045 * k), across * 0.0118, shot, SOFT)
    Copy(found, lambda name: PALE if name == "hip" else GREY, shot, 2.0).place(placings[0])
    moving = Copy(found, tone, shot, 0.0, hip=False)
    view.only(shot)
    scene.camera = camera
    was = ends[-1][1].centre
    for step_ in range(each_):
        # There, a rest, and back, at one rate.
        part = step_ / (each_ - 1)
        share = min(1.0, part / 0.45) if part <= 0.55 else max(0.0, (1.0 - part) / 0.45)
        placed = straight.posed(root, ends, share)
        moving.place(placed)
        tip = placed[-1].put(was[None])[0]
        now.data.body = f"now {100 * share:.0f}% of the way · the tip {float(np.linalg.norm(tip - was)):.1f} m from where the scan has it"
        scene.render.filepath = str(frames / f"{step_ + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    film = args.out / "tail-straight.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%04d.png"), "-frames:v", str(each_),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(film)],
        check=True,
    )
    print(json.dumps({"pictures": pictures, "film": str(film), "frames": each_}))


if __name__ == "__main__":
    main()
