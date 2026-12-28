"""Draw the marks found on the zygapophyses of the scanned tail, how far each joint bends with them, and the tail bent that far.

    blender --background --python tools/bones_tail_facets_view.py -- --publish docs/bones/v8 --film

Reads the table `tools/bones_tail_facets.py` wrote, the table of
`tools/bones_tail_range.py` it is set beside, and the joints and shapes
`tools/bones_tail.py` wrote. Three pictures:

- the two marks of each side of twelve joints, drawn on the two vertebrae
  they were found on, so that a reader can see what was taken for a pair
  of facets and what was not;
- how far each joint bends down and up: a bar for the mean of its runs
  over a paler bar for the same joint with the zygapophyses not looked
  at, a line from the least to the greatest, and a colour for what
  stopped most of them;
- the tail with every joint bent down and up as far as each table's mean
  says, the earlier table's above and this one's below, at one scale.

`--every` also draws the marks of every joint, seven joints to a sheet,
under `build/`. With `--film` the two tails are filmed bending together,
each joint by the same share of its own reach in both. Every joint is
turned at once and by its own angle, which is what a table would let a
tail do if each joint went as far as it can alone. It is no way a tail
was held.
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
from bones import bend, chain, facets
from bones_tail_range_view import (
    AMBER,
    GRID,
    SPECIMEN,
    Tail,
    emptied,
    framed,
    lifted,
    spread,
    swing,
    tone,
    turns,
)
from bones_view import BLUE, BONE, FPS, INK, PALE, RED, SOFT, TAIL_CREDIT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v8" / "facets.json"
RANGE = ROOT / "docs" / "bones" / "v7" / "range.json"
JOINTS = ROOT / "docs" / "bones" / "v6" / "tail.json"
SHAPES = ROOT / "build" / "bones" / "v6" / "tail.npz"
OWN = "Bent here by the experiment of Jones et al. 2021, with marks found from the bones and not placed by hand · not reviewed by a specialist"
# The colour of the facets among what stops a run: with the red, blue and amber of the other three it passes for
# readers who do not tell red from green.
GREEN = (0.0, 0.62, 0.45, 1.0)
STOPPED = {"overlap": RED, "squeezed": BLUE, "stretched": AMBER, "facets": GREEN, "nothing": SOFT}
SAYS = {"overlap": "the bones overlap", "squeezed": "the rims close too far", "stretched": "the rims open too far", "facets": "the zygapophyses slide too far", "nothing": "nothing, to 45°"}
WAS = (0.84, 0.85, 0.87, 1.0)
# The joints whose marks the first picture shows: the base, the middle and the far tail, with three where no pair was found on a side.
SHOWN = "1,3,7,11,13,18,20,26,32,33,36,40"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones and ends tools/bones_tail.py wrote with --build")
    parser.add_argument("--joints", type=Path, default=JOINTS)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--range", type=Path, default=RANGE)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v8" / "views")
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--shown", default=SHOWN, help="the joints whose marks the first picture shows")
    parser.add_argument("--every", action="store_true", help="also draw the marks of every joint, seven to a sheet")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--seconds", type=float, default=8.0, help="how long the film is")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def most(row: list[float]) -> str:
    """What stopped most of a joint's runs. Where two stopped as many, the one named first."""
    counts = [int(count) for count in row[3:8]]
    return str(facets.STOPS[counts.index(max(counts))])


def credits(left: float, top: float, into: Any, size: float) -> None:
    for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
        view.words(credit, left, top - 1.5 * size * k, size, into, SOFT)


def within(points: np.ndarray, faces: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """The faces of a surface whose corners all lie inside a box of the first two axes."""
    inside = np.all((points[:, :2] >= low) & (points[:, :2] <= high), axis=1)
    kept: np.ndarray = faces[inside[faces].all(axis=1)]
    return kept


def cell(pair: bend.Pair, shapes: chain.Shapes, row: list[float] | None, side: int, at: np.ndarray, wide: float, into: Any, said: str) -> None:
    """One side of one joint: its two vertebrae seen from that side, the hip to the right, with the two marks if a pair was found."""
    own = {name: (np.asarray(shapes[name][0], dtype=np.float64) - pair.centre) @ pair.axes for name in (pair.front[0], pair.hind[0])}
    hind = own[pair.hind[0]]
    # The picture takes the vertebra behind whole and as much of what is in front of it as is as long.
    long = float(hind[:, 0].max() - hind[:, 0].min())
    low = np.array([hind[:, 0].min(), min(hind[:, 1].min(), own[pair.front[0]][:, 1].min())])
    high = np.array([long, max(hind[:, 1].max(), own[pair.front[0]][own[pair.front[0]][:, 0] < long][:, 1].max())])
    scale = 0.86 * wide / float((high - low).max())
    middle = (low + high) / 2

    def placed(points: Any) -> np.ndarray:
        out = np.array(points, dtype=np.float64).reshape(-1, 3).copy()
        out[:, :2] = (out[:, :2] - middle) * scale + at
        out[:, 2] *= scale * side
        return out

    for name, colour in ((pair.front[0], PALE), (pair.hind[0], BONE)):
        faces = within(own[name], np.asarray(shapes[name][1]), low, high)
        view.solid(f"{name} {said}", placed(own[name]), faces if side == 1 else faces[:, ::-1], colour, into)
    foot = at[1] - 0.5 * wide
    if row is None:
        view.words(f"{said}: no pair", at[0] - 0.46 * wide, foot - 0.11 * wide, 0.042 * wide, into, SOFT)
    else:
        for mark, colour in ((row[2:5], RED), (row[5:8], BLUE)):
            where = placed((np.array(mark) - pair.centre) @ pair.axes)[0]
            view.ball("Mark", view.blender(where[None, :])[0] + [0.0, -0.5 * wide, 0.0], 0.013 * wide, colour, into)
        view.words(f"{said}: overlap {100 * row[0]:.1f} cm", at[0] - 0.46 * wide, foot - 0.11 * wide, 0.042 * wide, into)
    # Five centimetres of bone, at this cell's scale.
    view.bar("Scale", at[0] + 0.46 * wide - 0.05 * scale, at[0] + 0.46 * wide, foot - 0.034 * wide, foot - 0.026 * wide, 0.0, INK, into)


def sheet(name: str, numbers: list[int], pairs: list[bend.Pair], shapes: chain.Shapes, table: dict[str, Any], columns: int, lines: tuple[str, ...], path: Path, publish: Path | None, wide_px: int) -> None:
    """The marks of some joints: each joint's right side over its left side, which is drawn mirrored so that the hip stays to the right."""
    into = view.group(name)
    wide, tall = 1.0, 1.22
    rows = math.ceil(len(numbers) / columns)
    for k, number in enumerate(numbers):
        column, band = k % columns, k // columns
        for line, (side, sign) in enumerate((("right", 1), ("left", -1))):
            at = np.array([column * 1.08 * wide, -(2 * band + line) * tall - band * 0.12])
            row = table["rest"][number - 1][0 if side == "left" else 1]
            cell(pairs[number - 1], shapes, row, sign, at, wide, into, f"joint {number}, {side}" + (", mirrored" if sign < 0 else ""))
    left, right = -0.56 * wide, (columns - 1) * 1.08 * wide + 0.56 * wide
    size = (right - left) / 100
    top = 0.5 * wide + 0.6 * size
    for k, line in enumerate(reversed(lines)):
        first = k == len(lines) - 1
        view.words(line, left, top + 1.5 * size * k + (1.2 * size if first else 0.0), 1.75 * size if first else size, into, INK if first else SOFT)
    foot = -(2 * rows - 1) * tall - (rows - 1) * 0.12 - 0.5 * wide - 0.2 * wide
    credits(left, foot - 1.2 * size, into, 0.85 * size)
    view.only(into)
    framed(name, path, (left - size, right + size, foot - 5.4 * size, top + 1.5 * size * len(lines) + 3.4 * size), wide_px, publish)


def chart(table: dict[str, Any], was: dict[str, Any], x0: float, z0: float, wide: float, half: float, into: Any) -> list[str]:
    """Bends up above the line and bends down below it, a bar to a joint, over what the joint did with the zygapophyses not looked at."""
    count = len(table["reach"]["up"])
    step, top = wide / count, bend.CAP
    scale = half / top
    view.bar("Line", x0, x0 + wide, z0 - 0.004, z0 + 0.004, 0.0, INK, into)
    for k in range(1, int(top / 10.0) + 1):
        for sign in (1, -1):
            height = z0 + sign * k * 10.0 * scale
            view.bar("Grid", x0, x0 + wide, height - 0.002, height + 0.002, 0.2, GRID, into)
            view.words(f"{k * 10.0:.0f}°", x0 - 0.06, height - 0.035, 0.1, into, SOFT, align="RIGHT")
    view.words("0°", x0 - 0.06, z0 - 0.035, 0.1, into, SOFT, align="RIGHT")
    shown = []
    for way, sign in (("up", 1), ("down", -1)):
        view.words(facets.way(way).says, x0 + wide, z0 + sign * (half + 0.03) - (0.0 if sign > 0 else 0.09), 0.1, into, SOFT, align="RIGHT")
        for joint, (row, old) in enumerate(zip(table["reach"][way], was["reach"][way], strict=True), start=1):
            middle = x0 + (joint - 0.5) * step
            least, mean, greatest = (float(value) * scale for value in row[:3])
            view.bar("Was", middle - 0.42 * step, middle + 0.42 * step, *sorted((z0, z0 + sign * float(old[1]) * scale)), 0.1, WAS, into)
            if mean > 0:
                view.bar("Bar", middle - 0.28 * step, middle + 0.28 * step, *sorted((z0, z0 + sign * mean)), -0.1, STOPPED[most(row)], into)
                shown.append(most(row))
            if greatest > least:
                view.bar("Span", middle - 0.045 * step, middle + 0.045 * step, *sorted((z0 + sign * least, z0 + sign * greatest)), -0.2, INK, into)
    # Across each bar that drops: the same with the chevrons counted.
    for joint, row in enumerate(table["with_chevrons"]["down"], start=1):
        height = z0 - float(row[1]) * scale
        view.bar("Tick", x0 + (joint - 0.95) * step, x0 + (joint - 0.05) * step, height - 0.011, height + 0.011, -0.3, INK, into)
    for joint in (1, *range(5, count + 1, 5), count):
        view.words(str(joint), x0 + (joint - 0.5) * step, z0 - half - 0.26, 0.1, into, SOFT, align="CENTER")
    return shown


def main() -> None:
    args = arguments()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    was = json.loads(args.range.read_text(encoding="utf-8"))
    joints = json.loads(args.joints.read_text(encoding="utf-8"))
    series = table["series"]
    try:
        pairs, shapes = bend.handed(args.shapes, joints, 1e-3)
        centres, axes, holds, _ = chain.handed(args.shapes, np.array([row[:3] for row in joints["joints"]]), joints["model"]["allow_deg"], 1e-3)
    except ValueError as error:
        raise SystemExit(f"bones tail facets view: {error}") from error
    count = series["joints"]
    if len(pairs) != count or len(was["reach"]["down"]) != count:
        raise SystemExit("bones tail facets view: the shapes and the tables handed over do not tell of the same joints")
    try:
        chosen = [int(number) for number in args.shown.split(",")]
    except ValueError:
        chosen = []
    if not chosen or min(chosen) < 1 or max(chosen) > count:
        raise SystemExit(f"bones tail facets view: --shown takes joints from 1 to {count}, as 3,20,33")
    root = holds[0][0]
    model, meshes = chain.jointed("the scanned tail, bent", centres, axes, holds, bend.CAP, shapes)
    emptied()
    args.out.mkdir(parents=True, exist_ok=True)
    both, one, none = series["sides_found"]

    # The first picture: the marks, drawn on the bones they were found on.
    lines = (
        "The two marks found on each side of twelve of the tail's joints",
        "Red: the foremost corner of the process of the vertebra behind that reaches forward past the joint. Blue: the rearmost corner of the vertebra in front",
        "that lies near that process. What lies between them along the tail is taken for how far the two zygapophyses overlap. The experiment's authors place",
        f"such marks by hand. Here they are found: on both sides of {both} joints, on one side of {one} and on neither side of {none}. The bar under each is 5 cm.",
    )
    sheet("Marks", chosen, pairs, shapes, table, 6, lines, args.out / "marks.png", args.publish / "marks.webp" if args.publish else None, 1600)
    pictures = [str(args.out / "marks.png")]
    if args.every:
        for k in range(0, count, 7):
            numbers = list(range(k + 1, min(k + 7, count) + 1))
            said = (f"The marks found at joints {numbers[0]} to {numbers[-1]}", "Red: on the vertebra behind. Blue: on the vertebra in front. Each joint's right side is over its left, which is mirrored. The bar under each is 5 cm.")
            sheet(f"Every {k}", numbers, pairs, shapes, table, 7, said, args.out / f"marks-{numbers[0]:02d}-{numbers[-1]:02d}.png", None, 2400)
            pictures.append(str(args.out / f"marks-{numbers[0]:02d}-{numbers[-1]:02d}.png"))

    # The second picture: how far each joint bends down and up, over what it did before.
    second = view.group("Reach")
    wide, half, left = 8.2, 2.0, 0.0
    shown = chart(table, was, left, 0.0, wide, half, second)
    margin = left - 0.45
    summed, before, hung, hung_before = (series[key] for key in ("reach_summed", "reach_summed_before", "with_chevrons_summed", "with_chevrons_summed_before"))
    stopped = series["reach_stopped_by"]
    view.words(f"How far each of the tail's {count} joints bends up and down, zygapophyses counted", margin, 2.95, 0.24, second)
    view.words("A bend down stops when the zygapophyses of the two vertebrae have drawn apart by more than a share of how far they overlap", margin, 2.65, 0.125, second, SOFT)
    view.words("at rest, and a bend up when they have slid over each other by more than that share (Jones et al. 2021).", margin, 2.47, 0.125, second, SOFT)
    view.words("joint, numbered from the hip", left + wide / 2, -half - 0.5, 0.1, second, SOFT, align="CENTER")
    at = -half - 0.8
    view.words("A bar is the mean of a joint's runs, the line through it their least and greatest. Its colour is what stopped most of them:", margin, at, 0.1, second, SOFT)
    x = margin
    for stop in (stop for stop in facets.STOPS if stop in shown):
        view.bar("Key", x, x + 0.12, at - 0.2, at - 0.08, 0.0, STOPPED[stop], second)
        view.words(SAYS[stop], x + 0.17, at - 0.19, 0.1, second)
        x += 0.3 + 0.058 * len(SAYS[stop])
    view.bar("Key", margin, margin + 0.12, at - 0.41, at - 0.29, 0.0, WAS, second)
    view.words("the paler bar behind: the same joint with the zygapophyses not looked at, as the range study gave it", margin + 0.17, at - 0.4, 0.1, second)
    view.bar("Key", margin, margin + 0.12, at - 0.565, at - 0.543, 0.0, INK, second)
    view.words("across a bar that drops: the same with each chevron counted with the vertebra behind its joint", margin + 0.17, at - 0.59, 0.1, second)
    view.words(
        f"Summed along the tail: {summed['down'][1]:.0f}° down and not {before['down'][1]:.0f}°, {summed['up'][1]:.0f}° up and not {before['up'][1]:.0f}°."
        f" With the chevrons counted, {hung['down'][1]:.0f}° down and not {hung_before['down'][1]:.0f}°.",
        margin, at - 0.95, 0.125, second,
    )
    view.words(
        f"The zygapophyses stop {stopped['down'][3]} of the {series['runs']} runs down and {stopped['up'][3]} of those up."
        f" Marks were found on both sides of {both} joints, on one side of {one} and on neither side of {none}.",
        margin, at - 1.15, 0.125, second,
    )
    credits(margin, at - 1.45, second, 0.095)
    view.only(second)
    framed("Second", args.out / "reach.png", (left - 0.6, left + wide + 0.2, at - 1.95, 3.35), 1400, args.publish / "reach.webp" if args.publish else None)
    pictures.append(str(args.out / "reach.png"))

    # The third picture: the tail bent down and up as far as each table says, the earlier one above.
    third = view.group("Bent")
    tables = ((was, "With the zygapophyses not looked at, as the range study gave it"), (table, "With the zygapophyses looked at"))
    boxes = []
    for told, _ in tables:
        found = [spread(model, meshes, root, values, np.eye(4)) for values in ({}, turns(told, "down"), turns(told, "up"))]
        boxes.append((np.min([low for low, _ in found], axis=0), np.max([high for _, high in found], axis=0)))
    drop = float(boxes[0][0][2] - 1.3 - boxes[1][1][2])
    places = (np.eye(4), lifted(drop))
    for (told, _), place in zip(tables, places, strict=True):
        Tail(model, meshes, root, PALE, third, place)
        for way in facets.BENDS:
            Tail(model, meshes, root, tone, third, place).pose(turns(told, way))
    x_left = float(min(low[0] for low, _ in boxes)) - 0.3
    x_right = float(max(high[0] for _, high in boxes)) + 0.3
    unit = (x_right - x_left) / 60
    top, foot = float(boxes[0][1][2]), float(boxes[1][0][2]) + drop
    view.words("The tail with every joint bent down and up as far as it is let, all at once", x_left, top + 7.2 * unit, 1.75 * unit, third)
    view.words("Each joint is turned by the mean of its own runs, its chevron counted with the vertebra behind it. It is no way a tail was held:", x_left, top + 5.0 * unit, unit, third, SOFT)
    view.words("each joint was bent alone, and nothing here stops one part of the tail from passing through another. Both are from the right", x_left, top + 3.6 * unit, unit, third, SOFT)
    view.words("side and at one scale. Pale: the tail as the scan has it.", x_left, top + 2.2 * unit, unit, third, SOFT)
    for (told, said), height in zip(tables, (top, float(boxes[1][1][2]) + drop), strict=True):
        sums = told["series"]["with_chevrons_summed"]
        view.words(f"{said} · down {sums['down'][1]:.0f}° and up {sums['up'][1]:.0f}° in all", x_left, height + 0.4 * unit, unit, third)
    credits(x_left, foot - 1.6 * unit, third, 0.75 * unit)
    view.only(third)
    framed("Third", args.out / "bent.png", (x_left - unit, x_right + unit, foot - 5.4 * unit, top + 10.2 * unit), 1400, args.publish / "bent.webp" if args.publish else None)
    pictures.append(str(args.out / "bent.png"))
    if not args.film:
        print(json.dumps({"pictures": pictures}))
        return

    # The film: the two tails bending together, each joint by the same share of its own reach in both.
    scene = bpy.context.scene
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    each = round(args.seconds * FPS)
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    low = np.minimum(boxes[0][0], boxes[1][0] + [0.0, 0.0, drop])
    high = np.maximum(boxes[0][1], boxes[1][1] + [0.0, 0.0, drop])
    across = max((high[0] - low[0]) / 0.9, (high[2] - low[2]) / 0.7)
    half_ = across / 2
    shot = view.group("Film")
    data = bpy.data.cameras.new("Film")
    data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", across, 0.1, 200.0
    camera = bpy.data.objects.new("Film", data)
    camera.location, camera.rotation_euler = (float(low[0] + high[0]) / 2, -60.0, float(low[2] + high[2]) / 2 + 0.045 * across), (math.radians(90), 0, 0)
    shot.objects.link(camera)
    view.caption("Every joint bent down and up as far as it is let", camera, -half_ * 0.93, half_ * 0.88, across * 0.03, shot)
    now = view.caption("", camera, -half_ * 0.93, half_ * 0.785, across * 0.03, shot, RED)
    view.caption("above: the zygapophyses not looked at · below: looked at · from the right side", camera, -half_ * 0.93, half_ * 0.70, across * 0.0195, shot, SOFT)
    view.caption("chevrons counted · every joint at once · no way a tail was held, and not a gait", camera, -half_ * 0.93, half_ * 0.63, across * 0.0195, shot, SOFT)
    for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
        view.caption(credit, camera, -half_ * 0.93, -half_ * (0.84 + 0.045 * k), across * 0.0118, shot, SOFT)
    moving = []
    for (told, _), place in zip(tables, places, strict=True):
        Tail(model, meshes, root, PALE, shot, place)
        moving.append((Tail(model, meshes, root, tone, shot, place), told))
    view.only(shot)
    scene.camera = camera
    for step in range(each):
        # Down first, then up.
        share = swing(step, each)
        way = "down" if share >= 0 else "up"
        for tail, told in moving:
            tail.pose(turns(told, way, abs(share)))
        sums = [told["series"]["with_chevrons_summed"][way][1] for _, told in moving]
        now.data.body = f"now {100 * abs(share):.0f}% of each joint's reach {way} · {abs(share) * sums[0]:.0f}° in all above, {abs(share) * sums[1]:.0f}° below"
        scene.render.filepath = str(frames / f"{step + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    film = args.out / "tail-facets.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%04d.png"), "-frames:v", str(each),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(film)],
        check=True,
    )
    print(json.dumps({"pictures": pictures, "film": str(film), "frames": each}))


if __name__ == "__main__":
    main()
