"""Draw how far each joint of the scanned tail turns, where its bones overlap at rest, and the tail bent that far.

    blender --background --python tools/bones_tail_range_view.py -- --publish docs/bones/v7 --film

Reads the table `tools/bones_tail_range.py` wrote and the joints and
shapes `tools/bones_tail.py` wrote. Three pictures:

- how far each joint turns each of the six ways: a bar for the mean of the
  eight runs, a line from the least to the greatest, and a colour for what
  stopped most of them;
- the joint whose two vertebrae overlap most before anything is turned,
  with what lies in both in red, and that overlap at every joint;
- the tail with every joint turned as far as the table's mean says, to
  each side and down and up, over the tail as it lies. The drawn tail has
  its chevrons, so the angles are the ones with the chevrons counted.

With `--film` the same bends are filmed. Every joint is turned at once and
by its own angle, which is what the table would let a tail do if each
joint went as far as it can alone. It is no way a tail was held, and a
bend down or up is drawn too large: see `tools/bones/bend.py`.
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
from bones import bend, chain, simm
from bones_view import BLUE, BONE, CHEVRON, FPS, INK, PALE, RED, SOFT, TAIL_CREDIT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v7" / "range.json"
JOINTS = ROOT / "docs" / "bones" / "v6" / "tail.json"
SHAPES = ROOT / "build" / "bones" / "v6" / "tail.npz"
OWN = "Bent here by the experiment of Jones et al. 2021, without its limit on the zygapophyses · not reviewed by a specialist"
SPECIMEN = "Hip and tail of RGM.792000, with elements from BHI 3033 that the mesh does not mark"
# What stopped a turn, and the colour it is drawn in. The three hues were checked apart for the three common kinds of
# colour blindness on this paper; the amber is faint against it, so every chart has its legend and the page its table.
AMBER = (0.95, 0.65, 0.0, 1.0)
STOPPED = {"overlap": RED, "squeezed": BLUE, "stretched": AMBER, "nothing": SOFT}
SAYS = {"overlap": "the bones overlap", "squeezed": "the rims close too far", "stretched": "the rims open too far", "nothing": "nothing, to 45°"}
GRID = (0.80, 0.81, 0.83, 1.0)
# The model's axes in Blender's: X forward, Y up and Z right become X forward, Z up and Y left.
SEEN = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
# Blender's axes turned so that the side camera looks down on the animal from above, its right side lowest.
ABOVE = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
# And so that it looks at a bone from in front of the animal, and from behind it.
FROM_FRONT = np.array([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
FROM_BEHIND = np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones and ends tools/bones_tail.py wrote with --build")
    parser.add_argument("--joints", type=Path, default=JOINTS)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v7" / "views")
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--seconds", type=float, default=6.0, help="how long the film gives each of its two parts")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def tone(name: str) -> Any:
    return CHEVRON if name.startswith("chevron") else PALE if name == "hip" else BONE


def lifted(height: float, across: float = 0.0) -> np.ndarray:
    out = np.eye(4)
    out[0, 3], out[2, 3] = across, height
    return out


class Tail:
    """One copy of the tail's bones in the picture, each a Blender object that a pose moves as the reader of joint files would."""

    def __init__(self, model: simm.Model, meshes: dict[str, simm.Mesh], root: str, colour: Any, into: Any, panel: np.ndarray) -> None:
        self.model, self.root, self.panel = model, root, panel
        self.held: dict[str, list[Any]] = {}
        for segment in model.segments.values():
            for bone in segment.bones:
                mesh = bpy.data.meshes.new(bone)
                mesh.from_pydata(np.asarray(meshes[bone].points).tolist(), [], [list(face) for face in meshes[bone].faces])
                mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
                mesh.update()
                thing = bpy.data.objects.new(bone, mesh)
                thing.color = colour(bone) if callable(colour) else colour
                into.objects.link(thing)
                self.held.setdefault(segment.name, []).append(thing)
        self.pose({})

    def pose(self, values: dict[str, float]) -> None:
        placed = simm.placed(self.model, values, self.root)
        for segment, things in self.held.items():
            matrix = Matrix((self.panel @ SEEN @ placed[segment]).tolist())
            for thing in things:
                thing.matrix_world = matrix


def turns(table: dict[str, Any], way: str, share: float = 1.0) -> dict[str, float]:
    """Every joint's number for one way, each a share of that joint's own mean reach with the chevrons counted."""
    one = next(found for found in bend.WAYS if found.name == way)
    return {f"joint_{joint}_{one.turn}": one.sign * share * float(row[1]) for joint, row in enumerate(table["with_chevrons"][way], start=1)}


def spread(model: simm.Model, meshes: dict[str, simm.Mesh], root: str, values: dict[str, float], panel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least and the greatest of every corner of a posed tail, in the picture's axes."""
    placed = simm.placed(model, values, root)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for segment in model.segments.values():
        matrix = panel @ SEEN @ placed[segment.name]
        for bone in segment.bones:
            points = np.asarray(meshes[bone].points) @ matrix[:3, :3].T + matrix[:3, 3]
            low, high = np.minimum(low, points.min(axis=0)), np.maximum(high, points.max(axis=0))
    return low, high


def most(row: list[float]) -> str:
    """What stopped most of a joint's runs. Where two stopped as many, the one looked at first."""
    counts = [int(count) for count in row[3:7]]
    return str(bend.STOPS[counts.index(max(counts))])


def panel(table: dict[str, Any], above: str, below: str, title: str, x0: float, z0: float, wide: float, half: float, top: float, into: Any) -> None:
    """One chart: a bar for each joint's mean reach one way above the line and the other way below it."""
    step = wide / len(table["reach"][above])
    scale = half / top
    view.bar("Line", x0, x0 + wide, z0 - 0.004, z0 + 0.004, 0.0, INK, into)
    tick = 5.0 if top <= 20 else 10.0
    for k in range(1, int(top / tick) + 1):
        for sign in (1, -1):
            height = z0 + sign * k * tick * scale
            view.bar("Grid", x0, x0 + wide, height - 0.002, height + 0.002, 0.2, GRID, into)
            view.words(f"{k * tick:.0f}°", x0 - 0.06, height - 0.035, 0.1, into, SOFT, align="RIGHT")
    view.words("0°", x0 - 0.06, z0 - 0.035, 0.1, into, SOFT, align="RIGHT")
    view.words(title, x0, z0 + half + 0.1, 0.15, into)
    for way, sign in ((above, 1), (below, -1)):
        says = next(found.says for found in bend.WAYS if found.name == way)
        view.words(says, x0 + wide, z0 + sign * (half + 0.03) - (0.0 if sign > 0 else 0.09), 0.1, into, SOFT, align="RIGHT")
        for joint, row in enumerate(table["reach"][way], start=1):
            middle = x0 + (joint - 0.5) * step
            least, mean, greatest = (min(float(value), top) * scale for value in row[:3])
            if mean > 0:
                view.bar("Bar", middle - 0.32 * step, middle + 0.32 * step, *sorted((z0, z0 + sign * mean)), -0.1, STOPPED[most(row)], into)
            if greatest > least:
                view.bar("Span", middle - 0.05 * step, middle + 0.05 * step, *sorted((z0 + sign * least, z0 + sign * greatest)), -0.2, INK, into)
    for joint in (1, *range(5, len(table["reach"][above]) + 1, 5), len(table["reach"][above])):
        view.words(str(joint), x0 + (joint - 0.5) * step, z0 - half - 0.26, 0.1, into, SOFT, align="CENTER")


def legend(x: float, z: float, into: Any, shown: tuple[str, ...]) -> None:
    view.words("A bar is the mean of eight runs, the line through it their least and greatest. Its colour is what stopped most of them:", x, z, 0.1, into, SOFT)
    at = x
    for stop in shown:
        view.bar("Key", at, at + 0.12, z - 0.2, z - 0.08, 0.0, STOPPED[stop], into)
        view.words(SAYS[stop], at + 0.17, z - 0.19, 0.1, into)
        at += 0.3 + 0.058 * len(SAYS[stop])


def common(one: Any, other: Any) -> tuple[np.ndarray, list[list[int]]]:
    """The surface of what lies in both of two solids, as corners and faces."""
    cut = one.modifiers.new("common", "BOOLEAN")
    cut.operation, cut.object, cut.solver = "INTERSECT", other, "EXACT"
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    shown = one.evaluated_get(graph)
    mesh = shown.to_mesh()
    corners = np.array([list(corner.co) for corner in mesh.vertices]).reshape(-1, 3)
    faces = [list(face.vertices) for face in mesh.polygons]
    shown.to_mesh_clear()
    one.modifiers.remove(cut)
    return corners, faces


def emptied() -> Any:
    """A scene with nothing in it, set to draw plain solids on paper."""
    for thing in list(bpy.data.objects):
        bpy.data.objects.remove(thing)
    return view.studio()


def credits(left: float, top: float, into: Any, size: float = 0.115) -> None:
    for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
        view.words(credit, left, top - 1.5 * size * k, size, into, SOFT)


def framed(name: str, path: Path, box: tuple[float, float, float, float], wide_px: int, publish: Path | None) -> None:
    height = 2 * round(wide_px * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.draw(path, view.side_camera(name, *box, wide_px, height), wide_px, height, publish)


def swing(step: int, each: int) -> float:
    """From rest to one end, to the other and back, at one rate throughout: 0, 1, 0, -1, 0."""
    part = 4.0 * step / (each - 1)
    return part if part <= 1 else 2 - part if part <= 3 else part - 4


def copied(name: str, corners: np.ndarray, faces: list[list[int]], colour: Any, into: Any) -> None:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners.tolist(), [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    thing = bpy.data.objects.new(name, mesh)
    thing.color = colour
    into.objects.link(thing)


def main() -> None:
    args = arguments()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    joints = json.loads(args.joints.read_text(encoding="utf-8"))
    series = table["series"]
    try:
        centres, axes, holds, shapes = chain.handed(args.shapes, np.array([row[:3] for row in joints["joints"]]), joints["model"]["allow_deg"], 1e-3)
    except ValueError as error:
        raise SystemExit(f"bones tail range view: {error}") from error
    if len(centres) != series["joints"]:
        raise SystemExit("bones tail range view: the shapes handed over are not the ones the table was bent from")
    root = holds[0][0]
    # The same joints, allowed to turn as far as the experiment ever takes one.
    model, meshes = chain.jointed("the scanned tail, bent", centres, axes, holds, bend.CAP, shapes)
    emptied()
    args.out.mkdir(parents=True, exist_ok=True)
    count = series["joints"]
    summed, hung = series["reach_summed"], series["with_chevrons_summed"]

    # The first picture: how far each joint turns, six ways.
    first = view.group("Reach")
    wide, half, left = 8.2, 0.95, 0.0
    rows = (("right", "left", "To the sides", 5.5), ("up", "down", "Up and down · too large: the limit on the zygapophyses is not applied", 2.75), ("roll_right", "roll_left", "Rolled", 0.0))
    shown: list[str] = []
    for above, below, title, at in rows:
        top = 5.0 * math.ceil(max(float(row[2]) for way in (above, below) for row in table["reach"][way]) / 5.0)
        panel(table, above, below, title, left, at, wide, half, top, first)
        shown += [most(row) for way in (above, below) for row in table["reach"][way]]
        if below == "down":
            # Across each bar that drops: the same with the chevrons counted.
            step = wide / count
            for joint, row in enumerate(table["with_chevrons"]["down"], start=1):
                height = at - min(float(row[1]), top) * half / top
                view.bar("Tick", left + (joint - 0.95) * step, left + (joint - 0.05) * step, height - 0.011, height + 0.011, -0.3, INK, first)
    margin = left - 0.45
    view.words(f"How far each of the tail's {count} joints turns before its bones stop it", margin, 7.55, 0.24, first)
    view.words("The vertebra behind each joint is turned half a degree at a time until it overlaps the one in front by more than", margin, 7.25, 0.125, first, SOFT)
    view.words("an allowance, or the rims of the two centrum ends that face each other have closed or opened too far (Jones et al. 2021).", margin, 7.07, 0.125, first, SOFT)
    view.words("joint, numbered from the hip", left + wide / 2, -1.45, 0.1, first, SOFT, align="CENTER")
    legend(margin, -1.75, first, tuple(stop for stop in bend.STOPS if stop in shown))
    view.bar("Key", margin, margin + 0.12, -2.185, -2.163, 0.0, INK, first)
    view.words("across a bar that drops: the same with each chevron counted with the vertebra behind its joint", margin + 0.17, -2.21, 0.1, first)
    view.words(
        f"Summed along the tail: {summed['right'][1]:.0f}° to the right, {summed['left'][1]:.0f}° to the left, {summed['down'][1]:.0f}° down and {summed['up'][1]:.0f}° up."
        f" With the chevrons counted, {hung['down'][1]:.0f}° down.",
        margin, -2.6, 0.125, first,
    )
    view.words(
        f"{series['overlap_at_rest']} of the joints' two vertebrae overlap before anything is turned, and the two sides of a joint differ by {series['sides_differ']['to_the_sides'][0]:.1f}° at the median.",
        margin, -2.8, 0.125, first,
    )
    credits(margin, -3.1, first, 0.095)
    view.only(first)
    framed("First", args.out / "reach.png", (left - 0.6, left + wide + 0.2, -3.6, 7.95), 1400, args.publish / "reach.webp" if args.publish else None)

    # The second picture: the joint whose two vertebrae overlap most at rest, and that overlap at every joint.
    second = view.group("Overlap")
    hidden = view.group("Solids")
    worst = int(series["most_overlap_at_rest"][1])
    before, behind = holds[worst - 1][0], holds[worst][0]
    centre = view.blender(centres[worst - 1][None, :])[0]
    solids = {name: view.solid(name, np.asarray(shapes[name][0]), np.asarray(shapes[name][1]), BONE, hidden) for name in (before, behind)}
    corners = {name: np.array([list(corner.co) for corner in solid.data.vertices]) - centre for name, solid in solids.items()}
    faces = {name: [list(face.vertices) for face in solid.data.polygons] for name, solid in solids.items()}
    in_both, shared = common(solids[before], solids[behind])
    in_both = in_both - centre
    reach_ = float(max(np.abs(found).max() for found in corners.values()))
    views = (
        ((before, behind), np.eye(4), True, "both, from the right side"),
        ((before, behind), ABOVE, True, "both, from above"),
        ((behind,), FROM_FRONT, False, f"vertebra {worst} alone, from in front"),
        ((before,), FROM_BEHIND, False, f"vertebra {worst - 1} alone, from behind"),
    )
    span = 2.3 * reach_
    x_left, x_right = -1.15 * reach_, 3 * span + 1.15 * reach_
    size = (x_right - x_left) / 60
    for k, (names, turn, through, said) in enumerate(views):
        place = lifted(0.0, k * span) @ turn
        for name in names:
            copied(f"{name} {k}", corners[name] @ place[:3, :3].T + place[:3, 3], faces[name], BONE if name == behind else PALE, second)
        # What lies in both, a hair larger than it is so that it shows on the surface it is part of. Where both bones
        # are drawn they hide it, and it is drawn nearer the eye than they are.
        middle = in_both.mean(axis=0)
        grown = ((in_both - middle) * 1.004 + middle) @ place[:3, :3].T + place[:3, 3]
        copied(f"In both {k}", grown - [0.0, 3 * reach_ if through else 0.0, 0.0], shared, RED, second)
        view.words(said, k * span, -reach_ - 1.6 * size, 0.9 * size, second, SOFT, align="CENTER")
    view.words(f"Before anything is turned, vertebrae {worst - 1} and {worst} already pass through each other", x_left, reach_ + 6.6 * size, 1.75 * size, second)
    view.words(
        f"What lies in both is red: {100 * series['most_overlap_at_rest'][0]:.1f}% of their surface, the most of any joint. Where both bones are drawn they hide it,", x_left, reach_ + 4.4 * size, size, second, SOFT
    )
    view.words("and it is drawn in front of them. The bones lie as the scan's authors articulated them. The experiment counts", x_left, reach_ + 3.0 * size, size, second, SOFT)
    view.words("an overlap from what it is at rest, so such a joint is bent like the others.", x_left, reach_ + 1.6 * size, size, second, SOFT)
    over = [float(row[0]) for row in table["rest"]]
    tall = 12 * size
    base = -reach_ - 9 * size - tall
    step = (x_right - x_left - 6 * size) / count
    start = x_left + 5 * size
    peak = max(over)
    for joint, share in enumerate(over, start=1):
        if share > 0:
            view.bar("Share", start + (joint - 0.82) * step, start + (joint - 0.18) * step, base, base + tall * share / peak, 0.0, RED if share > bend.ALLOWANCES[1] else SOFT, second)
        if joint in (1, *range(5, count + 1, 5), count):
            view.words(str(joint), start + (joint - 0.5) * step, base - 1.6 * size, 0.9 * size, second, SOFT, align="CENTER")
    view.bar("Line", start, start + count * step, base - 0.04 * size, base + 0.04 * size, 0.0, INK, second)
    for allowance in bend.ALLOWANCES:
        height = base + tall * allowance / peak
        view.bar("Allowance", start, start + count * step, height - 0.03 * size, height + 0.03 * size, 0.2, INK, second)
        view.words(f"{100 * allowance:g}%", start - 0.5 * size, height - 0.3 * size, 0.8 * size, second, SOFT, align="RIGHT")
    view.words(f"{100 * peak:.1f}%", start - 0.5 * size, base + tall - 0.3 * size, 0.8 * size, second, SOFT, align="RIGHT")
    view.words("The overlap of the two vertebrae at each joint before anything is turned, as a share of their surface", start, base + tall + 1.6 * size, 1.15 * size, second)
    view.words("joint, numbered from the hip", start + count * step / 2, base - 3.3 * size, 0.9 * size, second, SOFT, align="CENTER")
    view.words(f"{series['overlap_at_rest']} of {count} overlap. The two lines are the growth the experiment allows in a turn:", start, base - 5.4 * size, size, second, SOFT)
    view.words(f"{series['past_the_larger_allowance_at_rest']} joints, in red, overlap by more than the larger of the two before they are turned.", start, base - 6.8 * size, size, second, SOFT)
    credits(x_left, base - 9.2 * size, second, 0.85 * size)
    view.only(second)
    framed("Second", args.out / "overlap.png", (x_left - size, x_right + size, base - 13.2 * size, reach_ + 9.6 * size), 1400, args.publish / "overlap.webp" if args.publish else None)

    # The third picture: the tail with every joint turned as far as the table's mean says, over the tail as it lies.
    third = view.group("Bent")
    sides = (("down", "up"), ("right", "left"))
    boxes = []
    for place, ways in zip((np.eye(4), ABOVE), sides, strict=True):
        found = [spread(model, meshes, root, values, place) for values in ({}, *(turns(table, way) for way in ways))]
        boxes.append((np.min([low for low, _ in found], axis=0), np.max([high for _, high in found], axis=0)))
    gap = 1.3
    # The view from above goes under the view from the side, its top that far below the other's foot.
    drop = float(boxes[0][0][2] - gap - boxes[1][1][2])
    for place, ways in zip((np.eye(4), lifted(drop) @ ABOVE), sides, strict=True):
        Tail(model, meshes, root, PALE, third, place)
        for way in ways:
            Tail(model, meshes, root, tone, third, place).pose(turns(table, way))
    x_left = float(min(low[0] for low, _ in boxes)) - 0.3
    x_right = float(max(high[0] for _, high in boxes)) + 0.3
    unit = (x_right - x_left) / 60
    top, foot = float(boxes[0][1][2]), float(boxes[1][0][2]) + drop
    view.words("The tail with every joint turned as far as its bones let it, all at once", x_left, top + 7.2 * unit, 1.75 * unit, third)
    view.words("Each joint is turned by the mean of its own eight runs, its chevron counted with the vertebra behind it. That is what", x_left, top + 5.0 * unit, unit, third, SOFT)
    view.words("the table sums to. It is no way a tail was held: each joint was bent alone, and nothing here stops one part of the", x_left, top + 3.6 * unit, unit, third, SOFT)
    view.words("tail from passing through another.", x_left, top + 2.2 * unit, unit, third, SOFT)
    view.words(
        f"from the right side · down {hung['down'][1]:.0f}° and up {hung['up'][1]:.0f}° in all · too large: the limit on the zygapophyses is not applied", x_left, top + 0.4 * unit, unit, third
    )
    view.words(
        f"from above · the animal's left is up · {hung['right'][1]:.0f}° to the right and {hung['left'][1]:.0f}° to the left in all", x_left, float(boxes[1][1][2]) + drop + 0.4 * unit, unit, third
    )
    view.words("pale: the tail as the scan has it", x_left, foot - 1.6 * unit, 0.9 * unit, third, SOFT)
    credits(x_left, foot - 3.6 * unit, third, 0.75 * unit)
    view.only(third)
    framed("Third", args.out / "bent.png", (x_left - unit, x_right + unit, foot - 7.4 * unit, top + 10.2 * unit), 1400, args.publish / "bent.webp" if args.publish else None)
    pictures = [str(args.out / name) for name in ("reach.png", "overlap.png", "bent.png")]
    if not args.film:
        print(json.dumps({"pictures": pictures}))
        return

    # The film: the same bends, from rest to each joint's own reach and back.
    scene = bpy.context.scene
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    each = round(args.seconds * FPS)
    made = 0
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    for from_above, (low, high), one_way, other_way, said in (
        (True, boxes[1], "right", "left", "Every joint turned to each side as far as its bones let it"),
        (False, boxes[0], "down", "up", "Every joint turned down and up as far as its bones let it"),
    ):
        # The words take the top and the foot of the frame: the bones are given the band between them.
        across = max((high[0] - low[0]) / 0.9, (high[2] - low[2]) / 0.64)
        aim, level = float(low[0] + high[0]) / 2, float(low[2] + high[2]) / 2 + 0.055 * across
        half_ = across / 2
        shot = view.group("Film from above" if from_above else "Film from the side")
        data = bpy.data.cameras.new(shot.name)
        data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", across, 0.1, 200.0
        camera = bpy.data.objects.new(shot.name, data)
        camera.location, camera.rotation_euler = (aim, -60.0, level), (math.radians(90), 0, 0)
        shot.objects.link(camera)
        view.caption(said, camera, -half_ * 0.93, half_ * 0.88, across * 0.03, shot)
        now = view.caption("", camera, -half_ * 0.93, half_ * 0.785, across * 0.03, shot, RED)
        view.caption("chevrons counted · every joint at once · no way a tail was held, and not a gait", camera, -half_ * 0.93, half_ * 0.70, across * 0.0195, shot, SOFT)
        view.caption(
            "from above · the animal's left is up" if from_above else "from the right side · too large: the limit on the zygapophyses is not applied",
            camera, -half_ * 0.93, half_ * 0.63, across * 0.0195, shot, SOFT,
        )
        for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, OWN)):
            view.caption(credit, camera, -half_ * 0.93, -half_ * (0.84 + 0.045 * k), across * 0.0125, shot, SOFT)
        place = ABOVE if from_above else np.eye(4)
        Tail(model, meshes, root, PALE, shot, place)
        moving = Tail(model, meshes, root, tone, shot, place)
        view.only(shot)
        scene.camera = camera
        for step in range(each):
            share = swing(step, each)
            way = one_way if share >= 0 else other_way
            moving.pose(turns(table, way, abs(share)))
            where = f"to the {way}" if from_above else way
            now.data.body = f"now {100 * abs(share):.0f}% of each joint's reach {where} · {abs(share) * float(hung[way][1]):.0f}° in all"
            made += 1
            scene.render.filepath = str(frames / f"{made:04d}.png")
            bpy.ops.render.render(write_still=True)
    film = args.out / "tail-range.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%04d.png"), "-frames:v", str(made),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(film)],
        check=True,
    )
    print(json.dumps({"pictures": pictures, "film": str(film), "frames": made}))


if __name__ == "__main__":
    main()
