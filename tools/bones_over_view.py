"""Draw a walking bird's leg with the rule's leg over it, its hips moved as a falling body goes and as a standing one does: two pictures and, with --film, the stride.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_over_view.py -- --publish docs/bones/v31 --film

It reads what `tools/bones_over.py` wrote. How the bones are staged, saved,
opened again and held against the arrays is in `tools/bones_recorded_view.py`,
and nothing is worked out here. Both ways have the bird's body where it was
not, so it is drawn in each one's colour as well.

The second picture is the table: how far off the knee is by each way the hips
may go, for the walking and the running bird.

`--self-test` stages made-up boxes, spoils the saved scene and looks at the
chart's marks, with no deposit. The film needs ffmpeg and shows the bird about
six times slower than it went.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_few_view as few_view
import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_few_view import BOX, CREDITS, DOT, OWN, PACE, SHEET, ring
from bones_recorded_view import NONE, QUIET, VIEWS
from bones_stand_view import paint
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v31" / "over.json"
OUT = ROOT / "build" / "bones" / "v31"
POSES = OUT / "tinamou.npz"
EVEN, FALLS, STANDS = "even", "falls", "stands"
WAYS = {FALLS: (paint("#257de0"), "Falls from foot to foot"), STANDS: (paint("#e8662a"), "Stands over each foot")}
PAGE = step.Page(
    "bones over view", {(FALLS, "side"): (0.0, 4.25), (STANDS, "side"): (5.0, 4.25), (FALLS, "behind"): (0.0, 0.0), (STANDS, "behind"): (5.0, 0.0)}, 0.38, (2.1, 8.75),
    ("Thigh", "Shank", "Foot"), ("Body", "Thigh", "Shank", "Foot", "Toes"), 4, WAYS, (FALLS, STANDS),
)  # fmt: skip
# Every bone at four moments, three corners of each, and three bones of each of nine legs at their joints. The rule's body is drawn twice in each way's colour.
PLACES = 4 * (41 * 3 + 9 * 3)
HEAD, OVER = 8.27, 3.3
KINDS, PARTS = {"walk": "Bird, walking", "run": "Bird, running"}, {"down": "Foot on the ground", "air": "Foot in the air"}
MARKS = {FALLS: "falls from foot to foot", EVEN: "goes at an even pace", STANDS: "stands over each foot", "none": "no rule"}
LONG, TOP, APART = 9.6, 6.05, 0.95


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="the stride tools/bones_over.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and look at the chart, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def lettered(stride: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    view.words("How does a bird's body go over its feet?", -2.35, 10.8, 0.36, into)
    view.words("Bone-coloured: the walking bird as filmed. Coloured: the hips moved by a rule, and the leg our leg rule then gives.", -2.35, 10.48, 0.165, into, SOFT)
    for way, (colour, said) in WAYS.items():
        x = PAGE.at[way, "side"][0] - 2.35
        view.words(said, x, HEAD, 0.25, into, colour)
        view.words(f"knee {stride[way]['down']:.2f} thigh-lengths off on the ground, {stride[way]['air']:.2f} in the air", x, HEAD - 0.28, 0.15, into, SOFT)
        for seen, words in VIEWS.items():
            view.words(words, x, PAGE.at[way, seen][1] + OVER, 0.15, into, SOFT)
            view.bar("Ground", x, x + 4.7, PAGE.at[way, seen][1] - 0.02, PAGE.at[way, seen][1], 30.0, SOFT, into)
    view.words("Both are told the same eight numbers of this walk. The falling one is told how long a stride takes and how high the weight is as well.", -2.35, -0.8, 0.15, into)
    view.words(CREDITS["tinamou"], -2.35, -1.06, 0.115, into, SOFT)
    view.words(OWN["tinamou"], -2.35, -1.23, 0.115, into, SOFT)


def marks(table: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """Where each dot of the chart is: the part of the stride, the kind of walk and the way the hips go."""
    out = {}
    for p, part in enumerate(PARTS):
        for k, kind in enumerate(KINDS):
            z = TOP - 0.85 - APART * k - p * (APART * len(KINDS) + 0.6)
            for way in MARKS:
                out[f"{part}.{kind}.{way}"] = (LONG * table["knee"][kind][part]["off"][way], z)
    return out


def colour(way: str) -> Any:
    return WAYS[way][0] if way in WAYS else INK if way == EVEN else NONE


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture: how far off the knee is by each way the hips may go."""
    dots = marks(table)
    low = min(z for _, z in dots.values()) - 0.5

    def dot(name: str, x: float, z: float, way: str, depth: float) -> None:
        if way == EVEN:
            ring(name, (x, -0.5 * depth, z), colour(way), into)
        else:
            view.ball(name, (x, -0.5 * depth, z), DOT, colour(way), into)

    view.words("Which way of going puts a bird's knee nearest?", -3.4, TOP + 1.55, 0.36, into)
    view.words("How far the knee is put from where it was, in lengths of the bird's own thigh. Nearer nought is better.", -3.4, TOP + 1.22, 0.17, into, QUIET)
    for way, x in zip(MARKS, (-3.3, 0.15, 3.3, 6.6), strict=True):
        dot(f"key.{way}", x, TOP + 0.7, way, 0)
        view.words(MARKS[way], x + 0.2, TOP + 0.64, 0.17, into)
    for k in range(9):
        view.bar("Rule", LONG * 0.1 * k - 0.008, LONG * 0.1 * k + 0.008, low, TOP - 0.4, 6.0, INK if not k else paint("#c9cbcf"), into)
        view.words(f"{0.1 * k:.1g}", LONG * 0.1 * k, low - 0.27, 0.17, into, QUIET, "CENTER")
    for part, words in PARTS.items():
        view.words(words, -3.4, dots[f"{part}.walk.{FALLS}"][1] + 0.38, 0.17, into, QUIET)
        for kind, name in KINDS.items():
            here = {way: dots[f"{part}.{kind}.{way}"] for way in MARKS}
            z = here[FALLS][1]
            view.words(name, -0.25, z - 0.06, 0.2, into, INK, "RIGHT")
            view.bar("Row", min(x for x, _ in here.values()), max(x for x, _ in here.values()), z - 0.014, z + 0.014, 5.0, paint("#aeb1b7"), into)
            for depth, way in enumerate(("none", STANDS, FALLS, EVEN)):
                dot(f"{part}.{kind}.{way}", *here[way], way, depth)
                # The even pace's number goes under its dot, since the falling body's is close by.
                view.words(f"{table['knee'][kind][part]['off'][way]:.2f}", here[way][0], z + (-0.36 if way == EVEN else 0.21), 0.15, into, QUIET, "CENTER")
    view.words("Two birds, one stride each, both legs. All three are told the same eight numbers of the leg's own walk.", -3.4, low - 0.68, 0.17, into)
    view.words(f"{CREDITS['tinamou']}", -3.4, low - 0.98, 0.105, into, QUIET)
    view.words("Not reviewed by a specialist", -3.4, low - 1.15, 0.105, into, QUIET)
    return (*SHEET, low - 1.38, TOP + 2.1)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not where the table has it, or not in its colour, or off the picture."""
    faults = []
    for name, (x, z) in marks(table).items():
        way = name.rsplit(".", 1)[1]
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        if abs(thing.matrix_world.translation.x - x) > 1e-5 or abs(thing.matrix_world.translation.z - z) > 1e-5:
            faults.append(f"{name}: not at its place")
        if not SHEET[0] < x - DOT < x + DOT < SHEET[1]:
            faults.append(f"{name}: off the chart's edge")
        if max(abs(a - b) for a, b in zip(thing.color, colour(way), strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        # Every corner of a ring is well away from its middle.
        if (len(thing.data.polygons) == few_view.ROUND and min(corner.co.length for corner in thing.data.vertices) > 0.07) != (way == EVEN):
            faults.append(f"{name}: hollow, or full, and should not be")
    return faults


def tested_chart() -> None:
    """The chart of a made-up table, whole and spoiled, with two dots' places worked out by hand."""

    def made(far: float = 0.0) -> dict[str, Any]:
        return {"knee": {kind: {part: {"off": {way: 0.05 + 0.1 * w + 0.01 * k + 0.02 * p + far * (w == 2) for w, way in enumerate(MARKS)}} for p, part in enumerate(PARTS)} for k, kind in enumerate(KINDS)}}

    def fresh(table: Mapping[str, Any]) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        view.studio()
        charted(table, view.group("Chart"))
        bpy.context.view_layer.update()

    def thing(name: str) -> Any:
        # Asked for each time, since what is held of one scene is gone with it.
        return bpy.data.objects[name]

    table = made()
    spoils = {
        "a dot moved": lambda: setattr(thing("air.run.falls"), "location", thing("air.run.none").location),
        "a dot in another's colour": lambda: setattr(thing("down.walk.falls"), "color", thing("down.walk.stands").color),
        "a hollow dot filled": lambda: setattr(thing("down.walk.even"), "data", thing("down.walk.falls").data),
        "a full dot made hollow": lambda: setattr(thing("down.run.stands"), "data", thing("down.run.even").data),
        "a dot gone": lambda: bpy.data.objects.remove(thing("air.walk.none"), do_unlink=True),
    }
    fresh(table)
    if misdrawn(table):
        raise SystemExit(f"bones over view self-test: the chart is not as its table: {misdrawn(table)[0]}")
    # The running bird standing over its feet, 0.26 of a thigh off: second row of the first part. The walking one by no rule in the air, 0.37: first row of the second.
    for name, x, z in (("down.run.stands", 2.496, 4.25), ("air.walk.none", 3.552, 2.7)):
        at = thing(name).matrix_world.translation
        if abs(at.x - x) > 1e-5 or abs(at.z - z) > 1e-5:
            raise SystemExit(f"bones over view self-test: {name} is at {at.x:.3f}, {at.z:.3f}")
    for said, spoil in spoils.items():
        fresh(table)
        spoil()
        bpy.context.view_layer.update()
        if not misdrawn(table):
            raise SystemExit(f"bones over view self-test: {said}, and it was not noticed")
    fresh(made(0.7))
    if len(misdrawn(made(0.7))) != 4:
        raise SystemExit("bones over view self-test: four dots off the chart's edge, and they were not noticed")
    print(json.dumps({"chart": "passed", "spoiled_and_noticed": len(spoils) + 1}))


def told_now(held: Mapping[str, Any], k: int) -> str:
    """What is written at a moment: where the foot is, and whether a leg did not reach."""
    out = [said for said, lost in zip(("blue", "orange"), held["lost"], strict=True) if lost[k]]
    return ("foot on the ground" if held["down"][k] else "foot in the air") + (f" · {' and '.join(out)} out of reach" if out else "")


def main() -> None:
    args = arguments()
    if args.self_test:
        step.self_test(PAGE, PLACES)
        tested_chart()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.poses, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    few_view.as_told(table["stride"], held, tuple(WAYS))
    said: dict[str, Any] = {"places_held": step.saved(PAGE, held, args.out / "tinamou.blend"), "pictures": []}
    legs, whole = (bpy.data.collections[name] for name in ("Legs", "Whole"))
    told = view.group("Words")
    lettered(table["stride"], told)
    # A quarter of the way through the longest time the foot is on the ground, where the two bodies are far apart.
    down = np.flatnonzero(held["down"])
    run = max(np.split(down, np.flatnonzero(np.diff(down) > 1) + 1), key=len)
    bpy.context.scene.frame_set(1 + int(run[len(run) // 4]))
    view.only(legs, whole, told)
    view.draw(views / "tinamou.png", view.side_camera("First", *BOX, 1440, 1800), 1440, 1800, args.publish / "tinamou.webp" if args.publish else None)
    said["pictures"].append(str(views / "tinamou.png"))
    if args.film:
        said["film"] = str(step.filmed(PAGE, held, args.out / "over-its-feet.mp4", (legs, whole, told), BOX, (lambda k: told_now(held, k), 5.3, 9.3), PACE["tinamou"]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    chart = view.group("Chart")
    box = charted(table, chart)
    bpy.context.view_layer.update()
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones over view: {faults[0]}")
    step.flat(chart, box, views / "nearest.png", args.publish / "nearest.webp" if args.publish else None)
    said["pictures"].append(str(views / "nearest.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
