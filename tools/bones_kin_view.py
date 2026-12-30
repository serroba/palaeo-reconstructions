"""Draw an alligator's leg with the rule's over it, told the other alligators' numbers and told a bird's: three pictures and, with --film, the step.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_kin_view.py -- --publish docs/bones/v32 --film

It reads what `tools/bones_kin.py` wrote. How the bones are staged, saved,
opened again and held against the arrays is in `tools/bones_recorded_view.py`,
and nothing is worked out here.

The second picture is how far off every animal's knee is by each way of
telling. The third is how high every animal carries its hip over how long its
leg is, with where the others put it.

`--self-test` stages made-up boxes, spoils the saved scene and looks at both
charts' marks, with no deposit. The film needs ffmpeg and shows the alligator
at half its pace.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_few_view as few_view
import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_few_view import BOX, CREDITS, DOT, HEADS, NOW, OVER, OWN, PACE, ring
from bones_recorded_view import NONE, QUIET, VIEWS
from bones_stand_view import paint
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v32" / "kin.json"
OUT = ROOT / "build" / "bones" / "v32"
POSES = OUT / "alligator.npz"
SELF, SIZED, LINE, CHANCE = "own", "sized", "line", "none"
WAYS = {SIZED: (paint("#257de0"), "Told the other alligators' walks"), LINE: (paint("#e8662a"), "Told a bird's walk")}
PAGE = replace(
    few_view.PAGES["alligator"], tool="bones kin view", ways=WAYS, moved=(SIZED, LINE),
    at={(SIZED, "side"): (0.0, 3.6), (LINE, "side"): (5.0, 3.6), (SIZED, "behind"): (-0.7, 0.0), (LINE, "behind"): (4.3, 0.0)},
)  # fmt: skip
# Every bone at four moments, three corners of each, and three bones of each of nine legs at their joints. The rule's body is drawn twice in each way's colour.
PLACES = 4 * (45 * 3 + 9 * 3)
MARKS = {SELF: "its own walk", SIZED: "its line's walks, by its size", LINE: "the other line's", CHANCE: "no rule"}
MIDDLE, BIRD = "The middle one", "tinamou"
GRID = paint("#c9cbcf")


@dataclass(frozen=True)
class Mark:
    """A dot: where it is, and whose colour it has."""

    x: float
    z: float
    way: str


@dataclass(frozen=True)
class Chart:
    """What a chart's dots are by its table, how it is drawn into a group, and the left and right edges of its picture."""

    marks: Callable[[Mapping[str, Any]], dict[str, Mark]]
    drawn: Callable[[Mapping[str, Any], Any], tuple[float, float, float, float]]
    sheet: tuple[float, float]


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="the step tools/bones_kin.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and look at the charts, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def lettered(stride: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    view.words("Whose walk tells an alligator's leg?", -2.35, 10.8, 0.36, into)
    view.words("Bone-coloured: the leg as recorded. Coloured: where our leg rule puts it, told only how other animals walk.", -2.35, 10.48, 0.165, into, SOFT)
    for way, (colour, said) in WAYS.items():
        x, z = PAGE.at[way, "side"][0] - 2.35, HEADS["alligator"]
        view.words(said, x, z, 0.25, into, colour)
        view.words(f"knee {stride[way]['down']:.2f} thigh-lengths off on the ground, {stride[way]['air']:.2f} in the air", x, z - 0.28, 0.15, into, SOFT)
        for seen, words in VIEWS.items():
            view.words(words, x, PAGE.at[way, seen][1] + OVER["alligator"], 0.15, into, SOFT)
            view.bar("Ground", x, x + 4.7, PAGE.at[way, seen][1] - 0.02, PAGE.at[way, seen][1], 30.0, SOFT, into)
    view.words("Both have the alligator's own bones. In blue, how the foot is lifted is this step's own: no other alligator's was recorded.", -2.35, -0.8, 0.155, into)
    view.words(f"{CREDITS['alligator']} · {CREDITS['tinamou']}", -2.35, -1.06, 0.09, into, SOFT)
    view.words(OWN["alligator"], -2.35, -1.23, 0.09, into, SOFT)


def colour(way: str) -> Any:
    return WAYS[way][0] if way in WAYS else INK if way == SELF else NONE


def dotted(marks: Mapping[str, Mark], into: Any) -> None:
    """Every dot of a chart, the animal's own hollow and over the rest."""
    order = (CHANCE, LINE, SIZED, SELF)
    for name, one in marks.items():
        depth = -0.5 * order.index(one.way)
        if one.way == SELF:
            ring(name, (one.x, depth, one.z), colour(one.way), into)
        else:
            view.ball(name, (one.x, depth, one.z), DOT, colour(one.way), into)


def misdrawn(marks: Mapping[str, Mark], sheet: tuple[float, float]) -> list[str]:
    """What of the open chart is not where the table has it, or not in its colour, or off the picture."""
    faults = []
    for name, one in marks.items():
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        at = thing.matrix_world.translation
        if math.hypot(at.x - one.x, at.z - one.z) > 1e-5:
            faults.append(f"{name}: not at its place")
        if not sheet[0] < one.x - DOT < one.x + DOT < sheet[1]:
            faults.append(f"{name}: off the chart's edge")
        if max(abs(a - b) for a, b in zip(thing.color, colour(one.way), strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        # Every corner of a ring is well away from its middle.
        if (len(thing.data.polygons) == few_view.ROUND and min(corner.co.length for corner in thing.data.vertices) > 0.07) != (one.way == SELF):
            faults.append(f"{name}: hollow, or full, and should not be")
    return faults


# How far off the knees are: an animal to a row.
LONG, TOP, APART = 6.2, 6.0, 0.46


def weighed(kilograms: float) -> str:
    return f"{kilograms:.2g} kg" if kilograms < 10 else f"{kilograms:.0f} kg"


def rows(table: Mapping[str, Any]) -> dict[str, tuple[str, float, dict[str, float]]]:
    """Each row's name, how high up it is and how far off the knee is by each way: the animals from the smallest, their middle one, and the bird."""
    out = {}
    for n, (name, one) in enumerate(table["animals"].items()):
        out[name] = (f"Alligator, {weighed(one['weight_kg'])}", TOP - 0.8 - APART * n, {**{way: one["knee"][way] for way in (SELF, SIZED, LINE)}, CHANCE: one["none"][SIZED]})
    low = TOP - 0.8 - APART * len(out)
    out[MIDDLE] = ("The middle one of them", low - 0.2, {**{way: table["all"][way]["knee"] for way in (SELF, SIZED, LINE)}, CHANCE: table["none"][SIZED]})
    out[BIRD] = ("Bird, walking", low - 1.05, {**table[BIRD]["knee"], CHANCE: table[BIRD]["none"][SELF]})
    return out


def nearest_marks(table: Mapping[str, Any]) -> dict[str, Mark]:
    return {f"{name}.{way}": Mark(LONG * knee, z, way) for name, (_, z, knees) in rows(table).items() for way, knee in knees.items()}


def nearest(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture: how far off every animal's knee is."""
    every = rows(table)
    low = min(z for _, z, _ in every.values()) - 0.45
    view.words("Whose walk tells an animal's leg?", -3.4, TOP + 1.55, 0.36, into)
    view.words("How far the knee is put from where it was, in lengths of the animal's own thigh. Nearer nought is better.", -3.4, TOP + 1.22, 0.17, into, QUIET)
    dotted({f"key.{way}": Mark(x, TOP + 0.7, way) for way, x in zip(MARKS, (-3.3, -0.55, 3.5, 6.4), strict=True)}, into)
    for way, x in zip(MARKS, (-3.3, -0.55, 3.5, 6.4), strict=True):
        view.words(f"told {MARKS[way]}" if way != CHANCE else MARKS[way], x + 0.2, TOP + 0.64, 0.17, into)
    for k in range(8):
        view.bar("Rule", LONG * 0.2 * k - 0.008, LONG * 0.2 * k + 0.008, low, TOP - 0.35, 6.0, INK if not k else GRID, into)
        view.words(f"{0.2 * k:.1f}", LONG * 0.2 * k, low - 0.27, 0.17, into, QUIET, "CENTER")
    for name, (said, z, knees) in every.items():
        view.words(said, -0.25, z - 0.06, 0.18, into, INK, "RIGHT")
        view.bar("Row", LONG * min(knees.values()), LONG * max(knees.values()), z - 0.012, z + 0.012, 5.0, paint("#aeb1b7"), into)
        if name in (MIDDLE, BIRD):
            for way, knee in knees.items():
                # Told its own walk and its line's it comes out nearly alike, so the two numbers go over and under.
                view.words(f"{knee:.2f}", LONG * knee, z + (-0.33 if way == SELF else 0.2), 0.15, into, QUIET, "CENTER")
    dotted(nearest_marks(table), into)
    view.words("Eight alligators, 50 steps, one to thirteen of each, foot on the ground. None is told anything of its own but its bones, except where its own walk is said.", -3.4, low - 0.68, 0.135, into)
    view.words(f"{CREDITS['alligator']} · {CREDITS['tinamou']}", -3.4, low - 0.95, 0.09, into, QUIET)
    view.words("Not reviewed by a specialist", -3.4, low - 1.1, 0.09, into, QUIET)
    return (*NEAREST.sheet, low - 1.35, TOP + 2.1)


# How high the hips are: across by the length of the leg, in steps of ten, and up by the hip's height as a share of it.
ACROSS, RISE, FLOOR = 9.0, 9.0, 0.3


def across(long: float) -> float:
    return ACROSS * (math.log10(long) + 1.2)


def up(share: float) -> float:
    return RISE * (share - FLOOR)


def height_marks(table: Mapping[str, Any]) -> dict[str, Mark]:
    out = {}
    for name, one in table["animals"].items():
        out[f"{name}.{SELF}"] = Mark(across(one["leg_m"]), up(one["numbers"]["hip"]), SELF)
        out[f"{name}.{SIZED}"] = Mark(across(one["leg_m"]), up(one["hip_by_size"]), SIZED)
    out[f"{BIRD}.{LINE}"] = Mark(across(table[BIRD]["leg_m"]), up(table[BIRD]["numbers"]["hip"]), LINE)
    return out


def height(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The third picture: how high the hip is over how long the leg is."""
    left, right, high = across(0.07), across(0.56), up(0.9)
    view.words("Larger alligators stand taller for their legs", left - 1.3, high + 1.35, 0.36, into)
    view.words("How high the hip is over the foot, as a share of the leg's own length. A dead straight leg is 1.", left - 1.3, high + 1.02, 0.17, into, QUIET)
    keys = {SELF: ("as it walked", 0.0), SIZED: ("where the other seven and its size put it", 2.2), LINE: ("a tinamou, walking", 7.2)}
    dotted({f"key.{way}": Mark(left - 1.2 + x, high + 0.55, way) for way, (_, x) in keys.items()}, into)
    for said, x in keys.values():
        view.words(said, left - 1.0 + x, high + 0.49, 0.17, into)
    for k in range(3, 10):
        view.bar("Rule", left, right, up(0.1 * k) - 0.008, up(0.1 * k) + 0.008, 6.0, GRID, into)
        view.words(f"{0.1 * k:.1f}", left - 0.12, up(0.1 * k) - 0.06, 0.17, into, QUIET, "RIGHT")
    for long in (0.08, 0.1, 0.2, 0.3, 0.5):
        view.bar("Tick", across(long) - 0.008, across(long) + 0.008, up(0.3) - 0.1, up(0.3), 6.0, INK, into)
        view.words(f"{100 * long:.0f} cm", across(long), up(0.3) - 0.33, 0.17, into, QUIET, "CENTER")
    view.words("length of the leg, from the hip by way of the knee and the ankle to the base of the toes", 0.5 * (left + right), up(0.3) - 0.65, 0.17, into, QUIET, "CENTER")
    for name, one in table["animals"].items():
        x, own, by = across(one["leg_m"]), up(one["numbers"]["hip"]), up(one["hip_by_size"])
        view.bar("Row", x - 0.012, x + 0.012, min(own, by), max(own, by), 5.0, paint("#aeb1b7"), into)
        if name in LABELLED:
            view.words(weighed(one["weight_kg"]), x + LABELLED[name][0], (own if abs(own - by) > 0.4 else 0.5 * (own + by)) - 0.06 + LABELLED[name][1], 0.15, into, QUIET, "LEFT" if LABELLED[name][0] > 0 else "RIGHT")
    dotted(height_marks(table), into)
    low = up(0.3) - 0.65
    view.words("Each alligator's middle step. The three smallest weigh 0.23 to 0.25 kg. Only one is large, by one step.", left - 1.3, low - 0.45, 0.17, into)
    view.words(f"{CREDITS['alligator']} · {CREDITS['tinamou']}", left - 1.3, low - 0.72, 0.09, into, QUIET)
    view.words("Not reviewed by a specialist", left - 1.3, low - 0.87, 0.09, into, QUIET)
    return (*HEIGHT.sheet, low - 1.12, high + 1.9)


# Where an animal's weight is written, from its dot.
LABELLED = {"al07": (-0.2, 0.0), "al08": (-0.2, 0.06), "al09": (0.2, 0.0), "al05": (0.2, 0.0), "Flounder": (-0.2, 0.0)}
NEAREST = Chart(nearest_marks, nearest, (-3.65, 9.15))
HEIGHT = Chart(height_marks, height, (across(0.07) - 1.55, across(0.56) + 0.4))
CHARTS = {"nearest": NEAREST, "height": HEIGHT}


def fresh(chart: Chart, table: Mapping[str, Any]) -> tuple[Any, tuple[float, float, float, float]]:
    """A chart by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Chart")
    box = chart.drawn(table, group)
    bpy.context.view_layer.update()
    return group, box


def tested_charts() -> None:
    """Both charts of a made-up table, whole and spoiled, with some dots' places worked out by hand."""
    ways = (SELF, SIZED, LINE)

    def made(far: float = 0.0) -> dict[str, Any]:
        animals = {
            name: {"weight_kg": 0.25 * 10**n, "leg_m": 0.1 * 2**n, "numbers": {"hip": 0.4 + 0.1 * n}, "hip_by_size": 0.45 + 0.12 * n, "knee": {way: 0.1 + 0.2 * w + 0.03 * n for w, way in enumerate(ways)}, "none": {SIZED: 0.6 + far}}
            for n, name in enumerate(("al07", "al05", "Flounder"))
        }
        return {
            "animals": animals, "all": {way: {"knee": 0.15 + 0.2 * w} for w, way in enumerate(ways)}, "none": {SIZED: 0.7},
            BIRD: {"leg_m": 0.17 * 10 ** (2 * far), "numbers": {"hip": 0.8}, "knee": {SELF: 0.2, LINE: 1.3}, "none": {SELF: 0.3}},
        }  # fmt: skip

    def thing(name: str) -> Any:
        # Asked for each time, since what is held of one scene is gone with it.
        return bpy.data.objects[name]

    # The second of three rows, told its line's: 0.33 of a thigh. The bird's told the other line's: 1.3. The second animal's hip, on a leg of 20 cm: half of it. The bird's: 0.8 of 17 cm.
    by_hand = {
        "nearest": {"al05.sized": (2.046, 4.74), "The middle one.line": (3.41, 3.62), "tinamou.line": (8.06, 2.77)},
        "height": {"al05.own": (4.50927, 1.8), "Flounder.sized": (7.21854, 3.51), "tinamou.line": (3.87404, 4.5)},
    }
    count = 0
    for which, chart in CHARTS.items():
        table = made()
        marks = chart.marks(table)
        fresh(chart, table)
        if misdrawn(marks, chart.sheet):
            raise SystemExit(f"bones kin view self-test: the {which} chart is not as its table: {misdrawn(marks, chart.sheet)[0]}")
        for name, (x, z) in by_hand[which].items():
            at = thing(name).matrix_world.translation
            if math.hypot(at.x - x, at.z - z) > 1e-4:
                raise SystemExit(f"bones kin view self-test: {name} of the {which} chart is at {at.x:.5f}, {at.z:.5f}")
        spoils = {
            "a dot moved": lambda: setattr(thing("al05.sized"), "location", thing("tinamou.line").location),
            "a dot in another's colour": lambda: setattr(thing("tinamou.line"), "color", thing("al05.sized").color),
            "a hollow dot filled": lambda: setattr(thing("al07.own"), "data", thing("al07.sized").data),
            "a full dot made hollow": lambda: setattr(thing("al07.sized"), "data", thing("al07.own").data),
            "a dot gone": lambda: bpy.data.objects.remove(thing("Flounder.own"), do_unlink=True),
        }
        for said, spoil in spoils.items():
            fresh(chart, table)
            spoil()
            bpy.context.view_layer.update()
            if len(misdrawn(marks, chart.sheet)) != 1:
                raise SystemExit(f"bones kin view self-test: {said} on the {which} chart, and it was not noticed")
        # Three dots of no rule, or the bird's, are past the edge.
        fresh(chart, made(0.9))
        off = misdrawn(chart.marks(made(0.9)), chart.sheet)
        if len(off) != {"nearest": 3, "height": 1}[which] or not all("edge" in one for one in off):
            raise SystemExit(f"bones kin view self-test: dots off the {which} chart's edge, and they were not noticed: {off}")
        count += len(spoils) + 1
    print(json.dumps({"charts": "passed", "spoiled_and_noticed": count}))


def told_now(held: Mapping[str, Any], k: int) -> str:
    """What is written at a moment: where the foot is, and whether a leg did not reach."""
    out = [said for said, lost in zip(("blue", "orange"), held["lost"], strict=True) if lost[k]]
    return ("foot on the ground" if held["down"][k] else "foot in the air") + (f" · {' and '.join(out)} out of reach" if out else "")


def main() -> None:
    args = arguments()
    if args.self_test:
        step.self_test(PAGE, PLACES)
        tested_charts()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.poses, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    few_view.as_told(table["stride"], held, tuple(WAYS))
    said: dict[str, Any] = {"places_held": step.saved(PAGE, held, args.out / "alligator.blend"), "pictures": []}
    legs, whole = (bpy.data.collections[name] for name in ("Legs", "Whole"))
    told = view.group("Words")
    lettered(table["stride"], told)
    # Halfway through the foot's time on the ground.
    down = np.flatnonzero(held["down"])
    bpy.context.scene.frame_set(1 + int(down[len(down) // 2]))
    view.only(legs, whole, told)
    view.draw(views / "alligator.png", view.side_camera("First", *BOX, 1440, 1800), 1440, 1800, args.publish / "alligator.webp" if args.publish else None)
    said["pictures"].append(str(views / "alligator.png"))
    if args.film:
        said["film"] = str(step.filmed(PAGE, held, args.out / "whose-walk.mp4", (legs, whole, told), BOX, (lambda k: told_now(held, k), *NOW["alligator"]), PACE["alligator"]))
    for which, chart in CHARTS.items():
        group, box = fresh(chart, table)
        faults = misdrawn(chart.marks(table), chart.sheet)
        if faults:
            raise SystemExit(f"bones kin view: {faults[0]}")
        step.flat(group, box, views / f"{which}.png", args.publish / f"{which}.webp" if args.publish else None)
        said["pictures"].append(str(views / f"{which}.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
