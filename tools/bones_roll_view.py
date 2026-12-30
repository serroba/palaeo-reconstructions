"""Draw a living alligator's leg with the rule's over it, its foot turning about the base of its toes and about a point under them: two pictures and, with --film, the step.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_roll_view.py -- --publish docs/bones/v34 --film

It reads what `tools/bones_roll.py` wrote. How the bones are staged, saved,
opened again and held against the arrays is in `tools/bones_recorded_view.py`,
and nothing is worked out here.

The second picture is how far off the knee is over how far ahead of the base
of the toes the foot turns, for the alligators and for the bird, with where
each living foot turned under it.

`--self-test` stages made-up boxes, spoils the saved scene and looks at the
chart, with no deposit. The film needs ffmpeg and shows the alligator at half
its pace.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_few_view as few_view
import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_few_view import BOX, CREDITS, HEADS, NOW, OVER, OWN, PACE, ring
from bones_kin_view import told_now
from bones_recorded_view import QUIET, VIEWS
from bones_stand_view import paint
from bones_sway_view import mesh_of, ribbon
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v34" / "roll.json"
OUT = ROOT / "build" / "bones" / "v34"
POSES = OUT / "alligator.npz"
TOES, ROLLS = "toes", "rolls"
WAYS = {TOES: (paint("#257de0"), "Foot turns at the base of its toes"), ROLLS: (paint("#e8662a"), "Foot rolls on to its toes")}
PAGE = replace(
    few_view.PAGES["alligator"], tool="bones roll view", ways=WAYS, moved=(TOES, ROLLS),
    at={(TOES, "side"): (0.5, 3.6), (ROLLS, "side"): (5.1, 3.6), (TOES, "behind"): (-0.7, 0.0), (ROLLS, "behind"): (4.3, 0.0)},
)  # fmt: skip
# Where each way's column begins. The legs seen from the side stand a little to the right in theirs, as the blue foot swings farthest back.
COLUMNS = {TOES: -2.35, ROLLS: 2.65}
# Every bone at four moments, three corners of each, and three bones of each of nine legs at their joints. The rule's body is drawn twice in each way's colour.
PLACES = 4 * (45 * 3 + 9 * 3)
# How far through the foot's time down the still picture is: the heel is up by then.
DRAWN = 0.65
GRID, PALER = paint("#c9cbcf"), paint("#9aa0a9")
BIRDS = {"tinamou.walk": "bird, walking", "tinamou.run": "bird, running"}
LINES = {"alligator": (INK, "alligators"), "tinamou.walk": (PALER, BIRDS["tinamou.walk"]), "tinamou.run": (PALER, BIRDS["tinamou.run"])}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="the step tools/bones_roll.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and look at the chart, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def lettered(told: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    view.words("Where does an alligator's foot turn?", -2.35, 10.8, 0.36, into)
    view.words("Bone-coloured: the leg as recorded. Coloured: where our leg rule puts it, told only how other alligators walk.", -2.35, 10.48, 0.165, into, SOFT)
    for way, (colour, said) in WAYS.items():
        x, z = COLUMNS[way], HEADS["alligator"]
        view.words(said, x, z, 0.25, into, colour)
        view.words(f"knee {told[way]['down']:.2f} thigh-lengths off on the ground, {told[way]['air']:.2f} in the air", x, z - 0.28, 0.15, into, SOFT)
        for seen, words in VIEWS.items():
            view.words(words, x, PAGE.at[way, seen][1] + OVER["alligator"], 0.15, into, SOFT)
            view.bar("Ground", x, x + 4.7, PAGE.at[way, seen][1] - 0.02, PAGE.at[way, seen][1], 30.0, SOFT, into)
    view.words("How the foot is lifted is this step's own: no other alligator's was recorded. The toes are stiff in all three legs.", -2.35, -0.8, 0.155, into)
    view.words(CREDITS["alligator"], -2.35, -1.06, 0.115, into, SOFT)
    view.words(OWN["alligator"], -2.35, -1.23, 0.115, into, SOFT)


def turning(held: Mapping[str, Any], k: int) -> dict[str, tuple[float, float]]:
    """Where on the page the point is that each foot turns about at a moment, from the side."""
    out = {}
    for way in WAYS:
        sheet = step.onto(held, "side", PAGE.at[way, "side"], 1.0, k)
        at = sheet @ np.append(held[f"{way}.joints"][k, 3], 1.0)
        out[way] = (float(at[0]), float(at[2]))
    return out


def pointed(held: Mapping[str, Any], k: int, into: Any) -> None:
    """A ring round the point each foot turns about, in front of its bones."""
    for way, (x, z) in turning(held, k).items():
        ring(f"turns.{way}", (x, -40.0, z), INK, into)


def moment(down: Any) -> int:
    """The moment of the still picture."""
    there = np.flatnonzero(down)
    return int(there[int(DRAWN * len(there))])


# The chart: how far off the knee is over how far ahead of the base of its toes the foot turns.
ACROSS, RISE = 30.0, 13.0
LEFT, RIGHT, TOP = -0.05, 0.25, 0.5
SHEET = (-2.7, 9.6)
# How far under the chart's foot the living feet's own points are, the alligators' and the bird's.
ROWS = {"alligator": -1.35, "tinamou": -1.75}


def spot(ahead: float, knee: float) -> tuple[float, float]:
    return ACROSS * ahead, RISE * knee


def paths(table: Mapping[str, Any]) -> dict[str, Any]:
    """Every line of the chart as points on the page. A point at which the leg does not reach is left out."""
    return {name: np.array([spot(float(by), knee) for by, knee in table["where"][name].items() if knee is not None]) for name in LINES}


def spots(table: Mapping[str, Any]) -> dict[str, tuple[float, float, str]]:
    """Every dot of the chart: where it is, and what kind. The two feet of the first picture on the alligators' line, and each living foot's own point under it."""
    out = {TOES: (*spot(0.0, table["knee"][TOES]["sized"]["knee"]), TOES), ROLLS: (*spot(table["point"]["middle"], table["knee"][ROLLS]["sized"]["knee"]), ROLLS)}
    for name, one in table["point"].items():
        if name != "middle":
            out[f"point.{name}"] = (ACROSS * one["ahead"], ROWS["tinamou" if name in BIRDS else "alligator"], "point")
    return out


def dotted(name: str, x: float, z: float, kind: str, into: Any) -> None:
    if kind == "point":
        ring(name, (x, 0.0, z), INK, into)
    else:
        view.ball(name, (x, 0.0, z), 0.15, WAYS[kind][0], into)


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, right, high = ACROSS * LEFT, ACROSS * RIGHT, RISE * TOP
    view.words("An alligator's leg comes out nearer when its foot rolls, a bird's does not", left - 0.9, high + 1.35, 0.36, into)
    view.words("How far the knee is put from where it was, in lengths of the animal's own thigh. Nearer nought is better.", left - 0.9, high + 1.02, 0.17, into, QUIET)
    for kind, said, x in ((TOES, "turning at the base of the toes", 0.1), (ROLLS, "where the other alligators' feet turn", 3.9)):
        dotted(f"key.{kind}", left - 0.8 + x, high + 0.55, kind, into)
        view.words(said, left - 0.55 + x, high + 0.49, 0.17, into)
    for n in range(6):
        z = RISE * 0.1 * n
        view.bar("Rule", left, right, z - 0.008, z + 0.008, 6.0, GRID if n else INK, into)
        view.words(f"{0.1 * n:.1f}", left - 0.12, z - 0.06, 0.17, into, QUIET, "RIGHT")
    for n in range(-1, 6):
        x = ACROSS * 0.05 * n
        view.bar("Tick", x - 0.008, x + 0.008, -0.1, 0.0, 6.0, INK, into)
        view.words(f"{0.05 * n:.2f}" if n else "0", x, -0.33, 0.17, into, QUIET, "CENTER")
    view.words("how far ahead of the base of the toes the foot turns, in lengths of the leg", 0.5 * (left + right), -0.65, 0.17, into, QUIET, "CENTER")
    for name, path in paths(table).items():
        line = bpy.data.objects.new(f"line.{name}", mesh_of(name, *ribbon(np.stack([path[:, 0], np.zeros(len(path)), path[:, 1]], axis=1), 0.05)))
        line.location, line.color = (0.0, 5.0, 0.0), LINES[name][0]
        into.objects.link(line)
        view.words(LINES[name][1], path[-1][0] + 0.15, path[-1][1] - 0.06, 0.17, into, INK if name == "alligator" else QUIET)
    view.words("where each living foot turned", left - 0.9, -1.02, 0.17, into, INK)
    for name, ahead, said in (("alligator", 0.155, "eight alligators"), ("tinamou", 0.075, "the bird, running and walking")):
        view.words(said, ACROSS * ahead, ROWS[name] - 0.06, 0.17, into, QUIET)
    for name, (x, z, kind) in spots(table).items():
        dotted(name, x, z, kind, into)
    view.words("Each alligator is told only the others' walks, the bird its own. Foot on the ground.", left - 0.9, -2.2, 0.17, into)
    view.words(f"{CREDITS['alligator']} · {CREDITS['tinamou']}", left - 0.9, -2.47, 0.09, into, QUIET)
    view.words("Not reviewed by a specialist", left - 0.9, -2.62, 0.09, into, QUIET)
    return (*SHEET, -2.87, high + 1.9)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table: dots by place, colour and kind, and lines by their points and colour."""
    faults = []

    def off(name: str, thing: Any, colour: Any) -> bool:
        return max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) > 1e-4

    for name, (x, z, kind) in spots(table).items():
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        at = thing.matrix_world.translation
        if math.hypot(at.x - x, at.z - z) > 1e-4:
            faults.append(f"{name}: not at its place")
        if off(name, thing, INK if kind == "point" else WAYS[kind][0]):
            faults.append(f"{name}: not in its colour")
        # A ring has no corner near its middle, and a ball has one there.
        if (min(math.hypot(one.co.x, one.co.z) for one in thing.data.vertices) > 0.05) != (kind == "point"):
            faults.append(f"{name}: hollow, or full, and should not be")
        if not SHEET[0] + 0.15 < x < SHEET[1] - 0.15:
            faults.append(f"{name}: off the chart's edge")
    for name, wanted in paths(table).items():
        line = bpy.data.objects.get(f"line.{name}")
        if line is None:
            faults.append(f"no line.{name}")
            continue
        corners = np.array([tuple(line.matrix_world @ one.co) for one in line.data.vertices])[:, [0, 2]]
        if len(corners) != 2 * len(wanted) or np.abs(0.5 * (corners[: len(wanted)] + corners[len(wanted) :]) - wanted).max() > 1e-4:
            faults.append(f"line.{name}: does not go through its points")
        if off(name, line, LINES[name][0]):
            faults.append(f"line.{name}: not in its colour")
    return faults


def fresh(table: Mapping[str, Any]) -> tuple[Any, tuple[float, float, float, float]]:
    """The chart by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Chart")
    box = charted(table, group)
    bpy.context.view_layer.update()
    return group, box


def tabled() -> dict[str, Any]:
    """A made-up table for the chart."""
    return {
        "point": {"small": {"ahead": 0.12}, "large": {"ahead": 0.06}, "tinamou.walk": {"ahead": 0.05}, "tinamou.run": {"ahead": 0.01}, "middle": 0.09},
        "knee": {TOES: {"sized": {"knee": 0.4}}, ROLLS: {"sized": {"knee": 0.3}}},
        "where": {"alligator": {"-0.05": None, "0.00": 0.4, "0.10": 0.3, "0.20": 0.35}, "tinamou.walk": {"-0.05": 0.1, "0.00": 0.15, "0.10": 0.2}, "tinamou.run": {"0.00": 0.36, "0.10": 0.42, "0.20": None}},
    }


def tested() -> int:
    """The chart of a made-up table, whole and spoiled, with some places worked out by hand, and the ring on a made-up foot."""
    table = tabled()

    def thing(name: str) -> Any:
        # Asked for each time, since what is held of one scene is gone with it.
        return bpy.data.objects[name]

    fresh(table)
    if misdrawn(table):
        raise SystemExit(f"bones roll view self-test: the chart is not as its table: {misdrawn(table)[0]}")
    # Thirty units to a leg across and thirteen to a thigh up.
    for name, x, z in ((TOES, 0.0, 5.2), (ROLLS, 2.7, 3.9), ("point.small", 3.6, -1.35), ("point.tinamou.walk", 1.5, -1.75)):
        at = thing(name).matrix_world.translation
        if math.hypot(at.x - x, at.z - z) > 1e-4:
            raise SystemExit(f"bones roll view self-test: {name} is at {at.x:.4f}, {at.z:.4f} on the chart")
    # A point at which the leg does not reach is no part of a line: three points of four, and two of three.
    for name, count, x, z in (("alligator", 3, 0.0, 5.2), ("tinamou.run", 2, 0.0, 4.68)):
        path = paths(table)[name]
        if len(path) != count or math.hypot(path[0][0] - x, path[0][1] - z) > 1e-9:
            raise SystemExit(f"bones roll view self-test: the line of {name} begins at {path[0]} and has {len(path)} points")
    spoils: dict[str, Callable[[], None]] = {
        "a dot moved": lambda: setattr(thing("point.small"), "location", thing("point.large").location),
        "a dot in another's colour": lambda: setattr(thing(TOES), "color", thing(ROLLS).color),
        "a hollow dot filled": lambda: setattr(thing("point.small"), "data", thing(TOES).data),
        "a full dot made hollow": lambda: setattr(thing(ROLLS), "data", thing("point.small").data),
        "a dot gone": lambda: bpy.data.objects.remove(thing("point.tinamou.run"), do_unlink=True),
        "a line moved": lambda: setattr(thing("line.alligator").location, "z", 0.05),
        "a line in another's colour": lambda: setattr(thing("line.alligator"), "color", thing("line.tinamou.run").color),
        "a line in place of another": lambda: setattr(thing("line.tinamou.walk"), "data", thing("line.tinamou.run").data),
        "a line gone": lambda: bpy.data.objects.remove(thing("line.tinamou.walk"), do_unlink=True),
    }
    for said, spoil in spoils.items():
        fresh(table)
        spoil()
        bpy.context.view_layer.update()
        if len(misdrawn(table)) != 1:
            raise SystemExit(f"bones roll view self-test: {said} on the chart, and it was not noticed: {misdrawn(table)}")
    wide = json.loads(json.dumps(table))
    wide["point"]["small"]["ahead"] = 0.4
    fresh(wide)
    if misdrawn(wide) != ["point.small: off the chart's edge"]:
        raise SystemExit("bones roll view self-test: a dot off the chart's edge, and it was not noticed")
    # A picture 0.65 through ten moments down is of the seventh of them.
    if moment(np.array([False] * 3 + [True] * 10 + [False] * 2)) != 9:
        raise SystemExit("bones roll view self-test: the still picture is not of the moment it should be")
    held = step.made(PAGE)
    k = 2
    for way, (x, z) in turning(held, k).items():
        # The same by hand: a thigh is one unit, and the place on the page is that under the recorded hip.
        hip, knee = held["recorded.joints"][k, 0], held["recorded.joints"][0, 1] - held["recorded.joints"][0, 0]
        from_hip = (held[f"{way}.joints"][k, 3] - hip * [1.0, 0.0, 1.0]) / np.linalg.norm(knee)
        across, up = (from_hip @ held["ground"][k][:3, one] for one in (0, 1))
        if math.hypot(x - PAGE.at[way, "side"][0] - across, z - PAGE.at[way, "side"][1] - up) > 1e-6:
            raise SystemExit(f"bones roll view self-test: the {way} foot's ring is at {x:.4f}, {z:.4f}")
    return len(spoils) + 1


def main() -> None:
    args = arguments()
    if args.self_test:
        step.self_test(PAGE, PLACES)
        print(json.dumps({"chart": "passed", "spoiled_and_noticed": tested()}))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.poses, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    few_view.as_told(table["step"], held, tuple(WAYS))
    said: dict[str, Any] = {"places_held": step.saved(PAGE, held, args.out / "alligator.blend"), "pictures": []}
    legs, whole = (bpy.data.collections[name] for name in ("Legs", "Whole"))
    told, rings = view.group("Words"), view.group("Rings")
    lettered(table["step"], told)
    k = moment(held["down"])
    bpy.context.scene.frame_set(k + 1)
    pointed(held, k, rings)
    view.only(legs, whole, told, rings)
    view.draw(views / "alligator.png", view.side_camera("First", *BOX, 1440, 1800), 1440, 1800, args.publish / "alligator.webp" if args.publish else None)
    said["pictures"].append(str(views / "alligator.png"))
    if args.film:
        said["film"] = str(step.filmed(PAGE, held, args.out / "rolling-foot.mp4", (legs, whole, told), BOX, (lambda k: told_now(held, k), *NOW["alligator"]), PACE["alligator"]))
    group, box = fresh(table)
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones roll view: {faults[0]}")
    step.flat(group, box, views / "where.png", args.publish / "where.webp" if args.publish else None)
    said["pictures"].append(str(views / "where.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
