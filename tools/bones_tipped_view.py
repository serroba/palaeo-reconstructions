"""Draw one recorded step of a living alligator's back leg with the same leg set by its published angles, read two ways: two pictures and, with --film, the step.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_tipped_view.py -- --publish docs/bones/v35 --film

It reads what `tools/bones_tipped.py` wrote. How the bones are staged, saved,
opened again and held against the arrays is in `tools/bones_recorded_view.py`,
and nothing is worked out here.

The second picture is how far off the ankle is through the time the foot is
down, and how fast the ankle and the wrist go back under the animal.

`--self-test` stages made-up boxes, spoils the saved scene and looks at the
chart, with no deposit. The film needs ffmpeg.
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
from bones_few_view import BOX, HEADS, NOW, OVER
from bones_recorded_view import QUIET, VIEWS
from bones_stand_view import paint
from bones_sway_view import mesh_of, ribbon
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v35" / "tipped.json"
OUT = ROOT / "build" / "bones" / "v35"
POSES = OUT / "alligator.npz"
TURNED, TIPPED, RECORDED = "turned", "tipped", "recorded"
WAYS = {TURNED: (paint("#257de0"), "Read as three turns"), TIPPED: (paint("#e8662a"), "Read as three tilts")}
PAGE = replace(
    few_view.PAGES["alligator"], tool="bones tipped view", ways=WAYS, moved=(),
    at={(TURNED, "side"): (0.1, 3.6), (TIPPED, "side"): (5.0, 3.6), (TURNED, "behind"): (-0.7, 0.0), (TIPPED, "behind"): (4.3, 0.0)},
)  # fmt: skip
COLUMNS = {TURNED: -2.35, TIPPED: 2.65}
# Every bone at four moments, three corners of each, and three bones of each of nine legs at their joints.
PLACES = 4 * (41 * 3 + 9 * 3)
# Which of the twenty-one moments the still picture is of.
DRAWN = 14
# So many moments to the second, and so many times over.
PACE = (7, 4)
GRID = paint("#c9cbcf")
CREDIT = "Alligator: Iijima and others 2021, figshare 16669747, CC BY 4.0 · Iijima, Blob and Hutchinson 2025, figshare 28485011, CC BY 4.0 by its DOI record"
OWN = "The recorded leg is fitted to markers on the skin, not seen by X-ray · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="the step tools/bones_tipped.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and look at the chart, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def as_told(told: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse poses whose ankles are not as far off as the table they are drawn beside says."""
    joints = held["recorded.joints"]
    long = np.linalg.norm(joints[0, 1] - joints[0, 0]) + np.linalg.norm(joints[0, 2] - joints[0, 1])
    for way in WAYS:
        off = float(np.median(np.linalg.norm(held[f"{way}.joints"][:, 2] - joints[:, 2], axis=1)) / long)
        if abs(off - told[way]) > 1e-3:
            raise SystemExit(f"bones tipped view: the {way} poses are not as far off as the table says")


def lettered(told: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    view.words("What do the published angles mean?", -2.35, 10.8, 0.36, into)
    view.words("Bone-coloured: the leg as recorded in full. Coloured: the same leg set by the angles published for the same step.", -2.35, 10.48, 0.165, into, SOFT)
    for way, (colour, said) in WAYS.items():
        x, z = COLUMNS[way], HEADS["alligator"]
        view.words(said, x, z, 0.25, into, colour)
        view.words(f"ankle {100 * told[way]:.0f}% of the leg's length off, the middle moment", x, z - 0.28, 0.15, into, SOFT)
        for seen, words in VIEWS.items():
            view.words(words, x, PAGE.at[way, seen][1] + OVER["alligator"], 0.15, into, SOFT)
            view.bar("Ground", x, x + 4.7, PAGE.at[way, seen][1] - 0.02, PAGE.at[way, seen][1], 30.0, SOFT, into)
    view.words("The angles say nothing of the foot. It rides on the shin as it was recorded.", -2.35, -0.8, 0.155, into)
    view.words(CREDIT, -2.35, -1.06, 0.115, into, SOFT)
    view.words(OWN, -2.35, -1.23, 0.115, into, SOFT)


# The chart. To the left how far off the ankle is through the time down, to the right how fast a far joint goes back.
WIDE, RISE = 5.0, 6.0
OVER_AT, PACE_AT, TOP = 0.0, 6.6, 0.7
SHEET = (-0.95, 11.6)
# Where each leg's marks stand on the right, and how far apart.
LEGS = {"hind": (1.15, "back leg, the ankle"), "front": (3.35, "front leg, the wrist")}
ASIDE = {TURNED: -0.45, TIPPED: 0.0, RECORDED: 0.45}
COLOURS = {**{way: colour for way, (colour, _) in WAYS.items()}, RECORDED: INK}
SAID = {TURNED: "read as three turns", TIPPED: "read as three tilts", RECORDED: "recorded in full"}


def paths(table: Mapping[str, Any]) -> dict[str, Any]:
    """The two lines as points on the page."""
    return {way: np.array([(OVER_AT + WIDE * n / 20.0, RISE * off) for n, off in enumerate(table["leg"][way]["through"])]) for way in WAYS}


def shares(table: Mapping[str, Any]) -> dict[str, tuple[float, float, float, float, str]]:
    """Every mark on the right: where it stands, its lower quarter, its middle and its upper quarter, and whose it is."""
    out = {}
    for leg, (x, _) in LEGS.items():
        for whose, aside in ASIDE.items():
            if whose in table["speed"][leg]:
                got = table["speed"][leg][whose]
                low, middle, high = got if whose == RECORDED else got["share"]
                out[f"{leg}.{whose}"] = (PACE_AT + x + aside, *(0.5 * RISE * one * 1.4 for one in (low, middle, high)), whose)
    return out


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, high = OVER_AT - 0.6, RISE * TOP
    view.words("The published angles fit as tilts, not as turns", left, high + 1.35, 0.36, into)
    view.words(f"{table['steps']['both']} steps of living alligators, published as angles in 2021 and recorded in full in 2025", left, high + 1.03, 0.17, into, QUIET)
    for n, (whose, said) in enumerate(SAID.items()):
        view.ball(f"key.{whose}", (left + 0.1 + 2.7 * n, 0.0, high + 0.67), 0.09, COLOURS[whose], into)
        view.words(said, left + 0.3 + 2.7 * n, high + 0.61, 0.17, into)
    for at, said, count, by, of in ((OVER_AT, "how far off the ankle is, in lengths of the leg", 7, 0.1, 1.0), (PACE_AT, "how fast it goes back, as a share of the walking speed", 5, 0.25, 0.7)):
        view.words(said, at - 0.35 if at else left, high + 0.22, 0.17, into)
        for n in range(count):
            z = RISE * by * n * of
            view.bar("Rule", at, at + (WIDE if at == OVER_AT else 4.5), z - 0.008, z + 0.008, 6.0, GRID if n else INK, into)
            view.words(f"{by * n:.2f}".rstrip("0").rstrip(".") if n else "0", at - 0.12, z - 0.06, 0.16, into, QUIET, "RIGHT")
    for share, said in ((0.0, "foot down"), (0.5, "halfway"), (1.0, "foot up")):
        view.words(said, OVER_AT + WIDE * share, -0.3, 0.16, into, QUIET, "CENTER")
    for way, path in paths(table).items():
        line = bpy.data.objects.new(f"line.{way}", mesh_of(way, *ribbon(np.stack([path[:, 0], np.zeros(len(path)), path[:, 1]], axis=1), 0.05)))
        line.color = COLOURS[way]
        into.objects.link(line)
    for x, said in LEGS.values():
        view.words(said, PACE_AT + x, -0.3, 0.16, into, QUIET, "CENTER")
    for name, (x, low, middle, top, whose) in shares(table).items():
        view.bar(f"span.{name}", x - 0.03, x + 0.03, low, top, 2.0, COLOURS[whose], into)
        view.ball(f"dot.{name}", (x, 0.0, middle), 0.1, COLOURS[whose], into)
    view.words("no front leg was recorded in full", PACE_AT + LEGS["front"][0], -0.55, 0.13, into, QUIET, "CENTER")
    view.words("Left: the middle of all steps. Right: dots are the middle step, and bars span the middle half of them.", left, -0.95, 0.16, into)
    view.words(CREDIT, left, -1.2, 0.09, into, QUIET)
    view.words("Not reviewed by a specialist", left, -1.35, 0.09, into, QUIET)
    return (*SHEET, -1.6, high + 1.9)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table: lines by their points and marks by their places, and both by colour."""
    faults = []

    def there(name: str, colour: Any) -> Any:
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
        elif max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        return thing

    def corners(thing: Any) -> Any:
        return np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]

    for way, wanted in paths(table).items():
        line = there(f"line.{way}", COLOURS[way])
        if line is not None:
            got = corners(line)
            if len(got) != 2 * len(wanted) or np.abs(0.5 * (got[: len(wanted)] + got[len(wanted) :]) - wanted).max() > 1e-4:
                faults.append(f"line.{way}: does not go through its points")
        if wanted[:, 1].max() > RISE * TOP:
            faults.append(f"line.{way}: over the chart's top")
    for name, (x, low, middle, top, whose) in shares(table).items():
        dot, span = there(f"dot.{name}", COLOURS[whose]), there(f"span.{name}", COLOURS[whose])
        if dot is not None and math.hypot(dot.matrix_world.translation.x - x, dot.matrix_world.translation.z - middle) > 1e-4:
            faults.append(f"dot.{name}: not at its place")
        if span is not None:
            got = corners(span)
            if max(abs(got[:, 1].min() - low), abs(got[:, 1].max() - top), abs(got[:, 0].mean() - x)) > 1e-4:
                faults.append(f"span.{name}: not over its quarters")
        if top > RISE * TOP:
            faults.append(f"span.{name}: over the chart's top")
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
    ways = {TURNED: {"share": [0.2, 0.3, 0.45]}, TIPPED: {"share": [0.5, 0.6, 0.7]}}
    return {
        "steps": {"both": 3},
        "leg": {TURNED: {"through": [0.1 + 0.02 * n for n in range(21)]}, TIPPED: {"through": [0.1] * 10 + [0.2] * 11}},
        "speed": {"hind": {**ways, RECORDED: [0.6, 0.7, 0.9]}, "front": ways},
    }


def tested() -> int:
    """The chart of a made-up table, whole and spoiled, with some places worked out by hand."""
    table = tabled()

    def thing(name: str) -> Any:
        # Asked for each time, since what is held of one scene is gone with it.
        return bpy.data.objects[name]

    fresh(table)
    if misdrawn(table):
        raise SystemExit(f"bones tipped view self-test: the chart is not as its table: {misdrawn(table)[0]}")
    # Six units to a leg's length on the left, and 4.2 to the walking speed on the right.
    for name, x, z in (("dot.hind.turned", 7.3, 1.26), ("dot.hind.recorded", 8.2, 2.94), ("dot.front.tipped", 9.95, 2.52)):
        at = thing(name).matrix_world.translation
        if math.hypot(at.x - x, at.z - z) > 1e-4:
            raise SystemExit(f"bones tipped view self-test: {name} is at {at.x:.4f}, {at.z:.4f} on the chart")
    for way, x, z in ((TURNED, 5.0, 3.0), (TIPPED, 5.0, 1.2)):
        end = paths(table)[way][-1]
        if math.hypot(end[0] - x, end[1] - z) > 1e-9:
            raise SystemExit(f"bones tipped view self-test: the line of {way} ends at {end}")
    if len(shares(table)) != 5:
        raise SystemExit("bones tipped view self-test: a front leg recorded in full, which none was, or a mark left out")
    spoils: dict[str, Callable[[], None]] = {
        "a dot moved": lambda: setattr(thing("dot.hind.turned").location, "z", 1.4),
        "a dot in another's colour": lambda: setattr(thing("dot.front.tipped"), "color", COLOURS[TURNED]),
        "a dot gone": lambda: bpy.data.objects.remove(thing("dot.hind.recorded"), do_unlink=True),
        "a bar moved": lambda: setattr(thing("span.front.turned").location, "z", thing("span.front.turned").location.z + 0.05),
        "a bar in another's colour": lambda: setattr(thing("span.hind.tipped"), "color", INK),
        "a bar in place of another": lambda: setattr(thing("span.hind.recorded"), "data", thing("span.hind.tipped").data),
        "a line moved": lambda: setattr(thing("line.turned").location, "z", 0.05),
        "a line in another's colour": lambda: setattr(thing("line.tipped"), "color", COLOURS[TURNED]),
        "a line in place of another": lambda: setattr(thing("line.turned"), "data", thing("line.tipped").data),
        "a line gone": lambda: bpy.data.objects.remove(thing("line.tipped"), do_unlink=True),
    }
    for said, spoil in spoils.items():
        fresh(table)
        spoil()
        bpy.context.view_layer.update()
        if len(misdrawn(table)) != 1:
            raise SystemExit(f"bones tipped view self-test: {said} on the chart, and it was not noticed: {misdrawn(table)}")
    tall = json.loads(json.dumps(table))
    tall["leg"][TURNED]["through"][20], tall["speed"]["front"][TIPPED]["share"][2] = 0.8, 1.1
    fresh(tall)
    if misdrawn(tall) != ["line.turned: over the chart's top", "span.front.tipped: over the chart's top"]:
        raise SystemExit(f"bones tipped view self-test: marks over the chart's top, and it was not noticed: {misdrawn(tall)}")
    joints = np.tile(np.array([[0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, -2.0, 0.0], [0.5, -2.0, 0.0]]), (3, 1, 1))
    off = joints + np.array([0.0, 0.0, 0.4]) * np.array([0.0, 0.0, 1.0, 1.0])[:, None]
    held = {"recorded.joints": joints, "turned.joints": off, "tipped.joints": joints}
    as_told({TURNED: 0.2, TIPPED: 0.0}, held)
    try:
        as_told({TURNED: 0.2, TIPPED: 0.01}, held)
    except SystemExit:
        return len(spoils) + 1
    raise SystemExit("bones tipped view self-test: poses not as far off as told, and it was not noticed")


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
    as_told(table["drawn"], held)
    said: dict[str, Any] = {"places_held": step.saved(PAGE, held, args.out / "alligator.blend"), "pictures": []}
    legs, whole = (bpy.data.collections[name] for name in ("Legs", "Whole"))
    told = view.group("Words")
    lettered(table["drawn"], told)
    bpy.context.scene.frame_set(DRAWN + 1)
    view.only(legs, whole, told)
    view.draw(views / "alligator.png", view.side_camera("First", *BOX, 1440, 1800), 1440, 1800, args.publish / "alligator.webp" if args.publish else None)
    said["pictures"].append(str(views / "alligator.png"))
    if args.film:
        said["film"] = str(step.filmed(PAGE, held, args.out / "two-readings.mp4", (legs, whole, told), BOX, (lambda k: f"{5 * k}% through the time down", *NOW["alligator"]), PACE))
    group, box = fresh(table)
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones tipped view: {faults[0]}")
    step.flat(group, box, views / "off.png", args.publish / "off.webp" if args.publish else None)
    said["pictures"].append(str(views / "off.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
