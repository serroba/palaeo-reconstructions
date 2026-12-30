"""Draw a scanned alligator's front leg set by one living step, with the leg rule's over it: two pictures and, with --film, the step.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_fore_view.py -- --publish docs/bones/v36 --film

It reads what `tools/bones_fore.py` wrote. How the bones are staged, saved,
opened again and held against the arrays is in `tools/bones_recorded_view.py`,
and nothing is worked out here.

The second picture is how far off each animal's elbow and knee are, told only
where its wrist or its ankle was.

`--self-test` stages made-up boxes, spoils the saved scene and looks at the
chart, with no deposit. The film needs ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import QUIET, VIEWS, Page
from bones_stand_view import paint
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v36" / "fore.json"
OUT = ROOT / "build" / "bones" / "v36"
POSES = OUT / "arm.npz"
SIDE, RULE, STRAIGHT, NONE = "side", "rule", "straight", "none"
WAYS = {SIDE: (paint("#257de0"), "Elbow straight out to the side"), RULE: (paint("#e8662a"), "Elbow where our leg rule puts it")}
PAGE = Page(
    tool="bones fore view",
    at={(SIDE, "side"): (0.1, 3.6), (RULE, "side"): (5.0, 3.6), (SIDE, "behind"): (-0.9, 0.0), (RULE, "behind"): (4.1, 0.0)},
    whole=0.62, whole_at=(3.9, 7.6), begins=("Humerus", "Forearm", "Hand"), bodies=("Body", "Humerus", "Forearm", "Hand"), ruled=4, ways=WAYS,
)  # fmt: skip
BOX = (-2.6, 7.6, -1.45, 11.3)
COLUMNS = {SIDE: -2.35, RULE: 2.65}
HEAD, OVER = 6.95, 2.55
# Every bone at four moments, three corners of each, and three bones of each of nine legs at their joints.
PLACES = 4 * (32 * 3 + 9 * 3)
# Which of the twenty-one moments the still picture is of.
DRAWN = 8
# So many moments to the second, and so many times over.
PACE = (7, 4)
NOW = (-2.35, 7.75)
GRID, PALER = paint("#c9cbcf"), paint("#9aa0a9")
CREDIT = "Bones: Macaulay and others 2023, CC BY 4.0 · Motion: Iijima and others 2021, figshare 16669747, CC BY 4.0"
OWN = "Set by angles from markers on the skin of another alligator, not seen by X-ray · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="the step tools/bones_fore.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and look at the chart, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def lettered(told: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    view.words("Where does an alligator's elbow go?", -2.35, 10.8, 0.36, into)
    view.words("Bone-coloured: a scanned front leg set by a living alligator's step. Coloured: told only where the wrist was.", -2.35, 10.48, 0.165, into, SOFT)
    for way, (colour, said) in WAYS.items():
        x = COLUMNS[way]
        view.words(said, x, HEAD, 0.25, into, colour)
        view.words(f"elbow {told[way]:.2f} of an upper arm off, the middle moment", x, HEAD - 0.28, 0.15, into, SOFT)
        for seen, words in VIEWS.items():
            view.words(words, x, PAGE.at[way, seen][1] + OVER, 0.15, into, SOFT)
            view.bar("Ground", x, x + 4.7, PAGE.at[way, seen][1] - 0.02, PAGE.at[way, seen][1], 30.0, SOFT, into)
    view.words("How the hand is held was not measured. It is drawn flat, pointing ahead, and tipped down when the wrist is up.", -2.35, -0.8, 0.155, into)
    view.words(CREDIT, -2.35, -1.06, 0.115, into, SOFT)
    view.words(OWN, -2.35, -1.23, 0.115, into, SOFT)


# The chart: a column for each animal, front legs to the left and back legs to the right.
RISE, APART = 3.4, 0.72
BLOCKS = {"elbow": (0.0, "Elbow, told where the wrist was"), "knee": (6.4, "Knee, told where the ankle was")}
MARKS = {RULE: WAYS[RULE][0], STRAIGHT: INK, SIDE: WAYS[SIDE][0], NONE: PALER}
SAID = {RULE: "our leg rule", STRAIGHT: "straight behind, or ahead for a knee", SIDE: "straight out to the side", NONE: "anywhere it could be"}
SHEET, TOP = (-0.95, 12.6), 1.2


def named(kilograms: float) -> str:
    return f"{kilograms:.2f}" if kilograms < 1 else f"{kilograms:.1f}" if kilograms < 100 else f"{kilograms:.0f}"


def lightest(table: Mapping[str, Any], joint: str) -> list[str]:
    """The animals a joint is known of, the lightest first."""
    return sorted(table[joint][RULE]["animals"], key=lambda name: float(table["weights"][name]))


def spots(table: Mapping[str, Any]) -> dict[str, tuple[float, float, str]]:
    """Every mark of the chart: where it is and what it stands for."""
    out = {}
    for joint, (left, _) in BLOCKS.items():
        for n, name in enumerate(lightest(table, joint)):
            for how in MARKS:
                out[f"{joint}.{name}.{how}"] = (left + APART * (n + 0.5), RISE * table[joint][how]["animals"][name], how)
    return out


def marked(name: str, x: float, z: float, how: str, into: Any) -> None:
    if how == NONE:
        view.bar(name, x - 0.24, x + 0.24, z - 0.02, z + 0.02, 4.0, MARKS[how], into)
    else:
        view.ball(name, (x, {RULE: -1.0, STRAIGHT: 0.0, SIDE: 0.0}[how], z), 0.11, MARKS[how], into)


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, high = -0.6, RISE * TOP
    view.words("One rule folds an alligator's front leg and its back leg", left, high + 1.35, 0.36, into)
    view.words("How far off each animal's elbow or knee is, in lengths of its own upper bone. Nearer nought is better.", left, high + 1.03, 0.17, into, QUIET)
    x = left
    for how, said in SAID.items():
        marked(f"key.{how}", x + (0.24 if how == NONE else 0.1), high + 0.67, how, into)
        view.words(said, x + (0.58 if how == NONE else 0.3), high + 0.61, 0.17, into)
        x += 0.85 + 0.088 * len(said)
    for joint, (start, said) in BLOCKS.items():
        names = lightest(table, joint)
        view.words(said, start, high + 0.2, 0.19, into)
        for n in range(6):
            z = RISE * 0.2 * n
            view.bar("Rule", start, start + APART * len(names), z - 0.008, z + 0.008, 6.0, GRID if n else INK, into)
            view.words(f"{0.2 * n:.1f}" if n else "0", start - 0.12, z - 0.06, 0.16, into, QUIET, "RIGHT")
        for n, name in enumerate(names):
            view.words(named(table["weights"][name]), start + APART * (n + 0.5), -0.3, 0.16, into, QUIET, "CENTER")
        view.words("each alligator's weight in kilograms", start + 0.5 * APART * len(names), -0.6, 0.16, into, QUIET, "CENTER")
    for name, (x, z, how) in spots(table).items():
        marked(name, x, z, how, into)
    view.words("The rule is told only the other animals' ranges. The hand and the foot are on the ground.", left, -0.98, 0.16, into)
    view.words("Iijima and others 2021, figshare 16669747, CC BY 4.0 · Iijima, Blob and Hutchinson 2025, figshare 28485011, CC BY 4.0 by its DOI record", left, -1.24, 0.09, into, QUIET)
    view.words("Not reviewed by a specialist", left, -1.39, 0.09, into, QUIET)
    return (*SHEET, -1.64, high + 1.9)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table: every mark by its place, its colour and its kind."""
    faults = []
    for name, (x, z, how) in spots(table).items():
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        corners = np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]
        middle = 0.5 * (corners.min(axis=0) + corners.max(axis=0))
        if math.hypot(middle[0] - x, middle[1] - z) > 1e-3:
            faults.append(f"{name}: not at its place")
        if max(abs(float(a) - float(b)) for a, b in zip(thing.color, MARKS[how], strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        if (np.ptp(corners[:, 0]) > 0.4) != (how == NONE):
            faults.append(f"{name}: a bar, or a dot, and should not be")
        if not 0.0 <= z <= RISE * TOP:
            faults.append(f"{name}: off the chart")
    return faults


def fresh(table: Mapping[str, Any]) -> tuple[Any, tuple[float, float, float, float]]:
    """The chart by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Chart")
    box = charted(table, group)
    bpy.context.view_layer.update()
    return group, box


def as_told(told: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse poses whose elbows are not as far off as the table they are drawn beside says."""
    joints = held["recorded.joints"]
    long = float(np.linalg.norm(joints[0, 1] - joints[0, 0]))
    if len(joints) != told["moments"]:
        raise SystemExit("bones fore view: the poses are not the ones the table was written with")
    for way in WAYS:
        off = float(np.median(np.linalg.norm(held[f"{way}.joints"][:, 1] - joints[:, 1], axis=1)) / long)
        if abs(off - told[way]) > 1e-3:
            raise SystemExit(f"bones fore view: the {way} poses are not as far off as the table says")


def tabled() -> dict[str, Any]:
    """A made-up table for the chart."""
    small = {RULE: 0.1, STRAIGHT: 0.3, SIDE: 0.8, NONE: 1.0}
    return {joint: {how: {"animals": {"a": off, "b": off + 0.05}} for how, off in small.items()} for joint in BLOCKS} | {"weights": {"b": 140.0, "a": 0.25}}


def tested() -> int:
    """The chart of a made-up table, whole and spoiled, with some places worked out by hand."""
    table = tabled()

    def thing(name: str) -> Any:
        # Asked for each time, since what is held of one scene is gone with it.
        return bpy.data.objects[name]

    fresh(table)
    if misdrawn(table):
        raise SystemExit(f"bones fore view self-test: the chart is not as its table: {misdrawn(table)[0]}")
    if len(spots(table)) != 16:
        raise SystemExit("bones fore view self-test: a mark is left out")
    # A column 0.72 wide to each animal, and 3.4 to the length of an upper bone.
    for name, x, z in (("elbow.a.rule", 0.36, 0.34), ("elbow.b.side", 1.08, 2.89), ("knee.b.straight", 7.48, 1.19)):
        at = thing(name).matrix_world.translation
        if math.hypot(at.x - x, at.z - z) > 1e-4:
            raise SystemExit(f"bones fore view self-test: {name} is at {at.x:.4f}, {at.z:.4f} on the chart")
    if [named(one) for one in (0.2443, 5.642, 139.7)] != ["0.24", "5.6", "140"]:
        raise SystemExit("bones fore view self-test: a weight is not said as it should be")
    spoils: dict[str, Callable[[], None]] = {
        "a dot moved": lambda: setattr(thing("elbow.a.rule").location, "z", 0.4),
        "a dot in another's colour": lambda: setattr(thing("knee.a.side"), "color", MARKS[RULE]),
        "a dot gone": lambda: bpy.data.objects.remove(thing("knee.b.rule"), do_unlink=True),
        "a bar moved": lambda: setattr(thing("elbow.b.none").location, "x", thing("elbow.b.none").location.x + 0.05),
        "a bar in another's colour": lambda: setattr(thing("elbow.a.none"), "color", INK),
        "a bar gone": lambda: bpy.data.objects.remove(thing("elbow.a.none"), do_unlink=True),
    }
    for said, spoil in spoils.items():
        fresh(table)
        spoil()
        bpy.context.view_layer.update()
        if len(misdrawn(table)) != 1:
            raise SystemExit(f"bones fore view self-test: {said} on the chart, and it was not noticed: {misdrawn(table)}")
    fresh(table)
    place = tuple(thing("elbow.a.none").matrix_world.translation)
    bar = thing("elbow.a.none")
    bar.data = thing("elbow.a.side").data
    bar.scale = (1.0, 1.0, 1.0)
    bar.location = (spots(table)["elbow.a.none"][0], place[1], spots(table)["elbow.a.none"][1])
    bpy.context.view_layer.update()
    if misdrawn(table) != ["elbow.a.none: a bar, or a dot, and should not be"]:
        raise SystemExit(f"bones fore view self-test: a dot in place of a bar, and it was not noticed: {misdrawn(table)}")
    tall = json.loads(json.dumps(table))
    tall["knee"][SIDE]["animals"]["b"] = 1.3
    fresh(tall)
    if misdrawn(tall) != ["knee.b.side: off the chart"]:
        raise SystemExit("bones fore view self-test: a dot off the chart, and it was not noticed")
    joints = np.tile(np.array([[0.0, 0.0, 0.0], [0.0, -2.0, 0.0], [1.0, -4.0, 0.0], [2.0, -4.0, 0.0]]), (3, 1, 1))
    held = {"recorded.joints": joints, "side.joints": joints + np.array([0.0, 0.0, 1.0]) * np.array([0.0, 1.0, 0.0, 0.0])[:, None], "rule.joints": joints}
    as_told({SIDE: 0.5, RULE: 0.0, "moments": 3}, held)
    for wrong in ({SIDE: 0.5, RULE: 0.01, "moments": 3}, {SIDE: 0.5, RULE: 0.0, "moments": 4}):
        try:
            as_told(wrong, held)
        except SystemExit:
            continue
        raise SystemExit("bones fore view self-test: poses not as far off as told, and it was not noticed")
    return len(spoils) + 2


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
    said: dict[str, Any] = {"places_held": step.saved(PAGE, held, args.out / "arm.blend"), "pictures": []}
    legs, whole = (bpy.data.collections[name] for name in ("Legs", "Whole"))
    told = view.group("Words")
    lettered(table["drawn"], told)
    bpy.context.scene.frame_set(DRAWN + 1)
    view.only(legs, whole, told)
    view.draw(views / "arm.png", view.side_camera("First", *BOX, 1440, 1800), 1440, 1800, args.publish / "arm.webp" if args.publish else None)
    said["pictures"].append(str(views / "arm.png"))
    if args.film:
        said["film"] = str(step.filmed(PAGE, held, args.out / "front-leg.mp4", (legs, whole, told), BOX, (lambda k: f"{5 * k}% through the time down", *NOW), PACE))
    group, box = fresh(table)
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones fore view: {faults[0]}")
    step.flat(group, box, views / "off.png", args.publish / "off.webp" if args.publish else None)
    said["pictures"].append(str(views / "off.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
