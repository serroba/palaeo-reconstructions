"""Draw two living animals' legs with the rule's leg over them, told everything and told eight numbers: three pictures and, with --film, both strides.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_few_view.py -- --publish docs/bones/v29 --film

It reads what `tools/bones_few.py` wrote of one stride of an alligator and one
of a walking bird. How the bones are staged, saved, opened again and held
against the arrays is in `tools/bones_recorded_view.py`, and nothing is worked
out here. Told eight numbers, the rule also has the animal's body where it was
not, so there the body is drawn in the rule's colour as well.

The third picture is the table: how far off the knee is by each way of
telling, for each kind of walk.

`--self-test` stages made-up boxes for both pages, spoils the saved scenes and
looks at the chart's marks, with no deposit. The film needs ffmpeg. The
alligator is shown at half its pace and the bird about six times slower than
it went.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import NONE, QUIET, VIEWS
from bones_stand_view import paint
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v29" / "few.json"
POSES = OUT = ROOT / "build" / "bones" / "v29"
FULL, TOLD, OURS = "full", "told", "ours"
WAYS = {FULL: (paint("#257de0"), "Told where body and foot were"), TOLD: (paint("#e8662a"), "Told eight numbers")}
CREDITS = {
    "alligator": "Alligator: Iijima, Blob and Hutchinson 2025, figshare 28485011, CC BY 4.0 by its DOI record",
    "tinamou": "Bird: Bishop and others 2021, PLOS Computational Biology, doi:10.1371/journal.pcbi.1008843, CC BY 4.0",
}
OWN = {
    "alligator": "The recorded leg is fitted to markers on the skin, not seen by X-ray · not reviewed by a specialist",
    "tinamou": "The filmed step is pieced together from several and was moved a little by its authors · not reviewed by a specialist",
}
PAGES = {
    "alligator": step.Page(
        "bones few view", {(FULL, "side"): (0.0, 4.1), (TOLD, "side"): (5.0, 4.1), (FULL, "behind"): (-0.7, 0.0), (TOLD, "behind"): (4.3, 0.0)}, 0.5, (2.9, 8.0),
        ("Thigh_proximal", "Crus", "Pes_digit"), ("Body", "Thigh_proximal", "Thigh_distal", "Crus", "Pes_digit"), 5, WAYS, (TOLD,),
    ),
    "tinamou": step.Page(
        "bones few view", {(FULL, "side"): (0.0, 4.25), (TOLD, "side"): (5.0, 4.25), (FULL, "behind"): (0.0, 0.0), (TOLD, "behind"): (5.0, 0.0)}, 0.38, (2.1, 8.75),
        ("Thigh", "Shank", "Foot"), ("Body", "Thigh", "Shank", "Foot", "Toes"), 4, WAYS, (TOLD,),
    ),
}  # fmt: skip
# Every bone at four moments, three corners of each, and three bones of each of nine legs at their joints. The rule's body is drawn twice.
PLACES = {"alligator": 4 * (43 * 3 + 9 * 3), "tinamou": 4 * (39 * 3 + 9 * 3)}
TITLES = {"alligator": "A living alligator's leg, told less", "tinamou": "A living bird's leg, told less"}
# The words' heights: the columns' names, and over each leg.
HEADS, OVER = {"alligator": 7.32, "tinamou": 8.27}, {"alligator": 2.55, "tinamou": 3.3}
NOW = {"alligator": (4.35, 8.05), "tinamou": (5.3, 9.3)}
BOX = (-2.6, 7.6, -1.45, 11.3)
# How many frames a second, and how many times over.
PACE = {"alligator": (10, 1), "tinamou": (20, 2)}
KINDS = {"alligator": "Alligators, walking", "tinamou.walk": "Bird, walking", "tinamou.run": "Bird, running"}
PARTS = {"down": "Foot on the ground", "air": "Foot in the air"}
LONG, TOP, APART = 11.4, 6.05, 0.62
# The chart's left and right edges, and how far from a dot's middle it still is.
SHEET, DOT = (-3.65, 8.65), 0.12
# How many corners a ring has round it.
ROUND = 64


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="the folder tools/bones_few.py wrote the two strides to")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scenes and look at the chart, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def lettered(animal: str, stride: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    page = PAGES[animal]
    view.words(TITLES[animal], -2.35, 10.8, 0.36, into)
    view.words("Bone-coloured: the leg as recorded. Coloured: where our leg rule puts it.", -2.35, 10.48, 0.165, into, SOFT)
    for way, (colour, said) in WAYS.items():
        x, z = page.at[FULL if way == FULL else TOLD, "side"][0] - 2.35, HEADS[animal]
        view.words(said, x, z, 0.25, into, colour)
        view.words(f"knee {stride[way]['down']:.2f} thigh-lengths off on the ground, {stride[way]['air']:.2f} in the air", x, z - 0.28, 0.15, into, SOFT)
        for seen, words in VIEWS.items():
            view.words(words, x, page.at[way, seen][1] + OVER[animal], 0.15, into, SOFT)
            view.bar("Ground", x, x + 4.7, page.at[way, seen][1] - 0.02, page.at[way, seen][1], 30.0, SOFT, into)
    view.words("The eight: hip height, stride, time on the ground, where the foot is set (two), tilt, and how it is lifted (two).", -2.35, -0.8, 0.165, into)
    view.words(CREDITS[animal], -2.35, -1.06, 0.115, into, SOFT)
    view.words(OWN[animal], -2.35, -1.23, 0.115, into, SOFT)


def ring(name: str, at: tuple[float, float, float], colour: Any, into: Any) -> None:
    """A hollow dot, through which what is behind it is seen."""
    round_ = np.linspace(0.0, 2.0 * np.pi, ROUND, endpoint=False)
    points = np.concatenate([size * np.stack([np.cos(round_), 0.0 * round_, np.sin(round_)], axis=1) for size in (0.075, 0.13)])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], [(k, (k + 1) % ROUND, ROUND + (k + 1) % ROUND, ROUND + k) for k in range(ROUND)])
    thing = bpy.data.objects.new(name, mesh)
    thing.location, thing.color = at, colour
    into.objects.link(thing)


def marks(table: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """Where each dot of the chart is: the part of the stride, the kind of walk and the way of telling."""
    out = {}
    for p, part in enumerate(PARTS):
        for k, kind in enumerate(KINDS):
            told = table["legs"][f"{kind}.{part}"]
            z = TOP - 0.75 - APART * k - p * (APART * len(KINDS) + 0.75)
            for way in (FULL, TOLD, OURS, "none"):
                out[f"{part}.{kind}.{way}"] = (LONG * told[way]["knee"], z)
    return out


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The third picture: how far off the knee is by each way of telling, for each kind of walk, on the ground and in the air."""
    dots = marks(table)
    low = min(z for _, z in dots.values()) - 0.4
    view.words("What telling a leg only eight numbers costs", -3.4, TOP + 1.55, 0.36, into)
    view.words("How far the knee is put from where it was, in lengths of the animal's own thigh. Nearer nought is better.", -3.4, TOP + 1.22, 0.17, into, QUIET)
    said = {FULL: "told where body and foot were", TOLD: "told eight numbers", OURS: "eight, four of them our T. rex's", "none": "no rule"}
    colours = {FULL: WAYS[FULL][0], TOLD: WAYS[TOLD][0], OURS: WAYS[TOLD][0], "none": NONE}

    def dot(name: str, x: float, z: float, way: str, depth: float) -> None:
        if way == OURS:
            ring(name, (x, -0.5 * depth, z), colours[way], into)
        else:
            view.ball(name, (x, -0.5 * depth, z), DOT, colours[way], into)

    for way, x in zip(said, (-3.3, 0.15, 2.4, 5.65), strict=True):
        dot(f"key.{way}", x, TOP + 0.7, way, 0)
        view.words(said[way], x + 0.2, TOP + 0.64, 0.17, into)
    for k, share in enumerate((0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)):
        view.bar("Rule", LONG * share - 0.008, LONG * share + 0.008, low, TOP - 0.4, 6.0, INK if not k else paint("#c9cbcf"), into)
        view.words(f"{share:g}", LONG * share, low - 0.27, 0.17, into, QUIET, "CENTER")
    for part, words in PARTS.items():
        first = dots[f"{part}.{next(iter(KINDS))}.{FULL}"][1]
        view.words(words, -3.4, first + 0.36, 0.17, into, QUIET)
        for kind, name in KINDS.items():
            here = {way: dots[f"{part}.{kind}.{way}"] for way in said}
            z = here[FULL][1]
            view.words(name, -0.25, z - 0.06, 0.2, into, INK, "RIGHT")
            view.bar("Row", min(x for x, _ in here.values()), max(x for x, _ in here.values()), z - 0.014, z + 0.014, 5.0, paint("#aeb1b7"), into)
            for depth, way in enumerate(("none", OURS, TOLD, FULL)):
                dot(f"{part}.{kind}.{way}", *here[way], way, depth)
    legs = table["legs"]
    view.words(f"{legs['alligator.down']['legs']} steps of alligators on the ground and one in the air; two birds, one stride each, both legs.", -3.4, low - 0.68, 0.17, into)
    view.words("Four supposed: how long the foot is down, how far ahead it is set, and how it is lifted. The rest are the animal's own.", -3.4, low - 0.93, 0.17, into)
    view.words(f"{CREDITS['alligator']} · {CREDITS['tinamou']}", -3.4, low - 1.23, 0.105, into, QUIET)
    view.words("Not reviewed by a specialist", -3.4, low - 1.4, 0.105, into, QUIET)
    return (*SHEET, low - 1.63, TOP + 2.1)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not where the table has it, or not in its colour."""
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
        wanted = NONE if way == "none" else WAYS[FULL if way == FULL else TOLD][0]
        if max(abs(a - b) for a, b in zip(thing.color, wanted, strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        # Every corner of a ring is well away from its middle.
        nearest = min(corner.co.length for corner in thing.data.vertices)
        if (len(thing.data.polygons) == ROUND and nearest > 0.07) != (way == OURS):
            faults.append(f"{name}: hollow, or full, and should not be")
    return faults


def tested_chart() -> None:
    """The chart of a made-up table, whole and spoiled, with two dots' places worked out by hand."""
    table = {"legs": {f"{kind}.{part}": {"legs": 3, **{way: {"knee": 0.05 + 0.1 * w + 0.01 * k} for w, way in enumerate((FULL, TOLD, OURS, "none"))}} for k, kind in enumerate(KINDS) for part in PARTS}}

    def fresh(table: Mapping[str, Any] = table) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        view.studio()
        charted(table, view.group("Chart"))
        bpy.context.view_layer.update()

    def moved(name: str) -> None:
        bpy.data.objects[name].location.x += 0.01

    def coloured(name: str, like: str) -> None:
        bpy.data.objects[name].color = bpy.data.objects[like].color

    def filled(name: str, like: str) -> None:
        bpy.data.objects[name].data = bpy.data.objects[like].data

    def closed(name: str) -> None:
        for corner in bpy.data.objects[name].data.vertices[:ROUND]:
            corner.co *= 0.1

    spoils = {
        "a dot moved": lambda: moved("air.tinamou.run.told"),
        "a dot in another's colour": lambda: coloured("down.alligator.full", "down.alligator.none"),
        "a hollow dot filled": lambda: filled("down.tinamou.walk.ours", "down.alligator.told"),
        "a hollow dot closed": lambda: closed("air.tinamou.run.ours"),
        "a dot gone": lambda: bpy.data.objects.remove(bpy.data.objects["air.alligator.none"], do_unlink=True),
    }
    fresh()
    if misdrawn(table):
        raise SystemExit(f"bones few view self-test: the chart is not as its table: {misdrawn(table)[0]}")
    # The running bird told eight numbers, 0.17 of a thigh off: third row of the first part. The alligators by no rule, 0.35: first row of the second.
    for name, x, z in (("down.tinamou.run.told", 1.938, 4.06), ("air.alligator.none", 3.99, 2.69)):
        at = bpy.data.objects[name].matrix_world.translation
        if abs(at.x - x) > 1e-5 or abs(at.z - z) > 1e-5:
            raise SystemExit(f"bones few view self-test: {name} is at {at.x:.3f}, {at.z:.3f}")
    for said, spoil in spoils.items():
        fresh()
        spoil()
        bpy.context.view_layer.update()
        if not misdrawn(table):
            raise SystemExit(f"bones few view self-test: {said}, and it was not noticed")
    # A knee so far off that its dot would be past the picture's right edge.
    far = {"legs": {**table["legs"], "tinamou.walk.air": {**table["legs"]["tinamou.walk.air"], OURS: {"knee": 0.8}}}}
    fresh(far)
    if misdrawn(far) != ["air.tinamou.walk.ours: off the chart's edge"]:
        raise SystemExit("bones few view self-test: a dot off the chart's edge, and it was not noticed")
    print(json.dumps({"chart": "passed", "spoiled_and_noticed": len(spoils) + 1}))


def as_told(stride: Mapping[str, Any], held: Mapping[str, Any], ways: Sequence[str] = tuple(WAYS)) -> None:
    """Refuse poses that are not as far off as the table they are drawn beside says."""
    if len(held["times"]) != stride["moments"]:
        raise SystemExit("bones few view: the poses are not the ones the table was written with")
    down = held["down"].astype(bool)
    for way, lost in zip(ways, held["lost"], strict=True):
        if int(lost.sum()) != stride[way]["not_found"]:
            raise SystemExit(f"bones few view: the {way} poses are not the ones the table was written with")
        thighs = np.linalg.norm(held["recorded.joints"][:, 1] - held["recorded.joints"][:, 0], axis=1)
        off = np.linalg.norm(held[f"{way}.joints"][:, 1] - held["recorded.joints"][:, 1], axis=1) / thighs
        for part, there in (("down", down), ("air", ~down)):
            if abs(float(np.median(off[there & ~lost])) - stride[way][part]) > 1e-3:
                raise SystemExit(f"bones few view: the {way} poses are not as far off as the table says")


def told_now(held: Mapping[str, Any], k: int) -> str:
    """What is written at a moment: where the foot is, and whether the leg told eight numbers did not reach."""
    return ("foot on the ground" if held["down"][k] else "foot in the air") + (" · orange out of reach" if held["lost"][1][k] else "")


def joined(parts: list[Path], path: Path) -> None:
    """One film after another."""
    listed = path.with_suffix(".txt")
    listed.write_text("".join(f"file '{one.resolve()}'\n" for one in parts), encoding="utf-8")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listed), "-c", "copy", "-movflags", "+faststart", str(path)], check=True)


def main() -> None:
    args = arguments()
    if args.self_test:
        for animal, page in PAGES.items():
            step.self_test(page, PLACES[animal])
        tested_chart()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    said: dict[str, Any] = {"places_held": {}, "pictures": []}
    films = []
    for animal, page in PAGES.items():
        with np.load(args.poses / f"{animal}.npz", allow_pickle=False) as opened:
            held = {name: opened[name] for name in opened.files}
        stride = table["strides"][animal]
        as_told(stride, held)
        said["places_held"][animal] = step.saved(page, held, args.out / f"{animal}.blend")
        legs, whole = (bpy.data.collections[name] for name in ("Legs", "Whole"))
        told = view.group("Words")
        lettered(animal, stride, told)
        # Halfway through the longest time the foot is on the ground.
        down = np.flatnonzero(held["down"])
        run = max(np.split(down, np.flatnonzero(np.diff(down) > 1) + 1), key=len)
        bpy.context.scene.frame_set(1 + int(run[len(run) // 2]))
        view.only(legs, whole, told)
        view.draw(views / f"{animal}.png", view.side_camera("First", *BOX, 1440, 1800), 1440, 1800, args.publish / f"{animal}.webp" if args.publish else None)
        said["pictures"].append(str(views / f"{animal}.png"))
        if args.film:
            across, high = NOW[animal]
            films.append(step.filmed(page, held, args.out / f"{animal}.mp4", (legs, whole, told), BOX, (lambda k, held=held: told_now(held, k), across, high), PACE[animal]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    chart = view.group("Chart")
    box = charted(table, chart)
    bpy.context.view_layer.update()
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones few view: {faults[0]}")
    step.flat(chart, box, views / "worth.png", args.publish / "worth.webp" if args.publish else None)
    said["pictures"].append(str(views / "worth.png"))
    if films:
        joined(films, args.out / "told-less.mp4")
        said["film"] = str(args.out / "told-less.mp4")
    print(json.dumps(said))


if __name__ == "__main__":
    main()
