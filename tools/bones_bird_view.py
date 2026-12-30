"""Draw a small bird's filmed leg with the pose rule's leg over it, and the two living lines side by side: two pictures and, with --film, the step.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_bird_view.py -- --publish docs/bones/v20 --film

It reads what `tools/bones_bird.py` wrote of the walk: the bones of the right
leg, and where each lies at each moment, as filmed and by the rule leant two
ways. How they are staged, saved, opened again and held against the arrays is
in `tools/bones_recorded_view.py`, and nothing is worked out here.

The second picture sets this study's table beside the alligators', which is
read from docs/bones/v19. The two were not told their joints' ranges in one
way, and the picture says so.

`--self-test` stages made-up boxes and spoils the saved scene, with no
deposit. The film needs ffmpeg. It shows every third moment of the walk,
about six times slower than the bird went.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import LEANS, NONE, QUIET, VIEWS
from bones_stand_view import paint
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v20" / "bird.json"
OTHER = ROOT / "docs" / "bones" / "v19" / "gator.json"
POSES = ROOT / "build" / "bones" / "v20" / "poses.npz"
OUT = ROOT / "build" / "bones" / "v20"
CREDIT = "Bird: Bishop and others 2021, PLOS Computational Biology, doi:10.1371/journal.pcbi.1008843, CC BY 4.0"
OTHER_CREDIT = "Alligator: Iijima, Blob and Hutchinson 2025, figshare 28485011, CC BY 4.0 by its DOI record"
OWN = "The filmed step is pieced together from several and was moved a little by its authors · not reviewed by a specialist"
AT = {("upright", "side"): (0.0, 4.25), ("hips", "side"): (5.0, 4.25), ("upright", "behind"): (0.0, 0.0), ("hips", "behind"): (5.0, 0.0)}
PAGE = step.Page("bones bird view", AT, 0.38, (2.1, 8.75), ("Thigh", "Shank", "Foot"), ("Body", "Thigh", "Shank", "Foot", "Toes"), 4)
# Four times five filmed bones and three of the rule's, four of the whole bird's leg and its skin, at four moments, three corners of each; and three bones of each of nine legs at their joints.
PLACES = 4 * (37 * 3 + 9 * 3)
BOX = (-2.6, 7.6, -1.45, 11.3)
RATE, TIMES = 20, 3


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--other", type=Path, default=OTHER, help="the alligator study's table")
    parser.add_argument("--poses", type=Path, default=POSES, help="what tools/bones_bird.py wrote of the walk")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes and spoil the saved scene, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def lettered(table: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    ground = table["ground"]
    view.words("Our T. rex leg rule, tried on a living bird", -2.35, 10.82, 0.36, into)
    view.words("Bone-coloured: the leg as filmed by X-ray. Coloured: where the rule puts it, told only where the hip and the foot are.", -2.35, 10.5, 0.165, into, SOFT)
    for lean, (colour, said) in LEANS.items():
        x = AT[lean, "side"][0] - 2.35
        view.words(said, x, 8.27, 0.25, into, colour)
        view.words(f"walking, knee {ground[lean]['gaits']['walk']:.2f} thigh-lengths off · running, {ground[lean]['gaits']['run']:.2f}", x, 8.0, 0.165, into, SOFT)
        for seen, words in VIEWS.items():
            view.words(words, x, AT[lean, seen][1] + 3.3, 0.15, into, SOFT)
            view.bar("Ground", x, x + 4.7, AT[lean, seen][1] - 0.02, AT[lean, seen][1], 30.0, SOFT, into)
    none = ground["none"]["gaits"]
    view.words(f"A pose picked by no rule at all: {none['walk']:.2f} walking, {none['run']:.2f} running. The thigh is {1000 * table['read']['thigh_m']:.0f} mm long. The rule says nothing of the toes.", -2.35, -0.8, 0.165, into)
    view.words(CREDIT, -2.35, -1.06, 0.115, into, SOFT)
    view.words(OWN, -2.35, -1.23, 0.115, into, SOFT)


def charted(table: Mapping[str, Any], other: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture: how far off the knee is by the rule each way and by none, for each leg of the birds and for the alligators."""
    long = 16.0
    ways = {"none": (NONE, "a pose picked by no rule"), "upright": (LEANS["upright"][0], "the T. rex rule as written"), "hips": (LEANS["hips"][0], "the same, leg let out at the hip")}
    ground, steps = table["ground"], other["steps"]
    rows = [(f"Bird, {gait}ning" if gait == "run" else f"Bird, {gait}ing", f"{side} leg", {way: ground[way]["cases"][f"{gait} {side}"] for way in ways}) for gait in ("walk", "run") for side in ("right", "left")]
    rows.append(("Alligators, walking", f"{other['asked']['steps']} steps", {way: steps[way]["knee"] for way in ways}))
    view.words("Both living lines do better with the leg let out at the hip", -3.2, 5.3, 0.36, into)
    view.words("How far the knee is put from where it was, in lengths of the animal's own thigh. Nearer nought is better.", -3.2, 4.97, 0.17, into, QUIET)
    for way, x in (("upright", -3.1), ("hips", 0.15), ("none", 3.95)):
        view.ball(f"key.{way}", (x, 0.0, 4.47), 0.1, ways[way][0], into)
        view.words(ways[way][1], x + 0.19, 4.41, 0.17, into)
    for k, share in enumerate((0.0, 0.1, 0.2, 0.3, 0.4)):
        view.bar("Rule", long * share - 0.008, long * share + 0.008, -0.05, 3.85, 6.0, INK if not k else paint("#c9cbcf"), into)
        view.words(f"{share:g}", long * share, -0.32, 0.17, into, QUIET, "CENTER")
    for row, (name, which, knees) in enumerate(rows):
        z = 3.5 - 0.68 * row - (0.2 if row == len(rows) - 1 else 0.0)
        view.words(name, -0.25, z + 0.02, 0.2, into, INK, "RIGHT")
        view.words(which, -0.25, z - 0.2, 0.15, into, QUIET, "RIGHT")
        view.bar("Row", long * min(knees.values()), long * max(knees.values()), z - 0.014, z + 0.014, 5.0, paint("#aeb1b7"), into)
        for depth, (way, (colour, _)) in enumerate(ways.items()):
            view.ball(f"{way}.{row}", (long * knees[way], -0.5 * depth, z), 0.12, colour, into)
    view.words("Two birds, one step each. Their two legs in one gait are not two witnesses: where one was not seen, the other filled in.", -3.2, -0.75, 0.17, into)
    view.words("The bird is told the ranges its own file gives its joints. Each alligator is told how the other seven use theirs.", -3.2, -1.0, 0.17, into)
    view.words(f"{CREDIT} · {OTHER_CREDIT}", -3.2, -1.3, 0.105, into, QUIET)
    view.words(OWN, -3.2, -1.47, 0.105, into, QUIET)
    return (-3.45, 7.15, -1.7, 5.85)


def main() -> None:
    args = arguments()
    if args.self_test:
        step.self_test(PAGE, PLACES)
        return
    table, other = (json.loads(path.read_text(encoding="utf-8")) for path in (args.table, args.other))
    with np.load(args.poses, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    thigh = float(np.linalg.norm(held["recorded.joints"][0, 1] - held["recorded.joints"][0, 0]))
    if abs(thigh - table["read"]["thigh_m"]) > 1e-5:
        raise SystemExit("bones bird view: the poses are not the ones the table was written with")
    # The film keeps other moments than the table asks, so its middle is near the table's and not the same.
    for lean in LEANS:
        off = np.linalg.norm(held[f"{lean}.joints"][:, 1] - held["recorded.joints"][:, 1], axis=1) / thigh
        if abs(float(np.nanmedian(off[held["down"]])) - table["ground"][lean]["cases"]["walk right"]) > 0.01:
            raise SystemExit(f"bones bird view: the {lean} poses are not as far off as the table says")
    path = args.out / "bird.blend"
    looked = step.saved(PAGE, held, path)
    scene = bpy.context.scene
    legs, whole = (bpy.data.collections[name] for name in ("Legs", "Whole"))
    told = view.group("Words")
    lettered(table, told)
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    # Halfway through the part of the step with the foot on the ground.
    scene.frame_set(1 + int(np.flatnonzero(held["down"])[: int(np.argmin(held["down"]))].mean()))
    view.only(legs, whole, told)
    view.draw(views / "leg.png", view.side_camera("First", *BOX, 1440, 1800), 1440, 1800, args.publish / "leg.webp" if args.publish else None)
    chart = view.group("Chart")
    step.flat(chart, charted(table, other, chart), views / "lines.png", args.publish / "lines.webp" if args.publish else None)
    said = {"scene": str(path), "places_held": looked, "pictures": [str(views / "leg.png"), str(views / "lines.png")]}
    if args.film:
        now = (lambda k: "foot on the ground" if held["down"][k] else "foot in the air", 5.3, 9.3)
        said["film"] = str(step.filmed(PAGE, held, args.out / "bird.mp4", (legs, whole, told), BOX, now, (RATE, TIMES)))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
