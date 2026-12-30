"""Draw a living alligator's recorded hind leg with the pose rule's leg over it: two pictures and, with --film, the step.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_gator_view.py -- --publish docs/bones/v19 --film

It reads what `tools/bones_gator.py` wrote of the one step recorded with its
swing: the bones, and where each lies at each moment, as recorded and by the
rule leant two ways. Nothing is worked out here. The bones are staged four
times over, from the side and from behind for each way of leaning, each
moment is keyed as a frame, the scene is saved and opened again with scripts
off, and every bone is held against the arrays before anything is drawn.

The page follows the hip, so the ground slides under it. A length on it is
told in the animal's own thighs, and the whole animal at the top is drawn
smaller, with its body stiff, only to say which leg this is.

`--self-test` stages made-up boxes and spoils the saved scene, with no
deposit. The film needs ffmpeg. Only recorded moments are drawn, twenty to
the second, played at half speed.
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
TABLE = ROOT / "docs" / "bones" / "v19" / "gator.json"
POSES = ROOT / "build" / "bones" / "v19" / "poses.npz"
OUT = ROOT / "build" / "bones" / "v19"
CREDIT = "Alligator: Iijima, Blob and Hutchinson 2025, figshare 28485011, CC BY 4.0 by its DOI record"
OWN = "The recorded leg is fitted to markers on the skin, not seen by X-ray · not reviewed by a specialist"
AT = {("upright", "side"): (0.0, 4.1), ("hips", "side"): (5.0, 4.1), ("upright", "behind"): (-0.7, 0.0), ("hips", "behind"): (4.3, 0.0)}
PAGE = step.Page("bones gator view", AT, 0.5, (2.9, 8.0), ("Thigh_proximal", "Crus", "Pes_digit"), ("Body", "Thigh_proximal", "Thigh_distal", "Crus", "Pes_digit"), 5)
# Four times nine bones, four of the whole animal's leg and its skin, at four moments, three corners of each; and three bones of each of nine legs at their joints.
PLACES = 4 * (41 * 3 + 9 * 3)
SPEED, RATE, TIMES = 0.5, 20, 2


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="what tools/bones_gator.py wrote of the step")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes and spoil the saved scene, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def lettered(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    steps = table["steps"]
    view.words("Our T. rex leg rule, tried on a living alligator", -2.35, 10.75, 0.36, into)
    view.words("Bone-coloured: the leg as recorded. Coloured: where the rule puts it, told only where the hip and the foot are.", -2.35, 10.42, 0.165, into, SOFT)
    for lean, (colour, said) in LEANS.items():
        x = AT[lean, "side"][0] - 2.35
        view.words(said, x, 7.32, 0.25, into, colour)
        view.words(f"knee {steps[lean]['knee']:.2f} thigh-lengths off over {table['asked']['steps']} steps", x, 7.04, 0.165, into, SOFT)
        for seen, words in VIEWS.items():
            view.words(words, x, AT[lean, seen][1] + 2.55, 0.15, into, SOFT)
            view.bar("Ground", x, x + 4.7, AT[lean, seen][1] - 0.02, AT[lean, seen][1], 30.0, SOFT, into)
    view.words(f"A pose picked by no rule at all is {steps['none']['knee']:.2f} thigh-lengths off. The thigh is {1000 * table['swing']['thigh_m']:.0f} mm long.", -2.35, -0.8, 0.165, into)
    view.words(CREDIT, -2.35, -1.06, 0.115, into, SOFT)
    view.words(OWN, -2.35, -1.23, 0.115, into, SOFT)


BOX = (-2.6, 7.6, -1.45, 11.3)


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture: for each animal, how far off the knee is by the rule each way and by none."""
    steps, animals = table["steps"], table["steps"]["animals"]
    long = 16.0
    ways = (("none", NONE, "a pose picked by no rule"), ("upright", LEANS["upright"][0], "the T. rex rule as written"), ("hips", LEANS["hips"][0], "the same, leg let out at the hip"))
    view.words("An alligator's leg needs letting out at the hip", -2.6, 6.75, 0.36, into)
    view.words("How far the knee is put from the recorded knee, in lengths of the animal's own thigh. Nearer nought is better.", -2.6, 6.42, 0.17, into, QUIET)
    for (way, colour, said), x in zip((ways[1], ways[2], ways[0]), (-2.5, 0.75, 4.55), strict=True):
        view.ball(f"key.{way}", (x, 0.0, 5.92), 0.1, colour, into)
        view.words(f"{said}: {steps[way]['knee']:.2f}", x + 0.19, 5.86, 0.17, into)
    for k, share in enumerate((0.0, 0.1, 0.2, 0.3, 0.4, 0.5)):
        view.bar("Rule", long * share - 0.008, long * share + 0.008, -0.05, 5.3, 6.0, INK if not k else paint("#c9cbcf"), into)
        view.words(f"{share:g}", long * share, -0.32, 0.17, into, QUIET, "CENTER")
    for row, one in enumerate(animals.values()):
        z = 4.9 - 0.64 * row
        weight = one["weight_kg"]
        said = f"{weight:.0f} kg" if weight >= 10 else f"{weight:.1f} kg" if weight >= 1 else f"{1000 * weight:.0f} g"
        view.words(said, -1.05, z - 0.06, 0.2, into, INK, "RIGHT")
        view.words(f"{one['steps']} step{'s' if one['steps'] > 1 else ''}", -0.25, z - 0.05, 0.16, into, QUIET, "RIGHT")
        view.bar("Row", long * min(one[way] for way, _, _ in ways), long * max(one[way] for way, _, _ in ways), z - 0.014, z + 0.014, 5.0, paint("#aeb1b7"), into)
        for depth, (way, colour, _) in enumerate(ways):
            view.ball(f"{way}.{row}", (long * one[way], -0.5 * depth, z), 0.12, colour, into)
    view.words(f"Eight alligators, lightest first, {table['asked']['steps']} steps. Each is told only how the other seven use their joints.", -2.6, -0.75, 0.17, into)
    view.words(f"The recording itself is only good to about {steps['loose']['knee']:.1f} of a thigh at the knee.", -2.6, -1.0, 0.17, into)
    view.words(CREDIT, -2.6, -1.3, 0.125, into, QUIET)
    view.words(OWN, -2.6, -1.49, 0.125, into, QUIET)
    return (-2.85, 8.75, -1.75, 7.35)


def main() -> None:
    args = arguments()
    if args.self_test:
        step.self_test(PAGE, PLACES)
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    with np.load(args.poses, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    swing = table["swing"]
    if len(held["times"]) != sum(swing["moments"].values()) or int(held["air"]) != swing["moments"]["air"]:
        raise SystemExit("bones gator view: the poses are not the ones the table was written with")
    step.as_told(PAGE, held, slice(int(held["air"]), None), {lean: swing["ground"][lean] for lean in LEANS})
    path = args.out / "gator.blend"
    looked = step.saved(PAGE, held, path)
    scene = bpy.context.scene
    legs, whole = (bpy.data.collections[name] for name in ("Legs", "Whole"))
    told = view.group("Words")
    lettered(table, held, told)
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    # Halfway through the part of the step with the foot on the ground.
    scene.frame_set(1 + (int(held["air"]) + len(held["times"])) // 2)
    view.only(legs, whole, told)
    view.draw(views / "leg.png", view.side_camera("First", *BOX, 1440, 1800), 1440, 1800, args.publish / "leg.webp" if args.publish else None)
    chart = view.group("Chart")
    box = charted(table, chart)
    step.flat(chart, box, views / "animals.png", args.publish / "animals.webp" if args.publish else None)
    said = {"scene": str(path), "places_held": looked, "pictures": [str(views / "leg.png"), str(views / "animals.png")]}
    if args.film:
        air = int(held["air"])
        now = (lambda k: "foot in the air" if k < air else "foot on the ground", 4.35, 8.05)
        said["film"] = str(step.filmed(PAGE, held, args.out / "gator.mp4", (legs, whole, told), BOX, now, (int(RATE * SPEED), TIMES)))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
