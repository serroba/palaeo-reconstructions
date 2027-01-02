"""Join the Microraptor's parts into one skin, and draw it.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_microraptor_view.py -- --join
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_microraptor_view.py -- --publish docs/bones/v51 --film

Both need what `tools/bones_microraptor.py --lay` wrote, and the second the
table it writes once the parts are joined. The joining, the scene and the film
are those of `tools/bones_velociraptor_view.py`, on a finer grid, as the animal
is smaller. The first picture shows it beside the chicken whose skin it wears,
the second which of its skin is known and guessed, and the third holds its shin
and its tail to the fossils. `--self-test` draws the third from made-up numbers,
stages made-up boxes at this animal's size, and spoils both to see that it is
noticed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat_join as join
import bones_coat_view as coat
import bones_recorded_view as step
import bones_velociraptor_view as draft
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_sway_view import mesh_of, ribbon
from bones_tailor_view import told
from bones_velociraptor_view import KINDS, TONE, UPRIGHT
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v51" / "microraptor.json"
OUT = ROOT / "build" / "bones" / "v51"
PIECES, SKIN = OUT / "pieces.npz", OUT / "skin.npz"

GRID = draft.Grid(cell=1.0, closed=4.0, gives={**draft.GRID.gives, "tail2": 0.4, "tail3": 0.2}, least=0.4, near=5.0)
# A millimetre on the page, and how far ahead of its hip the animal turns about.
SIZE, HUB = 0.0125, -95.0
SAYS = (
    "A Microraptor, drafted from a chicken",
    "A scanned chicken, without feathers, drawn at nine tenths of its size",
    "Its skin goes over the published outlines of a Microraptor's bones",
    "What a chicken does not have is made of the outlines themselves",
    "The draft, joined into one skin",
)
# The kinds of skin in the words of this animal, whose tail is not guessed.
SAID = {**KINDS, "guessed": (KINDS["guessed"][0], "Guessed: what fills the corner behind the hips")}
OWN = "A draft. It has none of the long feathers the animal had on its arms, legs and tail · the pose is chosen · the head is only its outline · not reviewed by a specialist"
CREDIT = draft.CREDIT


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--pieces", type=Path, default=PIECES, help="what tools/bones_microraptor.py --lay wrote")
    parser.add_argument("--skin", type=Path, default=SKIN, help="the joined skin")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--join", action="store_true", help="join the parts, write the skin, and stop")
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="draw a made-up chart and stage made-up boxes, and spoil them, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The pictures.


FIRST, FIRST_SHEET = (-6.6, 6.6, -1.2, 10.9), (1440, 1320)
# A millimetre of the two that stand side by side.
BESIDE = 0.0092


def first(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> None:
    """The draft turned towards the reader, and from its side next to the chicken at the same scale."""
    left = FIRST[0] + 0.3
    ground = np.array([0.0, draft.soles(held), 0.0])
    low = float(held["chicken"][:, 1].min())
    skin = table["skin"]
    view.words("A Microraptor in a chicken's skin", left, 10.15, 0.5, into)
    view.words(f"A first draft, {skin['long'] / 10:.0f} cm long and {skin['hip'] / 10:.0f} cm high at the hip, standing with its back level", left, 9.73, 0.23, into, SOFT)
    draft.laid("near", held["skin.points"], held["skin.faces"], coat.seen_from(42.0, 12.0), (0.9, 4.5), ground, 0.0155, TONE, into)
    draft.laid("side", held["skin.points"], held["skin.faces"], coat.seen_from(0.0, 0.0), (-1.55, 0.45), ground, BESIDE, TONE, into)
    draft.laid("chicken", held["chicken"], held["quads"], coat.seen_from(0.0, 0.0), (4.0, 0.45), np.array([held["chicken.hip"][0], low, held["chicken.hip"][2]]), BESIDE, draft.CHICKEN, into, -4.0)
    view.words("The chicken, to the same scale", 2.6, 0.08, 0.18, into, SOFT)
    view.bar("Rule", -6.0, -6.0 + 100 * BESIDE, 0.34, 0.38, 2.0, INK, into)
    view.words("10 cm", -6.0, 0.08, 0.18, into, SOFT)
    view.words(OWN, left, -0.65, 0.15, into, SOFT)
    view.words(CREDIT, left, -0.95, 0.13, into, SOFT)


SECOND, SECOND_SHEET = (-6.6, 6.6, -1.1, 11.0), (1440, 1320)


def second(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> None:
    """Which skin is which, and the outlines under it."""
    left = SECOND[0] + 0.3
    ground = np.array([0.0, draft.soles(held), 0.0])
    side = coat.seen_from(0.0, 0.0)
    view.words("What is the chicken's, what is an outline, and what is guessed", left, 10.3, 0.42, into)
    for n, (name, (colour, said)) in enumerate(SAID.items()):
        z = 9.85 - 0.34 * n
        view.bar("Key", left, left + 0.4, z - 0.01, z + 0.15, 2.0, paint(colour), into)
        view.words(f"{said}: {100 * table['skin']['kinds'][name]:.0f}% of the surface", left + 0.55, z, 0.21, into, SOFT)
    for name, (points, faces) in draft.split(held).items():
        draft.laid(f"kind.{name}", points, faces, side, (1.35, 4.95), ground, SIZE, paint(KINDS[name][0]), into)
    view.words("The published outlines, posed. The neck's is left out, as it is of a straight neck", left, 4.45, 0.21, into, SOFT)
    for name in dict.fromkeys(str(one) for one in held["bones.whose"]):
        corner, faces = draft.hull(held["bones.points"][held["bones.whose"] == name])
        draft.laid(f"outline.{name}", corner, faces, side, (1.35, 0.35), ground, SIZE, draft.BONE, into)
    view.words(OWN, left, -0.55, 0.15, into, SOFT)
    view.words(CREDIT, left, -0.85, 0.13, into, SOFT)


WHOSE = {"draft": ("#257de0", "This draft"), "outline": ("#8fbdf0", "The tail's outline alone"), "anchiornis": ("#e8662a", "Anchiornis, a near relative"), "microraptor": ("#8a8578", "Microraptor, the fossil STM 6-86")}
# Where each half of the chart begins and how wide it is, how much of the shin's length a unit up is, and how much of it is shown.
HALVES = {"shin": (0.0, 5.2, 1.0), "tail": (6.9, 5.2, 3.5)}
RISE, MOST, LINE, DOT = 16.0, 0.30, 0.06, 0.085


def spots(table: Mapping[str, Any]) -> dict[str, tuple[float, float, Any]]:
    """Every dot of the chart: one for each place read off a fossil."""
    return {
        f"dot.{name}.{n}": (HALVES[what][0] + HALVES[what][1] * place / HALVES[what][2], RISE * wide, paint(WHOSE[whose][0]))
        for name, some in table["fossils"].items()
        if "." in name
        for what, whose in [name.split(".")]
        for n, (place, wide, _) in enumerate(some)
    }


def lines(table: Mapping[str, Any]) -> dict[str, Any]:
    """The draft's own line in each half, through every place it was measured at, and the one of the outline its tail was made from."""
    out = {}
    for what, (begins, wide, whole) in HALVES.items():
        places = sorted({(place, own) for name, some in table["fossils"].items() if name.startswith(f"{what}.") for place, _, own in some})
        out[f"line.{what}"] = np.array([(begins + wide * place / whole, 0.0, RISE * own) for place, own in places])
    begins, wide, whole = HALVES["tail"]
    out["line.outline"] = np.array([(begins + wide * place / whole, 0.0, RISE * deep) for place, deep in table["fossils"]["outline"]])
    return out


def drawn(name: str) -> Any:
    """The colour of a line."""
    return paint(WHOSE["outline" if name == "line.outline" else "draft"][0])


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The third picture."""
    left, top = -0.75, RISE * MOST
    view.words("The draft's shin is like Anchiornis's, and its tail is thicker", left, top + 1.95, 0.36, into)
    view.words("From front to back down the shin, and from top to bottom along the tail, as a share of the shin's length. Microraptor's own shin is wider near the ankle", left, top + 1.6, 0.18, into, QUIET)
    for n, (colour, said) in enumerate(WHOSE.values()):
        x = left + (0.0, 1.75, 4.75, 8.1)[n]
        if n > 1:
            view.ball(f"key.{n}", (x + 0.1, 0.0, top + 1.16), DOT, paint(colour), into)
        else:
            view.bar("Key", x, x + 0.35, top + 1.13, top + 1.19, 2.0, paint(colour), into)
        view.words(said, x + (0.3 if n > 1 else 0.45), top + 1.1, 0.18, into)
    for what, (begins, wide, whole) in HALVES.items():
        view.words({"shin": "The shin", "tail": "The tail"}[what], begins, top + 0.45, 0.24, into)
        for n in range(4):
            z = RISE * 0.1 * n
            view.bar("Rule", begins, begins + wide, z - 0.008, z + 0.008, 6.0, coat.GRID if n else INK, into)
            view.words(f"{10 * n}%", begins - 0.1, z - 0.06, 0.16, into, QUIET, "RIGHT")
        for at, said in {"shin": ((0.0, "knee"), (0.5, "halfway"), (1.0, "ankle")), "tail": ((0.0, "hip"), (1.0, "1 shin behind"), (2.0, "2"), (3.0, "3"))}[what]:
            view.words(said, begins + wide * at / whole, -0.3, 0.16, into, QUIET, "CENTER")
    for name, path in lines(table).items():
        line = bpy.data.objects.new(name, mesh_of(name, *ribbon(path, LINE)))
        line.color = drawn(name)
        into.objects.link(line)
    for name, (x, z, colour) in spots(table).items():
        view.ball(name, (x, 0.0, z), DOT, colour, into)
    view.words("Nothing was fitted to the fossils. They are pressed flat, which may have widened them. Read off figure 1 of Wang and others 2017, doi:10.1038/ncomms14576, and figure 4 of Chotard and others 2025, doi:10.1186/s12862-025-02372-0.", left, -0.75, 0.125, into, QUIET)
    view.words("Both CC BY 4.0. Not reviewed by a specialist", left, -0.97, 0.125, into, QUIET)
    return (left - 0.35, 12.5, -1.2, top + 2.5)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """Which dots and lines of the open chart are not as the table has them."""
    faults = []

    def there(name: str, colour: Any) -> Any:
        if name not in bpy.context.scene.objects:
            faults.append(f"no {name}")
            return None
        if np.abs(np.array(bpy.data.objects[name].color) - colour).max() > 1e-4:
            faults.append(f"{name}: not in its colour")
        return told(name)

    for name, (x, z, colour) in spots(table).items():
        here = there(name, colour)
        if here is not None and np.abs(0.5 * (here.min(axis=0) + here.max(axis=0))[[0, 2]] - [x, z]).max() > 1e-4:
            faults.append(f"{name}: not at its number")
    for name, path in lines(table).items():
        here = there(name, drawn(name))
        if here is not None and (len(here) != 2 * len(path) or np.abs(0.5 * (here[: len(path)] + here[len(path) :]) - path).max() > 1e-4):
            faults.append(f"{name}: not along its numbers")
    return faults


# The self-test.


def tested() -> dict[str, int]:
    """Draw a made-up chart and stage made-up boxes at this animal's size, spoil them one thing at a time, and fail if any of it is not noticed."""
    table = {"fossils": {"long": 100.0, "shin.anchiornis": [[0.25, 0.25, 0.2], [0.5, 0.2, 0.15]], "shin.microraptor": [[0.4, 0.18, 0.17], [0.8, 0.16, 0.1]], "tail.anchiornis": [[0.5, 0.14, 0.2], [2.0, 0.08, 0.1]], "outline": [[0.5, 0.17], [2.0, 0.08]]}}
    if list(lines(table)["line.shin"][:, 2] / RISE) != [0.2, 0.17, 0.15, 0.1]:
        raise SystemExit("bones microraptor view: the line does not go through its places in their order")
    # Every colour by itself, as the chart below is held to the same ones it is drawn in.
    dots = spots(table)
    for colour, want in ((dots["dot.shin.anchiornis.0"][2], "#e8662a"), (dots["dot.tail.anchiornis.1"][2], "#e8662a"), (dots["dot.shin.microraptor.0"][2], "#8a8578"), (drawn("line.shin"), "#257de0"), (drawn("line.tail"), "#257de0"), (drawn("line.outline"), "#8fbdf0")):
        if tuple(colour) != tuple(paint(want)):
            raise SystemExit(f"bones microraptor view: something is not drawn in {want}")
    noticed = 0

    def expect(faults: list[str], what: str) -> None:
        nonlocal noticed
        if not any(what in one for one in faults):
            raise SystemExit(f"bones microraptor view: not noticed: {what}")
        noticed += 1

    charted(table, draft.fresh())
    bpy.context.view_layer.update()
    if misdrawn(table):
        raise SystemExit(f"bones microraptor view: {misdrawn(table)[0]}")
    for name, which, what in (("shin.anchiornis", 1, "dot.shin.anchiornis.0: not at its number"), ("shin.microraptor", 2, "line.shin: not along its numbers"), ("tail.anchiornis", 0, "line.tail: not along its numbers"), ("outline", 1, "line.outline: not along its numbers")):
        wrong = json.loads(json.dumps(table))
        wrong["fossils"][name][0][which] += 0.01
        expect(misdrawn(wrong), what)
    for name in ("dot.tail.anchiornis.1", "line.tail", "line.outline"):
        thing = bpy.data.objects[name]
        thing.color = (0.0, 1.0, 0.0, 1.0)
        expect(misdrawn(table), f"{name}: not in its colour")
        bpy.data.objects.remove(thing)
        expect(misdrawn(table), f"no {name}")
    held = draft.made() | {"size": SIZE, "hub": HUB}
    # A tail six from the trunk is joined to it, and is a piece by itself where gaps that wide are not closed.
    apart = held | {"tail1.points": held["tail1.points"] - [16.0, 0.0, 0.0]}
    for closed, pieces in ((GRID.closed, 1), (1.0, 2)):
        if join.loose(draft.joined(apart, replace(GRID, closed=closed, times=0))["faces"]) != pieces:
            raise SystemExit(f"bones microraptor view: not joined as it should be where a gap is closed from {closed} on either side")
    skin = draft.joined(held, GRID)
    held |= {f"skin.{name}": one for name, one in skin.items()}
    with tempfile.TemporaryDirectory() as folder:
        count = draft.saved(held, Path(folder) / "made.blend")
    expect(draft.held_up(held | {"size": 2.0 * SIZE}, (1,))[0], "going: not in its place")
    expect(draft.held_up(held | {"hub": HUB + 10.0}, (300,))[0], "whole: not in its place")
    # A millimetre is as long on the page as it is meant to be.
    if abs(np.linalg.norm(draft.page(held, 1)[:3, :3] @ UPRIGHT.T, axis=0) - SIZE).max() > 1e-9:
        raise SystemExit("bones microraptor view: the page is not at this animal's scale")
    return {"corners_held": count, "spoiled_noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    if args.join:
        with np.load(args.pieces, allow_pickle=False) as opened:
            skin = draft.joined({name: opened[name] for name in opened.files}, GRID)
        np.savez_compressed(args.skin, **skin)
        print(json.dumps({"corners": len(skin["points"]), "specks": int(skin["specks"]), "parted": [str(one) for one in skin["parted"]], "moved": skin["moved"].round(2).tolist(), "let": skin["let"].round(3).tolist()}))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    held = draft.read(args.pieces, args.skin, SIZE, HUB)
    draft.as_told(table, held)
    said: dict[str, Any] = {"corners_held": draft.saved(held, args.out / "microraptor.blend"), "pictures": []}
    if args.film:
        letters = view.group("Words")
        draft.captions(letters, SAYS, SAID, OWN, CREDIT)
        said["film"] = str(draft.filmed(args.out / "microraptor.mp4", (bpy.data.collections["Animal"], letters)))

    def published(name: str) -> tuple[Path, Path | None]:
        said["pictures"].append(str(views / f"{name}.png"))
        return views / f"{name}.png", args.publish / f"{name}.webp" if args.publish else None

    for name, draw, box, sheet in (("microraptor", first, FIRST, FIRST_SHEET), ("kinds", second, SECOND, SECOND_SHEET)):
        group = draft.fresh()
        draw(table, held, group)
        path, webp = published(name)
        view.only(group)
        view.draw(path, view.side_camera("Page", *box, *sheet), *sheet, webp)
    group = draft.fresh()
    edge = charted(table, group)
    bpy.context.view_layer.update()
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones microraptor view: {faults[0]}")
    path, webp = published("fossils")
    step.flat(group, edge, path, webp)
    print(json.dumps(said))


if __name__ == "__main__":
    main()
