"""Draw the scanned chicken walking in its own skin, with its own bones inside: a rig, two pictures and, with --film, the walk.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_chicken_view.py -- --publish docs/bones/v43 --film

It reads what `tools/bones_chicken.py` wrote, and nothing is worked out here.
The rig is staged, saved, opened again and held to the arrays by
`tools/bones_coat_view.py`, as the alligator's is.

The second picture tells where the walk is from: the leg as the tinamou has
it, as published for chickens and as it walks here; the right foot with its
toes grown together and with them apart; and how thick each joint stays.

`--self-test` stages a made-up limb and a made-up chart, spoils them and looks
whether it is noticed, with no scan. The film needs ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat_view as coat
import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_coat_view import BLEND, DUAL, GRID, STRUNG, UPRIGHT
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_step_view import stroke
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v43" / "chicken.json"
OUT = ROOT / "build" / "bones" / "v43"
WALK = OUT / "chicken.npz"
SKIN = paint("#c9a58a")
PAGE = coat.Page(
    "Chicken", {"near": (coat.seen_from(38.0, 14.0), 1.36, (-0.95, 6.15), False), "through": (coat.seen_from(0.0, 0.0), 0.84, (-3.75, 1.75), True)}, (-6.0, 5.2, -0.6, 12.35), -5.75, SKIN, (*SKIN[:3], 0.28), 110.0, 5.45, -1.55
)
DRAWN = 0
FILM, SHEETS = (1080, 1248), (1440, 1664)
# The film: so many frames to the second, how often the stride is gone round slowly, and first how often as fast as it is walked, by every so many moments.
RATE, SLOWLY, QUICKLY, EVERY = 24, 3, 6, 6
CREDIT = "Skin and bones: Macaulay and others 2023 · Stride: a tinamou's, Bishop and others 2021 · Leg angles: Grossi and others 2014 · all CC BY 4.0"
OWN = "Made up from another bird's stride and four chickens' angles, not a recording of this one · the colour is chosen · not reviewed by a specialist"
# What was found of living birds and never fitted: how it is called, where it is in the table, its unit, and what it is divided by.
ROWS = (
    ("Sways from side to side", "sway", "sway", "mm", 1.0),
    ("Bobs up and down", "bob", "bob", "mm", 1.0),
    ("One stride", "millimetres", "stride", "mm", 1.0),
    ("Speed", "speed", "speed", "m/s", 1000.0),
    ("A foot is down for", "stands", "stands", "%", 1.0),
    ("A stride takes", "seconds", "seconds", "s", 1.0),
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--walk", type=Path, default=WALK, help="the skin, its shares and its bones, as tools/bones_chicken.py wrote them")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage a made-up limb and a made-up chart, and spoil them, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse a walk that is not the one the table drawn beside it was written with."""
    if len(held["points"]) != table["skin"]["corners"] or len(held["faces"]) != table["skin"]["faces"] or abs(float(held["stride"]) - table["stride"]["millimetres"]) > 0.1:
        raise SystemExit("bones chicken view: the walk is not the one the table was written with")


# The page.


def figures(table: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """The rows of what was not fitted: what it is, here, and among jungle fowl as the middle and the spread."""
    out = []
    for said, mine, theirs, unit, by in ROWS:
        digits = 2 if by > 1.0 or unit == "s" else 1 if table["stride"][mine] < 10.0 else 0
        middle, spread = (value / by for value in table["stride"]["published"]["jungle_fowl"][theirs])
        out.append((said, f"{table['stride'][mine] / by:.{digits}f} {unit}", f"{middle:.{digits}f} ± {spread:.{digits}f} {unit}"))
    return out


def lettered(table: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    best, left = table["skin"]["ways"][STRUNG], PAGE.left
    view.words("A chicken walks in its own scanned skin", left, 11.75, 0.47, into)
    view.words("The skin and the bones are from one scan. The steps are another bird's, brought to the leg angles published for chickens.", left, 11.4, 0.19, into, SOFT)
    view.words("The same moment, skin made clear", left, 5.1, 0.24, into)
    low = PAGE.views["through"][2][1]
    view.bar("Ground", left, -1.55, low - 0.02, low, 30.0, SOFT, into)
    view.words("Not fitted, beside living jungle fowl", -0.95, 5.1, 0.24, into)
    view.words("here", 2.75, 4.68, 0.19, into, SOFT, "RIGHT")
    view.words("ten jungle fowl", 4.95, 4.68, 0.19, into, SOFT, "RIGHT")
    for n, (said, mine, theirs) in enumerate(figures(table)):
        z = 4.28 - 0.42 * n
        view.words(said, -0.95, z, 0.205, into)
        view.words(mine, 2.75, z, 0.205, into, INK, "RIGHT")
        view.words(theirs, 4.95, z, 0.205, into, SOFT, "RIGHT")
    view.words(f"The skin keeps {100 * best['room'][0]:.0f}% of its volume and every joint of the leg at least {100 * min(low for low, _ in best['girth'].values()):.0f}% of its thickness.", left, 1.1, 0.205, into)
    view.words("Supposed: the left leg mirrors the right; the back, the neck, the wings and the tail stay as they lay in the scanner; no muscle swells.", left, 0.72, 0.19, into)
    view.words(CREDIT, left, 0.1, 0.14, into, SOFT)
    view.words(OWN, left, -0.15, 0.14, into, SOFT)


def filmed(held: Mapping[str, Any], path: Path, shown: tuple[Any, ...]) -> Path:
    """The stride as fast as it is walked, over and over, and then slowly."""
    scene, moments = bpy.context.scene, held["moves"].shape[1]
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    ground = view.group("Marks")
    width, high = FILM
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *PAGE.box, width, high)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = width, high
    slower = moments / RATE / float(held["seconds"])
    said = {"quick": "about as fast as it walks", "slow": f"about {slower:.0f} times slower"}
    for pace, every in (("quick", EVERY), ("slow", 1)):
        for k in range(0, moments, every):
            scene.frame_set(k + 1)
            for thing in list(ground.objects):
                bpy.data.objects.remove(thing, do_unlink=True)
            coat.marks(held, k, ground, PAGE)
            view.words(said[pace], PAGE.box[1] - 0.25, 10.95, 0.24, ground, SOFT, "RIGHT")
            view.only(*shown, ground)
            scene.render.filepath = str(folder / f"{pace}-{k // every + 1:04d}.png")
            bpy.ops.render.render(write_still=True)
    parts = [part for pace, times in (("quick", QUICKLY), ("slow", SLOWLY)) for part in ("-stream_loop", str(times - 1), "-framerate", str(RATE), "-start_number", "1", "-i", str(folder / f"{pace}-%04d.png"))]
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", *parts, "-filter_complex", "[0][1]concat=n=2:v=1", "-r", str(RATE), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )
    return path


# The second picture. The legs hang from the hip at so many hundredths of a unit to the millimetre, and the bars are as in the alligator's.
LEGS = {"tinamou": (paint("#8fa0c8"), 0.05, "as the tinamou has them"), "published": (SKIN, 0.17, "as published for chickens"), "walked": (INK, 0.05, "as they walk here")}
HANGS, SIZE = ((0.35, 10.9), (3.15, 10.9)), 0.0145
FEET = {"touching": (6.6, 10.05), "apart": (6.6, 7.58)}
CLOSE = 0.019
WAYS = {BLEND: (paint("#257de0"), "mixed the plain way"), DUAL: (paint("#8a8578"), "mixed as dual quaternions"), STRUNG: (paint("#e8662a"), "the plain way, with helpers")}
JOINTS = ("hip", "knee", "ankle", "toes")
WIDE, LEAST, MOST = 7.4, 0.75, 1.05
ROW, THICK, BASE = 0.82, 0.16, 1.0


def across(value: float) -> float:
    return WIDE * (value - LEAST) / (MOST - LEAST)


def bars(table: Mapping[str, Any]) -> dict[str, tuple[float, float, float, Any]]:
    """Every bar of the chart: where it begins and ends, how high it is, and its colour."""
    out = {}
    for n, joint in enumerate(JOINTS):
        for m, (way, (colour, _)) in enumerate(WAYS.items()):
            low, high = table["skin"]["ways"][way]["girth"][joint]
            # A joint that never changes still has a bar to be seen.
            out[f"bar.{way}.{joint}"] = (across(low) - 0.02, across(high) + 0.02, BASE + ROW * (len(JOINTS) - n - 0.5) + 0.21 * (1 - m), colour)
    return out


def hanging(held: Mapping[str, Any]) -> dict[str, tuple[tuple[float, float], tuple[float, float], float, Any]]:
    """Every bone of the drawn legs: where it begins and ends, how thick it is, and its colour."""
    out = {}
    for n, (x, z) in enumerate(HANGS):
        for kind, (colour, thick, _) in LEGS.items():
            at = [(x + SIZE * float(one[0]), z + SIZE * float(one[1])) for one in held[f"leg.{kind}"][:, n]]
            out |= {f"leg.{kind}.{n}.{bone}": (at[bone], at[bone + 1], thick, colour) for bone in range(len(at) - 1)}
    return out


def charted(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, down, up = -1.2, table["angles"], 11.55
    view.words("Another bird's stride, brought to a chicken's leg", left, 12.95, 0.38, into)
    view.words("The right leg's three bones from the side, hung from the hip. Between these two moments and to the sides, the leg goes as the tinamou's does.", left, 12.6, 0.165, into, QUIET)
    for (x, _), said in zip(HANGS, ("The foot comes down", "The foot leaves the ground"), strict=True):
        view.words(said, x - 0.75, up, 0.2, into)
    for name, (start, end, thick, colour) in hanging(held).items():
        stroke(name, start, end, thick, {"tinamou": 6.0, "published": 4.0, "walked": 2.0}[name.split(".")[1]], colour, into)
    for n, (colour, _, said) in enumerate(LEGS.values()):
        z = 7.3 - 0.27 * n
        view.bar("Key", left, left + 0.45, z + 0.03, z + 0.09, 2.0, colour, into)
        view.words(said, left + 0.6, z, 0.17, into)
    ankle = [down[kind]["down"]["ankle"] for kind in ("carried", "walked")]
    view.words(f"The ankle as the foot comes down: {ankle[0]:.0f}° for the tinamou, {ankle[1]:.0f}° here.", left, 6.38, 0.165, into, QUIET)
    for kind, (x, z) in FEET.items():
        placed(f"foot.{kind}", held, kind, (x, z), into)
    view.words("The right foot, midway", FEET["touching"][0] - 1.35, up, 0.2, into)
    for kind, said in (("touching", "toes grown together"), ("apart", "toes kept apart")):
        view.words(f"{said}: stretched {table['drawn_out'][kind]:.3g}×", FEET[kind][0] - 1.35, FEET[kind][1] - 0.95, 0.165, into)
    top = BASE + ROW * len(JOINTS)
    view.words("How thick each joint stays through a stride, beside the scan", left, top + 1.0, 0.24, into)
    for n, (colour, said) in enumerate(WAYS.values()):
        x = left + 3.0 * n
        view.bar("Key", x, x + 0.45, top + 0.66, top + 0.72, 2.0, colour, into)
        view.words(f"{said}", x + 0.6, top + 0.63, 0.165, into)
    for value in (0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05):
        view.bar("Rule", across(value) - 0.008, across(value) + 0.008, BASE, top + 0.1, 6.0, INK if value == 1.0 else GRID, into)
        view.words(f"{100 * value:.0f}%", across(value), BASE - 0.27, 0.17, into, QUIET, "CENTER")
    for n, joint in enumerate(JOINTS):
        view.words(joint, -0.15, BASE + ROW * (len(JOINTS) - n - 0.5) - 0.06, 0.2, into, INK, "RIGHT")
    for name, (x0, x1, z, colour) in bars(table).items():
        view.bar(name, x0, x1, z - 0.5 * THICK, z + 0.5 * THICK, 2.0, colour, into)
    view.words("Each bar runs from the thinnest to the thickest of twelve moments: how far the skin that both bones hold is from its own middle.", left, 0.38, 0.155, into, QUIET)
    view.words("Leg angles of living chickens: Grossi and others 2014, doi:10.1371/journal.pone.0088458 · Tinamou: Bishop and others 2021 · Skin and bones: Macaulay and others 2023", left, 0.08, 0.115, into, QUIET)
    view.words("No measurement of how a living chicken's skin folds was found or used · not reviewed by a specialist", left, -0.1, 0.115, into, QUIET)
    return (left - 0.2, 8.7, -0.35, 13.45)


def placed(name: str, held: Mapping[str, Any], kind: str, at: tuple[float, float], into: Any) -> None:
    """The right foot, larger, seen from ahead of its own side and from above."""
    turn = coat.seen_from(35.0, 32.0) @ UPRIGHT
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(((held[f"foot.{kind}.points"] - held["foot.at"]) @ turn.T * CLOSE + [at[0], 10.0, at[1]]).tolist(), [], held[f"foot.{kind}.faces"].tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    thing = bpy.data.objects.new(name, mesh)
    thing.color = SKIN
    into.objects.link(thing)


def misdrawn(table: Mapping[str, Any], held: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table and its arrays."""
    faults = []
    wanted = {name: (min(x0, x1), z - 0.5 * THICK, max(x0, x1), z + 0.5 * THICK, colour) for name, (x0, x1, z, colour) in bars(table).items()}
    for name, (start, end, thick, colour) in hanging(held).items():
        long = math.dist(start, end)
        aside = [0.5 * thick * abs(end[way] - start[way]) / long for way in (1, 0)]
        wanted[name] = (min(start[0], end[0]) - aside[0], min(start[1], end[1]) - aside[1], max(start[0], end[0]) + aside[0], max(start[1], end[1]) + aside[1], colour)
    for name, (x0, z0, x1, z1, colour) in wanted.items():
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        at = np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]
        if np.abs(at.min(axis=0) - [x0, z0]).max() > 1e-3 or np.abs(at.max(axis=0) - [x1, z1]).max() > 1e-3:
            faults.append(f"{name}: not at its place")
        if max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        if name.startswith("bar.") and not 0.0 <= x0 <= x1 <= WIDE:
            faults.append(f"{name}: off the chart")
    for kind in FEET:
        thing = bpy.data.objects.get(f"foot.{kind}")
        if thing is None or len(thing.data.vertices) != len(held[f"foot.{kind}.points"]):
            faults.append(f"foot.{kind}: not there, or another")
    return faults


def fresh(table: Mapping[str, Any], held: Mapping[str, Any]) -> tuple[Any, tuple[float, float, float, float]]:
    """The chart by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Chart")
    box = charted(table, held, group)
    bpy.context.view_layer.update()
    return group, box


# The self-test.


def made() -> tuple[dict[str, Any], dict[str, Any]]:
    """A made-up limb, as the alligator's page tests itself with, and a made-up table."""
    leg = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[50.0, -40.0, 3.0], [40.0, -50.0, 0.0]], [[40.0, -150.0, 0.0], [-60.0, -90.0, 0.0]], [[100.0, -200.0, 0.0], [-80.0, -170.0, 0.0]]])
    flat = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [30.0, 5.0, 10.0], [0.0, 5.0, 10.0], [40.0, 0.0, 5.0]])
    held = coat.made() | {"seconds": np.array(0.5), "foot.at": np.zeros(3), "leg.tinamou": leg + [5.0, 0.0, 0.0] * (leg != 0.0).any(axis=2)[..., None], "leg.published": leg, "leg.walked": leg * 1.02}
    held |= {"foot.apart.points": flat[:4], "foot.apart.faces": np.array([[0, 1, 2, 3]]), "foot.touching.points": flat, "foot.touching.faces": np.array([[0, 1, 2, 3], [1, 4, 2, 2]])[:1]}
    among = {"seconds": [0.7, 0.1], "stride": [400.0, 30.0], "stands": [56.0, 2.0], "sway": [27.0, 6.0], "bob": [6.4, 1.4], "speed": [560.0, 110.0]}
    table = {
        "skin": {"corners": 40, "faces": 36, "ways": {way: {"room": [0.98, 1.0], "girth": {joint: [0.85 + 0.02 * n, 0.95 + 0.02 * m] for n, joint in enumerate(JOINTS)}} for m, way in enumerate(WAYS)}},
        "stride": {"millimetres": 60.0, "seconds": 0.5, "speed": 576.0, "stands": 52.26, "sway": 27.3, "bob": 5.59, "published": {"jungle_fowl": among}},
        "angles": {kind: {"down": {"ankle": 150.0}} for kind in ("carried", "walked")}, "drawn_out": {"apart": 12.5, "touching": 60.5},
    }  # fmt: skip
    return held, table


def tested() -> dict[str, int]:
    """The made-up limb on this page, and a made-up chart, whole and spoiled."""

    def thing(name: str) -> Any:
        return bpy.data.objects[name]

    def shifted(name: str, way: int, by: float) -> None:
        thing(name).location[way] += by

    held, table = made()
    as_told(table, held)
    for wrong in ({"skin": table["skin"] | {"corners": 41}}, {"skin": table["skin"] | {"faces": 35}}, {"stride": table["stride"] | {"millimetres": 61.0}}):
        try:
            as_told(table | wrong, held)
        except SystemExit:
            continue
        raise SystemExit("bones chicken view self-test: a walk that is not as told, and it was not noticed")
    if figures(table)[:4] != [("Sways from side to side", "27 mm", "27 ± 6 mm"), ("Bobs up and down", "5.6 mm", "6.4 ± 1.4 mm"), ("One stride", "60 mm", "400 ± 30 mm"), ("Speed", "0.58 m/s", "0.56 ± 0.11 m/s")]:
        raise SystemExit(f"bones chicken view self-test: the figures read {figures(table)}")
    # At three moments the skin's forty corners twice, and the bones' nine where they are drawn.
    places = 3 * (2 * 40 + 9)
    spoils: dict[str, Callable[[], None]] = {
        "a clear skin made solid": lambda: setattr(thing("through.skin"), "color", SKIN),
        "a skin in the alligator's colour": lambda: setattr(thing("near.skin"), "color", coat.SKIN),
        "a view moved": lambda: shifted("near.place", 0, 0.05),
        "a corner of the skin moved": lambda: setattr(thing("near.skin").data.vertices[7].co, "x", 99.0),
        "a skin gone": lambda: bpy.data.objects.remove(thing("near.skin"), do_unlink=True),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "walk.blend"
        if coat.saved(held, path, 1, PAGE) != places:
            raise SystemExit("bones chicken view self-test: not every corner was looked at")
        for said, spoil in spoils.items():
            bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
            # The place is keyed at every moment, so its keys are let go before it is moved.
            for one in bpy.data.objects:
                if one.name.endswith(".place"):
                    one.animation_data_clear()
            spoil()
            bpy.context.view_layer.update()
            if not coat.held_up(held | {"moves": held["moves"][:, :1]}, 1, PAGE)[0]:
                raise SystemExit(f"bones chicken view self-test: {said}, and it was not noticed")
    fresh(table, held)
    if misdrawn(table, held):
        raise SystemExit(f"bones chicken view self-test: the chart is not as its table: {misdrawn(table, held)[0]}")
    # The hip's plain bar runs from a third of the chart to two thirds, and the first bone of the published leg ends 50 mm ahead and 40 down.
    corners = np.array([tuple(thing("bar.blend.hip").matrix_world @ one.co) for one in thing("bar.blend.hip").data.vertices])
    if math.dist((corners[:, 0].min(), corners[:, 0].max(), corners[:, 2].min()), (7.4 / 3.0 - 0.02, 7.4 / 1.5 + 0.02, 1.0 + 0.82 * 3.5 + 0.21 - 0.08)) > 1e-3:
        raise SystemExit(f"bones chicken view self-test: a bar is at {corners.min(axis=0)} to {corners.max(axis=0)} on the chart")
    ends = np.array([tuple(thing("leg.published.0.0").matrix_world @ one.co) for one in thing("leg.published.0.0").data.vertices])[:, [0, 2]]
    if min(math.dist(0.5 * (one + two), (0.35 + 0.0145 * 50.0, 10.9 - 0.0145 * 40.0)) for one in ends for two in ends) > 1e-3:
        raise SystemExit("bones chicken view self-test: a bone of a drawn leg does not end at its joint")
    chart: dict[str, Callable[[], None]] = {
        "a bar moved": lambda: shifted("bar.dual.hip", 0, 0.05),
        "a bar raised": lambda: shifted("bar.dual.hip", 2, 0.05),
        "a bar in another colour": lambda: setattr(thing("bar.strung.knee"), "color", INK),
        "a bar gone": lambda: bpy.data.objects.remove(thing("bar.blend.toes"), do_unlink=True),
        "a bone moved": lambda: shifted("leg.walked.1.2", 0, 0.05),
        "a bone gone": lambda: bpy.data.objects.remove(thing("leg.tinamou.0.1"), do_unlink=True),
        "a bone in another colour": lambda: setattr(thing("leg.published.1.0"), "color", INK),
        "a foot gone": lambda: bpy.data.objects.remove(thing("foot.apart"), do_unlink=True),
        "one foot for the other": lambda: setattr(thing("foot.apart"), "data", thing("foot.touching").data),
    }
    for said, spoil in chart.items():
        fresh(table, held)
        spoil()
        bpy.context.view_layer.update()
        if len(misdrawn(table, held)) != 1:
            raise SystemExit(f"bones chicken view self-test: {said} on the chart, and it was not noticed: {misdrawn(table, held)}")
    thin = json.loads(json.dumps(table))
    thin["skin"]["ways"][BLEND]["girth"]["ankle"][0] = 0.7
    fresh(thin, held)
    if misdrawn(thin, held) != ["bar.blend.ankle: off the chart"]:
        raise SystemExit("bones chicken view self-test: a bar off the chart, and it was not noticed")
    return {"corners_held": places, "spoiled_scenes_noticed": len(spoils), "spoiled_charts_noticed": len(chart) + 1}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.walk, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    as_told(table, held)
    said: dict[str, Any] = {"corners_held": coat.saved(held, args.out / "walk.blend", 8, PAGE), "pictures": []}
    animal, letters, ground = bpy.data.collections["Animal"], view.group("Words"), view.group("Print")
    lettered(table, letters)
    bpy.context.scene.frame_set(DRAWN + 1)
    coat.marks(held, DRAWN, ground, PAGE)
    view.only(animal, letters, ground)
    view.draw(views / "walk.png", view.side_camera("First", *PAGE.box, *SHEETS), *SHEETS, args.publish / "walk.webp" if args.publish else None)
    said["pictures"].append(str(views / "walk.png"))
    if args.film:
        said["film"] = str(filmed(held, args.out / "chicken-walks.mp4", (animal, letters)))
    group, box = fresh(table, held)
    faults = misdrawn(table, held)
    if faults:
        raise SystemExit(f"bones chicken view: {faults[0]}")
    step.flat(group, box, views / "leg.png", args.publish / "leg.webp" if args.publish else None)
    said["pictures"].append(str(views / "leg.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
