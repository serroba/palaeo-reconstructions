"""Draw the alligator's walk with its tail held level, as Bones V45 left it, and let down to the ground: a scene of each, two pictures and, with --film, the two walks one over the other.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_droop_view.py -- --publish docs/bones/v46 --film

It reads what `tools/bones_droop.py` and `tools/bones_wave.py` wrote, and
nothing is worked out here. Every scene is saved, opened again, and its corners
held against the arrays.

The first picture is the animal from the side with its tail level, let down,
and let down with the bones showing, and from above with the track the tail
leaves. The second is the photographed tail against this one, and where each
tail touches the ground.

`--self-test` stages a made-up walk, spoils the chart and looks whether it is
noticed, with no scan. The first picture and the film need ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat_view as coat
import bones_recorded_view as step
import bones_tailor_view as cut
import bones_view as view
import bones_wave_view as above
import bpy
import numpy as np
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v46" / "droop.json"
OUT = ROOT / "build" / "bones" / "v46"
WALK = OUT / "coat.npz"
BEFORE = ROOT / "build" / "bones" / "v45" / "coat.npz"
BLUE, ORANGE, GREY, FAINT = paint("#257de0"), paint("#e8662a"), paint("#8a8578"), paint("#a9a59b")
LEFT, RIGHT, SIDES = above.LEFT, above.RIGHT, above.SIDES
# How much larger than a hundredth of life it is drawn from the side and from above, and where on the page its hip is in each.
LARGER, HIP = 1.0, 0.42
SMALLER, FURTHER = 0.72, 1.95
SIDE, ROUND, ABOVE = coat.seen_from(0.0, 0.0), coat.seen_from(38.0, 24.0), above.ABOVE
# The strips the film is made of, one over the other, and how many dots high each is.
FILM = above.FILM
STRIPS = {"before": 400, "now": 950}
# How high on the page the ground is, or the line the animal goes along, each time it is there. The one with its bones showing is over the film's edge and is in the first picture alone.
GROUND = {"before": {"side": 0.55}, "now": {"side": 7.25, "near": 4.75, "above": 1.75, "through": 12.5}}
# The first picture's rows from the top: which walk, which time it is on the page, at which moment, how far below and above its ground the row goes, and what is said of it.
ROWS = (
    ("before", "side", 12, -0.3, 2.55, "Before: the tail held level", "Bones V45. It is 7 to 11 cm off the ground all the way"),
    ("now", "side", 12, -0.3, 2.55, "Now: let down", "Set by the outline of one living alligator's tail in a photograph"),
    ("now", "through", 12, -0.3, 2.55, "The bones in it", "Twelve stiff lengths, none bent more than {bend:.0f}° from the one ahead of it"),
    ("now", "above", 36, -1.35, 1.7, "From above", "The line is the track of the first place that lies on the ground. It winds {mark:.0f} mm each way"),
)
SHEET, HEAD_HIGH, FOOT_HIGH = 1440, 1.35, 0.75
CREDIT = "Skin and bones: Macaulay and others 2023, CC BY 4.0 · Steps: Iijima and others 2021 and 2025, figshare, CC BY 4.0 · Tail: photograph by R. Cammauf, NPS"
OWN = "Worked out from one photograph, not a recording of this animal · colours chosen · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--walk", type=Path, default=WALK, help="the walk with its tail down, as tools/bones_droop.py wrote it")
    parser.add_argument("--before", type=Path, default=BEFORE, help="the one with its tail level, as tools/bones_wave.py wrote it")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage a made-up walk and spoil a made-up chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The walk.


def page_of(which: str) -> coat.Page:
    """How one of the two walks is put on the page."""
    ways = {"side": (SIDE, LARGER, HIP, False), "near": (ROUND, 1.0, 0.6, False), "above": (ABOVE, SMALLER, FURTHER, False), "through": (SIDE, LARGER, HIP, True)}
    views = {name: (turn, larger, (x, GROUND[which][name]), clear) for name, (turn, larger, x, clear) in ways.items() if name in GROUND[which]}
    return coat.Page("Alligator", views, (*SIDES, 0.0, (SIDES[1] - SIDES[0]) * STRIPS[which] / FILM), LEFT, coat.SKIN, coat.CLEAR, 105.0)


def grounded(held: Mapping[str, Any], k: int, into: Any, page: coat.Page) -> None:
    """The ground under each of them, with marks that stay on it: a line with ticks from the side, and strips from nearer above."""
    for name, (_, _, (_, low), _) in page.views.items():
        alone = coat.Page(page.name, {name: page.views[name]}, page.box, page.left, page.skin, page.clear, page.strips)
        if name == "near":
            coat.marks(held, k, into, alone)
        elif name != "above":
            view.bar("Ground", LEFT, RIGHT, low - 0.03, low, 29.0, SOFT, into)
            # `coat.marks` puts ticks under a clear one alone.
            coat.marks(held, k, into, coat.Page(page.name, {name: (*page.views[name][:3], True)}, page.box, page.left, page.skin, page.clear))


def tracked(held: Mapping[str, Any], k: int, page: coat.Page) -> Any:
    """The track of the first place of the tail that lies on the ground, from where the page begins to where that place is now: the two ends of each piece."""
    many, stride, place = held["moves"].shape[1], float(held["stride"]), coat.holder(held, "above", k, page)
    path = held["mark"][:, int(held["held"])]
    ahead = np.concatenate([path + [stride * n, 0.0] for n in range(-4, 1)])[: 4 * many + k + 1]
    at = (np.column_stack([ahead[:, 0], -ahead[:, 1], np.zeros(len(ahead))]) @ place[:3, :3].T + place[:3, 3])[:, [0, 2]]
    at = at[at[:, 0] >= LEFT]
    return np.stack([at[:-1], at[1:]], axis=1)


def track(held: Mapping[str, Any], k: int, into: Any, page: coat.Page) -> None:
    if "above" in page.views:
        line = page.views["above"][2][1]
        view.bar("Way", LEFT, RIGHT, line - 0.008, line + 0.008, 29.0, coat.GRID, into)
        cut.drawn("Track", tracked(held, k, page), 0.05, 28.0, ORANGE, into)


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse a walk that is not the one the table was written with."""
    told, names = table["above"], [str(one) for one in held["names"]]
    if int(held["held"]) != told["held"] or np.abs(0.5 * np.ptp(held["mark"][:, :, 1], axis=0) - told["sway"]).max() > 0.01:
        raise SystemExit("bones droop view: the tail does not sway as the table says")
    last = max(n for n, name in enumerate(names) if name.startswith("tail."))
    tip = held["moves"][last][:, :3, :3] @ held["tails"][last] + held["moves"][last][:, :3, 3]
    # The sums take the tail for a line, and its last bone ends a little to one side.
    if np.abs(tip[:, [0, 2]] - held["mark"][:, -1]).max() > 2.0:
        raise SystemExit("bones droop view: the tail's bones are not where its track is")
    photo = table["source"]["photo"]
    if len(held["photo.along"]) != len(photo["under"]) or np.abs(held["photo.along"] * (photo["hip"] - photo["tip"]) - (photo["hip"] - np.array(photo["under"])[:, 0])).max() > 1e-6:
        raise SystemExit("bones droop view: the photographed tail is not the table's")


# The pictures and the film.


def footed(into: Any, low: float) -> None:
    view.words(CREDIT, LEFT, low + 0.32, 0.135, into, SOFT)
    view.words(OWN, LEFT, low + 0.08, 0.135, into, SOFT)


def rows_of(which: str, table: Mapping[str, Any], held: Mapping[str, Any], folder: Path) -> dict[int, Path]:
    """The rows of the first picture that show the walk that is open, by their number."""
    page, out = page_of(which), {}
    for n, (whose, name, k, low, high, said, more) in enumerate(ROWS):
        if whose != which:
            continue
        bpy.context.scene.frame_set(k + 1)
        ground, words, line = view.group("Row ground"), view.group("Row words"), GROUND[which][name]
        grounded(held, k, ground, page)
        track(held, k, ground, page)
        view.words(said, LEFT, line + high - 0.3, 0.29, words)
        view.words(more.format(bend=max(abs(one) for one in table["used"]["bends"]), mark=table["above"]["mark"][0]), LEFT, line + high - 0.58, 0.18, words, SOFT)
        out[n] = folder / f"row-{n}.png"
        above.strip(out[n], (bpy.data.collections["Animal"], ground, words), (*SIDES, line + low, line + high), SHEET)
        for one in (ground, words):
            for thing in list(one.objects):
                bpy.data.objects.remove(thing, do_unlink=True)
            bpy.data.collections.remove(one)
    return out


def titled(table: Mapping[str, Any], folder: Path) -> tuple[Path, Path]:
    """The strip over the rows of the first picture and the one under them."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    over, under = view.group("Over"), view.group("Under")
    view.words("The alligator lets its tail down", LEFT, 0.72, 0.5, over)
    view.words(f"The tail is hung from the hips and comes to rest on the ground, {100 * table['used']['touch']:.0f}% of the way from the hip to its tip. Only the tail has changed.", LEFT, 0.32, 0.2, over, SOFT)
    footed(under, 0.0)
    out = folder / "over.png", folder / "under.png"
    above.strip(out[0], (over,), (*SIDES, 0.0, HEAD_HIGH), SHEET)
    above.strip(out[1], (under,), (*SIDES, -0.05, FOOT_HIGH - 0.05), SHEET)
    return out


def lettered(which: str, table: Mapping[str, Any], into: Any) -> None:
    """The words on one of the film's two strips."""
    if which == "before":
        view.words("The same walk, with the tail held up and let down", LEFT, 3.65, 0.44, into)
        view.words("Before: the tail is as level as a plank", LEFT, 2.95, 0.27, into)
        return
    view.words(f"Now: it sags, and lies on the ground from {100 * table['used']['touch']:.0f}% of the way to its tip", LEFT, 9.55, 0.27, into)
    view.words(f"From above: the tail's track winds {table['above']['mark'][0]:.0f} mm each way", LEFT, 3.1, 0.22, into)
    footed(into, 0.02)


def walking(which: str, table: Mapping[str, Any], held: Mapping[str, Any], folder: Path) -> None:
    """Every moment of one of the film's two strips, from the scene that is open."""
    page = page_of(which)
    folder.mkdir(parents=True, exist_ok=True)
    words, ground = view.group("Words"), view.group("Marks")
    lettered(which, table, words)
    scene = bpy.context.scene
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *page.box, FILM, STRIPS[which])
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = FILM, STRIPS[which]
    view.only(bpy.data.collections["Animal"], words, ground)
    for k in range(held["moves"].shape[1]):
        scene.frame_set(k + 1)
        for thing in list(ground.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        grounded(held, k, ground, page)
        track(held, k, ground, page)
        scene.render.filepath = str(folder / f"{k + 1:04d}.png")
        bpy.ops.render.render(write_still=True)


# The second picture. Over it, the underside of the photographed tail and of this one, as wide as they are high; under it, where each tail first touches the ground.
WIDE, LOW = 9.0, 4.45
ROW, DOT = 0.42, 0.055


def along(share: Any) -> Any:
    """The hip is at the right, as the animal goes that way."""
    return WIDE * (1.0 - np.asarray(share, dtype=float))


def up(high: Any) -> Any:
    return LOW + WIDE * np.asarray(high, dtype=float)


def curves(held: Mapping[str, Any]) -> dict[str, tuple[Any, float, Any]]:
    """Every line of the chart: the two ends of each of its pieces, how thick it is and its colour."""
    out = {}
    for name, colour in (("level", GREY), ("rest", ORANGE)):
        under = held[f"{name}.under"]
        under = under[np.argsort(-under[:, 0], kind="stable")]
        at = np.column_stack([along((float(held["hip"]) - under[:, 0]) / float(held["far"])), up(under[:, 1] / float(held["far"]))])
        out[name] = np.stack([at[:-1], at[1:]], axis=1), 0.05, colour
    return out


def rows(table: Mapping[str, Any]) -> dict[str, tuple[float, str, str, Any]]:
    """Where each tail first touches the ground: as a share of the way, what is said of it, what it bears, and its colour."""
    seen, other, used = table["used"]["seen"], table["stiffness"], table["used"]
    return {
        "first": (float(np.mean(seen["first"])), "Alligator, road (set by this)", "", BLUE), "alligator": (seen["alligator"], "Alligator, grass", "", BLUE), "crocodile": (seen["crocodile"], "Crocodile, sand", "", BLUE),
        "half": (other["half"]["touch"], "This one, half as stiff", f"{100 * other['half']['load']:.1f}%", FAINT), "used": (used["touch"], "This one", f"{100 * used['load']:.1f}%", ORANGE), "twice": (other["twice"]["touch"], "This one, twice as stiff", f"{100 * other['twice']['load']:.1f}%", FAINT),
    }  # fmt: skip


def marks(table: Mapping[str, Any], held: Mapping[str, Any]) -> dict[str, tuple[float, float, Any]]:
    """Every dot of the chart: how far across and how high its middle is, and its colour."""
    out = {f"photo.{n}": (float(along(a)), float(up(z)), BLUE) for n, (a, z) in enumerate(zip(held["photo.along"], held["photo.high"], strict=True))}
    every = rows(table)
    return out | {f"touch.{name}": (float(along(touch)), ROW * (len(every) - 1 - n), colour) for n, (name, (touch, _, _, colour)) in enumerate(every.items())}


def charted(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, top = -3.1, LOW + 0.235 * WIDE
    used = table["used"]
    view.words("The tail let down follows a living alligator's", left, top + 1.2, 0.36, into)
    view.words("The underside of the tail from the side, drawn so that the way from the hip to the tip is the same", left, top + 0.87, 0.175, into, QUIET)
    for x, colour, said in ((0.0, BLUE, "Photographed, walking"), (3.3, ORANGE, "This one, let down"), (6.3, GREY, "Held level, Bones V45")):
        view.bar("Key", left + x, left + x + 0.32, top + 0.47, top + 0.53, 2.0, colour, into)
        view.words(said, left + x + 0.42, top + 0.44, 0.165, into)
    view.bar("Ground", 0.0, WIDE, LOW - 0.03, LOW, 6.0, SOFT, into)
    view.words("the ground", -0.15, LOW - 0.055, 0.155, into, QUIET, "RIGHT")
    for name, (ends, thick, colour) in curves(held).items():
        cut.drawn(name, ends, thick, 3.0, colour, into)
    view.words(f"{used['off']:.1f}% of the way off, where held level it was {table['level']['off']:.0f}%", left, LOW - 0.5, 0.165, into)
    # The other half.
    every = rows(table)
    over = ROW * (len(every) - 1)
    view.words("Where each tail first touches the ground", left, over + 0.98, 0.3, into)
    view.words(f"The weight is worked out. Others quote {100 * used['published load']:.0f}% from an older study of walking alligators, which could not be read here", left, over + 0.63, 0.175, into, QUIET)
    view.words("of the animal's weight is on it", WIDE + 1.3, over + 0.28, 0.155, into, QUIET, "RIGHT")
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = float(along(share))
        view.bar("Rule", x - 0.006, x + 0.006, -0.18, over + 0.2, 6.0, coat.GRID, into)
        view.words({0.0: "hip", 1.0: "tip"}.get(share, f"{100 * share:.0f}%"), x, -0.42, 0.155, into, QUIET, "CENTER")
    for n, (_, said, bears, _) in enumerate(every.values()):
        z = ROW * (len(every) - 1 - n)
        view.words(said, -0.2, z - 0.055, 0.17, into, INK, "RIGHT")
        view.words(bears, WIDE + 1.3, z - 0.055, 0.17, into, INK, "RIGHT")
    for name, (x, z, colour) in marks(table, held).items():
        view.ball(name, (x, 0.0, z), DOT if name.startswith("photo.") else 1.5 * DOT, colour, into)
    view.words("Photographs: R. Cammauf, NPS, and US National Archives 7717858, public domain; Wildmishra, CC BY 3.0 · measured by eye · not reviewed by a specialist", left, -0.8, 0.125, into, QUIET)
    return (left - 0.2, WIDE + 1.5, -1.05, top + 1.7)


def misdrawn(table: Mapping[str, Any], held: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table and its tail."""
    faults = []

    def flat(name: str, colour: Any) -> Any:
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            return None
        if max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        return np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]

    for name, (x, z, colour) in marks(table, held).items():
        at = flat(name, colour)
        if at is not None and np.abs((at.min(axis=0) + at.max(axis=0)) / 2.0 - [x, z]).max() > 2e-3:
            faults.append(f"{name}: not at its place")
        if not 0.0 <= x <= WIDE:
            faults.append(f"{name}: off the chart")
    for name, (ends, _, colour) in curves(held).items():
        at = flat(name, colour)
        wanted = ends[np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) > 1e-9].mean(axis=1)
        if at is not None and (len(at) != 4 * len(wanted) or np.abs(at.reshape(-1, 4, 2).mean(axis=1) - wanted).max() > 2e-3):
            faults.append(f"{name}: not along its tail")
        if ends[..., 1].min() < LOW - 1e-2:
            faults.append(f"{name}: under the ground")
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
    """A made-up body of three bones, the last two a tail that trails, with a photographed tail and the table that goes with them."""
    held = coat.made()
    count = held["moves"].shape[1]
    names = np.array(["trunk", "tail.1", "tail.2"])
    stride = float(held["stride"])
    at = [[held["moves"][n, k][:3, :3] @ held[end][n] + held["moves"][n, k][:3, 3] for n, end in ((1, "heads"), (2, "heads"), (2, "tails"))] for k in range(count)]
    mark = np.array(at)[:, :, [0, 2]]
    photo = {"hip": 100.0, "tip": 0.0, "road": 50.0, "under": [[20, 50], [40, 49], [60, 40], [80, 35]]}
    under = np.array(photo["under"], dtype=float)
    lines = {"level.under": np.array([[-10.0, 30.0], [-50.0, 32.0], [-95.0, 34.0]]), "rest.under": np.array([[-10.0, 30.0], [-50.0, 5.0], [-95.0, 0.0]])}
    held |= {"names": names, "mark": mark, "held": np.array(1), "hip": np.array(0.0), "far": np.array(200.0), "photo.along": (100.0 - under[:, 0]) / 100.0, "photo.high": (50.0 - under[:, 1]) / 100.0, **lines}
    each = {"touch": 0.5, "load": 0.04}
    table = {
        "source": {"photo": photo}, "above": {"held": 1, "sway": (0.5 * np.ptp(mark[:, :, 1], axis=0)).tolist(), "mark": [3.0, 1.0]}, "level": {"off": 12.0},
        "used": {**each, "published load": 0.1, "off": 0.3, "bends": [3.0, -4.0], "seen": {"first": [0.4, 0.6], "alligator": 0.45, "crocodile": 0.55}}, "stiffness": {"half": {"touch": 0.4, "load": 0.06}, "twice": {"touch": 0.7, "load": 0.02}},
    }  # fmt: skip
    assert stride == 60.0
    return held, table


def tested() -> dict[str, int]:
    """Stage the made-up walk, spoil the chart and the table one thing at a time, and fail if any of it is not noticed."""
    held, table = made()
    noticed = 0

    def failed(said: str) -> None:
        raise SystemExit(f"bones droop view self-test: {said}")

    as_told(table, held)
    changed = [json.loads(json.dumps(table)) for _ in range(3)]
    changed[0]["above"]["held"] = 2
    changed[1]["above"]["sway"][1] += 0.1
    changed[2]["source"]["photo"]["under"][1][0] += 2
    spoiled = [*((one, held) for one in changed), (table, {**held, "photo.along": held["photo.along"][1:]}), (table, {**held, "tails": held["tails"] + [5.0, 0.0, 0.0]})]
    for one, two in spoiled:
        try:
            as_told(one, two)
        except SystemExit:
            noticed += 1
        else:
            failed("another walk's table was taken")
    count, size = 0, coat.MILLIMETRES
    with tempfile.TemporaryDirectory() as folder:
        for which in STRIPS:
            page = page_of(which)
            count += coat.saved(held, Path(folder) / f"{which}.blend", 1, page)
            if list(page.views) != (["side"] if which == "before" else ["side", "near", "above", "through"]):
                failed("a walk is not seen as often as it should be")
            into = view.group("Marks")
            grounded(held, 1, into, page)
            track(held, 1, into, page)
            bpy.context.view_layer.update()
            tops = sorted(float(max((one.matrix_world @ corner.co).z for corner in one.data.vertices)) for one in into.objects if one.name.startswith("Ground"))
            if len(tops) != (1 if which == "before" else 2) or max(abs(a - b) for a, b in zip(tops, sorted(low for name, low in GROUND[which].items() if name in ("side", "through")), strict=True)) > 1e-6:
                failed("the ground is not where the feet are")
            if ("Track" in bpy.data.objects) != (which == "now"):
                failed("the track is not drawn from above alone")
    page = page_of("now")
    place = coat.holder(held, "side", 0, page)[:3, :3] @ coat.UPRIGHT / (size * LARGER)
    # From the side the way ahead is to the right of the page and up is up it, and the animal's right side is towards the camera, which looks along the second axis.
    if np.abs(place - [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]).max() > 1e-9:
        failed("the walk is not seen from its right side")
    path = tracked(held, 1, page)
    # It ends where that place is now: so far ahead of a hip that has gone a third of a stride, and as far down the page as it is to the right.
    now = held["mark"][1, 1]
    if np.abs(path[-1, 1] - [FURTHER + size * SMALLER * (now[0] - 20.0), GROUND["now"]["above"] - size * SMALLER * now[1]]).max() > 1e-9:
        failed("the track does not end under the tail")
    before = held["mark"][0, 1]
    if np.abs(path[-1, 0] - path[-1, 1] - size * SMALLER * np.array([before[0] - now[0], now[1] - before[1]])).max() > 1e-9:
        failed("the track does not go where the tail was")
    # Ten times as long a stride leaves a track that begins off the page.
    if min(one[:, :, 0].min() for one in (path, tracked({**held, "stride": np.array(600.0)}, 1, page))) < LEFT - 1e-9:
        failed("the track leaves the page")
    if not all(LEFT < coat.holder(held, name, 0, page_of(which))[0, 3] < RIGHT for which in STRIPS for name in GROUND[which]):
        failed("a walk is not on the page")
    fresh(table, held)
    if misdrawn(table, held):
        failed(f"a good chart was refused: {misdrawn(table, held)[0]}")
    for name, colour in {"photo.0": "#257de0", "touch.crocodile": "#257de0", "touch.used": "#e8662a", "touch.half": "#a9a59b", "rest": "#e8662a", "level": "#8a8578"}.items():
        if np.abs(np.array(bpy.data.objects[name].color) - paint(colour)).max() > 1e-4:
            failed(f"{name} is not in the colour the key gives it")
    # A hundred of two hundred back from the hip is half way, and five of two hundred up is a fortieth.
    if np.abs(curves(held)["rest"][0][0, 1] - [WIDE * 0.75, LOW + WIDE * 0.025]).max() > 1e-9:
        failed("the tail is not drawn to scale")

    def removed(name: str) -> None:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    def slid(name: str) -> None:
        bpy.data.objects[name].location.x += 0.05

    def raised(name: str) -> None:
        bpy.data.objects[name].location.z += 0.05

    def painted(name: str) -> None:
        bpy.data.objects[name].color = (0.1, 0.9, 0.1, 1.0)

    changes: tuple[Callable[[str], None], ...] = (slid, raised, painted, removed)
    for name in ("photo.2", "touch.first", "touch.used", "rest", "level"):
        for change in changes:
            fresh(table, held)
            change(name)
            bpy.context.view_layer.update()
            if not misdrawn(table, held):
                failed(f"{change.__name__} {name} on the chart was not noticed")
            noticed += 1
    far = json.loads(json.dumps(table))
    far["used"]["seen"]["crocodile"] = 1.2
    deep = {**held, "rest.under": held["rest.under"] - [0.0, 5.0]}
    for one, two, said in ((far, held, "off the chart"), (table, deep, "under the ground")):
        fresh(one, two)
        if not any(said in fault for fault in misdrawn(one, two)):
            failed(f"something {said} was not noticed")
        noticed += 1
    return {"corners_held": count, "noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    walks = {}
    for which, path in (("before", args.before), ("now", args.walk)):
        with np.load(path, allow_pickle=False) as one:
            walks[which] = {name: one[name] for name in one.files}
    as_told(table, walks["now"])
    if len({(one["moves"].shape[1], float(one["stride"]), len(one["points"])) for one in walks.values()}) != 1:
        raise SystemExit("bones droop view: the two walks are not of the same steps")
    said: dict[str, Any] = {"corners_held": {}, "pictures": []}
    pieces: dict[int, Path] = {}
    folders = {which: args.out / "frames" / which for which in walks}
    for which, held in walks.items():
        said["corners_held"][which] = coat.saved(held, args.out / f"walk-{which}.blend", 8, page_of(which))
        pieces |= rows_of(which, table, held, views)
        if args.film:
            walking(which, table, held, folders[which])
    over, under = titled(table, views)
    said["pictures"].append(str(above.stacked([over, *(pieces[n] for n in sorted(pieces)), under], views / "droop.png", args.publish / "droop.webp" if args.publish else None)))
    if args.film:
        said["film"] = str(above.joined(folders, args.out / "droop.mp4"))
    group, box = fresh(table, walks["now"])
    faults = misdrawn(table, walks["now"])
    if faults:
        raise SystemExit(f"bones droop view: {faults[0]}")
    step.flat(group, box, views / "proof.png", args.publish / "proof.webp" if args.publish else None)
    said["pictures"].append(str(views / "proof.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
