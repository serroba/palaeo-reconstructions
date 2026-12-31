"""Draw one skeleton with a lean, a middling and a full skin beside the animal's own: a scene, two pictures and, with --film, the number being turned.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_lean_view.py -- --publish docs/bones/v41 --film

It reads what `tools/bones_lean.py` wrote, and nothing is worked out here. The
skins are the alligator's on a caiman's bones, at three settings of one number.
They stand by their hips at one scale, over the caiman in its own skin, and
sway together. The scene is saved, opened again, and every corner is held
against the arrays.

The film shows one skin going from setting to setting, with a mark on a scale
that says where the number stands. Between the settings the skin is a blend.

The second picture is three slices through the body, how much room each part
takes at each setting, and how well one number tells each kind of animal.

`--self-test` stages made-up boxes, spoils the saved scene and the chart and
looks whether it is noticed, with no scan. The film needs ffmpeg.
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
import bones_tailor_view as cut
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_view import BONE, INK, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v41" / "lean.json"
OUT = ROOT / "build" / "bones" / "v41"
LEAN = OUT / "lean.npz"
# The settings, leanest first, from light to dark in one colour. The caiman and Bones V40 have the colours they had there.
SETTINGS = ("lean", "middle", "full")
SHADES = {"lean": paint("#6ea3f0"), "middle": paint("#257de0"), "full": paint("#0f3d86")}
CAIMAN, PLAIN = cut.CAIMAN, cut.PLAIN
# How high each animal's hip is on the page. The one that is turned in the film has a page to itself, over the caiman.
ROWS = {"lean": 12.55, "middle": 9.25, "full": 5.95, "caiman": 2.3, "turned": 5.75}
BOX, FILM_BOX = (-6.0, 5.2, -0.6, 15.65), (-6.0, 5.2, -0.6, 11.35)
LEFT = cut.LEFT
FILM, SHEETS = (1080, 1152), (1440, 2090)
# The film: how many moments it has, how many are shown a second, and how often it is played.
TURN, RATE, TIMES = 192, 24, 2
EXACT = 2e-4
# The moments the saved scene is held against the arrays at: the still pictures', the first, the leanest, one between, the fullest and the last.
MOMENTS = (0, 1, 49, 120, 145, TURN)
# The film's scale: how full for its bones an animal is against the middle of the six, from the first to the last, and where it is on the page.
SCALE, SPAN, SCALE_AT = (0.55, 1.55), (-5.1, 4.6), 8.55
CREDIT = "Skin and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · changed: joined, mirrored, carried from one animal to the other, drawn in and let out"
OWN = "The caiman's head is a smooth wrap in the scan, and it has no hands there · its right legs mirror its left · colours chosen · not reviewed by a specialist"
# What the six are called.
CALLED = {
    "Osteolaemus_tetraspis": "dwarf crocodile", "Crocodylus_niloticus": "Nile crocodile", "Crocodylus_johnsoni": "freshwater crocodile",
    "Crocodylus_moreletii": "Morelet's crocodile", "Alligator_mississippiensis": "American alligator", "Melanosuchus_niger": "black caiman",
}  # fmt: skip


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--lean", type=Path, default=LEAN, help="the skins, as tools/bones_lean.py wrote them")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The scene.


def stood(held: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Every surface in Blender's axes with its hip at nought: its corners and its faces."""
    hip = held["other.line"][int(np.abs(held["number"] - cut.HIP).argmin())]

    def by(points: Any) -> Any:
        return (points - hip) @ cut.OVER.T

    skins = {name: (by(held[name]), held["faces"]) for name in SETTINGS}
    return {**skins, "turned": skins["middle"], "caiman": (by(held["caiman.points"]), held["caiman.faces"]), "bones": (by(held["bones.points"]), held["bones.faces"])}


def holder(row: str, round_: float) -> Any:
    """Where an animal is held on the page when it is turned so far round."""
    out = np.eye(4)
    out[:3, :3] = cut.SIZE * coat.seen_from(round_, cut.ABOVE)
    out[:3, 3] = [cut.ACROSS, 0.0, ROWS[row]]
    return out


def round_at(moment: int) -> float:
    return cut.ROUND * math.cos(math.tau * moment / TURN)


def turned_to(moment: int) -> dict[str, float]:
    """How much of the leanest and of the fullest there is in the film's skin: to the leanest first, then to the fullest, and back to the middle."""
    way = math.sin(math.tau * moment / TURN)
    return {"lean": max(0.0, way), "full": max(0.0, -way)}


def fullness(table: Mapping[str, Any], shares: Mapping[str, float]) -> float:
    """How full the film's skin is against the middle of the six: its number, out of logarithms."""
    return math.exp(sum(share * table["skins"][name]["number"] for name, share in shares.items()))


def along(full: float) -> float:
    """Where on the page's scale so full is."""
    first, last = SCALE
    return SPAN[0] + (SPAN[1] - SPAN[0]) * (full - first) / (last - first)


def stage(held: Mapping[str, Any], table: Mapping[str, Any]) -> None:
    """All of the animals, swaying together. The first moment is one before the film's, and is the still picture's."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, groups = bpy.context.scene, {name: view.group(name) for name in ("Settings", "Turned", "Caiman")}
    for name, (points, faces) in stood(held).items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(points.tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", [name != "bones"] * len(faces))
        thing = bpy.data.objects.new(name, mesh)
        thing.color = BONE if name == "bones" else CAIMAN if name == "caiman" else SHADES.get(name, SHADES["middle"])
        groups["Settings" if name in SETTINGS else "Turned" if name == "turned" else "Caiman"].objects.link(thing)
        # The bones are kept in the scene, inside the caiman, and are not drawn.
        thing.hide_render = name == "bones"
        keys = {}
        if name == "turned":
            thing.shape_key_add(name="middle")
            for one in ("lean", "full"):
                keys[one] = thing.shape_key_add(name=one)
                keys[one].data.foreach_set("co", stood(held)[one][0].astype(np.float32).ravel())
        thing.rotation_mode = "QUATERNION"
        row = "caiman" if name == "bones" else name
        for frame in range(TURN + 1):
            moment = max(0, frame - 1)
            place, turn, size = Matrix(holder(row, round_at(moment)).tolist()).decompose()
            thing.location, thing.rotation_quaternion, thing.scale = place, turn, size
            thing.keyframe_insert("rotation_quaternion", frame=frame)
            for one, key in keys.items():
                key.value = turned_to(moment)[one]
                key.keyframe_insert("value", frame=frame)
    mark = view.bar("mark", -0.06, 0.06, SCALE_AT - 0.24, SCALE_AT + 0.24, 1.0, SHADES["middle"], groups["Turned"])
    for frame in range(TURN + 1):
        mark.location.x = along(fullness(table, turned_to(max(0, frame - 1))))
        mark.keyframe_insert("location", index=0, frame=frame)
    scene.frame_start, scene.frame_end = 0, TURN
    bpy.context.view_layer.update()


def held_up(held: Mapping[str, Any], table: Mapping[str, Any], frames: tuple[int, ...]) -> tuple[list[str], int]:
    """What of the open scene is not as the arrays have it, and how many corners were held against them."""
    faults, count, every = [], 0, stood(held)
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        moment = max(0, frame - 1)
        shares = turned_to(moment)
        for name, (points, faces) in every.items():
            if name not in bpy.data.objects:
                faults.append(f"no {name}")
                continue
            if name == "turned":
                points = points + sum(share * (every[one][0] - points) for one, share in shares.items())
            page = holder("caiman" if name == "bones" else name, round_at(moment))
            here = cut.told(name)
            if here.shape != points.shape or len(bpy.data.objects[name].data.polygons) != len(faces):
                faults.append(f"{name}: not the surface that was written")
                continue
            count += len(here)
            if np.abs(here - (points @ page[:3, :3].T + page[:3, 3])).max() > EXACT:
                faults.append(f"{name}: not in its place at {frame}")
        mark = bpy.data.objects.get("mark")
        if mark is None or abs(cut.told("mark")[:, 0].mean() - along(fullness(table, shares))) > 1e-3:
            faults.append(f"the mark does not stand at the number at {frame}")
    return faults, count


def saved(held: Mapping[str, Any], table: Mapping[str, Any], path: Path) -> int:
    """Stage it, save it, open it again and hold it against the arrays."""
    stage(held, table)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path))
    faults, count = held_up(held, table, MOMENTS)
    if faults:
        raise SystemExit(f"bones lean view: {faults[0]}")
    return count


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse skins that are not the ones the table drawn beside them was written with."""
    apart = float(np.linalg.norm(held["lean"] - held["full"], axis=1).mean()) if held["lean"].shape == held["full"].shape else float("nan")
    if [len(held["lean"]), len(held["caiman.points"])] != table["drawn"]["corners"] or not abs(apart - table["drawn"]["apart"]) <= 0.01 * table["drawn"]["apart"]:
        raise SystemExit("bones lean view: the skins are not the ones the table was written with")


# The pages.


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def ends(table: Mapping[str, Any]) -> dict[str, str]:
    """The leanest and the fullest of the six, by the names people call them."""
    numbers = table["dial"]["animals"]
    return {"lean": CALLED[min(numbers, key=numbers.get)], "full": CALLED[max(numbers, key=numbers.get)]}


def footed(into: Any) -> None:
    view.words("All at one scale, stood by the hip.", LEFT, 0.45, 0.205, into)
    view.words(CREDIT, LEFT, 0.05, 0.125, into, SOFT)
    view.words(OWN, LEFT, -0.2, 0.125, into, SOFT)


def headed(name: str, said: str, more: str, colour: Any, z: float, into: Any) -> None:
    """What stands over an animal."""
    view.words(said, LEFT, z + 1.62, 0.26, into)
    view.bar(f"key.{name}", LEFT, LEFT + 0.7, z + 1.5, z + 1.54, 2.0, colour, into)
    if more:
        view.words(more, LEFT, z + 1.18, 0.205, into)


def lettered(table: Mapping[str, Any], into: Any) -> None:
    """The words of the first picture."""
    skins, named = table["skins"], ends(table)
    view.words("One skeleton, three guesses at how lean it was", LEFT, 15.05, 0.47, into)
    view.words("The alligator's skin on a caiman's bones, drawn in or let out by one number that six other crocodilians set.", LEFT, 14.7, 0.205, into, SOFT)
    for name, said in (("lean", f"As lean as the leanest of the six, a {named['lean']}"), ("middle", "The middle of the six"), ("full", f"As full as the fullest, a {named['full']}")):
        every = skins[name]["all"]
        headed(name, said, f"It takes {percent(every['room'])} of the room the caiman's own skin does, and is {every['off'][0]:.1f} mm from it.", SHADES[name], ROWS[name], into)
    headed("caiman", "The caiman in its own skin", "", CAIMAN, ROWS["caiman"], into)
    footed(into)


def scaled(table: Mapping[str, Any], into: Any) -> None:
    """The film's scale: a line, a tick for each of the six and one for the caiman."""
    dial = table["dial"]
    view.bar("scale", *SPAN, SCALE_AT - 0.015, SCALE_AT + 0.015, 3.0, coat.GRID, into)
    for name, number in dial["animals"].items():
        x = along(math.exp(number))
        view.bar(f"tick.{name}", x - 0.02, x + 0.02, SCALE_AT - 0.13, SCALE_AT + 0.13, 2.0, INK, into)
    own = along(math.exp(dial["own"]))
    view.bar("tick.caiman", own - 0.035, own + 0.035, SCALE_AT - 0.2, SCALE_AT + 0.2, 2.0, CAIMAN, into)
    for name in ("Osteolaemus_tetraspis", "Alligator_mississippiensis", "Melanosuchus_niger"):
        view.words(CALLED[name], along(math.exp(dial["animals"][name])), SCALE_AT + 0.33, 0.17, into, INK, "CENTER")
    view.words("three other crocodiles", along(math.exp(float(np.mean([dial["animals"][name] for name in CALLED if name.startswith("Crocodylus")])))), SCALE_AT + 0.33, 0.17, into, INK, "CENTER")
    view.words("this caiman", own, SCALE_AT + 0.33, 0.17, into, INK, "CENTER")
    for value in (0.6, 0.8, 1.0, 1.2, 1.4):
        view.words(percent(value), along(value), SCALE_AT - 0.47, 0.16, into, QUIET, "CENTER")


def lettered_film(table: Mapping[str, Any], into: Any) -> None:
    """The words of the film, which stay."""
    skins = table["skins"]
    view.words("Turning one number: how lean was it?", LEFT, 10.75, 0.47, into)
    view.words("The alligator's skin on a caiman's bones, as lean and as full as six other crocodilians are.", LEFT, 10.4, 0.205, into, SOFT)
    view.words("How full for its bones, against the middle of the six", LEFT, 9.55, 0.205, into)
    scaled(table, into)
    headed("turned", "The alligator's skin on the caiman's bones", f"It takes {percent(skins['lean']['all']['room'])} of the caiman's own room at the leanest, and {percent(skins['full']['all']['room'])} at the fullest.", SHADES["middle"], ROWS["turned"], into)
    headed("caiman", "The caiman in its own skin", "It was left out when the scale was set.", CAIMAN, ROWS["caiman"], into)
    footed(into)


def filmed(path: Path, shown: tuple[Any, ...]) -> Path:
    """One turn of the number drawn once and played over and over."""
    scene = bpy.context.scene
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    width, high = FILM
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *FILM_BOX, width, high)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = width, high
    view.only(*shown)
    bpy.data.objects["bones"].hide_render = True
    for frame in range(1, TURN + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-stream_loop", str(TIMES - 1), "-framerate", str(RATE), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The second picture: slices, a row for each part of the body with a mark for each setting, and two bars for each kind of animal.
PARTS = cut.PARTS
CUTS = cut.CUTS
WIDE, MOST = 8.6, 4.0
ROW, THICK, MARK = 0.46, 0.2, 0.09
RANGE = paint("#b9c0ca")
# How far to each side of its middle a slice is drawn. The alligator's hand reaches ahead beside its neck, and a slice through the neck cuts it too.
REACH = 1.6
KINDS = {"crocodilian": "crocodilians", "lepidosaur": "lizards and the tuatara", "bird": "birds"}
KIND_ROW, KIND_MOST, KIND_THICK = 0.62, 0.32, 0.17
WAYS = {"plain": (PLAIN, "From the others of its kind alone"), "told": (SHADES["middle"], "And with one number from the rest of its body")}
# How high the lowest row of the parts is, over the kinds.
FLOOR = KIND_ROW * len(KINDS) + 1.75


def across(value: float) -> float:
    return WIDE * value / MOST


def marks(table: Mapping[str, Any]) -> dict[str, tuple[float, float, float, float, Any]]:
    """Every mark and bar of the chart: where it begins and ends, how high its middle is, how thick it is, and its colour."""
    out = {}
    for n, part in enumerate(PARTS):
        z = FLOOR + ROW * (len(PARTS) - n - 0.5)
        at = {name: across(table["skins"][name][part]["room"]) for name in ("base", *SETTINGS)}
        out[f"range.{part}"] = (at["lean"], at["full"], z, 0.035, RANGE)
        out |= {f"mark.{name}.{part}": (at[name] - 0.5 * MARK, at[name] + 0.5 * MARK, z, THICK, SHADES[name]) for name in SETTINGS}
        out[f"mark.base.{part}"] = (at["base"] - 0.018, at["base"] + 0.018, z, 0.34, PLAIN)
    for n, kind in enumerate(KINDS):
        for m, (way, (colour, _)) in enumerate(WAYS.items()):
            out[f"kind.{way}.{kind}"] = (0.0, WIDE * table["kinds"][kind][way][0] / KIND_MOST, KIND_ROW * (len(KINDS) - n - 0.5) + 0.2 * (0.5 - m), KIND_THICK, colour)
    return out


def slices_at(n: int) -> tuple[float, float]:
    return -1.5 + 1.75 + 3.45 * n, FLOOR + ROW * len(PARTS) + 3.1


def sliced(held: Mapping[str, Any], number: int, name: str, at: tuple[float, float], size: float) -> Any:
    """A slice through the body, without what of a limb it cuts beside it."""
    lines = cut.sliced(held, number, name, at, size)
    return lines[(np.abs(lines[:, :, 0] - at[0]) < REACH).all(axis=1)]


def charted(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, top = -1.5, FLOOR + ROW * len(PARTS)
    view.words("One number helps tell how lean a crocodilian is, but not a bird", left, top + 5.05, 0.36, into)
    view.words("Slices through the caiman's own skin, and the alligator's skin on its bones at three settings", left, top + 4.72, 0.175, into, QUIET)
    for n, (number, (where, size)) in enumerate(CUTS.items()):
        at = slices_at(n)
        for y, name in enumerate(("caiman", *SETTINGS)):
            cut.drawn(f"slice.{number}.{name}", sliced(held, number, name, at, size), 0.028, 2.0 + y, SHADES.get(name, CAIMAN), into)
        view.words(f"{where[0].upper()}{where[1:]}, at vertebra {number}{' (drawn smaller)' if size < 0.03 else ''}", at[0], top + 1.22, 0.165, into, INK, "CENTER")
    for x, colour, said in ((0.0, SHADES["lean"], "Leanest"), (1.45, SHADES["middle"], "Middle"), (2.8, SHADES["full"], "Fullest of the six"), (5.15, CAIMAN, "The caiman's own"), (7.4, PLAIN, "Not drawn in (Bones V40)")):
        view.bar("Key", left + x, left + x + 0.35, top + 0.83, top + 0.89, 2.0, colour, into)
        view.words(said, left + x + 0.45, top + 0.8, 0.165, into)
    view.words("How much room each part takes, against the caiman's own", left, top + 0.32, 0.22, into)
    for value in (0.0, 1.0, 2.0, 3.0, 4.0):
        view.bar("Rule", across(value) - 0.008, across(value) + 0.008, FLOOR, top + 0.1, 6.0, CAIMAN if value == 1.0 else coat.GRID, into)
        view.words(percent(value), across(value), FLOOR - 0.27, 0.17, into, QUIET, "CENTER")
    for n, part in enumerate(PARTS):
        view.words(part, -0.15, FLOOR + ROW * (len(PARTS) - n - 0.5) - 0.06, 0.2, into, INK, "RIGHT")
    for name, (x0, x1, z, thick, colour) in marks(table).items():
        view.bar(name, x0, x1, z - 0.5 * thick, z + 0.5 * thick, 5.0 if name.startswith("range") else 3.0 if "base" in name else 2.0, colour, into)
        what, *_, last = name.split(".")
        if what == "range":
            view.words(percent(table["skins"]["full"][last]["room"]), x1 + 0.12, z - 0.055, 0.15, into, QUIET)
        if what == "kind":
            view.words(percent(table["kinds"][last][name.split(".")[1]][0]), x1 + 0.06, z - 0.055, 0.15, into, QUIET)
    high = KIND_ROW * len(KINDS)
    view.words("How far off a part of an animal is guessed", left, high + 0.62, 0.22, into)
    for x, (colour, said) in zip((0.0, 4.0), WAYS.values(), strict=True):
        view.bar("Key", left + x, left + x + 0.35, high + 0.33, high + 0.39, 2.0, colour, into)
        view.words(said, left + x + 0.45, high + 0.3, 0.165, into)
    view.bar("Rule", -0.008, 0.008, 0.0, high + 0.1, 6.0, coat.GRID, into)
    for n, called in enumerate(KINDS.values()):
        z = KIND_ROW * (len(KINDS) - n - 0.5)
        view.words(called.split(" and ")[0], -0.15, z - 0.02 if " and " in called else z - 0.06, 0.17, into, INK, "RIGHT")
        if " and " in called:
            view.words(f"and {called.split(' and ')[1]}", -0.15, z - 0.23, 0.17, into, INK, "RIGHT")
    count = table["kinds"]
    view.words(f"The middle error, each animal left out in turn: {count['crocodilian']['animals']} crocodilians, {count['lepidosaur']['animals'] - 1} lizards and the tuatara, {count['bird']['animals']} birds. Six parts of the body, the same in each.", left, -0.35, 0.15, into, QUIET)
    view.words("The head, the hands and the toes are left out of the chart, and the alligator's hand, which lies beside its neck, out of the slice there.", left, -0.6, 0.15, into, QUIET)
    view.words("The caiman was left out when the three settings were chosen.", left, -0.85, 0.15, into, QUIET)
    view.words("Skin and bones, and how much room they take: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · not reviewed by a specialist", left, -1.12, 0.115, into, QUIET)
    return (left - 0.2, 9.2, -1.35, top + 5.6)


def misdrawn(table: Mapping[str, Any], held: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table and its slices."""
    faults = []

    def coloured(thing: Any, colour: Any) -> bool:
        return max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) < 1e-4

    def corners(thing: Any) -> Any:
        return np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]

    written = [(thing.location.x, thing.location.z, thing.data.body) for thing in bpy.data.objects if thing.type == "FONT"]
    for name, (x0, x1, z, thick, colour) in marks(table).items():
        what, *way, last = name.split(".")
        said = percent(table["skins"]["full"][last]["room"]) if what == "range" else percent(table["kinds"][last][way[0]][0]) if what == "kind" else ""
        if said and not any(abs(x - x1 - (0.12 if what == "range" else 0.06)) + abs(at - z + 0.055) < 1e-3 and body == said for x, at, body in written):
            faults.append(f"{name}: its number is not beside it")
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        at = corners(thing)
        if np.abs(at.min(axis=0) - [x0, z - 0.5 * thick]).max() > 1e-3 or np.abs(at.max(axis=0) - [x1, z + 0.5 * thick]).max() > 1e-3:
            faults.append(f"{name}: not at its place")
        if not coloured(thing, colour):
            faults.append(f"{name}: not in its colour")
        if not -0.5 * MARK <= x0 <= x1 <= WIDE + 0.5 * MARK:
            faults.append(f"{name}: off the chart")
    for n, (number, (_, size)) in enumerate(CUTS.items()):
        for name in ("caiman", *SETTINGS):
            thing = bpy.data.objects.get(f"slice.{number}.{name}")
            if thing is None or not coloured(thing, SHADES.get(name, CAIMAN)):
                faults.append(f"slice.{number}.{name}: not there, or not in its colour")
                continue
            wanted, at = sliced(held, number, name, slices_at(n), size).reshape(-1, 2), corners(thing)
            if np.abs(at.min(axis=0) - wanted.min(axis=0)).max() > 0.03 or np.abs(at.max(axis=0) - wanted.max(axis=0)).max() > 0.03:
                faults.append(f"slice.{number}.{name}: not at its place")
    return faults


def misscaled(table: Mapping[str, Any]) -> list[str]:
    """What of the film's scale does not stand where its table says."""
    wanted = {**{f"tick.{name}": number for name, number in table["dial"]["animals"].items()}, "tick.caiman": table["dial"]["own"]}
    faults = [f"{name}: not on the scale" for name, number in wanted.items() if name not in bpy.data.objects or abs(cut.told(name)[:, 0].mean() - along(math.exp(number))) > 1e-3]
    return faults + [f"{name}: off the scale" for name, number in wanted.items() if not SCALE[0] <= math.exp(number) <= SCALE[1]]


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
    """A made-up animal, a box lying on its back with a backbone of 56, at three settings, and a table to go with it."""

    def box(wide: float, high: float, long: float) -> Any:
        return np.array([[x * wide + 5.0, y * high + 7.0, z * long - 500.0] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])

    faces = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    number = np.arange(1.0, 57.0)
    ring = np.array([[[-1.0, -1.0], [1.0, -1.0]], [[1.0, -1.0], [1.0, 1.0]], [[1.0, 1.0], [-1.0, 1.0]], [[-1.0, 1.0], [-1.0, -1.0]]])
    held = {"faces": faces, "lean": box(40.0, 25.0, 300.0), "middle": box(50.0, 30.0, 300.0), "full": box(65.0, 40.0, 300.0), "caiman.points": box(45.0, 28.0, 300.0), "caiman.faces": faces, "bones.points": box(4.0, 4.0, 290.0), "bones.faces": faces, "number": number}
    held["other.line"] = np.column_stack([0.0 * number + 2.0, 0.0 * number - 3.0, -200.0 - 11.0 * number])
    held |= {f"slice.{number}.{name}": ring * wide for number in CUTS for name, wide in (("lean", 25.0), ("middle", 35.0), ("full", 45.0), ("caiman", 30.0))}
    skins = {name: {"number": 0.3 * (m - 1), "all": {"room": 0.9 + 0.2 * m, "off": [2.0 + m, 9.0]}, **{part: {"room": 0.6 + 0.1 * n + 0.4 * m} for n, part in enumerate(PARTS)}} for m, name in enumerate(SETTINGS)}
    skins["base"] = {part: {"room": 0.75 + 0.1 * n} for n, part in enumerate(PARTS)}
    animals = dict(zip(CALLED, (-0.3, -0.1, -0.05, 0.02, 0.14, 0.3), strict=True))
    kinds = {kind: {"animals": 7 + n, "plain": [0.2 + 0.03 * n, 0.5], "told": [0.12 + 0.05 * n, 0.4]} for n, kind in enumerate(KINDS)}
    apart = float(np.linalg.norm(held["lean"] - held["full"], axis=1).mean())
    return held, {"skins": skins, "kinds": kinds, "dial": {"animals": animals, "own": -0.45}, "drawn": {"corners": [8, 8], "apart": apart}}


def tested() -> dict[str, int]:
    """Spoil the saved scene, the scale and the chart one thing at a time, and fail if any of it is not noticed."""
    held, table = made()
    noticed = 0

    def nudged(name: str) -> None:
        bpy.data.objects[name].data.vertices[3].co.x += 1.0

    def later(name: str, path: str) -> None:
        """Move the last key of one thing's movement."""
        thing = bpy.data.objects[name]
        owner = thing.data.shape_keys if path == "value" else thing
        action = owner.animation_data.action
        curves = [one for layer in action.layers for strip in layer.strips for bag in strip.channelbags for one in bag.fcurves if one.data_path.endswith(path)]
        point = max(curves[0].keyframe_points, key=lambda one: one.co.x)
        point.co.y += 0.05

    def reshaped(name: str) -> None:
        bpy.data.objects["turned"].data.shape_keys.key_blocks[name].data[2].co.z += 1.0

    def removed(name: str) -> None:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    def slid(name: str) -> None:
        bpy.data.objects[name].location.x += 0.05

    def painted(name: str) -> None:
        bpy.data.objects[name].color = (0.1, 0.9, 0.1, 1.0)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        count = saved(held, table, path)
        spoils: list[Callable[[], None]] = [
            *(lambda name=name: nudged(name) for name in (*SETTINGS, "caiman", "bones")), lambda: reshaped("lean"), lambda: reshaped("full"), lambda: later("turned", "value"),
            *(lambda name=name: later(name, "rotation_quaternion") for name in (*SETTINGS, "turned", "caiman")), lambda: later("mark", "location"),
            *(lambda name=name: slid(name) for name in ("middle", "turned", "bones")), *(lambda name=name: removed(name) for name in ("full", "turned", "caiman", "bones", "mark")),
        ]  # fmt: skip
        for spoil in spoils:
            bpy.ops.wm.open_mainfile(filepath=str(path))
            spoil()
            if not held_up(held, table, MOMENTS)[0]:
                raise SystemExit(f"bones lean view self-test: spoil {spoils.index(spoil)} of the scene was not noticed")
            noticed += 1
    # The film's skin goes to the leanest first, then to the fullest, and stands at the middle where it begins.
    if [turned_to(moment) for moment in (0, TURN // 4, 3 * TURN // 4)] != [{"lean": 0.0, "full": 0.0}, {"lean": 1.0, "full": 0.0}, {"lean": 0.0, "full": 1.0}]:
        raise SystemExit("bones lean view self-test: the film does not go to the leanest and then to the fullest")
    if abs(along(SCALE[0]) - SPAN[0]) + abs(along(SCALE[1]) - SPAN[1]) > 1e-9 or abs(fullness(table, {"lean": 1.0, "full": 0.0}) - math.exp(-0.3)) > 1e-9:
        raise SystemExit("bones lean view self-test: the film's scale is wrong")
    # A place 10 mm on the scan's low side of the backbone, and 6 mm ahead, is over it on the page, as the caiman lies on its back in its scan.
    hip = held["other.line"][int(cut.HIP) - 1]
    if np.abs(stood({**held, "lean": hip + [[0.0, -10.0, 6.0]]})["lean"][0] - [[6.0, 0.0, 10.0]]).max() > 1e-9:
        raise SystemExit("bones lean view self-test: an animal does not stand the right way up")
    # A ring that a slice cuts beside the body is left out, and the body's own is not.
    ring = held["slice.6.lean"]
    if len(sliced({**held, "slice.6.lean": np.concatenate([ring, ring + [400.0, 0.0]])}, 6, "lean", slices_at(0), CUTS[6][1])) != len(ring):
        raise SystemExit("bones lean view self-test: a slice keeps what is beside the body, or loses the body")
    if across(0.0) != 0.0 or abs(across(MOST) - WIDE) > 1e-9 or len({CAIMAN, PLAIN, *SHADES.values()}) != 5 or ends(table) != {"lean": "dwarf crocodile", "full": "black caiman"}:
        raise SystemExit("bones lean view self-test: the chart's rule, its colours or its names are wrong")
    for spoil_, name in ((slid, "tick.Alligator_mississippiensis"), (removed, "tick.caiman"), (None, "")):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scaled(table, view.group("Words"))
        if spoil_:
            spoil_(name)
        bpy.context.view_layer.update()
        if bool(misscaled(table)) != bool(spoil_):
            raise SystemExit(f"bones lean view self-test: the scale was not told right after {name or 'nothing'}")
        noticed += bool(spoil_)
    fresh(table, held)
    if misdrawn(table, held):
        raise SystemExit(f"bones lean view self-test: a good chart was refused: {misdrawn(table, held)[0]}")
    for name in ("mark.lean.trunk", "mark.base.foot", "range.neck", "kind.told.bird", "slice.6.lean", "slice.36.caiman"):
        for change in (slid, painted, removed):
            fresh(table, held)
            change(name)
            bpy.context.view_layer.update()
            if not misdrawn(table, held):
                raise SystemExit(f"bones lean view self-test: {change.__name__} {name} was not noticed")
            noticed += 1
    far = json.loads(json.dumps(table))
    far["skins"]["full"]["foot"]["room"] = MOST + 0.1
    fresh(far, held)
    if not any("off the chart" in one for one in misdrawn(far, held)):
        raise SystemExit("bones lean view self-test: a mark past the edge was not noticed")
    noticed += 1
    for other in ({"corners": [9, 8], "apart": table["drawn"]["apart"]}, {"corners": [8, 9], "apart": table["drawn"]["apart"]}, {"corners": [8, 8], "apart": 1.02 * table["drawn"]["apart"]}):
        try:
            as_told({"drawn": other}, held)
        except SystemExit:
            noticed += 1
        else:
            raise SystemExit("bones lean view self-test: another animal's table was taken")
    as_told(table, held)
    return {"corners_held": count, "noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.lean, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    as_told(table, held)
    said: dict[str, Any] = {"corners_held": saved(held, table, args.out / "lean.blend"), "pictures": []}
    settings, turned, caiman = (bpy.data.collections[name] for name in ("Settings", "Turned", "Caiman"))
    letters, film = view.group("Words"), view.group("Film words")
    lettered(table, letters)
    lettered_film(table, film)
    bpy.context.view_layer.update()
    if misscaled(table):
        raise SystemExit(f"bones lean view: {misscaled(table)[0]}")
    bpy.context.scene.frame_set(0)
    view.only(settings, caiman, letters)
    bpy.data.objects["bones"].hide_render = True
    view.draw(views / "lean.png", view.side_camera("First", *BOX, *SHEETS), *SHEETS, args.publish / "lean.webp" if args.publish else None)
    said["pictures"].append(str(views / "lean.png"))
    if args.film:
        said["film"] = str(filmed(args.out / "leaned.mp4", (turned, caiman, film)))
    group, box = fresh(table, held)
    faults = misdrawn(table, held)
    if faults:
        raise SystemExit(f"bones lean view: {faults[0]}")
    step.flat(group, box, views / "dial.png", args.publish / "dial.webp" if args.publish else None)
    said["pictures"].append(str(views / "dial.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
