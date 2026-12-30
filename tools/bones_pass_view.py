"""Draw how the Tyrannosaurus's foot passes the other: a chart, a picture and, with --film, a film.

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_pass_view.py -- --publish docs/bones/v28 --film

The chart sets how high and how far out of its straight way a foot goes on the
walks of `tools/bones_pass.py` beside three living animals', all in hip
heights, with the least that takes one foot past the other.

The picture and the film have the adult in the same skin and hide on the walk in
use and on the one that was taken, from in front, at the same moments. The bar under each says when its feet's
skins pass through each other.

The saved file is opened again, and every corner of both skins held against the
arrays, before anything is drawn. `--self-test` hangs a made-up animal on two
walks and spoils it, and draws up a made-up table, with no study.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_fall_skin_view as drew
import bones_hide_view as dress
import bones_new_walk_view as page
import bones_room_view as before
import bones_round_view as shaped
import bones_skin_view as worn_view
import bones_sway_view as flat
import bones_view as view
import bpy
import numpy as np
from bones import walks
from bones_fall_view import BLUE, ORANGE, TEAL
from bones_hip_walk_view import mesh_of, shift
from bones_new_walk_view import SKIN
from bones_skin_view import UNDER, Staged, Worn
from bones_view import FPS, INK, RED, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v28" / "pass.json"
POSES = ROOT / "build" / "bones" / "v28" / "pass.npz"
BLEND = ROOT / "build" / "bones" / "v28" / "pass.blend"
OUT = ROOT / "build" / "bones" / "v28" / "views"
WAS, NOW = LOOKS = ("straight", "passes")
HIGH = "higher"
SAYS = {WAS: "As it walks now", NOW: "Carried up and around"}
# From in front and low: what is looked at and from where, ahead of the hips, to the left and up, in metres.
SEEN = ((0.3, 0.0, 1.85), (24.0, 0.0, 1.0), 200.0)
FRONT, FRONT_PX = "Low", (525, 800)
FILM_PX = (1080, 1130)
BAR = 16
ROUNDS, AT_ONCE = 2, 4
CREDITS = (drew.CREDITS[0], "The skin is an artist's and the hide's colours a guess · each leg set 12 cm out to the artist's hips · a rule's walk, not a recorded one · not reviewed by a specialist")
SOURCES = (
    "Tinamou: Bishop et al. 2021, doi:10.1371/journal.pcbi.1008843, CC BY 4.0 · Alligator: Iijima et al., figshare 28485011, CC BY 4.0 by its DOI record",
    f"{view.LEG_CREDIT} · not reviewed by a specialist",
)
# The chart: how long and how tall it is on the page, and from where to where it goes in hip heights.
LONG, TALL = 9.0, 6.0
ACROSS, UPWARD = (-0.2, 0.34), (0.0, 0.45)
CLEAR, KEPT = (0.86, 0.925, 0.90, 1.0), (0.80, 0.82, 0.85, 1.0)
LIVING = (("tinamou.walk", BLUE, "Tinamou walking"), ("tinamou.run", BLUE, "Tinamou running"), ("alligator.walk", TEAL, "Alligator walking"))


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--poses", type=Path, default=POSES, help="both walks and the skin's matrices, from tools/bones_pass.py")
    parser.add_argument("--mended", type=Path, default=before.MENDED, help="the skin with its belly drawn in, from tools/bones_room.py")
    parser.add_argument("--round", type=Path, default=shaped.ROUND, help="the rounded skin, from tools/bones_round.py")
    parser.add_argument("--study", type=Path, default=dress.read.STUDY, help="the study the pictures, the eyes and the tongue are taken from")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the scene is saved before it is drawn")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--share", type=int, help="used by --film: draw one share of the film's frames from the saved scene")
    parser.add_argument("--self-test", action="store_true", help="hang a made-up animal on two walks and spoil it, with no study")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def fail(message: str) -> None:
    raise SystemExit(f"bones pass view: {message}")


# The chart.


def on(out: float, lift: float) -> tuple[float, float]:
    """Where on the page so far out and so high is."""
    return LONG * (out - ACROSS[0]) / (ACROSS[1] - ACROSS[0]), TALL * (lift - UPWARD[0]) / (UPWARD[1] - UPWARD[0])


def edge(table: Mapping[str, Any]) -> np.ndarray:
    """The least that takes one foot past the other, in hip heights: out and up, from the lowest lift asked to the highest."""
    hip = table["chosen"]["hip_height_m"]
    return np.array([[row["least_m"] / hip, row["lift_m"] / hip] for row in table["searched"]["rows"] if row["least_m"] is not None])


def marks(table: Mapping[str, Any]) -> dict[str, tuple[tuple[float, float], Any, bool]]:
    """What is marked on the chart: where, in what colour, and whether the whole of that swing was seen."""
    out = {}
    for start, colour, _ in LIVING:
        for case, swings in table["living"].items():
            if case.startswith(start):
                out |= {f"{case}.{k}": (on(one["out"], one["lift"]), colour, bool(one["whole"])) for k, one in enumerate(swings)}
    return out | {name: (on(one["out"], one["lift"]), ORANGE, True) for name, one in table["chosen"]["in_hip_heights"].items()}


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """How high and how far out a foot goes, on the walks and in living animals. Gives what of the page the camera has to see."""
    least = edge(table)
    line = np.array([[on(*one)[0], 0.0, on(*one)[1]] for one in least])
    right = np.array([[LONG, 0.0, line[0, 2]], [LONG, 0.0, line[-1, 2]]])
    for name, there, colour, y in (("clear", (np.vstack([line, right[::-1]]), [range(len(line) + 1, -1, -1)]), CLEAR, 8.0), ("edge", flat.ribbon(line, 0.05), SOFT, 3.0)):
        thing = bpy.data.objects.new(name, flat.mesh_of(name, there[0], there[1]))
        thing.color, thing.location = colour, (0.0, y, 0.0)
        into.objects.link(thing)
    view.words("To get past, a foot needs to go up and around", 0.0, TALL + 1.35, 0.36, into)
    view.words("The highest a lifted foot goes, and the farthest from the straight line between its two footprints.", 0.0, TALL + 1.0, 0.2, into, SOFT)
    view.words("Both as a share of how high the animal's hip is.", 0.0, TALL + 0.73, 0.2, into, SOFT)
    for up in (0.0, 0.1, 0.2, 0.3, 0.4):
        z = on(0.0, up)[1]
        view.bar("Rule", 0.0, LONG, z - 0.006, z + 0.006, 6.0, KEPT, into)
        view.words(f"{100 * up:.0f}%", -0.1, z - 0.07, 0.19, into, SOFT, "RIGHT")
    for out in (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3):
        view.words("straight" if not out else f"{100 * abs(out):.0f}%", on(out, 0.0)[0], -0.33, 0.19, into, SOFT, "CENTER")
    x = on(0.0, 0.0)[0]
    view.bar("Rule", x - 0.008, x + 0.008, 0.0, TALL, 5.0, SOFT, into)
    view.words("toward the other foot", x - 0.55, -0.66, 0.19, into, SOFT, "RIGHT")
    view.words("away from it", x + 0.55, -0.66, 0.19, into, SOFT)
    view.words("How high", -0.1, TALL + 0.16, 0.19, into, SOFT, "RIGHT")
    for name, (at, colour, whole) in marks(table).items():
        view.ball(f"mark.{name}", (at[0], 0.0, at[1]), 0.12 if name in (*LOOKS, HIGH) else 0.1, colour, into)
        if not whole:
            view.ball(f"open.{name}", (at[0], -1.0, at[1]), 0.06, (1.0, 1.0, 1.0, 1.0), into)
    where = marks(table)
    for start, _, said in LIVING:
        there = np.array([at for name, (at, _, _) in where.items() if name.startswith(start)])
        view.words(said, float(there[:, 0].mean()) if start != "tinamou.run" else float(there[:, 0].max()) + 0.05, float(there[:, 1].max()) + 0.2, 0.21, into, INK, "CENTER")
    (was, _, _), (now, _, _) = where[WAS], where[NOW]
    view.words("Our T. rex as it walks now", was[0] - 0.22, was[1] - 0.07, 0.21, into, INK, "RIGHT")
    view.words("Our T. rex, carried", now[0] + 0.25, now[1] + 0.03, 0.21, into)
    view.words("up and around", now[0] + 0.25, now[1] - 0.23, 0.21, into)
    high = where[HIGH][0]
    view.words("Our T. rex, mostly up", high[0] - 0.22, high[1] + 0.14, 0.21, into, INK, "RIGHT")
    view.words("here our T. rex's feet pass clear; higher was not asked", LONG - 0.12, line[-1, 2] + 0.1, 0.17, into, SOFT, "RIGHT")
    view.words("White centre: the foot was not seen both to leave the ground and to land. One dot is one swing of one foot.", 0.0, -1.08, 0.17, into, SOFT)
    view.words("Two birds and one alligator, all small. What a Tyrannosaurus's foot did in the air is not known.", 0.0, -1.33, 0.17, into, SOFT)
    for k, source in enumerate(SOURCES):
        view.words(source, 0.0, -1.62 - 0.2 * k, 0.125, into, SOFT)
    return (-0.95, LONG + 0.25, -1.98, TALL + 1.85)


def misdrawn(table: Mapping[str, Any]) -> Iterator[str]:
    """What of the chart is not where the table has it."""
    for name, (at, colour, whole) in marks(table).items():
        thing = bpy.data.objects.get(f"mark.{name}")
        if thing is None or flat.far(thing.matrix_world.translation, (at[0], 0.0, at[1])):
            yield f"{name}: not where it was told"
        elif flat.unlike(thing.color, colour):
            yield f"{name}: not in its colour"
        if (bpy.data.objects.get(f"open.{name}") is None) != whole:
            yield f"{name}: not marked as seen whole or not"
    if flat.unlike(bpy.data.objects["clear"].color, CLEAR):
        yield "the area: not in its colour"
    corners = [tuple(one.co) for one in bpy.data.objects["clear"].data.vertices]
    for (out, up), corner in zip(edge(table), corners, strict=False):
        x, z = on(out, up)
        if flat.far(corner, (x, 0.0, z)):
            yield "the edge: not where it was told"


def chart(table: Mapping[str, Any], out: Path) -> Path:
    """Draw the chart in a scene of its own."""
    kept, scene = bpy.context.window.scene, bpy.data.scenes.new("Chart")
    bpy.context.window.scene = scene
    view.studio()
    left, right, low, high = charted(table, view.group("Chart things"))
    bpy.context.view_layer.update()
    why = next(misdrawn(table), None)
    if why:
        fail(why)
    size = (1080, round(1080 * (high - low) / (right - left)))
    view.draw(out / "ways.png", view.side_camera("Chart", left, right, low, high, *size), *size)
    bpy.context.window.scene = kept
    bpy.data.scenes.remove(scene)
    return out / "ways.png"


# The animal on both walks.


def both(worn: Worn, mesh: Any, carried: Mapping[str, np.ndarray], worlds: Mapping[str, np.ndarray], order: Sequence[str], where: Callable[[int], np.ndarray], beside: Mapping[str, tuple[Any, np.ndarray, str]]) -> list[Staged]:
    """The animal in one skin on both walks."""
    whole = np.arange(len(worn.points))
    return [
        worn_view.stage(name, worn, carried[name], worlds[name], order, where, {SKIN: (mesh.copy(), whole)}, {SKIN: INK}, beside, dict.fromkeys(beside, INK), view.group(name), range(len(worlds[name])), True) for name in LOOKS
    ]


def wrong(staged: Sequence[Staged], wanted: tuple[np.ndarray, np.ndarray, np.ndarray], frames: Sequence[int]) -> str | None:
    """What the opened scene has wrong, by the first animal it is wrong of."""
    for name, one in zip(LOOKS, staged, strict=True):
        why = shaped.misfit({SKIN: wanted}, name) or worn_view.failing(worn_view.held_up([one], frames))
        if why:
            return f"{name}: {why}"
    return None


def share_of(blend: Path, out: Path, share: int) -> None:
    """Draw one share of the stride's frames of both animals."""
    bpy.ops.wm.open_mainfile(filepath=str(blend), use_scripts=False)
    scene = bpy.context.scene
    asked = [(name, frame) for name in LOOKS for frame in range(scene.frame_end)]
    for name, frame in np.array_split(np.array(asked, dtype=object), AT_ONCE)[share]:
        scene.frame_set(frame + 1)
        page.drawn(before.shot(out / "frames", name, frame), name, FRONT, FRONT_PX)


def runs(met: np.ndarray, left: int, wide: int) -> list[tuple[int, int]]:
    """Where along a bar so many pixels wide the feet meet, as where each stretch begins and how wide it is."""
    return [(left + round(wide * a / len(met)), max(round(wide * b / len(met)) - round(wide * a / len(met)), 1)) for a, b in worn_view.runs(met > 0)]


def boxed(met: np.ndarray, left: int, top: int, wide: int) -> list[str]:
    """The bar of one walk as ffmpeg draws it."""
    red = "0x" + "".join(f"{round(255 * part ** (1 / 2.2)):02X}" for part in RED[:3])
    return [f"drawbox=x={left}:y={top}:w={wide}:h={BAR}:color=0xCBD0D6:t=fill", *(f"drawbox=x={at}:y={top}:w={long}:h={BAR}:color={red}:t=fill" for at, long in runs(met, left, wide))]


def told(row: Mapping[str, Any], count: int) -> str:
    """What a walk's feet do over the stride."""
    return f"Its feet pass through each other in {row['feet']} of {count} frames" if row["feet"] else f"Its feet never touch in {count} frames"


def paper(table: Mapping[str, Any], met: Mapping[str, np.ndarray], said: Sequence[tuple[str, float, float, float, Any, str]], size: tuple[int, int], top: int, out: Path) -> Path:
    """The words around two pictures of the animal, and the bars under them."""
    wide, tall = FRONT_PX
    words, bars = list(said), []
    for k, name in enumerate(LOOKS):
        left = 10 + k * (wide + 10)
        words += [(SAYS[name], left, top - 14, 24, INK, "LEFT"), (told(table["skin"][name]["meets"]["set_out"], len(met[name])), left, top + tall + 58, 18, SOFT, "LEFT")]
        bars += boxed(met[name], left, top + tall + 14, wide)
    words += [(credit, 10, size[1] - 34 + 20 * k, 12.5, SOFT, "LEFT") for k, credit in enumerate(CREDITS)]
    bare = dress.sheet(out.with_suffix(".bare.png"), size, words)
    dress.ffmpeg("-i", bare, "-vf", ",".join(bars), "-frames:v", "1", out)
    return out


def front(table: Mapping[str, Any], met: Mapping[str, np.ndarray], out: Path, frame: int) -> Path:
    """Both animals from in front at one moment."""
    wide, tall = FRONT_PX
    size = (1080, 160 + tall + 135)
    bpy.context.scene.frame_set(frame + 1)
    said = [("The same moment on both walks", 10, 56, 36, INK, "LEFT"), ("From in front, as one foot comes past the other. Red in the bar: when in the stride they meet.", 10, 96, 21, SOFT, "LEFT")]
    cells = [(("-i", page.drawn(out / f"front-{name}.png", name, FRONT, FRONT_PX)), 10 + k * (wide + 10), 160) for k, name in enumerate(LOOKS)]
    dress.laid_out(paper(table, met, said, size, 160, out / "paper-front.png"), cells, out / "front.png", "-frames:v", "1")
    return out / "front.png"


def filmed(table: Mapping[str, Any], met: Mapping[str, np.ndarray], slower: float, blend: Path, out: Path) -> Path:
    """Draw the stride's frames, several Blenders at once, and lay them beside each other over their bars."""
    asked = [bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--blend", str(blend), "--out", str(out)]
    working = [subprocess.Popen([*asked, "--share", str(k)], stdout=subprocess.DEVNULL) for k in range(AT_ONCE)]
    if sum(abs(one.wait()) for one in working):
        fail("a Blender stopped before its frames were drawn")
    wide, tall = FRONT_PX
    count, top = len(met[WAS]), 160
    order = before.order_of(count)
    said = [("One foot past the other", 10, 56, 38, INK, "LEFT"), (f"The same stride at the same moments, twice over, {slower:.1f} times slower than it goes.", 10, 98, 22, SOFT, "LEFT")]
    sheet = paper(table, met, said, FILM_PX, top, out / "paper-film.png")
    # What shows how far the stride has come runs along both bars.
    dress.ffmpeg("-f", "lavfi", "-i", f"color=c=0x1A1C21:s=4x{BAR + 8}", "-frames:v", "1", out / "now.png")
    moving: list[tuple[Sequence[Any], Any, int]] = []
    for k, name in enumerate(LOOKS):
        left = 10 + k * (wide + 10)
        moving.append((("-framerate", FPS, "-start_number", 0, "-i", before.linked(out, name, order) / "%04d.png"), left, top))
        moving.append((("-i", out / "now.png"), f"{left - 2}+{wide / count}*mod(t*{FPS}\\,{count - 1})", top + tall + 10))
    dress.laid_out(sheet, moving, out / "pass.mp4", "-frames:v", len(order), "-r", FPS, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart")
    return out / "pass.mp4"


def made_table() -> dict[str, Any]:
    """A made-up table with one swing of each living animal and a search in which one lift never clears."""
    swing = {"hip_height_m": 0.1, "at": 0.5}
    return {
        "living": {
            "tinamou.walk.right": [{**swing, "whole": True, "lift": 0.2, "out": -0.1}],
            "tinamou.run.left": [{**swing, "whole": True, "lift": 0.4, "out": 0.2}, {**swing, "whole": False, "lift": 0.3, "out": 0.1}],
            "alligator.walk.right": [{**swing, "whole": False, "lift": 0.25, "out": -0.15}],
        },
        "searched": {"rows": [{"lift_m": 0.1, "least_m": None}, {"lift_m": 0.2, "least_m": 0.5}, {"lift_m": 0.6, "least_m": 0.1}]},
        "chosen": {"hip_height_m": 2.0, "in_hip_heights": {WAS: {"lift": 0.05, "out": 0.0}, NOW: {"lift": 0.1, "out": 0.25}, HIGH: {"lift": 0.3, "out": 0.06}}},
    }


def self_test() -> None:
    """Hang a made-up tube on two walks, save it, and see the opened scene held up and spoiled ones noticed, each for what is wrong with it; and do the same with a made-up chart."""
    points, faces, laid, made, worn, world = dress.made_up()
    soft, bare, which = points[:, 1:2] / 2 * shaped.SLOPES, 1 - points[:, 1] / 2, np.zeros(len(faces), dtype=np.int64)
    mesh = dress.covered(mesh_of(f"skin.{SKIN}", points, faces), laid, which, [dress.leather(made, "leather")], rest=view.blender(points), soft=soft, bare=bare)
    aside = np.array(world)
    aside[:, 1, 2, 3] += [0.0, 0.05, 0.1, 0.05]
    eye = points[:8] * 0.1
    walked = {WAS: world, NOW: aside}
    staged = both(worn, mesh, walked, walked, ["pelvis", "femur"], lambda _: shift(0.0, 0.0, 0.1), {"Eye": (mesh_of("Eye", eye, faces[:8]), eye, "pelvis")})
    wanted, frames = (faces, laid, which), [0, 1, 2, 3]

    def thing(name: str) -> Any:
        return bpy.data.objects[f"{name}.skin.{SKIN}"]

    def spoil_swap() -> None:
        thing(WAS).modifiers[0].object, thing(NOW).modifiers[0].object = thing(NOW).modifiers[0].object, thing(WAS).modifiers[0].object

    def spoil_point() -> None:
        thing(NOW).data.vertices[2].co.x += 0.01

    def spoil_walk() -> None:
        thing(NOW).modifiers.clear()

    def spoil_hide() -> None:
        thing(NOW).data.materials[0] = bpy.data.materials["made"]

    def spoil_laid() -> None:
        thing(WAS).data.uv_layers[0].data[3].uv[0] += 0.1

    spoiled = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        made.use_fake_user = True
        worn_view.saved_and_opened(path)
        why = wrong(staged, wanted, frames)
        if why:
            fail(f"a sound scene was refused: {why}")
        spoils = {
            spoil_swap: f"{WAS}: a corner of the skin",
            spoil_point: f"{NOW}: a corner of the skin",
            spoil_walk: f"{NOW}: a corner of the skin",
            spoil_hide: f"{NOW}: of the hide",
            spoil_laid: f"{WAS}: the pictures lie elsewhere",
        }
        for spoil, says in spoils.items():
            bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
            spoil()
            why = wrong(staged, wanted, frames)
            if why is None or says not in why:
                fail(f"of {spoil.__name__} was said: {why}")
            spoiled[spoil.__name__] = why
    spoiled |= tested_chart()
    # Of eight frames the third, the fourth and the last: a quarter in, a quarter long, and an eighth at the end.
    met = np.array([0, 0, 3, 1, 0, 0, 0, 2])
    if runs(met, 10, 80) != [(30, 20), (80, 10)] or runs(met * 0, 10, 80) or [box.split(":")[0] for box in boxed(met, 10, 5, 80)] != ["drawbox=x=10", "drawbox=x=30", "drawbox=x=80"]:
        fail("the bar does not say when the feet meet")
    if told({"feet": 3}, 8) != "Its feet pass through each other in 3 of 8 frames" or told({"feet": 0}, 8) != "Its feet never touch in 8 frames":
        fail("the words do not say in how many frames the feet meet")
    print(json.dumps({"self_test": "ok", "spoiled": spoiled}))


def tested_chart() -> dict[str, str]:
    """A made-up chart held against its table, and three spoiled ones noticed."""
    table = made_table()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    seen = charted(table, view.group("Chart things"))
    bpy.context.view_layer.update()
    # Straight up at nothing out is 20 parts of 54 along, and the lowest lift asked never clears, so that the edge begins at the second.
    if not np.allclose(on(0.0, 0.0), (LONG * 20 / 54, 0.0)) or not np.allclose(edge(table), [[0.25, 0.1], [0.05, 0.3]]):
        fail("the chart is not to its scale")
    # A quarter of a hip height out is 45 parts of 54 along, and a tenth up 10 of 45.
    if not np.allclose(marks(table)[NOW][0], (LONG * 45 / 54, TALL * 10 / 45)) or not np.allclose(marks(table)["tinamou.run.left.0"][0], (LONG * 40 / 54, TALL * 40 / 45)):
        fail("a dot is not where its numbers put it")
    if any(not seen[0] < at[0] < seen[1] or not seen[2] < at[1] < seen[3] for at, _, _ in marks(table).values()) or len(marks(table)) != 7:
        fail("the chart leaves a swing out")
    why = next(misdrawn(table), None)
    if why:
        fail(f"a sound chart was refused: {why}")
    noticed = {}
    dot, hole = bpy.data.objects[f"mark.{NOW}"], bpy.data.objects["open.alligator.walk.right.0"]
    dot.location.x += 0.05
    bpy.context.view_layer.update()
    noticed["moved_dot"] = next(misdrawn(table), "")
    dot.location.x -= 0.05
    bpy.context.view_layer.update()
    kept = tuple(dot.color)
    dot.color = BLUE
    noticed["other_colour"] = next(misdrawn(table), "")
    dot.color = kept
    bpy.data.objects["clear"].data.vertices[1].co.x += 0.05
    noticed["moved_edge"] = next(misdrawn(table), "")
    bpy.data.objects["clear"].data.vertices[1].co.x -= 0.05
    bpy.data.objects.remove(hole)
    noticed["said_whole"] = next(misdrawn(table), "")
    says = {"moved_dot": f"{NOW}: not where", "other_colour": f"{NOW}: not in its colour", "moved_edge": "the edge", "said_whole": "alligator.walk.right.0: not marked"}
    for what, said in says.items():
        if said not in noticed[what]:
            fail(f"of {what} was said: {noticed[what]}")
    return noticed


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    if args.share is not None:
        share_of(args.blend, args.out, args.share)
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    poses, mended, done = (walks.held(path) for path in (args.poses, args.mended, args.round))
    if str(poses["marked"]) != table["source"]["poses_sha256"] or any(str(held["study_sha256"]) != table["source"]["adult"]["sha256"] for held in (mended, done)):
        fail("the arrays are not the ones the table was made from")
    got = dress.taken(dress.TABLE, dress.WORN, dress.ADULT, dress.POSES, args.study)
    if str(got.held["marked"]) != str(done["marked"]) or got.order != [str(name) for name in poses["segments"]]:
        fail("the skin was hung on other bones than the walk's")
    worn, net = page.rounded_again(got, done)
    if mended["points"].shape != worn.points.shape:
        fail("the mended skin has other points than the skin it was made from")
    spans = {name: slice(*(int(k) for k in poses[f"{name}.stride"])) for name in LOOKS}
    worlds = {name: np.asarray(poses[f"{name}.world"], dtype=np.float64)[span] for name, span in spans.items()}
    if len(worlds[WAS]) != len(worlds[NOW]):
        fail("the two walks' strides are not equally long")
    times, met = walks.times(poses, WAS)[spans[WAS]], {name: np.asarray(poses[f"{name}.feet"]) for name in LOOKS}

    scene = bpy.context.scene
    scene.name = "Pass"
    scene.frame_start, scene.frame_end, scene.render.fps = 1, len(worlds[WAS]), FPS
    dress.outside(scene)
    dress.cleared(got.coats)
    mesh, rest, beside = page.in_hide(got, net)
    mesh = before.reshaped(mesh, mended["points"])
    out = float(poses["out"])
    staged = both(replace(worn, points=mended["points"]), mesh, {name: poses[f"{name}.carried"][span] for name, span in spans.items()}, {name: worn_view.set_out(world, got.order, out) for name, world in worlds.items()}, got.order, lambda _: shift(0.0, 0.0, -UNDER), beside)
    hips = worlds[WAS][:, got.order.index("femur"), 0, 3]
    target, place, lens = SEEN
    seen_from = dress.camera(FRONT, (hips[0] + target[0], *target[1:]), (hips[0] + place[0], *place[1:]), lens)
    for frame, ahead in enumerate(hips):
        seen_from.location.x = float(ahead) + place[0]
        seen_from.keyframe_insert(data_path="location", frame=frame + 1)

    dress.unburdened()
    worn_view.saved_and_opened(args.blend)
    shown = int(met[WAS].argmax())
    checked = sorted({0, shown, len(worlds[WAS]) // 2, len(worlds[WAS]) - 1})
    why = wrong(staged, rest, checked)
    if why:
        fail(f"opened again, {why}")
    args.out.mkdir(parents=True, exist_ok=True)
    pictures = [chart(table, args.out), front(table, met, args.out, shown)]
    if args.publish:
        for picture in pictures:
            dress.as_webp(picture, args.publish / f"{picture.stem}.webp")
    if args.film:
        filmed(table, met, 1 / FPS / float(times[1] - times[0]), args.blend, args.out)
    print(json.dumps({"drawn": [picture.name for picture in pictures], "frame_shown": shown + 1, "checked": [frame + 1 for frame in checked]}))


if __name__ == "__main__":
    main()
