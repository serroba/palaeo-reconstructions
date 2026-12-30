"""Draw a living bird and this project's Tyrannosaurus walking, each over the path its weight takes between its feet: two pictures and, with --film, the walk.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_sway_view.py -- --publish docs/bones/v23 --film

It reads what `tools/bones_sway.py` wrote and works nothing out. Both animals
are drawn with their mass centres equally high, seen from the right. Under
each is its walk from above, drawn so that the feet's two lines are equally
far apart in both: the share of that way the weight covers is then what is
seen. Every bone and mark is keyed, and the saved scene is opened again and
held against the arrays.

The Tyrannosaurus goes at the pace it is filmed at. The bird goes through its
one stride three times meanwhile, slower than it went. `--self-test` stages
two made-up animals and spoils the saved scene, with no deposit. The film
needs ffmpeg, and is drawn by several Blenders at once.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_view as view
import bpy
import numpy as np
from bones import sway
from bones_recorded_view import QUIET, flat
from bones_stand_view import paint
from bones_view import BONE, INK, PALE, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v23" / "sway.json"
SHOWN = ROOT / "build" / "bones" / "v23" / "sway.npz"
OUT = ROOT / "build" / "bones" / "v23"
CREDITS = (
    "Bird: Bishop and others 2021, PLOS Computational Biology, doi:10.1371/journal.pcbi.1008843, CC BY 4.0",
    f"T. rex {view.LEG_CREDIT[0].lower()}{view.LEG_CREDIT[1:]} · not reviewed by a specialist",
)
# How high a mass centre is drawn, how far apart two feet's lines are, and how large the page is, in its own units.
HIGH, APART = 2.2, 0.8
WIDE, TALL = 10.0, 16.3
SIZE = (1080, 1760)
RATE, ROUNDS, AT_ONCE = 24, 3, 4
EXACT = 5e-5
LIT, UNLIT = paint("#c9a227"), paint("#e2dfd6")


@dataclass(frozen=True)
class Place:
    """Where one animal is on the page: the ground under it, the middle of its feet's lines from above, and the colour of its weight."""

    ground: float
    above: float
    colour: tuple[float, float, float, float]
    skin: tuple[str, ...] = ()
    far: tuple[str, ...] = ()


PLACES = {
    "bird": Place(10.55, 9.35, paint("#257de0"), ("Head_neck", "Trunk_wings"), ("L_thigh", "L_crus", "L_pes", "L_digits")),
    "rex": Place(4.05, 2.85, paint("#e8662a"), (), ("femur_L", "tibiotarsus_L", "meta_L", "pes_L")),
    # Two walks of the Tyrannosaurus, for the study after this one.
    "stands": Place(10.55, 9.35, paint("#e8662a"), (), ("femur_L", "tibiotarsus_L", "meta_L", "pes_L")),
    "falls": Place(4.05, 2.85, paint("#0f8f86"), (), ("femur_L", "tibiotarsus_L", "meta_L", "pes_L")),
}
FAR = paint("#aba796")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--shown", type=Path, default=SHOWN, help="what tools/bones_sway.py wrote for this tool")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--part", type=int, help="used by --film: draw one share of the film's frames from the saved scene")
    parser.add_argument("--self-test", action="store_true", help="stage two made-up animals and spoil the saved scene, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def fail(message: str) -> None:
    raise SystemExit(f"bones sway view: {message}")


def animals(held: Mapping[str, Any]) -> dict[str, Place]:
    """The animals the arrays hold, and where each is on the page."""
    return {who: place for who, place in PLACES.items() if f"{who}.parts" in held}


def frames(held: Mapping[str, Any]) -> int:
    """The film is as long as the Tyrannosaurus's walk, unless the arrays say which moment each frame shows."""
    return len(next((held[f"{who}.order"] for who in animals(held) if f"{who}.order" in held), held.get("rex.times", ())))


def moment(held: Mapping[str, Any], who: str, k: int) -> int:
    """Which moment of an animal's own record frame `k` shows, counted from nought. The bird goes round."""
    if f"{who}.order" in held:
        return int(held[f"{who}.order"][k])
    if who == "rex":
        return k
    each = frames(held) // ROUNDS
    return round((k % each) / (each - 1) * (len(held["bird.times"]) - 1))


def slower(held: Mapping[str, Any]) -> float:
    """How many times slower than it went the bird is shown."""
    return (frames(held) // ROUNDS - 1) / RATE / float(held["bird.times"][-1] - held["bird.times"][0])


def sheets(held: Mapping[str, Any], who: str) -> dict[str, np.ndarray]:
    """The matrices from an animal's own axes to the page, as it is seen from the right and from above."""
    place, weight, lines = PLACES[who], held[f"{who}.weight"], held[f"{who}.lines"]
    middle = float(weight[0, sway.AHEAD] + weight[-1, sway.AHEAD]) / 2.0
    tall = HIGH / float(weight[:, sway.UP].mean())
    # From above the feet's lines are equally far apart, unless the arrays say how large a metre is there.
    far = float(held["above"]) if "above" in held else APART / float(lines[0] - lines[1])
    side, above = np.eye(4), np.eye(4)
    # Across the page is ahead, and nearer is to the right.
    side[:3, :3] = tall * np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    side[:3, 3] = [WIDE / 2 - tall * middle, tall * float(lines.mean()), place.ground]
    # Up the page is to the left, and nearer is higher.
    above[:3, :3] = far * np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    above[:3, 3] = [WIDE / 2 - far * middle, 0.0, place.above + far * float(lines.mean())]
    return {"side": side, "above": above}


def on(sheet: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.asarray(points) @ sheet[:3, :3].T + sheet[:3, 3]


def colour_of(who: str, part: str) -> Any:
    place = PLACES[who]
    return PALE if part in place.skin else FAR if part in place.far else BONE


def mesh_of(name: str, points: np.ndarray, faces: Sequence[Sequence[int]]) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(points).tolist(), [], [list(map(int, face)) for face in faces])
    mesh.update()
    return mesh


def ribbon(points: np.ndarray, wide: float) -> tuple[np.ndarray, list[list[int]]]:
    """A flat strip along a path of the page, across and up it."""
    way = np.gradient(points[:, [0, 2]], axis=0)
    long = np.maximum(np.linalg.norm(way, axis=1), 1e-9)
    aside = np.stack([-way[:, 1], np.zeros(len(way)), way[:, 0]], axis=1) / long[:, None] * wide / 2
    count = len(points)
    return np.vstack([points - aside, points + aside]), [[k, k + 1, count + k + 1, count + k] for k in range(count - 1)]


def path_of(held: Mapping[str, Any], who: str) -> np.ndarray:
    """The weight's path from above, with the points at which it stands still left out."""
    points = on(sheets(held, who)["above"], held[f"{who}.weight"])
    kept = [0]
    for k in range(1, len(points)):
        if np.linalg.norm(points[k, [0, 2]] - points[kept[-1], [0, 2]]) > 0.01:
            kept.append(k)
    return points[kept] * [1.0, 0.0, 1.0]


def printed(held: Mapping[str, Any], who: str, k: int) -> np.ndarray:
    """A footprint's corners on the page."""
    outline = held[f"{who}.print.{k}"]
    return on(sheets(held, who)["above"], np.stack([outline[:, 0], np.zeros(len(outline)), outline[:, 1]], axis=1)) + [0.0, 3.0, 0.0]


def marks(held: Mapping[str, Any], who: str, k: int) -> dict[str, tuple[np.ndarray, float]]:
    """Where an animal's three moving marks are in frame `k`, and how tall: its weight, the line down from it, and its weight from above."""
    weight = held[f"{who}.weight"][moment(held, who, k)]
    seen = sheets(held, who)
    here, over = on(seen["side"], weight), on(seen["above"], weight)
    ground = PLACES[who].ground
    return {"weight": (np.array([here[0], -5.0, here[2]]), 1.0), "plumb": (np.array([here[0], -4.0, ground]), float(here[2] - ground)), "over": (np.array([over[0], -5.0, over[2]]), 1.0)}


def down_at(held: Mapping[str, Any], who: str, fall: int, k: int) -> bool:
    _, first, last = held[f"{who}.falls"][fall]
    return bool(first <= moment(held, who, k) <= last)


def stage(held: Mapping[str, Any]) -> None:
    """Both animals and their marks, keyed at every frame."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = view.studio()
    count = frames(held)
    scene.frame_start, scene.frame_end, scene.render.fps = 1, count, RATE
    walk = view.group("Walk")
    for who, place in animals(held).items():
        seen = sheets(held, who)
        for b, part in enumerate(str(name) for name in held[f"{who}.parts"]):
            thing = bpy.data.objects.new(f"{who}.{part}", mesh_of(f"{who}.{part}", held[f"{who}.shape.{part}.points"], held[f"{who}.shape.{part}.faces"]))
            thing.color, thing.rotation_mode = colour_of(who, part), "QUATERNION"
            walk.objects.link(thing)
            for k in range(count):
                where, turn, size = Matrix((seen["side"] @ held[f"{who}.world"][moment(held, who, k), b]).tolist()).decompose()
                # The skin goes behind the leg it covers.
                thing.location, thing.rotation_quaternion, thing.scale = (where[0], where[1] + (20.0 if part in place.skin else 0.0), where[2]), turn, size
                thing.keyframe_insert("location", frame=k + 1)
                thing.keyframe_insert("rotation_quaternion", frame=k + 1)
        for n, line in enumerate(held[f"{who}.lines"]):
            z = on(seen["above"], np.array([0.0, 0.0, line]))[2]
            view.bar(f"{who}.line.{n}", 0.35, WIDE - 0.35, z - 0.012, z + 0.012, 4.0, SOFT, walk)
        view.bar(f"{who}.ground", 0.35, WIDE - 0.35, place.ground - 0.025, place.ground, 5.0, SOFT, walk)
        for n in range(len(held[f"{who}.falls"])):
            corners = printed(held, who, n)
            thing = bpy.data.objects.new(f"{who}.print.{n}", mesh_of(f"{who}.print.{n}", corners, [range(len(corners))]))
            walk.objects.link(thing)
            for k in range(count):
                thing.color = LIT if down_at(held, who, n, k) else UNLIT
                thing.keyframe_insert("color", frame=k + 1)
        thing = bpy.data.objects.new(f"{who}.path", mesh_of(f"{who}.path", *ribbon(path_of(held, who), 0.045)))
        thing.color = place.colour
        walk.objects.link(thing)
        made = {"weight": view.ball(f"{who}.weight", (0, 0, 0), 0.13, place.colour, walk), "plumb": view.bar(f"{who}.plumb", -0.02, 0.02, 0.0, 1.0, 0.0, place.colour, walk), "over": view.ball(f"{who}.over", (0, 0, 0), 0.12, place.colour, walk)}
        for k in range(count):
            for name, (where, tall) in marks(held, who, k).items():
                made[name].location, made[name].scale = where, (1.0, 1.0, tall)
                made[name].keyframe_insert("location", frame=k + 1)
                made[name].keyframe_insert("scale", frame=k + 1)
    bpy.context.view_layer.update()


def found(name: str) -> Any:
    thing = bpy.data.objects.get(name)
    if thing is None:
        fail(f"the saved scene has no {name}")
    return thing


def far(one: Any, two: Any) -> bool:
    """Whether two places of the page are apart, across it or up it."""
    return math.hypot(float(one[0]) - float(two[0]), float(one[2]) - float(two[2])) > EXACT


def unlike(one: Sequence[float], two: Sequence[float]) -> bool:
    return max(abs(float(a) - float(b)) for a, b in zip(one, two, strict=True)) > 1e-4


def held_up(held: Mapping[str, Any], every: Sequence[int]) -> Iterator[str]:
    """What in the open scene is not as the arrays have it, at the frames given."""
    if bpy.context.scene.frame_end != frames(held):
        yield "the scene has not the walk's frames"
    parts = {who: [str(name) for name in held[f"{who}.parts"]] for who in animals(held)}
    wanted = sum(len(parts[who]) + len(held[f"{who}.falls"]) + 7 for who in parts)
    if len([one for one in bpy.data.objects if one.type == "MESH"]) != wanted:
        yield "the scene does not hold as many things as were staged"
    for who, place in animals(held).items():
        for part in parts[who]:
            thing = found(f"{who}.{part}")
            if len(thing.data.vertices) != len(held[f"{who}.shape.{part}.points"]) or len(thing.data.polygons) != len(held[f"{who}.shape.{part}.faces"]):
                yield f"{who}.{part}: not the bone it is named for"
            if unlike(thing.color, colour_of(who, part)):
                yield f"{who}.{part}: not in its colour"
        still = {f"{who}.path": ribbon(path_of(held, who), 0.045)[0], **{f"{who}.print.{n}": printed(held, who, n) for n in range(len(held[f"{who}.falls"]))}}
        for name, corners in still.items():
            thing = found(name)
            if len(thing.data.vertices) != len(corners) or any(far(thing.matrix_world @ one.co, two) for one, two in zip(thing.data.vertices, corners, strict=True)):
                yield f"{name}: not where it was drawn"
        for n, line in enumerate(held[f"{who}.lines"]):
            corners = [found(f"{who}.line.{n}").matrix_world @ one.co for one in found(f"{who}.line.{n}").data.vertices]
            if abs(sum(one[2] for one in corners) / 4 - on(sheets(held, who)["above"], np.array([0.0, 0.0, line]))[2]) > EXACT:
                yield f"{who}.line.{n}: not along the foot's line"
        if any(unlike(found(f"{who}.{name}").color, place.colour) for name in ("path", "weight", "plumb", "over")):
            yield f"{who}: its weight is not in its colour"
    for k in every:
        bpy.context.scene.frame_set(k + 1)
        for who, names in parts.items():
            side, at = sheets(held, who)["side"], moment(held, who, k)
            for b, part in enumerate(names):
                thing, points = found(f"{who}.{part}"), held[f"{who}.shape.{part}.points"]
                if len(thing.data.vertices) != len(points):
                    continue
                world = held[f"{who}.world"][at, b]
                if any(far(thing.matrix_world @ thing.data.vertices[n].co, on(side, world[:3, :3] @ points[n] + world[:3, 3])) for n in (0, len(points) // 3, len(points) - 1)):
                    yield f"{who}.{part}: not where the walk has it in frame {k + 1}"
            for name, (where, tall) in marks(held, who, k).items():
                thing = found(f"{who}.{name}")
                if far(thing.matrix_world.translation, where) or abs(thing.matrix_world.to_scale()[2] - tall) > EXACT:
                    yield f"{who}.{name}: not where the weight is in frame {k + 1}"
            for n in range(len(held[f"{who}.falls"])):
                if unlike(found(f"{who}.print.{n}").color, LIT if down_at(held, who, n, k) else UNLIT):
                    yield f"{who}.print.{n}: not lit as the foot is down in frame {k + 1}"


def as_told(held: Mapping[str, Any], table: Mapping[str, Any]) -> str | None:
    """What of the arrays is not what the table beside them says, or None."""
    for who, name in (("bird", "walk"), ("rex", "rex")):
        told, aside, lines = table["walks"][name], held[f"{who}.weight"][:, sway.RIGHT], held[f"{who}.lines"]
        if abs(float(np.ptp(aside)) - told["sway_m"]) > 1e-5 or abs(float(lines[0] - lines[1]) - told["between_m"]) > 1e-5:
            return f"the {who}'s walk is not the one the table was written with"
    return None


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def reached(share: float) -> str:
    """How far the weight goes toward each foot, in words. A foot's line swivels by some millimetres under a weight that is over it."""
    return "all the way" if abs(share - 1.0) < 0.03 else f"{percent(share)} of the way"


def lettered(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    bird, rex = table["walks"]["walk"], table["walks"]["rex"]
    view.words("A living bird falls from foot to foot.", 0.4, 15.55, 0.44, into)
    view.words("Our T. rex stops over each one.", 0.4, 15.0, 0.44, into)
    for who, told, title, z in (
        ("bird", bird, f"Tinamou, a half-kilogram ground bird · shown {slower(held):.1f} times slower than it went", 14.45),
        ("rex", rex, "T. rex, this project's walk, at the pace it is filmed · pelvis and legs only", 7.75),
    ):
        view.words(title, 0.4, z, 0.235, into, QUIET)
        view.words("The same from above: the path of its weight between its two feet", 0.4, PLACES[who].ground - 0.33, 0.2, into, QUIET)
        view.words(f"Its weight goes {reached(told['share'])} from foot to foot, and makes {percent(told['one_foot']['way'])} of its way ahead on one foot.", 0.4, PLACES[who].above - 1.02, 0.24, into, PLACES[who].colour)
    view.words("Ball: the middle of all its weight. Gold: a foot that is down.", 0.4, 1.12, 0.21, into)
    for n, line in enumerate(CREDITS):
        view.words(line, 0.4, 0.62 - 0.24 * n, 0.155, into, QUIET)


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture: how far the weight goes toward each foot, against how long a step takes."""
    long, tall = 1.35, 5.9
    walk, rex, paces = table["walks"]["walk"], table["walks"]["rex"], table["paces"]
    blue, orange = PLACES["bird"].colour, PLACES["rex"].colour
    view.words("The slower the step, the farther a falling body leans to each foot", -0.75, 7.35, 0.36, into)
    view.words("How far the weight goes from side to side, as a share of the way from one foot's line to the other's.", -0.75, 7.0, 0.2, into, QUIET)
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        z = tall * share
        view.bar("Rule", 0.0, long * 7.4, z - 0.008, z + 0.008, 6.0, INK if not share else paint("#a2a5ac"), into)
        view.words(percent(share), -0.12, z - 0.07, 0.19, into, QUIET, "RIGHT")
    view.words("all the way over each foot", 0.08, tall + 0.09, 0.18, into, QUIET)
    for beat in range(8):
        view.words(str(beat), long * beat, -0.32, 0.19, into, QUIET, "CENTER")
    view.words("How long a step takes, counted in the time the body takes to topple (the square root of its height over gravity)", 0.0, -0.66, 0.19, into, QUIET)

    def curve(low: float, high: float) -> np.ndarray:
        beats = np.linspace(low, high, 160)
        return np.stack([long * beats, np.zeros(160), tall * (1.0 - 1.0 / np.cosh(beats / 2.0))], axis=1)

    ends = sorted((paces["slowest"]["beat"], paces["quickest"]["beat"]))
    for name, points, wide, colour, y in (("curve", curve(0.0, 7.4), 0.05, paint("#8b8f97"), 3.0), ("band", curve(*ends), 0.2, paint("#f6c3a8"), 4.0)):
        thing = bpy.data.objects.new(name, mesh_of(name, *ribbon(points, wide)))
        thing.color, thing.location = colour, (0.0, y, 0.0)
        into.objects.link(thing)
    # The bird, as wide as its two steps differ and as tall as the way called ahead makes a difference.
    x, z = long * walk["beat"], tall * walk["share"]
    apart = [long * walk["beat"] * step / walk["step_s"] for step in walk["steps_s"]]
    view.bar("spread", *apart, z - 0.015, z + 0.015, 1.0, blue, into)
    view.bar("spread", x - 0.015, x + 0.015, z, tall * table["hangs_on"]["ahead_by_the_feet"], 1.0, blue, into)
    view.ball("bird", (x, 0.0, z), 0.13, blue, into)
    view.words(f"The bird, walking: {reached(walk['share'])}", x + 0.45, z - 0.3, 0.22, into)
    view.words("bar across: its two steps differ in length", x + 0.45, z - 0.56, 0.17, into, QUIET)
    view.ball("rex", (long * rex["beat"], 0.0, tall * rex["share"]), 0.13, orange, into)
    view.words(f"Our T. rex as filmed: {reached(rex['share'])}", long * rex["beat"] + 0.1, tall + 0.36, 0.22, into, INK, "RIGHT")
    likely = paces["likeliest"]
    view.ball("likely", (long * likely["beat"], 0.0, tall * likely["share"]), 0.1, paint("#f0a37c"), into)
    view.words("T. rex at the walking pace others work", long * likely["beat"] + 0.55, tall * likely["share"] - 0.12, 0.2, into)
    view.words(f"out from its tail: {percent(likely['share'])}, or {percent(paces['quickest']['share'])} to {percent(paces['slowest']['share'])}", long * likely["beat"] + 0.55, tall * likely["share"] - 0.38, 0.2, into)
    view.words("Grey curve: a body that only falls from foot to foot, 1 - 1 / cosh(half the step). Nothing in it is fitted.", -0.75, -1.12, 0.19, into)
    view.words("One bird, one stride. The curve was picked after the bird's number was seen. The bird's run is no test: its feet fall in one line.", -0.75, -1.4, 0.17, into)
    view.words(CREDITS[0], -0.75, -1.75, 0.125, into, QUIET)
    view.words("T. rex's pace: van Bijlert, van Soest and Schulp 2021, doi:10.1098/rsos.201441 · not reviewed by a specialist", -0.75, -1.94, 0.125, into, QUIET)
    return (-1.0, 10.45, -2.15, 7.95)


def camera() -> Any:
    return view.side_camera("Page", 0.0, WIDE, 0.0, TALL, *SIZE)


def drawn(out: Path, part: int) -> None:
    """One share of the film's frames, from the saved scene that is open."""
    scene = bpy.context.scene
    folder = out / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    view.only(*(bpy.data.collections[name] for name in ("Walk", "Words")))
    scene.camera, scene.display.render_aa = bpy.data.objects["Page"], "8"
    scene.render.resolution_x, scene.render.resolution_y = SIZE
    scene.render.image_settings.file_format = "PNG"
    for k in range(part, scene.frame_end, AT_ONCE):
        scene.frame_set(k + 1)
        scene.render.filepath = str(folder / f"{k + 1:04d}.png")
        bpy.ops.render.render(write_still=True)


def filmed(out: Path, count: int, script: str = __file__, name: str = "sway.mp4") -> Path:
    """The film, its frames shared out among several Blenders that run a tool with `--part`."""
    folder, path = out / "frames", out / name
    for old in folder.glob("*.png"):
        old.unlink()
    asked = [bpy.app.binary_path, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", str(Path(script).resolve()), "--", "--out", str(out), "--part"]
    running = [subprocess.Popen([*asked, str(part)], stdout=subprocess.DEVNULL) for part in range(AT_ONCE)]
    codes = [one.wait() for one in running]
    if any(codes) or len(list(folder.glob("*.png"))) != count:
        fail("a part of the film was not drawn")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(RATE), "-start_number", "1", "-i", str(folder / "%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "19", str(path)],
        check=True,
    )
    return path


def shown_at(held: Mapping[str, Any]) -> int:
    """The frame that is printed: both animals on one foot, and the bird's weight as far ahead of its foot as it gets."""
    best, most = 0, -math.inf
    for k in range(frames(held)):
        at = {who: moment(held, who, k) for who in animals(held)}
        if all(held[f"{who}.down"][one].sum() == 1 for who, one in at.items()):
            fall = next(n for n in range(len(held["bird.falls"])) if down_at(held, "bird", n, k))
            ahead = float(held["bird.weight"][at["bird"], sway.AHEAD] - held[f"bird.print.{fall}"][:, 0].mean())
            if ahead > most + 1e-12:
                best, most = k, ahead
    return best


# The self-test's made-up animals.


def made() -> dict[str, Any]:
    """Two animals of boxes: one that goes two steps in seven moments, and one that goes nine."""
    square = np.array([[x, y, z] for x in (0.0, 0.3) for y in (-0.1, 0.1) for z in (-0.1, 0.15)])
    sides = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    parts = {"bird": ("Pelvis", "Trunk_wings", "R_thigh", "L_thigh"), "rex": ("femur", "femur_L", "pubis3")}
    out: dict[str, Any] = {}
    for who, count, size, lines in (("bird", 7, 0.1, (0.04, 0.01)), ("rex", 9, 2.0, (0.1, -0.5))):
        out[f"{who}.parts"], out[f"{who}.times"], out[f"{who}.lines"] = np.array(parts[who]), np.arange(count) * 0.25, np.array(lines)
        world = np.tile(np.eye(4), (count, len(parts[who]), 1, 1))
        for k in range(count):
            for b in range(len(parts[who])):
                world[k, b] = np.array(Matrix.Translation((size * 0.2 * k, size * (1 + 0.1 * b), sum(lines) / 2)) @ Matrix.Rotation(0.2 * k + b, 4, (0.2, 0.3, 1.0)))
        out[f"{who}.world"] = world
        for b, part in enumerate(parts[who]):
            out[f"{who}.shape.{part}.points"], out[f"{who}.shape.{part}.faces"] = square * size * (1 + 0.1 * b), sides
        aside = np.interp(np.arange(count), [0, count // 2, count - 1], [lines[0], lines[1], lines[0]])
        out[f"{who}.weight"] = np.stack([size * 0.2 * np.arange(count), size * (1.0 + 0.01 * np.arange(count)), aside], axis=1)
        out[f"{who}.down"] = np.array([[k <= count // 2, k >= count // 2] for k in range(count)])
        out[f"{who}.falls"] = np.array([[0, 0, count // 2], [1, count // 2, count - 1]])
        for n, line in enumerate(lines):
            out[f"{who}.print.{n}"] = np.array([[0.0, line - 0.1 * size], [0.4 * size, line - 0.1 * size], [0.5 * size, line], [0.0, line + 0.1 * size]]) + [n * size * 0.8, 0.0]
    return out


def self_test() -> None:
    """Stage the made-up animals, see the saved scene held up, and see each spoiled scene noticed."""
    held = made()

    def keyed(name: str, path: str, value: Callable[[Any], Any]) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(name)
            bpy.context.scene.frame_set(3)
            setattr(thing, path, value(getattr(thing, path).copy() if hasattr(getattr(thing, path), "copy") else tuple(getattr(thing, path))))
            thing.keyframe_insert(path, frame=3)

        return spoil

    def moved(part: int, by: float) -> Callable[[Any], Any]:
        return lambda place: [float(one) + (by if n == part else 0.0) for n, one in enumerate(place)]

    def painted(name: str, colour: Any) -> Callable[[], None]:
        return lambda: setattr(found(name), "color", colour)

    def swapped(name: str, other: str) -> Callable[[], None]:
        return lambda: setattr(found(name), "data", found(other).data)

    def bent(name: str, axis: int) -> Callable[[], None]:
        def spoil() -> None:
            found(name).data.vertices[1].co[axis] += 0.02

        return spoil

    def holed() -> None:
        thing = found("bird.R_thigh")
        thing.data = mesh_of("Holed", np.array([list(one.co) for one in thing.data.vertices]), [list(one.vertices) for one in thing.data.polygons][1:])

    def loose() -> None:
        found("bird.R_thigh").data.vertices.add(1)

    def another() -> None:
        bpy.context.scene.collection.objects.link(bpy.data.objects.new("stray", found("rex.femur").data))

    spoiled: dict[str, tuple[Callable[[], None] | None, str | None]] = {
        "as staged": (None, None),
        "a bone moved at one frame": (keyed("rex.femur", "location", moved(0, 0.01)), "rex.femur: not where the walk has it in frame 3"),
        "a bone turned at one frame": (keyed("bird.R_thigh", "rotation_quaternion", moved(1, 0.05)), "bird.R_thigh: not where the walk has it in frame 3"),
        "a weight off at one frame": (keyed("bird.weight", "location", moved(2, 0.01)), "bird.weight: not where the weight is in frame 3"),
        "a weight from above off": (keyed("rex.over", "location", moved(2, 0.01)), "rex.over: not where the weight is in frame 3"),
        "a line from the weight too short": (keyed("rex.plumb", "scale", moved(2, -0.1)), "rex.plumb: not where the weight is in frame 3"),
        "a footprint lit too long": (keyed("rex.print.1", "color", lambda _: LIT), "rex.print.1: not lit as the foot is down in frame 3"),
        "a footprint moved": (bent("bird.print.0", 0), "bird.print.0: not where it was drawn"),
        "a path bent": (bent("rex.path", 2), "rex.path: not where it was drawn"),
        "a foot's line off": (bent("bird.line.1", 2), "bird.line.1: not along the foot's line"),
        "a weight in the other's colour": (painted("bird.path", PLACES["rex"].colour), "bird: its weight is not in its colour"),
        "a far leg as light as the near one": (painted("rex.femur_L", BONE), "rex.femur_L: not in its colour"),
        "a bone in another's place": (swapped("rex.femur", "bird.path"), "rex.femur: not the bone"),
        "a face gone from a bone": (holed, "bird.R_thigh: not the bone"),
        "a loose corner on a bone": (loose, "bird.R_thigh: not the bone"),
        "a thing too many": (another, "as many things"),
        "a frame too few": (lambda: setattr(bpy.context.scene, "frame_end", 8), "the walk's frames"),
        "a bone gone": (lambda: bpy.data.objects.remove(found("bird.Pelvis"), do_unlink=True), "has no bird.Pelvis"),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "made.blend")
        stage(held)
        bpy.ops.wm.save_as_mainfile(filepath=path)
        for said, (spoil, wanted) in spoiled.items():
            bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
            if spoil is not None:
                spoil()
                bpy.context.view_layer.update()
            try:
                faults = list(held_up(held, range(frames(held))))
            except SystemExit as stopped:
                faults = [str(stopped)]
            if wanted is None and faults:
                fail(f"self-test: the scene {said} is not held up: {faults[0]}")
            if wanted is not None and not any(wanted in fault for fault in faults):
                fail(f"self-test: {said}, and it was not noticed: {faults[:2]}")
    # The staging and the check above share the page's own sums, so those are asked another way.
    whys = {
        "the bird does not go round": [moment(held, "bird", k) for k in range(9)] != [0, 3, 6] * 3 or [moment(held, "rex", k) for k in range(9)] != list(range(9)),
        "the bird is not as slow as it is told": abs(slower(held) - (2 / RATE) / 1.5) > 1e-9,
        "all the way is not told as that": [reached(1.017), reached(0.37)] != ["all the way", "37% of the way"],
        "the frame printed is not one with each on one foot": any(held[f"{who}.down"][moment(held, who, shown_at(held))].sum() != 1 for who in animals(held)),
    }
    for who, place in animals(held).items():
        seen, lines, weight = sheets(held, who), held[f"{who}.lines"], held[f"{who}.weight"]
        right, left = (on(seen["above"], np.array([0.0, 0.0, line])) for line in lines)
        whys[f"the {who}'s right foot is not below its left from above, {APART} away"] = abs(left[2] - right[2] - APART) > 1e-9 or abs(left[2] + right[2] - 2 * place.above) > 1e-9
        high = on(seen["side"], np.array([0.0, float(weight[:, 1].mean()), float(sum(lines)) / 2]))
        whys[f"the {who} is not as tall as it is told"] = abs(high[2] - place.ground - HIGH) > 1e-9 or abs(high[1]) > 1e-9
        ends = [on(sheet, weight[k])[0] for sheet in seen.values() for k in (0, -1)]
        whys[f"the {who} does not go from left to right about the page's middle"] = abs(ends[0] + ends[1] - WIDE) > 1e-9 or abs(ends[2] + ends[3] - WIDE) > 1e-9 or not ends[0] < ends[1]
        whys[f"the {who}'s right side is not the nearer"] = on(seen["side"], np.array([0.0, 0.0, 1.0]))[1] >= on(seen["side"], np.zeros(3))[1]
        table = {"walks": {"walk" if who == "bird" else who: {"sway_m": 0.0, "between_m": 0.0} for who in animals(held)}}
    whys["another walk's table is taken"] = as_told(held, table) is None
    for name in (one for one, wrong in whys.items() if wrong):
        fail(f"self-test: {name}")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoiled) - 1, "blender": bpy.app.version_string}))


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    path = args.out / "sway.blend"
    if args.part is not None:
        bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
        drawn(args.out, args.part)
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    with np.load(args.shown, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    why = as_told(held, table)
    if why:
        fail(why)
    args.out.mkdir(parents=True, exist_ok=True)
    stage(held)
    lettered(table, held, view.group("Words"))
    camera()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    faults = list(held_up(held, range(frames(held))))
    if faults:
        fail(f"{len(faults)} faults in the saved scene, the first: {faults[0]}")
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    best = shown_at(held)
    bpy.context.scene.frame_set(best + 1)
    view.only(*(bpy.data.collections[name] for name in ("Walk", "Words")))
    view.draw(views / "walk.png", bpy.data.objects["Page"], *SIZE, args.publish / "walk.webp" if args.publish else None)
    chart = view.group("Chart")
    flat(chart, charted(table, chart), views / "pace.png", args.publish / "pace.webp" if args.publish else None)
    said = {"scene": str(path), "frame": best + 1, "pictures": [str(views / "walk.png"), str(views / "pace.png")]}
    if args.film:
        said["film"] = str(filmed(args.out, frames(held)))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
