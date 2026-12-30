"""Draw a scanned alligator walking on four legs, with its shoulders sliding and with them still: two pictures and, with --film, the walk.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_four_view.py -- --publish docs/bones/v37 --film

It reads what `tools/bones_four.py` wrote, and nothing is worked out here.
Each moment of one stride is keyed as a frame. The scene is saved, opened
again and every bone held against the arrays.

The second picture is how much of the body's way over a planted hand each
living alligator's shoulder and elbow made.

`--self-test` stages made-up boxes, spoils the saved scene and the chart and
looks whether it is noticed, with no deposit. The film needs ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_view import BONE, INK, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v37" / "four.json"
OUT = ROOT / "build" / "bones" / "v37"
WALK = OUT / "walk.npz"
SLIDING, STILL = "sliding", "still"
WAYS = {SLIDING: (paint("#e8662a"), "Shoulders that slide"), STILL: (paint("#257de0"), "Shoulders that stand still")}
SIDES = ("right", "left")
LIMBS = ("blade", "RHumerus", "RForearm", "hand", "RFemur", "RTibFib", "foot", "toes")
FRONT = LIMBS[:4]
# What is fixed to the trunk, and goes with it.
TRUNK = ("trunk", "neck", "skull.left", "skull.right", "tail")
# The bones that begin at a joint, in the order the joints are told in.
BEGINS = ("RHumerus", "RForearm", "hand", "RFemur", "RTibFib", "foot")
FAR = paint("#a9a294")
# The page is in decimetres of the animal: where the right hip is over the ground in each picture of it, and how much larger the front leg by itself is drawn.
WHOLE = {SLIDING: (0.0, 7.0), STILL: (0.0, 4.2)}
NEAR, LARGER = {SLIDING: (-7.6, 0.55), STILL: (-2.35, 0.55)}, 1.75
BOX = (-6.15, 5.05, -1.35, 10.15)
LEFT = -5.9
MILLIMETRES = 0.01
EXACT = 5e-5
DRAWN = 6
FILM, SHEETS = (1080, 1108), (1440, 1478)
PACE = (24, 6)
GRID = paint("#c9cbcf")
CREDIT = "Bones: Macaulay and others 2023, CC BY 4.0 · Walk: Iijima and others 2021 and 2025, figshare 16669747 and 28485011, CC BY 4.0"
OWN = "Made up from the middle of seven other alligators' steps, not a recording of this one · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--walk", type=Path, default=WALK, help="the walk tools/bones_four.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and the chart, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The walk.


def things(held: Mapping[str, Any]) -> Iterator[tuple[str, str, str, str, bool]]:
    """Every bone on the page: its name, the way it is walked, whose place it takes, its shape, and whether it is in the large picture."""
    for way in WAYS:
        for shape in TRUNK:
            if f"shape.{shape}.points" in held:
                yield f"{way}.{shape}", way, "trunk", shape, False
        for side in SIDES:
            for shape in LIMBS:
                yield f"{way}.{side}.{shape}", way, f"{side}.{shape}", shape, False
        for shape in FRONT:
            yield f"{way}.near.{shape}", way, f"right.{shape}", shape, True


def corners(held: Mapping[str, Any], shape: str, left: bool) -> Any:
    """A shape's corners. A left bone is the right one seen in a mirror."""
    return held[f"shape.{shape}.points"] * ([1.0, 1.0, -1.0] if left else 1.0)


def onto(held: Mapping[str, Any], way: str, near: bool, k: int) -> Any:
    """The matrix from the ground's axes, ahead, up and to the right in millimetres, to a place on the page, going along with the body."""
    count = len(held[f"{way}.trunk"])
    size = MILLIMETRES * (LARGER if near else 1.0)
    at = NEAR[way] if near else WHOLE[way]
    out = np.eye(4)
    out[:3, :3] = step.LAID["side"] * size
    out[:3, 3] = [at[0] - size * float(held["stride"]) * k / count, 0.0, at[1]]
    return out


def colour_of(name: str) -> Any:
    way, side, *_ = name.split(".")
    if name.endswith("blade") and side != "left":
        return WAYS[way][0]
    return FAR if side == "left" else BONE


def stage(held: Mapping[str, Any]) -> None:
    """Every bone on the page, keyed at every moment of the stride."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, group = bpy.context.scene, view.group("Bones")
    meshes = {}
    for name, way, place, shape, near in things(held):
        left = place.startswith("left")
        if (shape, left) not in meshes:
            mesh = bpy.data.meshes.new(f"{'left' if left else 'right'}.{shape}")
            faces = held[f"shape.{shape}.faces"]
            mesh.from_pydata(corners(held, shape, left).tolist(), [], (faces[:, ::-1] if left else faces).tolist())
            meshes[shape, left] = mesh
        thing = bpy.data.objects.new(name, meshes[shape, left])
        thing.color, thing.rotation_mode = colour_of(name), "QUATERNION"
        group.objects.link(thing)
        worlds = held[f"{way}.{place}"]
        for k in range(len(worlds)):
            thing.location, thing.rotation_quaternion, thing.scale = Matrix((onto(held, way, near, k) @ worlds[k]).tolist()).decompose()
            for path in ("location", "rotation_quaternion"):
                thing.keyframe_insert(path, frame=k + 1)
    scene.frame_start, scene.frame_end = 1, len(held[f"{SLIDING}.trunk"])
    bpy.context.view_layer.update()


def apart(there: Any, wanted: Any) -> bool:
    return math.dist(there, wanted) > EXACT


def held_up(held: Mapping[str, Any]) -> tuple[list[str], int]:
    """What in the open scene is not as the arrays have it, over every moment, and how many places were looked at."""
    faults: list[str] = []
    looked = 0
    wanted = list(things(held))
    if len([one for one in bpy.data.objects if one.type == "MESH"]) != len(wanted):
        faults.append("the scene does not hold as many bones as were staged")
    there = {}
    for name, _, place, shape, _ in wanted:
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        points = corners(held, shape, place.startswith("left"))
        if len(thing.data.vertices) != len(points) or len(thing.data.polygons) != len(held[f"shape.{shape}.faces"]):
            faults.append(f"{name}: not the bone it is named for, corner for corner")
            continue
        if max(abs(float(one) - float(two)) for one, two in zip(thing.color, colour_of(name), strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        there[name] = (thing, points)
    for k in range(len(held[f"{SLIDING}.trunk"])):
        bpy.context.scene.frame_set(k + 1)
        for name, way, place, shape, near in wanted:
            if name not in there:
                continue
            thing, points = there[name]
            sheet, world = onto(held, way, near, k), held[f"{way}.{place}"][k]
            marks = [(thing.matrix_world @ thing.data.vertices[n].co, world[:3, :3] @ points[n] + world[:3, 3]) for n in (0, len(points) // 3, len(points) - 1)]
            if shape in BEGINS:
                # The joints came by another way than the bones' own places.
                marks.append((thing.matrix_world.translation, held[f"{way}.joints"][SIDES.index(place.split(".")[0]), k, BEGINS.index(shape)]))
            looked += len(marks)
            if any(apart(at, sheet[:3, :3] @ mark + sheet[:3, 3]) for at, mark in marks):
                faults.append(f"{name}: not where the walk puts it at moment {k + 1}")
    return faults, looked


def saved(held: Mapping[str, Any], path: Path) -> int:
    """Stage the walk, save it, open it again with scripts off and hold every bone against the arrays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stage(held)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    faults, looked = held_up(held)
    if faults:
        raise SystemExit(f"bones four view: {len(faults)} faults in the saved scene, the first: {faults[0]}")
    return looked


def down_since(held: Mapping[str, Any], way: str) -> list[tuple[int, float]]:
    """For each moment the right hand is down, the moment and where along the ground its wrist was when it came down."""
    down = held[f"{way}.down"][0, :, 0]
    ahead = held[f"{way}.joints"][0, :, 2, 0]
    count = len(down)
    first = int(np.flatnonzero(down & ~np.roll(down, 1))[0])
    # The end of a time down that runs over the end of the stride is told at the stride's start.
    return [((first + n) % count, float(ahead[first]) - float(held["stride"]) * ((first + n) // count)) for n in range(int(down.sum()))]


def as_told(told: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse a walk whose hands do not slip as far as the table drawn beside it says."""
    if abs(float(held["stride"]) - told["stride"]["taken"]) > 0.1:
        raise SystemExit("bones four view: the walk is not the one the table was written with")
    for way in WAYS:
        gone = [float(held[f"{way}.joints"][0, k, 2, 0]) - at for k, at in down_since(held, way)]
        if abs(max(gone) - min(gone) - told["slips"][way]) > 0.1:
            raise SystemExit(f"bones four view: a planted hand of the {way} walk does not slip as far as the table says")


def marks(held: Mapping[str, Any], k: int, into: Any) -> None:
    """Marks a tenth of a metre apart still on the ground, and where the right hand's wrist came down while it is down."""
    for way in WAYS:
        for near, (low, high) in ((False, (-5.9, 4.8)), (True, (LEFT if way == SLIDING else -0.6, -0.8 if way == SLIDING else 4.8))):
            sheet = onto(held, way, near, k)
            size, z = sheet[0, 0], sheet[2, 3]
            for n in range(-12, 20):
                x = sheet[0, 3] + size * 100.0 * n
                if low < x < high:
                    view.bar("Mark", x - 0.012, x + 0.012, z - 0.13, z, 29.0, SOFT, into)
            for moment, at in down_since(held, way):
                x = sheet[0, 3] + size * at
                if moment == k and near:
                    view.bar("Print", x - 0.03, x + 0.03, z - 0.3, z + 1.05, 28.0, WAYS[way][0], into)


def lettered(told: Mapping[str, Any], into: Any) -> None:
    """The words that stay through the film."""
    view.words("An alligator's shoulders have to slide", LEFT, 9.6, 0.5, into)
    view.words("The same scanned skeleton and the same walk, twice. Each planted hand is asked to stay where it is.", LEFT, 9.25, 0.21, into, SOFT)
    for way, (colour, said) in WAYS.items():
        z = WHOLE[way][1]
        view.words(said, LEFT, z + 1.65, 0.3, into, colour)
        view.bar("Ground", LEFT, 4.8, z - 0.02, z, 30.0, SOFT, into)
        x = LEFT if way == SLIDING else -0.6
        view.bar("Ground", x, x + (5.1 if way == SLIDING else 5.4), NEAR[way][1] - 0.02, NEAR[way][1], 30.0, SOFT, into)
        slip = told["slips"][way]
        view.words("the hand stays on its mark" if slip < 0.5 else f"the hand slips {slip:.0f} mm off its mark", x, 3.1, 0.24, into, colour)
    view.words("The right front leg, larger. The upright mark is where the wrist was when the hand came down.", LEFT, -0.1, 0.2, into)
    view.words("Supposed: when the front feet land after the back ones, how feet swing, an even pace, and a back and tail that stay straight.", LEFT, -0.45, 0.2, into)
    view.words(CREDIT, LEFT, -0.85, 0.145, into, SOFT)
    view.words(OWN, LEFT, -1.08, 0.145, into, SOFT)


def filmed(held: Mapping[str, Any], path: Path, shown: tuple[Any, ...]) -> Path:
    """One stride drawn once and played over and over."""
    scene = bpy.context.scene
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    ground = view.group("Marks")
    scene.display.render_aa = "8"
    width, high = FILM
    scene.camera = view.side_camera("Film", *BOX, width, high)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = width, high
    for k in range(len(held[f"{SLIDING}.trunk"])):
        scene.frame_set(k + 1)
        for thing in list(ground.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        marks(held, k, ground)
        view.only(*shown, ground)
        scene.render.filepath = str(folder / f"{k + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    rate, times = PACE
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-stream_loop", str(times - 1), "-framerate", str(rate), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The chart: a column for each animal, the lightest first.
RISE, APART = 5.0, 1.15
OURS, XRAY, PALER = WAYS[SLIDING][0], INK, paint("#9aa0a9")
SHEET = (-1.0, 9.2)


def spots(table: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """Every dot of the chart."""
    animals = table["share"]["animals"]
    return {f"dot.{name}": (APART * (n + 0.5), RISE * animals[name]) for n, name in enumerate(sorted(animals, key=lambda one: float(table["weights"][one])))}


def spans(table: Mapping[str, Any]) -> dict[str, tuple[float, float, float]]:
    """The bar behind every dot, from the least its share is to the most."""
    return {f"span.{name[4:]}": (x, *(RISE * one for one in table["share"]["spans"][name[4:]])) for name, (x, _) in spots(table).items()}


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, wide = -0.75, APART * len(table["share"]["animals"])
    view.words("The arm makes about three quarters of a front step", left, RISE + 1.0, 0.36, into)
    view.words("What share of the body's way over a planted hand the shoulder joint and the elbow make", left, RISE + 0.68, 0.18, into, QUIET)
    for n in range(6):
        z = RISE * 0.2 * n
        view.bar("Rule", 0.0, wide, z - 0.008, z + 0.008, 6.0, GRID if n else INK, into)
        view.words(f"{20 * n}%" if n else "0", -0.12, z - 0.06, 0.17, into, QUIET, "RIGHT")
    z = RISE * table["xray"]["share"]
    view.bar("xray", 0.0, wide, z - 0.02, z + 0.02, 3.0, XRAY, into)
    view.words(f"The line is X-ray films of other alligators: {100 * table['xray']['share']:.0f}%", 0.0, RISE * 0.86, 0.18, into)
    view.words(f"Each dot is one living alligator, from markers on its skin. The middle one: {100 * table['share']['middle']:.0f}%", 0.0, RISE * 0.5, 0.18, into)
    view.words("A bar is what it could be, by where the step is taken to begin and to end.", 0.0, RISE * 0.5 - 0.3, 0.18, into)
    for name, (x, low, high) in spans(table).items():
        view.bar(name, x - 0.05, x + 0.05, low, high, 2.0, PALER, into)
    for (name, (x, z)), weight in zip(spots(table).items(), sorted(float(table["weights"][one]) for one in table["share"]["animals"]), strict=True):
        view.ball(name, (x, 0.0, z), 0.13, OURS, into)
        view.words(f"{weight:.2f}" if weight < 1 else f"{weight:.1f}", x, -0.32, 0.17, into, QUIET, "CENTER")
    view.words("each alligator's weight in kilograms", 0.5 * wide, -0.65, 0.17, into, QUIET, "CENTER")
    view.words("The rest is made by what carries the shoulder: the backbone, the breastbone and the coracoid.", left, -1.05, 0.17, into)
    view.words("Iijima and others 2021, figshare 16669747, CC BY 4.0 · X-ray films: Baier and others 2018, doi:10.1242/jeb.186791, its abstract", left, -1.33, 0.11, into, QUIET)
    view.words("Not reviewed by a specialist", left, -1.52, 0.11, into, QUIET)
    return (*SHEET, -1.75, RISE + 1.55)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table."""
    faults = []
    wide = APART * len(table["share"]["animals"])
    wanted = {name: (x, z, 0.26, 0.26, OURS) for name, (x, z) in spots(table).items()} | {"xray": (0.5 * wide, RISE * table["xray"]["share"], wide, 0.04, XRAY)}
    wanted |= {name: (x, 0.5 * (low + high), 0.1, high - low, PALER) for name, (x, low, high) in spans(table).items()}
    for name, (x, z, across, tall, colour) in wanted.items():
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        at = np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]
        middle = 0.5 * (at.min(axis=0) + at.max(axis=0))
        if math.hypot(middle[0] - x, middle[1] - z) > 1e-3 or abs(float(np.ptp(at[:, 0])) - across) > 0.02 or abs(float(np.ptp(at[:, 1])) - tall) > 0.02:
            faults.append(f"{name}: not at its place")
        if max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        if not 0.0 <= z - 0.5 * tall <= z + 0.5 * tall <= RISE:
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


# The self-test.


def made() -> dict[str, Any]:
    """Four moments of a made-up walk of boxes, a stride of 100 long. The still walk's hand goes along with the body."""
    box = np.array([[x, y, z] for x in (0.0, 9.0) for y in (0.0, 5.0) for z in (0.0, 2.0)])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6]])
    held: dict[str, Any] = {"stride": np.array(100.0)}
    for n, shape in enumerate((*TRUNK, *LIMBS)):
        held[f"shape.{shape}.points"], held[f"shape.{shape}.faces"] = np.vstack([box * (1.0 + 0.1 * n), np.full((n + 1, 3), float(n))]), faces
    for way in WAYS:
        worlds = np.tile(np.eye(4), (4, 1, 1))
        worlds[:, 0, 3], worlds[:, 1, 3] = 25.0 * np.arange(4), 60.0
        held[f"{way}.trunk"] = worlds
        joints = np.zeros((2, 4, 6, 3))
        down = np.array([True, False, True, True])
        for s, side in enumerate(SIDES):
            for n, shape in enumerate(LIMBS):
                c, by = math.cos(0.2 * n), math.sin(0.2 * n)
                world = worlds.copy()
                world[:, :3, :3] = [[c, -by, 0.0], [by, c, 0.0], [0.0, 0.0, 1.0]]
                world[:, :3, 3] += [10.0 * n, -6.0 * n, 20.0 * (1 - 2 * s)]
                if shape == "hand" and way == SLIDING:
                    # Planted at the third moment, still there at the fourth and, a stride on, at the first.
                    world[:, 0, 3] = [-20.0, 30.0, 80.0, 80.0]
                held[f"{way}.{side}.{shape}"] = world
                order = ("RHumerus", "RForearm", "hand", "RFemur", "RTibFib", "foot")
                if shape in order:
                    joints[s, :, order.index(shape)] = world[:, :3, 3]
        held[f"{way}.joints"], held[f"{way}.down"] = joints, np.stack([np.stack([down, down], axis=1)] * 2)
    return held


def tested() -> dict[str, int]:
    """The made-up walk and a made-up chart, whole and spoiled."""

    def thing(name: str) -> Any:
        # Asked for each time, since what is held of one scene is gone with it.
        return bpy.data.objects[name]

    def nudged(name: str, path: str, part: int, by: float) -> None:
        one = thing(name)
        bpy.context.scene.frame_set(2)
        getattr(one, path)[part] += by
        one.keyframe_insert(path, frame=2)

    def stretched(name: str, way: int, by: float) -> None:
        """A thing made longer one way about its own middle."""
        one = thing(name)

        def middle() -> float:
            at = [(one.matrix_world @ corner.co)[way] for corner in one.data.vertices]
            return 0.5 * (min(at) + max(at))

        was = middle()
        one.scale[way] *= by
        bpy.context.view_layer.update()
        one.location[way] += was - middle()

    def swapped(name: str, other: str) -> None:
        thing(name).data = thing(other).data

    held = made()
    told = {"stride": {"taken": 100.0}, "slips": {SLIDING: 0.0, STILL: 50.0}}
    as_told(told, held)
    for wrong in (told | {"stride": {"taken": 101.0}}, told | {"slips": {SLIDING: 1.0, STILL: 50.0}}, told | {"slips": {SLIDING: 0.0, STILL: 48.0}}):
        try:
            as_told(wrong, held)
        except SystemExit:
            continue
        raise SystemExit("bones four view self-test: a walk that is not as told, and it was not noticed")
    # Each way: five pieces of the trunk, eight bones of each of two sides and four again. At four moments, three corners of each, and a joint for six bones a side and three of the four.
    places = 2 * 4 * ((5 + 16 + 4) * 3 + 12 + 3)
    spoils: dict[str, Callable[[], None]] = {
        "a bone moved": lambda: nudged("sliding.right.hand", "location", 0, 0.01),
        "a bone raised": lambda: nudged("still.near.RHumerus", "location", 2, 0.01),
        "a bone turned": lambda: nudged("still.left.RFemur", "rotation_quaternion", 2, 0.05),
        "the trunk moved": lambda: nudged("sliding.tail", "location", 0, 0.01),
        "a bone gone": lambda: bpy.data.objects.remove(thing("sliding.left.toes"), do_unlink=True),
        "a bone in another's colour": lambda: setattr(thing("still.right.blade"), "color", WAYS[SLIDING][0]),
        "a left bone in a right one's colour": lambda: setattr(thing("still.left.foot"), "color", BONE),
        "a bone in place of another": lambda: swapped("sliding.right.RFemur", "sliding.right.RTibFib"),
        "a right bone in place of a left one": lambda: swapped("sliding.left.RFemur", "sliding.right.RFemur"),
        "one bone more": lambda: bpy.context.scene.collection.objects.link(thing("still.neck").copy()),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "walk.blend"
        if saved(held, path) != places:
            raise SystemExit("bones four view self-test: not every place was looked at")
        for said, spoil in spoils.items():
            bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
            spoil()
            faults = held_up(held)[0]
            wanted = {"a bone gone": "no sliding.left.toes", "a bone in place of another": "sliding.right.RFemur: not the bone it is named for, corner for corner"}.get(said)
            if not faults or (wanted and wanted not in faults):
                raise SystemExit(f"bones four view self-test: {said}, and it was not noticed")
    # A hand at 80 of the ground at the third moment, when the body has gone 50, a hundredth as large on the page.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    stage(held)
    bpy.context.scene.frame_set(3)
    at = thing("sliding.right.hand").matrix_world.translation
    if math.hypot(at.x - 0.3, at.z - (WHOLE[SLIDING][1] + 0.42)) > 1e-4:
        raise SystemExit(f"bones four view self-test: the hand is at {at.x:.4f}, {at.z:.4f} on the page")
    table = {"share": {"middle": 0.6, "animals": {"a": 0.5, "b": 0.7}, "spans": {"a": [0.4, 0.6], "b": [0.7, 0.8]}}, "xray": {"share": 0.71}, "weights": {"a": 2.0, "b": 0.3}}
    fresh(table)
    if misdrawn(table):
        raise SystemExit(f"bones four view self-test: the chart is not as its table: {misdrawn(table)[0]}")
    at = thing("dot.a").matrix_world.translation
    if math.hypot(at.x - 1.725, at.z - 2.5) > 1e-4:
        raise SystemExit(f"bones four view self-test: a dot is at {at.x:.4f}, {at.z:.4f} on the chart")
    chart: dict[str, Callable[[], None]] = {
        "a dot moved": lambda: setattr(thing("dot.a").location, "z", 2.6),
        "a dot in another colour": lambda: setattr(thing("dot.b"), "color", INK),
        "a dot gone": lambda: bpy.data.objects.remove(thing("dot.b"), do_unlink=True),
        "a bar moved": lambda: setattr(thing("span.a").location, "z", thing("span.a").location.z + 0.05),
        "a bar too long": lambda: stretched("span.b", 2, 1.2),
        "the line too short": lambda: stretched("xray", 0, 0.9),
        "a bar gone": lambda: bpy.data.objects.remove(thing("span.b"), do_unlink=True),
        "the line moved": lambda: setattr(thing("xray").location, "z", thing("xray").location.z + 0.05),
        "the line gone": lambda: bpy.data.objects.remove(thing("xray"), do_unlink=True),
    }
    for said, spoil in chart.items():
        fresh(table)
        spoil()
        bpy.context.view_layer.update()
        if len(misdrawn(table)) != 1:
            raise SystemExit(f"bones four view self-test: {said} on the chart, and it was not noticed: {misdrawn(table)}")
    tall = table | {"xray": {"share": 1.2}}
    fresh(tall)
    if misdrawn(tall) != ["xray: off the chart"]:
        raise SystemExit("bones four view self-test: a line off the chart, and it was not noticed")
    return {"places_held": places, "spoiled_scenes_noticed": len(spoils), "spoiled_charts_noticed": len(chart) + 1}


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
    as_told(table["walk"], held)
    said: dict[str, Any] = {"places_held": saved(held, args.out / "walk.blend"), "pictures": []}
    bones, told, ground = bpy.data.collections["Bones"], view.group("Words"), view.group("Print")
    lettered(table["walk"], told)
    bpy.context.scene.frame_set(DRAWN + 1)
    marks(held, DRAWN, ground)
    view.only(bones, told, ground)
    view.draw(views / "walk.png", view.side_camera("First", *BOX, *SHEETS), *SHEETS, args.publish / "walk.webp" if args.publish else None)
    said["pictures"].append(str(views / "walk.png"))
    if args.film:
        said["film"] = str(filmed(held, args.out / "four-legs.mp4", (bones, told)))
    group, box = fresh(table)
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones four view: {faults[0]}")
    step.flat(group, box, views / "share.png", args.publish / "share.webp" if args.publish else None)
    said["pictures"].append(str(views / "share.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
