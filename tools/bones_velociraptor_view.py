"""Join the Velociraptor's parts into one skin, and draw it.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_velociraptor_view.py -- --join
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_velociraptor_view.py -- --publish docs/bones/v50 --film

Both need what `tools/bones_velociraptor.py --lay` wrote, and the second the
table it writes once the parts are joined. The first picture shows the animal
beside the chicken whose skin it wears, both as large as life to each other. The
second shows which of its skin is the chicken's, which is an outline and which is
guessed, over the outlines themselves. The third shows how the way of laying did
on a tinamou. The film shows the chicken's skin going over, the other parts
growing, and the animal turning round. The scene is saved as a `.blend`, opened
again and held against the arrays before anything is drawn from it. `--self-test`
does the same to made-up boxes, and then spoils the scene and the chart to see
that it is noticed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat_join as join
import bones_coat_view as coat
import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones import soft
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_tailor_view import told
from bones_view import INK, SOFT
from mathutils import Matrix
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v50" / "velociraptor.json"
OUT = ROOT / "build" / "bones" / "v50"
PIECES, SKIN = OUT / "pieces.npz", OUT / "skin.npz"


@dataclass(frozen=True)
class Grid:
    """How an animal's parts are joined, in millimetres."""

    # The grid, and how far out from either side a gap between two parts is closed, so that one up to twice as wide is.
    cell: float = 2.5
    closed: float = 6.0
    # How often every corner is drawn towards its neighbours, and by how much each kind of part gives.
    times: int = 50
    gives: Mapping[str, float] = field(default_factory=lambda: {"digits": 0.05, "carried": 0.8, "head": 0.6, "tail1": 0.6, "tail2": 0.2, "else": 1.0})
    # Where a corner of an outline still comes through, the skin is let out until it is so far over it, along with what lies so near.
    least: float = 1.0
    near: float = 12.0


GRID = Grid()
# How much of that giving a limb does without, and how often it is evened out first.
LIMB, EVENED = 0.8, 6
# The skin is let out so many times further off for every millimetre it is let out. That is done so many times over and evened out so often each time.
WIDER, ROUNDS, SETTLED = 3.5, 8, 3
DIGITS = ("palm", "finger", "toe")

TONE, CHICKEN, BONE = paint("#b08d6e"), paint("#c9a58a"), paint("#b9ad97")
KINDS = {"carried": ("#257de0", "The chicken's skin, carried over the outlines"), "outline": ("#e8662a", "The outlines themselves, under an even skin"), "guessed": ("#8a8578", "Guessed: the tail's flesh, and what fills the corner behind the hips")}
# From ahead, up and right to Blender's axes, seen from the animal's right.
UPRIGHT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# A millimetre on the page.
SIZE = 0.0058
# The film: the moments between which the skin goes over, those between which the other parts grow, the one from which the joined skin is drawn by its kinds, the one from which it is drawn plain, and the last. It turns once in each of the last two.
SHAPED, GROWN, PAINTED, PLAIN, LAST, RATE = (20, 80), (84, 118), 130, 226, 322, 24
ABOVE = 8.0
BOX, FILM = (-6.4, 6.4, -1.5, 7.3), (1280, 880)
# Where the soles are on the page, and how far along the animal it turns about, in millimetres from its hip.
SOLES, HUB = 0.55, -125.0
EXACT = 2e-4
MOMENTS = (1, 20, 50, 80, 100, 118, 150, 300, LAST)
CREDIT = "Skin: a chicken, Macaulay and others 2023, doi:10.1038/s41467-023-37317-y · outlines: Dempsey and others, doi:10.6084/m9.figshare.27283401 · both CC BY 4.0 · changed"
OWN = "A draft. It has no feathers, which the animal had · the pose is chosen · the head is only its outline · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--pieces", type=Path, default=PIECES, help="what tools/bones_velociraptor.py --lay wrote")
    parser.add_argument("--skin", type=Path, default=SKIN, help="the joined skin")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--join", action="store_true", help="join the parts, write the skin, and stop")
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="join and stage made-up boxes, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The joining.


def bare(name: str) -> str:
    """A part's name without its side."""
    return name.split(".", 1)[-1]


def digit(name: str) -> bool:
    return bare(name).startswith(DIGITS)


def meeting(names: list[str]) -> list[tuple[str, str]]:
    """Which parts run into each other: all into the chicken's skin, those of a hand or a foot into each other, and those of the middle into each other."""
    parts = sorted({bare(name) for name in names})
    return [(one, other) for n, one in enumerate(parts) for other in parts[n + 1 :] if "carried" in (one, other) or digit(one) == digit(other)]


def joined(kept: Mapping[str, Any], grid: Grid = GRID) -> dict[str, Any]:
    """One closed skin with its edges taken off, and the part each of its corners is of."""
    names = [str(name) for name in kept["pieces"]]
    made = join.joined({name: (kept[f"{name}.points"], kept[f"{name}.faces"].astype(np.int64)) for name in names}, meeting(names), cell=grid.cell, closed=grid.closed, gap=grid.cell)
    points, faces = made["points"], made["faces"]
    at = np.clip(np.rint((points - made["low"]) / grid.cell).astype(int), 0, np.array(made["part"].shape) - 1)
    of = made["part"][tuple(at.T)]
    of = np.where(of < 0, names.index("carried"), of)
    tree = KDTree(len(kept["carried.points"]))
    for n, place in enumerate(kept["carried.points"]):
        tree.insert(place, n)
    tree.balance()
    limb = np.array([kept["limb"][tree.find(place)[1]] for place in points])
    gives = np.array([grid.gives["digits"] if digit(name) else grid.gives.get(name, grid.gives["else"]) for name in names])[of]
    gives = soft.spread(np.where(of == names.index("carried"), gives * (1.0 - LIMB * limb), gives), soft.edges(faces), EVENED)
    smooth = soft.smoothed(points, faces, gives, grid.times)
    moved = np.linalg.norm(smooth - points, axis=1)
    over = let_out(smooth, faces, kept["bones.points"], grid)
    out = np.linalg.norm(over - smooth, axis=1)
    return {"points": over, "let": np.array([(out > 0.1).mean(), out.max()]), "faces": faces, "of": of, "names": np.array(names), "moved": np.array([np.median(moved), moved.max()]), "specks": made["specks"], "parted": made["parted"]}


def let_out(points: Any, faces: Any, bones: Any, grid: Grid = GRID) -> Any:
    """The skin moved outwards wherever a corner of a bone is not under it."""
    sides, flat = soft.edges(faces), faces.tolist()
    for _ in range(ROUNDS):
        surface, near = BVHTree.FromPolygons(points.tolist(), flat), KDTree(len(points))
        for n, one in enumerate(points):
            near.insert(one, n)
        near.balance()
        most, way = np.zeros(len(points)), np.zeros_like(points)
        for bone in bones:
            at, normal, _, _ = surface.find_nearest(bone.tolist())
            short = float(np.dot(bone - np.array(at), normal)) + grid.least
            if short <= 0.0:
                continue
            reach = grid.near + WIDER * short
            for _, n, far in near.find_range(at, reach):
                by = short * (1.0 - (far / reach) ** 2) ** 2
                if by > most[n]:
                    most[n], way[n] = by, normal
        if most.max() < 0.05 * grid.least:
            break
        points = points + soft.spread(most[:, None] * way, sides, SETTLED)
    return points


# The scene.


def hip(held: Mapping[str, Any]) -> Any:
    """The middle between the hips, which the page is laid out about."""
    return held["joints.hip"] * [1.0, 1.0, 0.0]


def soles(held: Mapping[str, Any]) -> float:
    return float(held["skin.points"][:, 1].min())


def split(held: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """The joined skin by its kinds. A face is of the kind most of its corners are of."""
    names = [str(name) for name in held["skin.names"]]
    kind = dict(zip([str(name) for name in held["pieces"]], [str(one) for one in held["kinds"]], strict=True))
    order = list(KINDS)
    each = np.array([order.index(kind[name]) for name in names])[held["skin.of"]]
    most = np.array([(each[held["skin.faces"]] == n).sum(axis=1) for n in range(len(order))]).argmax(axis=0)
    out = {}
    for n, one in enumerate(order):
        used, own = np.unique(held["skin.faces"][most == n], return_inverse=True)
        out[one] = held["skin.points"][used], own.reshape(-1, held["skin.faces"].shape[1])
    return out


def chicken(held: Mapping[str, Any]) -> Any:
    """The chicken drawn so much larger that its trunk is as long, its hips at the other's."""
    times = float(held["longer"])
    middle = held["chicken.hip"]
    return (held["chicken"] - middle) * times + hip(held)


def ease(moment: float, span: tuple[int, int]) -> float:
    """How far something has gone that begins and ends gently."""
    share = min(max((moment - span[0]) / (span[1] - span[0]), 0.0), 1.0)
    return share * share * (3.0 - 2.0 * share)


def roots(held: Mapping[str, Any]) -> dict[str, Any]:
    """Where each part that is not the chicken's grows from."""
    out = {}
    for name in (str(one) for one in held["pieces"] if str(one) != "carried"):
        joint = "wrist" if bare(name).startswith(("palm", "finger")) else "toe_base" if bare(name).startswith("toe") else None
        if joint is None:
            points = held[f"{name}.points"]
            # The head grows from the neck, and the rest from the hips.
            out[name] = np.array([points[:, 0].min(), points[:, 1].mean(), 0.0]) if name == "head" else hip(held)
        else:
            out[name] = held[f"joints.{joint}"] * [1.0, 1.0, -1.0 if name.startswith("left.") else 1.0]
    return out


def turned(moment: float) -> float:
    """How many degrees round the animal is."""
    if moment <= PAINTED:
        return 0.0
    first = moment <= PLAIN
    share = (moment - (PAINTED if first else PLAIN)) / ((PLAIN - PAINTED) if first else (LAST - PLAIN))
    return 360.0 * share


def page(held: Mapping[str, Any], moment: float) -> Any:
    """The map from the animal's own millimetres to the page at a moment."""
    turn = held["size"] * coat.seen_from(turned(moment), ABOVE)
    out = np.eye(4)
    out[:3, :3] = turn @ UPRIGHT
    hub = np.array([held["hub"], soles(held), 0.0]) + hip(held) * [1.0, 0.0, 0.0]
    out[:3, 3] = np.array([0.0, 0.0, SOLES]) - out[:3, :3] @ hub
    return out


def shown(name: str, moment: int) -> bool:
    """Whether a thing is drawn at a moment."""
    if name == "whole":
        return moment >= PLAIN
    if name in KINDS and name != "carried":
        return PAINTED <= moment < PLAIN
    if name == "carried.kind":
        return PAINTED <= moment < PLAIN
    if name == "going":
        return moment < PAINTED
    return GROWN[0] < moment < PAINTED


def size_of(name: str, moment: float) -> float:
    """How much of a growing part has grown."""
    return max(ease(moment, GROWN), 1e-3) if name.startswith("part.") else 1.0


def things(held: Mapping[str, Any]) -> dict[str, tuple[Any, Any, Any]]:
    """Everything in the scene: its corners in the animal's own millimetres, its faces and its colour. What changes its shape has its corners twice over."""
    kinds = dict(zip([str(name) for name in held["pieces"]], [str(one) for one in held["kinds"]], strict=True))
    out: dict[str, tuple[Any, Any, Any]] = {"going": (np.array([chicken(held), held["carried.points"]]), held["quads"], paint(KINDS["carried"][0]))}
    for name, root in roots(held).items():
        out[f"part.{name}"] = (held[f"{name}.points"] - root)[None], held[f"{name}.faces"], paint(KINDS[kinds[name]][0])
    for name, (points, faces) in split(held).items():
        out["carried.kind" if name == "carried" else name] = points[None], faces, paint(KINDS[name][0])
    out["whole"] = held["skin.points"][None], held["skin.faces"], TONE
    return out


def place(held: Mapping[str, Any], name: str, moment: float, root: Mapping[str, Any]) -> Any:
    """The map a thing is held by."""
    by = page(held, moment)
    if not name.startswith("part."):
        return by
    own = np.eye(4)
    own[:3, :3] *= size_of(name, moment)
    own[:3, 3] = root[name.removeprefix("part.")]
    return by @ own


def stage(held: Mapping[str, Any]) -> None:
    """Every thing, held by its map at every moment."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, into, root = bpy.context.scene, view.group("Animal"), roots(held)
    for name, (shapes, faces, colour) in things(held).items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(shapes[0].tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
        thing = bpy.data.objects.new(name, mesh)
        thing.color = colour
        into.objects.link(thing)
        if len(shapes) > 1:
            for n, shape in enumerate(shapes):
                thing.shape_key_add(name=f"{n}").data.foreach_set("co", shape.astype(np.float32).ravel())
        thing.rotation_mode = "QUATERNION"
        for moment in range(1, LAST + 1):
            thing.location, thing.rotation_quaternion, thing.scale = Matrix(place(held, name, moment, root).tolist()).decompose()
            still = not (moment == 1 or moment >= PAINTED or (name.startswith("part.") and GROWN[0] <= moment <= GROWN[1] + 1))
            if not still:
                for path in ("location", "rotation_quaternion", "scale"):
                    thing.keyframe_insert(path, frame=moment)
            if len(shapes) > 1 and moment <= SHAPED[1] + 1:
                key = mesh.shape_keys.key_blocks["1"]
                key.value = ease(moment, SHAPED)
                key.keyframe_insert("value", frame=moment)
            if moment == 1 or shown(name, moment) != shown(name, moment - 1):
                thing.hide_render = not shown(name, moment)
                thing.keyframe_insert("hide_render", frame=moment)
    scene.frame_start, scene.frame_end = 1, LAST
    bpy.context.view_layer.update()


def held_up(held: Mapping[str, Any], frames: tuple[int, ...]) -> tuple[list[str], int]:
    """What of the open scene is not as the arrays have it, and how many corners were held against them."""
    faults, count, root = [], 0, roots(held)
    every = things(held)
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        for name, (shapes, faces, colour) in every.items():
            if name not in bpy.data.objects:
                faults.append(f"no {name}")
                continue
            thing = bpy.data.objects[name]
            if thing.hide_render == shown(name, frame):
                faults.append(f"{name}: {'hidden' if thing.hide_render else 'drawn'} at {frame}")
            if np.abs(np.array(thing.color) - colour).max() > 1e-4:
                faults.append(f"{name}: not in its colour")
            share = ease(frame, SHAPED)
            points = shapes[0] if len(shapes) == 1 else (1.0 - share) * shapes[0] + share * shapes[1]
            here = told(name)
            if here.shape != points.shape or len(thing.data.polygons) != len(faces):
                faults.append(f"{name}: not the surface that was written")
                continue
            count += len(here)
            by = place(held, name, frame, root)
            if np.abs(here - (points @ by[:3, :3].T + by[:3, 3])).max() > EXACT:
                faults.append(f"{name}: not in its place at {frame}")
    return faults, count


def saved(held: Mapping[str, Any], path: Path) -> int:
    """Stage it, save it, open it again and hold it against the arrays."""
    stage(held)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path))
    faults, count = held_up(held, MOMENTS)
    if faults:
        raise SystemExit(f"bones velociraptor view: {faults[0]}")
    return count


def read(pieces: Path, skin: Path, size: float = SIZE, hub: float = HUB) -> dict[str, Any]:
    """The parts, the joined skin, how much larger the chicken is drawn, how large a millimetre is on the page, and how far ahead of its hip the animal turns about."""
    with np.load(pieces, allow_pickle=False) as one, np.load(skin, allow_pickle=False) as other:
        held = {name: one[name] for name in one.files} | {f"skin.{name}": other[name] for name in other.files}
    return held | {"longer": json.loads(str(held["told"]))["laid"]["trunk"][0], "size": size, "hub": hub}


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse a skin that is not the one the table drawn beside it was written with."""
    if len(held["skin.points"]) != table["skin"]["corners"]:
        raise SystemExit("bones velociraptor view: the skin is not the one the table was written with")


# The film.


SAYS = (
    "A Velociraptor, drafted from a chicken",
    "A scanned chicken, without feathers, drawn twice as large",
    "Its skin goes over the published outlines of a Velociraptor's bones",
    "What a chicken does not have is made of the outlines themselves",
    "The draft, joined into one skin",
)


def captions(into: Any, says: Sequence[str] = SAYS, kinds: Mapping[str, tuple[str, str]] = KINDS, own: str = OWN, credit: str = CREDIT) -> None:
    """The words of the film, each while it is so."""
    left, top = BOX[0] + 0.3, BOX[3]
    view.words(says[0], left, top - 0.62, 0.46, into)
    for said, first, last in zip(says[1:], (1, SHAPED[0] + 11, SHAPED[1] + 4, PLAIN), (SHAPED[0] + 10, SHAPED[1] + 3, PAINTED - 1, LAST), strict=True):
        lasting(view.words(said, left, top - 1.05, 0.25, into, SOFT), first, last)
    for n, (colour, said) in enumerate(kinds.values()):
        z = top - 1.05 - 0.33 * n
        lasting(view.bar("Key", left, left + 0.4, z - 0.01, z + 0.15, 2.0, paint(colour), into), PAINTED, PLAIN - 1)
        lasting(view.words(said, left + 0.55, z, 0.22, into, SOFT), PAINTED, PLAIN - 1)
    view.words(own, left, BOX[2] + 0.45, 0.155, into, SOFT)
    view.words(credit, left, BOX[2] + 0.18, 0.125, into, SOFT)


def lasting(thing: Any, first: int, last: int) -> None:
    """Draw a thing from one moment to another only."""
    for moment, hidden in ((0, first > 0), (first, False), (last + 1, True)):
        thing.hide_render = hidden
        thing.keyframe_insert("hide_render", frame=moment)


def filmed(path: Path, drawn: tuple[Any, ...]) -> Path:
    scene = bpy.context.scene
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    width, high = FILM
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *BOX, width, high)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = width, high
    view.only(*drawn)
    for frame in range(1, LAST + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(RATE), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The pictures.


def fresh() -> Any:
    """A page by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    return view.group("Page")


def laid(name: str, points: Any, faces: Any, turn: Any, at: tuple[float, float], about: Any, size: float, colour: Any, into: Any, y: float = 0.0) -> None:
    """A surface on a page, turned, with one of its places at a place of the page."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((size * (points - about) @ (turn @ UPRIGHT).T + [at[0], y, at[1]]).tolist(), [], faces.tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    thing = bpy.data.objects.new(name, mesh)
    thing.color = colour
    into.objects.link(thing)


FIRST, FIRST_SHEET = (-6.6, 6.6, -1.2, 12.1), (1440, 1451)


def first(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> None:
    """The draft from its side with the chicken at the same scale, and from ahead."""
    left = FIRST[0] + 0.3
    ground = np.array([0.0, soles(held), 0.0])
    low = float(held["chicken"][:, 1].min())
    skin = table["skin"]
    view.words("A Velociraptor in a chicken's skin", left, 11.35, 0.5, into)
    view.words(f"A first draft, {skin['long'] / 1000:.1f} metres long and {skin['hip'] / 10:.0f} cm high at the hip, standing with its back level", left, 10.93, 0.23, into, SOFT)
    laid("near", held["skin.points"], held["skin.faces"], coat.seen_from(52.0, 14.0), (-0.9, 5.75), ground, 0.0066, TONE, into)
    laid("side", held["skin.points"], held["skin.faces"], coat.seen_from(0.0, 0.0), (1.05, 0.45), ground, SIZE, TONE, into)
    laid("chicken", held["chicken"], held["quads"], coat.seen_from(0.0, 0.0), (-4.3, 0.45), np.array([held["chicken.hip"][0], low, held["chicken.hip"][2]]), SIZE, CHICKEN, into, -4.0)
    view.words("The chicken, to the same scale", -5.4, 0.1, 0.18, into, SOFT)
    view.bar("Rule", 4.4, 4.4 + 500 * SIZE * 0.5, 0.2, 0.24, 2.0, INK, into)
    view.words("25 cm", 4.4, -0.05, 0.18, into, SOFT)
    view.words(OWN, left, -0.65, 0.165, into, SOFT)
    view.words(CREDIT, left, -0.95, 0.13, into, SOFT)


SECOND, SECOND_SHEET = (-6.6, 6.6, -1.1, 11.9), (1440, 1418)


def second(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> None:
    """Which skin is which, and the outlines under it."""
    left = SECOND[0] + 0.3
    ground = np.array([0.0, soles(held), 0.0])
    side = coat.seen_from(0.0, 0.0)
    view.words("What is the chicken's, what is an outline, and what is guessed", left, 11.2, 0.42, into)
    for n, (name, (colour, said)) in enumerate(KINDS.items()):
        z = 10.75 - 0.34 * n
        view.bar("Key", left, left + 0.4, z - 0.01, z + 0.15, 2.0, paint(colour), into)
        view.words(f"{said}: {100 * table['skin']['kinds'][name]:.0f}% of the surface", left + 0.55, z, 0.21, into, SOFT)
    for name, (points, faces) in split(held).items():
        laid(f"kind.{name}", points, faces, side, (1.05, 5.3), ground, SIZE, paint(KINDS[name][0]), into)
    view.words("The published outlines, posed. The neck's are left out, as they are of a straight neck", left, 4.85, 0.21, into, SOFT)
    for name in dict.fromkeys(str(one) for one in held["bones.whose"]):
        points = held["bones.points"][held["bones.whose"] == name]
        corner, faces = hull(points)
        laid(f"outline.{name}", corner, faces, side, (1.05, 0.35), ground, SIZE, BONE, into)
    view.words(OWN, left, -0.55, 0.165, into, SOFT)
    view.words(CREDIT, left, -0.85, 0.13, into, SOFT)


def hull(points: Any) -> tuple[Any, Any]:
    """The hull of some places, by Blender's own way."""
    import bmesh

    made = bmesh.new()
    for one in points.tolist():
        made.verts.new(one)
    bmesh.ops.convex_hull(made, input=made.verts)
    bmesh.ops.triangulate(made, faces=made.faces)
    made.verts.index_update()
    corner, faces = np.array([one.co[:] for one in made.verts]), np.array([[own.index for own in face.verts] for face in made.faces])
    made.free()
    return corner, faces


PARTS = ("head", "neck", "front", "back", "sides", "underside", "tail", "upper arm", "forearm", "hand", "thigh", "shank", "foot", "all")
WAYS = {"bones": ("#8a8578", "Its bones known"), "outlines": ("#257de0", "Only the outlines of its bones known")}
# How a part is named on the page where its own word does not say enough.
SAID = {"all": "all of it", "front": "front of the breast"}
WIDE, MOST, ROW, THICK = 8.0, 7.0, 0.55, 0.18


def bars(table: Mapping[str, Any]) -> dict[str, tuple[float, float, float, Any]]:
    """Every bar of the chart: where it begins and ends, how high it is, and its colour."""
    return {
        f"bar.{way}.{part}": (0.0, WIDE * table["trial"][way][part]["off"][0] / MOST, ROW * (len(PARTS) - n - 0.5) + 0.11 * (1 - 2 * m), paint(colour))
        for n, part in enumerate(PARTS)
        for m, (way, (colour, _)) in enumerate(WAYS.items())
    }


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The third picture."""
    left, top = -2.2, ROW * len(PARTS)
    view.words("Tried on a tinamou, outlines do as well as bones", left, top + 1.45, 0.36, into)
    view.words("How far a tinamou's own skin is from the chicken's skin laid on it, by the middle place, in millimetres", left, top + 1.08, 0.19, into, QUIET)
    for n, (colour, said) in enumerate(WAYS.values()):
        x = left + 2.4 * n
        view.bar("Key", x, x + 0.35, top + 0.6, top + 0.72, 2.0, paint(colour), into)
        view.words(said, x + 0.45, top + 0.6, 0.18, into)
    for value in range(int(MOST) + 1):
        view.bar("Rule", WIDE * value / MOST - 0.008, WIDE * value / MOST + 0.008, 0.0, top + 0.1, 6.0, coat.GRID, into)
        view.words(f"{value}", WIDE * value / MOST, -0.27, 0.17, into, QUIET, "CENTER")
    for n, part in enumerate(PARTS):
        view.words(SAID.get(part, part), -0.15, ROW * (len(PARTS) - n - 0.5) - 0.06, 0.2, into, INK, "RIGHT")
    for name, (x0, x1, z, colour) in bars(table).items():
        view.bar(name, x0, x1, z - 0.5 * THICK, z + 0.5 * THICK, 2.0, colour, into)
        _, way, part = name.split(".")
        view.words(f"{table['trial'][way][part]['off'][0]:.1f}", x1 + 0.06, z - 0.055, 0.15, into, QUIET)
    view.words("One bird, with its breast filled as in Bones V49. Nothing like this can be asked of a Velociraptor.", left, -0.65, 0.17, into, QUIET)
    view.words("Skin and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · not reviewed by a specialist", left, -0.93, 0.13, into, QUIET)
    return (left - 0.2, 8.9, -1.15, top + 1.95)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """Which bars of the open chart are not as the table has them."""
    faults = []
    for name, (x0, x1, z, colour) in bars(table).items():
        if name not in bpy.data.objects:
            faults.append(f"no {name}")
            continue
        here = told(name)
        if np.abs(here[:, [0, 2]].min(axis=0) - [x0, z - 0.5 * THICK]).max() > 1e-5 or np.abs(here[:, [0, 2]].max(axis=0) - [x1, z + 0.5 * THICK]).max() > 1e-5:
            faults.append(f"{name}: not as long as its number")
        if np.abs(np.array(bpy.data.objects[name].color) - colour).max() > 1e-4:
            faults.append(f"{name}: not in its colour")
    return faults


# The self-test.


def made() -> dict[str, Any]:
    """A made-up animal: a box for its trunk and both legs, with a box for its head, one for a tail and one for each foot's toe."""

    def box(low: tuple[float, float, float], high: tuple[float, float, float]) -> tuple[Any, Any, Any]:
        points = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)
        quads = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        return points, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]), quads

    body, triangles, quads = box((-60.0, -40.0, -30.0), (60.0, 40.0, 30.0))
    parts = {"head": (box((50.0, 0.0, -15.0), (100.0, 30.0, 15.0)), "outline"), "tail1": (box((-140.0, -10.0, -10.0), (-50.0, 10.0, 10.0)), "guessed"), "right.toeIII": (box((0.0, -60.0, 12.0), (40.0, -35.0, 24.0)), "outline"), "left.toeIII": (box((0.0, -60.0, -24.0), (40.0, -35.0, -12.0)), "outline")}
    held: dict[str, Any] = {"pieces": np.array(["carried", *parts]), "kinds": np.array(["carried", *(kind for _, kind in parts.values())]), "carried.points": body, "carried.faces": triangles, "quads": quads, "chicken": body * [0.5, 0.3, 0.4] + [200.0, 7.0, 9.0], "chicken.hip": np.array([200.0, 7.0, 9.0]), "limb": np.zeros(8), "longer": 2.0, "size": SIZE, "hub": HUB, "bones.points": np.array([[0.0, 0.0, 0.0]])}
    held |= {f"{name}.points": one[0] for name, (one, _) in parts.items()} | {f"{name}.faces": one[1] for name, (one, _) in parts.items()}
    return held | {"joints.hip": np.array([0.0, 0.0, 20.0]), "joints.wrist": np.array([50.0, -30.0, 20.0]), "joints.toe_base": np.array([0.0, -40.0, 18.0])}


def timed(held: Mapping[str, Any]) -> None:
    """Hold what is drawn when, how the animal turns and where its parts grow to, to what the film is to show."""
    names, kinds = set(things(held)), {"carried.kind", "outline", "guessed"}
    parts = {name for name in names if name.startswith("part.")}
    want = {1: {"going"}, SHAPED[1]: {"going"}, GROWN[1]: {"going", *parts}, PAINTED: kinds, PLAIN - 1: kinds, PLAIN: {"whole"}, LAST: {"whole"}}
    for moment, some in want.items():
        if {name for name in names if shown(name, moment)} != some:
            raise SystemExit(f"bones velociraptor view: not what is to be drawn at {moment}")
    half = [(a + b) / 2 for a, b in ((PAINTED, PLAIN), (PLAIN, LAST))]
    if [turned(moment) for moment in (1, PAINTED, *half, PLAIN, LAST)] != [0.0, 0.0, 180.0, 180.0, 360.0, 360.0]:
        raise SystemExit("bones velociraptor view: it does not turn once in each part")
    by, root, every = page(held, GROWN[1]), roots(held), things(held)
    for name in parts:
        grown, want_ = place(held, name, GROWN[1], root), held[f"{name.removeprefix('part.')}.points"]
        if np.abs(every[name][0][0] @ grown[:3, :3].T + grown[:3, 3] - (want_ @ by[:3, :3].T + by[:3, 3])).max() > EXACT:
            raise SystemExit(f"bones velociraptor view: {name} does not grow into its place")


def nudged(thing: Any, by: float) -> None:
    """Move one corner of a thing, in every shape it has."""
    for data in [block.data for block in thing.data.shape_keys.key_blocks] if thing.data.shape_keys else [thing.data.vertices]:
        data[0].co.x += by
    thing.data.update()
    (thing.data.shape_keys or thing.data).update_tag()


def tested() -> dict[str, int]:
    """Join the boxes, and spoil the saved scene and the chart one thing at a time, and fail if any of it is not noticed."""
    held = made()
    small = Grid(2.0, 2.0, 30)
    rough = joined(held, replace(small, times=0))
    boxes = {"carried": 120 * 80 * 60, "head": 40 * 30 * 30, "tail1": 80 * 20 * 20, "toe": 2 * 40 * 20 * 12}
    room, _ = soft.held(rough["points"], rough["faces"])
    if abs(room / sum(boxes.values()) - 1.0) > 0.02:
        raise SystemExit(f"bones velociraptor view: joined boxes hold {room:.0f} and not {sum(boxes.values())}")
    far = rough["points"][rough["of"] == 1]
    if far[:, 0].min() < 55.0 or abs(far[:, 0].max() - 100.0) > 1.0:
        raise SystemExit("bones velociraptor view: the head's corners are not told as the head's")
    skin = joined(held, small)
    if not 0.9 * room < soft.held(skin["points"], skin["faces"])[0] < room or skin["moved"][1] < 2.0:
        raise SystemExit("bones velociraptor view: the edges were not taken off")
    shifted = np.linalg.norm(skin["points"] - rough["points"], axis=1)
    if shifted[np.isin(rough["of"], (3, 4))].max() > 0.5 * shifted.max():
        raise SystemExit("bones velociraptor view: the toes did not keep their shape")
    if skin["let"][1] > 0.0:
        raise SystemExit("bones velociraptor view: the skin was let out over a bone that is well inside it")
    spur = np.array([[0.0, 44.0, 0.0]])
    if joined(held | {"bones.points": spur}, small)["let"][1] < 4.0:
        raise SystemExit("bones velociraptor view: the skin was not let out over a bone that came through")
    over = let_out(skin["points"], skin["faces"], spur)
    grew = np.linalg.norm(over - skin["points"], axis=1)
    top = over[np.hypot(over[:, 0], over[:, 2]) < 2.0][:, 1].max()
    if not 44.0 + 0.9 * small.least < top < 44.0 + 1.5 * small.least or grew[np.linalg.norm(over - spur, axis=1) > small.near + 8.0 * WIDER].max() > 0.0:
        raise SystemExit(f"bones velociraptor view: over a spur 44 high the skin is {top:.2f} high")
    held |= {f"skin.{name}": one for name, one in skin.items()}
    timed(held)
    noticed = 0

    def expect(faults: list[str], what: str) -> None:
        nonlocal noticed
        if not any(what in one for one in faults):
            raise SystemExit(f"bones velociraptor view: not noticed: {what}")
        noticed += 1

    with tempfile.TemporaryDirectory() as folder:
        count = saved(held, Path(folder) / "made.blend")
    for name in ("going", "part.head", "part.left.toeIII", "carried.kind", "outline", "guessed", "whole"):
        thing = bpy.data.objects[name]
        colour = tuple(thing.color)
        thing.color = (0.0, 1.0, 0.0, 1.0)
        expect(held_up(held, (1,))[0], f"{name}: not in its colour")
        thing.color = colour
        nudged(thing, 5.0)
        expect(held_up(held, (1,) if name == "going" else (118,))[0], f"{name}: not in its place")
        nudged(thing, -5.0)
    if held_up(held, MOMENTS)[0]:
        raise SystemExit("bones velociraptor view: put right again, the scene is still at fault")
    key = bpy.data.objects["going"].data.shape_keys
    key.animation_data_clear()
    key.key_blocks["1"].value = 0.0
    expect(held_up(held, (100,))[0], "going: not in its place")
    whole = bpy.data.objects["whole"]
    whole.animation_data_clear()
    whole.hide_render = False
    expect(held_up(held, (1,))[0], "whole: drawn at 1")
    expect(held_up(held, (300,))[0], "whole: not in its place")
    whole.hide_render = True
    expect(held_up(held, (300,))[0], "whole: hidden at 300")
    bpy.data.objects.remove(bpy.data.objects["guessed"])
    expect(held_up(held, (1,))[0], "no guessed")
    table = {"trial": {way: {part: {"off": [0.3 + 0.2 * n + 0.1 * m, 2.0]} for n, part in enumerate(PARTS)} for m, way in enumerate(WAYS)}}
    charted(table, fresh())
    bpy.context.view_layer.update()
    if misdrawn(table):
        raise SystemExit(f"bones velociraptor view: {misdrawn(table)[0]}")
    wrong = json.loads(json.dumps(table))
    wrong["trial"]["outlines"]["foot"]["off"][0] += 0.1
    expect(misdrawn(wrong), "bar.outlines.foot: not as long")
    one = bpy.data.objects["bar.bones.neck"]
    one.color = (0.0, 1.0, 0.0, 1.0)
    expect(misdrawn(table), "bar.bones.neck: not in its colour")
    bpy.data.objects.remove(one)
    expect(misdrawn(table), "no bar.bones.neck")
    return {"corners_held": count, "spoiled_noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    if args.join:
        with np.load(args.pieces, allow_pickle=False) as opened:
            skin = joined({name: opened[name] for name in opened.files})
        np.savez_compressed(args.skin, **skin)
        print(json.dumps({"corners": len(skin["points"]), "specks": int(skin["specks"]), "parted": [str(one) for one in skin["parted"]], "moved": skin["moved"].round(2).tolist(), "let": skin["let"].round(3).tolist()}))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    held = read(args.pieces, args.skin)
    as_told(table, held)
    said: dict[str, Any] = {"corners_held": saved(held, args.out / "velociraptor.blend"), "pictures": []}
    if args.film:
        letters = view.group("Words")
        captions(letters)
        said["film"] = str(filmed(args.out / "velociraptor.mp4", (bpy.data.collections["Animal"], letters)))

    def published(name: str) -> tuple[Path, Path | None]:
        said["pictures"].append(str(views / f"{name}.png"))
        return views / f"{name}.png", args.publish / f"{name}.webp" if args.publish else None

    for name, draw, box, sheet in (("velociraptor", first, FIRST, FIRST_SHEET), ("kinds", second, SECOND, SECOND_SHEET)):
        group = fresh()
        draw(table, held, group)
        path, webp = published(name)
        view.only(group)
        view.draw(path, view.side_camera("Page", *box, *sheet), *sheet, webp)
    group = fresh()
    edge = charted(table, group)
    bpy.context.view_layer.update()
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones velociraptor view: {faults[0]}")
    path, webp = published("trial")
    step.flat(group, edge, path, webp)
    print(json.dumps(said))


if __name__ == "__main__":
    main()
