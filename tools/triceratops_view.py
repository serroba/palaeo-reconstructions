"""Join the Triceratops' parts into one skin, and draw it.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/triceratops_view.py -- --join
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/triceratops_view.py -- --publish docs/triceratops/v1 --film

Both need what `tools/triceratops.py --lay` wrote, and the second the table it
writes once the parts are joined. The first picture shows the draft beside a person
175 cm tall. The second shows which of its skin is the alligator's flesh over the
outlines, which is the scanned skull's, which is an outline and which is guessed,
over the outlines themselves. The third shows how the flesh did on a caiman. The
film shows the flesh going over the outlines, the other parts growing, and the
animal turning round. The scene is saved as a `.blend`, opened again and held
against the arrays before anything is drawn from it. `--self-test` does the same to
made-up boxes, and then spoils the scene and the chart to see that it is noticed.

All lengths are in centimetres.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping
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
TABLE = ROOT / "docs" / "triceratops" / "v1" / "triceratops.json"
OUT = ROOT / "build" / "triceratops" / "v1"
PIECES, SKIN = OUT / "pieces.npz", OUT / "skin.npz"

# The joining: the grid, and how wide a gap between two parts is closed.
CELL, CLOSED = 1.5, 3.0
# How often every corner is drawn towards its neighbours, by how much each kind of part gives, and how often that is evened out first.
TIMES, GIVES, EVENED = 80, {"skull": 0.06, "digits": 0.1, "hand": 0.4, "foot": 0.4, "else": 1.0}, 6
# What fills a corner or the root of the tail or the neck is a hull with long edges, so it is drawn so many times more, and that is evened out so often first.
AGAIN, BLENDED = 400, 40
# A guessed part counts as guessed only where it stands so clear of every other.
CLEAR = 2.5
# Where a corner of an outline still comes through, the skin is let out until it is this far over it, along with what lies so near and so many times further for every centimetre it is let out. That is done so many times over and evened out so often each time.
LEAST, NEAR, WIDER, ROUNDS, SETTLED = 0.5, 8.0, 3.5, 8, 3
DIGITS = ("finger", "toe")

TONE, BONE, PERSON, DARK = paint("#a08c74"), paint("#cfc4a8"), paint("#9aa3ad"), paint("#1d1a18")
KINDS = {
    "carried": ("#257de0", "An alligator's flesh over the published outlines"),
    "scan": ("#2e9e5b", "The scanned skull, under an even skin"),
    "outline": ("#e8662a", "The outlines of its hands and feet, under an even skin"),
    "guessed": ("#8a8578", "Guessed: cheeks, nose, pads, and what fills corners and joints"),
}
# From ahead, up and right to Blender's axes, seen from the animal's right.
UPRIGHT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# A centimetre on the page, and how tall the person is.
SIZE, TALL = 0.0135, 175.0
EYE, EYEBALL = np.array([327.0, -39.0, 24.0]), 5.0
# The film: the moments between which the flesh goes over, those between which the other parts grow, the one from which the joined skin is drawn by its kinds, the one from which it is drawn plain, and the last. It turns once in each of the last two.
SHAPED, GROWN, PAINTED, PLAIN, LAST, RATE = (36, 92), (94, 126), 140, 236, 332, 24
ABOVE = 8.0
BOX, FILM = (-6.4, 6.4, -1.5, 7.3), (1280, 880)
# Where the soles are on the page, and how far ahead of its hips it turns about.
SOLES, HUB = 0.55, 68.0
EXACT = 2e-4
MOMENTS = (1, 36, 64, 92, 110, 126, 160, 300, LAST)
CREDIT = "Outlines: Dempsey and others, doi:10.6084/m9.figshare.27283401, CC BY 4.0 · skull: Smithsonian Institution, CC0 · flesh: an alligator, Macaulay and others 2023, CC BY 4.0 · changed"
OWN = "A first draft. The pose, the cheeks, the eye and the pads are chosen · its hide has no scales yet · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--pieces", type=Path, default=PIECES, help="what tools/triceratops.py --lay wrote")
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


def surfaced(field: Any, low: Any, cell: float) -> tuple[Any, Any]:
    """The closed surface where a grid is nought, in triangles that face outwards."""
    import openvdb  # type: ignore[import-not-found]

    grid = openvdb.FloatGrid(float(field.max()))
    grid.copyFromArray(field.astype(np.float32), tolerance=1e-6)
    grid.transform, grid.gridClass = openvdb.createLinearTransform([[cell, 0, 0, 0], [0, cell, 0, 0], [0, 0, cell, 0], [*low.tolist(), 1]]), openvdb.GridClass.LEVEL_SET
    points, faces = grid.convertToQuads(isovalue=0.0)
    points, faces = points.astype(np.float64), faces.astype(np.int64)
    faces = faces[:, ::-1] if join.turned(points, faces) else faces
    return points, np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])


def joined(kept: Mapping[str, Any], cell: float = CELL, closed: float = CLOSED, times: int = TIMES) -> dict[str, Any]:
    """One closed skin with its edges taken off, the part each of its corners is of, and how much each part holds and where."""
    names = [str(name) for name in kept["pieces"]]
    parts = {name: (kept[f"{name}.points"], kept[f"{name}.faces"].astype(np.int64)) for name in names if name != "skull"}
    parts["skull"] = surfaced(kept["skull.field"], kept["skull.low"], float(kept["skull.cell"]))
    every = sorted({bare(name) for name in names})
    made = join.joined({name: parts[name] for name in names}, [(one, other) for n, one in enumerate(every) for other in every[n:]], cell=cell, closed=closed, gap=cell)
    points, faces, low = made["points"], made["faces"], made["low"]
    # A cell the skin goes through counts by about how much of it is inside.
    inside = np.clip(0.5 - made["field"] / cell, 0.0, 1.0)
    litres, middles = np.zeros(len(names)), np.zeros((len(names), 3))
    for n in range(len(names)):
        at = np.argwhere((inside > 0.0) & (made["part"] == n))
        if len(at):
            share = inside[tuple(at.T)]
            litres[n], middles[n] = share.sum() * cell**3 / 1000.0, low + cell * (share @ at) / share.sum()
    at = np.clip(np.rint((points - low) / cell).astype(int), 0, np.array(made["part"].shape) - 1)
    of = made["part"][tuple(at.T)]
    of = np.where(of < 0, names.index("trunk") if "trunk" in names else 0, of)
    of = owned(points, of, parts, names, [str(kind) for kind in kept["kinds"]])
    gives = np.array([GIVES["digits"] if bare(name).startswith(DIGITS) else GIVES.get(bare(name), GIVES["else"]) for name in names])[of]
    gives = soft.spread(gives, soft.edges(faces), EVENED)
    smooth = soft.smoothed(points, faces, gives, times)
    hulls = np.array([bare(name).endswith(("root", "corner")) for name in names])[of]
    if times and hulls.any():
        smooth = soft.smoothed(smooth, faces, soft.spread(hulls.astype(float), soft.edges(faces), BLENDED), AGAIN)
    moved = np.linalg.norm(smooth - points, axis=1)
    over = let_out(smooth, faces, kept["bones.points"])
    out = np.linalg.norm(over - smooth, axis=1)
    return {"points": over, "faces": faces, "of": of, "names": np.array(names), "litres": litres, "middles": middles, "moved": np.array([np.median(moved), moved.max()]), "let": np.array([(out > 0.1).mean(), out.max()]), "specks": made["specks"]}


def owned(points: Any, of: Any, parts: Mapping[str, tuple[Any, Any]], names: list[str], kinds: list[str]) -> Any:
    """Which part each corner is of, where a guessed one counts only if it stands clear of every part that is not guessed."""
    known = [n for n, kind in enumerate(kinds) if kind != "guessed"]
    corner, faces, whose, count = [], [], [], 0
    for n in known:
        one, flat = parts[names[n]]
        corner.append(one)
        faces.append(flat + count)
        whose.append(np.full(len(flat), n))
        count += len(one)
    tree, whole = BVHTree.FromPolygons(np.concatenate(corner).tolist(), np.concatenate(faces).tolist()), np.concatenate(whose)
    out = of.copy()
    for n in np.flatnonzero(~np.isin(of, known)):
        _, _, which, _ = tree.find_nearest(points[n].tolist(), CLEAR)
        if which is not None:
            out[n] = whole[which]
    return out


def let_out(points: Any, faces: Any, bones: Any) -> Any:
    """The skin moved outwards wherever a corner of an outline is not under it. Copied from `tools/bones_velociraptor_view.py`, with lengths of its own."""
    sides, flat = soft.edges(faces), faces.tolist()
    for _ in range(ROUNDS):
        surface, near = BVHTree.FromPolygons(points.tolist(), flat), KDTree(len(points))
        for n, one in enumerate(points):
            near.insert(one, n)
        near.balance()
        most, way = np.zeros(len(points)), np.zeros_like(points)
        for bone in bones:
            at, normal, _, _ = surface.find_nearest(bone.tolist())
            short = float(np.dot(bone - np.array(at), normal)) + LEAST
            if short <= 0.0:
                continue
            reach = NEAR + WIDER * short
            for _, n, far in near.find_range(at, reach):
                by = short * (1.0 - (far / reach) ** 2) ** 2
                if by > most[n]:
                    most[n], way[n] = by, normal
        if most.max() < 0.05 * LEAST:
            break
        points = points + soft.spread(most[:, None] * way, sides, SETTLED)
    return points


# The scene.


def split(held: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """The joined skin by its kinds. A face is of the kind most of its corners are of."""
    kind = dict(zip([str(name) for name in held["pieces"]], [str(one) for one in held["kinds"]], strict=True))
    order = list(KINDS)
    each = np.array([order.index(kind[str(name)]) for name in held["skin.names"]])[held["skin.of"]]
    most = np.array([(each[held["skin.faces"]] == n).sum(axis=1) for n in range(len(order))]).argmax(axis=0)
    out = {}
    for n, one in enumerate(order):
        used, own = np.unique(held["skin.faces"][most == n], return_inverse=True)
        out[one] = held["skin.points"][used], own.reshape(-1, held["skin.faces"].shape[1])
    return out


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
    used, faces = np.unique(faces, return_inverse=True)
    return corner[used], faces.reshape(-1, 3)


def together(sheets: list[tuple[Any, Any]]) -> tuple[Any, Any]:
    starts = np.cumsum([0, *(len(points) for points, _ in sheets)])
    return np.concatenate([points for points, _ in sheets]), np.concatenate([faces + start for (_, faces), start in zip(sheets, starts, strict=False)])


def outlines(held: Mapping[str, Any]) -> tuple[Any, Any]:
    """All the outlines as they stand, a limb's on both sides."""
    sheets = []
    for name in dict.fromkeys(str(one) for one in held["bones.whose"]):
        points, faces = hull(held["bones.points"][held["bones.whose"] == name])
        sheets.append((points, faces))
        if points[:, 2].min() > 0.0:
            sheets.append((points * [1.0, 1.0, -1.0], faces[:, ::-1]))
    return together(sheets)


def eyes(at: Any = EYE, size: float = EYEBALL) -> tuple[Any, Any]:
    """Both eyes, each a ball."""
    round_, up = np.meshgrid(np.arange(24) / 24 * 2.0 * np.pi, np.linspace(0.05, np.pi - 0.05, 13))
    ball = size * np.stack([np.cos(round_) * np.sin(up), np.cos(up), np.sin(round_) * np.sin(up)], axis=-1).reshape(-1, 3)
    faces = np.array([[a * 24 + b, a * 24 + (b + 1) % 24, (a + 1) * 24 + (b + 1) % 24, (a + 1) * 24 + b] for a in range(12) for b in range(24)])
    return together([(ball + at * [1.0, 1.0, side], faces) for side in (1.0, -1.0)])


def ease(moment: float, span: tuple[int, int]) -> float:
    """How far something has gone that begins and ends gently."""
    share = min(max((moment - span[0]) / (span[1] - span[0]), 0.0), 1.0)
    return share * share * (3.0 - 2.0 * share)


def turned(moment: float) -> float:
    """How many degrees round the animal is."""
    if moment <= PAINTED:
        return 0.0
    first = moment <= PLAIN
    share = (moment - (PAINTED if first else PLAIN)) / ((PLAIN - PAINTED) if first else (LAST - PLAIN))
    return 360.0 * share


def soles(held: Mapping[str, Any]) -> float:
    return float(held["skin.points"][:, 1].min())


def page(held: Mapping[str, Any], moment: float) -> Any:
    """The map from the animal's own centimetres to the page at a moment."""
    out = np.eye(4)
    out[:3, :3] = SIZE * coat.seen_from(turned(moment), ABOVE) @ UPRIGHT
    out[:3, 3] = np.array([0.0, 0.0, SOLES]) - out[:3, :3] @ np.array([HUB, soles(held), 0.0])
    return out


def shown(name: str, moment: int) -> bool:
    """Whether a thing is drawn at a moment."""
    if name in ("whole", "eyes"):
        return moment >= PLAIN
    if name.startswith("kind."):
        return PAINTED <= moment < PLAIN
    if name.startswith("flesh."):
        return SHAPED[0] < moment < PAINTED
    if name.startswith("part."):
        return GROWN[0] < moment < PAINTED
    return moment < PAINTED


def things(held: Mapping[str, Any]) -> dict[str, tuple[Any, Any, Any]]:
    """Everything in the scene: its corners in the animal's own centimetres, its faces and its colour. What changes its shape has its corners twice over, and what grows is told from where it grows."""
    out: dict[str, tuple[Any, Any, Any]] = {}
    for name, (points, faces) in (("outlines", outlines(held)), ("scan", (held["scan.points"], held["scan.faces"]))):
        out[name] = points[None], faces, BONE
    for name, kind in zip([str(one) for one in held["pieces"]], [str(one) for one in held["kinds"]], strict=True):
        points, faces, colour = held[f"{name}.points"], held[f"{name}.faces"], paint(KINDS[kind][0])
        if kind == "carried":
            out[f"flesh.{name}"] = np.array([held[f"{name}.bare"], points]), faces, colour
        else:
            out[f"part.{name}"] = (points - points.mean(axis=0))[None], faces, colour
    for name, (points, faces) in split(held).items():
        out[f"kind.{name}"] = points[None], faces, paint(KINDS[name][0])
    out["whole"] = held["skin.points"][None], held["skin.faces"], TONE
    points, faces = eyes()
    out["eyes"] = points[None], faces, DARK
    return out


def place(held: Mapping[str, Any], name: str, moment: float) -> Any:
    """The map a thing is held by."""
    by = page(held, moment)
    if not name.startswith("part."):
        return by
    own = np.eye(4)
    own[:3, :3] *= max(ease(moment, GROWN), 1e-3)
    own[:3, 3] = held[f"{name.removeprefix('part.')}.points"].mean(axis=0)
    return by @ own


def stage(held: Mapping[str, Any]) -> None:
    """Every thing, held by its map at every moment."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, into = bpy.context.scene, view.group("Animal")
    for name, (shapes, faces, colour) in things(held).items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(shapes[0].tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", [name not in ("outlines", "scan")] * len(faces))
        thing = bpy.data.objects.new(name, mesh)
        thing.color = colour
        into.objects.link(thing)
        if len(shapes) > 1:
            for n, shape in enumerate(shapes):
                thing.shape_key_add(name=f"{n}").data.foreach_set("co", shape.astype(np.float32).ravel())
        thing.rotation_mode = "QUATERNION"
        for moment in range(1, LAST + 1):
            if moment == 1 or moment >= PAINTED or (name.startswith("part.") and GROWN[0] <= moment <= GROWN[1] + 1):
                thing.location, thing.rotation_quaternion, thing.scale = Matrix(place(held, name, moment).tolist()).decompose()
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
    faults, count = [], 0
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
            by = place(held, name, frame)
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
        raise SystemExit(f"triceratops view: {faults[0]}")
    return count


def read(pieces: Path, skin: Path) -> dict[str, Any]:
    """The parts and the joined skin."""
    with np.load(pieces, allow_pickle=False) as one, np.load(skin, allow_pickle=False) as other:
        held = {name: one[name] for name in one.files} | {f"skin.{name}": other[name] for name in other.files}
    held["skull.points"], held["skull.faces"] = surfaced(held["skull.field"], held["skull.low"], float(held["skull.cell"]))
    return held


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse a skin that is not the one the table drawn beside it was written with."""
    if len(held["skin.points"]) != table["skin"]["corners"]:
        raise SystemExit("triceratops view: the skin is not the one the table was written with")


# The film.


def person(x: float, z: float, into: Any, size: float = SIZE) -> list[Any]:
    """Somebody 175 cm tall, as flat shapes."""
    tall = TALL * size
    shapes = [(-0.13, 0.13, 0.48, 0.84), (-0.12, -0.015, 0.0, 0.5), (0.015, 0.12, 0.0, 0.5), (-0.185, -0.14, 0.42, 0.83), (0.14, 0.185, 0.42, 0.83)]
    out = [view.bar("Person", x + a * tall, x + b * tall, z + c * tall, z + d * tall, 1.0, PERSON, into) for a, b, c, d in shapes]
    return [*out, view.ball("Person", (x, 1.0, z + 0.93 * tall), 0.07 * tall, PERSON, into)]


def captions(into: Any) -> None:
    """The words of the film, each while it is so."""
    left, top = BOX[0] + 0.3, BOX[3]
    view.words("A first standing draft of a Triceratops", left, top - 0.62, 0.46, into)
    for first, last, said in (
        (1, SHAPED[0], "The published outlines of its bones, and its scanned skull, standing"),
        (SHAPED[0] + 1, GROWN[0], "An alligator's flesh goes over the outlines"),
        (GROWN[0] + 1, PAINTED - 1, "Hands, feet, the skull's skin, and what had to be guessed"),
        (PLAIN, LAST, "The draft, joined into one skin. The person is 175 cm tall"),
    ):
        lasting(view.words(said, left, top - 1.05, 0.25, into, SOFT), first, last)
    for n, (colour, said) in enumerate(KINDS.values()):
        z = top - 1.05 - 0.33 * n
        lasting(view.bar("Key", left, left + 0.4, z - 0.01, z + 0.15, 2.0, paint(colour), into), PAINTED, PLAIN - 1)
        lasting(view.words(said, left + 0.55, z, 0.22, into, SOFT), PAINTED, PLAIN - 1)
    for one in person(5.75, SOLES, into):
        lasting(one, PLAIN, LAST)
    view.words(OWN, left, BOX[2] + 0.45, 0.155, into, SOFT)
    view.words(CREDIT, left, BOX[2] + 0.18, 0.118, into, SOFT)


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
         "-frames:v", str(LAST), "-r", str(RATE), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The pictures.


def fresh() -> Any:
    """A page by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    return view.group("Page")


def laid(name: str, points: Any, faces: Any, turn: Any, at: tuple[float, float], about: Any, size: float, colour: Any, into: Any, smooth: bool = True) -> None:
    """A surface on a page, turned, with one of its places at a place of the page."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((size * (points - about) @ (turn @ UPRIGHT).T + [at[0], 0.0, at[1]]).tolist(), [], faces.tolist())
    mesh.polygons.foreach_set("use_smooth", [smooth] * len(faces))
    thing = bpy.data.objects.new(name, mesh)
    thing.color = colour
    into.objects.link(thing)


FIRST, FIRST_SHEET = (-6.6, 6.6, -1.2, 11.6), (1440, 1396)


def first(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> None:
    """The draft from nearly ahead, and from its side beside a person."""
    left = FIRST[0] + 0.3
    ground, skin = np.array([HUB, soles(held), 0.0]), table["skin"]
    view.words("A Triceratops, standing", left, 10.85, 0.5, into)
    view.words(f"A first draft, {skin['long'] / 100:.1f} metres long and {skin['hip'] / 100:.1f} metres high at the hip, with its back level", left, 10.43, 0.23, into, SOFT)
    for name, (points, faces), colour in (("whole", (held["skin.points"], held["skin.faces"]), TONE), ("eyes", eyes(), DARK)):
        laid(f"near.{name}", points, faces, coat.seen_from(48.0, 12.0), (-0.2, 5.55), ground, 0.0155, colour, into)
        laid(f"side.{name}", points, faces, coat.seen_from(0.0, 0.0), (-0.75, 0.45), ground, SIZE, colour, into)
    person(5.35, 0.45, into)
    view.words("175 cm", 5.35, 0.1, 0.18, into, SOFT, "CENTER")
    view.words(OWN, left, -0.65, 0.165, into, SOFT)
    view.words(CREDIT, left, -0.95, 0.12, into, SOFT)


SECOND, SECOND_SHEET = (-6.6, 6.6, -1.1, 11.9), (1440, 1418)


def second(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> None:
    """Which skin is which, and the outlines and the skull under it with the place its weight is over."""
    left = SECOND[0] + 0.3
    ground, side = np.array([HUB, soles(held), 0.0]), coat.seen_from(0.0, 0.0)
    view.words("What each part of its surface comes from", left, 11.2, 0.42, into)
    for n, (name, (colour, said)) in enumerate(KINDS.items()):
        z = 10.75 - 0.34 * n
        view.bar("Key", left, left + 0.4, z - 0.01, z + 0.15, 2.0, paint(colour), into)
        view.words(f"{said}: {100 * table['skin']['kinds'][name]:.0f}%", left + 0.55, z, 0.21, into, SOFT)
    for name, (points, faces) in split(held).items():
        laid(f"kind.{name}", points, faces, side, (0.0, 5.45), ground, SIZE, paint(KINDS[name][0]), into)
    view.words("The published outlines and the scanned skull, posed", left, 4.75, 0.21, into, SOFT)
    laid("outlines", *outlines(held), side, (0.0, 0.5), ground, SIZE, BONE, into, False)
    laid("scan", held["scan.points"], held["scan.faces"], side, (0.0, 0.5), ground, SIZE, BONE, into, False)
    ahead, share = table["balance"]["told"]
    x = SIZE * (ahead - HUB)
    view.bar("Middle", x - 0.02, x + 0.02, 0.5, 4.0, -4.0, INK, into)
    view.words(f"Its weight is over this line: {100 * share:.0f}% on the hands", x, 0.12, 0.2, into, INK, "CENTER")
    view.words(OWN, left, -0.55, 0.165, into, SOFT)
    view.words(CREDIT, left, -0.85, 0.12, into, SOFT)


PARTS = ("trunk", "neck", "upper arm", "forearm", "thigh", "shank", "all")
WAYS = {"plain": ("#8a8578", "With as much flesh as the alligator has"), "middle": ("#257de0", "With as much as the middle crocodilian, as the Triceratops is given")}
WIDE, MOST, ROW, THICK = 8.0, 2.0, 0.72, 0.22


def amount(table: Mapping[str, Any], way: str, part: str) -> float:
    """How many times as much as it does the caiman's part is told to hold."""
    one = table["trial"][part]
    if way == "middle":
        return float(one["holds"])
    return float(one["plain"][0] if part != "all" else one["plain"])


def bars(table: Mapping[str, Any]) -> dict[str, tuple[float, float, float, Any]]:
    """Every bar of the chart: where it begins and ends, how high it is, and its colour."""
    return {
        f"bar.{way}.{part}": (0.0, WIDE * amount(table, way, part) / MOST, ROW * (len(PARTS) - n - 0.5) + 0.14 * (1 - 2 * m), paint(colour))
        for n, part in enumerate(PARTS)
        for m, (way, (colour, _)) in enumerate(WAYS.items())
    }


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The third picture."""
    left, top = -1.9, ROW * len(PARTS)
    off = 100.0 * (amount(table, "middle", "all") - 1.0)
    view.words(f"Tried on a caiman, the body comes out {abs(off):.0f}% too {'full' if off > 0 else 'thin'}", left, top + 1.75, 0.36, into)
    view.words("How many times as much room each part is told to take as the caiman's own skin does, from its bones' outlines alone", left, top + 1.38, 0.18, into, QUIET)
    for n, (colour, said) in enumerate(WAYS.values()):
        z = top + 0.9 - 0.3 * n
        view.bar("Key", left, left + 0.35, z, z + 0.12, 2.0, paint(colour), into)
        view.words(said, left + 0.45, z, 0.18, into)
    for n in range(5):
        value = 0.5 * n
        thick = 0.02 if value == 1.0 else 0.008
        view.bar("Rule", WIDE * value / MOST - thick, WIDE * value / MOST + thick, 0.0, top + 0.1, 1.0 if value == 1.0 else 6.0, INK if value == 1.0 else coat.GRID, into)
        view.words("just right" if value == 1.0 else f"{value:g}", WIDE * value / MOST, -0.27, 0.17, into, INK if value == 1.0 else QUIET, "CENTER")
    for n, part in enumerate(PARTS):
        view.words("whole body" if part == "all" else part, -0.15, ROW * (len(PARTS) - n - 0.5) - 0.06, 0.2, into, INK, "RIGHT")
    for name, (x0, x1, z, colour) in bars(table).items():
        view.bar(name, x0, x1, z - 0.5 * THICK, z + 0.5 * THICK, 2.0, colour, into)
        _, way, part = name.split(".")
        # A number that the line for "just right" would cross goes beyond it.
        one = WIDE / MOST
        view.words(f"{amount(table, way, part):.2f}", (one if one - 0.45 < x1 < one else x1) + 0.06, z - 0.055, 0.16, into, QUIET)
    view.words("One caiman. Head, tail, hands and feet were not tried. Nothing like this can be asked of a Triceratops.", left, -0.68, 0.17, into, QUIET)
    view.words("Skins and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · not reviewed by a specialist", left, -0.96, 0.13, into, QUIET)
    return (left - 0.2, 8.5, -1.18, top + 2.25)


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


def box(low: tuple[float, float, float], high: tuple[float, float, float]) -> tuple[Any, Any]:
    points, faces = join.box(low, high)
    return points, faces.astype(np.int64)


def made() -> dict[str, Any]:
    """A made-up animal: a box for its trunk, one for a toe on each side, a guess that stands half out of the trunk, and a round skull told by a grid."""
    parts = {"trunk": (box((-60.0, -40.0, -30.0), (60.0, 40.0, 30.0)), "carried"), "right.toe1": (box((0.0, -60.0, 12.0), (40.0, -35.0, 24.0)), "outline"), "left.toe1": (box((0.0, -60.0, -24.0), (40.0, -35.0, -12.0)), "outline"), "nose": (box((-80.0, -10.0, -10.0), (-40.0, 10.0, 10.0)), "guessed")}
    low, cell = np.array([40.0, -25.0, -25.0]), 1.0
    grid = low + cell * np.stack(np.meshgrid(*[np.arange(51)] * 3, indexing="ij"), axis=-1)
    field = np.linalg.norm(grid - [65.0, 0.0, 0.0], axis=-1) - 18.0
    held: dict[str, Any] = {"pieces": np.array([*parts, "skull"]), "kinds": np.array([*(kind for _, kind in parts.values()), "scan"]), "skull.field": field.astype(np.float32), "skull.low": low, "skull.cell": np.array(cell)}
    held |= {f"{name}.points": one[0] for name, (one, _) in parts.items()} | {f"{name}.faces": one[1] for name, (one, _) in parts.items()}
    bones = np.concatenate([box((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))[0], box((5.0, -50.0, 15.0), (30.0, -45.0, 20.0))[0]])
    held |= {"trunk.bare": 0.5 * parts["trunk"][0][0], "scan.points": 0.5 * parts["trunk"][0][0] + [65.0, 0.0, 0.0], "scan.faces": parts["trunk"][0][1], "bones.points": bones, "bones.whose": np.array(["Torso"] * 8 + ["toe1"] * 8)}
    held["skull.points"], held["skull.faces"] = surfaced(held["skull.field"], low, cell)
    return held


def timed(held: Mapping[str, Any]) -> None:
    """Hold what is drawn when, how the animal turns and where its parts grow to, to what the film is to show."""
    names = set(things(held))
    parts, flesh, kinds = ({name for name in names if name.startswith(start)} for start in ("part.", "flesh.", "kind."))
    bones = {"outlines", "scan"}
    want = {1: bones, SHAPED[0]: bones, SHAPED[1]: bones | flesh, GROWN[1]: bones | flesh | parts, PAINTED: kinds, PLAIN - 1: kinds, PLAIN: {"whole", "eyes"}, LAST: {"whole", "eyes"}}
    for moment, some in want.items():
        if {name for name in names if shown(name, moment)} != some:
            raise SystemExit(f"triceratops view: not what is to be drawn at {moment}")
    half = [(a + b) / 2 for a, b in ((PAINTED, PLAIN), (PLAIN, LAST))]
    if [turned(moment) for moment in (1, PAINTED, *half, PLAIN, LAST)] != [0.0, 0.0, 180.0, 180.0, 360.0, 360.0]:
        raise SystemExit("triceratops view: it does not turn once in each part")
    by, every = page(held, GROWN[1]), things(held)
    for name in parts:
        grown, want_ = place(held, name, GROWN[1]), held[f"{name.removeprefix('part.')}.points"]
        if np.abs(every[name][0][0] @ grown[:3, :3].T + grown[:3, 3] - (want_ @ by[:3, :3].T + by[:3, 3])).max() > EXACT:
            raise SystemExit(f"triceratops view: {name} does not grow into its place")


def nudged(thing: Any, by: float) -> None:
    """Move one corner of a thing, in every shape it has."""
    for data in [block.data for block in thing.data.shape_keys.key_blocks] if thing.data.shape_keys else [thing.data.vertices]:
        data[0].co.x += by
    thing.data.update()
    (thing.data.shape_keys or thing.data).update_tag()


def checked_join(held: Mapping[str, Any]) -> dict[str, Any]:
    """Join the boxes and the ball, and fail unless they hold what they should and every corner is told as what it is."""
    rough = joined(held, 2.0, 2.0, 0)
    ball = 4.0 / 3.0 * np.pi * 18.0**3
    # The trunk reaches 13 into the ball: what is left out of it is a cap 23 high.
    alone = ball - np.pi * 13.0**2 * (18.0 - 13.0 / 3.0)
    want = 120 * 80 * 60 + 2 * 40 * 20 * 12 + 20 * 20 * 20 + alone
    room, _ = soft.held(rough["points"], rough["faces"])
    if abs(room / want - 1.0) > 0.02 or abs(rough["litres"].sum() * 1000.0 / want - 1.0) > 0.04:
        raise SystemExit(f"triceratops view: joined boxes hold {room:.0f} and {1000 * rough['litres'].sum():.0f}, and not {want:.0f}")
    names = [str(name) for name in rough["names"]]
    nose, skull = (rough["points"][rough["of"] == names.index(name)] for name in ("nose", "skull"))
    if not len(nose) or nose[:, 0].max() > -60.0 - 0.5 * CLEAR or nose[:, 0].min() > -78.0:
        raise SystemExit("triceratops view: what is guessed is not told from what lies on a known part")
    if skull[:, 0].min() < 55.0 or abs(skull[:, 0].max() - 83.0) > 1.5:
        raise SystemExit("triceratops view: the skull's corners are not told as the skull's")
    skin = joined(held, 2.0, 2.0, 30)
    if not 0.9 * room < soft.held(skin["points"], skin["faces"])[0] < room or skin["moved"][1] < 2.0:
        raise SystemExit("triceratops view: the edges were not taken off")
    if skin["let"][1] > 0.0:
        raise SystemExit("triceratops view: the skin was let out over an outline that is well inside it")
    spur = np.array([[0.0, 44.0, 0.0]])
    over = let_out(skin["points"], skin["faces"], spur)
    top = over[np.hypot(over[:, 0], over[:, 2]) < 2.0][:, 1].max()
    if not 44.0 + 0.8 * LEAST < top < 44.0 + 2.5 * LEAST:
        raise SystemExit(f"triceratops view: over a spur 44 high the skin is {top:.2f} high")
    return skin


def tested() -> dict[str, int]:
    """Join the boxes, and spoil the saved scene and the chart one thing at a time, and fail if any of it is not noticed."""
    held = made()
    held |= {f"skin.{name}": one for name, one in checked_join(held).items()}
    timed(held)
    noticed = 0

    def expect(faults: list[str], what: str) -> None:
        nonlocal noticed
        if not any(what in one for one in faults):
            raise SystemExit(f"triceratops view: not noticed: {what}")
        noticed += 1

    with tempfile.TemporaryDirectory() as folder:
        count = saved(held, Path(folder) / "made.blend")
    for name in ("outlines", "scan", "flesh.trunk", "part.skull", "part.left.toe1", "kind.carried", "kind.scan", "kind.guessed", "whole", "eyes"):
        thing = bpy.data.objects[name]
        colour = tuple(thing.color)
        thing.color = (0.0, 1.0, 0.0, 1.0)
        expect(held_up(held, (1,))[0], f"{name}: not in its colour")
        thing.color = colour
        nudged(thing, 5.0)
        expect(held_up(held, (126,))[0], f"{name}: not in its place")
        nudged(thing, -5.0)
    if held_up(held, MOMENTS)[0]:
        raise SystemExit("triceratops view: put right again, the scene is still at fault")
    key = bpy.data.objects["flesh.trunk"].data.shape_keys
    key.animation_data_clear()
    key.key_blocks["1"].value = 0.0
    expect(held_up(held, (92,))[0], "flesh.trunk: not in its place")
    whole = bpy.data.objects["whole"]
    whole.animation_data_clear()
    whole.hide_render = False
    expect(held_up(held, (1,))[0], "whole: drawn at 1")
    expect(held_up(held, (300,))[0], "whole: not in its place")
    bpy.data.objects.remove(bpy.data.objects["kind.guessed"])
    expect(held_up(held, (1,))[0], "no kind.guessed")
    table: dict[str, Any] = {"trial": {part: {"holds": 0.8 + 0.1 * n, "plain": [0.9 + 0.15 * n, 0.3]} for n, part in enumerate(PARTS[:-1])} | {"all": {"holds": 1.1, "plain": 1.2}}}
    charted(table, fresh())
    bpy.context.view_layer.update()
    if misdrawn(table):
        raise SystemExit(f"triceratops view: {misdrawn(table)[0]}")
    wrong = json.loads(json.dumps(table))
    wrong["trial"]["shank"]["holds"] += 0.05
    expect(misdrawn(wrong), "bar.middle.shank: not as long")
    one = bpy.data.objects["bar.plain.neck"]
    one.color = (0.0, 1.0, 0.0, 1.0)
    expect(misdrawn(table), "bar.plain.neck: not in its colour")
    bpy.data.objects.remove(one)
    expect(misdrawn(table), "no bar.plain.neck")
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
        print(json.dumps({"corners": len(skin["points"]), "specks": int(skin["specks"]), "moved": skin["moved"].round(2).tolist(), "let": skin["let"].round(3).tolist()}))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    held = read(args.pieces, args.skin)
    as_told(table, held)
    said: dict[str, Any] = {"corners_held": saved(held, args.out / "triceratops.blend"), "pictures": []}
    if args.film:
        letters = view.group("Words")
        captions(letters)
        said["film"] = str(filmed(args.out / "triceratops.mp4", (bpy.data.collections["Animal"], letters)))

    def published(name: str) -> tuple[Path, Path | None]:
        said["pictures"].append(str(views / f"{name}.png"))
        return views / f"{name}.png", args.publish / f"{name}.webp" if args.publish else None

    for name, draw, edge, sheet in (("triceratops", first, FIRST, FIRST_SHEET), ("kinds", second, SECOND, SECOND_SHEET)):
        group = fresh()
        draw(table, held, group)
        path, webp = published(name)
        view.only(group)
        view.draw(path, view.side_camera("Page", *edge, *sheet), *sheet, webp)
    group = fresh()
    around = charted(table, group)
    bpy.context.view_layer.update()
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"triceratops view: {faults[0]}")
    path, webp = published("trial")
    step.flat(group, around, path, webp)
    print(json.dumps(said))


if __name__ == "__main__":
    main()
