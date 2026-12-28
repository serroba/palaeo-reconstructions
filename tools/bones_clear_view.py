"""Draw the published legs in the hip walk study's walks with every bone that passes through another marked, and film four of the walks side by side.

Run from the repository root, after `tools/bones_hip_walk.py` has written
the walks' poses and `tools/bones_clear.py` has measured them:

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_clear_view.py -- --publish docs/bones/v12 --film
    blender --background --factory-startup --python-exit-code 1 --python tools/bones_clear_view.py -- --self-test

Nothing is solved or measured for the pictures. Every walk is drawn from
the matrices the walking tool wrote, and every bone is the surface the
measuring tool kept beside its measures, hung on its part and moved with
it. A bone is red in the frames the measures say it passes through a bone
of the other leg, and amber in the frames they say it passes through a
bone of the pelvis and no bone of the other leg. A bone of the pelvis is
amber in the frames a bone of a leg passes through it.

Four walks are set side by side, seen from in front and played together:
the leg as published, then with its hips at the scanned width and its
mass centre on the midline, then with its feet set in until their lines
are as far apart as the published leg has them, then with both feet on
one line. Over them is a strip for each walk, from its first frame to its
last, red and amber where that happens. The first picture is one frame of
that film. The second sets two frames of the four walks one over the
other: standing, and a lifted foot passing the leg that stands.

The scene is saved, opened again and checked before anything is drawn
from it, three ways: each part against the matrix it was set from, each
bone's colour against the measures, and each pair of bones against
Blender's own search for triangles that overlap, which is another program
than the one that measured them. `--self-test` needs no deposit: it does
the same with made-up blocks that move through each other, and then
spoils the saved scene four ways to see each noticed.

Needs Blender, and ffmpeg for the film.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_view as view
import bpy
import numpy as np
from bones import clear
from bones.made_up import block
from bones_view import BONE, FPS, INK, LEG_CREDIT, PALE, RED, SOFT
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v12" / "clear.json"
WALKED = ROOT / "docs" / "bones" / "v11" / "walk.json"
SERIES = ROOT / "build" / "bones" / "v12" / "clear.npz"
POSES = ROOT / "build" / "bones" / "v11" / "film.npz"
BLEND = ROOT / "build" / "bones" / "v12" / "clear.blend"
OUT = ROOT / "build" / "bones" / "v12" / "views"
ANIMAL = "Legs and pelvis of MOR 555 as the joint file sets them · the left foot's toe is the right one's mirror image · one toe of three"
OWN = "Hips set apart and feet set in by the hip walk study · every frame a pose that would stay up if it stopped · not how an animal walks · not reviewed by a specialist"
# A bone that passes through a bone of the pelvis, the pelvis's bones, and the strips' ground: all of a walk, and where both feet are down.
AMBER = (0.92, 0.56, 0.04, 1.0)
HIP = (0.70, 0.76, 0.82, 1.0)
FAINT = (0.90, 0.905, 0.91, 1.0)
DOWN = (0.78, 0.79, 0.81, 1.0)
# From the model's axes, X forward, Y up and Z to the right, to Blender's: X forward, Z up, Y to the left.
TO_BLENDER = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
# A quarter turn about the upright that brings what faced along X to face the camera, which looks along Y.
FACING = np.array([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
# The four walks of the film, and what is said under each.
FILMED = (
    ("file", "As published"),
    ("wide_midline.0", "Hips at the scanned width"),
    ("wide_midline.2", "and the feet set in"),
    ("wide_midline.4", "and both feet on one line"),
)
# How far apart the film's four walks stand, how wide and tall the film is in pixels, and what it shows in metres.
PITCH = 1.4
FILM_PX = (1080, 1856)
EDGE, FOOT, TOP = 3.0, -1.45, 8.9
# The strips: where they start and end across the picture, how high the lowest stands, how far apart they are and how tall one is.
STRIP = (-2.75, 2.75)
STRIP_UP, STRIP_PITCH, STRIP_TALL = 4.55, 0.62, 0.32
# The second picture: how far under the film it is drawn, and how far over its lower row its upper row stands.
STILLS_UP, ROW = -20.0, 4.95
# How near the saved file's parts have to be to the matrices they were set from, in metres, and its colours to the ones they were set to.
SAVED = 1e-4
SHADE = 1e-4
# How far towards the camera marks and words are drawn: nearer than any bone comes.
NEAR = -30.0


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--walked", type=Path, default=WALKED, help="the hip walk study's table, which says what each frame of a walk is doing")
    parser.add_argument("--series", type=Path, default=SERIES, help="every frame's measures and the surfaces measured, from tools/bones_clear.py")
    parser.add_argument("--poses", type=Path, default=POSES, help="the walks' poses, from tools/bones_hip_walk.py")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the scene is saved before it is drawn")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP, and what the saved scene was found to hold")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up blocks that move through each other, and spoil the saved scene four ways, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def shift(x: float, y: float, z: float) -> np.ndarray:
    """A matrix that moves a thing, in Blender's axes."""
    out = np.eye(4)
    out[:3, 3] = (x, y, z)
    return out


def stretches(held: Sequence[bool]) -> list[tuple[int, int]]:
    """Each run of frames in which something holds, as its first frame and the one after its last, counted from nothing."""
    out, start = [], None
    for frame, one in enumerate([*held, False]):
        if one and start is None:
            start = frame
        if not one and start is not None:
            out.append((start, frame))
            start = None
    return out


def shades(series: Mapping[str, Any], walk: str, parts: Sequence[str], hips: Sequence[str]) -> dict[str, np.ndarray]:
    """Each bone's colour in each frame of a walk, from the measures: red through the other leg, amber through the pelvis, and its own colour if neither."""
    pairs = [str(name).split("/") for name in series["pairs"]]
    hung = [str(name).split("/") for name in series["pelvis_pairs"]]
    legs, pelvis = np.asarray(series[f"{walk}.crossing"]) > 0, np.asarray(series[f"{walk}.pelvis.crossing"]) > 0
    out: dict[str, np.ndarray] = {}
    for part in parts:
        through_leg = legs[:, [k for k, pair in enumerate(pairs) if part in pair]].any(axis=1)
        through_hip = pelvis[:, [k for k, (name, _) in enumerate(hung) if name == part]].any(axis=1)
        own = PALE if part.endswith("_L") else BONE
        out[part] = np.where(through_leg[:, None], RED, np.where(through_hip[:, None], AMBER, own))
    for bone in hips:
        through = pelvis[:, [k for k, (_, name) in enumerate(hung) if name == bone]].any(axis=1)
        out[bone] = np.where(through[:, None], AMBER, HIP)
    return out


@dataclass
class Staged:
    """One walk drawn somewhere: which walk, what each part's handle was set to, which object each bone is, and what colour each was given."""

    walk: str
    handles: dict[str, np.ndarray] = field(default_factory=dict)
    things: dict[str, str] = field(default_factory=dict)
    colours: dict[str, np.ndarray] = field(default_factory=dict)


def stage(
    name: str,
    walk: str,
    world: np.ndarray,
    order: Sequence[str],
    where: np.ndarray,
    meshes: Mapping[str, bpy.types.Mesh],
    hips: Sequence[str],
    pelvis: str,
    colours: Mapping[str, np.ndarray],
    into: Any,
    frames: Sequence[int],
    played: bool,
) -> Staged:
    """A handle for each part with its bones hung on it, set and coloured at one frame or at every frame."""
    made = Staged(walk)
    for at, segment in enumerate(order):
        shown = list(hips) if segment == pelvis else ([segment] if segment in meshes else [])
        if not shown:
            continue
        handle = bpy.data.objects.new(f"{name}.{segment}", None)
        handle.rotation_mode = "QUATERNION"
        handle.empty_display_size = 0.05
        into.objects.link(handle)
        set_to = np.array([where @ TO_BLENDER @ world[frame, at] @ TO_BLENDER.T for frame in frames])
        made.handles[handle.name] = set_to
        for frame, matrix in zip(frames, set_to, strict=True):
            handle.matrix_basis = Matrix(matrix.tolist())
            if played:
                handle.keyframe_insert(data_path="location", frame=frame + 1)
                handle.keyframe_insert(data_path="rotation_quaternion", frame=frame + 1)
                handle.keyframe_insert(data_path="scale", frame=frame + 1)
        for bone in shown:
            thing = bpy.data.objects.new(f"{name}.bone.{bone}", meshes[bone])
            thing.parent = handle
            into.objects.link(thing)
            made.things[bone] = thing.name
            made.colours[thing.name] = np.array([colours[bone][frame] for frame in frames])
            for frame in frames:
                thing.color = tuple(float(number) for number in colours[bone][frame])
                if played:
                    thing.keyframe_insert(data_path="color", frame=frame + 1)
    return made


def mesh_of(name: str, corners: np.ndarray, faces: np.ndarray) -> bpy.types.Mesh:
    """A mesh of corners given in the model's axes."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(view.blender(np.asarray(corners, dtype=np.float64)).tolist(), [], np.asarray(faces).astype(int).tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    return mesh


def tree_of(thing: bpy.types.Object) -> BVHTree:
    """Blender's search tree over a bone's triangles where the scene has them now."""
    mesh = thing.data
    flat = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", flat)
    corners = flat.reshape(-1, 3) @ np.array(thing.matrix_world)[:3, :3].T + np.array(thing.matrix_world)[:3, 3]
    faces = np.empty(3 * len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("vertices", faces)
    return BVHTree.FromPolygons(corners.tolist(), faces.reshape(-1, 3).tolist(), all_triangles=True)


def held_up(staged: Sequence[Staged], series: Mapping[str, Any], frames: Sequence[int], played: Sequence[int]) -> dict[str, Any]:
    """What the scene that is open holds, against what was set and what was measured.

    At each frame asked for, counted from nothing: how far each part's
    handle is from the matrix it was set from, how many bones are not the
    colour they were given, and for every pair of bones that was measured
    whether Blender's own search finds triangles of the two that overlap
    where the measures say they cross. `played` says which frame of what
    was set each of those frames is.
    """
    scene = bpy.context.scene
    pairs = [str(name).split("/") for name in series["pairs"]]
    hung = [str(name).split("/") for name in series["pelvis_pairs"]]
    worst, off_colour, asked, differ = 0.0, [], 0, []
    ours_total = theirs_total = grazing_total = only_grazing = of_them = 0
    for frame, at in zip(frames, played, strict=True):
        scene.frame_set(frame + 1)
        bpy.context.view_layer.update()
        for one in staged:
            for name, set_to in one.handles.items():
                worst = max(worst, float(np.abs(np.array(bpy.data.objects[name].matrix_world) - set_to[at]).max()))
            for name, given in one.colours.items():
                if float(np.abs(np.array(bpy.data.objects[name].color) - given[at]).max()) > SHADE:
                    off_colour.append(f"{name} at frame {frame + 1}")
            trees = {bone: tree_of(bpy.data.objects[name]) for bone, name in one.things.items()}
            for key, both in (("", pairs), ("pelvis.", hung)):
                measured = np.asarray(series[f"{one.walk}.{key}crossing"])[frame]
                grazed = np.asarray(series[f"{one.walk}.{key}grazing"])[frame]
                for k, (first, second) in enumerate(both):
                    theirs, ours = len(trees[first].overlap(trees[second])), int(measured[k])
                    asked += 1
                    ours_total, theirs_total, grazing_total = ours_total + ours, theirs_total + theirs, grazing_total + int(grazed[k])
                    if ours == 0 and grazed[k] > 0:
                        only_grazing, of_them = only_grazing + 1, of_them + int(theirs > 0)
                    if unlike(theirs, ours, int(grazed[k])):
                        differ.append(f"{one.walk} frame {frame + 1} {first}/{second}: {ours} pairs measured, {theirs} by Blender")
    return {
        "segments": sum(len(one.handles) for one in staged),
        "bones": sum(len(one.things) for one in staged),
        "at_frames": [frame + 1 for frame in frames],
        "worst_m": float(f"{worst:.2g}"),
        "stops_above_m": SAVED,
        "off_colour": off_colour,
        "pairs_asked": asked,
        "pairs_crossing_by_the_measures": ours_total,
        "pairs_grazing_by_the_measures": grazing_total,
        "pairs_overlapping_by_blender": theirs_total,
        "pairs_of_bones_only_grazing": only_grazing,
        "of_them_blender_finds_crossing": of_them,
        "differ": differ,
    }


def unlike(theirs: int, ours: int, grazing: int) -> bool:
    """Whether Blender's search and the measures disagree on two bones: one finds triangles of the two that cross and the other none.

    Where the measures find the two only grazing, sharing less than the
    floor, Blender's search may have them either way and that is no
    disagreement.
    """
    return (theirs > 0) != (ours > 0) and not (ours == 0 and grazing > 0)


def failing(found: Mapping[str, Any]) -> str | None:
    """Why a scene that was opened again is not what was set and measured, or None."""
    if found["worst_m"] > SAVED:
        return f"the saved file's parts are up to {found['worst_m']:.3g} m from where they were set"
    if found["off_colour"]:
        return f"{len(found['off_colour'])} bones are not the colour the measures give them, the first {found['off_colour'][0]}"
    if found["differ"]:
        return f"Blender's own search and the measures do not agree on {len(found['differ'])} pairs of bones, the first {found['differ'][0]}"
    return None


def saved_and_opened(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)


def self_test() -> None:
    """Stage two made-up legs of one block each and a pelvis of one, moved through each other, and see the saved scene held up and four spoiled ones noticed."""
    low, high = (0.013, 0.013, 0.1), (0.413, 0.413, 0.5)
    parts = {"block": clear.joined([block(low, high)]), "block_L": clear.joined([block((0.013, 0.013, -0.5), (0.413, 0.413, -0.1))])}
    hips = {"hip": clear.joined([block((0.063, 0.513, -0.2), (0.363, 0.713, 0.2))])}
    order = ["block", "block_L", "pelvis"]
    # The right block goes left through the left one and back, and in the last frame up into the pelvis.
    moves = [(0.0, 0.0, 0.0), (0.03, 0.02, -0.33), (0.03, 0.02, -0.47), (0.0, 0.0, 0.0), (0.03, 0.27, -0.13), (0.03, 0.27, -0.33)]
    world = np.array([[np.eye(4)] * 3] * len(moves))
    world[:, 0, :3, 3] = moves
    at = {"block": 0, "block_L": 1}
    series: dict[str, Any] = {"pairs": np.array(["block/block_L"]), "pelvis_pairs": np.array(["block/hip", "block_L/hip"])}
    series["made.crossing"] = np.array([[clear.crossed(parts["block"].at(world[frame, 0]), parts["block_L"].at(world[frame, 1]))[0]] for frame in range(len(moves))])
    series["made.pelvis.crossing"] = np.array([[clear.crossed(parts[part].at(world[frame, at[part]]), hips["hip"])[0] for part in at] for frame in range(len(moves))])
    series["made.grazing"], series["made.pelvis.grazing"] = np.zeros_like(series["made.crossing"]), np.zeros_like(series["made.pelvis.crossing"])
    if (series["made.crossing"][:, 0] > 0).tolist() != [False, True, True, False, False, True] or (series["made.pelvis.crossing"] > 0).tolist() != [[False, False]] * 4 + [[True, False]] * 2:
        raise SystemExit("bones clear view: the made-up blocks do not cross where they were made to")
    every = list(range(len(moves)))

    def small(staged: Staged) -> None:
        """The right block's own surface made a tenth of its size about its middle, so that it passes through nothing."""
        mesh = bpy.data.objects[staged.things["block"]].data
        middle = np.mean([np.array(v.co) for v in mesh.vertices], axis=0)
        for corner in mesh.vertices:
            corner.co = (middle + 0.1 * (np.array(corner.co) - middle)).tolist()

    def large(staged: Staged) -> None:
        """The hip's own surface made three times its size about its middle, so that it passes through both blocks where they rest."""
        mesh = bpy.data.objects[staged.things["hip"]].data
        middle = np.mean([np.array(v.co) for v in mesh.vertices], axis=0)
        for corner in mesh.vertices:
            corner.co = (middle + 3.0 * (np.array(corner.co) - middle)).tolist()

    def moved_after(staged: Staged) -> None:
        handle = bpy.data.objects[next(iter(staged.handles))]
        for frame in every:
            bpy.context.scene.frame_set(frame + 1)
            handle.location[2] += 0.01
            handle.keyframe_insert(data_path="location", frame=frame + 1)

    def one_colour(staged: Staged) -> None:
        thing = bpy.data.objects[staged.things["block_L"]]
        for frame in every:
            thing.color = PALE
            thing.keyframe_insert(data_path="color", frame=frame + 1)

    spoiled: dict[str, tuple[Callable[[Staged], None] | None, str | None]] = {
        "as it was made": (None, None),
        "a part moved after it was set": (moved_after, "from where they were set"),
        "a bone left its own colour": (one_colour, "not the colour the measures give them"),
        "a bone made too small to pass through anything": (small, "Blender's own search and the measures do not agree"),
        "a bone made so large that it passes through one it should clear": (large, "Blender's own search and the measures do not agree"),
    }
    with tempfile.TemporaryDirectory() as folder:
        for said, (spoil, wanted) in spoiled.items():
            bpy.ops.wm.read_factory_settings(use_empty=True)
            scene = view.studio()
            scene.frame_start, scene.frame_end = 1, len(moves)
            into = view.group("Made up")
            meshes = {name: mesh_of(name, shape.corners, shape.faces) for name, shape in (*parts.items(), *hips.items())}
            staged = stage("made", "made", world, order, shift(0.0, 0.0, 0.0) @ FACING, meshes, list(hips), "pelvis", shades(series, "made", list(parts), list(hips)), into, every, True)
            if len(staged.things) != 3 or len(staged.handles) != 3:
                raise SystemExit("bones clear view: the made-up blocks were not all staged")
            if spoil is not None:
                spoil(staged)
            saved_and_opened(Path(folder) / "made.blend")
            why = failing(held_up([staged], series, every, every))
            if (why is None) != (wanted is None) or (wanted is not None and why is not None and wanted not in why):
                raise SystemExit(f"bones clear view: the made-up scene, {said}, was found to be: {why}")
    red = shades(series, "made", list(parts), list(hips))
    # In the last frame the right block is through the left one and through the hip at once, and through the other leg is the colour it takes.
    if [tuple(row) == RED for row in red["block"]] != [False, True, True, False, False, True] or tuple(red["block"][4]) != AMBER or tuple(red["block_L"][4]) != PALE:
        raise SystemExit("bones clear view: the made-up blocks were not given the colours their crossings call for")
    if [tuple(row) == AMBER for row in red["hip"]] != [False] * 4 + [True] * 2 or tuple(red["block_L"][5]) != RED:
        raise SystemExit("bones clear view: the made-up blocks were not given the colours their crossings call for")
    cases = ((0, 0, 0), (3, 0, 0), (0, 3, 0), (3, 3, 0), (3, 0, 2), (0, 0, 2), (0, 3, 2))
    if [unlike(*case) for case in cases] != [False, True, True, False, False, False, True]:
        raise SystemExit("bones clear view: two bones that only graze were not taken as they should be")
    if stretches([False, True, True, False, True]) != [(1, 3), (4, 5)] or stretches([]) != []:
        raise SystemExit("bones clear view: a run of frames was not found where it is")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoiled) - 1, "blender": bpy.app.version_string}))


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    walked = json.loads(args.walked.read_text(encoding="utf-8"))
    poses = np.load(args.poses, allow_pickle=False)
    series = np.load(args.series, allow_pickle=False)
    walks = [str(name) for name in poses["walks"]]
    mark = clear.marked(poses, walks)
    if walks != list(table["walks"]) or mark != table["source"]["poses"]["sha256_of_matrices"] or str(series["marked"]) != mark:
        raise SystemExit("bones clear view: the walks' poses are not the ones the table and the measures were written from")
    if any(walk not in walks for walk, _ in FILMED):
        raise SystemExit("bones clear view: a walk the pictures show was not found")
    count = table["walks"][FILMED[0][0]]["frames"]
    moves = walked["cases"]["file"]["walk"]["moves"]
    doing = ["standing"]
    for move in moves:
        doing += [move["says"]] * move["frames"]
    if len(doing) != count or any(table["walks"][walk]["frames"] != count for walk, _ in FILMED):
        raise SystemExit("bones clear view: the walks' moves do not make up their frames")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = view.studio()
    scene.frame_start, scene.frame_end, scene.render.fps = 1, count, FPS
    args.out.mkdir(parents=True, exist_ok=True)
    order = [str(name) for name in poses["segments"]]
    pelvis = str(poses["pelvis"][0])
    parts, hips = [str(name) for name in series["parts"]], [str(name) for name in series["hips"]]
    meshes = {name: mesh_of(name, series[f"shape.{name}.corners"], series[f"shape.{name}.faces"]) for name in (*parts, *hips)}
    cases = walked["cases"]
    every = list(range(count))
    # The two frames the second picture shows: standing, and a lifted foot passing the leg that stands in the walk on one line, where the two overlap
    # most. The first and the last stretch on one foot step out of standing and back into it, and are not a foot passing.
    standing = 0
    lifted = [one for one in table["walks"][FILMED[-1][0]]["stretches"] if one["down"] != "both" and one["least_beside_m"] is not None][1:-1]
    if not lifted:
        raise SystemExit("bones clear view: the walk on one line has no step in which a lifted foot passes the other")
    passing = min(lifted, key=lambda one: one["least_beside_m"])["least_beside_frame"] - 1

    def in_front(at_x: float, walk: str, up: float = 0.0) -> np.ndarray:
        """Facing the camera, with the place midway between the feet's lines at a place across the picture."""
        lines = cases[walk.split(".")[0]]["feet"]["lines_z"]
        return shift(at_x + sum(lines.values()) / len(lines), 0.0, up) @ FACING

    def told_under(walk: str, said: str, at_x: float, up: float, into: Any) -> None:
        one = table["walks"][walk]
        view.words(said, at_x, up - 0.34, 0.112, into, INK, align="CENTER", y=NEAR)
        view.words(f"hips {one['hips_m']:.2f} m · feet {one['feet_lines_m']:.2f} m apart", at_x, up - 0.51, 0.098, into, SOFT, align="CENTER", y=NEAR)
        counted = (
            (RED, f"through the other leg: {one['legs']['through_frames']}"),
            (AMBER, f"through the pelvis: {one['pelvis']['through_frames']}"),
            (None, f"through neither: {one['clear_frames']} of {one['frames']}"),
        )
        # A count is told in the words' own grey, with a square of its colour before it.
        for row, (colour, text) in enumerate(counted):
            low = up - 0.69 - 0.16 * row
            if colour is not None:
                view.bar("Swatch", at_x - 0.6, at_x - 0.52, low, low + 0.08, NEAR, colour, into)
            view.words(text, at_x - 0.47, low, 0.095, into, SOFT, y=NEAR)

    def credits(left: float, up: float, into: Any) -> None:
        for k, credit in enumerate((LEG_CREDIT, ANIMAL, OWN)):
            view.words(credit, left, up - 0.13 * k, 0.074, into, SOFT, y=NEAR)

    # The film's scene: four walks from in front, and a strip for each over them.
    film = view.group("Film")
    staged: list[Staged] = []
    span = (STRIP[1] - STRIP[0]) / count
    for k, (walk, said) in enumerate(FILMED):
        at_x = (k - (len(FILMED) - 1) / 2) * PITCH
        colours = shades(series, walk, parts, hips)
        staged.append(stage(f"front{k}", walk, poses[f"{walk}.world"], order, in_front(at_x, walk), meshes, hips, pelvis, colours, film, every, True))
        told_under(walk, said, at_x, 0.0, film)
        low = STRIP_UP + (len(FILMED) - 1 - k) * STRIP_PITCH
        one = table["walks"][walk]
        view.words(f"{said} · feet {one['feet_lines_m']:.2f} m apart", STRIP[0], low + STRIP_TALL + 0.05, 0.1, film, INK, y=NEAR)
        view.bar("Strip", STRIP[0], STRIP[1], low, low + STRIP_TALL, 6.0, FAINT, film)
        both_down = np.asarray(poses[f"{walk}.down"], dtype=bool).all(axis=1)
        legs = (np.asarray(series[f"{walk}.crossing"]) > 0).any(axis=1)
        hung = (np.asarray(series[f"{walk}.pelvis.crossing"]) > 0).any(axis=1)
        if int(legs.sum()) != one["legs"]["through_frames"] or int(hung.sum()) != one["pelvis"]["through_frames"] or int(both_down.sum()) != one["feet_down"]["both"]:
            raise SystemExit(f"bones clear view: the measures of {walk} are not the ones its table sums")
        # Each layer is drawn half a centimetre nearer than the one under it: the studio darkens a surface beside a step in depth, and a step that small it does not.
        for held, lane, depth, colour in ((both_down, (0.0, STRIP_TALL), 5.995, DOWN), (legs, (0.17, 0.30), 5.99, RED), (hung, (0.03, 0.13), 5.99, AMBER)):
            for first, after in stretches(held.tolist()):
                view.bar("Run", STRIP[0] + first * span, STRIP[0] + after * span, low + lane[0], low + lane[1], depth, colour, film)
    view.bar("Ground", -EDGE + 0.15, EDGE - 0.15, -0.025, 0.0, 6.0, SOFT, film)
    cursor = view.bar("Cursor", -0.007, 0.007, STRIP_UP - 0.06, STRIP_UP + (len(FILMED) - 1) * STRIP_PITCH + STRIP_TALL + 0.03, 5.985, INK, film)
    cursor.name = "Cursor"
    for frame in every:
        cursor.location = (STRIP[0] + (frame + 0.5) * span, 0.0, 0.0)
        cursor.keyframe_insert(data_path="location", frame=frame + 1)
    left = -EDGE + 0.18
    view.words("Do the bones clear each other?", left, TOP - 0.42, 0.25, film, y=NEAR)
    lines = (
        "The published legs in four of the walks the hip walk study found, seen from in front.",
        "The animal's right is on your left. Every frame is a pose that would stay up if it stopped.",
        "Red: a bone that passes through a bone of the other leg in this frame.",
        "Amber: a bone that passes through a bone of the pelvis, or a bone of the pelvis a leg passes through.",
        "The strips: each walk from its first frame to its last, red and amber where that happens,",
        "darker grey where both feet are on the ground. The dark line is the frame shown.",
    )
    for k, line in enumerate(lines):
        view.words(line, left, TOP - 0.72 - 0.19 * k, 0.116, film, SOFT, y=NEAR)
    now = view.words("", left, STRIP_UP - 0.3, 0.14, film, INK, y=NEAR)
    now.name = "Now"
    credits(left, FOOT + 0.31, film)
    view.side_camera("Film", -EDGE, EDGE, FOOT, TOP, *FILM_PX).name = "Film"

    # The second picture's scene: the four walks at two frames, standing over a foot passing.
    stills = view.group("Stills")
    stilled: list[tuple[Staged, int]] = []
    for row, (frame, says) in enumerate(((standing, "Standing, before the first step"), (passing, "A lifted foot passing the leg that stands"))):
        up = STILLS_UP + (1 - row) * ROW
        view.words(f"{says} · frame {frame + 1} of {count}", left, up + 4.05, 0.15, stills, INK, y=NEAR)
        view.bar("Ground", -EDGE + 0.15, EDGE - 0.15, up - 0.025, up, 6.0, SOFT, stills)
        for k, (walk, said) in enumerate(FILMED):
            at_x = (k - (len(FILMED) - 1) / 2) * PITCH
            colours = shades(series, walk, parts, hips)
            stilled.append((stage(f"still{row}{k}", walk, poses[f"{walk}.world"], order, in_front(at_x, walk, up), meshes, hips, pelvis, colours, stills, [frame], False), frame))
            one = table["walks"][walk]
            view.words(said, at_x, up - 0.3, 0.112, stills, INK, align="CENTER", y=NEAR)
            view.words(f"hips {one['hips_m']:.2f} m · feet {one['feet_lines_m']:.2f} m apart", at_x, up - 0.47, 0.098, stills, SOFT, align="CENTER", y=NEAR)
    top = STILLS_UP + ROW + 5.5
    view.words("Standing, and a foot passing", left, top - 0.3, 0.25, stills, y=NEAR)
    still_lines = (
        "The four walks of the film at two of their frames, seen from in front. The animal's right is on your left.",
        "Red: a bone that passes through a bone of the other leg. Amber: a bone that passes through a bone of the pelvis,",
        "or a bone of the pelvis a leg passes through. The walking study carries a lifted foot straight forward.",
    )
    for k, line in enumerate(still_lines):
        view.words(line, left, top - 0.6 - 0.19 * k, 0.116, stills, SOFT, y=NEAR)
    credits(left, STILLS_UP - 0.78, stills)
    stills_box = (-EDGE, EDGE, STILLS_UP - 1.2, top + 0.1)
    stills_px = (1500, 2 * round(1500 * (stills_box[3] - stills_box[2]) / (stills_box[1] - stills_box[0]) / 2))
    view.side_camera("Stills", *stills_box, *stills_px).name = "StillsCamera"

    # Saved, opened again and held against the matrices, the measures and Blender's own search before anything is drawn.
    saved_and_opened(args.blend)
    scene = bpy.context.scene
    checked = sorted({standing, passing, count // 2, count - 1})
    found = held_up(staged, series, checked, checked)
    for one, frame in stilled:
        # A still holds one frame, whatever frame the scene is at.
        other = held_up([one], series, [frame], [0])
        found["worst_m"] = max(found["worst_m"], other["worst_m"])
        found["off_colour"] += other["off_colour"]
        found["differ"] += other["differ"]
        for key in ("segments", "bones", "pairs_asked", "pairs_crossing_by_the_measures", "pairs_grazing_by_the_measures", "pairs_overlapping_by_blender", "pairs_of_bones_only_grazing", "of_them_blender_finds_crossing"):
            found[key] += other[key]
    why = failing(found)
    if why or scene.frame_end != count:
        raise SystemExit(f"bones clear view: opened again, {why or 'the scene has not the walk\'s frames'}")
    film, stills = bpy.data.collections["Film"], bpy.data.collections["Stills"]
    now = bpy.data.objects["Now"]

    def at_frame(frame: int) -> None:
        scene.frame_set(frame + 1)
        now.data.body = f"frame {frame + 1} of {count} · {doing[frame]}"
        bpy.context.view_layer.update()

    at_frame(passing)
    view.only(film)
    width = 1500
    high = 2 * round(width * FILM_PX[1] / FILM_PX[0] / 2)
    view.draw(args.out / "clear.png", bpy.data.objects["Film"], width, high, args.publish / "clear.webp" if args.publish else None)
    view.only(stills)
    view.draw(args.out / "poses.png", bpy.data.objects["StillsCamera"], *stills_px, args.publish / "poses.webp" if args.publish else None)
    drawn = {
        "about": "what the picture tool found when it opened its saved scene again, before it drew anything from it: how many parts it held against the matrices"
        " the walking tool wrote and at which frames, the most any was off in metres and how far off stops the tool, how many bones it held against the colour"
        " the measures give them, and for how many pairs of bones it asked Blender's own search whether their triangles overlap. differ lists the pairs on which"
        " that search and the measures do not agree whether the two cross, and any stops the tool. The counts of pairs of triangles are told and not held to each other:"
        " those the measures count as crossing, those the measures find only grazing, which share less than the floor, and those Blender's search finds."
        " pairs_of_bones_only_grazing counts the pairs of bones that only graze and nowhere cross, which that search may have either way",
        "version": table["version"],
        "blender": bpy.app.version_string,
        "walks": [walk for walk, _ in FILMED],
        "pictures_show_frames": {"standing": standing + 1, "passing": passing + 1},
        "frames": count,
        "reopened": found,
    }
    if args.publish:
        (args.publish / "drawn.json").write_text(json.dumps(drawn, indent=2) + "\n", encoding="utf-8")
    said: dict[str, Any] = {"pictures": [str(args.out / "clear.png"), str(args.out / "poses.png")], "blend": str(args.blend), **drawn}
    del said["about"]
    if not args.film:
        print(json.dumps(said))
        return
    folder = args.out / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    view.only(film)
    scene.render.image_settings.file_format = "PNG"
    scene.display.render_aa = "8"
    scene.camera = bpy.data.objects["Film"]
    scene.render.resolution_x, scene.render.resolution_y = FILM_PX
    for frame in every:
        at_frame(frame)
        scene.render.filepath = str(folder / f"{frame + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    made = args.out / "clear.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(folder / "%04d.png"), "-frames:v", str(count)]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(made)],
        check=True,
    )
    print(json.dumps({**said, "film": str(made)}))


if __name__ == "__main__":
    main()
