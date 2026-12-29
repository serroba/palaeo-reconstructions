"""Build the adult's skin on the published leg bones in Blender, so that moving a bone moves the skin, and draw it.

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_skin_view.py -- --publish docs/bones/v16 --film

It reads the table and the arrays that `tools/bones_skin.py` wrote, the
walk's poses and the bones' shapes, and saves a scene of its own. The
adult's own study is not opened.

In the scene every published segment is a handle with its bones hung on
it. The skin follows an armature of thirteen bones, each lying where the
rig's own bones lie at rest. Nine of them hang on the handles, so whoever
turns a handle turns the skin with it. The other four are the helpers at
the hips and knees: each hangs on the bone before it and is turned half of
the way to the bone behind it, by Blender's own constraints.

The saved file is opened again, and every corner of every skin and bone is
held against the same corner worked out from the table tool's matrices.
Nothing is drawn if any is off. `--self-test` does the same for a made-up
leg and spoils it, with no deposit and no study.
"""

from __future__ import annotations

import argparse
import json
import math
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
from bones import skin
from bones.simm import moved
from bones_hip_walk_view import FACING, TO_BLENDER, mesh_of, shift
from bones_view import BONE, FPS, INK, LEG_CREDIT, PALE, RED, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v16" / "skin.json"
WORN = ROOT / "build" / "bones" / "v16" / "worn.npz"
POSES = ROOT / "build" / "bones" / "v11" / "film.npz"
SHAPES = ROOT / "build" / "bones" / "v12" / "clear.npz"
BLEND = ROOT / "build" / "bones" / "v16" / "skin.blend"
OUT = ROOT / "build" / "bones" / "v16" / "views"
WALK = "wide_midline.0"
LEGS = {"R": ("femur", "tibiotarsus", "meta", "pes"), "L": ("femur_L", "tibiotarsus_L", "meta_L", "pes_L")}
HIPS = ("ilium_R3", "ilium_L3", "pubis3", "ischium_R3", "ischium_L3")
PELVIS = "pelvis"
SKIN_CREDIT = "Skin: model by AnimalAnimator.com, CC BY 4.0, refitted here and hung on other bones"
ANIMAL = "Leg bones of MOR 555, hips set as wide as those of RGM.792000 · the skin is an artist's, its shares and all"
OWN = "Every frame a pose that would stay up if it stopped · not how an animal walks · not reviewed by a specialist"
GHOST = (0.36, 0.52, 0.44, 0.30)
# The body behind the legs, fainter still.
BEHIND = (0.55, 0.58, 0.60, 0.16)
RIGHT_SKIN = (0.50, 0.62, 0.52, 1.0)
LEFT_SKIN = (0.80, 0.72, 0.52, 1.0)
PAIR = {"R": RIGHT_SKIN, "L": LEFT_SKIN, "trunk": BEHIND}
FAINT = (0.86, 0.87, 0.89, 1.0)
# How near every corner of the opened scene has to be to where the table tool puts it, in metres.
SAVED = 1e-4
NEAR = -30.0
# How high the lowest corner of the published toe bones is while the foot is down, which is where the ground is drawn.
UNDER = -0.10
# How far ahead of the hips and behind them the body is drawn where the legs are seen from in front, in metres.
TRUNK = 1.0
FILM_PX = (1080, 1856)
EDGE = 3.0
# The film's side view: how high its ground is, where its hips are kept and what of the animal it shows, forward and back of the hips.
SIDE_UP, SIDE_AT = 3.42, 0.35
# The film's two walks from in front: how large they are drawn, where they stand and how high their ground is.
FRONT, FRONT_AT, FRONT_UP = 0.72, 1.5, 0.35
FOOT, TOP = -1.72, 8.59


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--worn", type=Path, default=WORN, help="the hung skin, from tools/bones_skin.py")
    parser.add_argument("--poses", type=Path, default=POSES, help="the walks' poses, from tools/bones_hip_walk.py")
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones' shapes, from tools/bones_clear.py")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the scene is saved before it is drawn")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the pictures here as WebP, and what the saved scene was found to hold")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="hang a made-up skin on made-up bones and spoil it, with no table")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


@dataclass(frozen=True)
class Worn:
    """The hung skin: what each carrier of it goes with, and the line it is drawn along at rest."""

    points: np.ndarray
    shares: np.ndarray
    carriers: list[str]
    follows: list[str]
    before: list[str]
    behind: list[str]
    onto: np.ndarray
    lines: np.ndarray


@dataclass
class Staged:
    """One animal in the scene: the names of its things, and where every corner of them has to be, frame by frame."""

    frames: list[int]
    handles: dict[str, np.ndarray] = field(default_factory=dict)
    # Each skin object with the points of the skin it has, and each bone object with its corners and its segment.
    skins: dict[str, np.ndarray] = field(default_factory=dict)
    bones: dict[str, tuple[np.ndarray, int]] = field(default_factory=dict)
    # Where the skin's points and the segments are, for each frame, in Blender's axes.
    wanted: Callable[[int], np.ndarray] = lambda _: np.empty((0, 3))
    placed: Callable[[int], np.ndarray] = lambda _: np.empty((0, 4, 4))


def as_blender(matrix: np.ndarray) -> np.ndarray:
    """A matrix between things in the model's axes, as one between the same things in Blender's."""
    out: np.ndarray = TO_BLENDER @ matrix @ TO_BLENDER.T
    return out


def turn_only(matrix: np.ndarray) -> np.ndarray:
    """A matrix with what it stretches taken out."""
    out = np.array(matrix, dtype=np.float64)
    out[:3, :3] = skin.turn_in(matrix)
    return out


def set_out(world: np.ndarray, order: Sequence[str], out: float) -> np.ndarray:
    """The segments with each leg set so far to its own side."""
    there = np.array(world, dtype=np.float64)
    for k, name in enumerate(order):
        if name != PELVIS:
            there[..., k, 2, 3] += -out if name.endswith("_L") or name == "ground2" else out
    return there


def dressed(name: str, worn: Worn, faces: np.ndarray) -> tuple[bpy.types.Mesh, np.ndarray]:
    """Some triangles of the skin as a mesh whose corners hold their carriers' shares, and which points of the skin they are."""
    used, by = np.unique(faces, return_inverse=True)
    mesh = mesh_of(name, worn.points[used], by.reshape(-1, 3))
    return mesh, used


def armature(name: str, worn: Worn, handles: Mapping[str, Any], place: np.ndarray, into: Any) -> Any:
    """Bones that lie where the rig's do at rest, hung on the handles so that they go where the handles go."""
    data = bpy.data.armatures.new(name)
    rig = bpy.data.objects.new(name, data)
    into.objects.link(rig)
    rig.matrix_world = Matrix(place.tolist())
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for carrier, (start, end) in zip(worn.carriers, worn.lines, strict=True):
        bone = data.edit_bones.new(carrier)
        bone.head, bone.tail = view.blender(np.array([start, end])).tolist()
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    back = np.linalg.inv(place)
    at = {carrier: k for k, carrier in enumerate(worn.carriers)}

    def hang(carrier: str, on: str, onto: np.ndarray) -> None:
        held = rig.pose.bones[carrier].constraints.new("CHILD_OF")
        held.target = handles[on]
        # A new one of a bone's is asked in the armature's own space, where its inverse means something else.
        held.owner_space = "WORLD"
        held.inverse_matrix = Matrix((as_blender(onto) @ back).tolist())

    for k, carrier in enumerate(worn.carriers):
        if worn.follows[k]:
            hang(carrier, worn.follows[k], worn.onto[k])
            continue
        first, second = at[worn.before[k]], at[worn.behind[k]]
        hang(carrier, worn.follows[first], turn_only(worn.onto[first]))
        # What the bone behind makes of the helper: its turn, and where it takes the joint.
        rest = np.array(data.bones[carrier].matrix_local, dtype=np.float64)
        full = as_blender(worn.onto[second])
        end = np.eye(4)
        end[:3, :3] = as_blender(turn_only(worn.onto[second]))[:3, :3] @ rest[:3, :3]
        end[:3, 3] = (full @ rest)[:3, 3]
        mark = bpy.data.objects.new(f"{name}.{carrier}.end", None)
        mark.empty_display_size = 0.05
        into.objects.link(mark)
        mark.parent = handles[worn.follows[second]]
        mark.matrix_basis = Matrix(end.tolist())
        turned = rig.pose.bones[carrier].constraints.new("COPY_ROTATION")
        turned.target, turned.influence = mark, 0.5
        put = rig.pose.bones[carrier].constraints.new("COPY_LOCATION")
        put.target = mark
    return rig


def stage(
    name: str,
    worn: Worn,
    carried: np.ndarray,
    world: np.ndarray,
    order: Sequence[str],
    where: Callable[[int], np.ndarray],
    meshes: Mapping[str, tuple[bpy.types.Mesh, np.ndarray]],
    shown: Mapping[str, tuple[Any, ...]],
    bones: Mapping[str, tuple[bpy.types.Mesh, np.ndarray, str]],
    colours: Mapping[str, tuple[Any, ...]],
    into: Any,
    frames: Sequence[int],
    played: bool,
) -> Staged:
    """One animal somewhere: a handle for each segment, its bones, the armature that hangs on the handles, and the skin that follows it."""
    out = Staged(list(frames))
    handles: dict[str, Any] = {}
    needed = {follow for follow in worn.follows if follow} | {segment for _, _, segment in bones.values()}
    for k, segment in enumerate(order):
        if segment not in needed:
            continue
        handle = bpy.data.objects.new(f"{name}.{segment}", None)
        handle.rotation_mode, handle.empty_display_size = "QUATERNION", 0.05
        into.objects.link(handle)
        handles[segment] = handle
        set_to = np.array([where(frame) @ as_blender(world[frame, k]) for frame in frames])
        out.handles[handle.name] = set_to
        before = None
        for frame, matrix in zip(frames, set_to, strict=True):
            handle.matrix_basis = Matrix(matrix.tolist())
            # A turn and its opposite are one turn, but a film between two frames would go the long way round.
            if before is not None and handle.rotation_quaternion.dot(before) < 0:
                handle.rotation_quaternion.negate()
            before = handle.rotation_quaternion.copy()
            if played:
                for path in ("location", "rotation_quaternion", "scale"):
                    handle.keyframe_insert(data_path=path, frame=frame + 1)
    for bone, (mesh, corners, segment) in bones.items():
        thing = bpy.data.objects.new(f"{name}.{bone}", mesh)
        thing.parent, thing.color = handles[segment], colours[bone]
        into.objects.link(thing)
        out.bones[thing.name] = (corners, list(order).index(segment))
    rig = armature(f"{name}.rig", worn, handles, where(frames[0]), into)
    for part, colour in shown.items():
        mesh, used = meshes[part]
        thing = bpy.data.objects.new(f"{name}.skin.{part}", mesh)
        into.objects.link(thing)
        if not thing.vertex_groups:
            for k, carrier in enumerate(worn.carriers):
                group = thing.vertex_groups.new(name=carrier)
                held = worn.shares[used, k]
                for corner in np.flatnonzero(held):
                    group.add([int(corner)], float(held[corner]), "REPLACE")
        thing.matrix_world = rig.matrix_world
        thing.color = colour
        follow = thing.modifiers.new("Follow", "ARMATURE")
        follow.object = rig
        out.skins[thing.name] = used
    out.wanted = lambda frame: moved(view.blender(skin.skinned(worn.points, worn.shares, carried[frame])), where(frame))
    out.placed = lambda frame: np.array([where(frame) @ as_blender(matrix) for matrix in world[frame]])
    return out


def corners_of(name: str) -> np.ndarray:
    """An object's corners as the scene draws them."""
    shown = bpy.data.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = shown.to_mesh()
    flat = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", flat)
    shown.to_mesh_clear()
    return moved(flat.reshape(-1, 3), np.array(shown.matrix_world, dtype=np.float64))


def held_up(staged: Sequence[Staged], frames: Sequence[int]) -> dict[str, Any]:
    """The opened scene against the arrays: how far any corner of any skin or bone is from where it was worked out to be."""
    worst = {"skin_m": 0.0, "bones_m": 0.0}
    asked = 0
    for one in staged:
        for frame in frames if len(one.frames) > 1 else one.frames:
            bpy.context.scene.frame_set(frame + 1)
            bpy.context.view_layer.update()
            skins, segments = one.wanted(frame), one.placed(frame)
            for name, used in one.skins.items():
                worst["skin_m"] = max(worst["skin_m"], float(np.abs(corners_of(name) - skins[used]).max()))
                asked += len(used)
            for name, (corners, k) in one.bones.items():
                worst["bones_m"] = max(worst["bones_m"], float(np.abs(corners_of(name) - moved(view.blender(corners), segments[k])).max()))
                asked += len(corners)
    return {"skins": sum(len(one.skins) for one in staged), "bones": sum(len(one.bones) for one in staged), "corners_asked": asked, "at_frames": [frame + 1 for frame in frames], **worst, "stops_above_m": SAVED}


def failing(found: Mapping[str, Any]) -> str | None:
    for what in ("skin", "bones"):
        if not found[f"{what}_m"] <= SAVED:
            return f"a corner of the {what} is {found[f'{what}_m']:.3g} m from where it was worked out to be"
    if not found["skins"] or not found["bones"]:
        return "the scene has no skin or no bones"
    return None


def saved_and_opened(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)


def runs(on: Sequence[bool]) -> list[tuple[int, int]]:
    """Where a row of yes and no says yes: from which place to before which."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(on, dtype=np.int64), [0]])))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def box(low: Sequence[float], high: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """A box's eight corners and its twelve triangles, facing out."""
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=np.float64)
    sides = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return corners, np.array([(a, b, c) for a, b, c, d in sides] + [(a, c, d) for a, b, c, d in sides], dtype=np.int64)


def self_test() -> None:
    """Hang a tube of skin on a made-up pelvis and thigh with a helper between them, move them, and see the saved scene held up and spoiled ones noticed."""
    rings = np.linspace(2.0, 0.0, 9)
    around = [(0.2, 0.0), (0.0, 0.2), (-0.2, 0.0), (0.0, -0.2)]
    points = np.array([[x, y, z] for y in rings for x, z in around])
    faces = np.array([tri for k in range(8) for a in range(4) for tri in ((4 * k + a, 4 * k + (a + 1) % 4, 4 * k + 4 + a), (4 * k + (a + 1) % 4, 4 * k + 4 + (a + 1) % 4, 4 * k + 4 + a))])
    # The body holds the top, the thigh the bottom, and the helper what lies about the joint at one metre up.
    thigh = np.clip((1.4 - points[:, 1]) / 0.8, 0.0, 1.0)
    helper = np.clip(0.5 - np.abs(points[:, 1] - 1.0), 0.0, 0.5)
    shares = np.column_stack([(1 - thigh) * (1 - helper), thigh * (1 - helper), helper])
    joint = np.array([0.0, 1.0, 0.0])
    # The bone it is hung on lies lower, leans, and is half as long again.
    laid = skin.laid(skin.Line(joint, np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.0, 1.0])), skin.Line(np.array([0.1, 0.9, 0.0]), np.array([0.5, -0.5, 0.2]), np.array([0.0, 0.0, 1.0])))
    body = skin.shifted(np.array([0.1, -0.1, 0.0]))
    worn = Worn(points, shares, ["body", "thigh.R", "hip.R"], ["pelvis", "femur", ""], ["", "", "body"], ["", "", "thigh.R"], np.array([body, laid, np.eye(4)]), np.array([[joint, joint + [0.5, 0.0, 0.0]], [joint, [0.0, 0.0, 0.0]], [joint, [0.0, 0.7, 0.1]]]))
    count = 7
    world = np.tile(np.eye(4), (count, 2, 1, 1))
    for frame in range(count):
        lean = 0.3 * frame
        world[frame, 0, :3, 3] = (0.2 * frame, 0.05 * frame, 0.0)
        world[frame, 1, :3, :3] = np.array([[math.cos(lean), -math.sin(lean), 0.0], [math.sin(lean), math.cos(lean), 0.0], [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.0, 0.0], [0.0, math.cos(lean / 3), -math.sin(lean / 3)], [0.0, math.sin(lean / 3), math.cos(lean / 3)]])
        world[frame, 1, :3, 3] = (0.2 * frame, 0.05 * frame, 0.02 * frame)

    def matrices(at: np.ndarray) -> np.ndarray:
        first, second = at[0] @ body, at[1] @ laid
        return np.array([first, second, skin.between(first, second, joint)])

    carried = np.array([matrices(at) for at in world])
    every = list(range(count))

    def first(staged: Staged, kind: str) -> Any:
        return bpy.data.objects[next(iter(getattr(staged, kind)))]

    def rig(_: Staged) -> Any:
        return bpy.data.objects["made.rig"]

    def handle_moved(staged: Staged) -> None:
        handle = bpy.data.objects["made.femur"]
        for frame in every:
            bpy.context.scene.frame_set(frame + 1)
            handle.location[2] += 0.01
            handle.keyframe_insert(data_path="location", frame=frame + 1)

    def let_go(staged: Staged) -> None:
        first(staged, "skins").modifiers.clear()

    def reweighted(staged: Staged) -> None:
        first(staged, "skins").vertex_groups["thigh.R"].add([0], 0.4, "REPLACE")

    def whole_turn(staged: Staged) -> None:
        next(one for one in rig(staged).pose.bones["hip.R"].constraints if one.type == "COPY_ROTATION").influence = 1.0

    def unplaced(staged: Staged) -> None:
        bones = rig(staged).pose.bones["hip.R"].constraints
        bones.remove(next(one for one in bones if one.type == "COPY_LOCATION"))

    def unhung(staged: Staged) -> None:
        bones = rig(staged).pose.bones["thigh.R"].constraints
        bones.remove(bones[0])

    def thick(staged: Staged) -> None:
        first(staged, "skins").modifiers["Follow"].use_deform_preserve_volume = True

    def dented(staged: Staged) -> None:
        first(staged, "bones").data.vertices[3].co[0] += 0.001

    def stripped(staged: Staged) -> None:
        for name in staged.skins:
            bpy.data.objects.remove(bpy.data.objects[name])
        staged.skins.clear()

    spoiled: dict[str, tuple[Callable[[Staged], None] | None, str | None]] = {
        "as it was made": (None, None),
        "a handle moved after it was set": (handle_moved, "a corner of the skin"),
        "the skin let go of its bones": (let_go, "a corner of the skin"),
        "a corner given another share": (reweighted, "a corner of the skin"),
        "a helper that takes the whole turn": (whole_turn, "a corner of the skin"),
        "a helper that is not kept at its joint": (unplaced, "a corner of the skin"),
        "a bone of the armature let go of its handle": (unhung, "a corner of the skin"),
        "a skin mixed another way than the arrays mix it": (thick, "a corner of the skin"),
        "a bone with one corner a millimetre off": (dented, "a corner of the bones"),
        "no skin at all": (stripped, "no skin or no bones"),
    }
    # Turned to face the camera, moved, made smaller and going forward as it is played.
    place = lambda frame: shift(1.0 - 0.1 * frame, 0.5, 2.0, 0.7) @ FACING
    seen = 0.0
    with tempfile.TemporaryDirectory() as folder:
        for said, (spoil, wanted) in spoiled.items():
            bpy.ops.wm.read_factory_settings(use_empty=True)
            scene = view.studio()
            scene.frame_start, scene.frame_end = 1, count
            into = view.group("Made up")
            solids = {"pelvis_bone": (*box((-0.3, -0.1, -0.1), (0.3, 0.1, 0.1)), "pelvis"), "thigh_bone": (*box((-0.1, -0.9, -0.1), (0.1, 0.1, 0.1)), "femur")}
            bones = {name: (mesh_of(name, corners, tris), corners, segment) for name, (corners, tris, segment) in solids.items()}
            meshes = {"all": dressed("all", worn, faces)}
            made = stage("made", worn, carried, world, ["pelvis", "femur"], place, meshes, {"all": GHOST}, bones, dict.fromkeys(bones, BONE), into, every, True)
            if spoil is not None:
                spoil(made)
            saved_and_opened(Path(folder) / "made.blend")
            found = held_up([made], every)
            why = failing(found)
            if (why is None) != (wanted is None) or (wanted is not None and why is not None and wanted not in why):
                raise SystemExit(f"bones skin view: the made-up scene, {said}, was found to be: {why}")
            if spoil is None:
                seen = max(found["skin_m"], found["bones_m"])
    if runs([False, True, True, False, True]) != [(1, 3), (4, 5)] or runs([]) != []:
        raise SystemExit("bones skin view: a run of frames was not found where it is")
    there = set_out(np.tile(np.eye(4), (2, 3, 1, 1)), ["pelvis", "femur", "femur_L"], 0.5)[:, :, 2, 3]
    if there.tolist() != [[0.0, 0.5, -0.5]] * 2:
        raise SystemExit("bones skin view: the legs were not set out to their own sides")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoiled) - 1, "worst_m": float(f"{seen:.2g}"), "blender": bpy.app.version_string}))


def told(row: Mapping[str, Any], name: str) -> str:
    return f"{100 * row[name]['farthest_m']:.0f} cm"


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    held, poses, shapes = (np.load(path, allow_pickle=False) for path in (args.worn, args.poses, args.shapes))
    mark = table["source"]["poses"]["sha256_of_matrices"]
    if str(held["marked"]) != mark or str(shapes["marked"]) != mark or table["source"]["poses"]["walk"] != WALK:
        raise SystemExit("bones skin view: the arrays were not written from the walk the table was")
    worn = Worn(held["points"], held["shares"], *([str(name) for name in held[key]] for key in ("carriers", "follows", "before", "behind")), held["onto"], held["lines"])
    order = [str(name) for name in poses["segments"]]
    world, by = np.asarray(poses[f"{WALK}.world"], dtype=np.float64), np.asarray(poses[f"{WALK}.by"], dtype=np.float64)
    count = len(world)
    outs = dict(zip([str(name) for name in held["cases"]], held["out"].tolist(), strict=True))
    crossing = {name: np.asarray(held[f"{name}.through"])[:, 0] > 0 for name in ("as_scanned", "set_out")}
    cases = table["cases"]
    if any(int(on.sum()) != cases[name]["through"]["any"] or abs(outs[name] - cases[name]["set_out_m"]) > 1e-5 for name, on in crossing.items()):
        raise SystemExit("bones skin view: the arrays are not the ones the table sums")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = view.studio()
    scene.frame_start, scene.frame_end, scene.render.fps = 1, count, FPS
    args.out.mkdir(parents=True, exist_ok=True)
    legs = {side: held[f"faces.leg.{side}"] for side in LEGS}
    # What the body holds of the skin near the hips, to stand faintly behind the legs.
    of_body = worn.shares.argmax(axis=1)[held["faces"]] == worn.carriers.index("body")
    ahead = np.abs(worn.points[held["faces"], 0] - worn.lines[worn.carriers.index("body"), 0, 0]) < TRUNK
    trunk = held["faces"][(of_body.any(axis=1) & ahead.all(axis=1))]
    meshes = {"all": dressed("skin.all", worn, held["faces"]), "trunk": dressed("skin.trunk", worn, trunk), **{side: dressed(f"skin.{side}", worn, faces) for side, faces in legs.items()}}
    bones: dict[str, tuple[bpy.types.Mesh, np.ndarray, str]] = {}
    for name in (*LEGS["R"], *LEGS["L"], *HIPS):
        corners = np.asarray(shapes[f"shape.{name}.corners"], dtype=np.float64)
        bones[name] = (mesh_of(name, corners, shapes[f"shape.{name}.faces"]), corners, PELVIS if name in HIPS else name)
    plain: dict[str, tuple[Any, ...]] = {name: PALE if name in LEGS["L"] else BONE for name in bones}
    red: dict[str, tuple[Any, ...]] = dict.fromkeys(bones, RED)
    every = list(range(count))
    hips = float(world[0, order.index("femur"), 0, 3])
    middle = float(world[0, order.index("femur"), 2, 3] + world[0, order.index("femur_L"), 2, 3]) / 2

    def from_the_side(at_x: float, up: float, size: float = 1.0) -> Callable[[int], np.ndarray]:
        """The animal's right side to the camera, its hips kept in place and the published toes on a level."""
        return lambda frame: shift(at_x - size * (hips + float(by[frame][0] - by[0][0])), 0.0, up - size * UNDER, size)

    def in_front(at_x: float, up: float, size: float = 1.0) -> Callable[[int], np.ndarray]:
        """Facing the camera, the middle between its hips at a place across the picture."""
        return lambda _: shift(at_x + size * middle, 0.0, up - size * UNDER, size) @ FACING

    def hung(name: str, case: str, where: Callable[[int], np.ndarray], shown: Mapping[str, tuple[Any, ...]], drawn: Sequence[str], colours: Mapping[str, tuple[Any, ...]], into: Any, frames: Sequence[int]) -> Staged:
        return stage(name, worn, held[f"{case}.carried"], set_out(world, order, outs[case]), order, where, meshes, shown, {bone: bones[bone] for bone in drawn}, colours, into, frames, len(frames) > 1)

    def credits(left: float, up: float, into: Any) -> None:
        for k, credit in enumerate((SKIN_CREDIT, f"{LEG_CREDIT} · {ANIMAL.split(' · ')[0]}", OWN)):
            view.words(credit, left, up - 0.13 * k, 0.078, into, SOFT, y=NEAR)

    # The film: the walk from the side with the skin over the bones, and under it the legs' skin from in front, as scanned and set out.
    film = view.group("Film")
    left = -EDGE + 0.18
    staged = [hung("side", "as_scanned", from_the_side(SIDE_AT, SIDE_UP), {"all": GHOST}, list(bones), plain, film, every)]
    view.bar("Ground", -EDGE, EDGE, SIDE_UP - 0.025, SIDE_UP, 6.0, SOFT, film)
    ground = bpy.data.objects.new("Ground by", None)
    film.objects.link(ground)
    for k in range(-14, 24):
        tick = view.bar("Tick", 0.5 * k - 0.01, 0.5 * k + 0.01, SIDE_UP - 0.13, SIDE_UP - 0.03, NEAR, SOFT, film)
        tick.parent = ground
    for frame in every:
        ground.location = (SIDE_AT - hips - float(by[frame][0] - by[0][0]), 0.0, 0.0)
        ground.keyframe_insert(data_path="location", frame=frame + 1)
    for name, at_x, case, says in (("scan", -FRONT_AT, "as_scanned", "hips as scanned"), ("aside", FRONT_AT, "set_out", f"each leg {outs['set_out']:.2f} m farther out")):
        staged.append(hung(name, case, in_front(at_x, FRONT_UP, FRONT), PAIR, (), plain, film, every))
        view.bar("Ground", at_x - 1.35, at_x + 1.35, FRONT_UP - 0.02, FRONT_UP, 6.0, SOFT, film)
        view.words(says, at_x, FRONT_UP - 0.36, 0.13, film, INK, align="CENTER", y=NEAR)
        told_of = cases[case]["through"]
        view.words(f"skin of one leg through the other: {told_of['any']} of {told_of['frames']} frames", at_x, FRONT_UP - 0.54, 0.098, film, SOFT, align="CENTER", y=NEAR)
        low, first, wide = FRONT_UP - 0.84, at_x - 1.3, 2.6
        view.bar("Strip", first, first + wide, low, low + 0.16, 6.0, FAINT, film)
        for start, after in runs(crossing[case].tolist()):
            view.bar("Run", first + start * wide / count, first + after * wide / count, low, low + 0.16, 5.99, RED, film)
        cursor = view.bar("Cursor", -0.008, 0.008, low - 0.04, low + 0.2, 5.98, INK, film)
        for frame in every:
            cursor.location = (first + (frame + 0.5) * wide / count, 0.0, 0.0)
            cursor.keyframe_insert(data_path="location", frame=frame + 1)
    view.words("The published bones move the adult's skin", left, TOP - 0.36, 0.235, film, y=NEAR)
    lines = (
        "The skin and its shares are the artist's. The joints that move it are the published leg's.",
        "The large view is from the right side, the skin seen through and the hips kept in place. Ticks: every half metre.",
    )
    for k, line in enumerate(lines):
        view.words(line, left, TOP - 0.62 - 0.17 * k, 0.108, film, SOFT, y=NEAR)
    now = view.words("", left, TOP - 1.02, 0.12, film, INK, y=NEAR)
    now.name = "Now"
    below = (
        "The two pairs of legs are the skin alone, from in front, the animal's right on your left. The strip",
        "under each is the whole walk, red where the skin of one leg passes through that of the other.",
    )
    for k, line in enumerate(below):
        view.words(line, left, -0.72 - 0.17 * k, 0.108, film, SOFT, y=NEAR)
    credits(left, FOOT + 0.42, film)
    view.side_camera("Film", -EDGE, EDGE, FOOT, TOP, *FILM_PX).name = "Film"

    # The second picture: the skin solid and the bones red, so that what is seen of a bone is what is outside.
    outside = view.group("Outside")
    base = -20.0
    still = 0
    rows = cases["as_scanned"]["outside"]
    panels = (
        ("Right leg from its outer side", from_the_side(-2.2, base), {"R": RIGHT_SKIN}, LEGS["R"], f"at the ankle, up to {told(rows, 'shin.R')} of the shank and {told(rows, 'metatarsus.R')} of the foot"),
        ("Left leg from its outer side", lambda _: shift(2.2, 0.0, base - UNDER) @ np.diag([-1.0, -1.0, 1.0, 1.0]) @ shift(-hips, 0.0, 0.0), {"L": LEFT_SKIN}, LEGS["L"], f"at the ankle, up to {told(rows, 'shin.L')} of the shank and {told(rows, 'metatarsus.L')} of the foot"),
    )
    stilled = []
    for k, (says, where, shown, drawn, more) in enumerate(panels):
        at_x = (k - 0.5) * 4.4
        stilled.append(hung(f"outside{k}", "as_scanned", where, shown, drawn, red, outside, [still]))
        view.words(says, at_x, base - 0.36, 0.15, outside, INK, align="CENTER", y=NEAR)
        view.words(more, at_x, base - 0.56, 0.1, outside, SOFT, align="CENTER", y=NEAR)
    view.bar("Ground", -4.7, 4.7, base - 0.02, base, 6.0, SOFT, outside)
    view.words("Where the bones come out of the skin", -4.65, base + 4.35, 0.27, outside, y=NEAR)
    for k, line in enumerate(("The published leg bones, red, inside the adult's skin at the walk's first frame. What is seen of a bone is outside the skin.", f"The skin was stretched along each bone and made no thicker. The thigh bones stay inside at every frame. Not seen here: the pubis, {told(rows, 'hips')} out between the legs.")):
        view.words(line, -4.65, base + 4.08 - 0.19 * k, 0.118, outside, SOFT, y=NEAR)
    credits(-4.65, base - 0.86, outside)
    outside_box = (-4.85, 4.85, base - 1.3, base + 4.75)

    # The third: how far apart the legs would have to be, standing and with the feet passing.
    apart = view.group("Apart")
    lower = -40.0
    feet = np.asarray(held["set_out.through"])[:, 3]
    passing = int(feet.argmax())
    clear_of = table["apart"]["clear"]
    for k, (case, says) in enumerate((("as_scanned", "hips as scanned"), ("set_out", f"each leg {outs['set_out']:.2f} m farther out"), ("parted", f"each leg {outs['parted']:.2f} m farther out"))):
        at_x = (k - 1) * 3.2
        stilled.append(hung(f"apart{k}", case, in_front(at_x, lower), PAIR, (), plain, apart, [passing]))
        row = cases[case]["through"] if case in cases else clear_of
        view.words(says, at_x, lower - 0.36, 0.15, apart, INK, align="CENTER", y=NEAR)
        parts_told = "nothing passes through" if row["any"] == 0 else f"thighs {row['thighs']} · shanks {row['shanks']} · feet {row['feet']}"
        view.words(f"{parts_told}, of {row['frames']} frames", at_x, lower - 0.56, 0.1, apart, SOFT, align="CENTER", y=NEAR)
    view.bar("Ground", -4.7, 4.7, lower - 0.02, lower, 6.0, SOFT, apart)
    view.words("How far apart this skin needs the legs to be", -4.65, lower + 4.72, 0.27, apart, y=NEAR)
    for k, line in enumerate((f"The skin of the two legs from in front at frame {passing + 1} of {count}, the animal's right on your left. The counts are of the frames in which", "a part of one leg's skin passes through the same part of the other's. The middle pair's hips are as far apart as the artist's rig has them.")):
        view.words(line, -4.65, lower + 4.45 - 0.19 * k, 0.118, apart, SOFT, y=NEAR)
    credits(-4.65, lower - 0.86, apart)
    apart_box = (-4.85, 4.85, lower - 1.3, lower + 5.12)
    px, apart_px = ((1500, 2 * round(1500 * (one[3] - one[2]) / (one[1] - one[0]) / 2)) for one in (outside_box, apart_box))
    view.side_camera("Outside", *outside_box, *px).name = "OutsideCamera"
    view.side_camera("Apart", *apart_box, *apart_px).name = "ApartCamera"

    saved_and_opened(args.blend)
    scene = bpy.context.scene
    checked = sorted({0, passing, count // 2, count - 1})
    found = held_up([*staged, *stilled], checked)
    why = failing(found)
    if why or scene.frame_end != count:
        raise SystemExit(f"bones skin view: opened again, {why or 'the scene has not the walk\'s frames'}")
    now = bpy.data.objects["Now"]
    down = np.asarray(poses[f"{WALK}.down"], dtype=bool)

    def at_frame(frame: int) -> None:
        scene.frame_set(frame + 1)
        on = "both feet down" if down[frame].all() else ("on the right foot" if down[frame][0] else "on the left foot")
        now.data.body = f"frame {frame + 1} of {count} · {on}"
        bpy.context.view_layer.update()

    pictures = []
    at_frame(passing)
    width = 1500
    for group, camera, name, size in (("Film", "Film", "walk", (width, 2 * round(width * FILM_PX[1] / FILM_PX[0] / 2))), ("Outside", "OutsideCamera", "outside", px), ("Apart", "ApartCamera", "apart", apart_px)):
        view.only(bpy.data.collections[group])
        view.draw(args.out / f"{name}.png", bpy.data.objects[camera], *size, args.publish / f"{name}.webp" if args.publish else None)
        pictures.append(str(args.out / f"{name}.png"))
    drawn = {
        "about": "what the picture tool found when it opened its saved scene again, before it drew anything from it: how many skins and bones it held against"
        " the table tool's matrices, at how many corners and which frames, the most any corner was off in metres, and how far off stops the tool. A skin or a bone"
        " that stands still in a picture is held at that picture's frame",
        "version": table["version"],
        "blender": bpy.app.version_string,
        "walk": WALK,
        "pictures_show_frames": {"walk": passing + 1, "outside": still + 1, "apart": passing + 1},
        "frames": count,
        "reopened": {**found, "skin_m": float(f"{found['skin_m']:.2g}"), "bones_m": float(f"{found['bones_m']:.2g}")},
    }
    if args.publish:
        (args.publish / "drawn.json").write_text(json.dumps(drawn, indent=2) + "\n", encoding="utf-8")
    said: dict[str, Any] = {"pictures": pictures, "blend": str(args.blend), **drawn}
    del said["about"]
    if not args.film:
        print(json.dumps(said))
        return
    folder = args.out / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    view.only(bpy.data.collections["Film"])
    scene.render.image_settings.file_format = "PNG"
    scene.display.render_aa = "8"
    scene.camera = bpy.data.objects["Film"]
    scene.render.resolution_x, scene.render.resolution_y = FILM_PX
    for frame in every:
        at_frame(frame)
        scene.render.filepath = str(folder / f"{frame + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    made = args.out / "skin.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(folder / "%04d.png"), "-frames:v", str(count)]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(made)],
        check=True,
    )
    print(json.dumps({**said, "film": str(made)}))


if __name__ == "__main__":
    main()
