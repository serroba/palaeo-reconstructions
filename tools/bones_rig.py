"""Build a published leg as an armature, save it, open the saved file again and check it against the reader.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_rig.py -- --leg "Hutchinson Trex SIMM 2005-2013.zip"

The archive is the one `tools/bones_inventory.py` read, and it is opened
only if it is the one that study's table names. `tools/bones/rig.py` plans
the armature from the joint file: a bone for every segment, hung from the
pelvis, its head at its joint's centre. This tool makes what the plan says:

- the bones, standing where the model stands with every coordinate at rest;
- one number on the armature for every coordinate of the joint file, under
  its published name, in degrees, with its published range;
- one driver for every turn, from that number to the bone's own rotation.
  A driver is a straight line between the two ends of the range and holds
  at the ends beyond them. None is a Python expression, so the file moves
  with scripts turned off;
- every bone mesh of the archive, in its segment's frame, held by its bone.

The check is the reason for the tool. The saved file is opened again, the
numbers are set to several hundred poses, and where Blender then puts every
corner of every bone is compared with where the reader puts it from the
joint file alone. The two share the joint file and nothing else: one
multiplies matrices in the joint's order from the ground up, the other
turns bones about their own axes from the pelvis down.

`--verify` writes no table and fails unless the saved one is what it finds.

`--self-test` needs no archive. It builds a made-up leg, checks the saved
file the same way, then spoils the file four ways and fails unless the
check notices each in the kinds of pose it should and in no other. It also
fails unless an archive that is not the one named is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from bones import made_up, rig, simm
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v2"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
OUT = ROOT / "docs" / "bones" / "v2" / "rig.json"
BLEND = ROOT / "build" / "bones" / "v2" / "leg.blend"
ARMATURE = "Legs"
MADE_BY = "tools/bones_rig.py from the archive's joint file and bone files; nothing fitted"
LIMITS = "Degrees, as the joint file names and limits it"
# How near Blender must stand a bone to where the plan stands it, in any entry of its matrix. Blender keeps a bone as
# single-precision numbers, which holds a bone along its frame's own axes to this and a tilted one to about ten times it.
STOOD = 1e-6
BONE = (0.86, 0.82, 0.72, 1.0)
# How far Blender's corner may lie from the reader's, in metres. Blender keeps positions in single precision.
TOLERANCE = 1e-4
# How far past each end of its range a coordinate is pushed to see that it holds there, in degrees.
BEYOND = 20.0
# The model's axes are X forward, Y up, Z right. Blender's are X forward, Y left, Z up.
AXES = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

ABOUT = {
    "units": "metres and degrees. Heads are in the model's own axes, X forward, Y up, Z to the right, with the ground at Y = 0.",
    "rest": "every coordinate of the joint file at zero, where the model stands as its authors placed it",
    "hangs_from": "the bone a bone is a child of. The joint file runs from the ground up; the armature hangs from the pelvis.",
    "head": "where a bone's head stands at rest: the centre of the joint to the bone it hangs from",
    "runs": "the axis of its segment's frame a bone's length runs along, toward the next joint",
    "order": "the order a bone's three turns are applied in, about its own axes, first applied first",
    "turns": "for a coordinate: the bone's own axis it turns about, and how many degrees at each end of its range",
    "carries": "for a coordinate: the last bone of the chain below its bone, and how far that bone's head moves from rest at each end of"
    " the range, forward, up and to the right, with the pelvis held and every other coordinate at zero",
    "holds": "the bone meshes of the archive a bone carries",
    "poses": "rest; alone: each coordinate at four values across its range with the rest at zero;"
    " together: every coordinate at once, drawn evenly from its range;"
    " beyond: each coordinate pushed past each end of its range, which must leave the bones where the end does",
    "worst_m": "the farthest any corner of any bone mesh in the reopened file lies from where the reader puts it, by kind of pose,"
    " and the largest difference in any entry of any bone's matrix",
    "reading": "how a joint is read was checked against the source of the SIMM importer in OpenSim 4.1,"
    " OpenSim/Utilities/simmToOpenSim: convert.c, mathtools.c and function.c",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--leg", type=Path, help="the archive the inventory's table names")
    parser.add_argument("--self-test", action="store_true", help="build and check a made-up leg, with no archive")
    parser.add_argument("--found", type=Path, default=FOUND, help="the inventory's table")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the armature is saved")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", default="pelvis", help="the segment the armature hangs from")
    parser.add_argument("--stand", default="ground", help="the segment whose frame the armature stands in at rest")
    parser.add_argument("--poses", type=int, default=300, help="how many poses move every coordinate at once")
    parser.add_argument("--verify", action="store_true", help="write no table, and fail unless it is the saved one")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def tidy(value: Any) -> Any:
    """Round every float to four significant figures, for a stable file."""
    if isinstance(value, float):
        return float(f"{value:.4g}") + 0.0
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [tidy(item) for item in value]
    return value


def dump(value: Any, depth: int = 0) -> str:
    """JSON with one line per innermost record, so a bone reads as a row."""
    if isinstance(value, dict) and any(isinstance(v, dict) for v in value.values()):
        pad = " " * (depth + 1)
        rows = (f"{pad}{json.dumps(k)}: {dump(v, depth + 1)}" for k, v in value.items())
        return "{\n" + ",\n".join(rows) + "\n" + " " * depth + "}"
    return json.dumps(value, ensure_ascii=False)


def differing(mine: Any, theirs: Any, at: str = "") -> str | None:
    """Where two tables first differ, or None."""
    if isinstance(mine, dict) and isinstance(theirs, dict):
        for key in sorted(set(mine) | set(theirs)):
            if key not in mine or key not in theirs:
                return f"{at}{key}: only in one"
            gap = differing(mine[key], theirs[key], f"{at}{key}.")
            if gap:
                return gap
        return None
    if isinstance(mine, list) and isinstance(theirs, list) and len(mine) == len(theirs):
        return next((gap for k, pair in enumerate(zip(mine, theirs, strict=True)) if (gap := differing(*pair, f"{at}{k}."))), None)
    return None if mine == theirs else f"{at[:-1]}: {mine!r} for {theirs!r}"


def read(path: Path, source: dict[str, Any], kinds: dict[str, Any]) -> tuple[simm.Model, dict[str, simm.Mesh]]:
    """The joint file and the bone meshes of the archive, if it is the one the inventory read."""
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != source["sha256"] or len(data) != source["bytes"]:
        raise SystemExit(f"bones rig: {path.name} is not the archive the inventory read: {len(data)} bytes, sha256 {found}")
    folder = source["folder"]
    with zipfile.ZipFile(path) as archive:
        model = simm.read_joints(archive.read(f"{folder}/{source['joints']}").decode("latin-1"))
        meshes = {
            name: simm.read_bone(archive.read(f"{folder}/bones/{name}").decode("latin-1"))
            for name, one in kinds.items()
            if one["kind"] == "bone" and one["segment"] is not None
        }
    return model, meshes


def four(turn: np.ndarray, shift: np.ndarray | None = None) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = turn
    if shift is not None:
        out[:3, 3] = shift
    return out


def in_blender(matrix: np.ndarray) -> np.ndarray:
    """A matrix to the model's axes, as a matrix to Blender's."""
    return four(AXES) @ matrix


def build(
    model: simm.Model,
    meshes: dict[str, simm.Mesh],
    bones: tuple[rig.Bone, ...],
    source: dict[str, Any],
    path: Path,
    armature: str = ARMATURE,
    made_by: str = MADE_BY,
    limits: str = LIMITS,
    stood: float = STOOD,
) -> None:
    """Make the armature the plan describes, hang the bone meshes on it and save it."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system, scene.unit_settings.scale_length = "METRIC", 1.0
    data = bpy.data.armatures.new(armature)
    legs = bpy.data.objects.new(armature, data)
    scene.collection.objects.link(legs)
    bpy.context.view_layer.objects.active = legs
    bpy.ops.object.mode_set(mode="EDIT")
    for bone in bones:
        made = data.edit_bones.new(bone.name)
        stands = in_blender(rig.resting(bone))
        made.head = stands[:3, 3].tolist()
        made.tail = (stands[:3, 3] + stands[:3, 1] * bone.length).tolist()
        made.matrix = Matrix(stands.tolist())
        made.length = bone.length
        if bone.parent is not None:
            made.parent, made.use_connect = data.edit_bones[bone.parent], False
    bpy.ops.object.mode_set(mode="OBJECT")
    for bone in bones:
        gap = float(np.abs(np.array(data.bones[bone.name].matrix_local) - in_blender(rig.resting(bone))).max())
        if gap > stood:
            raise SystemExit(f"bones rig: Blender stood the bone {bone.name} {gap:.2g} from where the plan stands it")

    for name, told in model.coordinates.items():
        legs[name] = float(told.default)
        legs.id_properties_ui(name).update(
            min=told.low, max=told.high, soft_min=told.low, soft_max=told.high, description=limits
        )
    legs["source"] = f"doi:{source['doi']} · {source['file']} · sha256 {source['sha256']}"
    legs["made_by"] = made_by

    for bone in bones:
        posed = legs.pose.bones[bone.name]
        posed.rotation_mode = bone.mode
        posed.lock_location = posed.lock_scale = (True, True, True)
        for turn in bone.turns:
            if turn.coordinate is None:
                posed.lock_rotation[turn.axis] = True
                continue
            curve = legs.driver_add(f'pose.bones["{bone.name}"].rotation_euler', turn.axis)
            curve.driver.type = "AVERAGE"
            read_from = curve.driver.variables.new()
            read_from.name, read_from.type = "coordinate", "SINGLE_PROP"
            read_from.targets[0].id, read_from.targets[0].data_path = legs, f'["{turn.coordinate}"]'
            # A new driver comes with a curve of its own, as points or as a modifier. Neither is wanted.
            for old in list(curve.modifiers):
                curve.modifiers.remove(old)
            curve.keyframe_points.clear()
            for at, degrees in (turn.low, turn.high):
                point = curve.keyframe_points.insert(at, math.radians(degrees))
                point.interpolation = "LINEAR"
            curve.extrapolation = "CONSTANT"
        if not bone.turns:
            posed.lock_rotation = (True, True, True)

    lengths = {bone.name: bone for bone in bones}
    for name, mesh in sorted(meshes.items()):
        segment = next(one.name for one in model.segments.values() if name in one.bones)
        bone = lengths[segment]
        shape = bpy.data.meshes.new(Path(name).stem)
        shape.from_pydata((mesh.points @ AXES.T).tolist(), [], [list(face) for face in mesh.faces])
        shape.polygons.foreach_set("use_smooth", [True] * len(shape.polygons))
        shape.update()
        thing = bpy.data.objects.new(Path(name).stem, shape)
        thing.color = BONE
        scene.collection.objects.link(thing)
        thing.parent, thing.parent_type, thing.parent_bone = legs, "BONE", segment
        # A bone holds a mesh from its tail. This sets the mesh back into its segment's frame.
        back = four(np.eye(3), np.array([0.0, -bone.length, 0.0])) @ np.linalg.inv(four(bone.within)) @ np.linalg.inv(four(AXES))
        thing.matrix_parent_inverse = Matrix(back.tolist())

    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), check_existing=False, compress=True)


def set_to(legs: bpy.types.Object, model: simm.Model, values: dict[str, float]) -> None:
    """Set every coordinate of the armature, the ones not named to rest, and let Blender work the bones out."""
    for name, told in model.coordinates.items():
        legs[name] = float(values.get(name, told.default))
    legs.update_tag()
    bpy.context.view_layer.update()


def poses(model: simm.Model, together: int) -> dict[str, list[dict[str, float]]]:
    """The poses the saved file is tried at, by kind."""
    alone = [
        {name: told.low + (told.high - told.low) * part}
        for name, told in model.coordinates.items()
        for part in (0.0, 1 / 3, 2 / 3, 1.0)
    ]
    random = np.random.default_rng(555)
    spread = [{name: float(random.uniform(told.low, told.high)) for name, told in model.coordinates.items()} for _ in range(together)]
    beyond = [{name: end} for name, told in model.coordinates.items() for end in (told.low - BEYOND, told.high + BEYOND)]
    return {"rest": [{}], "alone": alone, "together": spread, "beyond": beyond}


def check(
    model: simm.Model,
    meshes: dict[str, simm.Mesh],
    bones: tuple[rig.Bone, ...],
    path: Path,
    root: str,
    stand: str,
    together: int,
    armature: str = ARMATURE,
) -> dict[str, Any]:
    """Open the saved file and compare where it puts every corner with where the reader does."""
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    legs = bpy.data.objects[armature]
    drivers = legs.animation_data.drivers if legs.animation_data else []
    if any(curve.driver.type == "SCRIPTED" or not curve.driver.is_valid for curve in drivers):
        raise SystemExit("bones rig: the saved file holds a driver that is a script or does not work")
    held = {Path(name).stem: (name, next(one.name for one in model.segments.values() if name in one.bones)) for name in meshes}
    missing = sorted(set(held) - set(bpy.data.objects.keys()))
    if missing:
        raise SystemExit(f"bones rig: the saved file lacks {', '.join(missing)}")
    standing = simm.placed(model, None, stand)[root]
    inside = {bone.name: four(bone.within) for bone in bones}
    worst: dict[str, float] = {}
    worst_bone = 0.0
    counted = {}
    for kind, tried in poses(model, together).items():
        counted[kind] = len(tried)
        far = 0.0
        for values in tried:
            set_to(legs, model, values)
            graph = bpy.context.evaluated_depsgraph_get()
            # The reader refuses a value outside its range, so it is asked for the end the armature should hold at.
            within = {name: min(max(at, model.coordinates[name].low), model.coordinates[name].high) for name, at in values.items()}
            reader = {name: standing @ matrix for name, matrix in simm.placed(model, within, root).items()}
            posed = legs.evaluated_get(graph).pose.bones
            for bone in bones:
                gap = np.array(posed[bone.name].matrix) - in_blender(reader[bone.name] @ inside[bone.name])
                worst_bone = max(worst_bone, float(np.abs(gap).max()))
            for stem, (name, segment) in held.items():
                thing = bpy.data.objects[stem].evaluated_get(graph)
                corners = np.empty(len(thing.data.vertices) * 3, dtype=np.float32)
                thing.data.vertices.foreach_get("co", corners)
                seen = simm.moved(corners.reshape(-1, 3).astype(np.float64), np.array(thing.matrix_world))
                wanted = simm.moved(meshes[name].points, reader[segment]) @ AXES.T
                if seen.shape != wanted.shape:
                    raise SystemExit(f"bones rig: the saved {stem} has {len(seen)} corners for the archive's {len(wanted)}")
                far = max(far, float(np.linalg.norm(seen - wanted, axis=1).max()))
        worst[kind] = far
    set_to(legs, model, {})
    return {
        "blender": bpy.app.version_string,
        "bones": len(legs.data.bones),
        "numbers": sum(name in legs for name in model.coordinates),
        "drivers": len(drivers),
        "meshes": len(held),
        "corners": int(sum(len(mesh.points) for mesh in meshes.values())),
        "poses": counted,
        "tolerance_m": TOLERANCE,
        "worst_m": {**worst, "bone_matrix": worst_bone},
    }


def table(model: simm.Model, meshes: dict[str, simm.Mesh], bones: tuple[rig.Bone, ...], root: str, stand: str) -> dict[str, Any]:
    """What the plan says, as the saved table holds it."""
    carried: dict[str, list[str]] = {bone.name: [] for bone in bones}
    for name in sorted(meshes):
        carried[next(one.name for one in model.segments.values() if name in one.bones)].append(name)
    below: dict[str, list[str]] = {bone.name: [] for bone in bones}
    for bone in bones:
        if bone.parent is not None:
            below[bone.parent].append(bone.name)
    rest = rig.posed(bones)

    def carried_to(coordinate: str, value: float, last: str) -> list[float]:
        """How far the head of the chain's last bone moves, to the millimetre."""
        moved = rig.posed(bones, {coordinate: value})[last][:3, 3] - rest[last][:3, 3]
        return [round(float(part), 3) + 0.0 for part in moved]

    listed, coordinates = {}, {}
    for bone in bones:
        index, sign = rig.own_axis(bone.within[:, 1])
        last = bone.name
        while below[last]:
            last = below[last][0]
        listed[bone.name] = {
            "hangs_from": bone.parent,
            "joint": bone.joint,
            # To a thousandth of a millimetre, so that a sum's last bit does not stand in the table as a number.
            "head": [round(float(part), 6) + 0.0 for part in bone.head],
            "runs": ("+" if sign > 0 else "-") + rig.AXES[index],
            "length": bone.length,
            "order": bone.mode if bone.turns else None,
            "holds": carried[bone.name],
        }
        for turn in bone.turns:
            if turn.coordinate is not None:
                coordinates[turn.coordinate] = {
                    "joint": bone.joint,
                    "bone": bone.name,
                    "range": [turn.low[0], turn.high[0]],
                    "rest": turn.rest,
                    "turns": [rig.AXES[turn.axis], turn.low[1], turn.high[1]],
                    "carries": {"head_of": last, "at_low": carried_to(turn.coordinate, turn.low[0], last), "at_high": carried_to(turn.coordinate, turn.high[0], last)},
                }
    return {"hangs_from": root, "stands_in": stand, "bones": listed, "coordinates": {name: coordinates[name] for name in model.coordinates if name in coordinates}}


def apart(worst: dict[str, float]) -> dict[str, float]:
    """What the saved file puts farther from the reader than the tolerance: kinds of pose, or the bones' own matrices."""
    return {kind: far for kind, far in worst.items() if far > TOLERANCE}


def self_test() -> None:
    """Build a made-up leg and check it, spoil the saved file four ways and see each noticed where it should be, and see a wrong archive refused."""
    model = simm.read_joints(made_up.LEG)
    meshes = {bone: made_up.solid(k) for k, one in enumerate(model.segments.values()) for bone in one.bones}
    bones = rig.plan(model, "hips", "floor")
    driven = sum(turn.coordinate is not None for bone in bones for turn in bone.turns)
    kinds = ("rest", "alone", "together", "beyond")

    def driver(legs: bpy.types.Object, bone: str, axis: int) -> Any:
        return legs.animation_data.drivers.find(f'pose.bones["{bone}"].rotation_euler', index=axis)

    def too_little(legs: bpy.types.Object) -> None:
        for point in driver(legs, "shin", 2).keyframe_points:
            point.co[1] *= 0.9

    def other_order(legs: bpy.types.Object) -> None:
        legs.pose.bones["thigh"].rotation_mode = "XYZ"

    def off_its_bone(legs: bpy.types.Object) -> None:
        del legs
        back = bpy.data.objects["shin"].matrix_parent_inverse.copy()
        back[0][3] += 0.01
        bpy.data.objects["shin"].matrix_parent_inverse = back

    def not_held(legs: bpy.types.Object) -> None:
        driver(legs, "shin", 2).extrapolation = "LINEAR"

    spoiled: dict[str, tuple[Callable[[bpy.types.Object], None], tuple[str, ...]]] = {
        "a driver that turns a tenth too little": (too_little, ("alone", "together", "beyond")),
        "a bone whose turns are applied in another order": (other_order, ("together",)),
        "a mesh set a centimetre off its bone": (off_its_bone, kinds),
        "a driver that does not stop at the end of its range": (not_held, ("beyond",)),
    }
    with tempfile.TemporaryDirectory() as folder:
        good, bad = Path(folder) / "leg.blend", Path(folder) / "spoiled.blend"
        build(model, meshes, bones, {"doi": "none", "file": "a made-up leg", "sha256": "none"}, good)
        found = check(model, meshes, bones, good, "hips", "floor", 80)
        counted = (found["bones"], found["numbers"], found["drivers"], found["meshes"])
        if apart(found["worst_m"]) or counted != (len(bones), len(model.coordinates), driven, len(meshes)):
            raise SystemExit(f"bones rig: the made-up leg does not stand where the reader puts it: {found}")
        for said, (spoil, where) in spoiled.items():
            bpy.ops.wm.open_mainfile(filepath=str(good), use_scripts=False)
            spoil(bpy.data.objects[ARMATURE])
            bpy.context.preferences.filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=str(bad), check_existing=False)
            seen = check(model, meshes, bones, bad, "hips", "floor", 80)["worst_m"]
            noticed = tuple(kind for kind in kinds if kind in apart(seen))
            if noticed != where:
                raise SystemExit(f"bones rig: {said} should show in {', '.join(where)} and showed in {', '.join(noticed) or 'nothing'}")
        # An archive is read only if it is the one named, by its size and by its checksum.
        other = Path(folder) / "other.zip"
        with zipfile.ZipFile(other, "w") as archive:
            archive.writestr("leg/joints.jnt", made_up.LEG)
        named = {"sha256": hashlib.sha256(other.read_bytes()).hexdigest(), "bytes": other.stat().st_size, "folder": "leg", "joints": "joints.jnt"}
        if set(read(other, named, {})[0].segments) != set(model.segments):
            raise SystemExit("bones rig: the made-up archive was not read as it was written")
        for wrong in ({**named, "sha256": "0" * 64}, {**named, "bytes": named["bytes"] + 1}):
            try:
                read(other, wrong, {})
            except SystemExit:
                continue
            raise SystemExit("bones rig: an archive that is not the one named was opened")
    print(
        f"bones rig: a made-up leg of {len(bones)} bones stands where the reader puts it at {sum(found['poses'].values())} poses,"
        f" within {1e6 * max(found['worst_m'].values()):.2g} micrometres, the check notices {len(spoiled)} faults where it should,"
        " and an archive that is not the one named is refused"
    )


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    if args.leg is None:
        raise SystemExit("bones rig: --leg is needed, or --self-test")
    found = json.loads(args.found.read_text(encoding="utf-8"))
    source = found["sources"]["leg"]
    model, meshes = read(args.leg, source, found["leg"]["bone_files"])
    try:
        bones = rig.plan(model, args.root, args.stand)
    except ValueError as error:
        raise SystemExit(f"bones rig: {error}") from error
    build(model, meshes, bones, source, args.blend)
    checked = check(model, meshes, bones, args.blend, args.root, args.stand, args.poses)
    if apart(checked["worst_m"]):
        raise SystemExit(f"bones rig: the saved file stands apart from the reader: {apart(checked['worst_m'])}")
    whole = tidy({"about": ABOUT, "version": VERSION, "source": {"leg": source, "found_by": "docs/bones/v1/bones.json"}, "rig": table(model, meshes, bones, args.root, args.stand), "check": checked})
    worst = max(whole["check"]["worst_m"].values())
    said = (
        f"bones rig: {checked['bones']} bones, {checked['drivers']} drivers, {checked['meshes']} meshes ·"
        f" {sum(checked['poses'].values())} poses · farthest corner {1e6 * worst:.2g} micrometres from the reader"
    )
    if args.verify:
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        # How far apart is a matter of rounding and may differ in its last figures from run to run.
        for one in (whole, saved):
            one["check"] = {key: item for key, item in one["check"].items() if key not in ("worst_m", "blender")}
        gap = differing(whole, saved)
        if gap:
            raise SystemExit(f"bones rig: differs from the saved table at {gap}")
        print(f"{said} · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(whole) + "\n", encoding="utf-8")
    print(f"{said} · wrote {args.out.name} and {args.blend}")


if __name__ == "__main__":
    main()
