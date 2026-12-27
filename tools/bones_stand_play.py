"""Play the standing poses on the armature, save it, open the saved file again and see that both feet stay planted.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_stand_play.py -- --leg "Hutchinson Trex SIMM 2005-2013.zip"

`tools/bones_stand.py` found the poses: for each, where the pelvis is put and
the joint file's own coordinates that then keep both feet planted. This tool
builds the armature of `tools/bones_rig.py` again from the same archive,
frees the one bone that armature held still, the pelvis, and keys one frame
for each pose: the pelvis's place and turn, and the eighteen numbers on the
armature that its drivers turn the bones by. Nothing else is added. No bone
is given a constraint and nothing in the file solves anything, so the file
plays with scripts turned off.

The check is the reason for the tool. The saved file is opened again and
stepped through every frame, and three things are measured against the
reader, which is rooted where the joint file is: at the ground under the
right foot.

- **planted**: how far the two ground bones lie from where they are planted;
- **bone_matrix**: the largest difference in any entry of any bone's matrix;
- **corner**: how far any corner of any bone mesh lies from where the reader
  puts it.

The armature hangs from the pelvis and the reader stands on a foot, so the
two agree only if the pelvis was put where the poses say and every joint
between turns as the file says.

A pose may say where its feet are. `--stood` and `--film` take another
study's poses in place of the standing study's, and a pose of a study that
moves a foot carries `feet`: how far each planted piece of ground is from
where the file rests it. The reader is then moved with the foot it stands
on, and each ground bone is measured against where that pose puts it.

`--verify` writes no table and fails unless the saved one is what it finds.

`--self-test` needs no archive and no solver. It stands a made-up pair of
legs in poses made by folding both legs alike, which leaves both floors
where they are, plays and checks them the same way, then spoils the saved
file five ways and fails unless the check notices each where it should, and
three more ways and fails unless the check refuses each file. It then
carries the whole pair along from frame to frame, with each pose saying
where its floors are, and fails unless that file checks and unless a floor
said a centimetre from where it is shows in the planted measure alone.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_rig
import bpy
import numpy as np
from bones import made_up, rig, simm, stand
from bones.table import differing, dump, tidy
from bones_rig import ARMATURE, AXES, TOLERANCE, four, in_blender
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v3"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
STOOD = ROOT / "docs" / "bones" / "v3" / "stand.json"
FILM = ROOT / "build" / "bones" / "v3" / "film.json"
OUT = ROOT / "docs" / "bones" / "v3" / "played.json"
BLEND = ROOT / "build" / "bones" / "v3" / "stand.blend"
MEASURES = ("planted", "bone_matrix", "corner")

ABOUT = {
    "units": "metres",
    "frames": "one frame for each pose: the film's first, then the table's named poses, each at the frame given",
    "keys": "keyed counts what is keyed at every frame: the three numbers of the pelvis bone's place and the four of its turn,"
    " and the joint file's coordinates as numbers on the armature",
    "worst_m": "over every frame of the reopened file, against the reader rooted at the ground under the right foot."
    " planted: how far the two ground bones lie from where they are planted, by four marks in each, its origin and a point half a metre"
    " along each of its axes. bone_matrix: the largest difference in any entry of any bone's matrix. corner: how far any corner of any"
    " bone mesh lies from where the reader puts it",
}
# What is added when the poses played say where their feet are, as those of a study that moves a foot do.
MOVING = {
    "feet": "each pose says how far each planted piece of ground is from where the file rests it. The reader is moved with the foot it stands"
    " on, and planted measures each ground bone against where that pose puts it",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--leg", type=Path, help="the archive the inventory's table names")
    parser.add_argument("--self-test", action="store_true", help="play and check a made-up pair of legs, with no archive")
    parser.add_argument("--found", type=Path, default=FOUND, help="the inventory's table")
    parser.add_argument("--stood", type=Path, default=STOOD, help="the table of standing poses")
    parser.add_argument("--film", type=Path, default=FILM, help="the film's poses, one for each frame")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the armature is saved")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true", help="write no table, and fail unless it is the saved one")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def asked(rest: np.ndarray, one: Mapping[str, Any], about: Sequence[float] | None = None) -> np.ndarray:
    """Where a pose puts the moved segment: shifted, and turned about its own origin or about the point given."""
    return stand.moved(rest, one["by"], one["turn"][0], one["turn"][1], one["turn"][2], about)


def shifted(at: np.ndarray, by: Sequence[float] | None) -> np.ndarray:
    """A place moved without being turned, or left where it is."""
    out = np.array(at, dtype=np.float64)
    if by is not None:
        out[:3, 3] += np.asarray(by, dtype=np.float64)
    return out


def play(model: simm.Model, bones: tuple[rig.Bone, ...], rest: np.ndarray, shown: Sequence[Mapping[str, Any]], path: Path, about: Sequence[float] | None = None) -> None:
    """Free the bone the armature hangs from and key it, and every coordinate, at one frame for each pose. Save over the file."""
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    legs = bpy.data.objects[ARMATURE]
    root = bones[0]
    posed = legs.pose.bones[root.name]
    posed.lock_location = posed.lock_rotation = (False, False, False)
    posed.lock_rotation_w = False
    posed.rotation_mode = "QUATERNION"
    home, inside = np.linalg.inv(rig.resting(root)), four(root.within)
    before = None
    for frame, one in enumerate(shown, start=1):
        basis = home @ asked(rest, one, about) @ inside
        turn = Matrix(basis[:3, :3].tolist()).to_quaternion()
        # A turn and its negative are the same turn. Keeping to one side keeps the frames between from going the long way round.
        if before is not None and turn.dot(before) < 0.0:
            turn.negate()
        before = turn.copy()
        posed.location, posed.rotation_quaternion = basis[:3, 3].tolist(), turn
        posed.keyframe_insert("location", frame=frame)
        posed.keyframe_insert("rotation_quaternion", frame=frame)
        for name, told in model.coordinates.items():
            legs[name] = float(one["values"].get(name, told.default))
            legs.keyframe_insert(f'["{name}"]', frame=frame)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, len(shown)
    scene.frame_set(1)
    legs["made_by"] = "tools/bones_rig.py and tools/bones_stand_play.py from the archive's joint file and bone files; the poses are solved, not measured"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), check_existing=False, compress=True)


def check(
    model: simm.Model,
    meshes: dict[str, simm.Mesh],
    bones: tuple[rig.Bone, ...],
    path: Path,
    stands_in: str,
    plants: Mapping[str, np.ndarray],
    shown: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Open the saved file, step through its frames and measure it against the reader rooted where the joint file is.

    A pose that says where its feet are moves the reader with the foot it
    stands on, and each planted bone is measured against where the pose
    puts it.
    """
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    legs, scene = bpy.data.objects[ARMATURE], bpy.context.scene
    drivers = legs.animation_data.drivers if legs.animation_data else []
    if any(curve.driver.type == "SCRIPTED" or not curve.driver.is_valid for curve in drivers):
        raise SystemExit("bones stand play: the saved file holds a driver that is a script or does not work")
    if any(posed.constraints for posed in legs.pose.bones):
        raise SystemExit("bones stand play: the saved file holds a bone with a constraint, and nothing in it should solve anything")
    if scene.frame_end != len(shown):
        raise SystemExit(f"bones stand play: the saved file has {scene.frame_end} frames for {len(shown)} poses")
    held = {Path(name).stem: (name, next(one.name for one in model.segments.values() if name in one.bones)) for name in meshes}
    inside = {bone.name: four(bone.within) for bone in bones}
    out_of_blender = np.linalg.inv(four(AXES))
    worst = dict.fromkeys(MEASURES, 0.0)
    for frame, one in enumerate(shown, start=1):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        feet = one.get("feet") or {}
        reader = {name: shifted(at, feet.get(stands_in)) for name, at in simm.placed(model, one["values"], stands_in).items()}
        stands = legs.evaluated_get(graph)
        world = np.array(stands.matrix_world)
        for bone in bones:
            seen = world @ np.array(stands.pose.bones[bone.name].matrix)
            worst["bone_matrix"] = max(worst["bone_matrix"], float(np.abs(seen - in_blender(reader[bone.name] @ inside[bone.name])).max()))
            if bone.name in plants:
                segment = out_of_blender @ seen @ np.linalg.inv(inside[bone.name])
                worst["planted"] = max(worst["planted"], stand.apart(segment, shifted(plants[bone.name], feet.get(bone.name))))
        for stem, (name, segment_name) in held.items():
            thing = bpy.data.objects[stem].evaluated_get(graph)
            corners = np.empty(len(thing.data.vertices) * 3, dtype=np.float32)
            thing.data.vertices.foreach_get("co", corners)
            seen_at = simm.moved(corners.reshape(-1, 3).astype(np.float64), np.array(thing.matrix_world))
            wanted = simm.moved(meshes[name].points, reader[segment_name]) @ AXES.T
            worst["corner"] = max(worst["corner"], float(np.linalg.norm(seen_at - wanted, axis=1).max()))
    scene.frame_set(1)
    return {
        "blender": bpy.app.version_string,
        "bones": len(legs.data.bones),
        "drivers": len(drivers),
        "constraints": 0,
        "meshes": len(held),
        "corners": int(sum(len(mesh.points) for mesh in meshes.values())),
        "frames": len(shown),
        "keyed": 7 + len(model.coordinates),
        "tolerance_m": TOLERANCE,
        "worst_m": worst,
    }


def apart(worst: Mapping[str, float]) -> tuple[str, ...]:
    """The measures by which the saved file lies farther from the reader than the tolerance."""
    return tuple(measure for measure in MEASURES if worst[measure] > TOLERANCE)


def folded_alike(model: simm.Model, moved: str, stands_in: str, folds: Sequence[str], count: int) -> list[dict[str, Any]]:
    """Poses made with no solver: both legs folded alike in their own plane, which leaves both floors where they are."""
    random = np.random.default_rng(11)
    rest = simm.placed(model, None, stands_in)
    home = np.linalg.inv(rest[moved][:3, :3])
    out = []
    for _ in range(count):
        one = {name: float(random.uniform(model.coordinates[name].low, model.coordinates[name].high)) for name in folds}
        values = {**one, **{f"{name}_L": at for name, at in one.items()}}
        at = simm.placed(model, values, stands_in)[moved]
        turn = at[:3, :3] @ home
        out.append({"by": (at[:3, 3] - rest[moved][:3, 3]).tolist(), "turn": [0.0, math.degrees(math.atan2(turn[1, 0], turn[0, 0])), 0.0], "values": values})
    return out


def self_test() -> None:
    """Play and check a made-up pair of legs, spoil the saved file five ways and see each noticed, and three more and see each refused. Then carry the pair along."""
    model = simm.read_joints(made_up.PAIR)
    meshes = {bone: made_up.solid(k) for k, one in enumerate(model.segments.values()) for bone in one.bones}
    bones = rig.plan(model, "hips", "floor")
    rest = simm.placed(model, None, "floor")
    plants = {name: rest[name] for name in ("floor", "floor_L")}
    shown = folded_alike(model, "hips", "floor", ("ankle_angle", "knee_angle", "hip_extension"), 60)
    for one in shown:
        world = simm.placed(model, one["values"], "floor")
        if stand.apart(world["hips"], asked(rest["hips"], one)) > 1e-9 or stand.apart(world["floor_L"], plants["floor_L"]) > 1e-9:
            raise SystemExit("bones stand play: legs folded alike did not leave the made-up pair's floors where they were")

    def hips(legs: bpy.types.Object) -> Any:
        return legs.pose.bones["hips"]

    def left_at_rest(legs: bpy.types.Object) -> None:
        for frame in range(1, len(shown) + 1):
            hips(legs).keyframe_delete("location", frame=frame)
        hips(legs).location = (0.0, 0.0, 0.0)

    def off_its_place(legs: bpy.types.Object) -> None:
        for frame in range(1, len(shown) + 1):
            bpy.context.scene.frame_set(frame)
            hips(legs).location[0] += 0.01
            hips(legs).keyframe_insert("location", frame=frame)

    def too_little(legs: bpy.types.Object) -> None:
        for frame, one in enumerate(shown, start=1):
            legs["knee_angle"] = 0.9 * one["values"]["knee_angle"]
            legs.keyframe_insert('["knee_angle"]', frame=frame)

    def other_turn(legs: bpy.types.Object) -> None:
        hips(legs).rotation_mode = "XYZ"

    def off_its_bone(legs: bpy.types.Object) -> None:
        del legs
        back = bpy.data.objects["shin"].matrix_parent_inverse.copy()
        back[0][3] += 0.01
        bpy.data.objects["shin"].matrix_parent_inverse = back

    def constrained(legs: bpy.types.Object) -> None:
        hips(legs).constraints.new("LIMIT_LOCATION")

    def scripted(legs: bpy.types.Object) -> None:
        driver = legs.animation_data.drivers[0].driver
        driver.type, driver.expression = "SCRIPTED", "0.0"

    def a_frame_short(legs: bpy.types.Object) -> None:
        del legs
        bpy.context.scene.frame_end = len(shown) - 1

    # A file the check must not measure at all, with words of the reason it gives.
    refused: dict[str, tuple[Callable[[bpy.types.Object], None], str]] = {
        "a bone with a constraint": (constrained, "a bone with a constraint"),
        "a driver that is a script": (scripted, "a driver that is a script"),
        "a frame too few": (a_frame_short, f"{len(shown) - 1} frames for {len(shown)} poses"),
    }
    spoiled: dict[str, tuple[Callable[[bpy.types.Object], None], tuple[str, ...]]] = {
        "hips left where they rest": (left_at_rest, MEASURES),
        "hips keyed a centimetre from their place": (off_its_place, MEASURES),
        "a knee keyed a tenth short": (too_little, MEASURES),
        "hips whose turn is read another way": (other_turn, MEASURES),
        "a mesh set a centimetre off its bone": (off_its_bone, ("corner",)),
    }
    with tempfile.TemporaryDirectory() as folder:
        good, bad = Path(folder) / "pair.blend", Path(folder) / "spoiled.blend"
        bones_rig.build(model, meshes, bones, {"doi": "none", "file": "a made-up pair of legs", "sha256": "none"}, good)
        play(model, bones, rest["hips"], shown, good)
        found = check(model, meshes, bones, good, "floor", plants, shown)
        if apart(found["worst_m"]) or found["frames"] != len(shown):
            raise SystemExit(f"bones stand play: the made-up pair does not stand where the reader puts it: {found}")
        for said, (spoil, where) in spoiled.items():
            bpy.ops.wm.open_mainfile(filepath=str(good), use_scripts=False)
            spoil(bpy.data.objects[ARMATURE])
            bpy.context.preferences.filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=str(bad), check_existing=False)
            noticed = apart(check(model, meshes, bones, bad, "floor", plants, shown)["worst_m"])
            if noticed != where:
                raise SystemExit(f"bones stand play: {said} should show in {', '.join(where)} and showed in {', '.join(noticed) or 'nothing'}")
        for said, (spoil, reason) in refused.items():
            bpy.ops.wm.open_mainfile(filepath=str(good), use_scripts=False)
            spoil(bpy.data.objects[ARMATURE])
            bpy.context.preferences.filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=str(bad), check_existing=False)
            try:
                check(model, meshes, bones, bad, "floor", plants, shown)
            except SystemExit as stopped:
                if reason not in str(stopped):
                    raise SystemExit(f"bones stand play: a file with {said} was refused for another reason: {stopped}") from stopped
            else:
                raise SystemExit(f"bones stand play: a file with {said} should be refused and was checked")
        # The same poses with the whole pair carried along, each saying where its floors are.
        carried = []
        for k, one in enumerate(shown):
            along = [0.02 * k, 0.001 * k, -0.003 * k]
            carried.append({**one, "by": [one["by"][axis] + along[axis] for axis in range(3)], "feet": {name: along for name in plants}})
        play(model, bones, rest["hips"], carried, good)
        walked = check(model, meshes, bones, good, "floor", plants, carried)
        if apart(walked["worst_m"]):
            raise SystemExit(f"bones stand play: the made-up pair, carried along, does not stand where its poses say its floors are: {walked}")
        if apart(check(model, meshes, bones, good, "floor", plants, shown)["worst_m"]) != MEASURES:
            raise SystemExit("bones stand play: a pair carried along should not pass for one whose floors are where they rest")
        amiss = [{**one, "feet": {**one["feet"], "floor_L": [one["feet"]["floor_L"][0] + 0.01, *one["feet"]["floor_L"][1:]]}} for one in carried]
        noticed = apart(check(model, meshes, bones, good, "floor", plants, amiss)["worst_m"])
        if noticed != ("planted",):
            raise SystemExit(f"bones stand play: a floor said a centimetre from where it is should show in planted alone and showed in {', '.join(noticed) or 'nothing'}")
    print(
        f"bones stand play: a made-up pair of legs keeps both floors planted through {len(shown)} frames, within"
        f" {1e6 * found['worst_m']['planted']:.2g} micrometres, the check notices {len(spoiled)} faults where it should,"
        f" it refuses {len(refused)} files it should not measure, and carried along it stays within"
        f" {1e6 * walked['worst_m']['planted']:.2g} micrometres of where each pose says its floors are"
    )


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    if args.leg is None:
        raise SystemExit("bones stand play: --leg is needed, or --self-test")
    found = json.loads(args.found.read_text(encoding="utf-8"))
    source = found["sources"]["leg"]
    stood = json.loads(args.stood.read_text(encoding="utf-8"))
    film = json.loads(args.film.read_text(encoding="utf-8"))
    if film["sha256"] != source["sha256"] or film["version"] != stood["version"] or len(film["frames"]) != stood["film"]["frames"]:
        raise SystemExit("bones stand play: the film's poses are not the ones the table of standing poses was written with")
    model, meshes = bones_rig.read(args.leg, source, found["leg"]["bone_files"])
    moved, stands_in = stood["stance"]["moved"], stood["reader"]["read_from"]
    bones = rig.plan(model, moved, stands_in)
    rest = simm.placed(model, None, stands_in)
    plants = {name: rest[name] for name in stood["stance"]["planted"]}
    named = dict(stood.get("poses", {}).items())
    shown = [*film["frames"], *named.values()]
    bones_rig.build(model, meshes, bones, source, args.blend)
    play(model, bones, rest[moved], shown, args.blend, stood["stance"]["turned_about"])
    checked = check(model, meshes, bones, args.blend, stands_in, plants, shown)
    if apart(checked["worst_m"]):
        raise SystemExit(f"bones stand play: the saved file stands apart from the reader: {checked['worst_m']}")
    first = len(film["frames"])
    whole = tidy(
        {
            "about": {**ABOUT, **(MOVING if any("feet" in one for one in shown) else {})},
            # The table of poses played says which study they are: the standing study's own, or one that hands its poses over to be played.
            "version": stood["version"],
            "source": {key: source[key] for key in ("doi", "file", "sha256")},
            "played": {**checked, "film": [1, first], "poses": {name: first + k for k, name in enumerate(named, start=1)}},
        }
    )
    said = (
        f"bones stand play: {checked['frames']} frames · both feet within {1e6 * checked['worst_m']['planted']:.2g} micrometres of where they are planted"
        f" · farthest corner {1e6 * checked['worst_m']['corner']:.2g} micrometres from the reader"
    )
    if args.verify:
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        # How far apart is a matter of rounding and may differ in its last figures from run to run.
        for one in (whole, saved):
            one["played"] = {key: item for key, item in one["played"].items() if key not in ("worst_m", "blender")}
        gap = differing(whole, saved)
        if gap:
            raise SystemExit(f"bones stand play: the saved table is not what was found: {gap}")
        print(said + " · agrees with played.json")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(whole) + "\n", encoding="utf-8")
    print(said)


if __name__ == "__main__":
    main()
