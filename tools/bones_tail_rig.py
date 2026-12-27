"""Build the scanned tail as a Blender armature that turns at the joints measured from its bones.

    blender --background --python tools/bones_tail_rig.py -- --shapes build/bones/v6/tail.npz

`tools/bones_tail.py` measures a joint in front of each vertebra of the
scanned tail and writes the bones and joints under `build/`. This puts
them in the form of a joint file, a segment to a bone and three turns at
each joint, and hands them to the planner and the builder that made the
published leg's armature. Nothing here is particular to a tail but its
names.

The armature is named Tail. It holds the hip part and one bone to a
vertebra, each hung from the one in front with its head at its joint. A
bone's own axes are its joint's: along the tail, up and across. Each turn
is a number on the armature, named `joint_<n>_side`, `_down` or `_twist`,
in degrees, and a driver holds the bone to it. Every number is held within
the same allowance either way. The allowance is for trying a joint. It is
not how far the joint could turn, which nothing here measures. Each
chevron is hung on the vertebra behind its joint.

The saved file is then opened again with scripts off, and every corner of
every bone is compared with where the reader (`tools/bones/simm.py`) puts
it: at rest, with each number alone at four places in its allowance, with
all of them at once at random, and with each set beyond its allowance.

`--self-test` does the same with a made-up tail whose joints are known,
then spoils the saved file three ways and sees each fault noticed where it
should be. `--verify` builds and checks again and fails unless the table
is the saved one.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_rig
import bpy
import numpy as np
from bones import chain, made_up, rig, simm
from bones.table import differing, dump, tidy
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v6"
TABLE = ROOT / "docs" / "bones" / "v6" / "tail.json"
SHAPES = ROOT / "build" / "bones" / "v6" / "tail.npz"
OUT = ROOT / "docs" / "bones" / "v6" / "rig.json"
BLEND = ROOT / "build" / "bones" / "v6" / "tail.blend"
ARMATURE = "Tail"
HIP = "hip"
NAME = "the scanned tail, jointed"
MADE_BY = "tools/bones_tail_rig.py from joints measured on the scan by tools/bones_tail.py; no bone moved, nothing fitted"
LIMITS = "Degrees. The limits are an allowance for trying the joint, not how far it could turn"
# How near the joints handed over must be to the ones the table holds, which are written to four figures.
SAME = 1e-3
# At rest the model puts each corner back where it was handed over, but for the last figures of the arithmetic.
RESTED = 1e-9
# How near Blender must stand a bone to where the plan stands it. A tail's bones are tilted, and Blender keeps a bone
# as single-precision numbers: see STOOD in tools/bones_rig.py.
STOOD = 1e-5

ABOUT = {
    "units": "metres and degrees, in the axes of the tail's table: X forward, Y up, Z to the animal's right",
    "rest": "every number at nought, which leaves every bone where the scan has it",
    "bone": "a Blender bone to a segment, its head at the joint in front of it and its own axes the joint's: along the tail, up and across",
    "bone_row": "the bone it hangs from, its head, its length to the next joint along its own axis, the order its turns are applied in, and how many meshes it holds."
    " The last bone has no joint behind it and is as long as from its joint to the middle of its vertebra's back end",
    "numbers": "three to a joint, named joint_<n>_side, joint_<n>_down and joint_<n>_twist, each held within `allow_deg` either way."
    " The allowance is for trying a joint. It is not how far the joint could turn",
    "tip_moves": "how far the head of the last bone moves when one joint alone is turned by the whole allowance, a row to a joint, to the millimetre."
    " A turn to the side carries it to the animal's right, +Z, and a turn down carries it down, -Y",
    "poses": "rest; alone, each number by itself at four places across its allowance; together, every number at once at random;"
    " beyond, each number set 20 degrees past each end, where the armature should hold at the end",
    "rest_from_scan_m": "the farthest any corner, put at rest by the reader of joint files, lies from where the scan has it, to the nanometre:"
    " giving the tail joints moves no bone",
    "tip": "where the last bone ends at rest. It has no joint behind it and runs back along its own joint's axis as far as its vertebra's back end is from that joint",
    "worst_m": "the farthest any corner of any bone mesh in the saved file lies from where the reader puts it, by kind of pose,"
    " and the largest difference in any entry of any bone's matrix",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones and joints tools/bones_tail.py wrote with --build")
    parser.add_argument("--table", type=Path, default=TABLE, help="the table tools/bones_tail.py wrote, which the shapes must agree with")
    parser.add_argument("--blend", type=Path, default=BLEND)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--poses", type=int, default=60, help="how many poses to try with every number set at once")
    parser.add_argument("--verify", action="store_true", help="build and check again, and fail unless the table is the saved one")
    parser.add_argument("--self-test", action="store_true", help="build, check and spoil a made-up tail, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def planned(model: simm.Model, beyond: float) -> tuple[rig.Bone, ...]:
    """The armature's bones. The last has no joint behind it, and runs back as far as its vertebra reaches."""
    return rig.plan(model, HIP, HIP, np.array([-beyond, 0.0, 0.0]))


def jointed(centres: np.ndarray, axes: np.ndarray, holds: list[list[str]], allow: float, shapes: chain.Shapes) -> tuple[simm.Model, dict[str, simm.Mesh], float]:
    """The chain as a model, each mesh in the frame of the segment that holds it, and how far the model at rest lies from the bones as handed over."""
    model, meshes = chain.jointed(NAME, centres, axes, holds, allow, shapes)
    off = chain.astray(model, meshes, shapes, holds[0][0])
    if off > RESTED:
        raise SystemExit(f"bones tail rig: at rest the model puts a corner {off:.3g} m from where the bones were handed over")
    return model, meshes, off


def read(path: Path, table: dict[str, Any]) -> tuple[simm.Model, dict[str, simm.Mesh], float]:
    """The bones and joints handed over, if they are the ones the table was written from."""
    try:
        centres, axes, holds, shapes = chain.handed(path, np.array([row[:3] for row in table["joints"]]), table["model"]["allow_deg"], SAME)
    except ValueError as error:
        raise SystemExit(f"bones tail rig: {error}") from error
    return jointed(centres, axes, holds, table["model"]["allow_deg"], shapes)


def described(model: simm.Model, meshes: dict[str, simm.Mesh], bones: tuple[rig.Bone, ...], off: float) -> dict[str, Any]:
    """What the plan says, as the saved table holds it."""
    rest = rig.posed(bones)
    last = bones[-1].name

    def tip(coordinate: str, value: float) -> list[float]:
        moved = rig.posed(bones, {coordinate: value})[last][:3, 3] - rest[last][:3, 3]
        return [round(float(part), 3) + 0.0 for part in moved]

    rows = {
        bone.name: [bone.parent, *(round(float(part), 6) + 0.0 for part in bone.head), bone.length, bone.mode if bone.turns else None, len(model.segments[bone.name].bones)]
        for bone in bones
    }
    turns = [turn for turn, _, _ in chain.TURNS]
    allow = next(iter(model.coordinates.values())).high
    return {
        "hangs_from": bones[0].name,
        "rest_from_scan_m": round(off, 9) + 0.0,
        "bones": rows,
        "tip": [round(float(part), 4) + 0.0 for part in bones[-1].head + bones[-1].length * bones[-1].axes[:, 1]],
        "numbers": len(model.coordinates),
        "allow_deg": allow,
        "tip_moves": {"head_of": last, **{turn: [tip(f"{joint.name}_{turn}", allow) for joint in model.joints] for turn in turns}},
        "holds": {name: list(one.bones) for name, one in model.segments.items() if len(one.bones) > 1},
        "meshes": len(meshes),
    }


def made_up_tail() -> tuple[simm.Model, dict[str, simm.Mesh], float]:
    """A made-up tail as a model and its meshes, its joints taken from the ends it was made with, and how far its last bone reaches."""
    pieces, made = made_up.tail_pieces()
    hip = chain.Face(made_up.HIP_END, np.array([-1.0, 0.0, 0.0]))
    found = [(chain.Face(front, chain.unit(front - back)), chain.Face(back, chain.unit(back - front))) for front, back, _, _ in made]
    turning = chain.joints(hip, found, np.array([0.0, 1.0, 0.0]))
    holds = [[HIP], *([f"vertebra_{k + 1}"] for k in range(len(made)))]
    for k in range(len(made) - 1):
        holds[k + 2].append(f"chevron_{k + 1}")
    shapes = {name: (triangles.reshape(-1, 3), np.arange(3 * len(triangles)).reshape(-1, 3)) for name, triangles in pieces.items()}
    model, meshes, _ = jointed(np.array([one.centre for one in turning]), np.array([one.axes for one in turning]), holds, 10.0, shapes)
    return model, meshes, float(np.linalg.norm(made[-1][1] - turning[-1].centre))


def self_test() -> None:
    """Build a made-up tail and check it, then spoil the saved file three ways and see each noticed where it should be."""
    model, meshes, beyond = made_up_tail()
    bones = planned(model, beyond)
    driven = sum(turn.coordinate is not None for bone in bones for turn in bone.turns)
    kinds = ("rest", "alone", "together", "beyond")

    def too_little(tail: bpy.types.Object) -> None:
        curve = tail.animation_data.drivers.find('pose.bones["vertebra_3"].rotation_euler', index=0)
        for point in curve.keyframe_points:
            point.co[1] *= 0.9

    def wrong_vertebra(tail: bpy.types.Object) -> None:
        """Hang a chevron on the vertebra in front of its joint, set so that it is still in place at rest."""
        thing = bpy.data.objects["chevron_2"]
        old, new = tail.data.bones[thing.parent_bone], tail.data.bones["vertebra_2"]
        was = old.matrix_local @ Matrix.Translation((0.0, old.length, 0.0)) @ thing.matrix_parent_inverse
        thing.parent_bone = new.name
        thing.matrix_parent_inverse = (new.matrix_local @ Matrix.Translation((0.0, new.length, 0.0))).inverted() @ was

    def not_held(tail: bpy.types.Object) -> None:
        for index in range(3):
            tail.animation_data.drivers.find('pose.bones["vertebra_3"].rotation_euler', index=index).extrapolation = "LINEAR"

    spoiled: dict[str, tuple[Callable[[bpy.types.Object], None], tuple[str, ...]]] = {
        "a driver that turns a tenth too little": (too_little, ("alone", "together", "beyond")),
        "a chevron hung on the vertebra in front of its joint": (wrong_vertebra, ("alone", "together", "beyond")),
        "a joint that does not stop at the end of its allowance": (not_held, ("beyond",)),
    }
    with tempfile.TemporaryDirectory() as folder:
        good, bad = Path(folder) / "tail.blend", Path(folder) / "spoiled.blend"
        bones_rig.build(model, meshes, bones, {"doi": "none", "file": "a made-up tail", "sha256": "none"}, good, ARMATURE, MADE_BY, LIMITS, STOOD)
        found = bones_rig.check(model, meshes, bones, good, HIP, HIP, 80, ARMATURE)
        counted = (found["bones"], found["numbers"], found["drivers"], found["meshes"])
        if bones_rig.apart(found["worst_m"]) or counted != (len(bones), len(model.coordinates), driven, len(meshes)):
            raise SystemExit(f"bones tail rig: the made-up tail does not stand where the reader puts it: {found}")
        for said, (spoil, where) in spoiled.items():
            bpy.ops.wm.open_mainfile(filepath=str(good), use_scripts=False)
            spoil(bpy.data.objects[ARMATURE])
            bpy.context.preferences.filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=str(bad), check_existing=False)
            seen = bones_rig.check(model, meshes, bones, bad, HIP, HIP, 80, ARMATURE)["worst_m"]
            noticed = tuple(kind for kind in kinds if kind in bones_rig.apart(seen))
            if noticed != where:
                raise SystemExit(f"bones tail rig: {said} should show in {', '.join(where)} and showed in {', '.join(noticed) or 'nothing'}")
    print(
        f"bones tail rig: a made-up tail of {len(bones)} bones and {len(meshes)} meshes stands where the reader puts it at"
        f" {sum(found['poses'].values())} poses, within {1e6 * max(found['worst_m'].values()):.2g} micrometres,"
        f" and the check notices {len(spoiled)} faults where it should"
    )


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    source = table["source"]["tail"]
    model, meshes, off = read(args.shapes, table)
    try:
        bones = planned(model, table["series"]["last_joint_to_tip"])
    except ValueError as error:
        raise SystemExit(f"bones tail rig: {error}") from error
    bones_rig.build(model, meshes, bones, source, args.blend, ARMATURE, MADE_BY, LIMITS, STOOD)
    checked = bones_rig.check(model, meshes, bones, args.blend, HIP, HIP, args.poses, ARMATURE)
    if bones_rig.apart(checked["worst_m"]):
        raise SystemExit(f"bones tail rig: the saved file stands apart from the reader: {bones_rig.apart(checked['worst_m'])}")
    whole = tidy({"about": ABOUT, "version": VERSION, "source": {"tail": source, "found_by": "docs/bones/v6/tail.json"}, "rig": described(model, meshes, bones, off), "check": checked})
    worst = max(whole["check"]["worst_m"].values())
    said = (
        f"bones tail rig: {checked['bones']} bones, {checked['drivers']} drivers, {checked['meshes']} meshes ·"
        f" {sum(checked['poses'].values())} poses · farthest corner {1e6 * worst:.2g} micrometres from the reader"
    )
    if args.verify:
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        # How far apart is a matter of rounding and may differ in its last figures from run to run.
        for one in (whole, saved):
            one["check"] = {key: item for key, item in one["check"].items() if key not in ("worst_m", "blender")}
        gap = differing(whole, saved)
        if gap:
            raise SystemExit(f"bones tail rig: differs from the saved table at {gap}")
        print(f"{said} · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(whole) + "\n", encoding="utf-8")
    print(f"{said} · wrote {args.out.name} and {args.blend}")


if __name__ == "__main__":
    main()
