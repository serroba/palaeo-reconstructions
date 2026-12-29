"""Write the refitted adult's skin, its weights and its rig's bones as arrays, to be hung on published bones outside Blender.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_skin_read.py -- --out build/bones/v16/adult.npz

This only reads. It opens the study the thirteenth refit built, changes
nothing in it and saves no .blend. For the one animal that study is about
it writes the skin's points with the rig at rest and every shape key as
the study holds it, its triangles, how much of each point each bone of the
rig holds, where each bone's head and tail rest, and, for the two clips no
refit turned a knee in, the matrix each bone carries its skin by at every
frame.

Everything is in metres and in the axes of the published leg's joint file:
X forward, Y up, Z to the animal's right, with nought under the rig's own
origin. The skin is then worked out from those arrays at several frames of
each clip and held against what Blender draws, so that what is written is
known to be the whole of what moves the skin.

`--self-test` does the same for a made-up animal and spoils it three ways.
It needs no study.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "build" / "tyrannosaurus-rex" / "refit-v13" / "adult-knees-held.blend"
OUT = ROOT / "build" / "bones" / "v16" / "adult.npz"
RIG, SKIN = "TRex_Rig.013", "Tirannosaurus_Rex_v3.013"
CLIPS = {"idle": "01_Idle · body", "walk": "02_Walk · body"}
# From Blender's axes with the animal facing -Y and Z up to the joint file's, X forward, Y up and Z to the right.
TURN = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
# How far the skin worked out from the arrays may lie from the one Blender draws, in metres. Blender keeps a point to about a part in ten million.
SAME = 2e-5
# How many frames of each clip are held against Blender's own.
HELD = 5
# How far a point's shares may be from one together.
WHOLE = 1e-5


def fail(message: str) -> None:
    raise SystemExit(f"bones skin read: {message}")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the study rex_knees_held.py built")
    parser.add_argument("--out", type=Path, default=OUT, help="where the arrays are written")
    parser.add_argument("--self-test", action="store_true", help="read a made-up animal and spoil it, with no study")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def frame_of(rig: Any) -> np.ndarray:
    """The matrix from the rig's own space to the joint file's axes, in metres, with nought under the rig's origin."""
    out = np.eye(4)
    out[:3, :3] = TURN
    away = np.eye(4)
    away[0, 3] = -rig.matrix_world[0][3]
    whole: np.ndarray = out @ away @ np.array(rig.matrix_world, dtype=np.float64)
    return whole


def moved(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    out: np.ndarray = points @ matrix[:3, :3].T + matrix[:3, 3]
    return out


def drawn(rig: Any, skin: Any) -> tuple[np.ndarray, np.ndarray]:
    """The skin's points as Blender draws them now, in the joint file's axes, and its triangles."""
    bpy.context.view_layer.update()
    shown = skin.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = shown.to_mesh()
    flat = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", flat)
    mesh.calc_loop_triangles()
    corners = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", corners)
    shown.to_mesh_clear()
    if len(flat) != 3 * len(skin.data.vertices):
        fail(f"{skin.name} is drawn with another number of points than it is stored with")
    onto = frame_of(rig) @ np.linalg.inv(np.array(rig.matrix_world, dtype=np.float64)) @ np.array(skin.matrix_world, dtype=np.float64)
    return moved(flat.reshape(-1, 3), onto), corners.reshape(-1, 3).astype(np.int64)


def play(rig: Any, name: str) -> tuple[int, int]:
    """Give the rig a clip, and say from which frame to which it runs."""
    action = bpy.data.actions.get(name)
    if action is None:
        fail(f"the study has no clip called {name}")
    rig.animation_data_create()
    rig.animation_data.action = action
    if action.slots and rig.animation_data.action_slot is None:
        rig.animation_data.action_slot = action.slots[0]
    first, last = action.frame_range
    return int(first), int(last)


def carries(rig: Any, bones: Sequence[str]) -> np.ndarray:
    """The matrix each bone carries its skin by as the rig stands now, in the joint file's axes."""
    onto = frame_of(rig)
    back = np.linalg.inv(onto)
    return np.array([onto @ np.array(rig.pose.bones[name].matrix, dtype=np.float64) @ np.linalg.inv(np.array(rig.data.bones[name].matrix_local, dtype=np.float64)) @ back for name in bones])


def read(rig: Any, skin: Any, clips: dict[str, str]) -> tuple[dict[str, np.ndarray], float]:
    """One animal's arrays, and how far the skin they give lies from Blender's own at the most."""
    was, clip = rig.data.pose_position, rig.animation_data.action if rig.animation_data else None
    follows = [one for one in skin.modifiers if one.show_viewport]
    if len(follows) != 1 or follows[0].type != "ARMATURE" or follows[0].object != rig or follows[0].use_deform_preserve_volume:
        fail(f"{skin.name} does not follow {rig.name} alone, by plain linear skinning")
    rig.data.pose_position = "REST"
    points, faces = drawn(rig, skin)
    bones = [bone.name for bone in rig.data.bones if bone.use_deform]
    at = {name: k for k, name in enumerate(bones)}
    groups = {group.index: group.name for group in skin.vertex_groups}
    shares = np.zeros((len(points), len(bones)))
    for vertex in skin.data.vertices:
        for held in vertex.groups:
            if groups[held.group] in at:
                shares[vertex.index, at[groups[held.group]]] += held.weight
    whole = shares.sum(axis=1)
    if np.abs(whole - 1.0).max() > WHOLE:
        fail(f"{int((np.abs(whole - 1.0) > WHOLE).sum())} points are not held whole by the rig's bones")
    shares /= whole[:, None]
    onto = frame_of(rig)
    out = {
        "points": points,
        "faces": faces,
        "shares": shares,
        "bones": np.array(bones),
        "heads": moved(np.array([rig.data.bones[name].head_local for name in bones], dtype=np.float64), onto),
        "tails": moved(np.array([rig.data.bones[name].tail_local for name in bones], dtype=np.float64), onto),
    }
    rig.data.pose_position = "POSE"
    worst = 0.0
    for said, name in clips.items():
        first, last = play(rig, name)
        frames = []
        asked = {round(first + k * (last - first) / (HELD - 1)) for k in range(HELD)}
        for frame in range(first, last + 1):
            bpy.context.scene.frame_set(frame)
            now = carries(rig, bones)
            frames.append(now)
            if frame in asked:
                mine = np.einsum("pb,bij,pj->pi", shares, now[:, :3, :3], points, optimize=True) + shares @ now[:, :3, 3]
                worst = max(worst, float(np.linalg.norm(mine - drawn(rig, skin)[0], axis=1).max()))
        out[f"clip.{said}"] = np.array(frames)
    if rig.animation_data:
        rig.animation_data.action = clip
    rig.data.pose_position = was
    if worst > SAME:
        fail(f"the skin the arrays give lies {worst * 1000:.3f} mm from the one Blender draws")
    return out, worst


def written(out: Path, arrays: dict[str, np.ndarray], mark: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays, study_sha256=np.array(mark))


def self_test() -> None:
    """Read a made-up animal: a box of skin held by two bones, the second of which a clip bends, and see three spoiled ones refused."""

    def made() -> tuple[Any, Any]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        data = bpy.data.armatures.new("Made")
        rig = bpy.data.objects.new("Made", data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        for name, head, tail in (("DEF-one", (0, 0, 2), (0, 0, 1)), ("DEF-two", (0, 0, 1), (0, -0.5, 0)), ("handle", (0, 0, 2), (0, 1, 2))):
            bone = data.edit_bones.new(name)
            bone.head, bone.tail = head, tail
        data.edit_bones["DEF-two"].parent = data.edit_bones["DEF-one"]
        bpy.ops.object.mode_set(mode="OBJECT")
        data.bones["handle"].use_deform = False
        mesh = bpy.data.meshes.new("Skin")
        corners = [(x, y, z) for z in (0.0, 1.0, 2.0) for x, y in ((-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1))]
        sides = [(4 * k + a, 4 * k + (a + 1) % 4, 4 * k + 4 + (a + 1) % 4, 4 * k + 4 + a) for k in range(2) for a in range(4)]
        mesh.from_pydata(corners, [], [(3, 2, 1, 0), *sides, (8, 9, 10, 11)])
        skin = bpy.data.objects.new("Skin", mesh)
        bpy.context.scene.collection.objects.link(skin)
        skin.parent = rig
        for name, shares in (("DEF-one", (0.0, 0.25, 1.0)), ("DEF-two", (1.0, 0.75, 0.0))):
            group = skin.vertex_groups.new(name=name)
            for k, share in enumerate(shares):
                group.add(list(range(4 * k, 4 * k + 4)), share, "REPLACE")
        follow = skin.modifiers.new("Follow", "ARMATURE")
        follow.object = rig
        rig.location, rig.scale = (7.0, 0.0, 0.0), (3.0, 3.0, 3.0)
        bend = rig.pose.bones["DEF-two"]
        bend.rotation_mode = "XYZ"
        for frame, turn in ((0, 0.0), (8, 0.9)):
            bend.rotation_euler = (turn, 0.0, 0.0)
            bend.keyframe_insert(data_path="rotation_euler", frame=frame)
        rig.animation_data.action.name = "Bend"
        return rig, skin

    rig, skin = made()
    arrays, worst = read(rig, skin, {"bend": "Bend"})
    if arrays["points"].shape != (12, 3) or list(arrays["bones"]) != ["DEF-one", "DEF-two"] or arrays["clip.bend"].shape != (9, 2, 4, 4):
        fail("the made-up animal was not read whole")
    # The second bone's tail is half a unit ahead of the rig's origin and on its floor, and the rig is three times its own size.
    if np.abs(arrays["tails"][1] - [1.5, 0.0, 0.0]).max() > 1e-6 or np.abs(arrays["heads"][0] - [0.0, 6.0, 0.0]).max() > 1e-6:
        fail("the made-up animal's bones were not read where they are")
    # The corner made at the animal's left, ahead, lies to the left in the joint file's axes: Blender's X is the animal's left as it faces -Y.
    if np.abs(arrays["points"][1] - [0.3, 0.0, -0.3]).max() > 1e-6:
        fail("the made-up animal's skin was not turned into the joint file's axes")
    if np.abs(arrays["clip.bend"][0] - np.eye(4)).max() > 1e-6 or np.abs(arrays["clip.bend"][8][0] - np.eye(4)).max() > 1e-6 or np.abs(arrays["clip.bend"][8][1] - np.eye(4)).max() < 0.5:
        fail("the made-up animal's clip was not read")
    with tempfile.TemporaryDirectory() as folder:
        written(Path(folder) / "made" / "made.npz", arrays, "none")
        with np.load(Path(folder) / "made" / "made.npz", allow_pickle=False) as back:
            if sorted(back.files) != sorted([*arrays, "study_sha256"]):
                fail("the arrays were not all written")

    def unheld(_: Any, skin: Any) -> None:
        skin.vertex_groups["DEF-two"].add([0], 0.5, "REPLACE")

    def kept(_: Any, skin: Any) -> None:
        skin.modifiers["Follow"].use_deform_preserve_volume = True

    def more(_: Any, skin: Any) -> None:
        skin.modifiers.new("Smooth", "SMOOTH").factor = 0.5

    spoiled: dict[str, Callable[[Any, Any], None]] = {"not held whole": unheld, "by plain linear skinning": kept, "alone, by plain": more}
    for wanted, spoil in spoiled.items():
        rig, skin = made()
        spoil(rig, skin)
        try:
            read(rig, skin, {"bend": "Bend"})
        except SystemExit as told:
            if wanted not in str(told):
                fail(f"a spoiled animal was refused for something else: {told}")
        else:
            fail(f"a spoiled animal was read as if nothing were wrong: {wanted}")
    print(json.dumps({"self_test": "passed", "spoiled_and_refused": len(spoiled), "worst_mm": round(worst * 1000, 6), "blender": bpy.app.version_string}))


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    if not args.study.is_file():
        fail(f"{args.study} is not there. Build it with: just rex-knees-held")
    mark = hashlib.sha256(args.study.read_bytes()).hexdigest()
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    rig, skin = bpy.data.objects.get(RIG), bpy.data.objects.get(SKIN)
    if rig is None or skin is None:
        fail(f"the study has no {RIG} with {SKIN} on it")
    arrays, worst = read(rig, skin, CLIPS)
    written(args.out, arrays, mark)
    print(
        json.dumps(
            {
                "points": len(arrays["points"]),
                "triangles": len(arrays["faces"]),
                "bones": len(arrays["bones"]),
                "frames": {name: len(arrays[f"clip.{name}"]) for name in CLIPS},
                "worst_mm": round(worst * 1000, 4),
                "out": str(args.out),
            }
        )
    )


if __name__ == "__main__":
    main()
