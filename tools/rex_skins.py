"""Write the skins and bone hulls of a refit study's animals as arrays, to be measured outside Blender.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_skins.py -- --out build/body-volume/direction-v1

Blender's own Python has NumPy and no SciPy, and `bodyvolume/direction.py`
cuts hulls with SciPy. So this only reads. It opens the study the eighth
refit built, changes nothing in it and saves no .blend.

Each animal of the study has a collection of the published bone hulls,
which ride on that animal's rig. For each one this writes one file of
arrays: the skin's points with the rig at rest and every shape key as the
study holds it, its triangles, the share of each point that the bones of
the spine, head and tail hold, the head's joint, and the hulls of the
neck, the trunk and the tail. Everything is in metres and stands as the
study has it, with Z up. `skins.json` lists the animals and names the
study by its checksum.

`--self-test` builds a made-up animal on a stand and checks what is
written for it. It needs no study.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "build" / "tyrannosaurus-rex" / "refit-v8" / "adult-knees.blend"
NUMBERS = ROOT / "species" / "tyrannosaurus-rex" / "reviews" / "refit-v8" / "refit.json"
OUT = ROOT / "build" / "body-volume" / "direction-v1"
HULLS = "Bones · published hulls · "
# Bones of the body's own length. Skin they hold is the body's and not a limb's.
AXIAL = ("DEF-pelvis", "DEF-spine", "DEF-scapula", "DEF-neck", "DEF-head", "DEF-jaw", "DEF-tongue", "DEF-eye", "DEF-tail")
HEAD = "DEF-head"
# Hulls of the regions that are measured, by the start of their names.
KEPT = ("Neck", "Torso", "Tail")


def fail(message):
    raise SystemExit(f"rex_skins: {message}")


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the study rex_knees.py built")
    parser.add_argument("--numbers", type=Path, default=NUMBERS, help="the eighth refit's numbers, for the study's scale")
    parser.add_argument("--out", type=Path, default=OUT, help="folder for the arrays")
    parser.add_argument("--self-test", action="store_true", help="check what is written for a made-up animal and stop")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def placed(thing, points):
    """Some of a thing's own points, where the scene has them."""
    turn = np.array(thing.matrix_world)
    return points @ turn[:3, :3].T + turn[:3, 3]


def animals():
    """Each animal that has a collection of hulls: its key, its name, its rig, its skin and its hulls."""
    found = []
    for group in bpy.data.collections:
        if not group.name.startswith(HULLS):
            continue
        hulls = [thing for thing in group.objects if thing.type == "MESH"]
        rigs = {thing.parent for thing in hulls if thing.parent is not None and thing.parent.type == "ARMATURE"}
        if len(rigs) != 1:
            fail(f"the hulls of {group.name!r} ride on {len(rigs)} rigs")
        rig = rigs.pop()
        skins = [
            thing
            for thing in bpy.data.objects
            if thing.type == "MESH" and any(m.type == "ARMATURE" and m.object == rig for m in thing.modifiers)
        ]
        if not skins:
            fail(f"no skin follows {rig.name}")
        skin = max(skins, key=lambda thing: len(thing.data.vertices))
        home = rig.users_collection[0].name if rig.users_collection else rig.name
        found.append((group.name[len(HULLS) :], home, rig, skin, hulls))
    # A study makes its animals one after another, and Blender numbers their rigs in that order.
    return sorted(found, key=lambda animal: animal[2].name)


def gathered(rig, skin, hulls, metres):
    """One animal's arrays, in metres. `metres` is how many one unit of the rig's own is."""
    was = rig.data.pose_position
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    unit = metres / float(np.linalg.norm(np.array(rig.matrix_world)[:3, 0]))
    drawn = skin.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = drawn.to_mesh()
    flat = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", flat)
    mesh.calc_loop_triangles()
    corners = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", corners)
    drawn.to_mesh_clear()
    points = placed(skin, flat.reshape(-1, 3)) * unit
    if len(points) != len(skin.data.vertices):
        fail(f"{skin.name} is drawn with {len(points)} points and stored with {len(skin.data.vertices)}")
    names = {group.index: group.name for group in skin.vertex_groups}
    bones = {bone.name for bone in rig.data.bones if bone.use_deform}
    share = np.zeros(len(points))
    for vertex in skin.data.vertices:
        held = [(names[g.group], g.weight) for g in vertex.groups if names[g.group] in bones]
        whole = sum(weight for _, weight in held)
        if whole > 0:
            share[vertex.index] = sum(weight for name, weight in held if name.startswith(AXIAL)) / whole
    out = {
        "skin": points,
        "faces": corners.reshape(-1, 3).astype(np.int64),
        "share": share,
        "head": placed(rig, np.array([rig.data.bones[HEAD].head_local]))[0] * unit,
    }
    for thing in hulls:
        name = thing.name.split(".")[0]
        if name.startswith(KEPT):
            out["hull " + name] = placed(thing, np.array([vertex.co for vertex in thing.data.vertices])) * unit
    rig.data.pose_position = was
    bpy.context.view_layer.update()
    return out


def self_test():
    """A made-up animal on a stand twice life size: a box of skin on two bones with one shape key."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    stand = bpy.data.objects.new("Stand", None)
    stand.scale = (2.0, 2.0, 2.0)
    stand.location = (10.0, 0.0, 0.0)
    scene.collection.objects.link(stand)
    home = bpy.data.collections.new("A made-up animal")
    scene.collection.children.link(home)
    rig = bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig"))
    home.objects.link(rig)
    rig.parent = stand
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, start, end in ((HEAD, (0, 0, 0), (0, 1, 0)), ("DEF-thigh.L", (0, 0, 0), (0, 0, -1))):
        bone = rig.data.edit_bones.new(name)
        bone.head, bone.tail = start, end
    bpy.ops.object.mode_set(mode="OBJECT")

    def box(name, size, group):
        made = bmesh.new()
        bmesh.ops.create_cube(made, size=size)
        mesh = bpy.data.meshes.new(name)
        made.to_mesh(mesh)
        made.free()
        thing = bpy.data.objects.new(name, mesh)
        group.objects.link(thing)
        thing.parent = rig
        return thing

    skin = box("Skin", 2.0, home)
    skin.modifiers.new("Rig", "ARMATURE").object = rig
    upper = [vertex.index for vertex in skin.data.vertices if vertex.co.z > 0]
    lower = [vertex.index for vertex in skin.data.vertices if vertex.co.z < 0]
    skin.vertex_groups.new(name=HEAD).add(upper, 1.0, "REPLACE")
    skin.vertex_groups.new(name="DEF-thigh.L").add(lower, 1.0, "REPLACE")
    skin.vertex_groups.new(name="Not a bone").add(lower, 1.0, "REPLACE")
    skin.shape_key_add(name="Basis")
    key = skin.shape_key_add(name="Taller")
    for index in upper:
        key.data[index].co.z += 1.0
    key.value = 0.5
    hulls = bpy.data.collections.new(HULLS + "made-up")
    scene.collection.children.link(hulls)
    box("Torso 1.001", 1.0, hulls)
    box("Thigh 1 L.001", 1.0, hulls)
    # A pose that must not show: the arrays are of the rig at rest.
    rig.pose.bones["DEF-thigh.L"].rotation_mode = "XYZ"
    rig.pose.bones["DEF-thigh.L"].rotation_euler = (0.7, 0.0, 0.0)
    bpy.context.view_layer.update()
    found = animals()
    if [(key, name) for key, name, *_ in found] != [("made-up", "A made-up animal")]:
        fail(f"self-test: the made-up animal is found as {[(key, name) for key, name, *_ in found]}")
    _, _, its_rig, its_skin, its_hulls = found[0]
    # Three metres for one unit of the rig's own, on a stand that draws it twice as large.
    held = gathered(its_rig, its_skin, its_hulls, 3.0)
    if sorted(held) != ["faces", "head", "hull Torso 1", "share", "skin"]:
        fail(f"self-test: the arrays written are {sorted(held)}")
    skin_points = held["skin"]
    low, high = skin_points.min(axis=0), skin_points.max(axis=0)
    # A box 2 across, made 0.5 taller by its key, at 3 m a unit about the stand's place.
    wanted = (np.array([12.0, -3.0, -3.0]), np.array([18.0, 3.0, 4.5]))
    if not (np.allclose(low, wanted[0], atol=1e-6) and np.allclose(high, wanted[1], atol=1e-6)):
        fail(f"self-test: the skin's box is {low} to {high}, not {wanted[0]} to {wanted[1]}")
    if held["faces"].shape != (12, 3) or sorted(held["share"].tolist()) != [0.0] * 4 + [1.0] * 4:
        fail("self-test: a box's twelve triangles and its two bones' shares are not what was written")
    if not np.allclose(held["head"], [15.0, 0.0, 0.0], atol=1e-6):
        fail(f"self-test: the head's joint is at {held['head']}")
    size = np.ptp(held["hull Torso 1"], axis=0)
    if not np.allclose(size, 3.0, atol=1e-6):
        fail(f"self-test: a hull one unit across is written {size} m across")
    if abs(its_rig.pose.bones["DEF-thigh.L"].rotation_euler[0] - 0.7) > 1e-6 or its_rig.data.pose_position != "POSE":
        fail("self-test: the rig is not left posed as it was")
    with tempfile.TemporaryDirectory() as folder:
        np.savez(Path(folder) / "made-up.npz", **held)
        with np.load(Path(folder) / "made-up.npz") as back:
            if sorted(back.files) != sorted(held):
                fail("self-test: the arrays do not read back")
    print("rex_skins: self-test passed · a made-up animal's skin, shares, head and hull are written in metres at rest")


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    if not args.study.exists():
        fail(f"{args.study} is not there: build the eighth refit first")
    metres = json.loads(args.numbers.read_text(encoding="utf-8"))["metres_for_one_file_unit"]
    checksum = hashlib.sha256(args.study.read_bytes()).hexdigest()
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    args.out.mkdir(parents=True, exist_ok=True)
    listed = []
    for key, name, rig, skin, hulls in animals():
        held = gathered(rig, skin, hulls, metres)
        missing = [start for start in KEPT if not any(found.startswith("hull " + start) for found in held)]
        if missing:
            fail(f"{name} has no hull of its {', '.join(missing)}")
        np.savez(args.out / f"{key}.npz", **held)
        listed.append({"key": key, "label": name, "file": f"{key}.npz", "skin_points": len(held["skin"])})
        print(f"rex_skins: {key} · {name} · {len(held['skin'])} points, {sum(1 for found in held if found.startswith('hull '))} hulls")
    record = {
        "study": args.study.name,
        "study_sha256": checksum,
        "blender": bpy.app.version_string,
        "metres_for_one_file_unit": metres,
        "animals": listed,
    }
    (args.out / "skins.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"rex_skins: wrote {len(listed)} animals to {args.out}")


if __name__ == "__main__":
    main()
