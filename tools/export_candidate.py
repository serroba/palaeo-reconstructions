"""Export face study V7 as a local web candidate, then reopen and measure it.

Run in Blender with -- export or -- check. Nothing here publishes anything. The
candidate stays under build/. The review is species/tyrannosaurus-rex/reviews/export-v1.
"""
import json
import sys
from math import degrees, radians
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate
import catalogue
import face_studio
from blender_rex import META, OUT, REFERENCE, ROOT, SPECIES, require
from rex_lips import CLOSURE

VERSION = "0.3.0"
# Largest share of the head's unmoved vertices whose normal may turn by more than a degree.
# Candidate 0.3.0 turns 0.5%, all beside the new lips. Candidate 0.2.0 turned 83%.
NORMALS_TURNED = 0.05
FOLDER = OUT / f"candidate-{VERSION}"
WORK = FOLDER / "work"
STUDY = WORK / "face-studio.blend"
MODEL = FOLDER / Path(REFERENCE["model"]).name
POSTER = FOLDER / Path(REFERENCE["poster"]).name
FPS = 30
# WebP quality. At 88 the twelve textures come out about as large as the reference's.
QUALITY = 88
RIG = "TRex_Rig"
LIPS = "04 | Scale transition"
TONE = "Mouth tone"
RIGID = ("Eye.L", "Eye.R", "Cornea.L", "Cornea.R")
PARTS = ("TRex_Tongue", *RIGID)
# The site's loader has no decoder for compressed geometry or KTX2 textures.
LOADABLE = {"EXT_texture_webp"}
# Largest distance, in model units, a vertex may sit from where it should. The animal is one unit long.
LIMIT = 1e-4
CHANGES = (
    "Lips added by Palaeo Reconstructions, face study V7: connected mouth geometry, two "
    "jaw-driven morph targets and a mouth tone in vertex colours. The lips are this project's "
    "modification and not the original artist's work. Duplicate head vertices merged, with "
    "the original normals kept except beside the lips. Textures resized and converted to WebP. Added tangent vectors. "
    "Moved skinned meshes out of identity parent. Joint animation unchanged."
)
INPUTS = {"Base Color": "baseColorTexture", "Metallic": "metallicRoughnessTexture",
          "Roughness": "metallicRoughnessTexture", "Normal": "normalTexture"}


# Export


def build_study():
    """Build face study V7 with its own generator and its own checks, inside this candidate's folder."""
    WORK.mkdir(parents=True, exist_ok=True)
    face_studio.STUDY = STUDY
    face_studio.build()
    face_studio.check()


def open_study():
    require(STUDY.is_file(), "Missing study. Run the export first.")
    bpy.ops.wm.open_mainfile(filepath=str(STUDY), use_scripts=False)
    return bpy.context.scene, bpy.data.objects[RIG], bpy.data.objects[face_studio.SURFACE]


def strip_studio(scene, rig, face):
    """Remove what only Blender can use. Returns the names of everything left behind."""
    jaw = rig.pose.bones[REFERENCE["roles"]["jaw"]]
    keep = {RIG, face.name, *PARTS}
    left = {
        "objects": sorted(f"{o.name} ({o.type.lower()})" for o in bpy.data.objects if o.name not in keep),
        "constraints": [f"{jaw.name}: {c.name}" for c in jaw.constraints],
        "drivers": [f"{o.name}: {c.data_path}" for o in (rig, face) for c in o.animation_data.drivers],
        "controls": sorted(bpy.data.objects[face_studio.CONTROL].keys()),
        "actions": sorted(a.name for a in bpy.data.actions if a.name not in REFERENCE["clips_seconds"]),
        "vertex_groups": sorted(g.name for g in face.vertex_groups if g.name not in rig.data.bones),
        "attributes": sorted(a.name for a in face.data.attributes
                             if a.name.startswith("Mouth") and a.name != TONE),
        "markers": [m.name for m in scene.timeline_markers],
        "texts": [t.name for t in bpy.data.texts],
        "world_and_render": [scene.world.name, scene.render.engine, scene.view_settings.look],
    }
    for constraint in list(jaw.constraints):
        jaw.constraints.remove(constraint)
    for owner in (rig, face):
        for curve in list(owner.animation_data.drivers):
            owner.animation_data.drivers.remove(curve)
    for obj in list(bpy.data.objects):
        if obj.name not in keep:
            bpy.data.objects.remove(obj, do_unlink=True)
    face.hide_render = face.hide_viewport = False
    face.name = face_studio.NAME
    play(rig, bpy.data.actions[REFERENCE["viewer_clips"][0]])
    for track in list(rig.animation_data.nla_tracks):
        rig.animation_data.nla_tracks.remove(track)
    for action in list(bpy.data.actions):
        if action.name not in REFERENCE["clips_seconds"]:
            bpy.data.actions.remove(action)
    return left


def retime(scene):
    """The master keeps 30 fps clips in a 24 fps scene. Put every key on a whole frame at 30 fps."""
    require(scene.render.fps_base == 1, "Unexpected frame rate base")
    ratio = FPS / scene.render.fps
    scene.render.fps = FPS
    worst = 0.0
    for action in bpy.data.actions:
        for layer in action.layers:
            for strip in layer.strips:
                for slot in action.slots:
                    bag = strip.channelbag(slot)
                    for curve in bag.fcurves if bag else ():
                        for key in curve.keyframe_points:
                            old = key.co[0]
                            new = candidate.whole_frame(old * ratio)
                            worst = max(worst, abs(old * ratio - new))
                            key.handle_left[0] = new + (key.handle_left[0] - old) * ratio
                            key.handle_right[0] = new + (key.handle_right[0] - old) * ratio
                            key.co[0] = new
                        curve.update()
        start, end = action.frame_range
        require(abs((end - start) / FPS - REFERENCE["clips_seconds"][action.name]) < 0.001,
                f"Duration changed for {action.name}")
    return worst


def restore_cornea():
    """The studio darkens the cornea for its own lights. Put the master's cornea back."""
    name = "Eye_Cornea_FBX"
    study = bpy.data.materials[name]
    with bpy.data.libraries.load(str(SPECIES / META["source"]), link=False) as (_, wanted):
        wanted.materials = [name]
    master = wanted.materials[0]
    for obj in bpy.data.objects:
        for slot in obj.material_slots:
            if slot.material == study:
                slot.material = master
    bpy.data.materials.remove(study)
    master.name = name


def carry_mouth_tone(material):
    """Multiply the skin by the Mouth tone attribute with a node the exporter reads as vertex colour."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    old = next(n for n in nodes if n.type == "MIX_RGB")
    require(old.blend_type == "MULTIPLY" and old.inputs[0].default_value == 1, "Unexpected tone node")
    new = nodes.new("ShaderNodeMix")
    new.data_type, new.blend_type, new.location = "RGBA", "MULTIPLY", old.location
    # A Mix node keeps one socket of each name per data type. These are the colour ones.
    factor, first, second, result = new.inputs[0], new.inputs[6], new.inputs[7], new.outputs[2]
    require((first.type, second.type, result.type) == ("RGBA",) * 3, "Unexpected Mix node layout")
    factor.default_value = 1
    links.new(old.inputs[1].links[0].from_socket, first)
    links.new(old.inputs[2].links[0].from_socket, second)
    for link in list(old.outputs[0].links):
        links.new(result, link.to_socket)
    nodes.remove(old)


def image_behind(socket):
    queue = [socket]
    while queue:
        for link in queue.pop(0).links:
            if link.from_node.type == "TEX_IMAGE":
                return link.from_node.image
            queue.extend(link.from_node.inputs)
    return None


def size_textures(sizes):
    """Scale each image to the size the reference uses for the same material and purpose."""
    chosen = {}
    materials = {m.name: m for o in bpy.data.objects if o.type == "MESH" for m in o.data.materials}
    # Materials the reference has come first. A new material may only reuse their images.
    for name, material in sorted(materials.items(), key=lambda item: item[0] not in sizes):
        shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        for socket, slot in INPUTS.items():
            image = image_behind(shader.inputs[socket])
            if image is None:
                continue
            size = tuple(sizes[name][slot]["size"]) if name in sizes else chosen.get(image.name)
            require(size and chosen.setdefault(image.name, size) == size, f"No single size for {image.name}")
    for name, size in chosen.items():
        bpy.data.images[name].scale(*size)
    return chosen


def export():
    build_study()
    scene, rig, face = open_study()
    reference, binary = candidate.split_glb((SPECIES / REFERENCE["model"]).read_bytes())
    left = strip_studio(scene, rig, face)
    rounding = retime(scene)
    restore_cornea()
    carry_mouth_tone(bpy.data.materials[LIPS])
    sizes = size_textures(candidate.texture_slots(reference, binary))
    raw = WORK / "raw.glb"
    result = bpy.ops.export_scene.gltf(
        filepath=str(raw), export_format="GLB", export_copyright=META["provenance"]["credit"],
        export_image_format="WEBP", export_image_quality=QUALITY,
        export_tangents=True, export_yup=True, export_apply=False,
        export_animations=True, export_animation_mode="ACTIONS", export_frame_range=False,
        export_force_sampling=True, export_optimize_animation_size=True,
        export_optimize_animation_keep_anim_armature=True, export_anim_single_armature=True,
        export_reset_pose_bones=True, export_rest_position_armature=True,
        export_skins=True, export_influence_nb=4, export_all_influences=False,
        export_morph=True, export_morph_normal=True, export_morph_tangent=False,
        export_morph_animation=True, export_try_sparse_sk=True, export_try_omit_sparse_sk=False,
        export_vertex_color="MATERIAL", export_all_vertex_colors=False,
        export_extras=False, export_cameras=False, export_lights=False,
    )
    require(result == {"FINISHED"}, "Export failed")
    doc, binary = candidate.split_glb(raw.read_bytes())
    lifted = candidate.lift_skinned_meshes(doc)
    plain = candidate.drop_white_colours(doc, binary)
    binary = candidate.compact(doc, binary)
    candidate.stamp(doc, META["provenance"], CHANGES, VERSION)
    MODEL.write_bytes(candidate.join_glb(doc, binary))
    record = {
        "candidate": VERSION, "blender": bpy.app.version_string, "exporter": doc["asset"]["generator"],
        "bytes": MODEL.stat().st_size, "webp_quality": QUALITY, "frames_per_second": FPS,
        "largest_key_rounding_frames": rounding, "texture_sizes": sizes,
        "moved_to_scene_root": lifted, "white_vertex_colours_removed_from": plain,
        "bytes_as_exported": raw.stat().st_size, "left_in_blender": left,
    }
    (WORK / "export.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{MODEL.relative_to(ROOT)}: {record['bytes']:,} bytes")


# Reopen and measure


def play(owner, action):
    """Make one clip the active animation of a rig or of a mesh's shape keys."""
    data = owner.animation_data or owner.animation_data_create()
    data.action = action
    slots = [s for s in action.slots if s.target_id_type == owner.id_type] or list(action.slots)
    data.action_slot = slots[0]


def world(flat, matrix):
    m = np.array(matrix, dtype=np.float64)
    return (flat.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3]).astype(np.float32)


def rest(obj):
    flat = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", flat)
    return world(flat, obj.matrix_world)


def sample(scene, rig, parts, clip, keys=None, measure_jaw=False):
    """World position of every vertex at each thirtieth of a second of a clip."""
    count = round(REFERENCE["clips_seconds"][clip] * FPS) + 1
    rate = round(scene.render.fps / scene.render.fps_base)
    play(rig, bpy.data.actions[clip])
    if keys and keys.animation_data and keys.animation_data.action:
        play(keys, bpy.data.actions[clip])
    points = {n: np.empty((count, len(o.data.vertices), 3), np.float32) for n, o in parts.items()}
    weights, gaps = [], []
    jaw = rig.pose.bones[REFERENCE["roles"]["jaw"]]
    for k in range(count):
        whole, part = divmod(k * rate, FPS)
        scene.frame_set(whole, subframe=part / FPS)
        graph = bpy.context.evaluated_depsgraph_get()
        for name, obj in parts.items():
            posed = obj.evaluated_get(graph)
            flat = np.empty(points[name].shape[1] * 3, np.float32)
            posed.data.vertices.foreach_get("co", flat)
            points[name][k] = world(flat, posed.matrix_world)
        if keys:
            weights.append([b.value for b in keys.evaluated_get(graph).key_blocks[1:]])
        if measure_jaw:
            gaps.append(CLOSURE - degrees((jaw.parent.matrix.inverted() @ jaw.matrix).to_euler("XYZ").x))
    return points, weights, gaps


def pairs(source, target, tolerance):
    """For each target point, the source points in the same place."""
    tree = KDTree(len(source))
    for index, point in enumerate(source.tolist()):
        tree.insert(point, index)
    tree.balance()
    return [[index for _, index, _ in tree.find_range(point, tolerance)] for point in target.tolist()]


def distances(source, target, options):
    """Distance of each matched target vertex from its source vertex at every sampled moment.

    Where several source vertices rest in one place, such as the two sides of a texture seam
    or touching lips, the one that stays closest through the whole clip is taken.
    """
    matched = np.array([i for i, found in enumerate(options) if found], dtype=np.int64)
    chosen = np.array([options[i][0] for i in matched], dtype=np.int64)
    for place, i in enumerate(matched):
        if len(options[i]) > 1:
            worst = [np.linalg.norm(target[:, i] - source[:, j], axis=1).max() for j in options[i]]
            chosen[place] = options[i][int(np.argmin(worst))]
    return matched, chosen, np.linalg.norm(target[:, matched] - source[:, chosen], axis=2)


def spread(values):
    if not values.size:
        return {"count": 0}
    return {"count": int(values.size), "max": float(values.max()), "mean": float(values.mean()),
            "p99": float(np.percentile(values, 99))}


def corners(obj):
    """Every face corner of a mesh as the file stores one: place, texture coordinate and normal, by material."""
    mesh = obj.data
    vertex = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", vertex)
    place = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", place)
    uv = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers.active.data.foreach_get("uv", uv)
    normal = np.empty(len(mesh.loops) * 3, np.float32)
    mesh.corner_normals.foreach_get("vector", normal)
    # The file is Y up with V measured from the top. Stay in single precision so both round alike.
    place, normal, uv = place.reshape(-1, 3)[vertex], normal.reshape(-1, 3), uv.reshape(-1, 2)
    place = np.stack([place[:, 0], place[:, 2], -place[:, 1]], axis=1).tolist()
    normal = np.stack([normal[:, 0], normal[:, 2], -normal[:, 1]], axis=1).tolist()
    uv = np.stack([uv[:, 0], np.float32(1) - uv[:, 1]], axis=1).tolist()
    found = {}
    for polygon in mesh.polygons:
        rows = found.setdefault(mesh.materials[polygon.material_index].name, [])
        rows += [(place[i], uv[i], normal[i]) for i in polygon.loop_indices]
    return found


def mouth_vertices(face):
    """Source vertices the study added or moves: its mouth groups, its lip faces and its shape keys."""
    groups = {g.index for g in face.vertex_groups if g.name.startswith("Mouth | ")}
    chosen = {v.index for v in face.data.vertices if any(g.group in groups for g in v.groups)}
    chosen |= {v for p in face.data.polygons if face.data.materials[p.material_index].name == LIPS
               for v in p.vertices}
    blocks = face.data.shape_keys.key_blocks
    base = np.empty(len(face.data.vertices) * 3, np.float32)
    blocks[0].data.foreach_get("co", base)
    for block in blocks[1:]:
        moved = np.empty_like(base)
        block.data.foreach_get("co", moved)
        delta = np.abs(moved - base).reshape(-1, 3).max(axis=1)
        chosen |= set(np.nonzero(delta > 1e-7)[0].tolist())
    return chosen


def crossings(face, points):
    """Sampled moments at which the upper and lower lips pass through each other."""
    surfaces = list(face_studio.mouth_triangles(face))
    found = {}
    for moment, frame in enumerate(points):
        upper, lower = (BVHTree.FromPolygons(frame[ids].tolist(), triangles, all_triangles=True)
                        for ids, triangles in surfaces)
        hits = len(upper.overlap(lower))
        if hits:
            found[moment] = hits
    return found


def read_source():
    """Sample the study as Blender plays it, with its live drivers."""
    scene, rig, face = open_study()
    parts = {"face": face, **{name: bpy.data.objects[name] for name in PARTS}}
    keys = face.data.shape_keys
    source = {
        "bones": sorted(b.name for b in rig.data.bones),
        "triangles": sum(len(p.vertices) - 2 for o in parts.values() for p in o.data.polygons),
        "clips_seconds": {}, "gap_degrees": {}, "lip_crossings": {}, "samples": {},
        "rest": {n: rest(o) for n, o in parts.items() if n not in RIGID},
        "mouth": mouth_vertices(face), "names": [b.name for b in keys.key_blocks[1:]],
        "corners": corners(face),
    }
    rate = scene.render.fps / scene.render.fps_base
    for clip in REFERENCE["clips_seconds"]:
        start, end = bpy.data.actions[clip].frame_range
        source["clips_seconds"][clip] = (end - start) / rate
        if clip in REFERENCE["viewer_clips"]:
            points, weights, gaps = sample(scene, rig, parts, clip, keys, measure_jaw=True)
            source["samples"][clip] = (points, weights)
            source["lip_crossings"][clip] = crossings(face, points["face"])
        else:
            _, _, gaps = sample(scene, rig, {}, clip, measure_jaw=True)
        source["gap_degrees"][clip] = gaps
    return source


def reopen(path):
    """Import a GLB into an empty Blender and return its scene, rig and meshes."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    bpy.ops.import_scene.gltf(filepath=str(path))
    rig = bpy.data.objects[RIG]
    for obj in bpy.data.objects:
        if any(c.name == "glTF_not_exported" for c in obj.users_collection):
            obj.hide_render = True
    skinned = [o for o in bpy.data.objects
               if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
    face = max(skinned, key=lambda o: len(o.data.vertices))
    return scene, rig, {"face": face, **{name: bpy.data.objects[name] for name in PARTS}}


def read_model(path):
    scene, rig, parts = reopen(path)
    keys = parts["face"].data.shape_keys
    model = {
        "bones": sorted(b.name for b in rig.data.bones),
        "rest": {n: rest(o) for n, o in parts.items() if n not in RIGID},
        "samples": {clip: sample(scene, rig, parts, clip, keys)[:2] for clip in REFERENCE["viewer_clips"]},
        "head": list(rig.matrix_world @ rig.pose.bones[REFERENCE["roles"]["head"]].head),
        "materials": [m.name for m in parts["face"].data.materials],
        "colours": [a.name for a in parts["face"].data.color_attributes],
        "keys": [b.name for b in keys.key_blocks[1:]] if keys else [],
    }
    box = np.concatenate([p.reshape(-1, 3) for points, _ in model["samples"].values() for p in points.values()])
    # Blender is Z up. Report the box in the file's own axes, where the animal faces +Z and Y is up.
    low, high = box.min(axis=0), box.max(axis=0)
    model["box_min"] = [float(low[0]), float(low[2]), float(-high[1])]
    model["box_max"] = [float(high[0]), float(high[2]), float(-low[1])]
    model["head"] = [model["head"][0], model["head"][2], -model["head"][1]]
    return model


def compare(source, model, mouth=None, names=("face", *PARTS)):
    """Follow each part through idle and walk and report how far the model strays from the source."""
    report = {}
    for name in names:
        first = REFERENCE["viewer_clips"][0]
        if name in RIGID:
            # Rigid parts hang from one bone, so they are matched where they sit at the first moment.
            anchors = source["samples"][first][0][name][0], model["samples"][first][0][name][0]
        else:
            anchors = source["rest"][name], model["rest"][name]
        options = pairs(*anchors, 1e-5 if name not in RIGID else LIMIT)
        entry = {"vertices": len(options), "unmatched": sum(not o for o in options),
                 "several_candidates": sum(len(o) > 1 for o in options)}
        for clip in REFERENCE["viewer_clips"]:
            _, chosen, far = distances(source["samples"][clip][0][name],
                                       model["samples"][clip][0][name], options)
            if name == "face" and mouth is not None:
                inside = np.isin(chosen, list(mouth))
                entry[clip] = {"mouth": spread(far[:, inside]), "elsewhere": spread(far[:, ~inside])}
                moment, vertex = np.unravel_index(int(far.argmax()), far.shape)
                entry[clip]["largest_at_seconds"] = moment / FPS
                entry[clip]["largest_in_mouth"] = bool(inside[vertex])
            else:
                entry[clip] = spread(far)
        report[name] = entry
    return report


def against_reference(model, reference, mouth_pairs):
    """Where the candidate still has a reference vertex, how far it sits from it through idle and walk."""
    report = compare(reference, model, names=PARTS)
    name = "face"
    options = pairs(reference["rest"][name], model["rest"][name], 1e-5)
    outside = [found if i not in mouth_pairs else [] for i, found in enumerate(options)]
    entry = {"vertices": len(options), "outside_mouth": len(options) - len(mouth_pairs),
             "outside_mouth_without_reference_vertex": sum(not o for i, o in enumerate(options)
                                                           if i not in mouth_pairs)}
    for clip in REFERENCE["viewer_clips"]:
        _, _, far = distances(reference["samples"][clip][0][name], model["samples"][clip][0][name], outside)
        entry[clip] = spread(far)
    report[name] = entry
    return report


def document_checks(data, source, reference_data):
    """Checks on the file itself, with the catalogue's own rules for the reference."""
    doc, binary = candidate.split_glb(data)
    other, other_binary = candidate.split_glb(reference_data)
    catalogue.verify(SPECIES)
    catalogue.check_model(doc, candidate.expectations(REFERENCE, source["triangles"]), META["provenance"])
    require(len(data) <= REFERENCE["budget_bytes"], "Candidate exceeds the budget")
    used, needed = set(doc.get("extensionsUsed", [])), set(doc.get("extensionsRequired", []))
    require(used <= LOADABLE and needed <= LOADABLE, f"The viewer cannot load {sorted(used | needed)}")
    names, parents = candidate.joints(doc)
    theirs, their_parents = candidate.joints(other)
    require(sorted(names) == source["bones"] == sorted(theirs), "Joint names changed")
    require(parents == their_parents, "Joint hierarchy changed")
    clips, their_clips = candidate.clips(doc), candidate.clips(other)
    for name, clip in clips.items():
        require(abs(clip["seconds"] - source["clips_seconds"][name]) < 0.001, f"Clip length changed: {name}")
        require((clip["keys"], clip["joint_channels"]) ==
                (their_clips[name]["keys"], their_clips[name]["joint_channels"]), f"Clip keyed differently: {name}")
        require(clip["weight_channels"] == 1, f"Lip animation missing from {name}")
    slots, their_slots = candidate.texture_slots(doc, binary), candidate.texture_slots(other, other_binary)
    for material, wanted in their_slots.items():
        for slot, image in wanted.items():
            mine = slots[material][slot]
            require(mine["mime"] == "image/webp" and mine["size"] == image["size"],
                    f"Texture changed: {material} {slot}")
    morphs = candidate.morph_targets(doc)
    require(len(morphs) == 1 and next(iter(morphs.values()))["names"] == source["names"], "Lip shapes missing")
    lips = next(i for i, m in enumerate(doc["materials"]) if m["name"] == LIPS)
    coloured = {doc["materials"][p["material"]]["name"] for m in doc["meshes"] for p in m["primitives"]
                if "COLOR_0" in p["attributes"]}
    require(coloured == {LIPS}, "Mouth tone missing or on the wrong surface")
    require(slots[LIPS] == slots["TRex_Head_v3"], "Lips no longer share the head textures")
    asset = doc["asset"]
    require(asset["extras"]["modified_by"] == candidate.PROJECT and "lips" in asset["extras"]["changes"].lower(),
            "Missing modification notice")
    carried = {}
    for material, rows in source["corners"].items():
        angles, missing = candidate.normals_carried(doc, binary, material, rows)
        carried[material] = {**candidate.summarise(angles), "corners_without_a_vertex": missing}
        require(not missing and carried[material]["max"] < 0.1, f"Normals of {material} differ from the study")
    # A vertex that kept its place and texture coordinate should be lit as it was. The lips add
    # new neighbours along the mouth, so a few vertices turn. A merge that drops the artist's
    # normals turns most of the head, which is what candidate 0.2.0 shipped with.
    changed = {material: candidate.normal_change(doc, binary, other, other_binary, material)
               for material in ("TRex_Body_v3", "TRex_Head_v3")}
    turned = {material: candidate.share_over(angles, 1.0) for material, angles in changed.items()}
    require(turned["TRex_Body_v3"] == 0 and turned["TRex_Head_v3"] < NORMALS_TURNED,
            "The shading of the original skin changed away from the mouth")
    return {
        "bytes": len(data), "reference_bytes": len(reference_data), "budget_bytes": REFERENCE["budget_bytes"],
        "sha256": catalogue.digest(data), "asset": asset,
        "extensions_used": sorted(used), "extensions_required": sorted(needed),
        "scene_roots": [doc["nodes"][n].get("name") for n in doc["scenes"][doc.get("scene", 0)]["nodes"]],
        "joints": len(names), "triangles": candidate.triangles(doc),
        "reference_triangles": candidate.triangles(other),
        "clips": clips, "reference_clips": their_clips,
        "joint_animation_against_reference": candidate.compare_clips(doc, binary, other, other_binary),
        "morph_targets": morphs, "lip_material_index": lips,
        "textures": {m: {s: {"size": i["size"], "bytes": i["bytes"], "reference_bytes": their_slots[m][s]["bytes"]}
                         for s, i in found.items()} for m, found in slots.items() if m in their_slots},
        "bytes_by_use": candidate.bytes_by_use(doc), "reference_bytes_by_use": candidate.bytes_by_use(other),
        "normals_against_study_degrees": carried,
        "normal_change_degrees": {
            material: {**candidate.summarise(angles), "share_over_one_degree": turned[material]}
            for material, angles in changed.items()},
    }


# Pictures


ASPECT = 1.5
SIZE = (720, 480)
# The site turns the animal a quarter turn and enlarges it six times. A point (X, Y, Z) of its
# scene is (Z, X, Y) / 6 here. The first two views copy its whole-animal and head cameras.
VIEWS = {
    "site-whole": (Vector((0, -0.3, 1.21)) / 6, Vector((1, -0.62, 0.14)), max(13.7 / ASPECT, 7.9) / 6),
    "site-head": (Vector((0, -2.32, 1.93)) / 6, Vector((1, -0.45, 0.07)), max(3.2 / ASPECT, 3.25) / 6),
    # Closer than the site starts. These follow the jaw joint so both models stay framed alike.
    "mouth-side": (None, Vector((1, -0.25, 0.05)), 0.5),
    "mouth-front": (None, Vector((0.45, -1, 0.12)), 0.5),
}
MOUTH = Vector((0, -0.08, 0.03))


def stage(scene):
    """One camera, two suns and a sky placed like the site's lights. The renderer is Blender's."""
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.cycles.seed = 0
    scene.render.image_settings.file_format = "WEBP"
    scene.render.image_settings.quality = 85
    camera = bpy.data.objects.new("Review camera", bpy.data.cameras.new("Review camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.sensor_fit = "VERTICAL"
    camera.data.angle_y = radians(28)
    camera.data.clip_start = 0.003
    for name, place, energy, colour in (("Sun", (2.6, -3.7, 6), 3.0, (1, 0.93, 0.83)),
                                        ("Rim", (-4, 2, 2), 2.0, (1, 0.9, 0.75))):
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
        scene.collection.objects.link(light)
        light.data.energy, light.data.color = energy, colour
        light.rotation_euler = Vector(place).to_track_quat("Z", "Y").to_euler()
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"]
    sky.inputs[0].default_value, sky.inputs[1].default_value = (0.5, 0.56, 0.6, 1), 0.6
    return camera


def plain():
    """A grey surface without textures. Shading that textures hide shows on it."""
    material = bpy.data.materials.new("Plain")
    material.use_nodes = True
    shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (0.6, 0.6, 0.6, 1)
    shader.inputs["Roughness"].default_value = 0.6
    return material


def shoot(scene, rig, camera, view, file, size=SIZE):
    target, direction, distance = VIEWS[view]
    if target is None:
        target = rig.matrix_world @ rig.pose.bones[REFERENCE["roles"]["jaw"]].head + MOUTH
    camera.location = target + direction.normalized() * distance
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.filepath = str(file)
    bpy.ops.render.render(write_still=True)


def shots(gaps):
    """Start, most closed and widest jaw of each clip the site plays, and the widest bite."""
    chosen = []
    for clip in REFERENCE["viewer_clips"]:
        moments = {0: "start", int(np.argmin(gaps[clip])): "closest", int(np.argmax(gaps[clip])): "widest"}
        chosen += [(clip, moment, label, tuple(VIEWS)) for moment, label in moments.items()]
    return [*chosen, ("04_Attack", int(np.argmax(gaps["04_Attack"])), "widest", ("site-head", "mouth-side"))]


def render(path, who, plan, poster=None):
    scene, rig, parts = reopen(path)
    camera = stage(scene)
    keys = parts["face"].data.shape_keys
    folder = FOLDER / "stills"
    folder.mkdir(exist_ok=True)
    written = []
    for clip, moment, label, views in plan:
        play(rig, bpy.data.actions[clip])
        if keys:
            play(keys, bpy.data.actions[clip])
        scene.frame_set(moment)
        for view in views:
            file = folder / f"{clip}-{label}-{view}-{who}.webp"
            shoot(scene, rig, camera, view, file)
            written.append(file.name)
        if (clip, moment) == (REFERENCE["viewer_clips"][0], 0):
            if poster:
                shoot(scene, rig, camera, "site-head", poster, (512, 219))
            file = folder / f"{clip}-{label}-plain-{who}.webp"
            bpy.context.view_layer.material_override = plain()
            shoot(scene, rig, camera, "site-head", file)
            bpy.context.view_layer.material_override = None
            written.append(file.name)
    return written


def check():
    require(MODEL.is_file(), "Missing candidate. Run the export first.")
    data, reference_data = MODEL.read_bytes(), (SPECIES / REFERENCE["model"]).read_bytes()
    source = read_source()
    report = {"candidate": VERSION, "blender": bpy.app.version_string,
              "document": document_checks(data, source, reference_data)}
    model = read_model(MODEL)
    reference = read_model(SPECIES / REFERENCE["model"])
    require(model["bones"] == source["bones"], "Reopened rig changed")
    require(model["keys"] == source["names"] and model["colours"], "Lip shapes or tone did not reopen")
    report["against_study"] = compare(source, model, source["mouth"])
    weights = {}
    for clip in REFERENCE["viewer_clips"]:
        mine, theirs = np.array(model["samples"][clip][1]), np.array(source["samples"][clip][1])
        weights[clip] = {"largest_difference": float(np.abs(mine - theirs).max()),
                         "study_range": {n: [float(theirs[:, i].min()), float(theirs[:, i].max())]
                                         for i, n in enumerate(source["names"])}}
    report["lip_weights"] = weights
    options = pairs(source["rest"]["face"], model["rest"]["face"], 1e-5)
    in_mouth = {i for i, found in enumerate(options) if any(j in source["mouth"] for j in found)}
    report["against_reference"] = against_reference(model, reference, in_mouth)
    report["study"] = {
        "jaw_gap_degrees": {c: [min(g), max(g)] for c, g in source["gap_degrees"].items()},
        "moments_with_lips_crossing": {c: len(f) for c, f in source["lip_crossings"].items()},
        "crossing_pairs_at_most": {c: max(f.values(), default=0) for c, f in source["lip_crossings"].items()},
        "moments_sampled": {c: len(g) for c, g in source["gap_degrees"].items()},
        "mouth_vertices": len(source["mouth"]),
    }
    report["placement"] = {
        "axes": "X right, Y up, Z forward, as stored in the file",
        "candidate": {k: model[k] for k in ("box_min", "box_max", "head")},
        "reference": {k: reference[k] for k in ("box_min", "box_max", "head")},
    }
    for name in ("face", *PARTS):
        for clip in REFERENCE["viewer_clips"]:
            entry = report["against_study"][name][clip]
            worst = max(e.get("max", 0) for e in entry.values() if isinstance(e, dict)) if "mouth" in entry else entry["max"]
            require(worst < LIMIT, f"{name} strays {worst:.2g} from the study in {clip}")
        require(not report["against_study"][name]["unmatched"], f"Unmatched vertices in {name}")
    for name, entry in report["against_reference"].items():
        for clip in REFERENCE["viewer_clips"]:
            require(entry[clip]["max"] < LIMIT, f"{name} strays from the reference in {clip}")
    require(not report["against_reference"]["face"]["outside_mouth_without_reference_vertex"],
            "Geometry outside the mouth changed")
    plan = shots(source["gap_degrees"])
    report["stills"] = {"renderer": "Cycles, 32 samples, AgX", "moments": [list(s[:3]) for s in plan],
                        "files": render(SPECIES / REFERENCE["model"], "reference", plan)
                        + render(MODEL, "candidate", plan, POSTER)}
    write_bundle(data, report)


def write_bundle(data, report):
    """Lay the candidate out like the reference bundle. Written only after every check has passed."""
    document = report["document"]
    files = {
        MODEL.name: data, POSTER.name: POSTER.read_bytes(),
        "CREDITS.txt": candidate.credits(META, CHANGES).encode(),
        "evidence.json": (SPECIES / "evidence.json").read_bytes(),
        "export.json": (WORK / "export.json").read_bytes(),
        "check.json": (json.dumps(report, indent=2) + "\n").encode(),
    }
    extra = {"clips_seconds": {n: round(c["seconds"], 4) for n, c in document["clips"].items()},
             "triangles": document["triangles"], "joints": document["joints"],
             "morph_targets": next(iter(document["morph_targets"].values()))["names"]}
    files["bundle.json"] = (json.dumps(candidate.bundle(META, VERSION, files, MODEL.name, POSTER.name, extra),
                                       indent=2) + "\n").encode()
    for name, content in files.items():
        (FOLDER / name).write_bytes(content)
    print(f"{FOLDER.relative_to(ROOT)}: {len(data):,} bytes, checks passed")


if __name__ == "__main__":
    mode = sys.argv[sys.argv.index("--") + 1]
    require(mode in ("export", "check"), "Expected export or check")
    (export if mode == "export" else check)()
