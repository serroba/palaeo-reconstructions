"""Export the refitted adult to the web format and ask whether a viewer would draw the same animal.

Every refit page ends by saying its animal has not been exported. This
opens the study the eighth refit saved, takes its last animal alone and
writes it as one glTF file, the way the reference model was written:
the same axes and length, the same joint and clip names, the same
texture sizes, the artist's credit and what was changed.

Then it asks the file what it draws. `tools/gltf_play.py` plays the file
by the rules of the glTF 2.0 specification, with NumPy and nothing of
Blender's, at every key of the four clips and between the keys, and each
point is compared with where the study's own animal has it. The file is
also opened again with Blender's importer and compared the same way, its
skin's crossings are counted in every frame the eighth refit counted,
and its normals are compared with the artist's and with its own surface.

A study's skin is shaped by shape keys held at fixed values. A viewer
would carry each as a morph target and the file would grow by megabytes
to say what never changes, so the mix is written into the skin once. The
study keeps the keys.

Which refit is written is a job, described in `refit_export_job.py`. The
eighth refit's is the default and gives what it gave before. `--of`
names another, whose file, numbers and pictures go under names of their
own.

The first two jobs write thirty keys a second, as the reference has, and
their files leave the study between two keys. A job that gives a
tolerance is keyed where its motion needs a key: the file with every key
on a frame is thinned by `gltf_keys.py`, the farthest key first, and
that file is the model. It is compared at each 120th of a second and
between those as well, and the thirty-key file of the same animal is
measured beside it and not kept.

Blender must be started with one thread, as the recipe starts it. With
as many as the machine has, no two runs wrote the same bytes: a few of a
part's tangent vectors came out a ten-thousandth apart in one of their
numbers, which is the last decimal the exporter writes a tangent to, and
nothing else differed. With one thread every run wrote the same file.

`--verify` exports again, compares every number measured from the file
with the saved ones, and leaves the model that was kept as it is. It
sets its own file beside that one with `gltf_apart.py`, which names what
each differing byte is for, and fails if any differs. The file's hash is
saved and not compared, since another machine need not write the same
bytes, and the run says whether the model kept is the one the hash
names.

`--again N` asks how far that holds. It writes the model N times more on
one thread and N times on all the machine has, each time in a Blender of
its own that opens the study afresh, and sets every file beside this
run's. What it finds is saved beside the numbers as `again.json`. With
`--verify` the sample is taken again and nothing is saved: the files of
one thread must be one file, and those of all threads may part from it
only in tangents and only by that last decimal.

Run: just refit-export [--of refit-v10 | --of refit-v12] [--film]. Nothing is published
and the study is not saved. The model is written under build/, the numbers and pictures
beside the review page.
"""

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import candidate
import catalogue
import export_candidate as face
import gltf_apart
import gltf_keys as keying
import gltf_play as player
import refit_export_job as jobs
import rex_body as second
import rex_motion as moving
import rex_refit as base
import rex_wrap as third
from blender_rex import META, OUT, REFERENCE, SPECIES

VERSION = "refit-export-v1"
REVIEW = SPECIES / "reviews" / VERSION
BUILD = OUT / VERSION
STUDY = OUT / "refit-v8" / "adult-knees.blend"
SAVED = SPECIES / "reviews" / "refit-v8" / "refit.json"
NAME = Path(REFERENCE["model"]).name
# The eighth refit's animal, by the collection that study put it in and the name it measured it under.
GROUP, KEY = "Knees turned out beside the body", "knees"
RIG, SKIN, TONGUE = "TRex_Rig", "Tirannosaurus_Rex_v3", "TRex_Tongue"
RIGID = ("Eye.L", "Eye.R", "Cornea.L", "Cornea.R")
PARTS = (SKIN, TONGUE, *RIGID)
FPS = face.FPS
# Part of the way from one key to the next. Half-way, a straight blend of two rotations and an arc agree, so half-way would show nothing.
BETWEEN = 0.25
# Part of the way from one key of the finer file to its next, at a moment that is a key at no rate tried. `export_keys.py` asks for these.
OFF = 0.3
# The frames of each clip in which the refit measured its animal, filled from its saved numbers. Its scene plays twenty-four a second.
FRAMES = {}
KINDS = ("keys", "between", "frames")
# What a file keyed where its motion needs a key is compared at as well: each key of the file it was thinned from, and part of the way from each to the next.
FINER = (*KINDS, "fine", "off")
# Frames a second at which every key of the study is on a frame: the artist's thirty and the refits' twenty-four both divide it. Written once to see what the reference's thirty cost.
FINE = 120
# Two points of the same skin at rest are one where they are this near, in the file's units.
NEAR = 2e-5
# Moments at which two points that rest in one place are told apart: a clip and a time in seconds.
PROBES = (("04_Attack", 1.5), ("04_Attack", 2.5), ("03_Run", 0.4), ("02_Walk", 1.0))
CHANGES = (
    "Reshaped by Palaeo Reconstructions to stand nearer the convex hulls of a published skeleton: skin drawn"
    " towards the bones, limb bones scaled and reseated, folds parted, weights shared across folds, knees turned"
    " out in the run and the attack. A measured study, not a corrected Tyrannosaurus."
    " Textures resized and converted to WebP. Added tangent vectors."
)
CREDIT = "Model by AnimalAnimator.com, CC BY 4.0, reshaped here towards a published skeleton · a measured study, not a corrected Tyrannosaurus · not reviewed by a specialist"
TITLES = ("The reference file · the artist's animal, as the site has it", "The refitted animal · the file exported here")
# What the film shows: its caption, the clip, how many loops, how far round and how far down the animal is looked at.
SCENES = (
    ("Idle · both files played from the side", "01_Idle", 1, 0.0, 0.0),
    ("Walk · the same joint angles in both files", "02_Walk", 2, 0.0, 0.0),
    ("Run · from ahead and to one side", "03_Run", 4, -0.9, 0.2),
    ("Attack · from ahead and to one side", "04_Attack", 1, -0.9, 0.2),
)
MOVIE = "tyrannosaurus-refit-exported.mp4"
EIGHTH = jobs.Job(
    version=VERSION, review=REVIEW, build=BUILD, study=STUDY, numbers=SAVED, group=GROUP, key=KEY,
    of="the eighth refit", built_by="just rex-knees", changes=CHANGES, movie=MOVIE,
)  # fmt: skip
# The tenth refit's animal: the ninth's belly brought down over its bones, and the knees found again for it.
TENTH = jobs.Job(
    version="refit-export-v2", review=SPECIES / "reviews" / "refit-export-v2", build=OUT / "refit-export-v2",
    study=OUT / "refit-v10" / "adult-knees-again.blend", numbers=SPECIES / "reviews" / "refit-v10" / "refit.json",
    group="Knees turned again for the deeper belly", key="again", of="the tenth refit", built_by="just rex-knees-again",
    changes=(
        "Reshaped by Palaeo Reconstructions to stand nearer the convex hulls of a published skeleton: skin drawn"
        " towards the bones, limb bones scaled and reseated, folds parted, weights shared across folds, belly brought"
        " down over the bones of the trunk, right knee turned out in the run and the attack."
        f" {jobs.SAYS} Textures resized and converted to WebP. Added tangent vectors."
    ),
    movie="tyrannosaurus-refit-v10-exported.mp4",
)  # fmt: skip
# The twelfth refit's animal: the eleventh's flanks brought out over the bones of its trunk, and the knees found a third time for them.
# Its keys are where its motion needs them, as the study of the tenth's keys found a file should be keyed.
TWELFTH = jobs.Job(
    version="refit-export-v3", review=SPECIES / "reviews" / "refit-export-v3", build=OUT / "refit-export-v3",
    study=OUT / "refit-v12" / "adult-knees-flank.blend", numbers=SPECIES / "reviews" / "refit-v12" / "refit.json",
    group="Knees turned a third time for the wider flank", key="third", of="the twelfth refit", built_by="just rex-knees-flank",
    changes=(
        "Reshaped by Palaeo Reconstructions to stand nearer the convex hulls of a published skeleton: skin drawn"
        " towards the bones, limb bones scaled and reseated, folds parted, weights shared across folds, belly brought"
        " down and flanks brought out over the bones of the trunk, right knee turned out in the run and the attack."
        f" {jobs.SAYS} Keyed where the motion needs a key, not so many times a second."
        " Textures resized and converted to WebP. Added tangent vectors."
    ),
    movie="tyrannosaurus-refit-v12-exported.mp4", tolerance_mm=0.01,
)  # fmt: skip
# The refits whose animals can be written, by the name `--of` takes.
JOBS = {"refit-v8": EIGHTH, "refit-v10": TENTH, "refit-v12": TWELFTH}
# What a second run's file may differ in from the one that was kept, by what the bytes are for: nothing. With
# one thread every run tried wrote the same bytes. With more, a tangent's last decimal went either way.
AGAIN: dict[str, float] = {}
THREADS = 1
# How far a run on more threads has been seen to part from the model: in tangents, by the last of the four decimals the exporter writes.
LOOSE = {"TANGENT": 1.5e-4}
# Where a run that only compares writes its own file, so that the one kept stays as it is.
SECOND = "again.glb"
# Where a job that thins its keys writes the same animal with thirty keys a second, to measure beside the model.
THIRTY = "thirty.glb"


def fail(message):
    raise SystemExit(f"refit export: {message}")


def need(condition, message):
    if not condition:
        fail(message)


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--of", choices=sorted(JOBS), default="refit-v8", help="the refit whose animal is written")
    parser.add_argument("--out", type=Path, help="numbers and pictures, beside that export's review page unless given")
    parser.add_argument("--build", type=Path, help="the model and the film, under that export's own name in build/ unless given")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing beside the page")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="one film frame in this many")
    parser.add_argument("--again", type=int, default=0, metavar="N", help="write the model N times more on one thread and N times on all, each in a Blender of its own, and say where the files part")
    parser.add_argument("--only", type=Path, help="write the model to this path and stop, on whatever threads Blender was given: what --again asks of each run")
    parser.add_argument("--self-test", action="store_true", help="a made-up rig, no study")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def plain(name):
    """A name without the number Blender adds to a second thing of the same name."""
    return re.sub(r"\.\d{3}$", "", name)


def to_blender(points):
    """Points of a file, where Y is up, in Blender's axes, where Z is."""
    return np.stack([points[..., 0], -points[..., 2], points[..., 1]], axis=-1)


def stored(thing):
    """The points of a mesh as it holds them, before a rig moves them."""
    points = np.empty(len(thing.data.vertices) * 3)
    thing.data.vertices.foreach_get("co", points)
    return points.reshape(-1, 3)


# --- the study's animal -------------------------------------------------------


def animal(named_for):
    """The animal a study keeps in one collection: its rig and the six meshes a viewer draws, by their plain names."""
    group = bpy.data.collections.get(named_for)
    need(group is not None, f"the study has no collection named {named_for}")
    rigs = [thing for thing in group.all_objects if thing.type == "ARMATURE"]
    need(len(rigs) == 1, "the study's last animal has not one rig")
    found = {RIG: rigs[0]}
    for thing in [*rigs[0].children_recursive, *group.all_objects]:
        if thing.type == "MESH" and plain(thing.name) in PARTS:
            found.setdefault(plain(thing.name), thing)
    need(set(found) == {RIG, *PARTS}, f"the study's last animal lacks {sorted({RIG, *PARTS} - set(found))}")
    return found


def alone(found):
    """Take everything else out of the opened study, so only this animal is worked out at each moment. Nothing is saved."""
    keep = {thing.name for thing in found.values()}
    above = found[RIG].parent
    while above is not None:
        keep.add(above.name)
        above = above.parent
    for thing in list(bpy.data.objects):
        if thing.name not in keep:
            bpy.data.objects.remove(thing)


def moments(clip, kind):
    """The moments of a clip that are compared, in seconds: its keys, part of the way from each to the next, or the frames the study measured.

    Two finer kinds are compared only where they are asked for: `fine`
    is every key of the file with every key on a frame, and `off` is
    part of the way from each of those to the next.
    """
    many = round(REFERENCE["clips_seconds"][clip] * FPS)
    if kind == "frames":
        return [frame / base.FPS for frame in FRAMES[clip]]
    if kind in ("fine", "off"):
        finer = round(REFERENCE["clips_seconds"][clip] * FINE)
        return [key / FINE for key in range(finer + 1)] if kind == "fine" else [(key + OFF) / FINE for key in range(finer)]
    return [key / FPS for key in range(many + 1)] if kind == "keys" else [(key + BETWEEN) / FPS for key in range(many)]


def seen(rig, things):
    """Every point of an animal as it is drawn now, in its rig's own space and Blender's axes."""
    back = np.linalg.inv(np.array(rig.matrix_world))
    return np.concatenate([base.drawn(thing) @ back[:3, :3].T + back[:3, 3] for thing in things]).astype(np.float32)


def sampled(scene, rig, things, clips, kinds=KINDS):
    """Where the animal has each point at every compared moment of every clip, before anything is changed for the export."""
    rate = scene.render.fps / scene.render.fps_base
    truth = {}
    for clip, action in clips.items():
        base.play(rig, action)
        truth[clip] = {}
        for kind in kinds:
            times = moments(clip, kind)
            held = np.empty((len(times), sum(len(thing.data.vertices) for thing in things), 3), dtype=np.float32)
            for at, seconds in enumerate(times):
                base.moment(scene, round(seconds * rate, 9))
                bpy.context.view_layer.update()
                held[at] = seen(rig, things)
            truth[clip][kind] = held
    return truth


# --- writing the file -----------------------------------------------------------


def faced(thing):
    """Each corner of a mesh as its shape keys leave it and before its rig moves it: where it is on the texture as a file writes that, and its normal in a file's axes."""
    shown = [modifier.show_viewport for modifier in thing.modifiers]
    for modifier in thing.modifiers:
        modifier.show_viewport = False
    bpy.context.view_layer.update()
    mesh = thing.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    ways, uv = np.empty(len(mesh.loops) * 3), np.empty(len(mesh.loops) * 2)
    mesh.corner_normals.foreach_get("vector", ways)
    mesh.uv_layers.active.data.foreach_get("uv", uv)
    for modifier, was in zip(thing.modifiers, shown, strict=True):
        modifier.show_viewport = was
    bpy.context.view_layer.update()
    ways, uv = ways.reshape(-1, 3), uv.reshape(-1, 2)
    return np.stack([uv[:, 0], 1 - uv[:, 1]], axis=1), np.stack([ways[:, 0], ways[:, 2], -ways[:, 1]], axis=1)


def baked(thing):
    """Write a mesh's shape keys into it as they are mixed now, and drop the keys."""
    if thing.data.shape_keys is None:
        return []
    names = [f"{key.name} at {key.value:.3g}" for key in thing.data.shape_keys.key_blocks[1:]]
    points = third.keyed(thing.shape_key_add(name="As mixed", from_mix=True))
    thing.shape_key_clear()
    thing.data.vertices.foreach_set("co", points.ravel())
    thing.data.update()
    return names


def retimed(scene, rate):
    """Play the clips at so many frames a second, the reference's thirty at first, each key at the moment it had.

    The study plays thirty keys a second in a scene of twenty-four frames,
    as the artist's file does, so most keys fall between its frames. The
    eighth refit keyed its turned legs on that scene's own frames, and
    those keys fall between the frames of the faster scene instead. They
    are left where they are: the exporter writes what the clip is at each
    thirtieth of a second, not the keys. Returns how far the keys moved on
    to a whole frame were from one, and how many keys of each clip are not
    on one.
    """
    need(scene.render.fps_base == 1, "the study's frame rate is not a whole number")
    ratio = rate / scene.render.fps
    scene.render.fps = rate
    worst, between = 0.0, {}
    for action in bpy.data.actions:
        off = 0
        for layer in action.layers:
            for strip in layer.strips:
                for slot in action.slots:
                    bag = strip.channelbag(slot)
                    for curve in bag.fcurves if bag else ():
                        for key in curve.keyframe_points:
                            old = key.co[0]
                            new = old * ratio
                            if abs(new - round(new)) <= 1e-3:
                                worst, new = max(worst, abs(new - round(new))), float(round(new))
                            else:
                                off += 1
                            key.handle_left[0] = new + (key.handle_left[0] - old) * ratio
                            key.handle_right[0] = new + (key.handle_right[0] - old) * ratio
                            key.co[0] = new
                        curve.update()
        start, end = action.frame_range
        need(abs((end - start) / rate - REFERENCE["clips_seconds"][action.name]) < 0.001, f"the length of {action.name} changed")
        between[action.name] = off
    return worst, between


def named(block, name, pool):
    """Give a thing a name, taking it from whatever else in the file holds it."""
    other = pool.get(name)
    if other is not None and other != block:
        other.name = f"{name} · not exported"
    block.name = name


def written(path):
    """One GLB of everything in the file, with the settings the reference and the first export were written with, less morph targets."""
    result = bpy.ops.export_scene.gltf(
        filepath=str(path), export_format="GLB", export_copyright=META["provenance"]["credit"],
        export_image_format="WEBP", export_image_quality=face.QUALITY,
        export_tangents=True, export_yup=True, export_apply=False,
        export_animations=True, export_animation_mode="ACTIONS", export_frame_range=False,
        export_force_sampling=True, export_optimize_animation_size=True,
        export_optimize_animation_keep_anim_armature=True, export_anim_single_armature=True,
        export_reset_pose_bones=True, export_rest_position_armature=True,
        export_skins=True, export_influence_nb=4, export_all_influences=False,
        export_morph=False, export_vertex_color="MATERIAL", export_all_vertex_colors=False,
        export_extras=False, export_cameras=False, export_lights=False,
    )  # fmt: skip
    need(result == {"FINISHED"}, "the exporter did not finish")
    return candidate.split_glb(Path(path).read_bytes())


def tidied(doc, binary, job):
    """A written file tidied as the model is: its skinned meshes at the top of the scene, no white colours, no unused bytes, and stamped."""
    candidate.lift_skinned_meshes(doc)
    candidate.drop_white_colours(doc, binary)
    binary = candidate.compact(doc, binary)
    candidate.stamp(doc, META["provenance"], job.changes, job.version)
    return doc, binary


def exported(scene, found, clips, build, job, keep):
    """Change the opened study into what the reference is, write it to `keep`, and say what was done. The study on disk is untouched."""
    rig, stand = found[RIG], found[RIG].parent
    back = rig.matrix_world.inverted()
    for thing in found.values():
        if thing.parent is None or thing.parent.name not in {other.name for other in found.values()}:
            own = back @ thing.matrix_world
            thing.parent = None
            thing.matrix_world = Matrix.Identity(4) if thing == rig else own
    while stand is not None:
        stand, gone = stand.parent, stand
        bpy.data.objects.remove(gone)
    bpy.context.view_layer.update()
    for name in (SKIN, TONGUE):
        need(np.abs(np.array(found[name].matrix_world) - np.eye(4)).max() < 1e-6, f"{name} does not stand where its rig does")
    mixed = {name: baked(found[name]) for name in PARTS}
    for name, thing in found.items():
        named(thing, name, bpy.data.objects)
        named(thing.data, name, bpy.data.armatures if thing.type == "ARMATURE" else bpy.data.meshes)
    for action in list(bpy.data.actions):
        if all(action != kept for kept in clips.values()):
            bpy.data.actions.remove(action)
    for clip, action in clips.items():
        action.name = clip
    for track in list(rig.animation_data.nla_tracks):
        rig.animation_data.nla_tracks.remove(track)
    rounding, between = retimed(scene, FPS)
    base.play(rig, clips[base.CLIPS[0]])
    scene.frame_set(0)
    reference, binary = candidate.split_glb((SPECIES / REFERENCE["model"]).read_bytes())
    sizes = face.size_textures(candidate.texture_slots(reference, binary))
    rest = {name: stored(found[name]) for name in PARTS}
    work = build / "work"
    work.mkdir(parents=True, exist_ok=True)
    doc, binary = written(work / "raw.glb")
    lifted = candidate.lift_skinned_meshes(doc)
    white = candidate.drop_white_colours(doc, binary)
    binary = candidate.compact(doc, binary)
    candidate.stamp(doc, META["provenance"], job.changes, job.version)
    data = candidate.join_glb(doc, binary)
    keep.write_bytes(data)
    record = {
        "blender": bpy.app.version_string, "threads": jobs.threads(sys.argv), "exporter": doc["asset"]["generator"], "webp_quality": face.QUALITY,
        "frames_per_second": FPS, "largest_key_rounding_frames": rounding, "keys_between_the_thirtieths_of_a_second": between,
        "shape_keys_written_into_the_skin": mixed[SKIN], "moved_to_scene_root": lifted,
        "white_vertex_colours_removed_from": white, "bytes_as_exported": (work / "raw.glb").stat().st_size,
        "texture_sizes": {name: list(size) for name, size in sorted(sizes.items())},
    }  # fmt: skip
    # The same animal with every key of both kinds on a frame. It is measured and not kept as the model.
    _, left = retimed(scene, FINE)
    need(not any(left.values()), "a key of the study is on no frame even at the finer rate")
    return data, record, rest, tidied(*written(work / "raw-fine.glb"), job)


def keyed(fine, job, scale):
    """The file with every key on a frame, less the keys a viewer's blend gives back: the file, and what was left out.

    A key is left out if the blend of the keys kept on either side of it
    puts a point one metre from the joint within the job's tolerance of
    where the key had it. No key that is kept is changed.
    """
    doc, grown, told = keying.thinned(fine[0], fine[1], keying.tolerances(job.tolerance_mm / 1000, scale), "farthest")
    binary = candidate.compact(doc, grown)
    broken = keying.faults(doc, binary)
    need(not broken, "the thinned file's keys break the specification's rules: " + "; ".join(broken[:3]))
    left = told["farthest_key_left_out"]
    said = {
        "from_keys_a_second": FINE, "procedure": "Ramer, and Douglas and Peucker: the farthest key first", "tolerance_mm_at_one_metre": job.tolerance_mm,
        "keys_before": told["keys"], "keys_kept": told["kept"], "values_thinned": told["values_thinned"], "values_left_as_they_are": told["values_left_as_they_are"],
        "sets_of_moments": told["sets_of_moments"], "keys_by_clip": told["clips"],
        "farthest_key_left_out": {"rotation_mm_at_one_metre": left["rotation"] * 1000, "translation_mm": left["translation"] * scale * 1000, "scale_mm_in_a_metre": left["scale"] * 1000},
    }  # fmt: skip
    return candidate.join_glb(doc, binary), said


# --- asking the file what it draws ------------------------------------------------


def matched(mine, theirs, probes_mine, probes_theirs):
    """For each of my points, which of theirs it is: the one that rests in the same place and stays with it as both move."""
    tree = KDTree(len(theirs))
    for at, point in enumerate(theirs):
        tree.insert(point, at)
    tree.balance()
    order = np.full(len(mine), -1, dtype=np.int64)
    for at, point in enumerate(mine):
        near = [index for _, index, _ in tree.find_range(point, NEAR)]
        if len(near) > 1:
            off = np.abs(probes_theirs[:, near] - probes_mine[:, at][:, None]).max(axis=(0, 2))
            order[at] = near[int(off.argmin())]
        elif near:
            order[at] = near[0]
    return order


def carried(order, rest, probes):
    """For each point of the study, a point of the file that draws it, and how many are drawn by a twin's.

    Where two of the study's points rest in one place and move as one, the
    file's points there may all have been matched to the first of them.
    The other is then drawn by its twin's point, once the study itself
    shows the two together at every probe.
    """
    first = np.full(len(rest), -1, dtype=np.int64)
    first[order] = np.arange(len(order))
    drawn = np.flatnonzero(first >= 0)
    tree = KDTree(len(drawn))
    for at, index in enumerate(drawn):
        tree.insert(rest[index], at)
    tree.balance()
    twins = 0
    for index in np.flatnonzero(first < 0):
        near = [int(drawn[at]) for _, at, _ in tree.find_range(rest[index], NEAR)]
        near = [twin for twin in near if float(np.abs(probes[:, twin] - probes[:, index]).max()) < NEAR]
        if near:
            first[index], twins = first[near[0]], twins + 1
    return first, twins


def laid_out(model):
    """Each drawn part of a file: its node and what its mesh is made of."""
    nodes = model.meshes()
    need(set(PARTS) <= set(nodes), f"the file lacks {sorted(set(PARTS) - set(nodes))}")
    return {name: (nodes[name], model.parts(nodes[name])) for name in PARTS}


def played(model, glb, name, clip, seconds, where=None):
    """One part of a file as the specification's rules draw it at a moment, in Blender's axes."""
    node, parts = glb[name]
    where = model.placed(clip, seconds) if where is None else where
    return to_blender(np.concatenate(model.drawn(node, where, parts)))


def strayed(model, glb, order, truth, cut, scale, kinds=KINDS):
    """How far each point the file draws is from where the study has it, at every compared moment."""
    report = {}
    for clip in base.CLIPS:
        report[clip] = {}
        for kind in kinds:
            times = moments(clip, kind)
            worst = dict.fromkeys(PARTS, 0.0)
            most, total, count, when = 0.0, 0.0, 0, 0.0
            for at, seconds in enumerate(times):
                where = model.placed(clip, seconds)
                for name in PARTS:
                    off = np.linalg.norm(played(model, glb, name, clip, seconds, where) - truth[clip][kind][at][cut[name]][order[name]], axis=1)
                    worst[name] = max(worst[name], float(off.max()))
                    if name == SKIN:
                        total, count = total + float(off.sum()), count + len(off)
                        if off.max() > most:
                            most, when = float(off.max()), seconds
            report[clip][kind] = {
                "moments": len(times), "skin_farthest_units": most, "skin_farthest_mm": most * scale * 1000,
                "skin_farthest_at_seconds": when, "skin_mean_units": total / count, "skin_mean_mm": total / count * scale * 1000,
                "farthest_units_by_part": worst,
            }  # fmt: skip
    return report


def crossings(model, glb, first, truth, cut, saved, key, basis, faces, scale):
    """The skin's crossing triangles in every frame the refit counted them, by that refit's own count.

    The file's skin is counted beside the study's own, both standing at
    the rig's origin, and both beside what the refit saved under the name
    it measured this animal by, which it counted with the animal on its
    stand some way off.
    """
    place, count, corners, index = moving.joined(basis, faces)
    need(bool((first[np.unique(faces)] >= 0).all()), "a point of the study's skin that a triangle uses is not in the file")
    report = {}
    for clip in base.CLIPS:
        kept = [int(pairs) for pairs in saved["by_frame"][clip][key]["pairs"]]
        mine, theirs, same, only_mine, only_theirs = [], [], 0, 0, 0
        for at, frame in enumerate(FRAMES[clip]):
            found = moving.crossing(played(model, glb, SKIN, clip, frame / base.FPS)[first] * scale, place, count, corners, index)
            there = moving.crossing(truth[clip]["frames"][at][cut[SKIN]].astype(np.float64) * scale, place, count, corners, index)
            mine.append(len(found))
            theirs.append(len(there))
            here, their = {tuple(pair) for pair in found.tolist()}, {tuple(pair) for pair in there.tolist()}
            same, only_mine, only_theirs = same + (here == their), only_mine + len(here - their), only_theirs + len(their - here)
        apart = [abs(a - b) for a, b in zip(mine, theirs, strict=True)]
        report[clip] = {
            "frames": len(mine), "pairs": sum(mine), "pairs_of_the_study_in_the_same_place": sum(theirs), "pairs_the_study_saved": sum(kept),
            "frames_with_the_same_pairs": same, "frames_with_the_same_count": sum(gap == 0 for gap in apart), "largest_difference_in_a_frame": max(apart),
            "frames_with_the_count_the_study_saved": sum(a == b for a, b in zip(theirs, kept, strict=True)),
            "pairs_only_in_the_file": only_mine, "pairs_only_in_the_study": only_theirs,
        }  # fmt: skip
    report["all"] = {key: sum(report[clip][key] for clip in base.CLIPS) for key in ("frames", "pairs", "pairs_of_the_study_in_the_same_place", "pairs_the_study_saved", "frames_with_the_same_pairs", "frames_with_the_same_count", "frames_with_the_count_the_study_saved", "pairs_only_in_the_file", "pairs_only_in_the_study")}
    return report


def shaded(doc, binary, name):
    """A file's skin for comparing normals: its points, normals, texture places and triangles, all primitives as one."""
    model = player.Model(doc, binary)
    parts = model.parts(model.meshes()[name])
    starts = np.cumsum([0, *[len(part["points"]) for part in parts]])
    return {
        "points": np.concatenate([part["points"] for part in parts]), "normals": np.concatenate([part["NORMAL"] for part in parts]),
        "uv": np.concatenate([part["TEXCOORD_0"] for part in parts]),
        "corners": np.concatenate([part["corners"].astype(np.int64) + start for part, start in zip(parts, starts, strict=False)]),
    }  # fmt: skip


def off_the_surface(skin):
    """How far each stored normal leans from the way its own surface faces, in degrees."""
    place = player.welded(skin["points"])
    return player.leaning(skin["normals"], player.smooth(skin["points"], skin["corners"], place)[place])


def summary(angles):
    held = np.sort(np.asarray(angles, dtype=np.float64))
    return {
        "count": len(held), "mean": float(held.mean()), "half_under": float(held[len(held) // 2]),
        "p99": float(held[min(len(held) - 1, int(np.ceil(0.99 * len(held))) - 1)]), "max": float(held[-1]),
        "share_over_1_degree": float((held > 1).mean()), "share_over_5_degrees": float((held > 5).mean()),
        "share_over_20_degrees": float((held > 20).mean()),
    }  # fmt: skip


def normals(doc, binary, other, other_binary, corners):
    """Whether the skin is lit as the artist's is: each normal against the artist's at the same place on the texture, and against its own surface.

    The study's skin does not rest where the artist's does, so a point is
    known by where it is on the texture, which no refit changed.
    """
    mine, theirs = shaded(doc, binary, SKIN), shaded(other, other_binary, SKIN)
    held = {}
    for uv, normal in zip(np.round(theirs["uv"], 5).tolist(), theirs["normals"], strict=True):
        held.setdefault(tuple(uv), []).append(normal)
    turned, unmatched = [], 0
    for uv, normal in zip(np.round(mine["uv"], 5).tolist(), mine["normals"], strict=True):
        before = held.get(tuple(uv))
        if before is None:
            unmatched += 1
        else:
            turned.append(float(player.leaning(np.array(before), normal[None, :]).min()))
    need(turned, "no point of the file's skin is where a point of the reference's is on the texture")
    own, kept, lost = {}, [], 0
    for uv, normal in zip(np.round(corners[0], 4).tolist(), corners[1], strict=True):
        own.setdefault(tuple(uv), []).append(normal)
    for uv, normal in zip(np.round(mine["uv"], 4).tolist(), mine["normals"], strict=True):
        before = own.get(tuple(uv))
        if before is None:
            lost += 1
        else:
            kept.append(float(player.leaning(np.array(before), normal[None, :]).min()))
    still = {}
    for material in ("Eye_Baked", "Eye_Cornea_FBX"):
        angles = candidate.normal_change(doc, binary, other, other_binary, material)
        still[material] = {"points_in_the_reference's_place": len(angles), "most_degrees": max(angles, default=0.0)}
    return {
        "from_the_study's_own_degrees": summary(kept), "normals_with_none_of_the_study's": lost,
        "parts_no_refit_reshaped_against_the_reference": still,
        "turned_from_the_artists_degrees": summary(turned), "normals_with_no_artists_normal": unmatched,
        "places_on_the_texture": len({tuple(uv) for uv in np.round(mine["uv"], 5).tolist()}), "reference_places_on_the_texture": len(held),
        "off_its_own_surface_degrees": summary(off_the_surface(mine)),
        "reference_off_its_own_surface_degrees": summary(off_the_surface(theirs)),
    }  # fmt: skip


def bare(material):
    """A material as a file states it, without the numbers that only say where in the file its pictures are."""
    if isinstance(material, dict):
        return {key: bare(value) for key, value in material.items() if key != "index"}
    if isinstance(material, list):
        return [bare(value) for value in material]
    return round(material, 5) if isinstance(material, float) else material


def document(data, reference_data, changes):
    """What the file itself says, against the reference and the catalogue's own rules for it."""
    doc, binary = candidate.split_glb(data)
    other, other_binary = candidate.split_glb(reference_data)
    catalogue.verify(SPECIES)
    catalogue.check_model(doc, REFERENCE, META["provenance"])
    need(len(data) <= REFERENCE["budget_bytes"], "the file is over the site's ceiling")
    used, needed = set(doc.get("extensionsUsed", [])), set(doc.get("extensionsRequired", []))
    need(used <= face.LOADABLE and needed <= face.LOADABLE, f"the viewer cannot load {sorted(used | needed)}")
    names, parents = candidate.joints(doc)
    theirs, their_parents = candidate.joints(other)
    need(sorted(names) == sorted(theirs) and parents == their_parents, "the joints are not the reference's")
    clips, their_clips = candidate.clips(doc), candidate.clips(other)
    slots, their_slots = candidate.texture_slots(doc, binary), candidate.texture_slots(other, other_binary)
    for material, wanted in their_slots.items():
        for slot, image in wanted.items():
            need(slots[material][slot]["mime"] == "image/webp" and slots[material][slot]["size"] == image["size"], f"texture changed: {material} {slot}")
    need(not candidate.morph_targets(doc), "the file carries morph targets")
    stated = {entry["name"]: bare(entry) for entry in doc["materials"]}
    reference_stated = {entry["name"]: bare(entry) for entry in other["materials"]}
    roots = [doc["nodes"][at].get("name") for at in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    asset = doc["asset"]
    need(asset["extras"]["modified_by"] == candidate.PROJECT and asset["extras"]["changes"] == changes, "the file does not say what was changed")
    interpolations = sorted({sampler.get("interpolation", "LINEAR") for clip in doc["animations"] for sampler in clip["samplers"]})
    return {
        "bytes": len(data), "reference_bytes": len(reference_data), "budget_bytes": REFERENCE["budget_bytes"],
        "sha256": catalogue.digest(data), "asset": asset, "extensions_used": sorted(used), "extensions_required": sorted(needed),
        "scene_roots": roots, "reference_scene_roots": [other["nodes"][at].get("name") for at in other["scenes"][other.get("scene", 0)]["nodes"]],
        "joints": len(names), "triangles": candidate.triangles(doc), "reference_triangles": candidate.triangles(other),
        "points": {mesh["name"]: sum(doc["accessors"][part["attributes"]["POSITION"]]["count"] for part in mesh["primitives"]) for mesh in doc["meshes"]},
        "reference_points": {mesh["name"]: sum(other["accessors"][part["attributes"]["POSITION"]]["count"] for part in mesh["primitives"]) for mesh in other["meshes"]},
        "clips": clips, "reference_clips": their_clips, "keys_blended": interpolations,
        "materials_stated_as_the_reference_states_them": sorted(name for name in stated if stated[name] == reference_stated.get(name)),
        "materials_stated_differently": sorted(name for name in stated if stated[name] != reference_stated.get(name)),
        "textures": {m: {s: {"size": i["size"], "bytes": i["bytes"], "reference_bytes": their_slots[m][s]["bytes"]} for s, i in found.items()} for m, found in slots.items() if m in their_slots},
        "bytes_by_use": candidate.bytes_by_use(doc), "reference_bytes_by_use": candidate.bytes_by_use(other),
    }  # fmt: skip


def placed(model, glb, scale):
    """Where a file's animal is as it stands at the start of its idle, in the file's own axes: its box, its length and its head joint."""
    where = model.placed(base.CLIPS[0], 0.0)
    points = np.concatenate([np.concatenate(model.drawn(glb[name][0], where, glb[name][1])) for name in PARTS])
    low, high = points.min(axis=0), points.max(axis=0)
    return {
        "box_min": low.tolist(), "box_max": high.tolist(), "length_units": float(high[2] - low[2]), "length_m_at_the_study_scale": float(high[2] - low[2]) * scale,
        "lowest_point_units": float(low[1]), "head_joint": where[model.names.index(REFERENCE["roles"]["head"])][:3, 3].tolist(),
    }  # fmt: skip


# --- opening the file again in Blender ----------------------------------------------


def brought(path):
    """Import a GLB into the open file and return what came: its rig, its drawn parts by plain name, its clips by name."""
    before, clips_before = set(bpy.data.objects), set(bpy.data.actions)
    need(bpy.ops.import_scene.gltf(filepath=str(path)) == {"FINISHED"}, f"Blender could not import {path}")
    new = [thing for thing in bpy.data.objects if thing not in before]
    for thing in new:
        if any(group.name.startswith("glTF_not_exported") for group in thing.users_collection):
            thing.hide_render = True
    rig = next(thing for thing in new if thing.type == "ARMATURE")
    parts = {plain(thing.name): thing for thing in new if thing.type == "MESH" and plain(thing.name) in PARTS}
    need(set(parts) == set(PARTS), "the importer did not bring every part")
    clips = {}
    for action in bpy.data.actions:
        if action not in clips_before:
            clips[next(clip for clip in base.CLIPS if action.name.startswith(clip))] = action
    need(set(clips) == set(base.CLIPS), "the importer did not bring every clip")
    return rig, parts, clips


def reopened(scene, cast, model, glb, order, truth, cut, scale):
    """The file as Blender's importer plays it, against the study, at every key of every clip."""
    rig, parts, clips = cast
    for name in PARTS:
        need(len(parts[name].data.vertices) == len(order[name]), f"the importer changed how many points {name} has")
    probe = played(model, glb, SKIN, None, 0.0, model.placed())
    base.at_rest(rig)
    bpy.context.view_layer.update()
    need(float(np.abs(base.drawn(parts[SKIN]) - probe).max()) < 1e-5, "the importer does not keep the file's points in the file's order")
    report = {}
    for clip in base.CLIPS:
        base.play(rig, clips[clip])
        most, total, count = 0.0, 0.0, 0
        times = moments(clip, "keys")
        for at, seconds in enumerate(times):
            scene.frame_set(round(seconds * FPS))
            bpy.context.view_layer.update()
            for name in PARTS:
                off = np.linalg.norm(seen(rig, [parts[name]]) - truth[clip]["keys"][at][cut[name]][order[name]], axis=1)
                most = max(most, float(off.max()))
                if name == SKIN:
                    total, count = total + float(off.sum()), count + len(off)
        report[clip] = {"moments": len(times), "farthest_units": most, "farthest_mm": most * scale * 1000, "skin_mean_units": total / count}
    return report


# --- pictures -------------------------------------------------------------------


def shown(casts, row):
    """Draw one of the two animals and hide the other."""
    for at, (_, parts, _) in enumerate(casts):
        for thing in parts.values():
            thing.hide_render = at != row


def posed(scene, casts, clip, frame):
    for rig, _, clips in casts:
        base.play(rig, clips[clip])
    scene.frame_set(frame)
    bpy.context.view_layer.update()


def stills(scene, casts, out, work):
    """The reference above the exported animal from the site's own cameras, lit as the first export's pictures were."""
    camera = face.stage(scene)
    made = []
    for name, view, clip, seconds in (("site-whole", "site-whole", "01_Idle", 0.0), ("site-head", "site-head", "01_Idle", 0.0), ("site-attack", "site-whole", "04_Attack", 1.5), ("site-run", "site-whole", "03_Run", 0.4)):
        posed(scene, casts, clip, round(seconds * FPS))
        rows = []
        for row in range(len(casts)):
            shown(casts, row)
            rows.append(work / f"{name}-{row}.webp")
            face.shoot(scene, casts[row][0], camera, view, rows[-1])
        base.stacked(rows, out / f"{name}.webp")
        made.append(f"{name}.webp")
    # Shading that textures hide shows on a grey surface.
    grey, was = face.plain(), {}
    for _, parts, _ in casts:
        for thing in parts.values():
            was[thing.name] = [slot.material for slot in thing.material_slots]
            for slot in thing.material_slots:
                slot.material = grey
    posed(scene, casts, "01_Idle", 0)
    rows = []
    for row in range(len(casts)):
        shown(casts, row)
        rows.append(work / f"plain-whole-{row}.webp")
        face.shoot(scene, casts[row][0], camera, "site-whole", rows[-1])
    base.stacked(rows, out / "plain-whole.webp")
    for _, parts, _ in casts:
        for thing in parts.values():
            for slot, material in zip(thing.material_slots, was[thing.name], strict=True):
                slot.material = material
    return [*made, "plain-whole.webp"]


def film(args, scene, casts, centre, wide, build, movie):
    """All four clips, the reference above the exported animal, as frames and an MP4 for a phone."""
    out = build / "film"
    group = bpy.data.collections.new("Studio · export")
    scene.collection.children.link(group)
    studio = base.Studio(scene, wide, centre, group)
    studio.credit.data.body = CREDIT
    scene.display.shading.color_type = "TEXTURE"
    steps = []
    for caption, clip, loops, round_, tilt in SCENES:
        many = round(REFERENCE["clips_seconds"][clip] * FPS)
        steps += [(caption, clip, own % many, round_, tilt) for own in range(loops * many)]
    kept = steps[:: args.every]
    for row in range(len(casts)):
        (out / f"row-{row}").mkdir(parents=True, exist_ok=True)
        shown(casts, row)
        studio.title.data.body = TITLES[row]
        studio.caption.hide_render = studio.credit.hide_render = row != len(casts) - 1
        for at, (caption, clip, frame, round_, tilt) in enumerate(kept):
            posed(scene, casts, clip, frame)
            studio.caption.data.body = caption
            studio.look(Vector((0.0, 0.0, 0.0)), round_=round_, tilt=tilt)
            studio.draw(out / f"row-{row}" / f"{at:04d}.png")
    feeds = []
    for row in range(len(casts)):
        feeds += ["-framerate", f"{FPS}/{args.every}", "-i", str(out / f"row-{row}" / "%04d.png")]
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", *feeds, "-filter_complex", f"{''.join(f'[{row}:v]' for row in range(len(casts)))}vstack=inputs={len(casts)}",
         "-frames:v", str(len(kept)), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "21", str(out / movie)],
        check=True,
    )  # fmt: skip
    print(f"refit export: film {out / movie} · {len(kept)} frames, {len(steps) / FPS:.1f} seconds")


# --- a check that needs no study ------------------------------------------------------


def measured(numbers):
    """The numbers less the file's hash, which names the file one run wrote and is nothing a second run must give."""
    return {**numbers, "file": {name: value for name, value in numbers["file"].items() if name != "sha256"}}


def repeated(args, job, data, record):
    """Write the model again and again, each time in a Blender of its own, and say where the files part from this run's.

    Half the runs are on one thread and half on all the machine has. Each
    opens the study afresh and writes the file as this run did, measuring
    nothing. A run's file is read and the next run writes over it.
    """
    folder = args.build / "work" / "again"
    start = [bpy.app.binary_path, "-b", "--factory-startup", "--disable-autoexec"]
    script = ["--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--of", args.of, "--only"]
    mine = candidate.split_glb(data)
    found = {}
    for kind, flags in (("one_thread", ["--threads", str(THREADS)]), ("all_threads", [])):
        files = [mine]
        for run in range(args.again):
            path = folder / f"{kind}.glb"
            done = subprocess.run([*start, *flags, *script, str(path)], capture_output=True, text=True, check=False)
            need(done.returncode == 0 and path.is_file(), f"run {run + 1} of {kind} wrote no file:\n{done.stdout[-2000:]}")
            files.append(candidate.split_glb(path.read_bytes()))
        found[kind] = gltf_apart.tally(files)
        print(f"refit export: written {args.again} times more on {kind.replace('_', ' ')}, the files are {found[kind].distinct} · {found[kind].as_the_first - 1} are this run's, byte for byte")
    tangents = sum((span.end - span.start - span.size * span.numbers) // span.step * span.numbers + span.numbers for span in gltf_apart.spans(mine[0]) if span.use == "TANGENT")
    told = base.tidy({
        "about": f"{job.of[0].upper()}{job.of[1:]}'s animal written again and again, each time by a Blender of its own, and where each file parts from the one the run that asked wrote",
        "version": job.version, "blender": record["blender"], "exporter": record["exporter"], "threads_of_this_machine": os.cpu_count(),
        "runs_of_each_kind": args.again, "model": {"bytes": len(data), "sha256": catalogue.digest(data), "numbers_of_tangents": tangents},
        **{kind: tally.told() for kind, tally in found.items()},
    })  # fmt: skip
    path = args.out / "again.json"
    if not args.verify:
        path.write_text(json.dumps(told, indent=2, ensure_ascii=False) + "\n")
        print(f"refit export: wrote {path}")
    one, many = found["one_thread"], found["all_threads"]
    need(one.distinct == 1, f"on one thread the runs wrote {one.distinct} different files, parting in {', '.join(one.uses) or 'what they state'}")
    need(not many.unlike and all(use in LOOSE for use in many.uses) and many.largest <= max(LOOSE.values()), f"on all threads a run parted from the model in {', '.join(many.uses) or 'what it states'}, by {many.largest:.3g} at most")
    if many.distinct == 1:
        print("refit export: on all threads every run wrote the model as well")
    else:
        print(f"refit export: on all threads a run parts from the model in {min(many.numbers)} to {max(many.numbers)} numbers of {', '.join(many.uses)}, by {many.largest:.3g} at most, {many.places} different numbers in all")


def sound(job):
    """Stop unless a run can use this job and it would write over nothing another job made."""
    why = jobs.unsound(job, [other for other in JOBS.values() if other is not job])
    need(not why, f"the job for {why}")


def self_test():
    """A made-up bent tube: Blender writes it, the player plays it, and the two must agree with Blender's own rig."""
    for job in JOBS.values():
        sound(job)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    arm = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", arm)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    low = arm.edit_bones.new("low")
    low.head, low.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    high = arm.edit_bones.new("high")
    high.head, high.tail, high.parent = (0.0, 0.0, 1.0), (0.0, 0.3, 2.0), low
    bpy.ops.object.mode_set(mode="OBJECT")
    rings, around = 9, 8
    points = [(0.2 * np.cos(2 * np.pi * b / around), 0.2 * np.sin(2 * np.pi * b / around), 0.25 * a) for a in range(rings) for b in range(around)]
    quads = [(a * around + b, a * around + (b + 1) % around, (a + 1) * around + (b + 1) % around, (a + 1) * around + b) for a in range(rings - 1) for b in range(around)]
    mesh = bpy.data.meshes.new("Tube")
    mesh.from_pydata(points, [], quads)
    mesh.uv_layers.new()
    # The catalogue's reader wants a picture in every file, so the tube is painted with a small one.
    paint = bpy.data.materials.new("Paint")
    picture = paint.node_tree.nodes.new("ShaderNodeTexImage")
    picture.image = bpy.data.images.new("Dot", 4, 4)
    paint.node_tree.links.new(picture.outputs["Color"], next(node for node in paint.node_tree.nodes if node.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    mesh.materials.append(paint)
    tube = bpy.data.objects.new("Tube", mesh)
    scene.collection.objects.link(tube)
    tube.parent = rig
    tube.modifiers.new("Armature", "ARMATURE").object = rig
    for name in ("low", "high"):
        tube.vertex_groups.new(name=name)
    for at, point in enumerate(points):
        share = min(max(point[2] - 0.5, 0.0), 1.0)
        tube.vertex_groups["high"].add([at], share, "REPLACE")
        tube.vertex_groups["low"].add([at], 1.0 - share, "REPLACE")
    tube.shape_key_add(name="Basis")
    wide = tube.shape_key_add(name="Wide")
    for at, point in enumerate(points):
        wide.data[at].co = (1.5 * point[0], 1.5 * point[1], point[2])
    wide.value = 0.5
    for bone in rig.pose.bones:
        bone.rotation_mode = "QUATERNION"
    keys = 12
    for frame in range(keys + 1):
        part = frame / keys
        rig.pose.bones["low"].rotation_quaternion = Matrix.Rotation(0.6 * part, 4, "X").to_quaternion()
        rig.pose.bones["low"].location = (0.0, 0.1 * part, 0.0)
        rig.pose.bones["high"].rotation_quaternion = Matrix.Rotation(-1.4 * part, 4, "Y").to_quaternion()
        rig.pose.bones["high"].scale = (1.0 + 0.3 * part, 1.0, 1.0 - 0.2 * part)
        for bone, path in (("low", "rotation_quaternion"), ("low", "location"), ("high", "rotation_quaternion"), ("high", "scale")):
            rig.pose.bones[bone].keyframe_insert(path, frame=frame)
    action = rig.animation_data.action
    action.name = "Bend"
    for curve in action.layers[0].strips[0].channelbag(action.slots[0]).fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"
    truth = {}
    for kind, times in (("keys", [key / FPS for key in range(keys + 1)]), ("between", [(key + BETWEEN) / FPS for key in range(keys)])):
        truth[kind] = []
        for seconds in times:
            base.moment(scene, seconds * FPS)
            bpy.context.view_layer.update()
            truth[kind].append((seconds, base.drawn(tube)))
    need(len(baked(tube)) == 1 and tube.data.shape_keys is None, "the shape key was not written into the tube")
    rest = stored(tube)
    need(abs(float(np.abs(rest[:, 0]).max()) - 0.25) < 1e-6, "the tube was not widened by half of its key")
    # Blender empties its own temporary folder when it starts afresh, so the file is kept in one of Python's.
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "tube.glb"
        doc, binary = written(out)
        # Written a second time the tube must be one file with the first, and a point moved in it must be found as a point.
        second_doc, second_binary = written(Path(folder) / "tube-again.glb")
        twice = gltf_apart.apart(doc, binary, second_doc, second_binary)
        need(not gltf_apart.beyond(twice, AGAIN), f"written twice, the tube is two files: {gltf_apart.beyond(twice, AGAIN)}")
        place = next(span for span in gltf_apart.spans(doc) if span.use == "POSITION")
        moved = bytearray(second_binary)
        moved[place.start : place.start + 4] = np.float32(np.frombuffer(second_binary, "<f4", 1, place.start)[0] + 0.001).tobytes()
        need(gltf_apart.beyond(gltf_apart.apart(doc, binary, second_doc, bytes(moved)), AGAIN).endswith("of the numbers of POSITION differ"), "a moved point of the tube was not found as one")
        model = player.Model(doc, binary)
        node = model.meshes()["Tube"]
        parts = model.parts(node)
        probes = np.array([to_blender(np.concatenate(model.drawn(node, model.placed("Bend", seconds), parts))) for seconds in (0.2, 0.4)])
        theirs = np.array([next(points for seconds, points in truth["keys"] if abs(seconds - moment) < 1e-9) for moment in (0.2, 0.4)])
        order = matched(to_blender(np.concatenate([part["points"] for part in parts])), rest, probes, theirs)
        need(bool((order >= 0).all()) and len(set(order.tolist())) == len(points), "the file's points were not all found among the tube's")
        worst = {}
        for kind, rows in truth.items():
            worst[kind] = max(float(np.abs(to_blender(np.concatenate(model.drawn(node, model.placed("Bend", seconds), parts))) - there[order]).max()) for seconds, there in rows)
        need(worst["keys"] < 1e-5, f"at its keys the played file is {worst['keys']:.2e} from Blender's rig")
        need(worst["between"] < 2e-3, f"between its keys the played file is {worst['between']:.2e} from Blender's rig")
        # A job that thins its keys. Each of the tube's four keyed values changes evenly from its first key to its last, so two keys say each.
        thinned, said = keyed((doc, binary), dataclasses.replace(EIGHTH, tolerance_mm=0.1), 1.0)
        need(said["values_thinned"] == 4 and said["keys_before"] - said["keys_kept"] == 4 * (keys - 1), f"thinned, the tube keeps {said['keys_kept']} of its {said['keys_before']} keys, where two say each of its four moving values")
        fewer = player.Model(*candidate.split_glb(thinned))
        moved = max(
            float(np.abs(np.concatenate(fewer.drawn(node, fewer.placed("Bend", seconds), parts)) - np.concatenate(model.drawn(node, model.placed("Bend", seconds), parts))).max())
            for rows in truth.values() for seconds, _ in rows
        )  # fmt: skip
        # Two joints each within a tenth of a millimetre at a metre, and no point two metres from either.
        need(moved < 4e-4, f"thinned, the tube is drawn {moved:.2e} from the tube with every key")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = FPS
        before = set(bpy.data.objects)
        need(bpy.ops.import_scene.gltf(filepath=str(out)) == {"FINISHED"}, "Blender could not import the tube")
        back = next(thing for thing in bpy.data.objects if thing not in before and thing.type == "MESH" and plain(thing.name) == "Tube")
        rig_back = next(thing for thing in bpy.data.objects if thing.type == "ARMATURE")
        base.play(rig_back, next(action for action in bpy.data.actions if action.name.startswith("Bend")))
        bpy.context.scene.frame_set(6)
        bpy.context.view_layer.update()
        again = float(np.abs(base.drawn(back) - to_blender(np.concatenate(model.drawn(node, model.placed("Bend", 6 / FPS), parts)))).max())
        need(again < 1e-5, f"Blender's importer and the player are {again:.2e} apart on the tube")
    print(f"refit export: self-test passed · the jobs for {' and '.join(job.version for job in JOBS.values())} are sound · written twice the tube is {gltf_apart.told(twice)} · the played file is within {worst['keys']:.1e} of Blender's rig at its keys, {worst['between']:.1e} between them, {again:.1e} of Blender's importer · thinned, the tube keeps {said['keys_kept']} of {said['keys_before']} keys and is drawn within {moved:.1e} of itself")


# --- the study -----------------------------------------------------------------------


def opened(job):
    """Open a job's study and leave its animal alone in it: the scene, the animal, its four clips, the refit's saved numbers, its scale and what each clip plays as."""
    need(job.study.is_file(), f"{job.study} is missing. Build it: {job.built_by}")
    need(job.numbers.is_file(), f"{job.numbers} is missing")
    saved = json.loads(job.numbers.read_text())
    lacks = jobs.lacking(saved, job.key, base.CLIPS)
    need(not lacks, f"the numbers of {job.of} do not give {lacks}")
    bpy.ops.wm.open_mainfile(filepath=str(job.study))
    scene = bpy.context.scene
    found = animal(job.group)
    # The study's numbers give its scale to five figures. The animal itself has all of them.
    scale = float(found[RIG].matrix_world.to_scale()[0])
    need(abs(scale - float(saved["metres_for_one_file_unit"])) < 1e-4 * scale, f"the study's animal is {scale:.6g} m to the file's unit, which its numbers do not say")
    plays = {clip: saved["turned"][clip]["plays"] for clip in base.CLIPS}
    need(all(name in bpy.data.actions for name in plays.values()), "the study has lost a clip")
    clips = {clip: bpy.data.actions[name] for clip, name in plays.items()}
    FRAMES.update({clip: [int(frame) for frame in saved["by_frame"][clip]["frames"]] for clip in base.CLIPS})
    alone(found)
    return scene, found, clips, saved, scale, plays


def same_points(one, other):
    """Whether two files laid out by `laid_out` hold the same points in the same order."""
    return all(np.array_equal(np.concatenate([part["points"] for part in one[name][1]]), np.concatenate([part["points"] for part in other[name][1]])) for name in PARTS)


def keys_in(doc):
    """How many keys a file holds, counting each of a value's moments once for that value."""
    return sum(doc["accessors"][sampler["input"]]["count"] for clip in doc["animations"] for sampler in clip["samplers"])


def ordered(model, glb, truth, cut, rest):
    """Which point of the study each point of a file draws, the file's point that draws each of the study's, and how many are drawn by a twin."""
    order, first, twins = {}, {}, {}
    for name in PARTS:
        probes = np.array([played(model, glb, name, clip, seconds) for clip, seconds in PROBES])
        theirs = np.array([truth[clip]["keys"][round(seconds * FPS)][cut[name]] for clip, seconds in PROBES], dtype=np.float64)
        order[name] = matched(to_blender(np.concatenate([part["points"] for part in glb[name][1]])), rest[name], probes, theirs)
        need(bool((order[name] >= 0).all()), f"{int((order[name] < 0).sum())} points of {name} in the file rest where no point of the study does")
        first[name], twins[name] = carried(order[name], rest[name], theirs)
    return order, first, twins


def main():
    args = arguments()
    need(args.only is not None or jobs.threads(sys.argv) == THREADS, f"start Blender with --threads {THREADS}, as `just refit-export` does: with more, no two runs write the same file")
    if args.self_test:
        self_test()
        return
    job = JOBS[args.of]
    sound(job)
    thin = job.tolerance_mm is not None
    kinds = FINER if thin else KINDS
    args.out, args.build = args.out or job.review, args.build or job.build
    scene, found, clips, saved, scale, plays = opened(job)
    rig, skin = found[RIG], found[SKIN]
    if args.only is not None:
        # One of the runs --again starts: the model as a whole run writes it, and nothing measured from it.
        base.at_rest(rig)
        aside = args.only.parent / f"{args.only.stem}-work"
        if thin:
            *_, fine = exported(scene, found, clips, aside, job, aside / THIRTY)
            args.only.write_bytes(keyed(fine, job, scale)[0])
        else:
            exported(scene, found, clips, aside, job, args.only)
        return
    things = [found[name] for name in PARTS]
    starts = np.cumsum([0, *[len(thing.data.vertices) for thing in things]])
    cut = {name: slice(int(starts[at]), int(starts[at + 1])) for at, name in enumerate(PARTS)}
    shares = base.weights(skin, [bone.name for bone in rig.data.bones])
    lost = player.dropped(shares)
    basis, faces = third.keyed(skin.data.shape_keys.key_blocks[0]), second.triangles(skin.data)
    study = {
        "file": str(job.study.relative_to(ROOT)), "numbers": str(job.numbers.relative_to(ROOT)), "numbers_sha256": catalogue.digest(job.numbers.read_bytes()),
        "animal": job.group, "plays": plays, "metres_for_one_file_unit": scale,
        "points": {name: len(found[name].data.vertices) for name in PARTS}, "triangles": len(faces),
        "skin_points_on_more_than_four_joints": int(((shares > 0).sum(axis=1) > 4).sum()),
        "most_joints_on_a_skin_point": int((shares > 0).sum(axis=1).max()),
        "largest_share_of_weight_beyond_four_joints": float(lost.max()),
    }  # fmt: skip
    print("refit export: sampling the study")
    truth = sampled(scene, rig, things, clips, kinds)
    base.at_rest(rig)
    corners = faced(skin)
    # A run that only compares leaves the model that was kept as it is and writes its own among the working files.
    kept = args.build / NAME
    held = kept.read_bytes() if args.verify and kept.is_file() else None
    mine = kept if held is None else args.build / "work" / SECOND
    if thin:
        # The same animal with thirty keys a second is written first, as the earlier exports wrote theirs, and measured beside the model.
        thirty, record, rest, fine = exported(scene, found, clips, args.build, job, args.build / "work" / THIRTY)
        data, record["keyed"] = keyed(fine, job, scale)
        record["keyed"]["bytes_as_exported_with_every_key"] = (args.build / "work" / "raw-fine.glb").stat().st_size
        mine.write_bytes(data)
    else:
        data, record, rest, fine = exported(scene, found, clips, args.build, job, mine)
    print(f"refit export: wrote {mine} · {len(data):,} bytes")
    doc, binary = candidate.split_glb(data)
    reference_data = (SPECIES / REFERENCE["model"]).read_bytes()
    other, other_binary = candidate.split_glb(reference_data)
    model = player.Model(doc, binary)
    glb = laid_out(model)
    if thin:
        # A thinned file may stand a quarter of a millimetre from the study at the moments its points are matched to the study's,
        # so they are matched in the thirty-key file, which must hold the same points in the same order.
        like = player.Model(*candidate.split_glb(thirty))
        like_glb = laid_out(like)
        need(same_points(glb, like_glb), "the model does not hold the same points in the same order as the thirty-key file")
        order, first, twins = ordered(like, like_glb, truth, cut, rest)
    else:
        order, first, twins = ordered(model, glb, truth, cut, rest)
    numbers = {
        "about": f"{job.of[0].upper()}{job.of[1:]}'s animal written as one glTF file, and what that file draws against the study, moment by moment",
        "version": job.version, "study": study, "export": record, "file": document(data, reference_data, job.changes),
        "points_matched": {
            name: {"in_the_file": len(order[name]), "in_the_study": len(rest[name]), "of_the_study_drawn_by_their_own": len(np.unique(order[name])), "drawn_by_a_twin_that_rests_and_moves_with_them": twins[name], "not_drawn": int((first[name] < 0).sum())}
            for name in PARTS
        },
        "compared": {"keys_a_second": FPS, "between_keys_at": BETWEEN, "rules": "glTF 2.0 specification, version 2.0.1"},
    }  # fmt: skip
    print("refit export: playing the file by the specification's rules")
    numbers["played_by_the_specification"] = strayed(model, glb, order, truth, cut, scale, kinds)
    finer = player.Model(*fine)
    finer_glb = laid_out(finer)
    need(same_points(finer_glb, glb), "the finer file does not hold the same points in the same order")
    numbers["with_every_key_on_a_frame"] = {
        "keys_a_second": FINE, "bytes": len(candidate.join_glb(*fine)), "bytes_by_use": candidate.bytes_by_use(fine[0]),
        "clips": candidate.clips(fine[0]), "played_by_the_specification": strayed(finer, finer_glb, order, truth, cut, scale, kinds),
    }  # fmt: skip
    if thin:
        numbers["compared"].update({"finer_keys_a_second": FINE, "between_finer_keys_at": OFF})
        numbers["file"]["keys"], numbers["with_every_key_on_a_frame"]["keys"] = keys_in(doc), keys_in(fine[0])
        print("refit export: playing the same animal with thirty keys a second")
        numbers["with_thirty_keys_a_second"] = {
            "keys_a_second": FPS, "bytes": len(thirty), "bytes_by_use": candidate.bytes_by_use(like.doc), "keys": keys_in(like.doc),
            "clips": candidate.clips(like.doc), "played_by_the_specification": strayed(like, like_glb, order, truth, cut, scale, kinds),
        }  # fmt: skip
    numbers["normals"] = normals(doc, binary, other, other_binary, corners)
    numbers["stands"] = {"exported": placed(model, glb, scale), "reference": placed(player.Model(other, other_binary), laid_out(player.Model(other, other_binary)), scale)}
    print(f"refit export: counting the skin's crossings in the frames {job.of} counted")
    numbers["crossings"] = crossings(model, glb, first[SKIN], truth, cut, saved, job.key, basis, faces, scale)
    need(numbers["crossings"]["all"]["pairs_the_study_saved"] == int(saved["totals"][job.key]["pairs"]), f"the frames of {job.of} do not add up to its total")
    if thin:
        numbers["with_thirty_keys_a_second"]["crossings"] = crossings(like, like_glb, first[SKIN], truth, cut, saved, job.key, basis, faces, scale)
    print("refit export: opening the file again in Blender")
    low, high = truth[base.CLIPS[0]]["keys"][0].min(axis=0), truth[base.CLIPS[0]]["keys"][0].max(axis=0)
    centre, wide = (0.0, float(low[1] + high[1]) / 2, float(low[2] + high[2]) / 2), 1.3 * float(high[1] - low[1])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    cast = brought(mine)
    numbers["reopened_in_blender"] = reopened(scene, cast, model, glb, order, truth, cut, scale)
    numbers = base.tidy(numbers)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "export.json"
    if args.verify:
        need(path.is_file(), f"{path} is missing")
        told = json.loads(path.read_text())
        gaps = base.differing(measured(numbers), measured(told))
        need(not gaps, "the numbers differ from export.json:\n  " + "\n  ".join(gaps[:20]))
        print("refit export: the numbers agree with export.json")
        if held is None:
            print(f"refit export: no file was kept at {kept} to set this run's beside, so this run's is kept there")
        else:
            found = gltf_apart.apart(*candidate.split_glb(data), *candidate.split_glb(held))
            more = gltf_apart.beyond(found, AGAIN)
            need(not more, f"this run's file and the one kept at {kept} are not one file: {more}")
            named = "is" if catalogue.digest(held) == told["file"]["sha256"] else "is not"
            print(f"refit export: this run's file and the one kept are {gltf_apart.told(found)} · the one kept {named} the file export.json names")
    else:
        path.write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n")
        print(f"refit export: wrote {path}")
    if args.again:
        repeated(args, job, data, record)
    if args.no_views and not args.film:
        return
    casts = [brought(SPECIES / REFERENCE["model"]), cast]
    if not args.no_views and not args.verify:
        work = args.build / "work"
        print("refit export: pictures " + ", ".join(stills(scene, casts, args.out, work)))
    if args.film:
        film(args, scene, casts, centre, wide, args.build, job.movie)


if __name__ == "__main__":
    main()
