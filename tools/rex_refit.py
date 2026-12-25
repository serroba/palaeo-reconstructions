"""Fit a copy of the licensed adult's lengths to one published skeleton.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_refit.py -- --hulls build/tyrannosaurus-rex/refit-v1/hulls.npz

The adult is an artist's model with an animation rig and no real size. Its
trunk, from hip to shoulder, is matched to the skeleton's. That fixes how
many metres one file unit is. Every other segment of the rig is then made
longer or shorter until its length at that scale is the skeleton's: the
neck, the tail and each bone of the limbs along the line to the next joint,
and the toes and the hand evenly in every direction. The head is made as
small as it can be and still hold the skull: the hull round the skull's
bones, laid along the head, must fit inside the outline of the head's skin.
`refit_maths.py` holds that arithmetic and `bodyvolume/lengths.py` reads
the skeleton.

What stays the artist's: how thick every part is, how far apart the hips
and shoulders are, the skin's weights and paint, and every joint angle of
every clip. No bone of the rig is turned. One thing is this study's own
choice. The neck is narrowed towards the head so that the skin stays
continuous where the smaller head joins it.

A changed leg no longer reaches the ground at the same joint angles. So in
each clip the pelvis is moved up or down, a key at a time, until the lowest
point of the refitted animal is as high as the original's.

The master is opened and never saved. The study goes under `build/` with
both animals in metres, each with its clips. With `--hulls` the published
bone hulls are set on both rigs and the run reports how much of each lies
outside the skin. Without them the head takes the size saved by the last
run that had them. The run fails if a refitted length misses the skeleton's,
if a bone of the rig was turned, if the stored skin is not what the rig
draws at rest, or if the refitted animal leaves the ground the original
stands on.

`--verify` compares the numbers with the saved ones and writes nothing
beside the review page. `--no-views` draws no pictures. `--film` draws the
walk and a turn for a phone and needs ffmpeg; `--every 6` draws one frame
in six and `--no-frames` sets every frame up without drawing any.
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_maths as maths

VERSION = "refit-v1"
SPECIES = ROOT / "species" / "tyrannosaurus-rex"
MASTER = SPECIES / "source" / "adult.blend"
REVIEW = SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
RIG, SKIN = "TRex_Rig", "Tirannosaurus_Rex_v3"
SIDES = ("L", "R")
PELVIS, HEAD = "DEF-pelvis", "DEF-head"
# The bones whose skin is the trunk's own.
TRUNK = (PELVIS, "DEF-spine")
NECK = tuple(f"DEF-neck.{n:02d}" for n in range(1, 5))
TAIL = tuple(f"DEF-tail.{n:02d}" for n in range(1, 13))
# The longest toe and finger, joint by joint. Their skin reaches past the last joint.
LONG_TOE = tuple(f"DEF-toe.III.{n:02d}" for n in range(1, 5))
LONG_FINGER = ("DEF-hand", *(f"DEF-finger.II.{n:02d}" for n in range(1, 4)))
# A part stretched along the line from its bone's joint to the next bone's.
LIMB = {
    "thigh": ("DEF-thigh", "DEF-shin"),
    "shank": ("DEF-shin", "DEF-metatarsus"),
    "metatarsus": ("DEF-metatarsus", LONG_TOE[0]),
    "upper_arm": ("DEF-upperarm", "DEF-forearm"),
    "forearm": ("DEF-forearm", "DEF-hand"),
}
# Bones a factor scales evenly in every direction, by the start of their names.
EVEN = {
    "head": ("DEF-head", "DEF-jaw", "DEF-tongue", "DEF-eye"),
    "toe": ("DEF-toe",),
    "hand": ("DEF-hand", "DEF-finger"),
}
# A helper carries skin round a joint. It moves as the bone it hangs from.
HELPERS = ("DEF-knee_helper", "DEF-hip_helper")
CLIPS = ("01_Idle", "02_Walk", "03_Run", "04_Attack")
# Degrees. The head bone must point this nearly at the tip of the snout.
SNOUT = 3.0
# A refitted length may miss the skeleton's by this share.
CLOSE = 0.005
# File units. A joint against where it was sent, a bone's axes against what
# they were, and the skin the rig draws at rest against the skin that is stored.
SAME = 1e-5
# File units. The lowest point of the refit against the original's, frame by frame.
ON_THE_GROUND = 1e-4
# A foot is planted while its lowest point is within this of the animal's lowest.
PLANTED = 0.002
# How far to either side of the middle the two animals stand, in metres.
APART = 3.0
# The animal's right in the rig's own axes, where it faces -Y with +Z up.
RIGHT = np.array([-1.0, 0.0, 0.0])
TITLES = {
    "original": "As the artist made it",
    "refit": "Lengths refitted to one published skeleton",
}
CREDIT = (
    "Model by AnimalAnimator.com, CC BY 4.0, lengths changed here · bone hulls"
    " adapted from Dempsey (2025), CC BY 4.0 · not reviewed by a specialist"
)
BONE = (0.93, 0.88, 0.74, 1.0)
GHOST = (0.42, 0.5, 0.58, 0.22)
INK = (0.04, 0.05, 0.06, 1.0)
PAPER = (0.9, 0.91, 0.92)
WIDTH, HEIGHT = 1280, 640
FPS = 24
TILT = math.radians(12)
# Compared with the saved numbers, a number may differ by this share.
VERIFY = 2e-3


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--skeleton", type=Path, default=REVIEW / "skeleton.json")
    parser.add_argument("--hulls", type=Path, help="hulls.npz from lengths.py")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and pictures")
    parser.add_argument("--build", type=Path, default=BUILD, help="the study and film")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="one frame in this many")
    parser.add_argument("--no-frames", action="store_true", help="set up, draw nothing")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def fail(message):
    raise SystemExit(f"refit: {message}")


# --- reading the rig and the skin -------------------------------------------


def head_of(rig, name):
    return np.array(rig.data.bones[name].head_local, dtype=float)


def tail_of(rig, name):
    return np.array(rig.data.bones[name].tail_local, dtype=float)


def axes_of(rig, name):
    """A bone's own X, Y and Z at rest, as the columns of a matrix. Y runs along it."""
    return np.array(rig.data.bones[name].matrix_local.to_3x3(), dtype=float)


def stored(thing):
    """The points a mesh keeps, in its own space."""
    points = np.empty(len(thing.data.vertices) * 3)
    thing.data.vertices.foreach_get("co", points)
    return points.reshape(-1, 3)


def drawn(thing):
    """The points of a mesh as the rig draws them now, in the scene's space."""
    shown = thing.evaluated_get(bpy.context.evaluated_depsgraph_get())
    points = np.empty(len(shown.data.vertices) * 3)
    shown.data.vertices.foreach_get("co", points)
    turn = np.array(thing.matrix_world)
    return points.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]


def weights(skin, bones):
    """Each point's share of every bone in `bones`, in rows that sum to one or to nothing."""
    column = {name: at for at, name in enumerate(bones)}
    group = [column.get(held.name, -1) for held in skin.vertex_groups]
    shares = np.zeros((len(skin.data.vertices), len(bones)))
    for vertex in skin.data.vertices:
        for held in vertex.groups:
            if group[held.group] >= 0:
                shares[vertex.index, group[held.group]] += held.weight
    total = shares.sum(axis=1, keepdims=True)
    return np.divide(shares, total, out=np.zeros_like(shares), where=total > 0)


def owned(bones, shares, starts, ends="", least=0.5):
    """Points that bones whose names start and end so hold at least `least` of."""
    columns = [
        at
        for at, name in enumerate(bones)
        if name.startswith(tuple(starts)) and name.endswith(ends)
    ]
    return shares[:, columns].sum(axis=1) >= least


def volume(thing, points):
    """What a closed mesh encloses, from its faces as fans of triangles."""
    total = 0.0
    for face in thing.data.polygons:
        corners = points[list(face.vertices)]
        for b, c in pairwise(corners[1:]):
            total += float(np.dot(corners[0], np.cross(b, c)))
    return abs(total) / 6.0


def ordered(rig):
    """The rig's bones by name, each after the bone it hangs from."""
    return [
        bone.name for bone in sorted(rig.data.bones, key=lambda b: len(b.parent_recursive))
    ]


# --- a line down the animal's back ------------------------------------------


def run_of(points):
    """How far along a line of points each one lies."""
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def beside(points, far, point):
    """How far along the line its nearest place to a point lies."""
    best = (math.inf, 0.0)
    for at, (a, b) in enumerate(pairwise(points)):
        step = b - a
        part = float(np.clip(np.dot(point - a, step) / np.dot(step, step), 0.0, 1.0))
        gap = float(np.linalg.norm(a + part * step - point))
        if gap < best[0]:
            best = (gap, float(far[at] + part * np.linalg.norm(step)))
    return best[1]


def place_at(points, far, along):
    """The place a distance along the line, carried straight on past either end."""
    at = int(np.clip(np.searchsorted(far, along) - 1, 0, len(points) - 2))
    way = points[at + 1] - points[at]
    way = way / np.linalg.norm(way)
    return points[at] + way * (along - far[at])


def spine_of(rig):
    """The bones from the pelvis to the head, without the pelvis, whose joint is the first spine bone's."""
    found, bone = [], rig.data.bones[HEAD]
    while bone:
        found.append(bone.name)
        bone = bone.parent
    if found[-1] != PELVIS:
        fail(f"the head does not hang from {PELVIS}")
    return found[-2::-1]


def head_skin(rig, skin, bones, shares):
    """Skin that moves with the head alone, in the head bone's axes: X to the animal's right, Y forward, Z up."""
    alone = owned(bones, shares, EVEN["head"], least=0.99)
    return (stored(skin)[alone] - head_of(rig, HEAD)) @ axes_of(rig, HEAD)


def outline_of(points):
    """The convex outline of some points as faces: unit normals pointing out, and how far out each face is."""
    mesh = bmesh.new()
    for point in points:
        mesh.verts.new(point)
    bmesh.ops.convex_hull(mesh, input=mesh.verts)
    mesh.normal_update()
    normals = np.array([face.normal for face in mesh.faces], dtype=float)
    offsets = np.array([face.normal.dot(face.verts[0].co) for face in mesh.faces])
    mesh.free()
    inward = normals @ points.mean(axis=0) > offsets
    normals[inward], offsets[inward] = -normals[inward], -offsets[inward]
    return normals, offsets


def mid_plane(skin):
    """A point inside a head's skin on its mid-plane, as the head bone's joint is."""
    return skin.mean(axis=0) * np.array([0.0, 1.0, 1.0])


def least_head(skull, skin):
    """How many times its size a head's skin must be for its outline to hold the skull's hull.

    The skull's length is laid along the head bone, which must run from the
    joint with the neck to the tip of the snout.
    """
    snout = skin[skin[:, 1].argmax()]
    aside = math.degrees(math.atan2(float(np.hypot(snout[0], snout[2])), float(snout[1])))
    if aside > SNOUT:
        fail(f"the head bone points {aside:.1f} degrees away from the tip of the snout")
    return maths.smallest(skull, *outline_of(skin), mid_plane(skin))


def skull_of(skeleton, hull, scale):
    """The skull's hull in file units and the head bone's axes, its back on the joint with the neck."""
    ahead = 1.0 if skeleton["faces"] == "+x" else -1.0
    from_back = hull - np.array(skeleton["joints"]["head_back"])
    return np.column_stack([ahead * from_back[:, 2], ahead * from_back[:, 0], from_back[:, 1]]) / scale


def measure(rig, skin, bones, shares):
    """The model's lengths in file units, and the line and joints they were read on."""
    points = stored(skin)
    spine = spine_of(rig)
    stations = ["tip", *reversed(TAIL), *spine]
    line = np.array(
        [tail_of(rig, TAIL[-1])] + [head_of(rig, name) for name in stations[1:]]
    )
    far = run_of(line)
    if np.diff(far).min() <= 0:
        fail("two joints down the back are in the same place")
    at = dict(zip(stations, far, strict=True))

    def reach(bone, starts, ends=""):
        """How far skin runs on past a bone's joint, along that bone.

        Only skin that follows nothing but the bones named so is counted. A
        claw's tip that also follows the forearm would not keep its place.
        """
        mine = owned(bones, shares, starts, ends, least=0.99)
        if not mine.any():
            fail(f"no skin follows {bone} alone")
        return float(((points[mine] - head_of(rig, bone)) @ axes_of(rig, bone)[:, 1]).max())

    def through(chain, starts, side):
        """Joint to joint down a digit, then on to the farthest skin past its last joint."""
        joints = np.array([head_of(rig, f"{name}.{side}") for name in chain])
        return float(run_of(joints)[-1]) + reach(f"{chain[-1]}.{side}", starts, f".{side}")

    def joint(name):
        return [head_of(rig, f"{name}.{side}") for side in SIDES]

    hips, shoulders = joint("DEF-thigh"), joint("DEF-upperarm")
    hip, shoulder = np.mean(hips, axis=0), np.mean(shoulders, axis=0)
    at_hip, at_shoulder = beside(line, far, hip), beside(line, far, shoulder)
    local = head_skin(rig, skin, bones, shares)
    # The trunk's own skin between the hips and the shoulders. The body runs along Y.
    low, high = sorted((float(hip[1]), float(shoulder[1])))
    middle = points[
        owned(bones, shares, TRUNK) & (points[:, 1] > low) & (points[:, 1] < high)
    ]
    found = {
        "trunk": float(
            np.mean([np.linalg.norm(b - a) for a, b in zip(hips, shoulders, strict=True)])
        ),
        "head_length": float(local[:, 1].max()),
        "head_width": float(np.ptp(local[:, 0])),
        "head_height": float(np.ptp(local[:, 2])),
        "neck_bones": float(at[HEAD] - at[NECK[0]]),
        "neck_before": float(at_shoulder - at[NECK[0]]),
        "tail_bones": float(at[TAIL[0]] - at[TAIL[-1]]) + reach(TAIL[-1], ("DEF-tail",)),
        "tail_before": float(at_hip - at[TAIL[0]]),
        "whole": float(np.ptp(points[:, 1])),
        "hip_apart": float(np.linalg.norm(hips[0] - hips[1])),
        "shoulder_apart": float(np.linalg.norm(shoulders[0] - shoulders[1])),
        "trunk_width": float(np.ptp(middle[:, 0])),
        "trunk_depth": float(np.ptp(middle[:, 2])),
    }
    found["neck"] = found["neck_bones"] - found["neck_before"]
    found["tail"] = found["tail_before"] + found["tail_bones"]
    for side in SIDES:
        for part, (own, following) in LIMB.items():
            found[f"{part}.{side}"] = float(
                np.linalg.norm(
                    head_of(rig, f"{following}.{side}") - head_of(rig, f"{own}.{side}")
                )
            )
        found[f"toe.{side}"] = through(LONG_TOE, EVEN["toe"], side)
        found[f"hand.{side}"] = through(LONG_FINGER, EVEN["hand"], side)
    where = {
        "line": line,
        "far": far,
        "spine": spine,
        "at_hip": at_hip,
        "at_shoulder": at_shoulder,
        "hip": hip,
        "shoulder": shoulder,
    }
    return found, where


# --- changing the copy ------------------------------------------------------


def copy_of(family, scene):
    """A second animal: the rig and everything that hangs from it, with data of its own."""
    made = {}
    for thing in family:
        twin = thing.copy()
        twin.data = thing.data.copy()
        scene.collection.objects.link(twin)
        made[thing] = twin
    rig = made[family[0]]
    for thing, twin in made.items():
        if thing is family[0]:
            continue
        twin.parent = rig
        twin.matrix_parent_inverse = thing.matrix_parent_inverse.copy()
        for modifier in twin.modifiers:
            if modifier.type == "ARMATURE":
                modifier.object = rig
    return [made[thing] for thing in family]


def at_rest(rig):
    """No clip and no pose: every bone where its rest pose has it."""
    if rig.animation_data:
        rig.animation_data.action = None
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()


def side_of(name):
    return name[-1] if name.endswith(tuple(f".{side}" for side in SIDES)) else ""


def plan(rig, found):
    """Every bone's joint and how what follows it is stretched, and where each joint goes."""
    bones = ordered(rig)
    place = {name: at for at, name in enumerate(bones)}
    parents = [
        place[rig.data.bones[name].parent.name] if rig.data.bones[name].parent else -1
        for name in bones
    ]
    pivots = np.array([head_of(rig, name) for name in bones])
    stretches = np.repeat(np.eye(3)[None], len(bones), axis=0)
    even = {}
    for name, at in place.items():
        side = side_of(name)
        for part, starts in EVEN.items():
            if name.startswith(starts):
                even[name] = found[part] if part == "head" else found[f"{part}.{side}"]
                stretches[at] = even[name] * np.eye(3)
        for part, (own, following) in LIMB.items():
            if side and name == f"{own}.{side}":
                way = head_of(rig, f"{following}.{side}") - pivots[at]
                stretches[at] = maths.stretch(way, found[f"{part}.{side}"])
    girths = maths.taper(len(NECK), found["head"])
    for name, following, girth in zip(NECK, (*NECK[1:], HEAD), girths, strict=True):
        way = head_of(rig, following) - head_of(rig, name)
        stretches[place[name]] = maths.stretch(way, found["neck"], girth)
    ends = [head_of(rig, name) for name in TAIL[1:]] + [tail_of(rig, TAIL[-1])]
    for name, end in zip(TAIL, ends, strict=True):
        stretches[place[name]] = maths.stretch(end - head_of(rig, name), found["tail"])
    for name, at in place.items():
        if name.startswith(HELPERS):
            stretches[at] = stretches[parents[at]]
    return {
        "bones": bones,
        "place": place,
        "parents": parents,
        "pivots": pivots,
        "stretches": stretches,
        "moved": maths.carried(parents, pivots, stretches),
        "even": even,
        "girths": girths,
    }


def refit(family, wanted):
    """Move every joint, the skin and what rides a bone. No bone is turned.

    `stretches` carry the joints. The skin takes `shapes` where a plan
    gives them, about `skin_pivots` sent to `skin_moved`: a plan may thin a
    part without moving the joints beyond it, and may shape the skin of a
    helper bone about the bone it hangs from.
    """
    rig, others = family[0], family[1:]
    at_rest(rig)
    bones, place = wanted["bones"], wanted["place"]
    pivots, moved, stretches = wanted["pivots"], wanted["moved"], wanted["stretches"]
    shapes = wanted.get("shapes", stretches)
    skin_pivots = wanted.get("skin_pivots", pivots)
    skin_moved = wanted.get("skin_moved", moved)
    before = {name: axes_of(rig, name) for name in bones}
    riding = {}
    for thing in others:
        if not np.allclose(np.array(thing.matrix_world), np.array(rig.matrix_world)) and (
            thing.parent_type != "BONE"
        ):
            fail(f"{thing.name} is not in the rig's own space")
        if thing.parent_type == "BONE":
            at = place[thing.parent_bone]
            carry = np.eye(4)
            carry[:3, :3] = shapes[at]
            carry[:3, 3] = moved[at] - shapes[at] @ pivots[at]
            riding[thing] = Matrix(carry.tolist()) @ thing.matrix_world
        elif any(modifier.type == "ARMATURE" for modifier in thing.modifiers):
            points = maths.skinned(
                stored(thing), weights(thing, bones), skin_pivots, skin_moved, shapes
            )
            thing.data.vertices.foreach_set("co", points.ravel())
            thing.data.update()
    for thing in bpy.context.selected_objects:
        thing.select_set(False)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for bone in rig.data.edit_bones:
        at = place[bone.name]
        along = np.array(bone.tail - bone.head)
        longer = float(np.linalg.norm(stretches[at] @ along) / np.linalg.norm(along))
        length, frame = bone.length, bone.matrix.copy()
        frame.translation = Vector(moved[at])
        bone.matrix = frame
        bone.length = length * longer
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.select_set(False)
    bpy.context.view_layer.update()
    for thing, held in riding.items():
        thing.matrix_world = held
    bpy.context.view_layer.update()
    for name in bones:
        if np.abs(head_of(rig, name) - moved[place[name]]).max() > SAME:
            fail(f"{name} did not go where it was sent")
        if np.abs(axes_of(rig, name) - before[name]).max() > SAME:
            fail(f"{name} was turned by the refit")


# --- keeping the feet on the ground -----------------------------------------


def curves_of(action):
    found = []
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                found.extend(bag.fcurves)
    return found


def play(rig, action):
    if rig.animation_data is None:
        rig.animation_data_create()
    rig.animation_data.action = action
    if action is not None and action.slots:
        rig.animation_data.action_slot = action.slots[0]


def moment(scene, time):
    whole = math.floor(time)
    scene.frame_set(int(whole), subframe=float(time - whole))


def raise_key(key, by):
    key.co[1] += by
    key.handle_left[1] += by
    key.handle_right[1] += by


def resized(clip, even, ending):
    """A copy of a clip for an animal of another size, and the three curves of its pelvis's place."""
    copy = clip.copy()
    copy.name = f"{clip.name} · {ending}"
    copy.use_fake_user = True
    pelvis = f'pose.bones["{PELVIS}"].location'
    moved = []
    for curve in curves_of(copy):
        if curve.data_path == pelvis:
            moved.append(curve)
        elif curve.data_path.endswith(".location"):
            # A toe that slides a little slides as far as its new size.
            factor = even.get(curve.data_path.split('"')[1])
            if factor is not None:
                for key in curve.keyframe_points:
                    key.co[1] *= factor
                    key.handle_left[1] *= factor
                    key.handle_right[1] *= factor
                curve.update()
    moved.sort(key=lambda curve: curve.array_index)
    if len(moved) != 3:
        fail(f"{clip.name} does not key the pelvis's place")
    return copy, moved


def grounded(scene, original, changed, clip, even):
    """A copy of a clip in which the changed animal's lowest point follows the original's.

    Returns the copy and, key by key, how far the pelvis was moved up.
    """
    copy, moved = resized(clip, even, "refit")
    # The artist's keys fall between frames, and between two keys the legs do
    # not move in a straight line. So the pelvis gets a key on every frame as
    # well, at the height it had there, before any key is moved.
    first, last = clip.frame_range
    for curve in moved:
        for frame in range(math.ceil(first), math.floor(last) + 1):
            curve.keyframe_points.insert(frame, curve.evaluate(frame))
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"
        curve.update()
    times = [key.co[0] for key in moved[0].keyframe_points]
    for curve in moved[1:]:
        if [key.co[0] for key in curve.keyframe_points] != times:
            fail(f"{clip.name} keys the pelvis at different times on each axis")
    play(original[0], clip)
    play(changed[0], copy)
    rig = changed[0]
    # One file unit straight up, in the axes the pelvis's place is keyed in.
    up = np.linalg.inv(np.array(rig.matrix_world.to_3x3()) @ axes_of(rig, PELVIS))[:, 2]
    gaps = []
    for time in times:
        moment(scene, time)
        gaps.append(float(drawn(original[1])[:, 2].min() - drawn(changed[1])[:, 2].min()))
    for at, gap in enumerate(gaps):
        for axis, curve in enumerate(moved):
            raise_key(curve.keyframe_points[at], gap * float(up[axis]))
    for curve in moved:
        curve.update()
    return copy, gaps


def footing(scene, original, changed, clip, feet):
    """Frame by frame: both animals' lowest points, and how far a planted foot is left hanging."""
    start, end = (round(value) for value in clip.frame_range)
    low_a, low_b, hanging = [], [], 0.0
    for frame in range(start, max(end, start + 1)):
        scene.frame_set(frame)
        a, b = drawn(original[1]), drawn(changed[1])
        low_a.append(float(a[:, 2].min()))
        low_b.append(float(b[:, 2].min()))
        for mine in feet.values():
            was = float(a[mine, 2].min()) - low_a[-1]
            now = float(b[mine, 2].min()) - low_b[-1]
            if was <= PLANTED:
                hanging = max(hanging, now - was)
    return low_a, low_b, hanging


def same_angles(scene, original, changed, clip, frame):
    """The largest difference between the two rigs' bone axes at one frame of a clip."""
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    worst = 0.0
    for bone in original[0].pose.bones:
        a = np.array(bone.matrix.to_3x3().normalized())
        b = np.array(changed[0].pose.bones[bone.name].matrix.to_3x3().normalized())
        worst = max(worst, float(np.abs(a - b).max()))
    return worst


# --- the published bones on the rig -----------------------------------------


def turned(from_along, to_along, to_right):
    """The turn that carries one direction onto another and the animal's right onto `to_right`."""

    def frame(along, right):
        fore = along / np.linalg.norm(along)
        side = right - np.dot(right, fore) * fore
        side = side / np.linalg.norm(side)
        return np.column_stack([fore, np.cross(side, fore), side])

    return frame(np.asarray(to_along, float), np.asarray(to_right, float)) @ frame(
        np.asarray(from_along, float), np.array([0.0, 0.0, 1.0])
    ).T


def pieces_of(path):
    """The published hulls by region: corners in metres and outward triangles."""
    found = {}
    with np.load(path) as arrays:
        for key in arrays.files:
            region, count, kind = key.split(".")
            found.setdefault(region, {}).setdefault(int(count), {})[kind] = arrays[key]
    return {
        region: [(listed[n]["points"], listed[n]["faces"]) for n in sorted(listed)]
        for region, listed in found.items()
    }


def placements(rig, where, skeleton, pieces, scale):
    """Where each published hull goes on a rig at rest: its bone, and its corners in the rig's space."""
    joints = {name: np.array(at, dtype=float) for name, at in skeleton["joints"].items()}
    ahead = 1.0 if skeleton["faces"] == "+x" else -1.0
    fore = np.array([ahead, 0.0, 0.0])
    line, far = where["line"], where["far"]
    out = []

    def put(name, bone, hull, at_s, at_m, from_along, to_along, right=RIGHT):
        corners, faces = hull
        turn = turned(from_along, to_along, right)
        out.append(
            {
                "name": name,
                "bone": bone,
                "points": at_m + (corners - at_s) @ turn.T / scale,
                "faces": faces,
                "fore": turn @ fore,
                "right": turn @ np.array([0.0, 0.0, 1.0]),
            }
        )

    def nearest_bone(candidates, point):
        return min(
            candidates,
            key=lambda name: float(
                np.linalg.norm((head_of(rig, name) + tail_of(rig, name)) / 2 - point)
            ),
        )

    def on_the_line(region, from_joint, from_place, candidates):
        """Each hull of a region set along the back by how far it lies from a joint."""
        for count, hull in enumerate(pieces.get(region, []), start=1):
            low, high = hull[0].min(axis=0), hull[0].max(axis=0)
            ends = sorted(ahead * (x - from_joint[0]) for x in (low[0], high[0]))
            a, b = (place_at(line, far, from_place + end / scale) for end in ends)
            middle = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, 0.0])
            at_m = (a + b) / 2
            put(f"{region} {count}", nearest_bone(candidates, at_m), hull, middle, at_m, fore, b - a)

    # The trunk: its hip on the rig's hips and its shoulder towards the rig's.
    flat = np.array([1.0, 1.0, 0.0])
    for count, hull in enumerate(pieces.get("Torso", []), start=1):
        put(
            f"Torso {count}",
            PELVIS,
            hull,
            joints["hip"] * flat,
            where["hip"],
            (joints["shoulder"] - joints["hip"]) * flat,
            where["shoulder"] - where["hip"],
        )
    on_the_line("Neck", joints["shoulder"], where["at_shoulder"], where["spine"][:-1])
    on_the_line("Tail", joints["hip"], where["at_hip"], TAIL)

    down = np.array([0.0, -1.0, 0.0])
    mirror = np.array([1.0, 1.0, -1.0])
    limbs = [
        ("Thigh", "hip", *LIMB["thigh"]),
        ("Shank", "knee", *LIMB["shank"]),
        ("MT", "ankle", *LIMB["metatarsus"]),
        ("Humeral", "shoulder", *LIMB["upper_arm"]),
        ("Forearm", "elbow", *LIMB["forearm"]),
    ]
    for side in SIDES:
        # The skeleton gives the right limbs. The left are their mirror image.
        flip = mirror if side == "L" else np.ones(3)

        def sided(hull, flip=flip, side=side):
            return hull[0] * flip, (hull[1][:, ::-1] if side == "L" else hull[1])

        for region, joint, bone, following in limbs:
            if joint not in joints:
                continue
            top = head_of(rig, f"{bone}.{side}")
            for count, hull in enumerate(pieces.get(region, []), start=1):
                put(f"{region} {count} {side}", f"{bone}.{side}", sided(hull), joints[joint] * flip, top, down, head_of(rig, f"{following}.{side}") - top)
        if "wrist" in joints:
            top = head_of(rig, f"{LONG_FINGER[0]}.{side}")
            tip = tail_of(rig, f"{LONG_FINGER[-1]}.{side}")
            for count, hull in enumerate(pieces.get("Hand", []), start=1):
                put(f"Hand {count} {side}", f"{LONG_FINGER[0]}.{side}", sided(hull), joints["wrist"] * flip, top, down, tip - top)
        # The toes: the shortest hull is the first toe, the rest count outward.
        toes = pieces.get("Pes", [])
        if toes:
            short = min(range(len(toes)), key=lambda i: float(np.ptp(toes[i][0][:, 1])))
            rest = sorted((i for i in range(len(toes)) if i != short), key=lambda i: abs(float(toes[i][0][:, 2].mean())))
            for digit, own in zip(("I", "II", "III", "IV"), [short, *rest], strict=False):
                chain = sorted(b.name for b in rig.data.bones if b.name.startswith(f"DEF-toe.{digit}.") and b.name.endswith(f".{side}"))
                if not chain:
                    continue
                low, high = toes[own][0].min(axis=0), toes[own][0].max(axis=0)
                top_s = np.array([(low[0] + high[0]) / 2, high[1], (low[2] + high[2]) / 2]) * flip
                top = head_of(rig, chain[0])
                put(f"Pes {digit} {side}", chain[0], sided(toes[own]), top_s, top, down, tail_of(rig, chain[-1]) - top)
    return out


def tree_of(skin):
    points = stored(skin)
    return BVHTree.FromPolygons(
        [tuple(point) for point in points],
        [tuple(face.vertices) for face in skin.data.polygons],
    )


# Three ways to look out of a skin, none of them along an edge of it.
WAYS = ((0.1234, 0.4567, 0.8809), (-0.8121, 0.2957, -0.5031), (0.4023, -0.8764, 0.2649))


def within(tree, point, way):
    """Whether a ray from a point says that it lies inside a closed skin.

    The ray counts the skin it leaves through, less the skin it enters
    through. Counting every crossing alike would call a point outside where
    two parts of the skin overlap, as a calf overlaps a thigh behind a bent
    knee.
    """
    start, crossings, deep = Vector(point), 0, 0
    while crossings < 200:
        hit = tree.ray_cast(start, way)
        if hit[0] is None:
            break
        crossings += 1
        deep += 1 if hit[1].dot(way) > 0 else -1
        start = hit[0] + way * 1e-5
    return deep > 0


def proud(tree, points):
    """How far each of some points stands outside a closed skin. Nothing for a point inside.

    One ray can graze an edge of the skin and miscount, which would put a
    point deep inside the animal far outside it. A point that the first ray
    calls outside is outside only if one of two more agrees.
    """
    ways = [Vector(way).normalized() for way in WAYS]
    out = np.zeros(len(points))
    for at, point in enumerate(points):
        if within(tree, point, ways[0]) or all(within(tree, point, way) for way in ways[1:]):
            continue
        out[at] = tree.find_nearest(Vector(point))[3]
    return out


def outside(tree, points):
    """The share of some points that lie outside a closed skin, and the farthest of them from it."""
    out = proud(tree, points)
    return float((out > 0).mean()), float(out.max())


def seated(tree, points, fore, up, start):
    """Slide a hull fore, aft, up and down until as little of it as possible stands outside the skin.

    `points` is the hull before it is slid and `start` a first guess.
    Returns how far it is slid along `fore` and along `up`.
    """
    some = points[:: max(1, len(points) // 250)]

    def cost(move):
        return float((proud(tree, some + move[0] * fore + move[1] * up) ** 2).sum())

    move, least = list(start), cost(start)
    step = 0.02 * float(np.ptp(points, axis=0).max())
    for _ in range(7):
        while True:
            tries = [
                [move[0] + a * step, move[1] + b * step]
                for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
            ]
            found = [cost(trial) for trial in tries]
            best = int(np.argmin(found))
            if found[best] >= least:
                break
            move, least = tries[best], found[best]
        step /= 2
    return move


def hang(rig, placed, group):
    """Draw each hull and fix it to its bone. The rig must be at rest."""
    made = []
    for hull in placed:
        mesh = bpy.data.meshes.new(hull["name"])
        mesh.from_pydata(hull["points"].tolist(), [], hull["faces"].tolist())
        mesh.update()
        thing = bpy.data.objects.new(hull["name"], mesh)
        group.objects.link(thing)
        thing.parent, thing.parent_type, thing.parent_bone = rig, "BONE", hull["bone"]
        thing.color = BONE
        made.append(thing)
    bpy.context.view_layer.update()
    for thing in made:
        thing.matrix_world = rig.matrix_world.copy()
    bpy.context.view_layer.update()
    return made


def bones_on(family, where, skeleton, pieces, scale, group, bones, shares):
    """Set the published hulls on an animal at rest and say how much of each is outside its skin."""
    rig, skin = family[0], family[1]
    at_rest(rig)
    tree = tree_of(skin)
    placed = placements(rig, where, skeleton, pieces, scale)
    report = {}
    for hull in placed:
        share, far = outside(tree, hull["points"])
        report[hull["name"]] = {"outside_share": share, "farthest_outside_m": far * scale}
    # The rig's joint says little about where a skull sits in a head. So the
    # skull is laid along the head bone and slid to where the least of it
    # stands outside the skin, starting where it fits the head's outline best.
    corners, faces = pieces["Head"][0]
    skull = skull_of(skeleton, corners, scale)
    turn = axes_of(rig, HEAD)
    start = head_of(rig, HEAD) + skull @ turn.T
    alone = head_skin(rig, skin, bones, shares)
    *first, room = maths.settle(skull, *outline_of(alone), mid_plane(alone))
    forward, raised = seated(tree, start, turn[:, 1], turn[:, 2], first)
    points = start + forward * turn[:, 1] + raised * turn[:, 2]
    placed.append({"name": "Head 1", "bone": HEAD, "points": points, "faces": faces})
    share, far = outside(tree, points)
    report["Head 1"] = {
        "outside_share": share,
        "farthest_outside_m": far * scale,
        # Nothing to spare is written as nothing, not as rounding noise.
        "room_inside_outline_m": 0.0 if abs(room) < SAME else -room * scale,
        "slid_forward_m": forward * scale,
        "raised_m": raised * scale,
    }
    return hang(rig, placed, group), report


# --- pictures ---------------------------------------------------------------


class Studio:
    """One camera that looks at either animal from the same place beside it."""

    def __init__(self, scene, wide, centre, group):
        self.scene, self.wide, self.centre = scene, wide, Vector(centre)
        self.group = group
        self.eye = bpy.data.objects.new("View", bpy.data.cameras.new("View"))
        group.objects.link(self.eye)
        self.eye.data.type, self.eye.data.ortho_scale = "ORTHO", wide
        self.eye.data.clip_start, self.eye.data.clip_end = 0.05, 20 * wide
        scene.camera = self.eye
        self.overlay = bpy.data.objects.new("View · words", None)
        group.objects.link(self.overlay)
        self.overlay.parent = self.eye
        scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
        scene.render.resolution_percentage = 100
        scene.render.engine = "BLENDER_WORKBENCH"
        shading = scene.display.shading
        shading.light, shading.show_shadows, shading.show_cavity = "STUDIO", False, True
        scene.world = bpy.data.worlds.new("Paper")
        scene.world.color = PAPER
        scene.view_settings.view_transform = "Standard"
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        self.ink = bpy.data.materials.new("Ink")
        self.ink.diffuse_color = INK
        high, edge = wide * HEIGHT / WIDTH, 0.02 * wide
        self.title = self.words("", -wide / 2 + edge, high / 2 - edge - 0.024 * wide, 0.024 * wide)
        self.caption = self.words("", -wide / 2 + edge, -high / 2 + 0.042 * wide, 0.019 * wide)
        self.credit = self.words(CREDIT, -wide / 2 + edge, -high / 2 + 0.016 * wide, 0.0105 * wide)

    def words(self, text, x, y, size):
        curve = bpy.data.curves.new("Words", "FONT")
        curve.body, curve.size = text, size
        curve.materials.append(self.ink)
        thing = bpy.data.objects.new("Words", curve)
        self.group.objects.link(thing)
        thing.parent = self.overlay
        thing.location, thing.color = (x, y, -1.0), INK
        return thing

    def look(self, stand, round_=0.0, tilt=0.0, above=False, zoom=1.0, focus=None):
        """Stand beside an animal, `round_` of a turn about it, looking down by `tilt`.

        `zoom` below one comes closer, on `focus` where one is given: a
        place measured from where the animal stands.
        """
        self.eye.data.ortho_scale = self.wide * zoom
        self.overlay.scale = (zoom, zoom, zoom)
        centre = self.centre if focus is None else Vector(focus)
        if above:
            right, up, back = Vector((0, 1, 0)), Vector((-1, 0, 0)), Vector((0, 0, 1))
        else:
            flat = Vector((math.cos(round_), math.sin(round_), 0.0))
            right = Vector((-math.sin(round_), math.cos(round_), 0.0))
            back = flat * math.cos(tilt) + Vector((0, 0, 1)) * math.sin(tilt)
            up = Vector((0, 0, 1)) * math.cos(tilt) - flat * math.sin(tilt)
        turn = Matrix((right, up, back)).transposed().to_4x4()
        self.eye.matrix_world = Matrix.Translation(stand + centre + back * 4 * self.wide) @ turn

    def draw(self, path):
        self.scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)


def stacked(paths, out):
    """One picture of several of the same width, the first on top."""
    rows = []
    for path in paths:
        image = bpy.data.images.load(str(path))
        wide, high = image.size
        pixels = np.empty(wide * high * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        rows.append(pixels.reshape(high, wide, 4))
        bpy.data.images.remove(image)
    # A picture's rows run upward, so the first picture goes last.
    whole = np.concatenate(rows[::-1], axis=0)
    made = bpy.data.images.new("Stacked", whole.shape[1], whole.shape[0])
    made.pixels.foreach_set(whole.ravel())
    made.file_format = "WEBP"
    made.save(filepath=str(out), quality=86)
    bpy.data.images.remove(made)


def tidy(value):
    """Numbers to five figures, so a saved table reads the same on any machine's last digit."""
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [tidy(item) for item in value]
    if isinstance(value, float):
        return float(f"{value:.5g}")
    return value


def differing(found, saved, where=""):
    """Where two tables of numbers disagree by more than a small share."""
    if isinstance(saved, dict) and isinstance(found, dict):
        out = []
        for key in sorted(set(found) | set(saved)):
            if key not in found or key not in saved:
                out.append(f"{where}{key}: in one table only")
            else:
                out += differing(found[key], saved[key], f"{where}{key} · ")
        return out
    if isinstance(saved, list) and isinstance(found, list) and len(saved) == len(found):
        out = []
        for at, (a, b) in enumerate(zip(found, saved, strict=True)):
            out += differing(a, b, f"{where}{at} · ")
        return out
    if isinstance(saved, int | float) and isinstance(found, int | float):
        near = abs(found - saved) <= VERIFY * max(abs(saved), 1e-3)
        return [] if near else [f"{where[:-3]}: {found:.6g}, saved {saved:.6g}"]
    return [] if found == saved else [f"{where[:-3]}: {found!r}, saved {saved!r}"]


def summary(report):
    """By region: the largest share of a hull outside the skin and the farthest any reaches."""
    out = {}
    for name, found in report.items():
        held = out.setdefault(name.split()[0], {"outside_share": 0.0, "farthest_outside_m": 0.0})
        for key in held:
            held[key] = max(held[key], found[key])
    return out


def main():
    args = arguments()
    skeleton = json.loads(args.skeleton.read_text(encoding="utf-8"))
    wanted = skeleton["lengths"]
    bpy.ops.wm.open_mainfile(filepath=str(MASTER), use_scripts=False)
    scene = bpy.context.scene
    rig, skin = bpy.data.objects[RIG], bpy.data.objects[SKIN]
    original = [rig, skin] + [
        thing for thing in bpy.data.objects if thing.parent == rig and thing is not skin
    ]
    for thing in bpy.data.objects:
        if thing not in original:
            # A helper the artist left in the file.
            thing.hide_render = True
    clips = [bpy.data.actions[name] for name in CLIPS]
    at_rest(rig)
    bones = ordered(rig)
    shares = weights(skin, bones)

    before, where_before = measure(rig, skin, bones, shares)
    found = maths.factors(before, wanted)
    scale = found["scale"]
    saved = args.out / "refit.json"
    by_box, pieces, skull = found["head"], None, None
    head_by = "the box round the skull's hull, for want of the hull itself"
    if args.hulls:
        pieces = pieces_of(args.hulls)
        skull = skull_of(skeleton, pieces["Head"][0][0], scale)
        found["head"] = least_head(skull, head_skin(rig, skin, bones, shares))
        head_by = "the skull's hull inside the outline of the head's skin"
    elif saved.exists():
        was = json.loads(saved.read_text(encoding="utf-8"))
        found["head"], head_by = was["factor"]["head"], was["head_fitted_by"]
    changed = copy_of(original, scene)
    wanted_rig = plan(changed[0], found)
    refit(changed, wanted_rig)
    after, where_after = measure(changed[0], changed[1], bones, shares)

    # The refitted lengths are the skeleton's.
    missed = maths.off(
        {name: after[name] for name in ("trunk", "neck", "tail", *found) if name in after},
        wanted,
        scale,
    )
    worst = max(missed, key=lambda name: abs(missed[name]))
    if abs(missed[worst]) > CLOSE:
        fail(f"the {worst} is {missed[worst]:+.2%} off the skeleton's after the refit")
    head_fit = after["head_length"] / before["head_length"] / found["head"]
    if skull is not None:
        # The refitted head is the smallest that holds the skull: no smaller would do.
        head_fit = least_head(skull, head_skin(changed[0], changed[1], bones, shares))
    if abs(head_fit - 1) > CLOSE:
        fail(f"the refitted head is {head_fit - 1:+.2%} off the size it was to have")
    # The skin the rig draws at rest is the skin that was stored.
    drift = float(np.abs(drawn(changed[1]) - stored(changed[1])).max())
    if drift > SAME:
        fail(f"the refitted skin moves {drift:.2e} file units when the rig draws it at rest")
    print(
        f"refit: one file unit is {scale:.3f} m; {len(missed)} lengths within"
        f" {abs(missed[worst]):.2%} of the skeleton's; no bone turned; skin at rest"
        f" within {drift:.1e}"
    )

    volumes = {
        "original": volume(skin, stored(skin)) * scale**3,
        "refit": volume(changed[1], stored(changed[1])) * scale**3,
    }

    groups = {}
    for key, family in (("original", original), ("refit", changed)):
        groups[key] = bpy.data.collections.new(TITLES[key])
        scene.collection.children.link(groups[key])
        for thing in family:
            for held in list(thing.users_collection):
                held.objects.unlink(thing)
            groups[key].objects.link(thing)

    # The published bones, set on both rigs while they are at rest.
    bones_report, hulls = {}, {}
    if pieces:
        for key, family, where in (
            ("original", original, where_before),
            ("refit", changed, where_after),
        ):
            group = bpy.data.collections.new(f"Bones · published hulls · {key}")
            scene.collection.children.link(group)
            hulls[key], report = bones_on(
                family, where, skeleton, pieces, scale, group, bones, shares
            )
            bones_report[key] = {"by_region": summary(report), "by_hull": report}
            far = max(report, key=lambda name: report[name]["farthest_outside_m"])
            print(
                f"refit: bones on the {key}: farthest outside the skin is {far},"
                f" {report[far]['farthest_outside_m']:.2f} m"
            )

    # Clips for the refitted animal, with the pelvis moved to keep its feet down.
    feet = {side: owned(bones, shares, ("DEF-toe.",), f".{side}") for side in SIDES}
    ground, played = {}, {}
    for clip in clips:
        copy, gaps = grounded(scene, original, changed, clip, wanted_rig["even"])
        played[clip.name] = copy
        low_a, low_b, hanging = footing(scene, original, changed, clip, feet)
        apart = maths.followed(low_a, low_b)
        if apart > ON_THE_GROUND:
            fail(
                f"in {clip.name} the refitted animal's lowest point is"
                f" {apart * scale * 1000:.1f} mm from the original's"
            )
        middle = round(sum(clip.frame_range) / 2)
        turned_by = same_angles(scene, original, changed, clip, middle)
        if turned_by > SAME:
            fail(f"in {clip.name} a bone of the refit is turned {turned_by:.1e} from the original's")
        ground[clip.name] = {
            "pelvis_raised_m": {"least": min(gaps) * scale, "most": max(gaps) * scale},
            "lowest_points_apart_m": apart * scale,
            "planted_foot_left_hanging_m": hanging * scale,
        }
        print(
            f"refit: {clip.name}: pelvis raised {min(gaps) * scale:+.3f} to"
            f" {max(gaps) * scale:+.3f} m; a planted foot is left up to"
            f" {hanging * scale * 100:.1f} cm off the ground"
        )

    # Both animals in metres, a little apart.
    stands = {}
    for key, family, x in (("original", original, -APART), ("refit", changed, APART)):
        stand = bpy.data.objects.new(f"Stand · {key}", None)
        groups[key].objects.link(stand)
        stand.location, stand.scale = (x, 0.0, 0.0), (scale,) * 3
        family[0].parent = stand
        stands[key] = Vector((x, 0.0, 0.0))
    play(original[0], clips[0])
    play(changed[0], played[clips[0].name])
    scene.frame_start, scene.frame_end = (round(v) for v in clips[0].frame_range)
    scene.frame_set(0)
    bpy.context.view_layer.update()

    listed = [name for name in before if name not in ("neck_bones", "neck_before", "tail_bones", "tail_before")]
    numbers = {
        "about": {
            "units": "metres and cubic metres, at the scale that makes the model's trunk as long as the skeleton's",
            "factor": "how many times longer the part was made: the head, toes and hand evenly in every direction, the rest along the line to the next joint",
            "head": "the smallest head whose outline still holds the hull round the skull's bones, laid along the line from the head's joint to the tip of the snout, with no allowance for skin. head_factor_by_box is what matching the two boxes alone would give, which leaves the skull sticking out of the cheeks",
            "room_inside_outline_m": "how far inside the outline of the head's skin the skull's hull lies where it fits best. Negative: it sticks out by that much",
            "neck_girth": "how wide each neck bone's skin was left, from the body to the head. This study's choice, so the skin stays continuous at the smaller head",
            "whole": "snout to tail tip along the body in the stored pose, in which the neck and tail curve",
            "widths": "not fitted. hip_apart and shoulder_apart are between the two joints; trunk_width and trunk_depth are the skin's between the hips and shoulders against the box round the trunk's bone hull",
            "outside_share": "the share of a bone hull's corners that lie outside the skin at rest. The mouth is open in the stored pose and the skull's hull spans the gap between the jaws, so some of it is always outside there",
            "planted_foot_left_hanging_m": "the most a foot that the original has on the ground is left above it",
        },
        "version": VERSION,
        "source": {
            "model": str(MASTER.relative_to(ROOT)),
            "model_sha256": hashlib.sha256(MASTER.read_bytes()).hexdigest(),
            "skeleton": skeleton["source"],
            "skeleton_animal": skeleton["animal"],
        },
        "metres_for_one_file_unit": scale,
        "skeleton_m": dict(wanted),
        "skeleton_widths_m": skeleton.get("widths", {}),
        "original_m": {name: before[name] * scale for name in listed},
        "refit_m": {name: after[name] * scale for name in listed},
        "factor": {name: found[name] for name in found if name != "scale"},
        "head_fitted_by": head_by,
        "head_factor_by_box": by_box,
        "neck_girth": wanted_rig["girths"],
        "skin_volume_m3": volumes,
        "ground": ground,
        "bones": bones_report,
    }
    numbers = tidy(numbers)
    if args.verify:
        was = json.loads(saved.read_text(encoding="utf-8"))
        if not args.hulls:
            was["bones"] = numbers["bones"]
        wrong = differing(numbers, was)
        if wrong:
            fail("the numbers differ from the saved ones:\n  " + "\n  ".join(wrong[:20]))
        print(f"refit: the numbers agree with {saved.name}")
        if args.no_views and not args.film:
            return
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")

    # A studio that frames both animals the same way.
    studio_group = bpy.data.collections.new("Studio")
    scene.collection.children.link(studio_group)
    reach = [stored(family[1])[:, 1] * scale for family in (original, changed)]
    fore_most = min(float(ys.min()) for ys in reach)
    aft_most = max(float(ys.max()) for ys in reach)
    wide = (aft_most - fore_most) / 0.92
    studio = Studio(scene, wide, (0.0, (fore_most + aft_most) / 2, 0.18 * wide), studio_group)
    skins = {"original": original[1:], "refit": changed[1:]}

    def show(key, bones_too):
        """One animal alone: painted, or as a ghost with its bones."""
        for other in ("original", "refit"):
            groups[other].hide_render = other != key
            for thing in hulls.get(other, []):
                thing.hide_render = not (bones_too and other == key)
        scene.display.shading.color_type = "OBJECT" if bones_too else "TEXTURE"
        for thing in skins[key]:
            thing.color = GHOST if bones_too else (1.0, 1.0, 1.0, 1.0)
        studio.title.data.body = TITLES[key]
        # The stacked picture carries the caption and the credit once, at its foot.
        studio.caption.hide_render = studio.credit.hide_render = key == "original"

    def pose(clip, frame):
        play(original[0], clip)
        play(changed[0], played[clip.name])
        scene.frame_set(frame)

    made = args.build
    made.mkdir(parents=True, exist_ok=True)
    idle, walk = clips[0], clips[1]
    if not args.no_views:
        scratch = made / "views"
        scratch.mkdir(parents=True, exist_ok=True)
        views = [
            ("side", idle, 0, {}, False, "Standing · from the left"),
            ("walk", walk, 18, {}, False, "Walking · the artist's joint angles on both"),
            ("quarter", idle, 0, {"round_": math.radians(-38), "tilt": TILT}, False, "Standing · from the front and left"),
        ]
        if hulls:
            views += [
                ("side-bones", idle, 0, {}, True, "Published bone hulls set on each rig"),
                ("above-bones", idle, 0, {"above": True}, True, "Published bone hulls · from above"),
                ("walk-bones", walk, 18, {}, True, "Walking · each hull rides one bone of the rig"),
            ]
        for name, clip, frame, angle, bones_too, caption in views:
            pose(clip, frame)
            studio.caption.data.body = caption
            halves = []
            for key in ("original", "refit"):
                show(key, bones_too)
                studio.look(stands[key], **angle)
                halves.append(scratch / f"{name}-{key}.png")
                studio.draw(halves[-1])
            stacked(halves, (scratch if args.verify else args.out) / f"{name}.webp")
        print(f"refit: {len(views)} pictures")

    if args.film:
        film(args, scene, studio, show, pose, stands, idle, walk, bool(hulls), made)

    # Leave the study with both animals showing and painted.
    show("refit", False)
    for key, group in groups.items():
        group.hide_render = False
        for thing in hulls.get(key, []):
            thing.hide_render = False
    studio.caption.hide_render = studio.credit.hide_render = False
    pose(idle, 0)
    studio.look(stands["refit"])
    notes = bpy.data.texts.new("Read me · refit")
    notes.write(
        "\n".join(
            [
                "Two copies of the licensed adult, both in metres.",
                f"'{TITLES['original']}' is unchanged. '{TITLES['refit']}' has every",
                "segment of its rig made as long as one published skeleton's.",
                "How thick each part is, how far apart the hips and shoulders are",
                "and every joint angle are the artist's. The neck is narrowed",
                "towards the head, which is this study's choice. In the refitted",
                "clips the pelvis is moved up and down so the feet stay on the ground.",
                "",
                "The Action Editor holds each clip twice: the artist's, and one",
                "ending in 'refit' for the refitted animal.",
                "",
                "Model by AnimalAnimator.com, CC BY 4.0. Bone hulls adapted from",
                "Dempsey (2025), Dinosaur Convex Hull Volumes, Figshare 27283401",
                "version 2, CC BY 4.0. No specialist has reviewed this study.",
            ]
        )
        + "\n"
    )
    if args.verify:
        # A check leaves the built study as it was.
        return
    kept = {key: (family[0].name, family[1].name) for key, family in (("original", original), ("refit", changed))}
    lengths = {key: float(np.ptp(stored(bpy.data.objects[names[1]])[:, 1])) for key, names in kept.items()}
    path = (made / "adult-refit.blend").resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    reopened(path, kept, lengths, len(bones), [f"{clip.name} · refit" for clip in clips], bool(hulls))
    print(f"refit: study saved as {made / 'adult-refit.blend'} and reopened")


def reopened(path, kept, lengths, count, clips, with_bones, titles=None):
    """Open the saved study again and check that it holds what was built."""
    titles = titles or TITLES
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    for key, (rig_name, skin_name) in kept.items():
        rig, skin = bpy.data.objects.get(rig_name), bpy.data.objects.get(skin_name)
        if rig is None or skin is None:
            fail(f"the saved study has lost the {key} animal")
        if len(rig.data.bones) != count:
            fail(f"the saved {key} rig has {len(rig.data.bones)} bones, not {count}")
        if titles[key] not in [group.name for group in rig.users_collection]:
            fail(f"the saved {key} rig is not in the collection '{titles[key]}'")
        long = float(np.ptp(stored(skin)[:, 1]))
        if abs(long - lengths[key]) > SAME:
            fail(f"the saved {key} skin is {long:.6f} file units long, not {lengths[key]:.6f}")
    missing = [name for name in clips if name not in bpy.data.actions]
    if missing:
        fail(f"the saved study has lost the clips {missing}")
    if with_bones and not any(thing.name.startswith("Head 1") for thing in bpy.data.objects):
        fail("the saved study has lost the bone hulls")


def film(args, scene, studio, show, pose, stands, idle, walk, with_bones, made):
    """The walk and a turn, the original above the refit, as frames and an MP4."""
    out = made / "film"
    loop = round(walk.frame_range[1] - walk.frame_range[0])
    turn = 6 * FPS

    def eased(part):
        return part * part * (3 - 2 * part)

    # What is drawn: caption, clip, frame of it, whether bones show, how far round.
    steps = [("Walking · the artist's joint angles on both", walk, own % loop, False, 0.0) for own in range(2 * loop)]
    steps += [("Standing · seen from all round", idle, 0, False, eased(own / (turn - 1))) for own in range(turn)]
    if with_bones:
        steps += [("Published bone hulls set on each rig", walk, own % loop, True, 0.0) for own in range(loop)]
        steps += [("Published bone hulls · seen from all round", idle, 0, True, eased(own / (turn - 1))) for own in range(turn)]
    kept = steps[:: args.every]
    frames = {key: out / key for key in ("original", "refit")}
    if not args.no_frames:
        for folder in frames.values():
            folder.mkdir(parents=True, exist_ok=True)
    done = {}
    for count, (caption, clip, frame, bones_too, round_) in enumerate(kept, start=1):
        same = (clip.name, frame, bones_too, round(round_, 6))
        pose(clip, frame)
        studio.caption.data.body = caption
        rise = eased(min(1.0, 4 * round_, 4 * (1 - round_))) if 0 < round_ < 1 else 0.0
        for key in ("original", "refit"):
            if args.no_frames:
                continue
            path = frames[key] / f"{count:04d}.png"
            if same in done:
                # The second time round the walk is the first time's pictures.
                shutil.copyfile(frames[key] / f"{done[same]:04d}.png", path)
                continue
            show(key, bones_too)
            studio.look(stands[key], round_=2 * math.pi * round_, tilt=TILT * rise)
            studio.draw(path)
        done.setdefault(same, count)
    seconds = len(steps) / FPS
    if args.no_frames:
        print(f"refit: film set up and not drawn: {len(kept)} frames, {seconds:.1f} seconds")
        return
    movie = out / "tyrannosaurus-refit.mp4"
    rate = f"{FPS}/{args.every}"
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y",
            "-framerate", rate, "-i", str(frames["original"] / "%04d.png"),
            "-framerate", rate, "-i", str(frames["refit"] / "%04d.png"),
            "-filter_complex", "[0:v][1:v]vstack=inputs=2",
            "-frames:v", str(len(kept)),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20",
            str(movie),
        ],
        check=True,
    )
    print(f"refit: film {movie} · {len(kept)} frames, {seconds:.1f} seconds")


if __name__ == "__main__":
    main()
