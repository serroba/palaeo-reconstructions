"""Bring a copy of the refitted adult's skin towards its bones until it holds the published volumes.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_wrap.py

`rex_body.py` narrowed a copy of the adult with one factor for a whole
trunk or a whole limb segment. A factor cannot change a shape, and it
left the animal holding much more than the volumes estimated from its
bones. This opens the study that tool built and adds one more animal: a
copy of its last one, whose skin is moved towards the bones under it.

The move is Blender's own Shrinkwrap modifier: each point of the skin
goes to the nearest point of a solid. It is set to keep a point that is
already inside the solid where it is, so skin is never pushed outward,
and it is weighted by how much of each point the region's bones hold in
the artist's skinning. Each move is kept as a shape key. A key's value is
how far along its move the skin is taken: at nothing the skin is the
second refit's, at one it lies on the solid.

Limbs. The solid for a thigh, shank, metatarsus, upper arm or forearm is
the published hull of its own bones. One value for both sides is found at
which the skin between the segment's two joints holds the volume estimated
from those bones.

Spine. The skin of the pelvis, back, shoulder blades and neck goes towards
one envelope: the published hulls of the head, neck, trunk and tail, each
joined to the next by the smallest convex solid that holds both, made
into one closed surface by Blender's Remesh. One value is found at which
the whole skin holds the volume estimated for the whole body. The head,
the tail, the hands and the feet are left as they were.

A value stops at one: the skin is not taken past its bones. Where a
volume asks for more, the numbers say by how much it is missed. Skin
that the animal stands on in any frame of any clip is left where it is,
so every foot meets the ground as it did.

The run fails if a fitted volume misses what it was fitted to while its
value was free, if Blender's own mix of the keys is not the skin the
arithmetic gives, if a point no region holds has moved, if the skin
holds more than it did, or if a foot that the second refit has on the
ground leaves it in any frame of any clip.

The study is opened and never saved over. The new one goes under `build/`.
`--verify` compares the numbers with the saved ones and writes nothing
beside the review page. `--no-views` draws no pictures. `--film` draws the
walk and a turn for a phone and needs ffmpeg; `--every 6` draws one frame
in six and `--no-frames` sets every frame up without drawing any.
`--self-test` wraps a made-up ball round a made-up box and needs no study.
"""

import argparse
import hashlib
import json
import math
import sys
from itertools import pairwise
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_body_maths as body
import refit_wrap_maths as wrap
import rex_body as second
import rex_refit as base

VERSION = "refit-v3"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
STUDY = second.BUILD / "adult-body.blend"
SECOND = second.REVIEW / "refit.json"
KEYS = ("body", "wrap")
TITLES = {"body": second.TITLES["body"], "wrap": "Skin brought towards its bones"}
BONES = {key: f"Bones · published hulls · {key}" for key in KEYS}
CREDIT = (
    "Model by AnimalAnimator.com, CC BY 4.0, lengths, widths and skin changed here ·"
    " bone hulls adapted from Dempsey (2025), CC BY 4.0 · not reviewed by a specialist"
)
# The bones whose skin goes towards the envelope round the spine.
SPINE = ("DEF-pelvis", "DEF-spine", "DEF-neck", "DEF-scapula")
# The published regions that envelope is drawn round, in any order.
ALONG = ("Head", "Neck", "Torso", "Tail")
# Metres. The size of the cells Remesh makes the envelope from.
VOXEL = 0.04
# A fitted volume may miss what it was fitted to by this share and no more.
NEAR = 1e-3
# Metres. Blender's mix of the keys and the arithmetic may differ by this.
SAME = 1e-4
# Metres. The lowest point of the animal, or of a foot on the ground, may leave the second refit's by this.
GROUNDED = 1e-3
# Metres. A point counts as moved when it goes farther than this.
MOVED = 0.01
PREFIX = "Towards the bones · "
MOVIE = "tyrannosaurus-wrap.mp4"


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the study rex_body.py built with its hulls")
    parser.add_argument("--numbers", type=Path, default=SECOND, help="the second refit's numbers")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and pictures")
    parser.add_argument("--build", type=Path, default=BUILD, help="the study and film")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="one frame in this many")
    parser.add_argument("--no-frames", action="store_true", help="set up, draw nothing")
    parser.add_argument("--self-test", action="store_true", help="wrap a made-up ball and stop")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def fail(message):
    raise SystemExit(f"wrap: {message}")


# --- solids to wrap round ---------------------------------------------------


def hull_of(points):
    """The smallest convex solid that holds some points, by Blender's own tool: corners and faces."""
    found = bmesh.new()
    for point in points:
        found.verts.new(point)
    made = bmesh.ops.convex_hull(found, input=found.verts, use_existing_faces=False)
    spare = {item for item in (*made["geom_interior"], *made["geom_unused"]) if isinstance(item, bmesh.types.BMVert)}
    bmesh.ops.delete(found, geom=list(spare), context="VERTS")
    found.verts.index_update()
    corners = [tuple(vertex.co) for vertex in found.verts]
    faces = [[vertex.index for vertex in face.verts] for face in found.faces]
    found.free()
    return corners, faces


def held(mesh):
    """What a mesh holds, and whether every edge of it has a face on each side."""
    found = bmesh.new()
    found.from_mesh(mesh)
    volume, closed = abs(found.calc_volume()), all(edge.is_manifold for edge in found.edges)
    found.free()
    return volume, closed


def envelope(shells, voxel, name, group):
    """One closed surface round a row of solids, each joined to the next by their convex hull.

    `shells` is the corners of each solid in the scene's space. They are
    put in order along the body, which runs along Y.
    """
    row = sorted(shells, key=lambda points: float(np.mean(points[:, 1])))
    joined = [np.vstack(pair) for pair in pairwise(row)] if len(row) > 1 else row
    corners, faces = [], []
    for points in joined:
        own, sides = hull_of(points)
        faces += [[len(corners) + corner for corner in side] for side in sides]
        corners += own
    rough = bpy.data.meshes.new(name)
    rough.from_pydata(corners, [], faces)
    rough.update()
    thing = bpy.data.objects.new(name, rough)
    group.objects.link(thing)
    bpy.context.view_layer.update()
    one = thing.modifiers.new("One surface", "REMESH")
    one.mode, one.voxel_size, one.use_smooth_shade = "VOXEL", voxel, True
    made = bpy.data.meshes.new_from_object(thing.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    thing.modifiers.clear()
    thing.data = made
    made.name = name
    bpy.data.meshes.remove(rough)
    volume, closed = held(made)
    if not closed or not len(made.vertices):
        fail(f"the {name.lower()} is not one closed surface")
    return thing, volume


# --- the move ---------------------------------------------------------------


def wrapped(skin, target, share, name):
    """Blender's Shrinkwrap of a skin onto a solid, kept as a shape key. Returns the key and every point's move.

    `share` is how much of the move each point takes. A point inside the
    solid stays where it is. The rig must be at rest and every other key
    at nothing, or the key made here would hold their moves too.
    """
    mask = skin.vertex_groups.new(name=name)
    for at in np.flatnonzero(share > 0):
        mask.add([int(at)], float(share[at]), "REPLACE")
    with bpy.context.temp_override(object=skin, active_object=skin, selected_objects=[skin]):
        if skin.data.shape_keys is None:
            bpy.ops.object.shape_key_add(from_mix=False)
        modifier = skin.modifiers.new(name, "SHRINKWRAP")
        modifier.target, modifier.vertex_group = target, mask.name
        modifier.wrap_method, modifier.wrap_mode = "NEAREST_SURFACEPOINT", "INSIDE"
        bpy.ops.object.modifier_move_to_index(modifier=modifier.name, index=0)
        bpy.ops.object.modifier_apply_as_shapekey(keep_modifier=False, modifier=modifier.name)
    blocks = skin.data.shape_keys.key_blocks
    key = blocks[-1]
    key.name = name
    return key, keyed(key) - keyed(blocks[0])


def keyed(key):
    points = np.empty(len(key.data) * 3)
    key.data.foreach_get("co", points)
    return points.reshape(-1, 3)


def tree_of(points, skin):
    return BVHTree.FromPolygons([tuple(point) for point in points], [tuple(face.vertices) for face in skin.data.polygons])


def in_space_of(thing, other):
    """A mesh's stored points in another object's space."""
    turn = np.array(other.matrix_world.inverted() @ thing.matrix_world)
    return base.stored(thing) @ turn[:3, :3].T + turn[:3, 3]


def turned_over(faces, before, after):
    """How many triangles face the other way after a move."""

    def normals(points):
        a, b, c = (points[faces[:, corner]] for corner in range(3))
        return np.cross(b - a, c - a)

    return int(((normals(before) * normals(after)).sum(axis=1) < 0).sum())


def stood_on(scene, rig, skin, clips, planted):
    """The points of a skin that come within `planted` of the animal's lowest point in any frame of any clip."""
    found = np.zeros(len(skin.data.vertices), dtype=bool)
    for clip in clips:
        base.play(rig, clip)
        start, end = (round(value) for value in clip.frame_range)
        for frame in range(start, max(end, start + 1)):
            scene.frame_set(frame)
            high = base.drawn(skin)[:, 2]
            found |= high - high.min() <= planted
    return found


def footing(scene, control, changed, clip, feet, planted):
    """Over a clip: how far the two animals' lowest points part, and how far a planted foot is left hanging.

    A foot is planted when the control has its lowest point within
    `planted` of the animal's own lowest point.
    """
    start, end = (round(value) for value in clip.frame_range)
    apart, hanging = 0.0, 0.0
    for frame in range(start, max(end, start + 1)):
        scene.frame_set(frame)
        a, b = base.drawn(control), base.drawn(changed)
        low_a, low_b = float(a[:, 2].min()), float(b[:, 2].min())
        apart = max(apart, abs(low_a - low_b))
        for mine in feet.values():
            was, now = float(a[mine, 2].min()) - low_a, float(b[mine, 2].min()) - low_b
            if was <= planted:
                hanging = max(hanging, now - was)
    return apart, hanging


# --- a check that needs no study --------------------------------------------


def self_test():
    """Wrap a made-up ball round a made-up box and check every step this tool leaves to Blender."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    group = bpy.context.scene.collection

    def solid(name, make, **how):
        found = bmesh.new()
        make(found, **how)
        bmesh.ops.triangulate(found, faces=found.faces)
        mesh = bpy.data.meshes.new(name)
        found.to_mesh(mesh)
        found.free()
        thing = bpy.data.objects.new(name, mesh)
        group.objects.link(thing)
        return thing

    ball = solid("Skin", bmesh.ops.create_uvsphere, u_segments=48, v_segments=24, radius=1.0)
    box = solid("Bone", bmesh.ops.create_cube, size=0.8)
    bpy.context.view_layer.update()
    rest = base.stored(ball)
    faces = second.triangles(ball.data)
    upper = (rest[:, 2] > 0).astype(float)
    key, move = wrapped(ball, box, upper, PREFIX + "upper half")
    if np.abs(move[upper == 0]).max() > 0:
        fail("self-test: a point outside the group moved")
    on_box = np.abs(np.abs(rest + move)[upper == 1].max(axis=1) - 0.4).max()
    if on_box > 1e-5:
        fail(f"self-test: a wrapped point is {on_box:.2e} off the box")
    full = wrap.enclosed(rest, faces)
    wanted = 0.75 * full
    amount = wrap.reached(lambda value: wrap.enclosed(rest + value * move, faces), wanted)
    found = wrap.enclosed(rest + amount * move, faces)
    if not 0 < amount < 1 or abs(found / wanted - 1) > 1e-6:
        fail(f"self-test: the ball holds {found:.6f} at {amount:.4f}, not {wanted:.6f}")
    key.value = amount
    apart = np.abs(base.drawn(ball) - (rest + amount * move)).max()
    if apart > 1e-6:
        fail(f"self-test: Blender's mix of the key is {apart:.2e} from the arithmetic")
    seed = solid("Seed", bmesh.ops.create_uvsphere, u_segments=16, v_segments=8, radius=0.2)
    bpy.context.view_layer.update()
    _key, still = wrapped(seed, box, np.ones(len(seed.data.vertices)), PREFIX + "inside")
    if np.abs(still).max() > 0:
        fail("self-test: a point inside the solid was moved")
    cube = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    row = [cube + [0.0, 2.0 * place, 0.0] for place in (2, 0, 1)]
    _thing, volume = envelope(row, 0.05, "Envelope", group)
    if abs(volume / 5.0 - 1) > 0.02:
        fail(f"self-test: three boxes in a row are joined into {volume:.3f}, not 5")
    print(f"wrap: self-test passed · amount {amount:.4f} · three boxes joined hold {volume:.3f}")


# --- the study --------------------------------------------------------------


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    if not args.study.exists():
        fail(f"{args.study} is missing: build the second refit with its hulls first (just rex-body)")
    told = json.loads(args.numbers.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene
    groups = {"body": bpy.data.collections.get(TITLES["body"])}
    hull_groups = {"body": bpy.data.collections.get(BONES["body"])}
    if groups["body"] is None or hull_groups["body"] is None or not hull_groups["body"].objects:
        fail(f"{args.study.name} has no '{TITLES['body']}' animal with its hulls: build it with just rex-body")

    # The control: the second refit's last animal, as it was built.
    rig = next(thing for thing in groups["body"].objects if thing.type == "ARMATURE")
    family = [rig, *rig.children]
    skins = [thing for thing in rig.children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
    control = max(skins, key=lambda thing: len(thing.data.vertices))
    if control.data.shape_keys is not None:
        fail("the second refit's skin already has shape keys")
    scale = float(rig.matrix_world.to_scale()[0])
    # The saved numbers are kept to five figures.
    if abs(scale / told["metres_for_one_file_unit"] - 1) > base.VERIFY:
        fail(f"the study is at {scale:.4f} metres a unit, the saved numbers at {told['metres_for_one_file_unit']}")

    # The fourth animal: a copy of it with data of its own, two stands along.
    twins = base.copy_of(family, scene)
    groups["wrap"] = bpy.data.collections.new(TITLES["wrap"])
    hull_groups["wrap"] = bpy.data.collections.new(BONES["wrap"])
    for group in (groups["wrap"], hull_groups["wrap"]):
        scene.collection.children.link(group)
    for thing, twin in zip(family, twins, strict=True):
        scene.collection.objects.unlink(twin)
        (hull_groups if hull_groups["body"] in thing.users_collection else groups)["wrap"].objects.link(twin)
    new_rig = twins[0]
    skin = twins[family.index(control)]
    was = rig.parent
    stand = bpy.data.objects.new("Stand · wrap", None)
    groups["wrap"].objects.link(stand)
    stand.location, stand.scale = (was.location[0] + 2 * base.APART, 0.0, 0.0), was.scale
    new_rig.parent = stand
    floors = [thing for thing in groups["body"].objects if thing.name.startswith("Floor")]
    floors.append(bpy.data.objects.new("Floor · wrap", floors[0].data))
    groups["wrap"].objects.link(floors[-1])
    floors[-1].location, floors[-1].color = stand.location, second.GROUND
    stands = {"body": was.location.copy(), "wrap": stand.location.copy()}
    clips = [bpy.data.actions.get(f"{name} · body") for name in base.CLIPS]
    if None in clips:
        fail("the study has lost a clip of the second refit's")
    planted = base.PLANTED * scale
    # Skin the animal stands on in any clip is left where it is, so its feet meet the ground as they did.
    standing = stood_on(scene, rig, control, clips, planted)
    for one in (rig, new_rig):
        base.at_rest(one)
    scene.frame_set(0)
    bpy.context.view_layer.update()
    if np.abs(np.array(skin.matrix_world) - np.array(new_rig.matrix_world)).max() > 1e-6:
        fail("the skin is not in its rig's own space")

    # What the skin is and what its bones hold of it.
    rest = base.stored(skin)
    if np.abs(rest - base.stored(control)).max() > 0:
        fail("the copy's skin is not the second refit's")
    bones = [group.name for group in skin.vertex_groups]
    shares = base.weights(skin, bones)
    faces = second.triangles(skin.data)
    owner = shares[faces].sum(axis=1).argmax(axis=1)
    hulls = {thing.name.split(".")[0]: thing for thing in hull_groups["wrap"].objects}

    def columns(starts, ends=""):
        return [at for at, name in enumerate(bones) if name.startswith(starts) and name.endswith(ends)]

    def whole(points):
        return wrap.enclosed(points, faces) * scale**3

    def segment(points, region, side):
        """What one side of a limb segment holds between its two joints, as the second refit measures it."""
        own, following = base.LIMB[second.FITTED[region]]
        start, end = base.head_of(new_rig, f"{own}.{side}"), base.head_of(new_rig, f"{following}.{side}")
        mine = columns((own, *(second.THIGH_TOO if region == "Thigh" else ())), f".{side}")
        some = faces[np.isin(owner, mine)]
        some = some[body.between(points, some, start, end - start, float(np.linalg.norm(end - start)))]
        return body.under(points, some, start, end - start) * scale**3

    def both(points, region):
        return sum(segment(points, region, side) for side in base.SIDES) / 2

    # One key for each side of each limb segment and one for the spine.
    keys, moves, held_by = {}, {}, np.zeros(len(rest))
    for region, part in second.FITTED.items():
        moves[region] = np.zeros_like(rest)
        for side in base.SIDES:
            target = hulls.get(f"{region} 1 {side}")
            if target is None:
                fail(f"the study has no hull called {region} 1 {side}")
            share = shares[:, columns((base.LIMB[part][0], *(second.THIGH_TOO if region == "Thigh" else ())), f".{side}")].sum(axis=1)
            share[standing] = 0.0
            keys[f"{region} {side}"], move = wrapped(skin, target, share, f"{PREFIX}{region} {side}")
            moves[region] += move
            held_by += share
    spine = [base.drawn(thing) for name, thing in hulls.items() if name.split()[0] in ALONG]
    if len(spine) < len(ALONG):
        fail("the study has not a hull for each of the head, neck, trunk and tail")
    round_spine, envelope_m3 = envelope(spine, VOXEL, "Envelope round the spine's bones", hull_groups["wrap"])
    round_spine.color, round_spine.hide_render = base.BONE, True
    share = shares[:, columns(SPINE)].sum(axis=1)
    share[standing] = 0.0
    keys["Spine"], moves["Spine"] = wrapped(skin, round_spine, share, f"{PREFIX}Spine")
    held_by += share
    # The envelope is drawn where the rig rests. It goes with the rig and not with any bone.
    place = round_spine.matrix_world.copy()
    round_spine.parent = new_rig
    round_spine.matrix_world = place
    unheld = held_by <= 0
    if any(np.abs(move[unheld]).max() > 0 for move in moves.values()):
        fail("a point that no wrapped region holds has moved")

    # A value for each key: limb segments to their own estimates, the spine to the whole body's.
    asked = told["segments_wanted_m3"]
    estimated = {group: told["estimated_m3"][group]["body"] for group in second.GROUPS}

    def at(amounts):
        return wrap.blended(rest, moves, amounts)

    measures = {region: (lambda amounts, region=region: both(at(amounts), region)) for region in second.FITTED}
    measures["Spine"] = lambda amounts: whole(at(amounts))
    wanted = {**{region: asked[region] for region in second.FITTED}, "Spine": estimated["mixed"]}
    amounts, rounds = wrap.settled(measures, wanted, rounds=20, near=1e-5)
    final = at(amounts)
    found = {name: measure(amounts) for name, measure in measures.items()}
    for name, value in found.items():
        short = wrap.missed(value, wanted[name], amounts[name])
        if short > NEAR:
            fail(f"the {name.lower()} holds {value:.5f} m3, not the {wanted[name]:.5f} it was fitted to")
    nothing = dict.fromkeys(amounts, 0.0)
    before = {name: measure(nothing) for name, measure in measures.items()}
    if found["Spine"] > before["Spine"]:
        fail("the skin holds more than it did")
    for name, key in keys.items():
        key.value = amounts[name.split()[0]]
    bpy.context.view_layer.update()
    turn = np.array(skin.matrix_world)
    apart = float(np.abs(base.drawn(skin) - (final @ turn[:3, :3].T + turn[:3, 3])).max())
    if apart > SAME:
        fail(f"Blender's mix of the keys is {apart:.2e} m from the arithmetic")
    print(
        f"wrap: {len(keys)} keys settled in {rounds} rounds · spine {amounts['Spine']:.4f} ·"
        f" skin {before['Spine']:.3f} to {found['Spine']:.3f} m3 for an estimate of {estimated['mixed']:.3f}"
    )

    # How far the spine would go for each set of factors, the limbs as fitted.
    for_each = {}
    for group in second.GROUPS:
        value = wrap.reached(lambda value: whole(at({**amounts, "Spine": value})), estimated[group])
        for_each[group] = {"amount": value, "skin_m3": whole(at({**amounts, "Spine": value})), "estimated_m3": estimated[group]}
    on_the_bones = {region: both(at({**amounts, region: 1.0}), region) for region in second.FITTED}

    # Whether the bones are covered as well as they were.
    cover = {}
    for label, points in (("before", rest), ("after", final)):
        tree, report = tree_of(points, skin), {}
        for name, thing in hulls.items():
            share, far = base.outside(tree, in_space_of(thing, skin))
            report[name] = {"outside_share": share, "farthest_outside_m": far * scale}
        cover[label] = base.summary(report)

    # The feet in every clip, against the second refit's.
    feet = {side: base.owned(bones, shares, second.SOLE, f".{side}") for side in base.SIDES}
    ground = {}
    for clip in clips:
        for one in (rig, new_rig):
            base.play(one, clip)
        lowest, hanging = footing(scene, control, skin, clip, feet, planted)
        ground[clip.name] = {"lowest_points_apart_m": lowest, "planted_foot_left_hanging_m": hanging}
        print(f"wrap: {clip.name} · lowest points {lowest * 1000:.2f} mm apart · a planted foot left {hanging * 1000:.2f} mm up")
        if max(lowest, hanging) > GROUNDED:
            fail(f"in {clip.name} the feet are {max(lowest, hanging) * 1000:.1f} mm from where the second refit has them")
    idle, walk = clips[0], clips[1]

    far = np.linalg.norm(final - rest, axis=1) * scale
    left = (1 - amounts["Spine"]) * np.linalg.norm(moves["Spine"], axis=1) * scale
    numbers = {
        "about": {
            "units": "metres and cubic metres, at the second refit's scale",
            "animals": "body is the second refit's last animal, unchanged. wrap is a copy of it with its skin brought towards its bones",
            "method": "Blender's Shrinkwrap modifier takes each point of the skin to the nearest point of a solid, leaves a point already inside the solid where it is, and is weighted by how much of the point the region's bones hold in the artist's skinning. Each move is kept as a shape key",
            "amount": "the value of a region's keys: how far along its move the skin is taken. Nothing leaves the second refit's skin, one puts it on the solid. A value is never more than one. Both sides of a limb segment take the same value",
            "solids": "a limb segment is wrapped towards the published hull of its own bones. The spine, which is the skin of the pelvis, back, shoulder blades and neck, is wrapped towards one envelope: the published hulls of the head, neck, trunk and tail, each joined to the next by their convex hull, made into one closed surface with Remesh at cells of voxel_m",
            "segments_m3": "what the skin of a limb segment holds between its two joints for one side, measured as the second refit measures it: wanted is the estimate from its bones, before is the second refit's skin, after is this one's, on_the_bones is with that segment's value at one",
            "skin_volume_m3": "what the whole closed skin holds, and the estimate it was fitted to",
            "spine_for_each_estimate": "the spine's value at which the whole skin holds each set of factors' estimate for the whole body, with the limbs as fitted here, and what the skin then holds. At one the envelope is reached before the estimate",
            "missed_by": "by what share a fitted volume misses what it was fitted to. Nothing where it was reached or where the value stopped at nothing or at one",
            "moved": "how far points of the skin went, the most that the spine's amount leaves any point short of where its whole move would put it, and how many of the skin's triangles face the other way afterwards: folds, mostly where creases in the artist's neck are pressed flat",
            "bones": "by region, the largest share of a published hull's corners outside the skin at rest and the farthest any reaches, before and after",
            "points_stood_on": "points of the skin that come within planted_within_m of the animal's lowest point in some frame of some clip of the second refit. They are left where they are",
            "ground": "over each clip, the most the two animals' lowest points part, and the most a foot that the second refit has on the ground is left above it. A foot is its toes and the skin of its metatarsus, and it is on the ground when its lowest point is within planted_within_m of the animal's",
        },
        "version": VERSION,
        "source": {
            "model": told["source"]["model"],
            "model_sha256": told["source"]["model_sha256"],
            "skeleton": told["source"]["skeleton"],
            "built_on": second.VERSION,
            "numbers_of_that": str(args.numbers.resolve().relative_to(ROOT)),
            "numbers_sha256": hashlib.sha256(args.numbers.read_bytes()).hexdigest(),
            "factors": told["source"]["factors"],
        },
        "fitted_to": "mixed",
        "metres_for_one_file_unit": scale,
        "settings": {
            "wrap_method": "NEAREST_SURFACEPOINT",
            "snap_mode": "INSIDE",
            "voxel_m": VOXEL,
            "spine_bones": list(SPINE),
            "envelope_round": list(ALONG),
        },
        "envelope_m3": envelope_m3,
        "amount": amounts,
        "rounds_to_settle": rounds,
        "segments_m3": {
            "wanted": {region: wanted[region] for region in second.FITTED},
            "before": {region: before[region] for region in second.FITTED},
            "after": {region: found[region] for region in second.FITTED},
            "on_the_bones": on_the_bones,
        },
        "skin_volume_m3": {"before": before["Spine"], "after": found["Spine"], "estimated": estimated["mixed"]},
        "missed_by": {name: wrap.missed(found[name], wanted[name], amounts[name]) for name in measures},
        "spine_for_each_estimate": for_each,
        "moved": {
            "points": len(rest),
            "points_moved_over_1cm": int((far > MOVED).sum()),
            "farthest_m": float(far.max()),
            "spine_short_of_its_whole_move_m": float(left.max()),
            "triangles": len(faces),
            "triangles_turned_over": turned_over(faces, rest, final),
        },
        "bones": cover,
        "planted_within_m": planted,
        "points_stood_on": int(standing.sum()),
        "ground": ground,
    }
    numbers = base.tidy(numbers)
    saved = args.out / "refit.json"
    if args.verify:
        wrong = base.differing(numbers, json.loads(saved.read_text(encoding="utf-8")))
        if wrong:
            fail("the numbers differ from the saved ones:\n  " + "\n  ".join(wrong[:20]))
        print(f"wrap: the numbers agree with {saved.name}")
        if args.no_views and not args.film:
            return
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")

    # A studio of this study's own. The second refit's is put away.
    for group in scene.collection.children:
        group.hide_render = group not in (*groups.values(), *hull_groups.values())
    base.CREDIT = CREDIT
    studio_group = bpy.data.collections.new("Studio · wrap")
    scene.collection.children.link(studio_group)
    reach = base.stored(control)[:, 1] * scale
    wide = float(reach.max() - reach.min()) / 0.92
    middle_y = float(reach.max() + reach.min()) / 2
    studio = base.Studio(scene, wide, (0.0, middle_y, 0.18 * wide), studio_group)
    studio.credit.data.body = CREDIT
    level = min(clip["ground_m"] for clip in told["legs"].values())
    hip = base.head_of(rig, f"{second.THIGH}.L") * scale
    shoulder = base.head_of(rig, "DEF-upperarm.L") * scale
    close = {"zoom": 4.6 / wide, "focus": (0.0, float(hip[1]) - 0.25, level + 0.88)}
    hips = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]) + 0.5, float(hip[2]) - 0.3)}
    chest = {
        "zoom": 4.6 / wide,
        "focus": (0.0, float(shoulder[1]) - 0.3, float(shoulder[2]) + 0.1),
        "round_": math.radians(-50),
        "tilt": base.TILT / 2,
    }
    high = wide * base.HEIGHT / base.WIDTH
    sheet = bpy.data.meshes.new("Plate · wrap")
    sheet.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet.materials.append(bpy.data.materials.new("Plate · wrap"))
    sheet.materials[0].diffuse_color = second.PLATE
    plate = bpy.data.objects.new("View · plate", sheet)
    studio_group.objects.link(plate)
    plate.parent, plate.color = studio.overlay, second.PLATE
    plate.location = (-wide / 2, high / 2 - 0.066 * wide, -1.01)
    # Where the animal fills the frame the words at the foot get paper behind them too. Not
    # in the view of the feet: the floor runs just above those words and must stay in sight.
    papered = {"foot": False}
    foot = bpy.data.objects.new("View · plate at the foot", sheet)
    studio_group.objects.link(foot)
    foot.parent, foot.color = studio.overlay, second.PLATE
    foot.location, foot.scale = (-wide / 2, -high / 2, -1.01), (wide, 0.066 * wide, 1.0)
    painted = {key: [thing for thing in groups[key].objects if thing.type == "MESH" and thing not in floors] for key in KEYS}
    bone_hulls = {key: [thing for thing in hull_groups[key].objects if thing is not round_spine] for key in KEYS}

    def show(key, bones_too, floor=True, near=False):
        """One animal alone: painted, or as a ghost with its bones."""
        plate.hide_render = not near
        foot.hide_render = not (papered["foot"] and key == KEYS[-1])
        plate.scale = ((0.04 + 0.0118 * len(TITLES[key])) * wide, 0.066 * wide, 1.0)
        for other in KEYS:
            groups[other].hide_render = other != key
            for thing in bone_hulls[other]:
                thing.hide_render = not (bones_too and other == key)
        for thing in floors:
            thing.hide_render = not floor
        scene.display.shading.color_type = "OBJECT" if bones_too else "TEXTURE"
        for thing in painted[key]:
            thing.color = base.GHOST if bones_too else (1.0, 1.0, 1.0, 1.0)
        studio.title.data.body = TITLES[key]
        # The stacked picture carries the caption and the credit once, at its foot.
        studio.caption.hide_render = studio.credit.hide_render = key != KEYS[-1]

    def pose(clip, frame):
        for one in (rig, new_rig):
            base.play(one, clip)
        scene.frame_set(frame)

    made = args.build
    made.mkdir(parents=True, exist_ok=True)
    if not args.no_views:
        scratch = made / "views"
        scratch.mkdir(parents=True, exist_ok=True)
        views = [
            ("side", idle, 0, {}, False, "Standing · from the left"),
            ("above", idle, 0, {"above": True}, False, "Standing · from above"),
            ("front", idle, 0, {"round_": math.radians(-90)}, False, "Standing · from the front"),
            ("quarter", idle, 0, {"round_": math.radians(-38), "tilt": base.TILT}, False, "Standing · from the front and left"),
            ("walk", walk, 18, {}, False, "Walking · frame 18"),
            ("feet", walk, 18, close, False, "Walking · frame 18 · the feet and the floor"),
            ("hips", idle, 0, hips, False, "Standing · the hips and the root of the tail"),
            ("chest", idle, 0, chest, False, "Standing · the neck, the chest and the arms"),
            ("side-bones", idle, 0, {}, True, "Published bone hulls set on each rig"),
            ("above-bones", idle, 0, {"above": True}, True, "Published bone hulls · from above"),
            ("front-bones", idle, 0, {"round_": math.radians(-90)}, True, "Published bone hulls · from the front"),
        ]
        for name, clip, frame, angle, bones_too, caption in views:
            pose(clip, frame)
            studio.caption.data.body = caption
            papered["foot"] = name == "hips"
            rows = []
            for key in KEYS:
                show(key, bones_too, floor=not angle.get("above"), near="zoom" in angle)
                studio.look(stands[key], **angle)
                rows.append(scratch / f"{name}-{key}.png")
                studio.draw(rows[-1])
            base.stacked(rows, (scratch if args.verify else args.out) / f"{name}.webp")
        papered["foot"] = False
        # One more: the new animal alone, its spine's key set for the fullest and for the fitted estimate.
        pose(idle, 0)
        studio.caption.data.body = "Standing · one shape key set for two published sets of factors"
        rows = []
        for group in ("crocodilian", numbers["fitted_to"]):
            keys["Spine"].value = for_each[group]["amount"]
            show("wrap", False)
            studio.title.data.body = (
                f"{group.capitalize()} factors · spine key at {for_each[group]['amount']:.2f} ·"
                f" skin holds {for_each[group]['skin_m3']:.1f} cubic metres"
            )
            studio.caption.hide_render = studio.credit.hide_render = group != numbers["fitted_to"]
            studio.look(stands["wrap"])
            rows.append(scratch / f"range-{group}.png")
            studio.draw(rows[-1])
        keys["Spine"].value = amounts["Spine"]
        base.stacked(rows, (scratch if args.verify else args.out) / "range.webp")
        print(f"wrap: {len(views) + 1} pictures")

    if args.film:
        second.film(args, scene, studio, show, pose, stands, idle, walk, close, True, made, keys=KEYS, name=MOVIE)

    # Leave the study with every animal showing and painted.
    show(KEYS[-1], False)
    foot.hide_render = True
    for group in scene.collection.children:
        # The second refit's studio stays put away: its words would hang in this one's views.
        group.hide_render = group.hide_viewport = group.name == "Studio"
    for key in KEYS:
        for thing in bone_hulls[key]:
            thing.hide_render = False
    studio.caption.hide_render = studio.credit.hide_render = False
    pose(idle, 0)
    studio.look(stands["wrap"])
    notes = bpy.data.texts.new("Read me · wrap")
    notes.write(
        "\n".join(
            [
                "Four copies of the licensed adult, all in metres. The first three",
                "are the second refit's and are unchanged: see 'Read me · body'.",
                f"'{TITLES['wrap']}' is a copy of the third. Its skin has",
                f"{len(keys)} shape keys named '{PREFIX}…', each made with the",
                "Shrinkwrap modifier: the skin of one region moved towards a solid",
                "round its bones, set to leave a point already inside that solid",
                "where it is. A key at nothing is the second refit's skin. A limb",
                "segment's keys go towards the published hull of its bones and are",
                "set where the segment holds the volume estimated from them. The",
                "spine's key goes towards 'Envelope round the spine's bones', which",
                "is with the hulls and hidden, and is set where the whole skin holds",
                "the volume estimated for the whole body with the mixed factors.",
                "The envelope fits the rig at rest only. Set every key to nothing",
                "to see the second refit's skin again. The volumes are estimates",
                "with a wide range.",
                "",
                "This animal plays the clips ending in 'body'.",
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
    path = (made / "adult-wrap.blend").resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    reopened(path, control.name, skin.name, {name: key.value for name, key in keys.items()}, numbers, [clip.name for clip in clips])
    print(f"wrap: study saved as {made / 'adult-wrap.blend'} and reopened")


def reopened(path, control, wrapped_skin, values, numbers, clips):
    """Open the saved study again and check that it holds what was built."""
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    first, skin = bpy.data.objects.get(control), bpy.data.objects.get(wrapped_skin)
    if first is None or skin is None:
        fail("the saved study has lost an animal")
    if first.data.shape_keys is not None:
        fail("the saved study has changed the second refit's skin")
    if TITLES["wrap"] not in [group.name for group in skin.users_collection]:
        fail(f"the saved skin is not in the collection '{TITLES['wrap']}'")
    blocks = skin.data.shape_keys.key_blocks if skin.data.shape_keys else {}
    for name, value in values.items():
        key = blocks.get(PREFIX + name)
        if key is None or abs(key.value - value) > 1e-6:
            fail(f"the saved study has lost the key '{PREFIX}{name}' or its value")
    for one in (first.parent, skin.parent):
        base.at_rest(one)
    scale = numbers["metres_for_one_file_unit"]
    faces = second.triangles(skin.data)
    for thing, label in ((first, "before"), (skin, "after")):
        turn = np.array(thing.matrix_world.inverted())
        points = base.drawn(thing) @ turn[:3, :3].T + turn[:3, 3]
        holds, told = wrap.enclosed(points, faces) * scale**3, numbers["skin_volume_m3"][label]
        if abs(holds / told - 1) > base.VERIFY:
            fail(f"the saved skin holds {holds:.4f} m3 {label}, not {told:.4f}")
    missing = [name for name in clips if name not in bpy.data.actions]
    if missing:
        fail(f"the saved study has lost the clips {missing}")
    if not any(thing.name.startswith("Head 1") for thing in bpy.data.collections[BONES["wrap"]].objects):
        fail("the saved study has lost the bone hulls")


if __name__ == "__main__":
    main()
