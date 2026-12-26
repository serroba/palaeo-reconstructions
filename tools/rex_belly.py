"""Bring the refitted adult's belly down over the bones of its trunk, to where three living animals put a skin.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_belly.py

The third by-direction study cut three scanned animals' trunks into
slabs and found that a skin lies at the hull of its bones times three
numbers: one above the hull's middle, one below and one to the sides.
Held out in turn, each animal's skin was placed to about 7% of its reach.
Beside that rule the eighth refit's back is where it should be and its
belly is not: in the hind two thirds of the trunk it lies 17 cm above
the predicted belly, and the hull of the trunk's bones reaches 10.5 cm
below the skin at its lowest point, which is a point of bone. The belly
is the artist's. No refit had moved it.

This opens the study `rex_knees.py` built and adds one more animal: a
copy of its last one, with its weights and its clips as they are, and
one more shape key. `refit_belly_maths.py` cuts the trunk as that study
cut it and, in each slab whose skin does not reach as far straight down
as the rule gives, multiplies every height below the middle of the
hull's outline by one number, so that the lowest point comes to where
the rule puts it. The skin that moves is the skin that was measured:
what the body's own bones hold by half or more. The moves are evened as
the fifth refit evened its own, which carries a little of them into the
limbs' skin, and the numbers are found again until nothing is missing.

Before the moves are evened nothing at the middle of the hull or above it
moves, and nothing moves sideways. Evening carries a little of a move a
few edges on: 2 cm at most just above the middle and nothing 30 cm above
it. No bone, weight or clip is changed.

The run fails if the trunk does not cut here as the third study saved
it, if Blender's own mix of the shape keys is not the skin the
arithmetic gives, if a slab's lowest point ends farther than WITHIN of
its reach from where it is wanted, if the hull still reaches below the
skin at its lowest point, if a point more than HIGH above the hull's
middle has moved, if a point has moved upward or more than SIDEWAYS
across the trunk, if skin that did not move at rest moves in any frame
of any clip, or if the eighth refit's skin does not measure in every
frame as that refit saved it.

Two settings shape the move besides the rule: how far beyond the hull's
ends it eases to nothing, and whether a point moves whole or by its
share. TRIALS lists what else is tried for each. Every trial is fitted
as the built one is and measured at rest and in one frame in SAMPLE,
so the saved numbers say what the built setting was chosen over.

The study is opened and never saved over. The new one goes under `build/`.
`--verify` compares the numbers with the saved ones and writes nothing
beside the review page. `--no-views` draws no pictures. `--film` draws the
clips for a phone and needs ffmpeg; `--every 6` draws one frame in six
and `--no-frames` sets every frame up without drawing any. `--stride 8`
measures one frame in eight, for a quick look. `--self-test` checks this
tool's arithmetic against Blender's own on made-up solids and needs no
study.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_belly_chart as drawing
import refit_belly_maths as belly
import refit_motion_chart as chart
import refit_motion_maths as motion
import refit_weight_maths as weigh
import refit_wrap_maths as wrap
import rex_body as second
import rex_folds as sixth
import rex_knees as eighth
import rex_motion as moving
import rex_parts as fourth
import rex_refit as base
import rex_seat as fifth
import rex_skins as arrays
import rex_weights as seventh
import rex_wrap as third

VERSION = "refit-v9"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
STUDY = eighth.BUILD / "adult-knees.blend"
EIGHTH = eighth.REVIEW / "refit.json"
RULE = ROOT / "docs" / "body-volume" / "direction-v3" / "results.json"
# The rule that study chose, and the eighth refit's trunk as it measured it.
CHOSEN = "three"
MEASURED_THERE = "knees at 0.5"
# The animals drawn one above another and measured in every frame. The artist's is taken as the eighth refit saved it.
KEYS = ("knees", "belly")
MEASURED = ("original", *KEYS)
TITLES = {
    "original": eighth.TITLES["original"],
    "shared": eighth.TITLES["shared"],
    "knees": eighth.TITLES["knees"],
    "belly": "Belly brought down over its bones",
}
BONES = {"knees": eighth.BONES["knees"], "belly": "Bones · published hulls · belly"}
CREDIT = (
    "Model by AnimalAnimator.com, CC BY 4.0, lengths, widths, skin, weights and two clips changed here ·"
    " bone hulls adapted from Dempsey (2025), CC BY 4.0 · not reviewed by a specialist"
)
# The shape key this refit adds.
SHAPE = "Belly over its bones"
TRUNK = "Torso"
LIMBS, BODY, NEAR = seventh.LIMBS, seventh.BODY, seventh.NEAR
# Metres. Beyond either end of the trunk's hull the move eases to nothing over this.
RAMP = 1.0
# The moves are evened as the fifth refit evened its own.
PASSES, BY = fifth.PASSES, fifth.BY
# The numbers are found again at most this many times, and no more once nothing is this share of its reach off.
ROUNDS = 12
NEAR_ENOUGH = 0.002
# The run fails if a slab's lowest point ends farther than this share of its reach from where it is wanted.
WITHIN = 0.02
# Metres. The trunk must cut here as the third study saved it to within this.
AS_SAVED = 2e-5
# Metres. A point that moves less than this is not counted as moved.
MOVED = 1e-3
# Metres. Evening carries a little of a move a few edges on. The run fails if a point this far above the middle of the
# hull's outline counts as moved, or if any point moves farther than SIDEWAYS across the trunk.
HIGH = 0.3
SIDEWAYS = 0.01
# What the self-test's made-up solids, which slope more steeply than a trunk, may leave.
STEEP = 0.05
# What else is tried and measured, at rest and in one frame in SAMPLE of each clip: other lengths of easing beyond the
# hull's ends, and every point moved by its share. The first is what is built.
TRIALS = ((RAMP, False), (0.25, False), (0.5, False), (2.0, False), (RAMP, True), (0.5, True))
SAMPLE = 40
MOVIE = "tyrannosaurus-belly.mp4"


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the study rex_knees.py built")
    parser.add_argument("--numbers", type=Path, default=EIGHTH, help="the eighth refit's numbers")
    parser.add_argument("--rule", type=Path, default=RULE, help="the third by-direction study's numbers")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and pictures")
    parser.add_argument("--build", type=Path, default=BUILD, help="the study and film")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="draw one frame of the film in this many")
    parser.add_argument("--no-frames", action="store_true", help="set the film up, draw nothing")
    parser.add_argument("--stride", type=int, default=1, help="measure one frame in this many")
    parser.add_argument("--self-test", action="store_true", help="check the arithmetic against Blender's own and stop")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def fail(message):
    raise SystemExit(f"rex_belly: {message}")


def placed(thing, points):
    """Some of a thing's own points, where the scene has them."""
    turn = np.array(thing.matrix_world)
    return points @ turn[:3, :3].T + turn[:3, 3]


def edges_of(thing):
    """Each edge of a mesh as the two points it joins."""
    found = np.empty(len(thing.data.edges) * 2, dtype=np.int32)
    thing.data.edges.foreach_get("vertices", found)
    return found.reshape(-1, 2).astype(np.int64)


def own_share(rig, skin):
    """How much of each point of a skin the bones of the body's own length hold, as `rex_skins.py` writes it."""
    bones = [bone.name for bone in rig.data.bones if bone.use_deform and bone.name in skin.vertex_groups]
    shares = base.weights(skin, bones)
    whole = shares.sum(axis=1)
    own = shares[:, [name.startswith(arrays.AXIAL) for name in bones]].sum(axis=1)
    return np.divide(own, whole, out=np.zeros_like(own), where=whole > 0)


def farthest(points, polygons, faces, hulls, about, axes, cut):
    """The corner of a region's hulls that stands farthest outside a skin, and where on the region it is.

    Found as the seventh refit finds it: rays say which corners are
    outside, and the winding number of the skin about a corner has to
    agree. `across_m` and `above_the_hulls_middle_m` are from the middle
    of the hull's outline in the corner's slab.
    """
    tree = BVHTree.FromPolygons([tuple(point) for point in points], polygons)
    most, where = 0.0, None
    for thing, corners in hulls:
        now = placed(thing, corners)
        out = base.proud(tree, now)
        for at in np.argsort(-out):
            if out[at] <= most:
                break
            if weigh.wound(points, faces, now[at : at + 1])[0] < 0.5:
                most, where = float(out[at]), now[at]
                break
    if where is None:
        return {"outside_m": 0.0}
    own = (where - about) @ axes
    slabs = len(cut.middle)
    slab = int(np.clip((own[1] - cut.bounds[0]) / (cut.bounds[-1] - cut.bounds[0]) * slabs, 0, slabs - 1))
    return {
        "outside_m": most,
        "slab": slab,
        "along_m": float(own[1] - cut.bounds[0]),
        "across_m": float(own[0] - cut.middle[slab, 0]),
        "above_the_hulls_middle_m": float(own[2] - cut.middle[slab, 1]),
    }


def bisected(thing, points, about, axes, low, high):
    """What Blender's own knife leaves of a mesh between two stations along a region, seen flat from its end."""
    found = bmesh.new()
    found.from_mesh(thing.data)
    for vertex, point in zip(found.verts, points, strict=True):
        vertex.co = point
    fore = axes[:, 1]
    for station, way, inner, outer in ((low, fore, False, True), (high, fore, True, False)):
        geom = found.verts[:] + found.edges[:] + found.faces[:]
        bmesh.ops.bisect_plane(found, geom=geom, plane_co=tuple(about + station * way), plane_no=tuple(way), clear_inner=outer, clear_outer=inner)
    kept = np.array([vertex.co[:] for vertex in found.verts])
    found.free()
    return ((kept - about) @ axes)[:, (0, 2)]


# --- a check that needs no study --------------------------------------------


def self_test():
    """Check on made-up solids what this tool leaves to Blender, and its arithmetic against Blender's own."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    group = bpy.context.scene.collection

    def solid(name, size, at=(0.0, 0.0, 0.0), **how):
        found = bmesh.new()
        bmesh.ops.create_uvsphere(found, radius=1.0, **how)
        bmesh.ops.triangulate(found, faces=found.faces)
        mesh = bpy.data.meshes.new(name)
        found.to_mesh(mesh)
        found.free()
        thing = bpy.data.objects.new(name, mesh)
        thing.scale, thing.location = size, at
        group.objects.link(thing)
        return thing

    # A trunk 3 m long that stands 5 m along the scene: bones 1 m deep and a skin 0.9 m deep, so the bones show below.
    at = (5.0, 0.0, 2.0)
    hull = solid("Bones", (0.3, 1.5, 0.5), at, u_segments=24, v_segments=12)
    skin = solid("Skin", (0.5, 2.0, 0.45), at, u_segments=48, v_segments=24)
    bpy.context.view_layer.update()
    faces = second.triangles(skin.data)
    stored = base.stored(skin)
    points = placed(skin, stored)
    bones, bone_edges = placed(hull, base.stored(hull)), edges_of(hull)
    head = np.array([5.0, 3.0, 2.0])
    # One side of the skin is a limb's: the body's bones hold none of it.
    share = np.where(points[:, 0] > 5.3, 0.0, 1.0)
    factors = (1.08, 1.04, 1.18)

    # A cut made here is the cut Blender's own knife makes.
    about, axes = belly.laid(bones, head)
    if not np.allclose(axes, np.eye(3), atol=1e-6) or not np.allclose(about, at, atol=1e-6):
        fail(f"self-test: a trunk that runs along Y about {at} is laid about {about} with axes {axes.tolist()}")
    cut = belly.region(points, faces, share, [bones], [bone_edges], head)
    round_ = belly.outward()
    worst = 0.0
    for slab in (0, 7, 13, 19):
        low, high = float(cut.bounds[slab]), float(cut.bounds[slab + 1])
        theirs = bisected(hull, bones, about, axes, low, high)
        worst = max(worst, float(np.abs(belly.reach(theirs - cut.middle[slab], round_) - cut.hull[slab]).max()))
    if worst > 1e-5:
        fail(f"self-test: a slab of the hull reaches {worst:.2e} m other than Blender's own knife leaves it")
    # The skin is all its own here, and is cut the same way.
    whole = belly.region(points, faces, np.ones(len(points)), [bones], [bone_edges], head)
    for slab in (3, 10, 16):
        theirs = bisected(skin, points, about, axes, float(whole.bounds[slab]), float(whole.bounds[slab + 1]))
        worst = max(worst, float(np.abs(belly.reach(theirs - whole.middle[slab], round_) - whole.skin[slab]).max()))
    if worst > 1e-5:
        fail(f"self-test: a slab of the skin reaches {worst:.2e} m other than Blender's own knife leaves it")
    # The bones are 0.5 m deep at their middle and the skin 0.45: the hull shows 5 cm below it.
    low = belly.lowest(cut)
    if not 0.03 < low["bone_outside"] < 0.06 or low["slab"] not in (9, 10):
        fail(f"self-test: the made-up bones show {low['bone_outside']:.3f} m below the skin in slab {low['slab']}")

    fit = belly.fitted(points, faces, share, stored, [bones], [bone_edges], head, factors, 0.3, PASSES, BY, ROUNDS, NEAR_ENOUGH)
    if not fit.asked.any() or fit.asked.all():
        fail("self-test: a skin deeper than its bones at its ends and shallower between is asked for everywhere or nowhere")
    # Made-up solids slope more steeply along their length than a trunk does, and a slab's lowest point lies at its deep
    # end. So a slab at the end of a run takes more from its neighbour's number here than a trunk's does.
    if min(fit.left) > STEEP:
        fail(f"self-test: the fit leaves {min(fit.left):.3%} of a reach after rounds that left {[round(100 * one, 2) for one in fit.left]} hundredths")
    # The move as a shape key, mixed by Blender, is the skin the arithmetic gives.
    turn = np.array(skin.matrix_world)[:3, :3]
    skin.shape_key_add(name="Basis")
    key = skin.shape_key_add(name=SHAPE, from_mix=False)
    fifth.put(key, stored + fit.moves @ np.linalg.inv(turn).T)
    key.value = 1.0
    bpy.context.view_layer.update()
    mixed = base.drawn(skin)
    apart = float(np.abs(mixed - (points + fit.moves)).max())
    if apart > 1e-5:
        fail(f"self-test: Blender's mix of the keys is {apart:.2e} m from the skin the arithmetic gives")
    after = belly.region(mixed, faces, share, [bones], [bone_edges], head)
    down = belly.DOWN
    off = float(np.abs(after.skin[fit.asked, down] / fit.guess[fit.asked, down] - 1).max())
    if off > STEEP:
        fail(f"self-test: the mixed skin's lowest point is {off:.3%} of its reach from where it is wanted")
    theirs = bisected(skin, mixed, about, axes, float(after.bounds[10]), float(after.bounds[11]))
    # Blender's knife cuts the whole skin, the limb's side too, and the limb's side did not move: so only straight down is asked.
    knife = float(belly.reach(theirs - after.middle[10], round_)[down])
    if abs(knife - after.skin[10, down]) > 1e-5:
        fail(f"self-test: Blender's own knife finds the moved skin's lowest point {abs(knife - after.skin[10, down]):.2e} m from the arithmetic's")
    if belly.lowest(after)["bone_outside"] >= 0:
        fail("self-test: the bones still show below the moved skin")
    moves = fit.moves
    most = float(np.abs(moves).max())
    if float(np.abs(moves[:, :2]).max()) > 1e-9 or float(moves[:, 2].max()) > 1e-9:
        fail("self-test: a point has moved sideways, along the trunk or upward")
    # Before the moves are evened nothing at the middle of the bones or above it moves. Evening passes a little on, a few edges far.
    own = (points - about) @ axes
    raw = belly.deepened(own, cut, fit.deeper, 0.3)
    if float(np.abs(raw[own[:, 2] >= float(cut.middle[:, 1].max())]).max()) > 1e-12:
        fail("self-test: a point at the middle of the bones' outline or above it moves before the moves are evened")
    top = float(np.abs(moves[points[:, 2] > 2.25]).max())
    if top > 0.02 * most:
        fail(f"self-test: the top of the skin moves {top:.4f} m where its belly moves {most:.3f} m")
    limb = float(np.abs(moves[share == 0]).max())
    if not 0 < limb < 0.5 * most:
        fail(f"self-test: the limb's skin moves {limb:.3f} m where the body's moves {most:.3f} m")
    print(
        "rex_belly: self-test passed · the cuts are those of Blender's own knife · Blender's mix of the keys is the arithmetic's skin · "
        f"the lowest point of {int(fit.asked.sum())} slabs comes within {off:.2%} of where it is wanted in {len(fit.left)} rounds · "
        f"made-up bones that showed {low['bone_outside'] * 100:.1f} cm below the skin are covered by {-belly.lowest(after)['bone_outside'] * 100:.1f} cm · "
        f"the top of the skin moves {top * 1000:.2f} mm, and a limb's skin {limb * 100:.1f} cm, where the belly moves {most * 100:.1f} cm"
    )


# --- the study ---------------------------------------------------------------


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    if not args.study.exists():
        fail(f"{args.study} is missing: build the eighth refit first (just rex-knees)")
    if args.stride < 1 or args.every < 1:
        fail("a stride and a step must be at least one frame")
    told = json.loads(args.numbers.read_text(encoding="utf-8"))
    ruled = json.loads(args.rule.read_text(encoding="utf-8"))
    if ruled["chosen_rule"] != CHOSEN or MEASURED_THERE not in ruled.get("fossil", {}):
        fail(f"{args.rule} does not choose the rule of three factors, or did not measure the eighth refit")
    three = ruled["factors_of_the_chosen_rule"]["from_all"]
    factors = (three["above"], three["below"], three["sides"])
    there = ruled["fossil"][MEASURED_THERE]
    study_sha256 = hashlib.sha256(args.study.read_bytes()).hexdigest()
    if ruled["study"]["study_sha256"] != study_sha256:
        fail(f"{args.rule} measured another study than {args.study.name}")
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene

    # The animals of the eighth refit's study that are used here: the artist's, the seventh refit's for its stand, and the eighth's.
    groups, rigs, skins = {}, {}, {}
    for key in ("original", "shared", "knees"):
        groups[key] = bpy.data.collections.get(TITLES[key])
        if groups[key] is None:
            fail(f"{args.study.name} has no '{TITLES[key]}' animal: build it with just rex-knees")
        rigs[key] = next(thing for thing in groups[key].objects if thing.type == "ARMATURE")
        dressed = [thing for thing in rigs[key].children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
        skins[key] = max(dressed, key=lambda thing: len(thing.data.vertices))
    hull_groups = {"knees": bpy.data.collections.get(BONES["knees"])}
    if hull_groups["knees"] is None or not hull_groups["knees"].objects:
        fail(f"{args.study.name} has no hulls for '{TITLES['knees']}': build it with just rex-knees")
    rig, control = rigs["knees"], skins["knees"]
    scale = float(rig.matrix_world.to_scale()[0])
    if abs(scale / told["metres_for_one_file_unit"] - 1) > base.VERIFY:
        fail(f"the study is at {scale:.4f} metres a unit, the eighth refit's numbers at {told['metres_for_one_file_unit']}")
    faces = second.triangles(control.data)
    polygons = [tuple(face.vertices) for face in control.data.polygons]
    held_by = [group.name for group in control.vertex_groups if group.name in rig.data.bones]
    shares = base.weights(control, held_by)
    artists = base.weights(skins["original"], held_by)
    if not np.array_equal(second.triangles(skins["original"].data), faces):
        fail("the artist's skin is not the same triangles as the eighth refit's")

    # One more animal: a copy of the eighth's with data of its own.
    family = [rig, *rig.children]
    twins = base.copy_of(family, scene)
    groups["belly"] = bpy.data.collections.new(TITLES["belly"])
    hull_groups["belly"] = bpy.data.collections.new(BONES["belly"])
    for group in (groups["belly"], hull_groups["belly"]):
        scene.collection.children.link(group)
    for thing, twin in zip(family, twins, strict=True):
        scene.collection.objects.unlink(twin)
        (hull_groups if hull_groups["knees"] in thing.users_collection else groups)["belly"].objects.link(twin)
    rigs["belly"], skins["belly"] = twins[0], twins[family.index(control)]
    new_rig, skin = rigs["belly"], skins["belly"]
    # Blender draws a skin with a little other rounding on each stand, and a count of pairs changes with it. The eighth
    # refit's animal was measured standing where the seventh's stands. So it is stood there again while it is measured,
    # and this one with it, and afterwards each goes to a stand of its own.
    measured_at = rigs["shared"].parent.location.copy()
    was = rig.parent
    knees_home = was.location.copy()
    stand = bpy.data.objects.new("Stand · belly", None)
    groups["belly"].objects.link(stand)
    home = (knees_home[0] + 2 * base.APART, 0.0, 0.0)
    stand.location, stand.scale = measured_at, was.scale
    was.location = measured_at
    new_rig.parent = stand
    floors = [thing for thing in groups["knees"].objects if thing.name.startswith("Floor")]
    if not floors:
        fail("the eighth refit's animal has no floor")
    floors.append(bpy.data.objects.new("Floor · belly", floors[0].data))
    groups["belly"].objects.link(floors[-1])
    floors[-1].location, floors[-1].color = home, second.GROUND
    plays = {name: bpy.data.actions.get(told["turned"][name]["plays"]) for name in base.CLIPS}
    if None in plays.values():
        fail("the study has lost a clip")
    clips = {key: dict(plays) for key in KEYS}

    def rested():
        for key in KEYS:
            base.at_rest(rigs[key])
        scene.frame_set(0)
        bpy.context.view_layer.update()

    rested()
    for key in KEYS:
        if np.abs(np.array(skins[key].matrix_world) - np.array(rigs[key].matrix_world)).max() > 1e-6:
            fail(f"the skin of '{TITLES[key]}' is not in its rig's own space")

    # The copy is the eighth refit's skin: its shape keys, its weights, and at rest its every point.
    blocks = skin.data.shape_keys.key_blocks
    rest, shaped = fourth.mixed(blocks)
    if np.abs(shaped - fourth.mixed(control.data.shape_keys.key_blocks)[1]).max() > 0 or np.abs(base.weights(skin, held_by) - shares).max() > 0:
        fail("the copy's skin is not the eighth refit's")
    place, count, corners, index = moving.joined(rest, faces)
    if len(index) != len(faces):
        fail(f"{len(faces) - len(index)} triangles of the skin have two corners in one place")
    welded = place[faces]
    names, owner = motion.owners(artists, faces, [motion.region_of(name, moving.REGIONS, moving.PAIRED) for name in held_by])
    names = list(names)
    before = base.drawn(control)
    if float(np.linalg.norm(base.drawn(skin) - before, axis=1).max()) > third.SAME:
        fail("at rest the copy's skin is not the eighth refit's")
    hull_things = {key: [(thing, base.stored(thing)) for thing in hull_groups[key].objects if not thing.name.startswith("Envelope")] for key in KEYS}
    trunk = {key: [(thing, stored) for thing, stored in hull_things[key] if thing.name.split()[0] == TRUNK] for key in KEYS}
    if any(not found for found in trunk.values()):
        fail("an animal has no hull for its trunk")
    share = own_share(new_rig, skin)

    def cut_of(key, points):
        """An animal's trunk as it stands, cut as the by-direction studies cut it."""
        hulls = [placed(thing, stored) for thing, stored in trunk[key]]
        head = placed(rigs[key], np.array([rigs[key].data.bones[arrays.HEAD].head_local]))[0]
        return hulls, [edges_of(thing) for thing, _ in trunk[key]], head, belly.region(points, faces, share, hulls, [edges_of(thing) for thing, _ in trunk[key]], head)

    # The trunk cuts here as the third by-direction study saved it.
    hulls, hull_edges, head, eighth_cut = cut_of("knees", before)
    down, up_ = belly.DOWN, belly.UP
    level = eighth_cut.middle[:, 1]
    along = np.cumsum(eighth_cut.length) - 0.5 * eighth_cut.length
    # That study's arrays are at the eighth refit's saved metres a unit, which is the study's own rounded.
    unit = told["metres_for_one_file_unit"] / scale
    apart = max(
        float(np.abs(along * unit - np.array(there["along_m"])).max()),
        float(np.abs((level - eighth_cut.skin[:, down]) * unit - np.array(there["side"]["skin_bottom"])).max()),
        float(np.abs((level - eighth_cut.hull[:, down]) * unit - np.array(there["side"]["hull_bottom"])).max()),
        float(np.abs((level + eighth_cut.skin[:, up_]) * unit - np.array(there["side"]["skin_top"])).max()),
    )
    if apart > AS_SAVED:
        fail(f"the eighth refit's trunk cuts {apart * 1000:.3f} mm from where the third by-direction study saved it")
    print(f"belly: the eighth refit's trunk cuts within {apart * 1e6:.1f} thousandths of a millimetre of the third by-direction study's")

    # The fit, and its move as one more shape key.
    hulls, hull_edges, head, _ = cut_of("belly", before)
    fit = belly.fitted(before, faces, share, rest, hulls, hull_edges, head, factors, RAMP, PASSES, BY, ROUNDS, NEAR_ENOUGH)
    if float(np.abs(fit.before.skin - eighth_cut.skin).max()) > 1e-9:
        fail("the copy's trunk does not cut as the eighth refit's")
    turn = np.array(skin.matrix_world)[:3, :3]
    key = skin.shape_key_add(name=SHAPE, from_mix=False)
    fifth.put(key, rest + fit.moves @ np.linalg.inv(turn).T)
    key.value = 1.0
    rested()
    after = base.drawn(skin)
    mixed_apart = float(np.abs(after - (before + fit.moves)).max())
    if mixed_apart > third.SAME:
        fail(f"Blender's mix of the shape keys is {mixed_apart * 1000:.3f} mm from the skin the arithmetic gives")
    moves = after - before
    size = np.linalg.norm(moves, axis=1)
    moved = size > MOVED
    ninth_cut = cut_of("belly", after)[3]
    guess = fit.guess
    off = ninth_cut.skin[:, down] / guess[:, down] - 1
    if float(np.abs(off[fit.asked]).max()) > WITHIN:
        fail(f"a slab's lowest point ends {float(np.abs(off[fit.asked]).max()):.2%} of its reach from where it is wanted")
    low = {"knees": belly.lowest(eighth_cut), "belly": belly.lowest(ninth_cut)}
    if low["belly"]["bone_outside"] >= 0:
        fail(f"the hull of the trunk still reaches {low['belly']['bone_outside'] * 100:.1f} cm below the skin at its lowest point")
    about, axes = belly.laid(np.vstack(hulls), head)
    own = (before - about) @ axes
    slab_of = np.clip(((own[:, 1] - eighth_cut.bounds[0]) / (eighth_cut.bounds[-1] - eighth_cut.bounds[0]) * len(level) - 0.5).round().astype(int), 0, len(level) - 1)
    height = own[:, 2] - level[slab_of]
    over = height > HIGH
    if float(size[over].max()) > MOVED:
        fail(f"a point more than {HIGH * 100:.0f} cm above the middle of the hull has moved {float(size[over].max()) * 1000:.2f} mm")
    sideways = float(np.abs((moves @ axes)[:, 0]).max())
    if sideways > SIDEWAYS or float(moves[:, 2].max()) > MOVED:
        fail(f"a point has moved {sideways * 1000:.1f} mm across the trunk or {float(moves[:, 2].max()) * 1000:.2f} mm upward")
    print(
        f"belly: {int(fit.asked.sum())} of {len(level)} slabs made deeper, by up to {float(fit.deeper.max()):.2f} · in {len(fit.left)} rounds the lowest point of each comes within "
        f"{float(np.abs(off[fit.asked]).max()):.2%} of where the rule puts it · {int(moved.sum())} of {len(size)} points move more than a millimetre, {float(size.max()) * 100:.1f} cm at most · "
        f"the hull's lowest point lay {low['knees']['bone_outside'] * 100:.1f} cm below the skin and is covered by {-low['belly']['bone_outside'] * 100:.1f} cm"
    )

    here = {"knees": sixth.at_places(before, place, count), "belly": sixth.at_places(after, place, count)}
    whole = {name: list(range(round(plays[name].frame_range[0]), max(round(plays[name].frame_range[1]), round(plays[name].frame_range[0]) + 1))) for name in base.CLIPS}
    asked = {name: whole[name][:: args.stride] for name in base.CLIPS}

    # What else was tried. Each trial's move is put in the key, measured at rest and in a few frames, and taken out again.
    sampled = {name: whole[name][::SAMPLE] for name in base.CLIPS}
    taken = rest + fit.moves @ np.linalg.inv(turn).T
    trials = []
    for ramp, by_share in TRIALS:
        tried = belly.fitted(before, faces, share, rest, hulls, hull_edges, head, factors, ramp, PASSES, BY, ROUNDS, NEAR_ENOUGH, by_share=by_share)
        fifth.put(key, rest + tried.moves @ np.linalg.inv(turn).T)
        rested()
        points = base.drawn(skin)
        at_places = sixth.at_places(points, place, count)
        everything = moving.crossing(points, place, count, corners, index)
        one = {
            "ramp_m": ramp,
            "moved_by": "share" if by_share else "own skin whole",
            "off_most": min(tried.left),
            "skin_volume_m3": wrap.enclosed(points, faces),
            "at_rest": {"pairs": len(everything), "by_part": sixth.sided(everything, owner, names) if len(everything) else {}},
            "sampled": {"pairs": 0, "side_by_side": 0, "apart_at_rest": 0},
        }
        for name in base.CLIPS:
            base.play(new_rig, clips["belly"][name])
            for frame in sampled[name]:
                scene.frame_set(frame)
                everything = moving.crossing(base.drawn(skin), place, count, corners, index)
                limb = everything[weigh.against(everything, owner, names, LIMBS, BODY)]
                near = weigh.gap(at_places, welded, limb) < NEAR
                one["sampled"]["pairs"] += len(everything)
                one["sampled"]["side_by_side"] += int(near.sum())
                one["sampled"]["apart_at_rest"] += len(limb) - int(near.sum())
        trials.append(one)
        print(
            f"belly: tried · eased over {ramp:g} m, moved by {one['moved_by']} · {one['at_rest']['pairs']} pairs at rest, {one['at_rest']['by_part'].get('trunk', 0)} of them the trunk's own · "
            f"in {sum(len(frames) for frames in sampled.values())} frames {one['sampled']['pairs']} pairs, {one['sampled']['side_by_side']} side by side and {one['sampled']['apart_at_rest']} apart at rest"
        )
    fifth.put(key, taken)
    rested()
    if float(np.abs(base.drawn(skin) - after).max()) > 0:
        fail("the skin is not what was built once the trials are taken out of it")

    def through(points, key):
        """Every pair of triangles that cross, those of them between a limb and the body, and which of those lie side by side at rest."""
        everything = moving.crossing(points, place, count, corners, index)
        limb = everything[weigh.against(everything, owner, names, LIMBS, BODY)]
        return everything, limb, weigh.gap(here[key], welded, limb) < NEAR

    def seen(key, bones_too=False):
        """One animal as its rig draws it now, measured as the motion check measures it."""
        points = base.drawn(skins[key])
        everything, limb, near = through(points, key)
        one = {"points": points, "pairs": len(everything), "side_by_side": int(near.sum()), "apart_at_rest": len(limb) - int(near.sum())}
        one["kinds"] = sixth.sided(limb[~near], owner, names) if len(limb) else {}
        one["every_kind"] = sixth.sided(everything, owner, names) if len(everything) else {}
        one["volume_m3"], one["seams_open_m"] = wrap.enclosed(points, faces), motion.opened(points, place)
        if one["seams_open_m"] > moving.TOGETHER:
            fail(f"points of '{TITLES[key]}' that lie in one place at rest are {one['seams_open_m'] * 1000:.2f} mm apart")
        lines = motion.layered(points, faces, moving.STEP)
        if lines["open"] or abs(lines["whole"] / one["volume_m3"] - 1) > moving.AGREE:
            fail(f"lines sent through the skin of '{TITLES[key]}' find it to hold {lines['whole']:.4f} m3 and the sum {one['volume_m3']:.4f}")
        one["twice_m3"] = lines["again"]
        if bones_too:
            one["bones"] = seventh.covered(points, polygons, faces, hull_things[key])
        return one

    # At rest: both animals, with how far the published hulls stand outside each skin.
    at_rest = {}
    for key in KEYS:
        one = seen(key, bones_too=True)
        at_rest[key] = {
            "skin_volume_m3": one["volume_m3"],
            "twice_m3": one["twice_m3"],
            "crossing": {**{what: one[what] for what in ("pairs", "side_by_side", "apart_at_rest")}, "pairs_by_part": dict(sorted(one["every_kind"].items(), key=lambda item: (-item[1], item[0])))},
            "bones": one["bones"],
            "lowest_m": float(one["points"][:, 2].min()),
            "trunk_farthest_bone": farthest(one["points"], polygons, faces, trunk[key], about, axes, {"knees": eighth_cut, "belly": ninth_cut}[key]),
        }
        far = at_rest[key]["trunk_farthest_bone"]
        print(
            f"belly: at rest · {key} · {one['volume_m3']:.3f} m3 · {one['pairs']} pairs · the trunk's hull stands {far['outside_m'] * 100:.1f} cm outside the skin at most, "
            f"in slab {far.get('slab')}, {far.get('across_m', 0) * 100:+.0f} cm across and {far.get('above_the_hulls_middle_m', 0) * 100:+.0f} cm above the hull's middle"
        )
    floor = min(at_rest[key]["lowest_m"] for key in KEYS)

    # In motion: every frame of every clip. The eighth refit's animal must measure as that refit saved it.
    still = ~(size > 0)
    series = {name: {key: {"volume_m3": [], "twice_m3": [], "pairs": [], "side_by_side": [], "apart_at_rest": [], "kinds": [], "every_kind": []} for key in KEYS} for name in base.CLIPS}
    in_motion, by_frame, worst = {}, {}, {}
    still_apart = 0.0
    for name in base.CLIPS:
        for key in KEYS:
            base.play(rigs[key], clips[key][name])
        frames = asked[name]
        mine = series[name]["belly"]
        mine.update({"bones": [], "from_the_eighth_m": [], "belly_above_the_floor_m": []})
        for frame in frames:
            scene.frame_set(frame)
            found = {key: seen(key, bones_too=key == "belly") for key in KEYS}
            for key in KEYS:
                for what in ("volume_m3", "twice_m3", "pairs", "side_by_side", "apart_at_rest", "kinds", "every_kind"):
                    series[name][key][what].append(found[key][what])
            gone = np.linalg.norm(found["belly"]["points"] - found["knees"]["points"], axis=1)
            still_apart = max(still_apart, float(gone[still].max()))
            mine["bones"].append(found["belly"]["bones"])
            if found["belly"]["bones"][TRUNK]["farthest_surely_outside_m"] >= max(one[TRUNK]["farthest_surely_outside_m"] for one in mine["bones"]):
                # Where on the trunk its hull stands farthest out, as the trunk lies in this frame.
                posed_hulls, _, posed_head, posed_cut = cut_of("belly", found["belly"]["points"])
                posed_about, posed_axes = belly.laid(np.vstack(posed_hulls), posed_head)
                mine["farthest"] = {"frame": frame, **farthest(found["belly"]["points"], polygons, faces, trunk["belly"], posed_about, posed_axes, posed_cut)}
            mine["from_the_eighth_m"].append(float(gone.max()))
            mine["belly_above_the_floor_m"].append(float(found["belly"]["points"][moved][:, 2].min() - floor))
        if args.stride == 1:
            ours, saved = series[name]["knees"], told["by_frame"][name]["knees"]
            if any(ours[what] != saved[what] for what in ("pairs", "side_by_side", "apart_at_rest")) or base.differing(base.tidy(ours["twice_m3"]), saved["twice_m3"]):
                fail(f"in {name} the skin of '{TITLES['knees']}' does not measure as the eighth refit saved it")
        in_motion[name], by_frame[name] = {}, {"frames": frames}
        # The artist's animal, frame by frame, as the eighth refit measured and saved it.
        theirs = told["by_frame"][name]["original"]
        at = [told["by_frame"][name]["frames"].index(frame) for frame in frames]
        by_frame[name]["original"] = {what: [theirs[what][one] for one in at] for what in ("twice_m3", "pairs", "side_by_side", "apart_at_rest")}
        for key in KEYS:
            mine = series[name][key]
            by_frame[name][key] = {what: mine[what] for what in ("twice_m3", "pairs", "side_by_side", "apart_at_rest")}
            report = {
                "volume_m3": motion.over(mine["volume_m3"]),
                "twice_m3": motion.over(mine["twice_m3"]),
                "crossing": {what: motion.over(mine[what]) for what in ("pairs", "side_by_side", "apart_at_rest")},
            }
            every_kind = sorted({kind for kinds in mine["kinds"] for kind in kinds})
            mean = {kind: sum(kinds.get(kind, 0) for kinds in mine["kinds"]) / len(frames) for kind in every_kind}
            report["crossing"]["apart_at_rest_by_part_mean"] = dict(sorted(mean.items(), key=lambda item: (-item[1], item[0])))
            every_kind = sorted({kind for kinds in mine["every_kind"] for kind in kinds})
            mean = {kind: sum(kinds.get(kind, 0) for kinds in mine["every_kind"]) / len(frames) for kind in every_kind}
            report["crossing"]["pairs_by_part_mean"] = dict(sorted(mean.items(), key=lambda item: (-item[1], item[0])))
            lists = [report["volume_m3"], report["twice_m3"], *(report["crossing"][what] for what in ("pairs", "side_by_side", "apart_at_rest"))]
            if key == "belly":
                by_frame[name][key]["belly_above_the_floor_m"] = mine["belly_above_the_floor_m"]
                for what in ("farthest_outside_m", "farthest_surely_outside_m"):
                    report[f"bones_{what}"] = {region: max(one[region][what] for one in mine["bones"]) for region in mine["bones"][0]}
                report["bones_mistaken"] = {region: {"frames": sum(1 for one in mine["bones"] if one[region]["mistaken"]), "most_in_a_frame": max(one[region]["mistaken"] for one in mine["bones"])} for region in mine["bones"][0]}
                report["trunk_farthest_bone"] = mine["farthest"]
                report["from_the_eighth_m"] = motion.over(mine["from_the_eighth_m"])
                report["belly_above_the_floor_m"] = {"least": min(mine["belly_above_the_floor_m"]), "at_least": frames[int(np.argmin(mine["belly_above_the_floor_m"]))]}
                lists.append(report["from_the_eighth_m"])
            else:
                for what in ("bones_farthest_outside_m", "bones_farthest_surely_outside_m"):
                    report[what] = told["in_motion"][name]["knees"][what]
            for one in lists:
                one["at_most"] = frames[one["at_most"]]
            in_motion[name][key] = report
            crossing = report["crossing"]
            print(
                f"belly: {name} · {key} · {len(frames)} frames · crosses itself in {crossing['pairs']['mean']:.1f} pairs on average and {crossing['pairs']['most']:.0f} at most · "
                f"parts apart at rest {crossing['apart_at_rest']['mean']:.1f} and {crossing['apart_at_rest']['most']:.0f} · sheets side by side at rest {crossing['side_by_side']['mean']:.1f} and {crossing['side_by_side']['most']:.0f} · "
                f"up to {report['twice_m3']['most'] * 1000:.1f} litres held twice · the trunk's hull surely out by at most {report['bones_farthest_surely_outside_m'][TRUNK] * 100:.1f} cm"
            )
        in_motion[name]["original"] = {what: told["in_motion"][name]["original"][what] for what in ("volume_m3", "twice_m3", "crossing")}
        worst[name] = in_motion[name]["belly"]["crossing"]["apart_at_rest"]["at_most"]
    if still_apart > third.SAME:
        fail(f"skin that did not move at rest is {still_apart * 1000:.3f} mm from the eighth refit's in some frame")
    print(f"belly: skin that did not move at rest stays within {still_apart * 1000:.4f} mm of the eighth refit's in every frame measured")

    totals = {key: {what: int(sum(sum(by_frame[name][key][what]) for name in base.CLIPS)) for what in ("pairs", "side_by_side", "apart_at_rest")} for key in MEASURED}

    def row(values):
        return [float(value) for value in values]

    numbers = {
        "about": {
            "units": "metres and cubic metres, at the second refit's scale. Frames are counted from the start of each clip",
            "animals": "knees is the eighth refit's animal, unchanged. belly is a copy of it with its weights and its clips as they are and one more shape key. original is the artist's animal, taken frame by frame as the eighth refit measured and saved it",
            "method": "the trunk is cut into slabs across its length, as the by-direction studies cut it. In each slab the hull of the bones and the skin are known by how far each reaches from the middle of the hull's outline. The rule is the third by-direction study's: the hull's reach times one factor above its middle, one below and one to the sides. In each slab whose skin does not reach as far straight down as the rule gives, every height below the middle of the hull's outline is multiplied by one number. The skin that moves is the skin that was measured, which the body's own bones hold by half or more. The moves are evened as the fifth refit evened its own, which carries a little of them into the limbs' skin, and the numbers are found again from what is still missing",
            "trunk": "by slab, hips' end first. Heights are about the middle of the hull's points, as the third by-direction study gives them. deeper is the number each slab's heights below the hull's middle were multiplied by, and one where a slab was not asked. short_below_m is the rule's lowest point less the skin's: positive where the skin does not reach as far down. bone_below_skin_m is the hull's lowest point less the skin's: positive where the hull shows below the skin",
            "lowest_bone": "the slab where the hull reaches lowest. A hull's lowest point is a point of bone. bone_outside is negative where the skin covers it",
            "moved": "how the skin moved at rest. A point counts as moved if it moved more than a millimetre. sideways is across the trunk. above_the_hulls_middle_most_m is the most any point moved that lies more than each height above the middle of the hull's outline in its slab: evening carries a little of a move a few edges on. own_share is how much of a point the bones of the spine, head and tail hold",
            "at_rest": "both animals with no clip and no pose: what the skin holds, how it crosses itself, and by region how far the published hulls stand outside it, as the seventh refit measures that. trunk_farthest_bone is the corner of the trunk's hull that stands farthest outside the skin and where it is: its slab, how far along the trunk from the hips' end, and how far across and above the middle of the hull's outline in that slab",
            "in_motion": "over every frame of each clip, as the motion check measures it. trunk_farthest_bone is the frame in which the trunk's hull stands farthest outside the skin and where on the trunk that corner is, as at rest. Both animals are measured standing where the seventh refit's stands, and each is moved to a stand of its own afterwards. A pair is side by side or apart at rest by its own animal's skin at rest. from_the_eighth_m is the farthest any point of this skin lies from the eighth refit's in a frame, and belly_above_the_floor_m how high the lowest moved point is above the lowest point of the skin at rest",
            "checks": "cut_as_saved_m is the most the eighth refit's trunk cuts here from where the third by-direction study saved it. mixed_apart_m is the most Blender's mix of the shape keys lies from the skin the arithmetic gives. still_apart_m is the most, in any frame measured, that a point which did not move at rest lies from the eighth refit's",
            "trials": "what else was tried: other lengths over which the move eases to nothing beyond the hull's ends, and every point moved by the share of it the body's bones hold in place of the body's own skin moved whole. The first is what was built. Each is fitted as the built one is, then measured at rest and in one frame in forty of each clip, and eighth is the eighth refit's animal in those frames. off_most is the most a slab's lowest point ends from where it is wanted, as a share of its reach",
            "by_frame": "frames is the frames measured. For all three animals, frame by frame: every pair, the pairs side by side at rest, the pairs apart at rest and the space held twice",
        },
        "version": VERSION,
        "source": {
            "model": told["source"]["model"],
            "model_sha256": told["source"]["model_sha256"],
            "skeleton": told["source"]["skeleton"],
            "built_on": eighth.VERSION,
            "study_of_that_sha256": study_sha256,
            "numbers_of_that": str(args.numbers.resolve().relative_to(ROOT)),
            "numbers_sha256": hashlib.sha256(args.numbers.read_bytes()).hexdigest(),
            "rule": str(args.rule.resolve().relative_to(ROOT)),
            "rule_sha256": hashlib.sha256(args.rule.read_bytes()).hexdigest(),
            "factors": {"above": factors[0], "below": factors[1], "sides": factors[2]},
        },
        "metres_for_one_file_unit": scale,
        "settings": {
            "slabs": belly.SLABS,
            "ways_round_a_slab": belly.WAYS,
            "own_share_least": belly.OWN,
            "ramp_m": RAMP,
            "evened_passes": PASSES,
            "evened_by": BY,
            "rounds_at_most": ROUNDS,
            "near_enough": NEAR_ENOUGH,
            "within": WITHIN,
            "moved_m": MOVED,
            "high_m": HIGH,
            "sideways_m": SIDEWAYS,
            "near_m": NEAR,
            "limbs": list(LIMBS),
            "body": list(BODY),
            "one_frame_in": args.stride,
            "shape_key": SHAPE,
        },
        "skin": {"points": len(rest), "places": count, "triangles": len(faces), "bones": len(held_by), "shape_keys": len(blocks)},
        "trunk": {
            "along_m": row(along),
            "hull_top_m": row(level + eighth_cut.hull[:, up_]),
            "hull_bottom_m": row(level - eighth_cut.hull[:, down]),
            "predicted_top_m": row(level + guess[:, up_]),
            "predicted_bottom_m": row(level - guess[:, down]),
            "skin_top_m": {"knees": row(level + eighth_cut.skin[:, up_]), "belly": row(level + ninth_cut.skin[:, up_])},
            "skin_bottom_m": {"knees": row(level - eighth_cut.skin[:, down]), "belly": row(level - ninth_cut.skin[:, down])},
            "short_below_m": {"knees": row((guess - eighth_cut.skin)[:, down]), "belly": row((guess - ninth_cut.skin)[:, down])},
            "bone_below_skin_m": {"knees": row((eighth_cut.hull - eighth_cut.skin)[:, down]), "belly": row((ninth_cut.hull - ninth_cut.skin)[:, down])},
            "asked": [bool(one) for one in fit.asked],
            "deeper": row(fit.deeper),
            "left_after_each_round": list(fit.left),
            "off_where_asked": {"most": float(np.abs(off[fit.asked]).max()), "middle": float(np.median(np.abs(off[fit.asked])))},
            "width_m": {"knees": row(eighth_cut.skin[:, 0] + eighth_cut.skin[:, belly.WAYS // 2]), "belly": row(ninth_cut.skin[:, 0] + ninth_cut.skin[:, belly.WAYS // 2])},
        },
        "lowest_bone": low,
        "moved": {
            "points": int(moved.sum()),
            "of": len(size),
            "most_m": float(size.max()),
            "mean_where_moved_m": float(size[moved].mean()),
            "sideways_most_m": sideways,
            "upward_most_m": float(moves[:, 2].max()),
            "above_the_hulls_middle_most_m": {f"{int(above * 100)} cm": float(size[height > above].max()) for above in (0.0, 0.1, HIGH)},
            "points_above_the_hulls_middle": int((moved & (height > 0)).sum()),
            "own_share_under_half": {"points": int((moved & (share < belly.OWN)).sum()), "most_m": float(size[share < belly.OWN].max())},
            "own_share_none": {"points": int((moved & (share == 0)).sum()), "most_m": float(size[share == 0].max())},
        },
        "checks": {"cut_as_saved_m": apart, "mixed_apart_m": mixed_apart, "still_apart_m": still_apart},
        "at_rest": at_rest,
        "totals": totals,
        "trials": {
            "one_frame_in": SAMPLE,
            "frames": {name: sampled[name] for name in base.CLIPS},
            "eighth": {what: int(sum(told["by_frame"][name]["knees"][what][told["by_frame"][name]["frames"].index(frame)] for name in base.CLIPS for frame in sampled[name])) for what in ("pairs", "side_by_side", "apart_at_rest")},
            "eighth_at_rest": {"pairs": at_rest["knees"]["crossing"]["pairs"], "by_part": at_rest["knees"]["crossing"]["pairs_by_part"]},
            "tried": trials,
        },
        "clips": {name: {"frames_measured": len(by_frame[name]["frames"]), "plays": plays[name].name} for name in base.CLIPS},
        "in_motion": in_motion,
        "by_frame": by_frame,
    }
    numbers = base.tidy(numbers)
    saved = args.out / "refit.json"
    if args.verify:
        wrong = base.differing(numbers, json.loads(saved.read_text(encoding="utf-8")))
        if wrong:
            fail("the numbers differ from the saved ones:\n  " + "\n  ".join(wrong[:20]))
        print(f"belly: the numbers agree with {saved.name}")
        if args.no_views and not args.film:
            return
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
        # The charts are drawn from the numbers as they are saved, so they cannot say anything else.
        (args.out / "belly.svg").write_text(chart.figure(numbers, **drawing.IN_MOTION), encoding="utf-8")
        (args.out / "trunk.svg").write_text(drawing.trunk(numbers), encoding="utf-8")

    made = args.build
    made.mkdir(parents=True, exist_ok=True)
    scratch = made / "views"
    # Measured. Now each animal goes to a stand of its own: the eighth refit's back where it stood.
    was.location = knees_home
    stand.location = home
    bpy.context.view_layer.update()
    stands = {key: rigs[key].parent.location.copy() for key in KEYS}

    # A studio of this study's own. Everything but the two animals drawn is put away.
    marks_group = bpy.data.collections.new("Marks · belly")
    scene.collection.children.link(marks_group)
    for group in scene.collection.children:
        group.hide_render = group not in (*(groups[key] for key in KEYS), *(hull_groups[key] for key in KEYS), marks_group)
    base.CREDIT = CREDIT
    studio_group = bpy.data.collections.new("Studio · belly")
    scene.collection.children.link(studio_group)
    reach = rest[:, 1] * scale
    wide = float(reach.max() - reach.min()) / 0.92
    middle_y = float(reach.max() + reach.min()) / 2
    studio = base.Studio(scene, wide, (0.0, middle_y, 0.18 * wide), studio_group)
    studio.credit.data.body = CREDIT
    hip = base.head_of(rig, f"{eighth.THIGH}.L") * scale
    quarter = {"round_": math.radians(-38), "tilt": base.TILT}
    behind = {"zoom": 11.5 / wide, "focus": (0.0, float(hip[1]) + 0.3, float(hip[2]) - 0.8), "round_": math.radians(118), "tilt": math.radians(24)}
    left = {"zoom": 6.4 / wide, "focus": (0.0, float(hip[1]) - 1.2, float(hip[2]) - 0.7)}
    right = {"zoom": 6.4 / wide, "focus": (0.0, float(hip[1]) - 1.2, float(hip[2]) - 0.7), "round_": math.radians(180)}
    back = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]), float(hip[2]) - 0.9), "round_": math.radians(90)}
    front = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]), float(hip[2]) - 0.9), "round_": math.radians(-90)}
    under = {"zoom": 6.4 / wide, "focus": (0.0, float(hip[1]) - 0.8, float(hip[2]) - 0.7), "round_": math.radians(-110), "tilt": math.radians(-25)}
    high = wide * base.HEIGHT / base.WIDTH
    sheet = bpy.data.meshes.new("Plate · belly")
    sheet.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet.materials.append(bpy.data.materials.new("Plate · belly"))
    sheet.materials[0].diffuse_color = second.PLATE
    plate = bpy.data.objects.new("View · plate", sheet)
    studio_group.objects.link(plate)
    plate.parent, plate.color = studio.overlay, second.PLATE
    plate.location = (-wide / 2, high / 2 - 0.066 * wide, -1.01)
    foot = bpy.data.objects.new("View · plate at the foot", sheet)
    studio_group.objects.link(foot)
    foot.parent, foot.color = studio.overlay, second.PLATE
    foot.location, foot.scale = (-wide / 2, -high / 2, -1.01), (wide, 0.066 * wide, 1.0)
    painted = {key: [thing for thing in groups[key].objects if thing.type == "MESH" and thing not in floors] for key in KEYS}
    bone_hulls = {key: [thing for thing in hull_groups[key].objects if not thing.name.startswith("Envelope")] for key in KEYS}
    for key in KEYS:
        for thing in hull_groups[key].objects:
            thing.hide_render = True
    marks = {}

    def show(key, look=False, floor=True, near=False):
        """One animal alone: painted, as a ghost with its bones, or as a ghost with the triangles that cross marked."""
        plate.hide_render = not near
        foot.hide_render = not (near and key == KEYS[-1])
        plate.scale = ((0.04 + 0.0118 * len(TITLES[key])) * wide, 0.066 * wide, 1.0)
        for other in KEYS:
            groups[other].hide_render = other != key
            hull_groups[other].hide_render = not (look == "bones" and other == key)
            for thing in bone_hulls[other]:
                thing.hide_render = not (look == "bones" and other == key)
        for other, thing in marks.items():
            thing.hide_render = not (look == "crossing" and other == key)
        # Seen from below, a floor would hide the animal.
        floor = floor and "below" not in studio.caption.data.body
        for thing in floors:
            thing.hide_render = not floor
        scene.display.shading.color_type = "OBJECT" if look else "TEXTURE"
        for thing in painted[key]:
            thing.color = base.GHOST if look else (1.0, 1.0, 1.0, 1.0)
        studio.title.data.body = TITLES[key]
        # The stacked picture carries the caption and the credit once, at its foot.
        studio.caption.hide_render = studio.credit.hide_render = key != KEYS[-1]

    def pose(name, time):
        """Both animals at one moment of a clip, or at rest where no clip is named."""
        for key in KEYS:
            if name is None:
                base.at_rest(rigs[key])
            else:
                base.play(rigs[key], clips[key][name])
        base.moment(scene, time)
        bpy.context.view_layer.update()

    def marked():
        """The triangles of each animal that cross another of its own, as it stands now, to be drawn in the ghost of it."""
        for thing in marks.values():
            bpy.data.objects.remove(thing)
        marks.clear()
        for key in KEYS:
            points = base.drawn(skins[key])
            pairs = moving.crossing(points, place, count, corners, index)
            some = faces[np.unique(pairs)] if len(pairs) else faces[:0]
            mesh = bpy.data.meshes.new(f"Crossing · {key}")
            mesh.from_pydata([tuple(point) for point in points[some].reshape(-1, 3)], [], [tuple(range(3 * at, 3 * at + 3)) for at in range(len(some))])
            marks[key] = bpy.data.objects.new(f"Crossing · {key}", mesh)
            marks_group.objects.link(marks[key])
            marks[key].color = moving.MARK

    if not args.no_views:
        scratch.mkdir(parents=True, exist_ok=True)
        views = [
            ("rest", None, 0, {}, False, "At rest · from the left"),
            ("rest-bones", None, 0, left, "bones", "At rest · the trunk from the left · the published bone hulls in a ghost of the skin"),
            ("rest-bones-under", None, 0, under, "bones", "At rest · the trunk from the front, the right and below · the bone hulls in a ghost of the skin"),
            ("rest-left", None, 0, left, False, "At rest · the trunk from the left"),
            ("rest-under", None, 0, under, False, "At rest · the trunk from the front, the right and below"),
            ("rest-behind", None, 0, back, False, "At rest · the legs from behind"),
            ("rest-front", None, 0, front, False, "At rest · the legs from the front"),
        ]
        views += [(name.split("_")[1].lower(), name, frame, {}, False, f"{name.split('_')[1]} · frame {frame}") for name, frame in moving.STILLS.items()]
        for name in base.CLIPS:
            clip, frame = name.split("_")[1], worst[name]
            meets = ", where a limb meets the body most" if in_motion[name]["belly"]["crossing"]["apart_at_rest"]["most"] else ""
            views += [
                (f"{clip.lower()}-right", name, frame, right, False, f"{clip} · frame {frame}{meets} · the trunk from the right"),
                (f"{clip.lower()}-crossing-right", name, frame, right, "crossing", f"{clip} · frame {frame} · from the right · triangles that pass through others, marked"),
            ]
        for label, name, frame, angle, look, caption in views:
            pose(name, frame)
            if look == "crossing":
                marked()
            studio.caption.data.body = caption
            rows = []
            for key in KEYS:
                show(key, look, floor=angle.get("tilt", 0.0) >= 0, near="zoom" in angle)
                studio.look(stands[key], **angle)
                rows.append(scratch / f"{label}-{key}.png")
                studio.draw(rows[-1])
            base.stacked(rows, (scratch if args.verify else args.out) / f"{label}.webp")
        print(f"belly: {len(views)} pictures")

    if args.film:
        lengths_of = {name: float(plays[name].frame_range[1]) for name in base.CLIPS}
        scenes = [
            ("Idle", "01_Idle", 1, {}, False),
            ("Walk", "02_Walk", 2, {}, False),
            ("Walk · the trunk from the front, the right and below", "02_Walk", 2, under, False),
            ("Walk · the legs from behind", "02_Walk", 2, back, False),
            ("Run · the trunk from the left", "03_Run", 4, left, False),
            ("Attack", "04_Attack", 1, {}, False),
            ("Attack · from the right · triangles that pass through others, marked", "04_Attack", 1, right, "crossing"),
        ]
        moving.film(args, studio, show, pose, marked, stands, lengths_of, quarter, behind, made, drawn=KEYS, called=MOVIE, scenes=scenes)

    # Leave the study with every animal showing and painted.
    for thing in marks.values():
        bpy.data.objects.remove(thing)
    marks.clear()
    show(KEYS[-1], False)
    bpy.data.collections.remove(marks_group)
    foot.hide_render = plate.hide_render = True
    for group in scene.collection.children:
        # The earlier studios stay put away: their words would hang in this one's views.
        group.hide_render = group.hide_viewport = group.name.startswith("Studio") and group is not studio_group
    for key in KEYS:
        for thing in hull_groups[key].objects:
            thing.hide_render = False
    studio.caption.hide_render = studio.credit.hide_render = False
    pose(None, 0)
    studio.caption.data.body = "At rest · from the left"
    studio.look(stands["belly"])
    notes = bpy.data.texts.new("Read me · belly")
    notes.write(
        "\n".join(
            [
                "Ten copies of the licensed adult, all in metres. The first nine",
                "are the eighth refit's and are unchanged: see 'Read me · knees'.",
                f"'{TITLES['belly']}' is a copy of the ninth with its",
                "weights and its clips as they are and one more shape key,",
                f"'{SHAPE}'. Set that key to nothing and it is the",
                "eighth refit's skin, point for point.",
                "",
                "The key makes the trunk deeper below the middle of the hull of its",
                "bones, slab by slab, until its lowest point lies where the hull's",
                f"lowest point times {factors[1]:.2f} puts it. That factor and two more were",
                "learned from the scanned trunks of an alligator, a caiman and a",
                "chicken. The back does not move and the trunk is no wider. The",
                "numbers are in refit.json.",
                "",
                "Three small living animals stand for one very large extinct one,",
                "and a hull is not the bones: where it bridges a hollow it lies",
                "outside them.",
                "",
                "Model by AnimalAnimator.com, CC BY 4.0. Bone hulls adapted from",
                "Dempsey (2025), Dinosaur Convex Hull Volumes, Figshare 27283401",
                "version 2, CC BY 4.0. Living animals' hulls and skins from Macaulay",
                "et al. (2023), University of Liverpool DataCat 2164, CC BY 4.0.",
                "No specialist has reviewed this study.",
            ]
        )
        + "\n"
    )
    if args.verify:
        # A check leaves the built study as it was.
        return
    path = (made / "adult-belly.blend").resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    name = max(base.CLIPS, key=lambda one: in_motion[one]["belly"]["crossing"]["pairs"]["most"])
    frame = in_motion[name]["belly"]["crossing"]["pairs"]["at_most"]
    reopened(path, control.name, skin.name, held_by, shares, name, frame, by_frame[name]["frames"].index(frame), plays[name].name, numbers)
    print(f"belly: study saved as {made / 'adult-belly.blend'} and reopened")


def reopened(path, control, belly_skin, held_by, shares, clip, frame, at, plays, numbers):
    """Open the saved study again and check that it holds what was built."""
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    first, skin = bpy.data.objects.get(control), bpy.data.objects.get(belly_skin)
    if first is None or skin is None:
        fail("the saved study has lost an animal")
    if TITLES["belly"] not in [group.name for group in skin.users_collection]:
        fail(f"the saved skin is not in the collection '{TITLES['belly']}'")
    if np.abs(base.weights(first, held_by) - shares).max() > 1e-6 or np.abs(base.weights(skin, held_by) - shares).max() > 1e-6:
        fail("the saved study has not the eighth refit's weights on both skins")
    mine, theirs = skin.data.shape_keys.key_blocks, first.data.shape_keys.key_blocks
    if len(mine) != len(theirs) + 1 or mine[-1].name != SHAPE or abs(mine[-1].value - 1) > 1e-6:
        fail(f"the saved skin has not the eighth refit's shape keys and '{SHAPE}' after them")
    if any(abs(a.value - b.value) > 1e-6 or np.abs(third.keyed(a) - third.keyed(b)).max() > 0 for a, b in zip(list(mine)[:-1], theirs, strict=True)):
        fail("the saved skin has not the eighth refit's shape keys as they were")
    if bpy.data.actions.get(plays) is None:
        fail("the saved study has lost a clip")
    faces = second.triangles(skin.data)
    place, count, corners, index = moving.joined(third.keyed(mine[0]), faces)
    for thing in (first, skin):
        base.play(thing.parent, bpy.data.actions[plays])
    seventh_stand = bpy.data.collections[TITLES["shared"]].objects
    measured_at = next(thing for thing in seventh_stand if thing.type == "ARMATURE").parent.location.copy()
    if abs(skin.parent.parent.location[0] - first.parent.parent.location[0] - 2 * base.APART) > 1e-6:
        fail("the saved animal is not on a stand of its own, six metres along from the eighth refit's")
    # Both were measured standing where the seventh refit's stands, so they are counted there. Nothing is saved.
    skin.parent.parent.location = first.parent.parent.location = measured_at
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    for thing, key in ((first, "knees"), (skin, "belly")):
        pairs = len(moving.crossing(base.drawn(thing), place, count, corners, index))
        if pairs != numbers["by_frame"][clip][key]["pairs"][at]:
            fail(f"in frame {frame} of {clip} the saved skin of '{key}' crosses itself in {pairs} pairs, not {numbers['by_frame'][clip][key]['pairs'][at]}")
    names = [thing.name for thing in bpy.data.collections[BONES["belly"]].objects]
    if not any(name.startswith("Torso 1") for name in names):
        fail("the saved study has lost the bone hulls")
    note = bpy.data.texts.get("Read me · belly")
    if note is None or TITLES["belly"] not in note.as_string():
        fail("the saved study has lost its note")


if __name__ == "__main__":
    main()
