"""Bring the refitted adult's flanks out over the bones of its trunk, to where three living animals put a skin.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_flank.py

The ninth refit brought the belly down to where the third by-direction
study's rule puts it and left the width alone. It said what that left:
the hull of the trunk's bones still stood outside the skin at the
shoulders' end, to one side. In the fore half of the trunk the skin lies
2% to 7% beyond the hull straight to a side, where three living animals'
lies 18% beyond it, and on the left the hull's widest corners stand up
to 6 cm outside the skin.

This opens the study `rex_knees_again.py` built and adds one more
animal: a copy of its last one, with its weights and its clips as they
are, and one more shape key. `refit_flank_maths.py` cuts the trunk as
the by-direction studies cut it and takes each side of each slab by
itself. Where a side's skin does not reach as far straight to that side
as the rule gives, every distance across from the middle of the hull's
outline, on that side, is multiplied by one number, so that the widest
point comes to where the rule puts it. A point takes of that move the
share of the sides in its direction from the middle, as the rule blends
its three factors: all of it straight to a side, half at 45 degrees and
none straight above or below. Nothing moves up, down or along the trunk.

The skin that moves is the skin that was measured: what the body's own
bones hold by half or more. Of that, the skin beside a limb stays with
the limb, as the fifth refit had it: all of it where it touches a
limb's own skin, none of it REACH metres away, easing between. Without
that a wider chest goes out through the arm that lies against it. The
moves are evened as the fifth refit evened its own, and the numbers are
found again until nothing is missing.

The run fails if the trunk does not cut here as the ninth refit saved
it, if Blender's own mix of the shape keys is not the skin the
arithmetic gives, if a side's widest point ends farther than WITHIN of
its reach from where it is wanted, if a point has moved up, down or
along the trunk, if the back or the belly reaches other than it did, if
the hull stands no less far outside the skin than it did, if skin that
did not move at rest moves in any frame of any clip, or if the tenth
refit's skin does not measure in every frame as that refit saved it.

TRIALS lists what else is tried: the move not tapered by direction,
other reaches beside a limb or none, a point moved by its share, and the
factor of the animal whose skin lies nearest its bones in place of the
rule's. Every trial is
fitted as the built one is and measured at rest and in one frame in
SAMPLE, so the saved numbers say what the built setting was chosen
over.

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

import refit_belly_maths as belly
import refit_flank_chart as drawing
import refit_flank_maths as flank
import refit_motion_chart as chart
import refit_motion_maths as motion
import refit_weight_maths as weigh
import refit_wrap_maths as wrap
import rex_belly as ninth
import rex_body as second
import rex_folds as sixth
import rex_knees as eighth
import rex_knees_again as tenth
import rex_motion as moving
import rex_parts as fourth
import rex_refit as base
import rex_seat as fifth
import rex_skins as arrays
import rex_weights as seventh
import rex_wrap as third

VERSION = "refit-v11"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
STUDY = tenth.BUILD / "adult-knees-again.blend"
TENTH = tenth.REVIEW / "refit.json"
NINTH = ninth.REVIEW / "refit.json"
RULE = ninth.RULE
# The rule that study chose, and the animal of its three whose skin lies nearest its bones to the sides.
CHOSEN = ninth.CHOSEN
# The animals drawn one above another and measured in every frame. The artist's is taken as the tenth refit saved it.
KEYS = ("again", "flank")
MEASURED = ("original", *KEYS)
TITLES = {
    "original": tenth.TITLES["original"],
    "shared": tenth.TITLES["shared"],
    "again": tenth.TITLES[tenth.AFTER],
    "flank": "Flank brought out over its bones",
}
BONES = {"again": tenth.BONES[tenth.AFTER], "flank": "Bones · published hulls · flank"}
CREDIT = ninth.CREDIT
# The shape key this refit adds.
SHAPE = "Flank over its bones"
TRUNK = ninth.TRUNK
LIMBS, BODY, NEAR = seventh.LIMBS, seventh.BODY, seventh.NEAR
# Metres. Beyond either end of the trunk's hull the move eases to nothing over this, as the ninth refit's does.
RAMP = ninth.RAMP
# Metres from a limb's own skin over which the body's skin stays with that limb, less and less: the fifth refit's reach.
REACH = fifth.REACH
# The moves are evened as the fifth refit evened its own.
PASSES, BY = fifth.PASSES, fifth.BY
# The numbers are found again at most this many times, and no more once nothing is this share of its reach off.
ROUNDS = ninth.ROUNDS
NEAR_ENOUGH = ninth.NEAR_ENOUGH
# The run fails if a side's widest point ends farther than this share of its reach from where it is wanted. A slab's
# widest point can lie at its end, where its number is half its neighbour's, so two slabs side by side cannot both be exact.
WITHIN = 0.03
# Metres. The trunk must cut here as the ninth refit saved it to within this. Saved numbers keep five figures, so a
# length of a few metres is known to a twentieth of a millimetre.
AS_SAVED = 6e-5
# Metres. A point that moves less than this is not counted as moved, and none may move this far up, down or along the trunk.
MOVED = 1e-3
STRAIGHT = 1e-4
# What the self-test's made-up solids, which slope more steeply than a trunk, may leave.
STEEP = 0.05
# What is built, and what else is tried and measured at rest and in one frame in SAMPLE of each clip: whose factor for the
# sides, whether a point moves by its share, whether the move is tapered by direction, and over how many metres the skin
# beside a limb stays with it (nothing: none of it stays). The first is what is built.
BUILT = {"sides": "three", "by_share": False, "by_direction": True, "reach_m": REACH}
TRIALS = (
    BUILT,
    {"sides": "three", "by_share": False, "by_direction": False, "reach_m": REACH},
    {"sides": "three", "by_share": False, "by_direction": True, "reach_m": 0.3},
    {"sides": "three", "by_share": False, "by_direction": True, "reach_m": 0.15},
    {"sides": "three", "by_share": False, "by_direction": True, "reach_m": 0.0},
    {"sides": "three", "by_share": False, "by_direction": False, "reach_m": 0.0},
    {"sides": "three", "by_share": True, "by_direction": True, "reach_m": 0.0},
    {"sides": "least", "by_share": False, "by_direction": True, "reach_m": REACH},
)
SAMPLE = 8
MOVIE = "tyrannosaurus-flank.mp4"


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the study rex_knees_again.py built")
    parser.add_argument("--numbers", type=Path, default=TENTH, help="the tenth refit's numbers")
    parser.add_argument("--ninth", type=Path, default=NINTH, help="the ninth refit's numbers")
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
    raise SystemExit(f"rex_flank: {message}")


def limbs_of(faces, share):
    """The triangles of a skin that are a limb's own: every corner held by the body's own bones by less than half."""
    return faces[(share[faces] < belly.OWN).all(axis=1)]


def staying(points, faces, share, reach):
    """How much of each point of a skin stays with a limb: all of it where it touches a limb's own skin, none `reach` away.

    Nothing stays where no reach is given. The distance is to the
    nearest point of a limb's own triangles, by Blender's own tree of
    them, as the fifth refit measures it.
    """
    if reach <= 0:
        return np.zeros(len(points))
    return wrap.beside(fifth.distance_to(points, limbs_of(faces, share)), reach)


def standing_out(points, polygons, faces, hulls, about, axes, cut):
    """Every corner of a region's hulls that stands outside a skin: how many, how far at most, and in which slabs on which side.

    Found as the seventh refit finds its farthest: rays say which
    corners are outside, and the winding number of the skin about a
    corner has to agree.
    """
    tree = BVHTree.FromPolygons([tuple(point) for point in points], polygons)
    slabs = len(cut.middle)
    by_slab = np.zeros((slabs, 2), dtype=int)
    count = total = 0
    most = 0.0
    for thing, corners in hulls:
        now = ninth.placed(thing, corners)
        total += len(now)
        out = base.proud(tree, now)
        asked = np.flatnonzero(out > 0)
        if not len(asked):
            continue
        sure = asked[weigh.wound(points, faces, now[asked]) < 0.5]
        if not len(sure):
            continue
        own = (now[sure] - about) @ axes
        slab = np.clip(((own[:, 1] - cut.bounds[0]) / (cut.bounds[-1] - cut.bounds[0]) * slabs).astype(int), 0, slabs - 1)
        left = own[:, 0] < cut.middle[slab, 0]
        np.add.at(by_slab, (slab, left.astype(int)), 1)
        count += len(sure)
        most = max(most, float(out[sure].max()))
    return {
        "corners": count,
        "of": total,
        "farthest_m": most,
        "by_slab": {str(slab): {"right": int(by_slab[slab, 0]), "left": int(by_slab[slab, 1])} for slab in range(slabs) if by_slab[slab].any()},
    }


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

    # A trunk 3 m long that stands 5 m along the scene: bones 60 cm wide and a skin 66 cm wide, where the rule wants 71.
    at = (5.0, 0.0, 2.0)
    hull = solid("Bones", (0.3, 1.5, 0.5), at, u_segments=24, v_segments=12)
    skin = solid("Skin", (0.33, 2.0, 0.6), at, u_segments=48, v_segments=24)
    bpy.context.view_layer.update()
    faces = second.triangles(skin.data)
    polygons = [tuple(face.vertices) for face in skin.data.polygons]
    stored = base.stored(skin)
    points = ninth.placed(skin, stored)
    bones, bone_edges = ninth.placed(hull, base.stored(hull)), ninth.edges_of(hull)
    head = np.array([5.0, 3.0, 2.0])
    # The underside of the skin is a limb's: the body's bones hold none of it.
    share = np.where(points[:, 2] < 1.65, 0.0, 1.0)
    factors = (1.08, 1.04, 1.18)
    about, axes = belly.laid(bones, head)
    to = list(flank.sides())

    fit = flank.fitted(points, faces, share, stored, [bones], [bone_edges], head, factors, 0.3, PASSES, BY, ROUNDS, NEAR_ENOUGH)
    if not fit.asked.any() or fit.asked.all():
        fail("self-test: a skin wider than its bones at its ends and narrower between is asked for everywhere or nowhere")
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
    off = float(np.abs(after.skin[:, to][fit.asked] / fit.guess[:, to][fit.asked] - 1).max())
    if off > STEEP:
        fail(f"self-test: the mixed skin's widest point is {off:.3%} of its reach from where it is wanted")
    # Blender's own knife cuts the whole skin, the limb's part too. The limb's part lies under the trunk and is no wider.
    round_ = belly.outward()
    theirs = ninth.bisected(skin, mixed, about, axes, float(after.bounds[10]), float(after.bounds[11]))
    knife = belly.reach(theirs - after.middle[10], round_)[to]
    if float(np.abs(knife - after.skin[10, to]).max()) > 1e-5:
        fail(f"self-test: Blender's own knife finds the moved skin's widest points {float(np.abs(knife - after.skin[10, to]).max()):.2e} m from the arithmetic's")
    moves = fit.moves
    most = float(np.abs(moves).max())
    if float(np.abs(moves[:, 1:]).max()) > 1e-9:
        fail("self-test: a point has moved up, down or along the trunk")
    if float(np.abs(after.skin[:, [belly.UP, belly.DOWN]] - fit.before.skin[:, [belly.UP, belly.DOWN]]).max()) > 1e-5:
        fail("self-test: the back or the belly reaches other than it did")
    limb = float(np.abs(moves[share == 0]).max())
    if not 0 < limb < 0.75 * most:
        fail(f"self-test: the limb's skin moves {limb:.3f} m where the body's moves {most:.3f} m")
    # The bones' corners that stood outside the skin are counted, and fewer stand outside the moved one.
    cut = fit.before
    narrow = solid("Narrow", (0.28, 2.0, 0.6), at, u_segments=48, v_segments=24)
    bpy.context.view_layer.update()
    thin = ninth.placed(narrow, base.stored(narrow))
    out = standing_out(thin, polygons, faces, [(hull, base.stored(hull))], about, axes, cut)
    sides_out = [sum(one[side] for one in out["by_slab"].values()) for side in ("right", "left")]
    if not out["corners"] or not 0.015 < out["farthest_m"] < 0.021 or sum(sides_out) != out["corners"] or abs(sides_out[0] - sides_out[1]) > 0.2 * out["corners"]:
        fail(f"self-test: bones 2 cm wider than a skin stand outside it in {out['corners']} corners, {out['farthest_m']:.4f} m at most, {sides_out} to the two sides: {out['by_slab']}")
    if standing_out(mixed, polygons, faces, [(hull, base.stored(hull))], about, axes, cut)["corners"]:
        fail("self-test: bones stand outside a skin that is wider than they are")
    # What stays with a limb: all of the skin where it touches the limb's own, none of it a reach away.
    stays = staying(points, faces, share, 0.4)
    touching = (share == 0) | (points[:, 2] < 1.66)
    if float(stays[touching].min()) < 0.99 or float(stays[points[:, 2] > 2.2].max()) > 0 or staying(points, faces, share, 0.0).any():
        fail("self-test: the skin that stays with a limb is not all of it where they touch and none of it a reach away")
    kept = flank.fitted(points, faces, share, stored, [bones], [bone_edges], head, factors, 0.3, PASSES, BY, ROUNDS, NEAR_ENOUGH, stays=stays)
    low, high = (points[:, 2] < 1.8) & (share > 0), points[:, 2] > 2.2
    if float(np.abs(kept.moves[low]).max()) > 0.6 * float(np.abs(fit.moves[low]).max()) or float(np.abs(kept.moves[high]).max()) < 0.5 * float(np.abs(fit.moves[high]).max()):
        fail("self-test: skin that stays with a limb moves as far as it did, or the skin far from the limb does not move")
    print(
        "rex_flank: self-test passed · Blender's mix of the keys is the arithmetic's skin · Blender's own knife finds the widest points where the arithmetic has them · "
        f"the widest point of {int(fit.asked.sum())} sides of slabs comes within {off:.2%} of where it is wanted in {len(fit.left)} rounds · "
        f"nothing moves up, down or along · a limb's skin moves {limb * 100:.1f} cm where the flank moves {most * 100:.1f} cm · "
        f"bones 2 cm wider than a skin stand outside it in {out['corners']} corners and in none of the moved one · skin beside a limb stays with it"
    )


# --- the study ---------------------------------------------------------------


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    if not args.study.exists():
        fail(f"{args.study} is missing: build the tenth refit first (just rex-knees-again)")
    if args.stride < 1 or args.every < 1:
        fail("a stride and a step must be at least one frame")
    told = json.loads(args.numbers.read_text(encoding="utf-8"))
    earlier = json.loads(args.ninth.read_text(encoding="utf-8"))
    ruled = json.loads(args.rule.read_text(encoding="utf-8"))
    if ruled["chosen_rule"] != CHOSEN:
        fail(f"{args.rule} does not choose the rule of three factors")
    every = ruled["factors_of_the_chosen_rule"]
    three = every["from_all"]
    factors = (three["above"], three["below"], three["sides"])
    animals = {name: one["sides"] for name, one in every.items() if name != "from_all"}
    least_of = min(animals, key=lambda name: animals[name])
    sides_of = {"three": factors[2], "least": animals[least_of]}
    if told["source"]["factors"] != earlier["source"]["factors"] or base.differing(base.tidy({"above": factors[0], "below": factors[1], "sides": factors[2]}), told["source"]["factors"]):
        fail("the tenth refit was not built with the rule's factors as they stand")
    study_sha256 = hashlib.sha256(args.study.read_bytes()).hexdigest()
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene

    # The animals of the tenth refit's study that are used here: the artist's, the seventh refit's for its stand, and the tenth's.
    groups, rigs, skins = {}, {}, {}
    for key in ("original", "shared", "again"):
        groups[key] = bpy.data.collections.get(TITLES[key])
        if groups[key] is None:
            fail(f"{args.study.name} has no '{TITLES[key]}' animal: build it with just rex-knees-again")
        rigs[key] = next(thing for thing in groups[key].objects if thing.type == "ARMATURE")
        dressed = [thing for thing in rigs[key].children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
        skins[key] = max(dressed, key=lambda thing: len(thing.data.vertices))
    hull_groups = {"again": bpy.data.collections.get(BONES["again"])}
    if hull_groups["again"] is None or not hull_groups["again"].objects:
        fail(f"{args.study.name} has no hulls for '{TITLES['again']}': build it with just rex-knees-again")
    rig, control = rigs["again"], skins["again"]
    scale = float(rig.matrix_world.to_scale()[0])
    if abs(scale / told["metres_for_one_file_unit"] - 1) > base.VERIFY:
        fail(f"the study is at {scale:.4f} metres a unit, the tenth refit's numbers at {told['metres_for_one_file_unit']}")
    faces = second.triangles(control.data)
    polygons = [tuple(face.vertices) for face in control.data.polygons]
    held_by = [group.name for group in control.vertex_groups if group.name in rig.data.bones]
    shares = base.weights(control, held_by)
    artists = base.weights(skins["original"], held_by)
    if not np.array_equal(second.triangles(skins["original"].data), faces):
        fail("the artist's skin is not the same triangles as the tenth refit's")

    # One more animal: a copy of the tenth's with data of its own.
    family = [rig, *rig.children]
    twins = base.copy_of(family, scene)
    groups["flank"] = bpy.data.collections.new(TITLES["flank"])
    hull_groups["flank"] = bpy.data.collections.new(BONES["flank"])
    for group in (groups["flank"], hull_groups["flank"]):
        scene.collection.children.link(group)
    for thing, twin in zip(family, twins, strict=True):
        scene.collection.objects.unlink(twin)
        (hull_groups if hull_groups["again"] in thing.users_collection else groups)["flank"].objects.link(twin)
    rigs["flank"], skins["flank"] = twins[0], twins[family.index(control)]
    new_rig, skin = rigs["flank"], skins["flank"]
    # Blender draws a skin with a little other rounding on each stand, and a count of pairs changes with it. The tenth
    # refit's animal was measured standing where the seventh's stands. So it is stood there again while it is measured,
    # and this one with it, and afterwards each goes to a stand of its own.
    measured_at = rigs["shared"].parent.location.copy()
    was = rig.parent
    again_home = was.location.copy()
    stand = bpy.data.objects.new("Stand · flank", None)
    groups["flank"].objects.link(stand)
    home = (again_home[0] + 2 * base.APART, 0.0, 0.0)
    stand.location, stand.scale = measured_at, was.scale
    was.location = measured_at
    new_rig.parent = stand
    floors = [thing for thing in groups["again"].objects if thing.name.startswith("Floor")]
    if not floors:
        fail("the tenth refit's animal has no floor")
    floors.append(bpy.data.objects.new("Floor · flank", floors[0].data))
    groups["flank"].objects.link(floors[-1])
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

    # The copy is the tenth refit's skin: its shape keys, its weights, and at rest its every point.
    blocks = skin.data.shape_keys.key_blocks
    rest, shaped = fourth.mixed(blocks)
    if np.abs(shaped - fourth.mixed(control.data.shape_keys.key_blocks)[1]).max() > 0 or np.abs(base.weights(skin, held_by) - shares).max() > 0:
        fail("the copy's skin is not the tenth refit's")
    place, count, corners, index = moving.joined(rest, faces)
    if len(index) != len(faces):
        fail(f"{len(faces) - len(index)} triangles of the skin have two corners in one place")
    welded = place[faces]
    names, owner = motion.owners(artists, faces, [motion.region_of(name, moving.REGIONS, moving.PAIRED) for name in held_by])
    names = list(names)
    before = base.drawn(control)
    if float(np.linalg.norm(base.drawn(skin) - before, axis=1).max()) > third.SAME:
        fail("at rest the copy's skin is not the tenth refit's")
    hull_things = {key: [(thing, base.stored(thing)) for thing in hull_groups[key].objects if not thing.name.startswith("Envelope")] for key in KEYS}
    trunk = {key: [(thing, stored) for thing, stored in hull_things[key] if thing.name.split()[0] == TRUNK] for key in KEYS}
    if any(not found for found in trunk.values()):
        fail("an animal has no hull for its trunk")
    share = ninth.own_share(new_rig, skin)

    def cut_of(key, points):
        """An animal's trunk as it stands, cut as the by-direction studies cut it."""
        hulls = [ninth.placed(thing, stored) for thing, stored in trunk[key]]
        head = ninth.placed(rigs[key], np.array([rigs[key].data.bones[arrays.HEAD].head_local]))[0]
        edges = [ninth.edges_of(thing) for thing, _ in trunk[key]]
        return hulls, edges, head, belly.region(points, faces, share, hulls, edges, head)

    # The trunk cuts here as the ninth refit saved its own: the tenth refit's skin at rest is the ninth's.
    hulls, hull_edges, head, tenth_cut = cut_of("again", before)
    right, left = flank.sides()
    down, up_ = belly.DOWN, belly.UP
    level = tenth_cut.middle[:, 0]
    height = tenth_cut.middle[:, 1]
    along = np.cumsum(tenth_cut.length) - 0.5 * tenth_cut.length
    there = earlier["trunk"]
    apart = max(
        float(np.abs(along - np.array(there["along_m"])).max()),
        float(np.abs(tenth_cut.skin[:, right] + tenth_cut.skin[:, left] - np.array(there["width_m"]["belly"])).max()),
        float(np.abs(height - tenth_cut.skin[:, down] - np.array(there["skin_bottom_m"]["belly"])).max()),
        float(np.abs(height + tenth_cut.skin[:, up_] - np.array(there["skin_top_m"]["belly"])).max()),
    )
    if apart > AS_SAVED:
        fail(f"the tenth refit's trunk cuts {apart * 1000:.3f} mm from where the ninth refit saved its own")
    print(f"flank: the tenth refit's trunk cuts within {apart * 1e6:.1f} thousandths of a millimetre of where the ninth refit saved its own")

    # The fit, and its move as one more shape key.
    hulls, hull_edges, head, _ = cut_of("flank", before)
    away = fifth.distance_to(before, limbs_of(faces, share))

    def fitted(how):
        stays = wrap.beside(away, how["reach_m"]) if how["reach_m"] > 0 else None
        with_sides = (factors[0], factors[1], sides_of[how["sides"]])
        return flank.fitted(
            before, faces, share, rest, hulls, hull_edges, head, with_sides, RAMP, PASSES, BY, ROUNDS, NEAR_ENOUGH, by_share=how["by_share"], by_direction=how["by_direction"], stays=stays
        )

    fit = fitted(BUILT)
    if float(np.abs(fit.before.skin - tenth_cut.skin).max()) > 1e-9:
        fail("the copy's trunk does not cut as the tenth refit's")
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
    eleventh_cut = cut_of("flank", after)[3]
    guess = fit.guess
    to = [right, left]
    off = eleventh_cut.skin[:, to] / guess[:, to] - 1
    if float(np.abs(off[fit.asked]).max()) > WITHIN:
        fail(f"a side's widest point ends {float(np.abs(off[fit.asked]).max()):.2%} of its reach from where it is wanted")
    about, axes = belly.laid(np.vstack(hulls), head)
    laid = moves @ axes
    straight = float(np.abs(laid[:, 1:]).max())
    if straight > STRAIGHT:
        fail(f"a point has moved {straight * 1000:.3f} mm up, down or along the trunk")
    up_down = float(np.abs(eleventh_cut.skin[:, [up_, down]] - tenth_cut.skin[:, [up_, down]]).max())
    if up_down > STRAIGHT:
        fail(f"the back or the belly reaches {up_down * 1000:.3f} mm other than it did")
    stays = wrap.beside(away, BUILT["reach_m"]) if BUILT["reach_m"] > 0 else np.zeros(len(away))
    its_own = share >= belly.OWN
    asked_sides = {side: [int(slab) for slab in np.flatnonzero(fit.asked[:, at])] for at, side in enumerate(("right", "left"))}
    print(
        f"flank: the right side of {len(asked_sides['right'])} slabs and the left of {len(asked_sides['left'])} made wider, by up to {float(fit.wider.max()):.2f} · in {len(fit.left)} rounds the widest point of each "
        f"comes within {float(np.abs(off[fit.asked]).max()):.2%} of where the rule puts it · {int(moved.sum())} of {len(size)} points move more than a millimetre, {float(size.max()) * 100:.1f} cm at most"
    )

    here = {"again": sixth.at_places(before, place, count), "flank": sixth.at_places(after, place, count)}
    whole = {name: list(range(round(plays[name].frame_range[0]), max(round(plays[name].frame_range[1]), round(plays[name].frame_range[0]) + 1))) for name in base.CLIPS}
    asked = {name: whole[name][:: args.stride] for name in base.CLIPS}
    cuts = {"again": tenth_cut, "flank": eleventh_cut}

    # What else was tried. Each trial's move is put in the key, measured at rest and in a few frames, and taken out again.
    sampled = {name: whole[name][::SAMPLE] for name in base.CLIPS}
    taken = rest + fit.moves @ np.linalg.inv(turn).T
    trials = []
    for how in TRIALS:
        tried = fitted(how)
        fifth.put(key, rest + tried.moves @ np.linalg.inv(turn).T)
        rested()
        points = base.drawn(skin)
        at_places = sixth.at_places(points, place, count)
        everything = moving.crossing(points, place, count, corners, index)
        out = standing_out(points, polygons, faces, trunk["flank"], about, axes, tried.after)
        one = {
            "sides_factor_of": how["sides"],
            "sides_factor": sides_of[how["sides"]],
            "moved_by": "share" if how["by_share"] else "own skin whole",
            "tapered_by_direction": how["by_direction"],
            "stays_beside_a_limb_within_m": how["reach_m"],
            "off_most": min(tried.left),
            "wider_most": float(tried.wider.max()),
            "moved_most_m": float(np.linalg.norm(points - before, axis=1).max()),
            "skin_volume_m3": wrap.enclosed(points, faces),
            "at_rest": {"pairs": len(everything), "trunk_corners_outside": out["corners"], "trunk_farthest_outside_m": out["farthest_m"]},
            "sampled": {"pairs": 0, "side_by_side": 0, "apart_at_rest": 0, "by_part": {}},
        }
        for name in base.CLIPS:
            base.play(new_rig, clips["flank"][name])
            for frame in sampled[name]:
                scene.frame_set(frame)
                everything = moving.crossing(base.drawn(skin), place, count, corners, index)
                limb = everything[weigh.against(everything, owner, names, LIMBS, BODY)]
                near = weigh.gap(at_places, welded, limb) < NEAR
                one["sampled"]["pairs"] += len(everything)
                one["sampled"]["side_by_side"] += int(near.sum())
                one["sampled"]["apart_at_rest"] += len(limb) - int(near.sum())
                for kind, pairs in sixth.sided(limb, owner, names).items() if len(limb) else ():
                    one["sampled"]["by_part"][kind] = one["sampled"]["by_part"].get(kind, 0) + pairs
        one["sampled"]["by_part"] = dict(sorted(one["sampled"]["by_part"].items(), key=lambda item: (-item[1], item[0])))
        trials.append(one)
        print(
            f"flank: tried · {how['sides']} {one['sides_factor']:.3f}, moved by {one['moved_by']}{', tapered' if how['by_direction'] else ''}, stays within {how['reach_m']:g} m of a limb · "
            f"{out['corners']} corners of the hull outside at rest, {out['farthest_m'] * 100:.1f} cm at most · in {sum(len(frames) for frames in sampled.values())} frames "
            f"{one['sampled']['pairs']} pairs, {one['sampled']['side_by_side']} side by side and {one['sampled']['apart_at_rest']} apart at rest"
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
        one["beside"] = sixth.sided(limb[near], owner, names) if len(limb) else {}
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
            "trunk_farthest_bone": ninth.farthest(one["points"], polygons, faces, trunk[key], about, axes, cuts[key]),
            "trunk_standing_out": standing_out(one["points"], polygons, faces, trunk[key], about, axes, cuts[key]),
        }
        far, out = at_rest[key]["trunk_farthest_bone"], at_rest[key]["trunk_standing_out"]
        print(
            f"flank: at rest · {key} · {one['volume_m3']:.3f} m3 · {one['pairs']} pairs · {out['corners']} of {out['of']} corners of the trunk's hull stand outside the skin, {far['outside_m'] * 100:.1f} cm at most, "
            f"in slab {far.get('slab')}, {far.get('across_m', 0) * 100:+.0f} cm across and {far.get('above_the_hulls_middle_m', 0) * 100:+.0f} cm above the hull's middle"
        )
    # The tenth refit's skin at rest is the ninth's, and measures here as the ninth refit saved its own.
    theirs = earlier["at_rest"]["belly"]
    mine = base.tidy({what: at_rest["again"][what] for what in ("skin_volume_m3", "crossing", "trunk_farthest_bone")})
    wrong = base.differing(mine, {what: theirs[what] for what in mine})
    if wrong:
        fail("at rest the tenth refit's skin does not measure as the ninth refit saved its own:\n  " + "\n  ".join(wrong[:10]))
    if at_rest["flank"]["trunk_farthest_bone"]["outside_m"] >= at_rest["again"]["trunk_farthest_bone"]["outside_m"]:
        fail("the hull of the trunk stands no less far outside the skin than it did")

    # In motion: every frame of every clip. The tenth refit's animal must measure as that refit saved it.
    still = ~(size > 0)
    kept = ("volume_m3", "twice_m3", "pairs", "side_by_side", "apart_at_rest", "kinds", "beside", "every_kind")
    series = {name: {key: {**{what: [] for what in kept}, "trunk_bone_outside_m": []} for key in KEYS} for name in base.CLIPS}
    in_motion, by_frame, worst = {}, {}, {}
    still_apart = 0.0
    for name in base.CLIPS:
        for key in KEYS:
            base.play(rigs[key], clips[key][name])
        frames = asked[name]
        mine = series[name]["flank"]
        mine.update({"bones": [], "from_the_tenth_m": []})
        for frame in frames:
            scene.frame_set(frame)
            found = {key: seen(key, bones_too=key == "flank") for key in KEYS}
            for key in KEYS:
                for what in kept:
                    series[name][key][what].append(found[key][what])
            gone = np.linalg.norm(found["flank"]["points"] - found["again"]["points"], axis=1)
            still_apart = max(still_apart, float(gone[still].max()))
            mine["bones"].append(found["flank"]["bones"])
            mine["trunk_bone_outside_m"].append(found["flank"]["bones"][TRUNK]["farthest_surely_outside_m"])
            # The tenth refit saved only the most its trunk's hull stood out in a clip, so it is found here frame by frame.
            there_now = seventh.covered(found["again"]["points"], polygons, faces, trunk["again"])
            series[name]["again"]["trunk_bone_outside_m"].append(there_now[TRUNK]["farthest_surely_outside_m"])
            if mine["trunk_bone_outside_m"][-1] >= max(mine["trunk_bone_outside_m"]):
                # Where on the trunk its hull stands farthest out, as the trunk lies in this frame.
                posed_hulls, _, posed_head, posed_cut = cut_of("flank", found["flank"]["points"])
                posed_about, posed_axes = belly.laid(np.vstack(posed_hulls), posed_head)
                mine["farthest"] = {"frame": frame, **ninth.farthest(found["flank"]["points"], polygons, faces, trunk["flank"], posed_about, posed_axes, posed_cut)}
            mine["from_the_tenth_m"].append(float(gone.max()))
        if args.stride == 1:
            ours, saved = series[name]["again"], told["by_frame"][name]["again"]
            if any(ours[what] != saved[what] for what in ("pairs", "side_by_side", "apart_at_rest")) or base.differing(base.tidy(ours["twice_m3"]), saved["twice_m3"]):
                fail(f"in {name} the skin of '{TITLES['again']}' does not measure as the tenth refit saved it")
            most_there = max(ours["trunk_bone_outside_m"])
            if abs(most_there - told["in_motion"][name]["again"]["bones_farthest_surely_outside_m"][TRUNK]) > AS_SAVED:
                fail(f"in {name} the hull of the tenth refit's trunk stands {most_there:.5f} m outside its skin at most, not what that refit saved")
        in_motion[name], by_frame[name] = {}, {"frames": frames}
        # The artist's animal, frame by frame, as the tenth refit measured and saved it.
        theirs = told["by_frame"][name]["original"]
        at = [told["by_frame"][name]["frames"].index(frame) for frame in frames]
        by_frame[name]["original"] = {what: [theirs[what][one] for one in at] for what in ("twice_m3", "pairs", "side_by_side", "apart_at_rest")}
        for key in KEYS:
            mine = series[name][key]
            by_frame[name][key] = {what: mine[what] for what in ("twice_m3", "pairs", "side_by_side", "apart_at_rest", "trunk_bone_outside_m")}
            report = {
                "volume_m3": motion.over(mine["volume_m3"]),
                "twice_m3": motion.over(mine["twice_m3"]),
                "crossing": {what: motion.over(mine[what]) for what in ("pairs", "side_by_side", "apart_at_rest")},
                "trunk_bone_outside_m": motion.over(mine["trunk_bone_outside_m"]),
            }
            for what, label in (("kinds", "apart_at_rest_by_part_mean"), ("beside", "side_by_side_by_part_mean"), ("every_kind", "pairs_by_part_mean")):
                every_kind = sorted({kind for kinds in mine[what] for kind in kinds})
                mean = {kind: sum(kinds.get(kind, 0) for kinds in mine[what]) / len(frames) for kind in every_kind}
                report["crossing"][label] = dict(sorted(mean.items(), key=lambda item: (-item[1], item[0])))
            lists = [report["volume_m3"], report["twice_m3"], report["trunk_bone_outside_m"], *(report["crossing"][what] for what in ("pairs", "side_by_side", "apart_at_rest"))]
            if key == "flank":
                for what in ("farthest_outside_m", "farthest_surely_outside_m"):
                    report[f"bones_{what}"] = {region: max(one[region][what] for one in mine["bones"]) for region in mine["bones"][0]}
                report["bones_mistaken"] = {region: {"frames": sum(1 for one in mine["bones"] if one[region]["mistaken"]), "most_in_a_frame": max(one[region]["mistaken"] for one in mine["bones"])} for region in mine["bones"][0]}
                report["trunk_farthest_bone"] = mine["farthest"]
                report["from_the_tenth_m"] = motion.over(mine["from_the_tenth_m"])
                lists.append(report["from_the_tenth_m"])
            else:
                for what in ("bones_farthest_outside_m", "bones_farthest_surely_outside_m"):
                    report[what] = told["in_motion"][name]["again"][what]
            for one in lists:
                one["at_most"] = frames[one["at_most"]]
            in_motion[name][key] = report
            crossing = report["crossing"]
            print(
                f"flank: {name} · {key} · {len(frames)} frames · crosses itself in {crossing['pairs']['mean']:.1f} pairs on average and {crossing['pairs']['most']:.0f} at most · "
                f"parts apart at rest {crossing['apart_at_rest']['mean']:.1f} and {crossing['apart_at_rest']['most']:.0f} · sheets side by side at rest {crossing['side_by_side']['mean']:.1f} and {crossing['side_by_side']['most']:.0f} · "
                f"up to {report['twice_m3']['most'] * 1000:.1f} litres held twice · the trunk's hull surely out by at most {report['trunk_bone_outside_m']['most'] * 100:.1f} cm"
            )
        in_motion[name]["original"] = {what: told["in_motion"][name]["original"][what] for what in ("volume_m3", "twice_m3", "crossing")}
        worst[name] = in_motion[name]["flank"]["crossing"]["apart_at_rest"]["at_most"]
    if still_apart > third.SAME:
        fail(f"skin that did not move at rest is {still_apart * 1000:.3f} mm from the tenth refit's in some frame")
    print(f"flank: skin that did not move at rest stays within {still_apart * 1000:.4f} mm of the tenth refit's in every frame measured")

    totals = {key: {what: int(sum(sum(by_frame[name][key][what]) for name in base.CLIPS)) for what in ("pairs", "side_by_side", "apart_at_rest")} for key in MEASURED}

    def row(values):
        return [float(value) for value in values]

    def both(values):
        return {"right": row(values[:, 0]), "left": row(values[:, 1])}

    numbers = {
        "about": {
            "units": "metres and cubic metres, at the second refit's scale. Frames are counted from the start of each clip",
            "animals": "again is the tenth refit's animal, unchanged. flank is a copy of it with its weights and its clips as they are and one more shape key. original is the artist's animal, taken frame by frame as the tenth refit measured and saved it",
            "method": "the trunk is cut into slabs across its length, as the by-direction studies cut it. In each slab the hull of the bones and the skin are known by how far each reaches from the middle of the hull's outline. The rule is the third by-direction study's: the hull's reach times one factor above its middle, one below and one to the sides. Each side of a slab is taken by itself. Where a side's skin does not reach as far straight to that side as the rule gives, every distance across from the middle of the hull's outline, on that side, is multiplied by one number. The skin that moves is the skin that was measured, which the body's own bones hold by half or more, less what stays with a limb: all of a point where it touches a limb's own skin, none of it a reach away, easing between, as the fifth refit had it. The moves are evened as the fifth refit evened its own, and the numbers are found again from what is still missing",
            "trunk": "by slab, hips' end first. Distances across are about the middle of the hull's points, the animal's right positive, as the by-direction studies give them. wider is the number each side's distances across were multiplied by, and one where a side was not asked. beside is the skin's reach straight to a side over the hull's. short_m is the rule's reach less the skin's: positive where the skin does not reach as far. bone_beyond_skin_m is the hull's reach to a side less the skin's own: positive where the hull is wider than the skin the body's bones hold",
            "moved": "how the skin moved at rest. A point counts as moved if it moved more than a millimetre. straight_most_m is the most any point moved up, down or along the trunk, and up_down_reach_changed_m the most the back's or the belly's reach changed in any slab. own_share is how much of a point the bones of the spine, head and tail hold. beside_a_limb is the skin the body's bones hold that stays with a limb in part: how many points, and how much of the move the points that moved gave up to it on average",
            "at_rest": "both animals with no clip and no pose: what the skin holds, how it crosses itself, and by region how far the published hulls stand outside it, as the seventh refit measures that. trunk_farthest_bone is the corner of the trunk's hull that stands farthest outside the skin and where it is. trunk_standing_out is every corner of the trunk's hull that stands outside the skin, by the rays and the winding number both: how many of how many, and in which slabs on which side",
            "in_motion": "over every frame of each clip, as the motion check measures it. trunk_bone_outside_m is how far the trunk's hull stands outside the skin, frame by frame, as the seventh refit measures it, and trunk_farthest_bone the frame in which it stands farthest outside this refit's skin and where on the trunk that corner is. Both animals are measured standing where the seventh refit's stands, and each is moved to a stand of its own afterwards. A pair is side by side or apart at rest by its own animal's skin at rest. from_the_tenth_m is the farthest any point of this skin lies from the tenth refit's in a frame",
            "checks": "cut_as_saved_m is the most the tenth refit's trunk cuts here from where the ninth refit saved its own. mixed_apart_m is the most Blender's mix of the shape keys lies from the skin the arithmetic gives. still_apart_m is the most, in any frame measured, that a point which did not move at rest lies from the tenth refit's",
            "trials": "what else was tried: the factor for the sides of the animal whose skin lies nearest its bones in place of the rule's, every point moved by the share of it the body's bones hold, the move tapered by the share of the sides in a point's direction, and other reaches over which skin stays with a limb, or none. The first is what was built. Each is fitted as the built one is, then measured at rest and in one frame in eight of each clip, and tenth is the tenth refit's animal in those frames. off_most is the most a side's widest point ends from where it is wanted, as a share of its reach",
            "by_frame": "frames is the frames measured. For all three animals, frame by frame: every pair, the pairs side by side at rest, the pairs apart at rest and the space held twice. For the tenth refit's animal and this one also how far the trunk's hull stands outside the skin",
        },
        "version": VERSION,
        "source": {
            "model": told["source"]["model"],
            "model_sha256": told["source"]["model_sha256"],
            "skeleton": told["source"]["skeleton"],
            "built_on": tenth.VERSION,
            "study_of_that_sha256": study_sha256,
            "numbers_of_that": str(args.numbers.resolve().relative_to(ROOT)),
            "numbers_sha256": hashlib.sha256(args.numbers.read_bytes()).hexdigest(),
            "ninth": str(args.ninth.resolve().relative_to(ROOT)),
            "ninth_sha256": hashlib.sha256(args.ninth.read_bytes()).hexdigest(),
            "rule": str(args.rule.resolve().relative_to(ROOT)),
            "rule_sha256": hashlib.sha256(args.rule.read_bytes()).hexdigest(),
            "factors": {"above": factors[0], "below": factors[1], "sides": factors[2]},
            "sides_by_animal": animals,
            "least_animal": least_of,
        },
        "metres_for_one_file_unit": scale,
        "settings": {
            "slabs": belly.SLABS,
            "ways_round_a_slab": belly.WAYS,
            "own_share_least": belly.OWN,
            "ramp_m": RAMP,
            "stays_beside_a_limb_within_m": BUILT["reach_m"],
            "sides_factor_of": BUILT["sides"],
            "moved_by": "share" if BUILT["by_share"] else "own skin whole",
            "tapered_by_direction": BUILT["by_direction"],
            "evened_passes": PASSES,
            "evened_by": BY,
            "rounds_at_most": ROUNDS,
            "near_enough": NEAR_ENOUGH,
            "within": WITHIN,
            "moved_m": MOVED,
            "straight_m": STRAIGHT,
            "near_m": NEAR,
            "limbs": list(LIMBS),
            "body": list(BODY),
            "one_frame_in": args.stride,
            "trials_one_frame_in": SAMPLE,
            "shape_key": SHAPE,
        },
        "skin": {"points": len(rest), "places": count, "triangles": len(faces), "bones": len(held_by), "shape_keys": len(blocks), "limbs_own_triangles": len(limbs_of(faces, share))},
        "trunk": {
            "along_m": row(along),
            "hull_right_m": row(level + tenth_cut.hull[:, right]),
            "hull_left_m": row(level - tenth_cut.hull[:, left]),
            "predicted_right_m": row(level + guess[:, right]),
            "predicted_left_m": row(level - guess[:, left]),
            "skin_right_m": {"again": row(level + tenth_cut.skin[:, right]), "flank": row(level + eleventh_cut.skin[:, right])},
            "skin_left_m": {"again": row(level - tenth_cut.skin[:, left]), "flank": row(level - eleventh_cut.skin[:, left])},
            "beside": {"again": both(flank.beside(tenth_cut)), "flank": both(flank.beside(eleventh_cut))},
            "short_m": {"again": both((guess - tenth_cut.skin)[:, to]), "flank": both((guess - eleventh_cut.skin)[:, to])},
            "bone_beyond_skin_m": {"again": both((tenth_cut.hull - tenth_cut.skin)[:, to]), "flank": both((eleventh_cut.hull - eleventh_cut.skin)[:, to])},
            "asked": {"right": [bool(one) for one in fit.asked[:, 0]], "left": [bool(one) for one in fit.asked[:, 1]]},
            "wider": both(fit.wider),
            "left_after_each_round": list(fit.left),
            "off_where_asked": {"most": float(np.abs(off[fit.asked]).max()), "middle": float(np.median(np.abs(off[fit.asked])))},
            "width_m": {"again": row(tenth_cut.skin[:, right] + tenth_cut.skin[:, left]), "flank": row(eleventh_cut.skin[:, right] + eleventh_cut.skin[:, left])},
            "hull_width_m": row(tenth_cut.hull[:, right] + tenth_cut.hull[:, left]),
            "predicted_width_m": row(guess[:, right] + guess[:, left]),
        },
        "moved": {
            "points": int(moved.sum()),
            "of": len(size),
            "most_m": float(size.max()),
            "mean_where_moved_m": float(size[moved].mean()),
            "straight_most_m": straight,
            "up_down_reach_changed_m": up_down,
            "own_share_under_half": {"points": int((moved & ~its_own).sum()), "most_m": float(size[~its_own].max())},
            "own_share_none": {"points": int((moved & (share == 0)).sum()), "most_m": float(size[share == 0].max())},
            "beside_a_limb": {
                "reach_m": BUILT["reach_m"],
                "points_of_the_bodys_own": int(its_own.sum()),
                "of_them_staying_in_part": int((its_own & (stays > 0)).sum()),
                "of_them_staying_by_half_or_more": int((its_own & (stays >= 0.5)).sum()),
                "mean_staying_where_moved": float(stays[moved & its_own].mean()),
            },
        },
        "checks": {"cut_as_saved_m": apart, "mixed_apart_m": mixed_apart, "still_apart_m": still_apart},
        "at_rest": at_rest,
        "totals": totals,
        "trials": {
            "one_frame_in": SAMPLE,
            "frames": {name: sampled[name] for name in base.CLIPS},
            "tenth": {what: int(sum(told["by_frame"][name]["again"][what][told["by_frame"][name]["frames"].index(frame)] for name in base.CLIPS for frame in sampled[name])) for what in ("pairs", "side_by_side", "apart_at_rest")},
            "tenth_at_rest": {"pairs": at_rest["again"]["crossing"]["pairs"], "trunk_corners_outside": at_rest["again"]["trunk_standing_out"]["corners"], "trunk_farthest_outside_m": at_rest["again"]["trunk_standing_out"]["farthest_m"]},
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
        print(f"flank: the numbers agree with {saved.name}")
        if args.no_views and not args.film:
            return
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
        # The charts are drawn from the numbers as they are saved, so they cannot say anything else.
        (args.out / "flank.svg").write_text(chart.figure(numbers, **drawing.IN_MOTION), encoding="utf-8")
        (args.out / "trunk.svg").write_text(drawing.plan(numbers), encoding="utf-8")

    made = args.build
    made.mkdir(parents=True, exist_ok=True)
    scratch = made / "views"
    # Measured. Now each animal goes to a stand of its own: the tenth refit's back where it stood.
    was.location = again_home
    stand.location = home
    bpy.context.view_layer.update()
    stands = {key: rigs[key].parent.location.copy() for key in KEYS}

    # A studio of this study's own. Everything but the two animals drawn is put away.
    marks_group = bpy.data.collections.new("Marks · flank")
    scene.collection.children.link(marks_group)
    for group in scene.collection.children:
        group.hide_render = group not in (*(groups[key] for key in KEYS), *(hull_groups[key] for key in KEYS), marks_group)
    base.CREDIT = CREDIT
    studio_group = bpy.data.collections.new("Studio · flank")
    scene.collection.children.link(studio_group)
    reach = rest[:, 1] * scale
    wide = float(reach.max() - reach.min()) / 0.92
    middle_y = float(reach.max() + reach.min()) / 2
    studio = base.Studio(scene, wide, (0.0, middle_y, 0.18 * wide), studio_group)
    studio.credit.data.body = CREDIT
    hip = base.head_of(rig, f"{eighth.THIGH}.L") * scale
    quarter = {"round_": math.radians(-38), "tilt": base.TILT}
    behind = {"zoom": 11.5 / wide, "focus": (0.0, float(hip[1]) + 0.3, float(hip[2]) - 0.8), "round_": math.radians(118), "tilt": math.radians(24)}
    near_left = {"zoom": 6.4 / wide, "focus": (0.0, float(hip[1]) - 1.2, float(hip[2]) - 0.7)}
    near_right = {"zoom": 6.4 / wide, "focus": (0.0, float(hip[1]) - 1.2, float(hip[2]) - 0.7), "round_": math.radians(180)}
    back = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]), float(hip[2]) - 0.9), "round_": math.radians(90)}
    front = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]) - 2.2, float(hip[2]) - 0.9), "round_": math.radians(-90)}
    # From straight above with the head to the right, so that the animal's left is at the top, as the chart of the trunk has it.
    above = {"zoom": 6.4 / wide, "focus": (0.0, float(hip[1]) - 1.2, float(hip[2])), "round_": math.pi, "tilt": math.radians(90)}
    fore_left = {"zoom": 6.4 / wide, "focus": (0.0, float(hip[1]) - 1.4, float(hip[2]) - 0.6), "round_": math.radians(-50), "tilt": math.radians(18)}
    high = wide * base.HEIGHT / base.WIDTH
    sheet = bpy.data.meshes.new("Plate · flank")
    sheet.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet.materials.append(bpy.data.materials.new("Plate · flank"))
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
        # Seen from above or below, a floor would hide the animal or fill the picture.
        floor = floor and "above" not in studio.caption.data.body and "below" not in studio.caption.data.body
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
            ("rest-bones", None, 0, near_left, "bones", "At rest · the trunk from the left · the published bone hulls in a ghost of the skin"),
            ("rest-bones-above", None, 0, above, "bones", "At rest · the trunk from above, head to the right, its left at the top · the bone hulls in a ghost of the skin"),
            ("rest-bones-front", None, 0, front, "bones", "At rest · from the front · the bone hulls in a ghost of the skin"),
            ("rest-above", None, 0, above, False, "At rest · the trunk from above, head to the right, its left at the top"),
            ("rest-fore-left", None, 0, fore_left, False, "At rest · the trunk from the front and the left"),
            ("rest-left", None, 0, near_left, False, "At rest · the trunk from the left"),
            ("rest-front", None, 0, front, False, "At rest · from the front"),
            ("rest-behind", None, 0, back, False, "At rest · the legs from behind"),
        ]
        views += [(name.split("_")[1].lower(), name, frame, {}, False, f"{name.split('_')[1]} · frame {frame}") for name, frame in moving.STILLS.items()]
        for name in base.CLIPS:
            clip, frame = name.split("_")[1], worst[name]
            meets = ", where a limb meets the body most" if in_motion[name]["flank"]["crossing"]["apart_at_rest"]["most"] else ""
            views += [
                (f"{clip.lower()}-right", name, frame, near_right, False, f"{clip} · frame {frame}{meets} · the trunk from the right"),
                (f"{clip.lower()}-crossing-right", name, frame, near_right, "crossing", f"{clip} · frame {frame} · from the right · triangles that pass through others, marked"),
                (f"{clip.lower()}-crossing-left", name, frame, near_left, "crossing", f"{clip} · frame {frame} · from the left · triangles that pass through others, marked"),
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
        print(f"flank: {len(views)} pictures")

    if args.film:
        lengths_of = {name: float(plays[name].frame_range[1]) for name in base.CLIPS}
        scenes = [
            ("Idle", "01_Idle", 1, {}, False),
            ("Walk", "02_Walk", 2, {}, False),
            ("Walk · the trunk from the front and the left", "02_Walk", 2, fore_left, False),
            ("Walk · the trunk from above, head to the right, its left at the top", "02_Walk", 2, above, False),
            ("Run · the trunk from the left", "03_Run", 4, near_left, False),
            ("Attack", "04_Attack", 1, {}, False),
            ("Attack · from the right · triangles that pass through others, marked", "04_Attack", 1, near_right, "crossing"),
        ]
        moving.film(args, studio, show, pose, marked, stands, lengths_of, quarter, behind, made, drawn=KEYS, called=MOVIE, scenes=scenes)

    # Leave the study with every animal showing and painted.
    for thing in marks.values():
        bpy.data.objects.remove(thing)
    marks.clear()
    studio.caption.data.body = "At rest · from the left"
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
    studio.look(stands["flank"])
    notes = bpy.data.texts.new("Read me · flank")
    notes.write(
        "\n".join(
            [
                "Twelve copies of the licensed adult, all in metres. The first eleven",
                "are the tenth refit's and are unchanged: see 'Read me · knees again'.",
                f"'{TITLES['flank']}' is a copy of the last of them, with",
                "its weights and its clips as they are and one more shape key,",
                f"'{SHAPE}'. Set that key to nothing and it is the",
                "tenth refit's skin, point for point.",
                "",
                "The key makes the fore part of the trunk wider about the middle of",
                "the hull of its bones, each side of each slab by itself, until its",
                f"widest point lies where the hull's widest point times {factors[2]:.2f} puts it.",
                "That factor and two more were learned from the scanned trunks of an",
                "alligator, a caiman and a chicken. Nothing moves up, down or along",
                f"the trunk, and skin within {BUILT['reach_m']:g} m of a limb's own stays with the",
                "limb, less and less. The numbers are in refit.json.",
                "",
                "The clips are the tenth refit's, whose knees were turned for the",
                "body it had. A leg meets the wider flank more often than it met the",
                "narrower one.",
                "",
                "Three small living animals stand for one very large extinct one,",
                "a mounted skeleton's ribs are as wide as its mount set them, and a",
                "hull is not the bones: where it bridges a hollow it lies outside",
                "them.",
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
    path = (made / "adult-flank.blend").resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    name = max(base.CLIPS, key=lambda one: in_motion[one]["flank"]["crossing"]["pairs"]["most"])
    frame = in_motion[name]["flank"]["crossing"]["pairs"]["at_most"]
    reopened(path, control.name, skin.name, held_by, shares, name, frame, by_frame[name]["frames"].index(frame), plays[name].name, numbers)
    print(f"flank: study saved as {made / 'adult-flank.blend'} and reopened")


def reopened(path, control, flank_skin, held_by, shares, clip, frame, at, plays, numbers):
    """Open the saved study again and check that it holds what was built."""
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    first, skin = bpy.data.objects.get(control), bpy.data.objects.get(flank_skin)
    if first is None or skin is None:
        fail("the saved study has lost an animal")
    if TITLES["flank"] not in [group.name for group in skin.users_collection]:
        fail(f"the saved skin is not in the collection '{TITLES['flank']}'")
    if np.abs(base.weights(first, held_by) - shares).max() > 1e-6 or np.abs(base.weights(skin, held_by) - shares).max() > 1e-6:
        fail("the saved study has not the tenth refit's weights on both skins")
    mine, theirs = skin.data.shape_keys.key_blocks, first.data.shape_keys.key_blocks
    if len(mine) != len(theirs) + 1 or mine[-1].name != SHAPE or abs(mine[-1].value - 1) > 1e-6:
        fail(f"the saved skin has not the tenth refit's shape keys and '{SHAPE}' after them")
    if any(abs(a.value - b.value) > 1e-6 or np.abs(third.keyed(a) - third.keyed(b)).max() > 0 for a, b in zip(list(mine)[:-1], theirs, strict=True)):
        fail("the saved skin has not the tenth refit's shape keys as they were")
    if bpy.data.actions.get(plays) is None:
        fail("the saved study has lost a clip")
    faces = second.triangles(skin.data)
    place, count, corners, index = moving.joined(third.keyed(mine[0]), faces)
    for thing in (first, skin):
        base.play(thing.parent, bpy.data.actions[plays])
    shared_stand = bpy.data.collections[TITLES["shared"]].objects
    measured_at = next(thing for thing in shared_stand if thing.type == "ARMATURE").parent.location.copy()
    if abs(skin.parent.parent.location[0] - first.parent.parent.location[0] - 2 * base.APART) > 1e-6:
        fail("the saved animal is not on a stand of its own, six metres along from the tenth refit's")
    # Both were measured standing where the seventh refit's stands, so they are counted there. Nothing is saved.
    skin.parent.parent.location = first.parent.parent.location = measured_at
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    for thing, key in ((first, "again"), (skin, "flank")):
        pairs = len(moving.crossing(base.drawn(thing), place, count, corners, index))
        if pairs != numbers["by_frame"][clip][key]["pairs"][at]:
            fail(f"in frame {frame} of {clip} the saved skin of '{key}' crosses itself in {pairs} pairs, not {numbers['by_frame'][clip][key]['pairs'][at]}")
    names = [thing.name for thing in bpy.data.collections[BONES["flank"]].objects]
    if not any(name.startswith("Torso 1") for name in names):
        fail("the saved study has lost the bone hulls")
    note = bpy.data.texts.get("Read me · flank")
    if note is None or TITLES["flank"] not in note.as_string():
        fail("the saved study has lost its note")


if __name__ == "__main__":
    main()
