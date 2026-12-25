"""Seat the refitted adult's thighs on its hips: the skin beside a thigh goes with the thigh.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_seat.py

`rex_parts.py` fitted the neck, the trunk and the tail each to its own
volume and counted a thigh with its hip. Its thighs still stood off the
trunk. A thigh's keys moved only the skin its own bones hold, and with its
hip counted that skin held its estimate a tenth of the way in, while the
trunk's skin beside it went nearly nine tenths of the way to the bones of
the spine. Where the two met, the move changed by up to 20 cm along one
edge of the skin.

This opens the study that tool built and adds one more animal: a copy of
its last one with that tool's shape keys taken off, so it starts again
from the second refit's skin. The solids, the cuts along the body, the
measures and the estimates are that tool's. Two things change.

Beside a thigh. Bates et al. (2009) count the muscle beside the pelvis as
the top of the thigh. Here the skin that the spine's bones hold goes with
a thigh's key where it lies near that thigh's own skin: all of the
spine's hold where they touch, none of it REACH metres away, easing in
and out between. The rest stays with the keys along the spine. A thigh is
still fitted to its estimate, counted with its hip. Holding more skin,
it comes in farther than it did, and the trunk beside it less far.

Evened. Shrinkwrap takes each point to the nearest point of a solid, and
the nearest point can jump: beside a thigh bone's hull one point of the
skin goes to the hull and the next to the pelvis. The farther a key is
taken, the more such a jump shows. The moves of the thighs' keys and of
the keys along the spine are each evened over the skin within REACH of a
thigh: every point's move taken half way to the mean of its neighbours',
PASSES times. That is the sum Blender's Smooth modifier does, done to the
move and not to the skin. The other limb segments' keys are left as
Shrinkwrap made them.

The run fails as `rex_parts.py` does: if a fitted volume misses what it
was fitted to while its value was free, if Blender's own mix of the keys
is not the skin the arithmetic gives, if a point no region holds has
moved, if the skin holds more than it did, if a foot that the fourth
refit has on the ground leaves it in any frame of any clip, or if the
legs' skin behind the last cut is not closed off by that cut.

The study is opened and never saved over. The new one goes under `build/`.
`--verify` compares the numbers with the saved ones and writes nothing
beside the review page. `--no-views` draws no pictures. `--film` draws the
walk and a turn for a phone and needs ffmpeg; `--every 6` draws one frame
in six and `--no-frames` sets every frame up without drawing any.
`--self-test` checks this tool's arithmetic against Blender's own
modifiers on made-up solids and needs no study.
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
import rex_parts as fourth
import rex_refit as base
import rex_wrap as third

VERSION = "refit-v5"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
STUDY = fourth.BUILD / "adult-parts.blend"
FOURTH = fourth.REVIEW / "refit.json"
SECOND = second.REVIEW / "refit.json"
KEYS = ("parts", "seat")
TITLES = {"parts": fourth.TITLES["parts"], "seat": "Thighs seated on the hips"}
BONES = {key: f"Bones · published hulls · {key}" for key in KEYS}
CREDIT = third.CREDIT
PREFIX = third.PREFIX
# The fourth refit's: the bones of the spine, the keys along it and their stretches, the hand-over
# between them, the two solids and how closely things must agree.
SPINE, PARTS, RAMP, MEASURED, ALONG, LIMBS = fourth.SPINE, fourth.PARTS, fourth.RAMP, fourth.MEASURED, fourth.ALONG, fourth.LIMBS
ENVELOPE, HIPS = fourth.ENVELOPE, fourth.HIPS
CLOSED, ROUNDS, SETTLED, SHARP = fourth.CLOSED, fourth.ROUNDS, fourth.SETTLED, fourth.SHARP
# The bones whose skin is a thigh's own, and those of the leg below it.
THIGH = (base.LIMB[second.FITTED["Thigh"]][0], *second.THIGH_TOO)
LOWER_LEG = tuple(bone for bone in LIMBS["legs"][1] if bone not in THIGH)
# Metres from a thigh's own skin over which the spine's skin goes with that thigh, less and less, and
# within which the moves are evened. The same length as the hand-over between the keys along the spine.
REACH = RAMP
# The keys whose moves are evened, how many times, and how far towards its neighbours a point goes each time.
EVENED = ("Thigh", *PARTS)
PASSES = 5
BY = 0.5
# An edge is on a hip's seam where a thigh's hold changes by more than this along it and the lower
# leg holds neither end by this much.
SEAM = 0.1
HELD = 0.05
MOVIE = "tyrannosaurus-seat.mp4"


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the study rex_parts.py built")
    parser.add_argument("--numbers", type=Path, default=FOURTH, help="the fourth refit's numbers")
    parser.add_argument("--estimates", type=Path, default=SECOND, help="the second refit's numbers, for the estimates")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and pictures")
    parser.add_argument("--build", type=Path, default=BUILD, help="the study and film")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="one frame in this many")
    parser.add_argument("--no-frames", action="store_true", help="set up, draw nothing")
    parser.add_argument("--self-test", action="store_true", help="check the arithmetic against Blender's modifiers and stop")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def fail(message):
    raise SystemExit(f"seat: {message}")


# --- what this tool leaves to Blender ----------------------------------------


def distance_to(points, some):
    """How far each point of a skin is from some of its triangles, by Blender's own tree of them."""
    tree = BVHTree.FromPolygons([tuple(point) for point in points], [tuple(int(corner) for corner in face) for face in some])
    return np.array([tree.find_nearest(tuple(point))[3] for point in points])


def put(key, points):
    """Set where a shape key has every point of its skin."""
    key.data.foreach_set("co", np.asarray(points, dtype=np.float32).ravel())


# --- a check that needs no study --------------------------------------------


def self_test():
    """Check on made-up solids what this tool leaves to Blender, and its arithmetic against Blender's own modifiers."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    group = bpy.context.scene.collection

    def solid(name, make, at=(0.0, 0.0, 0.0), **how):
        found = bmesh.new()
        make(found, **how)
        bmesh.ops.triangulate(found, faces=found.faces)
        mesh = bpy.data.meshes.new(name)
        found.to_mesh(mesh)
        found.free()
        thing = bpy.data.objects.new(name, mesh)
        thing.location = at
        group.objects.link(thing)
        return thing

    def copy_at(thing, points, name):
        twin = thing.copy()
        twin.data = thing.data.copy()
        twin.name = name
        twin.data.vertices.foreach_set("co", np.asarray(points, dtype=np.float32).ravel())
        twin.data.update()
        group.objects.link(twin)
        return twin

    # A box of one metre: its top is one metre from its floor, and its floor's own corners are on it.
    box = solid("Box", bmesh.ops.create_cube, size=1.0)
    bpy.context.view_layer.update()
    corners, sides = base.stored(box), second.triangles(box.data)
    floor = sides[(corners[sides][:, :, 2] < 0).all(axis=1)]
    far = distance_to(corners, floor)
    if len(floor) != 2 or np.abs(far - (corners[:, 2] > 0)).max() > 1e-6:
        fail("self-test: the corners of a box are not nothing and one from its floor")

    # How much of a point goes with something near it is what Blender's Vertex Weight Proximity
    # modifier gives for the distance to another solid's faces, with its Smooth falloff.
    ball = solid("Skin", bmesh.ops.create_uvsphere, u_segments=48, v_segments=24, radius=1.0)
    stone = solid("Stone", bmesh.ops.create_cube, at=(0.0, 0.0, 1.4), size=0.6)
    bpy.context.view_layer.update()
    rest, faces = base.stored(ball), second.triangles(ball.data)
    reach = 1.1
    tree = BVHTree.FromPolygons([tuple(point) for point in base.drawn(stone)], [tuple(face.vertices) for face in stone.data.polygons])
    mine = wrap.beside(np.array([tree.find_nearest(tuple(point))[3] for point in rest]), reach)
    near = ball.vertex_groups.new(name="Near")
    near.add(list(range(len(rest))), 1.0, "REPLACE")
    weigh = ball.modifiers.new("Near", "VERTEX_WEIGHT_PROXIMITY")
    weigh.vertex_group, weigh.target = near.name, stone
    weigh.proximity_mode, weigh.proximity_geometry = "GEOMETRY", {"FACE"}
    weigh.min_dist, weigh.max_dist, weigh.falloff_type = reach, 0.0, "SMOOTH"
    bpy.context.view_layer.update()
    weighed = ball.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    theirs = np.zeros(len(rest))
    for point in weighed.vertices:
        for held in point.groups:
            if held.group == near.index:
                theirs[point.index] = held.weight
    ball.modifiers.remove(weigh)
    ball.vertex_groups.remove(near)
    # Some of the ball is beyond the reach and some well within it, or the two would agree about nothing.
    if mine.min() > 0 or mine.max() < 0.5 or np.abs(mine - theirs).max() > 1e-4:
        fail(f"self-test: the share by distance is {np.abs(mine - theirs).max():.2e} from Blender's Vertex Weight Proximity")

    # Evening a move is Blender's Smooth modifier on the moved skin, less the same on the skin it started from.
    move = np.where((rest[:, 0] > 0.3)[:, None], 0.2 * rest, 0.0) + [0.0, 0.05, 0.0]
    everywhere = np.ones(len(rest), dtype=bool)
    mine = wrap.evened(rest, move, faces, everywhere, PASSES, BY)
    smoothed = []
    for name, points in (("Moved", rest + move), ("As it was", rest)):
        twin = copy_at(ball, points, name)
        smooth = twin.modifiers.new("Smooth", "SMOOTH")
        smooth.factor, smooth.iterations = 2 * BY, PASSES
        bpy.context.view_layer.update()
        smoothed.append(base.drawn(twin))
    theirs = smoothed[0] - smoothed[1]
    changed = float(np.abs(mine - move).max())
    if changed < 0.01 or np.abs(mine - theirs).max() > 1e-5:
        fail(f"self-test: an evened move is {np.abs(mine - theirs).max():.2e} from Blender's Smooth modifier, having changed by {changed:.3f}")
    # Points that are not free keep their moves, and a move that is the same everywhere stays as it is.
    half = rest[:, 2] > 0
    kept = wrap.evened(rest, move, faces, half, PASSES, BY)
    if np.abs(kept[~half] - move[~half]).max() > 0 or np.abs(kept[half] - move[half]).max() < 0.01:
        fail("self-test: evening moved a point that was not free, or none that was")
    level = np.tile([0.1, -0.2, 0.3], (len(rest), 1))
    if np.abs(wrap.evened(rest, level, faces, everywhere, PASSES, BY) - level).max() > 1e-12:
        fail("self-test: a move that is the same everywhere was changed by evening it")

    # A key whose points are put back evened is mixed by Blender as the arithmetic mixes it.
    bone = solid("Bone", bmesh.ops.create_cube, size=0.8)
    bpy.context.view_layer.update()
    key, wrapped = third.wrapped(ball, bone, (rest[:, 2] > 0).astype(float), PREFIX + "upper half")
    put(key, rest + wrap.evened(rest, wrapped, faces, everywhere, PASSES, BY))
    ball.data.update()
    key.value = 0.5
    bpy.context.view_layer.update()
    kept = third.keyed(key) - rest
    if np.abs(kept - wrapped).max() < 0.01 or np.abs(base.drawn(ball) - (rest + 0.5 * kept)).max() > 1e-6:
        fail("self-test: Blender's mix of an evened key is not the arithmetic's")
    print(
        f"seat: self-test passed · the share by distance agrees with Vertex Weight Proximity over {len(rest)} points · "
        f"an evened move agrees with the Smooth modifier, having changed by up to {changed:.3f}"
    )


# --- the study --------------------------------------------------------------


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    if not args.study.exists():
        fail(f"{args.study} is missing: build the fourth refit first (just rex-parts)")
    told = json.loads(args.numbers.read_text(encoding="utf-8"))
    estimates = json.loads(args.estimates.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene
    groups = {"parts": bpy.data.collections.get(TITLES["parts"])}
    hull_groups = {"parts": bpy.data.collections.get(BONES["parts"])}
    if groups["parts"] is None or hull_groups["parts"] is None or not hull_groups["parts"].objects:
        fail(f"{args.study.name} has no '{TITLES['parts']}' animal with its hulls: build it with just rex-parts")

    # The control: the fourth refit's animal, as it was built.
    rig = next(thing for thing in groups["parts"].objects if thing.type == "ARMATURE")
    family = [rig, *rig.children]
    skins = [thing for thing in rig.children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
    control = max(skins, key=lambda thing: len(thing.data.vertices))
    if control.data.shape_keys is None:
        fail("the fourth refit's skin has lost its shape keys")
    blocks = control.data.shape_keys.key_blocks
    for key in list(blocks)[1:]:
        saved = told["amount"].get(key.name.removeprefix(PREFIX).split()[0])
        if saved is None or abs(key.value - saved) > base.VERIFY * max(saved, 1e-3):
            fail(f"the fourth refit's key '{key.name}' is at {key.value:.5f}, not at its saved value")
    scale = float(rig.matrix_world.to_scale()[0])
    # The saved numbers are kept to five figures.
    if abs(scale / told["metres_for_one_file_unit"] - 1) > base.VERIFY:
        fail(f"the study is at {scale:.4f} metres a unit, the saved numbers at {told['metres_for_one_file_unit']}")
    basis, fourth_skin = fourth.mixed(blocks)

    # The sixth animal: a copy of it with data of its own, two stands along.
    twins = base.copy_of(family, scene)
    groups["seat"] = bpy.data.collections.new(TITLES["seat"])
    hull_groups["seat"] = bpy.data.collections.new(BONES["seat"])
    for group in (groups["seat"], hull_groups["seat"]):
        scene.collection.children.link(group)
    for thing, twin in zip(family, twins, strict=True):
        scene.collection.objects.unlink(twin)
        (hull_groups if hull_groups["parts"] in thing.users_collection else groups)["seat"].objects.link(twin)
    new_rig = twins[0]
    skin = twins[family.index(control)]
    was = rig.parent
    stand = bpy.data.objects.new("Stand · seat", None)
    groups["seat"].objects.link(stand)
    stand.location, stand.scale = (was.location[0] + 2 * base.APART, 0.0, 0.0), was.scale
    new_rig.parent = stand
    floors = [thing for thing in groups["parts"].objects if thing.name.startswith("Floor")]
    floors.append(bpy.data.objects.new("Floor · seat", floors[0].data))
    groups["seat"].objects.link(floors[-1])
    floors[-1].location, floors[-1].color = stand.location, second.GROUND
    stands = {"parts": was.location.copy(), "seat": stand.location.copy()}
    clips = [bpy.data.actions.get(f"{name} · body") for name in base.CLIPS]
    if None in clips:
        fail("the study has lost a clip of the second refit's")
    planted = base.PLANTED * scale
    # The copy starts again from the second refit's skin: the fourth refit's keys come off it.
    fourth.started_again(skin, basis)
    # Skin the animal stands on in any clip is left where it is, so its feet meet the ground as they did.
    standing = third.stood_on(scene, new_rig, skin, clips, planted)
    if int(standing.sum()) != told["points_stood_on"]:
        fail(f"the animal stands on {int(standing.sum())} points, the fourth refit's on {told['points_stood_on']}")
    for one in (rig, new_rig):
        base.at_rest(one)
    scene.frame_set(0)
    bpy.context.view_layer.update()
    if np.abs(np.array(skin.matrix_world) - np.array(new_rig.matrix_world)).max() > 1e-6:
        fail("the skin is not in its rig's own space")

    # What the skin is and what its bones hold of it.
    rest = base.stored(skin)
    if np.abs(rest - basis).max() > 0:
        fail("the copy's skin is not the second refit's")
    bones = [group.name for group in skin.vertex_groups]
    shares = base.weights(skin, bones)
    faces = second.triangles(skin.data)
    owner = shares[faces].sum(axis=1).argmax(axis=1)
    hulls = {thing.name.split(".")[0]: thing for thing in hull_groups["seat"].objects}
    round_spine, round_hips = hulls.pop(ENVELOPE, None), hulls.pop(HIPS, None)
    if round_spine is None or round_hips is None:
        fail(f"the study has lost the '{ENVELOPE}' or the '{HIPS}'")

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

    for label, points in (("before", rest), ("after", fourth_skin)):
        if abs(whole(points) / told["skin_volume_m3"][label] - 1) > base.VERIFY:
            fail(f"the fourth refit's skin holds {whole(points):.4f} m3 {label}, not {told['skin_volume_m3'][label]}")

    # The solids are the fourth refit's own, copied with its animal: the envelope round the spine's
    # bones, and that envelope with both thigh bones' hulls as one surface.
    holds = {}
    for name, solid in ((ENVELOPE, round_spine), (HIPS, round_hips)):
        turn = np.array(solid.matrix_world)[:3, :3]
        holds[name] = third.held(solid.data)[0] * abs(float(np.linalg.det(turn)))
    envelope_m3, hips_m3 = holds[ENVELOPE], holds[HIPS]
    for found, saved, name in ((envelope_m3, told["envelope_m3"], ENVELOPE), (hips_m3, told["hips_m3"], HIPS)):
        if abs(found / saved - 1) > base.VERIFY:
            fail(f"the {name.lower()} holds {found:.4f} m3, the fourth refit's {saved}")
    thigh_hulls = [hulls.get(f"Thigh 1 {side}") for side in base.SIDES]
    if None in thigh_hulls:
        fail("the study has not a hull for each thigh")
    # They stand by the copy as the fourth refit's stand by its own animal.
    for solid in (round_spine, round_hips):
        twin_of = next((thing for thing in hull_groups["parts"].objects if thing.data is not solid.data and thing.name.split(".")[0] == solid.name.split(".")[0]), None)
        if twin_of is None or solid.parent is not new_rig or np.abs(third.in_space_of(solid, skin) - third.in_space_of(twin_of, control)).max() > 1e-6:
            fail(f"the copy's '{solid.name}' is not set by its rig as the fourth refit's is")
    round_hips.hide_render = True

    def held_by(starts, ends=""):
        share = shares[:, columns(starts, ends)].sum(axis=1)
        share[standing] = 0.0
        return share

    # How far each point of the skin is from the skin of each thigh, in metres. The spine's hold on a
    # point goes with the nearer thigh, all of it where they touch and none of it a reach away.
    away = {}
    for side in base.SIDES:
        own = faces[np.isin(owner, columns(THIGH, f".{side}"))]
        if not len(own):
            fail(f"no skin follows the bones of the thigh on side {side} most")
        away[side] = distance_to(rest, own) * scale
    nearest = np.minimum(*away.values())
    left, right = (away[side] for side in base.SIDES)
    nearer = dict(zip(base.SIDES, ((left < right) + 0.5 * (left == right), (right < left) + 0.5 * (left == right)), strict=True))
    by_the_spine = held_by(SPINE)
    with_a_thigh = {side: by_the_spine * wrap.beside(nearest, REACH) * nearer[side] for side in base.SIDES}
    gone = sum(with_a_thigh.values())

    # One key for each side of each limb segment. Those along the spine follow, once the cuts are known.
    keys, moves, taken = {}, {}, np.zeros(len(rest))
    for region, part in second.FITTED.items():
        moves[region] = np.zeros_like(rest)
        for side in base.SIDES:
            if region == "Thigh":
                target, share = round_hips, held_by(THIGH, f".{side}") + with_a_thigh[side]
            else:
                target, share = hulls.get(f"{region} 1 {side}"), held_by(base.LIMB[part][0], f".{side}")
            if target is None:
                fail(f"the study has no hull called {region} 1 {side}")
            keys[f"{region} {side}"], move = third.wrapped(skin, target, share, f"{PREFIX}{region} {side}")
            moves[region] += move
            taken += share

    # Where one published region's hulls end along the body and the next one's begin.
    row = sorted(
        ((name.split()[0], third.in_space_of(thing, skin)[:, 1]) for name, thing in hulls.items() if name.split()[0] in ALONG),
        key=lambda found: float(found[1].mean()),
    )
    if tuple(dict.fromkeys(region for region, _ in row)) != ALONG:
        fail("the hulls of the head, neck, trunk and tail are not in that order along the body")
    cuts = {(a, b): float(ends.max() + starts.min()) / 2 for (a, ends), (b, starts) in pairwise(row) if a != b}
    edges = [-math.inf, *cuts.values(), math.inf]
    stretch = dict(zip(ALONG, pairwise(edges), strict=True))

    # One key for each stretch of the spine's skin behind the head's. Each gives way to the next over a ramp.
    behind_the_head = [region for region in ALONG if region in PARTS.values()]
    lengthwise = wrap.handed_over(rest[:, 1], [cuts[pair] for pair in pairwise(behind_the_head)], RAMP / scale)
    spine = by_the_spine - gone
    for part, region in PARTS.items():
        share = spine * lengthwise[:, behind_the_head.index(region)]
        keys[part], moves[part] = third.wrapped(skin, round_spine, share, f"{PREFIX}{part}")
        taken += share
    if any(np.abs(move[taken <= 0]).max() > 0 for move in moves.values()):
        fail("a point that no wrapped region holds has moved")

    # Each of the thighs' keys and of the keys along the spine is made even over the skin near a thigh.
    # The values that follow are fitted to the keys as they then are.
    wrapped_as = {name: third.keyed(key) - rest for name, key in keys.items()}
    free = (taken > 0) & (nearest <= REACH)
    moves = {region: np.zeros_like(rest) for region in moves}
    for name, key in keys.items():
        if name.split()[0] in EVENED:
            put(key, rest + wrap.evened(rest, wrapped_as[name], faces, free, PASSES, BY))
        moves[name.split()[0]] += third.keyed(key) - rest
    skin.data.update()
    if any(np.abs(move[taken <= 0]).max() > 0 for move in moves.values()):
        fail("a point that no wrapped region holds has moved when the keys were evened")
    place, edges = wrap.welded(rest, faces)
    print(
        f"seat: {int((gone > 0).sum())} points of the spine's skin go partly with a thigh, {gone.sum() / by_the_spine.sum():.1%} of its hold · "
        f"{len(EVENED) + 1} keys evened {PASSES} times over {int(free.sum())} points"
    )

    # A leg may stand behind the last cut. Its skin is not the tail's: it is counted with the trunk's.
    outward = wrap.wound(rest, faces)
    of_a_leg = np.isin(owner, columns(LIMBS["legs"][1]))
    measured_on = {region: faces[~of_a_leg] if region == "Tail" else faces for region in ALONG}

    def stretches(points):
        """What the skin holds in each stretch. The trunk's is everything the others do not hold."""
        found = {
            region: wrap.slab(points, measured_on[region], low, high, facing=outward) * scale**3
            for region, (low, high) in stretch.items()
            if region != "Torso"
        }
        found["Torso"] = whole(points) - sum(found.values())
        return {region: found[region] for region in ALONG}

    def legs_behind(points):
        """What the legs' skin holds behind the last cut, measured across two directions.

        The two agree where the cut closes that skin. An opening that faced
        straight along the body would not show: it looks like the cut itself.
        """
        low, high = stretch["Tail"]
        one = wrap.slab(points, faces[of_a_leg], low, high, facing=outward)
        other = wrap.slab(points[:, ::-1], faces[of_a_leg], low, high, facing=-outward)
        return one * scale**3, other * scale**3

    def at(amounts):
        return wrap.blended(rest, moves, amounts)

    # A thigh bone's hull lies partly inside the envelope. The rest of it is the thigh's whatever its skin does.
    stands_out = (hips_m3 - envelope_m3) / 2

    def thigh(amounts):
        """One thigh with its hip: what its keys hold over the bones of the hips, and its own bone outside the envelope."""
        return stands_out + (whole(at(amounts)) - whole(at({**amounts, "Thigh": 1.0}))) / 2

    measures = {"Thigh": thigh}
    for region in second.FITTED:
        if region != "Thigh":
            measures[region] = lambda amounts, region=region: both(at(amounts), region)
    for part, region in MEASURED.items():
        measures[part] = lambda amounts, region=region: wrap.slab(at(amounts), measured_on[region], *stretch[region], facing=outward) * scale**3
    measures["Trunk"] = lambda amounts: whole(at(amounts))

    def wanted_for(group):
        regions = estimates["estimated_m3"][group]["regions"]
        return {
            **{region: regions[region] for region in second.FITTED},
            **{part: regions[region] for part, region in MEASURED.items()},
            "Trunk": estimates["estimated_m3"][group]["body"],
        }

    # A value for each key, for each published set of factors. The study is left at the mixed set.
    fits = {}
    for group in second.GROUPS:
        aim = wanted_for(group)
        values, count = wrap.settled(measures, aim, rounds=ROUNDS, near=SETTLED)
        fits[group] = {"amount": values, "rounds": count, "holds": {name: measure(values) for name, measure in measures.items()}, "wanted": aim}
    fitted_to = second.GROUPS[0]
    amounts, rounds, found, wanted = (fits[fitted_to][name] for name in ("amount", "rounds", "holds", "wanted"))
    if any(abs(wanted[region] / estimates["segments_wanted_m3"][region] - 1) > base.VERIFY for region in second.FITTED):
        fail("the second refit fitted its limbs to other volumes than its own estimates")
    final = at(amounts)
    for name, value in found.items():
        short = wrap.missed(value, wanted[name], amounts[name])
        if short > third.NEAR:
            fail(f"the {name.lower()} is fitted to {wanted[name]:.5f} m3 and the skin holds {value:.5f}")
    nothing = dict.fromkeys(amounts, 0.0)
    before = {name: measure(nothing) for name, measure in measures.items()}
    if found["Trunk"] > before["Trunk"]:
        fail("the skin holds more than it did")
    for name, key in keys.items():
        key.value = amounts[name.split()[0]]
    bpy.context.view_layer.update()
    turn = np.array(skin.matrix_world)
    apart = float(np.abs(base.drawn(skin) - (final @ turn[:3, :3].T + turn[:3, 3])).max())
    if apart > third.SAME:
        fail(f"Blender's mix of the keys is {apart:.2e} m from the arithmetic")
    print(
        f"seat: {len(keys)} keys settled in {rounds} rounds · "
        + " · ".join(f"{name.lower()} {value:.3f}" for name, value in amounts.items())
        + f" · skin {before['Trunk']:.3f} to {found['Trunk']:.3f} m3 for an estimate of {wanted['Trunk']:.3f}"
    )

    # Where the volume lies along the body, for each of the three skins.
    regions = estimates["estimated_m3"][fitted_to]["regions"]
    along = {
        "estimated": {**{region: regions[region] for region in ALONG}, **{limb: 2 * sum(regions[region] for region in own) for limb, (own, _) in LIMBS.items()}},
        "second": stretches(rest),
        "fourth": stretches(fourth_skin),
        "after": stretches(final),
        "on_the_bones": stretches(at(dict.fromkeys(amounts, 1.0))),
    }
    behind = {}
    for label, points in (("second", rest), ("fourth", fourth_skin), ("after", final)):
        one, other = legs_behind(points)
        if abs(one - other) > CLOSED:
            fail(f"the legs' skin behind the last cut is not closed by it: it holds {one:.5f} or {other:.5f} m3, {label}")
        behind[label] = one
    low, high = stretch["Torso"]
    limb_skin = {}
    for limb, (_, starts) in LIMBS.items():
        mine = final[np.isin(shares.argmax(axis=1), columns(starts)), 1]
        limb_skin[limb] = {"points": len(mine), "ahead_of_the_trunks_stretch": int((mine < low).sum()), "behind_it": int((mine > high).sum())}
    limb_skin["legs"]["behind_it_m3"] = behind
    print(
        "seat: along the body, fourth to this · "
        + " · ".join(f"{region.lower()} {along['fourth'][region]:.3f} to {along['after'][region]:.3f}" for region in ALONG)
        + f" · limbs' skin {limb_skin}"
    )

    # How sharply each skin's move changes from one point to the next, over the whole skin and across
    # the seam at each hip: the edges along which a thigh's hold changes and the lower leg holds neither end.
    def at_places(values):
        return np.bincount(place, weights=values) / np.bincount(place)

    of_thigh, of_lower_leg = (at_places(shares[:, columns(starts)].sum(axis=1)) for starts in (THIGH, LOWER_LEG))
    first, other = edges[:, 0], edges[:, 1]
    seam = (np.abs(of_thigh[first] - of_thigh[other]) > SEAM) & (np.maximum(of_lower_leg[first], of_lower_leg[other]) < HELD)
    as_wrapped = wrap.blended(rest, {name: wrapped_as[name] for name in keys}, {name: amounts[name.split()[0]] for name in keys})

    def counted(jumps):
        return {"largest_m": float(jumps.max()), **{f"over_{round(100 * least)}cm": int((jumps > least).sum()) for least in SHARP}}

    sharp, at_the_seam = {}, {"edges": int(seam.sum())}
    for label, points in (("fourth", fourth_skin), ("after", final), ("after_as_wrapped", as_wrapped)):
        jumps = wrap.steps(rest, points - rest, faces) * scale
        sharp[label], at_the_seam[label] = counted(jumps), counted(jumps[seam])
        sharp["edges"] = len(jumps)
    print(f"seat: steps in the move · fourth {sharp['fourth']} · this {sharp['after']} · this before its keys were evened {sharp['after_as_wrapped']}")
    print(f"seat: across the {at_the_seam['edges']} edges of the hips' seams · fourth {at_the_seam['fourth']} · this {at_the_seam['after']}")

    # How far the thighs stand off the trunk: across the outer skin of both, across the trunk's skin
    # beside them, across their bones, and across the envelope between them.
    most = shares.argmax(axis=1)
    of_a_thigh = np.isin(most, columns(THIGH))
    alongside = (rest[:, 1] >= rest[of_a_thigh, 1].min()) & (rest[:, 1] <= rest[of_a_thigh, 1].max())
    of_the_trunk = np.isin(most, columns(SPINE)) & alongside
    between = third.in_space_of(round_spine, skin)
    between = between[(between[:, 1] >= rest[of_a_thigh, 1].min()) & (between[:, 1] <= rest[of_a_thigh, 1].max())]
    femora = np.vstack([third.in_space_of(thing, skin) for thing in thigh_hulls])
    three = (("second", rest), ("fourth", fourth_skin), ("after", final))
    across = {
        "envelope_between_them": float(np.ptp(between[:, 0])) * scale,
        "thigh_bones": float(np.ptp(femora[:, 0])) * scale,
        "thighs": {label: float(np.ptp(points[of_a_thigh, 0])) * scale for label, points in three},
        "trunk_beside_them": {label: float(np.ptp(points[of_the_trunk, 0])) * scale for label, points in three},
    }
    print(
        f"seat: across the hips · envelope {across['envelope_between_them']:.3f} m · thigh bones {across['thigh_bones']:.3f} m · "
        + " · ".join(f"{label} thighs {across['thighs'][label]:.3f} trunk beside them {across['trunk_beside_them'][label]:.3f}" for label, _ in three)
    )

    on_the_bones = {name: measure({**amounts, name: 1.0}) for name, measure in measures.items() if name != "Trunk"}
    between_joints = {label: both(points, "Thigh") for label, points in (("second", rest), ("fourth", fourth_skin), ("after", final))}

    # Whether the bones are covered as well as they were.
    cover = {}
    for label, points in (("second", rest), ("fourth", fourth_skin), ("after", final)):
        tree, report = third.tree_of(points, skin), {}
        for name, thing in hulls.items():
            share, far = base.outside(tree, third.in_space_of(thing, skin))
            report[name] = {"outside_share": share, "farthest_outside_m": far * scale}
        cover[label] = base.summary(report)

    # The feet in every clip, against the fourth refit's.
    feet = {side: base.owned(bones, shares, second.SOLE, f".{side}") for side in base.SIDES}
    ground = {}
    for clip in clips:
        for one in (rig, new_rig):
            base.play(one, clip)
        lowest, hanging = third.footing(scene, control, skin, clip, feet, planted)
        ground[clip.name] = {"lowest_points_apart_m": lowest, "planted_foot_left_hanging_m": hanging}
        print(f"seat: {clip.name} · lowest points {lowest * 1000:.2f} mm apart · a planted foot left {hanging * 1000:.2f} mm up")
        if max(lowest, hanging) > third.GROUNDED:
            fail(f"in {clip.name} the feet are {max(lowest, hanging) * 1000:.1f} mm from where the fourth refit has them")
    idle, walk = clips[0], clips[1]

    far = np.linalg.norm(final - rest, axis=1) * scale
    limb_names = [region for region in second.FITTED if region != "Thigh"]
    numbers = {
        "about": {
            "units": "metres and cubic metres, at the second refit's scale",
            "animals": "parts is the fourth refit's animal, unchanged. seat is a copy of it with the fourth refit's keys taken off and its own made: it starts from the second refit's skin, as the third and fourth did",
            "method": "as the fourth refit: Blender's Shrinkwrap modifier takes each point of the skin to the nearest point of a solid, leaves a point already inside the solid where it is, and is weighted by how much of the point its key holds. Each move is kept as a shape key. The solids, the cuts along the body, the measures and the estimates are the fourth refit's. Two things change: beside_the_thighs and evened",
            "beside_the_thighs": "the skin that the spine's bones hold goes with a thigh's key where it lies near that thigh's own skin, which is the triangles its bones hold most: all of the spine's hold where they touch, none of it reach_m away, easing in and out between, and with whichever thigh is nearer. The rest of the spine's hold stays with the keys along the spine. points is how many points give some of it to a thigh, share_of_the_spines_hold how much of the spine's whole hold on the skin goes",
            "evened": "Shrinkwrap's nearest point can jump from one part of a solid to another between two points of the skin. The moves of the thighs' keys and of the three keys along the spine are each made even: every point's move is taken by of the way to the mean of the moves of the points an edge joins it to, passes times, counting points in one place as one. Only points within reach_m of a thigh's own skin that some key holds are moved by this, and the other limb segments' keys are left as wrapped. It is the sum of Blender's Smooth modifier, done to the move and not to the skin. points is how many points it may move",
            "amount": "the value of a region's keys: how far along its move the skin is taken. Nothing leaves the second refit's skin, one puts it at the end of the key's move. A value is never more than one. Both sides of a limb segment take the same value",
            "cuts_m": "where the animal is cut straight across its length, as the fourth refit cuts it, in metres from the rig's origin along the rig's Y at rest. The head is at the low end",
            "along_m3": "what the closed skin holds in each stretch between those cuts, as the fourth refit measures it: the tail's stretch without the legs' skin, the trunk's everything the other three do not hold. estimated is from the bones, second is the second refit's skin, fourth is the fourth refit's, after is this one's, on_the_bones is with every value at one",
            "limb_skin": "as the fourth refit: how many points follow the legs' and the arms' bones most, how many of those lie ahead of the trunk's stretch or behind it, and what the legs' skin holds behind the last cut for each of the three skins",
            "fitted_to": "the set of factors the study is left at. Each value is set as the fourth refit sets it: the neck's where the neck's stretch holds the neck's estimate, the tail's where the tail's stretch holds the tail's, the trunk's where the whole skin holds the whole body's. The head's stretch is not fitted",
            "thigh_m3": "one thigh, two ways. with_its_hip is what is fitted: what the thigh's keys hold over the bones of the hips, with the part of its own bone's hull that stands out of the envelope, which is hull_outside_the_envelope. Its keys now hold the skin beside the thigh too, so before is more than the fourth refit's. between_its_joints is the second and third refits' measure, which stops at the hip joint",
            "segments_m3": "what the skin of the other limb segments holds between its two joints for one side: wanted is the estimate from its bones, before is the second refit's skin, after is this one's, on_the_bones is with that segment's value at one",
            "skin_volume_m3": "what the whole closed skin holds: the second refit's, the fourth's, this one's, and the estimate it was fitted to",
            "for_each_estimate": "every value fitted again for each published set of factors, what each fitted measure then holds and what it was fitted to. A value at nothing means the second refit's skin already holds less than that estimate: skin is never pushed outward",
            "missed_by": "by what share a fitted volume misses what it was fitted to. Nothing where it was reached or where the value stopped at nothing or at one",
            "steps": "how sharply a skin's move from the second refit's changes from one point to the next: over every edge of the skin, counting points that lie in the same place as one, the largest change and how many edges change by more than 5 and 10 cm. fourth is the fourth refit's move, after is this one's, after_as_wrapped is this one's at the same values with its keys as Shrinkwrap left them, before they were evened: that skin is not kept and does not hold the estimates",
            "seam": "the same over the edges of the seam at the hips only: edges along which the share of a point that a thigh's bones hold changes by more than change_of_hold, and neither end of which the lower leg holds by held or more",
            "moved": "how far points of the skin went from the second refit's, and how many of the skin's triangles face the other way afterwards",
            "across_the_hips_m": "side to side at rest. thighs is how far apart the outermost skin of the two thighs is, for the second refit's skin, the fourth's and this one's. trunk_beside_them is the same across the skin that the spine's bones hold most, over the length of the body the thighs' skin spans at rest. envelope_between_them is how wide the envelope round the spine's bones is at its widest over that length, and thigh_bones how far apart the outermost corners of the two thigh bones' published hulls are. A thigh's skin is the points its bones hold most",
            "bones": "by region, the largest share of a published hull's corners outside the skin at rest and the farthest any reaches, for the second refit's skin, the fourth's and this one's",
            "points_stood_on": "points of the skin that come within planted_within_m of the animal's lowest point in some frame of some clip of the second refit. They are left where they are",
            "ground": "over each clip, the most this animal's lowest point parts from the fourth refit's, and the most a foot that the fourth refit has on the ground is left above it. A foot is its toes and the skin of its metatarsus, and it is on the ground when its lowest point is within planted_within_m of the animal's",
        },
        "version": VERSION,
        "source": {
            "model": told["source"]["model"],
            "model_sha256": told["source"]["model_sha256"],
            "skeleton": told["source"]["skeleton"],
            "built_on": fourth.VERSION,
            "numbers_of_that": str(args.numbers.resolve().relative_to(ROOT)),
            "numbers_sha256": hashlib.sha256(args.numbers.read_bytes()).hexdigest(),
            "estimates_from": str(args.estimates.resolve().relative_to(ROOT)),
            "estimates_sha256": hashlib.sha256(args.estimates.read_bytes()).hexdigest(),
            "factors": told["source"]["factors"],
        },
        "fitted_to": fitted_to,
        "metres_for_one_file_unit": scale,
        "settings": {
            "wrap_method": "NEAREST_SURFACEPOINT",
            "snap_mode": "INSIDE",
            "voxel_m": third.VOXEL,
            "spine_bones": list(SPINE),
            "keys_along_the_spine": PARTS,
            "ramp_m": RAMP,
            "thigh_bones": list(THIGH),
            "cut_across": "Y",
            "reach_m": REACH,
            "evened": {"keys": list(EVENED), "passes": PASSES, "by": BY},
            "seam": {"change_of_hold": SEAM, "held": HELD, "lower_leg_bones": list(LOWER_LEG)},
        },
        "beside_the_thighs": {"reach_m": REACH, "points": int((gone > 0).sum()), "share_of_the_spines_hold": float(gone.sum() / by_the_spine.sum())},
        "evened": {"passes": PASSES, "by": BY, "points": int(free.sum()), "keys": len(EVENED) + 1},
        "envelope_m3": envelope_m3,
        "hips_m3": hips_m3,
        "cuts_m": {f"{a} | {b}": cut * scale for (a, b), cut in cuts.items()},
        "amount": amounts,
        "rounds_to_settle": rounds,
        "along_m3": along,
        "limb_skin": limb_skin,
        "thigh_m3": {
            "wanted": wanted["Thigh"],
            "hull_outside_the_envelope": stands_out,
            "with_its_hip": {"before": before["Thigh"], "after": found["Thigh"], "on_the_bones": on_the_bones["Thigh"]},
            "between_its_joints": between_joints,
        },
        "segments_m3": {
            "wanted": {region: wanted[region] for region in limb_names},
            "before": {region: before[region] for region in limb_names},
            "after": {region: found[region] for region in limb_names},
            "on_the_bones": {region: on_the_bones[region] for region in limb_names},
        },
        "skin_volume_m3": {"before": before["Trunk"], "fourth": whole(fourth_skin), "after": found["Trunk"], "estimated": wanted["Trunk"]},
        "missed_by": {name: wrap.missed(found[name], wanted[name], amounts[name]) for name in measures},
        "for_each_estimate": {
            group: {
                "amount": fit["amount"],
                "rounds_to_settle": fit["rounds"],
                "holds_m3": fit["holds"],
                "estimated_m3": fit["wanted"],
                "missed_by": {name: wrap.missed(fit["holds"][name], fit["wanted"][name], fit["amount"][name]) for name in measures},
            }
            for group, fit in fits.items()
        },
        "steps": sharp,
        "seam": at_the_seam,
        "across_the_hips_m": across,
        "moved": {
            "points": len(rest),
            "points_moved_over_1cm": int((far > third.MOVED).sum()),
            "farthest_m": float(far.max()),
            "triangles": len(faces),
            "triangles_turned_over": {"fourth": third.turned_over(faces, rest, fourth_skin), "after": third.turned_over(faces, rest, final)},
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
        print(f"seat: the numbers agree with {saved.name}")
        if args.no_views and not args.film:
            return
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")

    # A studio of this study's own. The earlier ones are put away.
    for group in scene.collection.children:
        group.hide_render = group not in (*groups.values(), *hull_groups.values())
    base.CREDIT = CREDIT
    studio_group = bpy.data.collections.new("Studio · seat")
    scene.collection.children.link(studio_group)
    reach = rest[:, 1] * scale
    wide = float(reach.max() - reach.min()) / 0.92
    middle_y = float(reach.max() + reach.min()) / 2
    studio = base.Studio(scene, wide, (0.0, middle_y, 0.18 * wide), studio_group)
    studio.credit.data.body = CREDIT
    level = min(clip["ground_m"] for clip in estimates["legs"].values())
    hip = base.head_of(rig, f"{second.THIGH}.L") * scale
    shoulder = base.head_of(rig, "DEF-upperarm.L") * scale
    close = {"zoom": 4.6 / wide, "focus": (0.0, float(hip[1]) - 0.25, level + 0.88)}
    hips = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]) + 0.5, float(hip[2]) - 0.3)}
    behind = {
        "zoom": 9.0 / wide,
        "focus": (0.0, float(hip[1]) + 0.3, float(hip[2])),
        "round_": math.radians(118),
        "tilt": math.radians(24),
    }
    chest = {
        "zoom": 4.6 / wide,
        "focus": (0.0, float(shoulder[1]) - 0.3, float(shoulder[2]) + 0.1),
        "round_": math.radians(-50),
        "tilt": base.TILT / 2,
    }
    high = wide * base.HEIGHT / base.WIDTH
    sheet = bpy.data.meshes.new("Plate · seat")
    sheet.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet.materials.append(bpy.data.materials.new("Plate · seat"))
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
    bone_hulls = {key: [thing for thing in hull_groups[key].objects if not thing.name.startswith("Envelope")] for key in KEYS}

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
            ("behind", idle, 0, behind, False, "Standing · the hips from behind and above"),
            ("chest", idle, 0, chest, False, "Standing · the neck, the chest and the arms"),
            ("side-bones", idle, 0, {}, True, "Published bone hulls set on each rig"),
            ("above-bones", idle, 0, {"above": True}, True, "Published bone hulls · from above"),
            ("front-bones", idle, 0, {"round_": math.radians(-90)}, True, "Published bone hulls · from the front"),
        ]
        for name, clip, frame, angle, bones_too, caption in views:
            pose(clip, frame)
            studio.caption.data.body = caption
            papered["foot"] = name in ("hips", "behind")
            rows = []
            for key in KEYS:
                show(key, bones_too, floor=not angle.get("above"), near="zoom" in angle)
                studio.look(stands[key], **angle)
                rows.append(scratch / f"{name}-{key}.png")
                studio.draw(rows[-1])
            base.stacked(rows, (scratch if args.verify else args.out) / f"{name}.webp")
        papered["foot"] = False
        # One more: the new animal alone, every key set for the fullest and for the fitted set of factors.
        pose(idle, 0)
        studio.caption.data.body = "Standing · the same shape keys set for two published sets of factors"
        rows = []
        for group in ("crocodilian", fitted_to):
            for name, key in keys.items():
                key.value = fits[group]["amount"][name.split()[0]]
            show("seat", False)
            studio.title.data.body = f"{group.capitalize()} factors · skin holds {fits[group]['holds']['Trunk']:.1f} cubic metres"
            studio.caption.hide_render = studio.credit.hide_render = group != fitted_to
            studio.look(stands["seat"])
            rows.append(scratch / f"range-{group}.png")
            studio.draw(rows[-1])
        base.stacked(rows, (scratch if args.verify else args.out) / "range.webp")
        print(f"seat: {len(views) + 1} pictures")

    if args.film:
        second.film(args, scene, studio, show, pose, stands, idle, walk, close, True, made, keys=KEYS, name=MOVIE)

    # Leave the study with every animal showing and painted.
    show(KEYS[-1], False)
    foot.hide_render = True
    for group in scene.collection.children:
        # The earlier studios stay put away: their words would hang in this one's views.
        group.hide_render = group.hide_viewport = group.name.startswith("Studio") and group is not studio_group
    for key in KEYS:
        for thing in bone_hulls[key]:
            thing.hide_render = False
    studio.caption.hide_render = studio.credit.hide_render = False
    pose(idle, 0)
    studio.look(stands["seat"])
    notes = bpy.data.texts.new("Read me · seat")
    notes.write(
        "\n".join(
            [
                "Six copies of the licensed adult, all in metres. The first five",
                "are the fourth refit's and are unchanged: see 'Read me · parts'.",
                f"'{TITLES['seat']}' is a copy of the fifth with that study's",
                f"shape keys taken off and its own made. Its skin has {len(keys)} shape",
                f"keys named '{PREFIX}…', made as the fourth refit makes",
                "them, with the Shrinkwrap modifier, towards the same solids, cut",
                "and fitted the same way. A key at nothing is the second refit's skin.",
                "",
                "Two things differ. The skin that the spine's bones hold goes with",
                "a thigh's key where it lies near that thigh's own skin: all of",
                f"the spine's hold where they touch, none of it {REACH} m away. And",
                "the moves of the thighs' keys and of the neck's, trunk's and",
                f"tail's are each evened over the skin within {REACH} m of a thigh:",
                f"each point's move taken half way to the mean of its neighbours', {PASSES}",
                "times. The other limb segments' keys are as Shrinkwrap left them.",
                "",
                "A thigh is fitted as before, counted with its hip. Holding more",
                "skin, its keys are set higher, and the trunk's lower beside it.",
                "",
                "Both envelopes are with the hulls and hidden, and fit the rig at",
                "rest only. Set every key to nothing to see the second refit's skin",
                "again. The volumes are estimates with a wide range.",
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
    for name, key in keys.items():
        key.value = amounts[name.split()[0]]
    path = (made / "adult-seat.blend").resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    reopened(
        path,
        control.name,
        skin.name,
        {key.name: key.value for key in list(blocks)[1:]},
        {PREFIX + name: key.value for name, key in keys.items()},
        numbers,
        [clip.name for clip in clips],
    )
    print(f"seat: study saved as {made / 'adult-seat.blend'} and reopened")


def reopened(path, control, fitted_skin, fourth_values, values, numbers, clips):
    """Open the saved study again and check that it holds what was built."""
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    first, skin = bpy.data.objects.get(control), bpy.data.objects.get(fitted_skin)
    if first is None or skin is None:
        fail("the saved study has lost an animal")
    if TITLES["seat"] not in [group.name for group in skin.users_collection]:
        fail(f"the saved skin is not in the collection '{TITLES['seat']}'")
    for thing, wanted, whose in ((first, fourth_values, "fourth refit's"), (skin, values, "new")):
        found = thing.data.shape_keys.key_blocks if thing.data.shape_keys else {}
        if len(found) != len(wanted) + 1:
            fail(f"the saved study has {len(found)} keys on the {whose} skin, not {len(wanted) + 1}")
        for name, value in wanted.items():
            key = found.get(name)
            if key is None or abs(key.value - value) > 1e-6:
                fail(f"the saved study has lost the {whose} key '{name}' or its value")
    for one in (first.parent, skin.parent):
        base.at_rest(one)
    scale = numbers["metres_for_one_file_unit"]
    faces = second.triangles(skin.data)
    for thing, label in ((first, "fourth"), (skin, "after")):
        turn = np.array(thing.matrix_world.inverted())
        points = base.drawn(thing) @ turn[:3, :3].T + turn[:3, 3]
        holds, told = wrap.enclosed(points, faces) * scale**3, numbers["skin_volume_m3"][label]
        if abs(holds / told - 1) > base.VERIFY:
            fail(f"the saved skin holds {holds:.4f} m3 for '{label}', not {told:.4f}")
    missing = [name for name in clips if name not in bpy.data.actions]
    if missing:
        fail(f"the saved study has lost the clips {missing}")
    names = [thing.name for thing in bpy.data.collections[BONES["seat"]].objects]
    if not any(name.startswith("Head 1") for name in names) or not any(name.startswith(HIPS) for name in names):
        fail("the saved study has lost the bone hulls or the envelope round the hips")
    note = bpy.data.texts.get("Read me · seat")
    if note is None or TITLES["seat"] not in note.as_string():
        fail("the saved study has lost its note")


if __name__ == "__main__":
    main()
