"""Fit the wrapped adult's neck, tail and hips one by one, each to its own published volume.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_parts.py

`rex_wrap.py` brought the skin of the whole spine towards its bones by one
amount, set where the whole animal held its estimate. It left the tail
alone and measured a thigh between its two joints only. That animal's hips
stood off its trunk as a ledge. Measured stretch by stretch along the
body, its tail held half as much again as the tail's estimate and its
trunk made up for that by lying on its bones.

This opens the study that tool built and adds one more animal: a copy of
its last one with that tool's shape keys taken off, so it starts again
from the second refit's skin. The moves are made the same way, with
Blender's Shrinkwrap kept as shape keys. What changes is which skin each
key moves and what each is fitted to.

Along the body. The animal is cut straight across its length where the
published hulls of one region end and the next begin: head, neck, trunk
with its limbs, tail. Three keys share the skin that the bones of the
spine hold: one for the neck's stretch and all ahead of it, one for the
trunk's and one for the tail's. Each gives way to the next over a ramp
centred on the cut between them, so the amount changes nowhere suddenly.
The neck's key is set where the skin between the neck's two cuts holds
the neck's estimate, the tail's where the skin behind the last cut holds
the tail's, and the trunk's where the whole skin holds the whole body's.
All three go towards the third refit's envelope. The head, the hands and
the feet are left as they were. At rest one foot stands behind the last
cut, under the root of the tail. The legs' skin is left out of the
tail's measure and counted with the trunk's.

Hips. Bates et al. (2009) hold the trunk close to the skeleton over the
hips and count the muscle beside the pelvis as the top of the thigh. Here
a thigh's keys go towards the bones of the hips as one solid: that
envelope and both thigh bones' hulls. A thigh is then everything its keys
hold outside the envelope: the flesh between its skin and that solid, and
the part of its own bone's hull that stands out of the envelope. One
value for both sides is found at which that is the thigh's estimate. The
other limb segments are fitted as the third refit fits them.

The run fails if a fitted volume misses what it was fitted to while its
value was free, if Blender's own mix of the keys is not the skin the
arithmetic gives, if a point no region holds has moved, if the skin
holds more than it did, or if a foot that the third refit has on the
ground leaves it in any frame of any clip. It fails too if the legs'
skin behind the last cut is not closed off by that cut, which would make
leaving it out wrong.

The study is opened and never saved over. The new one goes under `build/`.
`--verify` compares the numbers with the saved ones and writes nothing
beside the review page. `--no-views` draws no pictures. `--film` draws the
walk and a turn for a phone and needs ffmpeg; `--every 6` draws one frame
in six and `--no-frames` sets every frame up without drawing any.
`--self-test` joins and cuts made-up solids and needs no study.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_body_maths as body
import refit_wrap_maths as wrap
import rex_body as second
import rex_refit as base
import rex_wrap as third

VERSION = "refit-v4"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
STUDY = third.BUILD / "adult-wrap.blend"
THIRD = third.REVIEW / "refit.json"
SECOND = second.REVIEW / "refit.json"
KEYS = ("wrap", "parts")
TITLES = {"wrap": third.TITLES["wrap"], "parts": "Neck, tail and hips fitted one by one"}
BONES = {key: f"Bones · published hulls · {key}" for key in KEYS}
CREDIT = third.CREDIT
PREFIX = third.PREFIX
# The bones of the spine. The skin they hold is shared among the keys along the body.
SPINE = ("DEF-pelvis", "DEF-spine", "DEF-scapula", "DEF-neck", "DEF-tail")
# The keys along the body and the published region whose stretch each one's skin lies in. The neck's
# takes all ahead of its stretch too. The trunk comes last: its key is set by what the whole animal
# holds once every other key is set.
PARTS = {"Neck": "Neck", "Tail": "Tail", "Trunk": "Torso"}
# Metres along the body over which one key gives way to the next, centred on the cut between their stretches.
RAMP = 0.6
# The published region whose stretch of the body each of the others is measured in.
MEASURED = {"Neck": "Neck", "Tail": "Tail"}
# The published regions along the body, from the snout back.
ALONG = ("Head", "Neck", "Torso", "Tail")
# The published regions of a leg and of an arm, and the bones whose skin is theirs. A cut across
# the body takes no account of limbs: whichever stretch a limb hangs in holds it too.
LIMBS = {
    "legs": (("Thigh", "Shank", "MT", "Pes"), ("DEF-thigh", *second.THIGH_TOO, "DEF-shin", "DEF-metatarsus", "DEF-toe")),
    "arms": (("Humeral", "Forearm", "Hand"), second.ARMS),
}
ENVELOPE = "Envelope round the spine's bones"
HIPS = "Envelope round the hips' bones"
# Cubic metres. The legs' skin behind the last cut, measured across two directions, may differ by this.
CLOSED = 1e-4
# How many times every key is fitted in turn before the amounts must have stopped changing, and by how much.
ROUNDS = 30
SETTLED = 1e-5
# Metres. A move that changes by more than these from one point of the skin to the next is counted.
SHARP = (0.05, 0.10)
MOVIE = "tyrannosaurus-parts.mp4"


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the study rex_wrap.py built")
    parser.add_argument("--numbers", type=Path, default=THIRD, help="the third refit's numbers")
    parser.add_argument("--estimates", type=Path, default=SECOND, help="the second refit's numbers, for the estimates")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and pictures")
    parser.add_argument("--build", type=Path, default=BUILD, help="the study and film")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="one frame in this many")
    parser.add_argument("--no-frames", action="store_true", help="set up, draw nothing")
    parser.add_argument("--self-test", action="store_true", help="join and cut made-up solids and stop")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def fail(message):
    raise SystemExit(f"parts: {message}")


# --- what this tool leaves to Blender ----------------------------------------


def together(things, voxel, name, group):
    """One closed surface round several solids that may cross each other, by Blender's Remesh.

    The solids are taken where the scene draws them. Returns the new
    object and what it holds.
    """
    corners, faces = [], []
    for thing in things:
        points = base.drawn(thing)
        faces += [[len(corners) + corner for corner in face.vertices] for face in thing.data.polygons]
        corners += [tuple(point) for point in points]
    rough = bpy.data.meshes.new(name)
    rough.from_pydata(corners, [], faces)
    rough.update()
    made = bpy.data.objects.new(name, rough)
    group.objects.link(made)
    bpy.context.view_layer.update()
    one = made.modifiers.new("One surface", "REMESH")
    one.mode, one.voxel_size, one.use_smooth_shade = "VOXEL", voxel, True
    surface = bpy.data.meshes.new_from_object(made.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    made.modifiers.clear()
    made.data = surface
    surface.name = name
    bpy.data.meshes.remove(rough)
    volume, closed = third.held(surface)
    if not closed or not len(surface.vertices):
        fail(f"the {name.lower()} is not one closed surface")
    return made, volume


def started_again(skin, basis):
    """Take a skin's shape keys and the groups those keys were made with off it, and put its points where `basis` has them."""
    skin.shape_key_clear()
    skin.data.vertices.foreach_set("co", np.asarray(basis, dtype=np.float32).ravel())
    skin.data.update()
    for group in [group for group in skin.vertex_groups if group.name.startswith(PREFIX)]:
        skin.vertex_groups.remove(group)


def mixed(blocks):
    """The skin that a set of shape keys gives at their values, by arithmetic."""
    basis = third.keyed(blocks[0])
    points = basis.copy()
    for key in list(blocks)[1:]:
        points += key.value * (third.keyed(key) - basis)
    return basis, points


# --- a check that needs no study --------------------------------------------


def self_test():
    """Join, cut and start again from made-up solids: every step this tool leaves to Blender."""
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

    # Two boxes that share half of one of them are one solid of one and a half.
    boxes = [solid("Box", bmesh.ops.create_cube, size=1.0), solid("Box", bmesh.ops.create_cube, at=(0.0, 0.5, 0.0), size=1.0)]
    bpy.context.view_layer.update()
    _joined, volume = together(boxes, 0.02, "Envelope", group)
    if abs(volume / 1.5 - 1) > 0.02:
        fail(f"self-test: two boxes that share half a box are joined into {volume:.3f}, not 1.5")

    # A ball cut through its middle holds half of itself on either side, and a quarter and less by the formula.
    ball = solid("Skin", bmesh.ops.create_uvsphere, u_segments=48, v_segments=24, radius=1.0)
    bpy.context.view_layer.update()
    rest, faces = base.stored(ball), second.triangles(ball.data)
    full = wrap.enclosed(rest, faces)
    half = wrap.low_side(rest, faces, 0.0)
    if abs(half / (full / 2) - 1) > 1e-6:
        fail(f"self-test: half a ball holds {half:.6f}, not half of {full:.6f}")
    parts = [wrap.slab(rest, faces, low, high) for low, high in pairwise((-math.inf, -0.5, 0.0, 0.25, math.inf))]
    if abs(sum(parts) / full - 1) > 1e-6 or min(parts) <= 0:
        fail("self-test: a ball cut into four does not add up to the ball")

    # A skin whose keys are taken off is the skin it had before them.
    box = solid("Bone", bmesh.ops.create_cube, size=0.8)
    bpy.context.view_layer.update()
    upper = (rest[:, 2] > 0).astype(float)
    key, _move = third.wrapped(ball, box, upper, PREFIX + "upper half")
    key.value = 0.5
    twin = ball.copy()
    twin.data = ball.data.copy()
    group.objects.link(twin)
    bpy.context.view_layer.update()
    basis, now = mixed(twin.data.shape_keys.key_blocks)
    if np.abs(now - basis).max() <= 0.01:
        fail("self-test: the copy lost its key before it was taken off")
    started_again(twin, basis)
    bpy.context.view_layer.update()
    if twin.data.shape_keys is not None or any(found.name.startswith(PREFIX) for found in twin.vertex_groups):
        fail("self-test: a key or its group is still on the copy")
    if np.abs(base.stored(twin) - rest).max() > 0 or np.abs(base.drawn(twin) - rest).max() > 1e-6:
        fail("self-test: the copy is not the skin it was before its keys")
    if ball.data.shape_keys is None or abs(ball.data.shape_keys.key_blocks[-1].value - 0.5) > 1e-6:
        fail("self-test: taking the copy's keys off changed the skin it was copied from")
    print(f"parts: self-test passed · two boxes joined hold {volume:.3f} · half a ball holds {half:.4f} of {full:.4f}")


# --- the study --------------------------------------------------------------


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    if not args.study.exists():
        fail(f"{args.study} is missing: build the third refit first (just rex-wrap)")
    told = json.loads(args.numbers.read_text(encoding="utf-8"))
    estimates = json.loads(args.estimates.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene
    groups = {"wrap": bpy.data.collections.get(TITLES["wrap"])}
    hull_groups = {"wrap": bpy.data.collections.get(BONES["wrap"])}
    if groups["wrap"] is None or hull_groups["wrap"] is None or not hull_groups["wrap"].objects:
        fail(f"{args.study.name} has no '{TITLES['wrap']}' animal with its hulls: build it with just rex-wrap")

    # The control: the third refit's animal, as it was built.
    rig = next(thing for thing in groups["wrap"].objects if thing.type == "ARMATURE")
    family = [rig, *rig.children]
    skins = [thing for thing in rig.children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
    control = max(skins, key=lambda thing: len(thing.data.vertices))
    if control.data.shape_keys is None:
        fail("the third refit's skin has lost its shape keys")
    blocks = control.data.shape_keys.key_blocks
    for key in list(blocks)[1:]:
        saved = told["amount"].get(key.name.removeprefix(PREFIX).split()[0])
        if saved is None or abs(key.value - saved) > base.VERIFY * max(saved, 1e-3):
            fail(f"the third refit's key '{key.name}' is at {key.value:.5f}, not at its saved value")
    scale = float(rig.matrix_world.to_scale()[0])
    # The saved numbers are kept to five figures.
    if abs(scale / told["metres_for_one_file_unit"] - 1) > base.VERIFY:
        fail(f"the study is at {scale:.4f} metres a unit, the saved numbers at {told['metres_for_one_file_unit']}")
    basis, third_skin = mixed(blocks)

    # The fifth animal: a copy of it with data of its own, two stands along.
    twins = base.copy_of(family, scene)
    groups["parts"] = bpy.data.collections.new(TITLES["parts"])
    hull_groups["parts"] = bpy.data.collections.new(BONES["parts"])
    for group in (groups["parts"], hull_groups["parts"]):
        scene.collection.children.link(group)
    for thing, twin in zip(family, twins, strict=True):
        scene.collection.objects.unlink(twin)
        (hull_groups if hull_groups["wrap"] in thing.users_collection else groups)["parts"].objects.link(twin)
    new_rig = twins[0]
    skin = twins[family.index(control)]
    was = rig.parent
    stand = bpy.data.objects.new("Stand · parts", None)
    groups["parts"].objects.link(stand)
    stand.location, stand.scale = (was.location[0] + 2 * base.APART, 0.0, 0.0), was.scale
    new_rig.parent = stand
    floors = [thing for thing in groups["wrap"].objects if thing.name.startswith("Floor")]
    floors.append(bpy.data.objects.new("Floor · parts", floors[0].data))
    groups["parts"].objects.link(floors[-1])
    floors[-1].location, floors[-1].color = stand.location, second.GROUND
    stands = {"wrap": was.location.copy(), "parts": stand.location.copy()}
    clips = [bpy.data.actions.get(f"{name} · body") for name in base.CLIPS]
    if None in clips:
        fail("the study has lost a clip of the second refit's")
    planted = base.PLANTED * scale
    # The copy starts again from the second refit's skin: the third refit's keys come off it.
    started_again(skin, basis)
    # Skin the animal stands on in any clip is left where it is, so its feet meet the ground as they did.
    standing = third.stood_on(scene, new_rig, skin, clips, planted)
    if int(standing.sum()) != told["points_stood_on"]:
        fail(f"the animal stands on {int(standing.sum())} points, the third refit's on {told['points_stood_on']}")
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
    hulls = {thing.name.split(".")[0]: thing for thing in hull_groups["parts"].objects}
    round_spine = hulls.pop(ENVELOPE, None)
    if round_spine is None:
        fail(f"the study has lost the '{ENVELOPE}'")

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

    for label, points in (("before", rest), ("after", third_skin)):
        if abs(whole(points) / told["skin_volume_m3"][label] - 1) > base.VERIFY:
            fail(f"the third refit's skin holds {whole(points):.4f} m3 {label}, not {told['skin_volume_m3'][label]}")

    # The solids. The envelope is the third refit's own, copied with its animal.
    turn = np.array(round_spine.matrix_world)[:3, :3]
    envelope_m3 = third.held(round_spine.data)[0] * abs(float(np.linalg.det(turn)))
    if abs(envelope_m3 / told["envelope_m3"] - 1) > base.VERIFY:
        fail(f"the envelope holds {envelope_m3:.4f} m3, the third refit's {told['envelope_m3']}")
    thigh_hulls = [hulls.get(f"Thigh 1 {side}") for side in base.SIDES]
    if None in thigh_hulls:
        fail("the study has not a hull for each thigh")
    round_hips, hips_m3 = together([round_spine, *thigh_hulls], third.VOXEL, HIPS, hull_groups["parts"])
    round_hips.color, round_hips.hide_render = base.BONE, True
    # It is drawn where the rig rests. It goes with the rig and not with any bone.
    place = round_hips.matrix_world.copy()
    round_hips.parent = new_rig
    round_hips.matrix_world = place
    bpy.context.view_layer.update()

    def held_by(starts, ends=""):
        share = shares[:, columns(starts, ends)].sum(axis=1)
        share[standing] = 0.0
        return share

    # One key for each side of each limb segment. Those along the spine follow, once the cuts are known.
    keys, moves, taken = {}, {}, np.zeros(len(rest))
    for region, part in second.FITTED.items():
        moves[region] = np.zeros_like(rest)
        for side in base.SIDES:
            if region == "Thigh":
                target, share = round_hips, held_by((base.LIMB[part][0], *second.THIGH_TOO), f".{side}")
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
    spine = held_by(SPINE)
    for part, region in PARTS.items():
        share = spine * lengthwise[:, behind_the_head.index(region)]
        keys[part], moves[part] = third.wrapped(skin, round_spine, share, f"{PREFIX}{part}")
        taken += share
    if any(np.abs(move[taken <= 0]).max() > 0 for move in moves.values()):
        fail("a point that no wrapped region holds has moved")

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
        f"parts: {len(keys)} keys settled in {rounds} rounds · "
        + " · ".join(f"{name.lower()} {value:.3f}" for name, value in amounts.items())
        + f" · skin {before['Trunk']:.3f} to {found['Trunk']:.3f} m3 for an estimate of {wanted['Trunk']:.3f}"
    )

    # Where the volume lies along the body, for each of the three skins.
    regions = estimates["estimated_m3"][fitted_to]["regions"]
    along = {
        "estimated": {**{region: regions[region] for region in ALONG}, **{limb: 2 * sum(regions[region] for region in own) for limb, (own, _) in LIMBS.items()}},
        "second": stretches(rest),
        "third": stretches(third_skin),
        "after": stretches(final),
        "on_the_bones": stretches(at(dict.fromkeys(amounts, 1.0))),
    }
    behind = {}
    for label, points in (("second", rest), ("third", third_skin), ("after", final)):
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
        "parts: along the body, third to this · "
        + " · ".join(f"{region.lower()} {along['third'][region]:.3f} to {along['after'][region]:.3f}" for region in ALONG)
        + f" · limbs' skin {limb_skin}"
    )

    # How sharply each skin's move changes from one point to the next: the ledges.
    sharp = {}
    for label, points in (("third", third_skin), ("after", final)):
        jumps = wrap.steps(rest, points - rest, faces) * scale
        sharp[label] = {"largest_m": float(jumps.max()), **{f"over_{round(100 * least)}cm": int((jumps > least).sum()) for least in SHARP}}
        sharp["edges"] = len(jumps)
    print(f"parts: steps in the move · third {sharp['third']} · this {sharp['after']}")

    # How far the thighs stand off the trunk: across the outer skin of both, across their bones, and across the envelope between them.
    of_a_thigh = np.isin(shares.argmax(axis=1), columns((base.LIMB[second.FITTED["Thigh"]][0], *second.THIGH_TOO)))
    beside = third.in_space_of(round_spine, skin)
    beside = beside[(beside[:, 1] >= rest[of_a_thigh, 1].min()) & (beside[:, 1] <= rest[of_a_thigh, 1].max())]
    femora = np.vstack([third.in_space_of(thing, skin) for thing in thigh_hulls])
    across = {
        "envelope_between_them": float(np.ptp(beside[:, 0])) * scale,
        "thigh_bones": float(np.ptp(femora[:, 0])) * scale,
        **{label: float(np.ptp(points[of_a_thigh, 0])) * scale for label, points in (("second", rest), ("third", third_skin), ("after", final))},
    }
    print("parts: across the hips · " + " · ".join(f"{label.replace('_', ' ')} {width:.3f} m" for label, width in across.items()))

    on_the_bones = {name: measure({**amounts, name: 1.0}) for name, measure in measures.items() if name != "Trunk"}
    between_joints = {label: both(points, "Thigh") for label, points in (("second", rest), ("third", third_skin), ("after", final))}

    # Whether the bones are covered as well as they were.
    cover = {}
    for label, points in (("second", rest), ("third", third_skin), ("after", final)):
        tree, report = third.tree_of(points, skin), {}
        for name, thing in hulls.items():
            share, far = base.outside(tree, third.in_space_of(thing, skin))
            report[name] = {"outside_share": share, "farthest_outside_m": far * scale}
        cover[label] = base.summary(report)

    # The feet in every clip, against the third refit's.
    feet = {side: base.owned(bones, shares, second.SOLE, f".{side}") for side in base.SIDES}
    ground = {}
    for clip in clips:
        for one in (rig, new_rig):
            base.play(one, clip)
        lowest, hanging = third.footing(scene, control, skin, clip, feet, planted)
        ground[clip.name] = {"lowest_points_apart_m": lowest, "planted_foot_left_hanging_m": hanging}
        print(f"parts: {clip.name} · lowest points {lowest * 1000:.2f} mm apart · a planted foot left {hanging * 1000:.2f} mm up")
        if max(lowest, hanging) > third.GROUNDED:
            fail(f"in {clip.name} the feet are {max(lowest, hanging) * 1000:.1f} mm from where the third refit has them")
    idle, walk = clips[0], clips[1]

    far = np.linalg.norm(final - rest, axis=1) * scale
    limb_names = [region for region in second.FITTED if region != "Thigh"]
    numbers = {
        "about": {
            "units": "metres and cubic metres, at the second refit's scale",
            "animals": "wrap is the third refit's animal, unchanged. parts is a copy of it with the third refit's keys taken off and its own made: it starts from the second refit's skin, as the third did",
            "method": "as the third refit: Blender's Shrinkwrap modifier takes each point of the skin to the nearest point of a solid, leaves a point already inside the solid where it is, and is weighted by how much of the point the region's bones hold in the artist's skinning. Each move is kept as a shape key",
            "along_the_spine": "the skin that the spine's bones hold is shared among three keys by where it lies along the body at rest: the neck's stretch and all ahead of it, the trunk's, the tail's. One key gives way to the next over ramp_m, centred on the cut between them, easing in and out",
            "amount": "the value of a region's keys: how far along its move the skin is taken. Nothing leaves the second refit's skin, one puts it on the solid. A value is never more than one. Both sides of a limb segment take the same value",
            "solids": "the neck's, the trunk's and the tail's keys go towards the third refit's envelope. A shank, metatarsus, upper arm or forearm is wrapped towards the published hull of its own bones. A thigh is wrapped towards the bones of the hips as one solid: the envelope and both thigh bones' hulls, made one closed surface with Remesh at cells of voxel_m",
            "cuts_m": "where the animal is cut straight across its length: half way between the hindmost point of one published region's hulls and the foremost point of the next one's, along the rig's Y at rest, in metres from the rig's origin. The head is at the low end",
            "along_m3": "what the closed skin holds in each stretch between those cuts. The tail's stretch is measured without the legs' skin, and the trunk's is everything the other three do not hold: the trunk with both legs, wherever they stand, and what hangs of the arms behind the neck's last cut. See limb_skin. estimated is from the bones, with both legs' and both arms' estimates given apart, second is the second refit's skin, third is the third refit's, after is this one's, on_the_bones is with every value at one",
            "limb_skin": "a cut across the body takes no account of limbs. For the legs and for the arms: how many points of this skin follow their bones most, and how many of those lie ahead of the trunk's stretch, which is in the neck's, or behind it, which is in the tail's. behind_it_m3 is what the legs' skin holds behind the last cut for each of the three skins: it is left out of the tail's stretch. The arms' skin ahead of the trunk's stretch is not left out of the neck's",
            "fitted_to": "the set of factors the study is left at. The neck's value is set where the neck's stretch holds the neck's estimate and the tail's where the tail's stretch holds the tail's. The trunk's is set where the whole skin holds the whole body's. The head's stretch is not fitted",
            "thigh_m3": "one thigh, two ways. with_its_hip is what is fitted here: what the thigh's keys hold over the bones of the hips, with the part of its own bone's hull that stands out of the envelope, which is hull_outside_the_envelope. between_its_joints is the second and third refits' measure, which stops at the hip joint",
            "segments_m3": "what the skin of the other limb segments holds between its two joints for one side, as the third refit measures it: wanted is the estimate from its bones, before is the second refit's skin, after is this one's, on_the_bones is with that segment's value at one",
            "skin_volume_m3": "what the whole closed skin holds: the second refit's, the third's, this one's, and the estimate it was fitted to",
            "for_each_estimate": "every value fitted again for each published set of factors, what each fitted measure then holds and what it was fitted to. A value at nothing means the second refit's skin already holds less than that estimate: skin is never pushed outward",
            "missed_by": "by what share a fitted volume misses what it was fitted to. Nothing where it was reached or where the value stopped at nothing or at one",
            "steps": "how sharply a skin's move from the second refit's changes from one point to the next: over every edge of the skin, counting points that lie in the same place as one, the largest change and how many edges change by more than 5 and 10 cm. third is the third refit's move, after is this one's",
            "moved": "how far points of the skin went from the second refit's, and how many of the skin's triangles face the other way afterwards",
            "across_the_hips_m": "side to side at rest, how far apart the outermost skin of the two thighs is for the second refit's skin, the third's and this one's, how wide the envelope round the spine's bones is at its widest over the same length of the body, and how far apart the outermost corners of the two thigh bones' published hulls are. A thigh's skin is the points its bones hold most",
            "bones": "by region, the largest share of a published hull's corners outside the skin at rest and the farthest any reaches, for the second refit's skin, the third's and this one's",
            "points_stood_on": "points of the skin that come within planted_within_m of the animal's lowest point in some frame of some clip of the second refit. They are left where they are",
            "ground": "over each clip, the most this animal's lowest point parts from the third refit's, and the most a foot that the third refit has on the ground is left above it. A foot is its toes and the skin of its metatarsus, and it is on the ground when its lowest point is within planted_within_m of the animal's",
        },
        "version": VERSION,
        "source": {
            "model": told["source"]["model"],
            "model_sha256": told["source"]["model_sha256"],
            "skeleton": told["source"]["skeleton"],
            "built_on": third.VERSION,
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
            "thigh_bones": [base.LIMB["thigh"][0], *second.THIGH_TOO],
            "cut_across": "Y",
        },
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
        "skin_volume_m3": {"before": before["Trunk"], "third": whole(third_skin), "after": found["Trunk"], "estimated": wanted["Trunk"]},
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
        "across_the_hips_m": across,
        "moved": {
            "points": len(rest),
            "points_moved_over_1cm": int((far > third.MOVED).sum()),
            "farthest_m": float(far.max()),
            "triangles": len(faces),
            "triangles_turned_over": {"third": third.turned_over(faces, rest, third_skin), "after": third.turned_over(faces, rest, final)},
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
        print(f"parts: the numbers agree with {saved.name}")
        if args.no_views and not args.film:
            return
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")

    # A studio of this study's own. The earlier ones are put away.
    for group in scene.collection.children:
        group.hide_render = group not in (*groups.values(), *hull_groups.values())
    base.CREDIT = CREDIT
    studio_group = bpy.data.collections.new("Studio · parts")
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
    sheet = bpy.data.meshes.new("Plate · parts")
    sheet.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet.materials.append(bpy.data.materials.new("Plate · parts"))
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
            show("parts", False)
            studio.title.data.body = f"{group.capitalize()} factors · skin holds {fits[group]['holds']['Trunk']:.1f} cubic metres"
            studio.caption.hide_render = studio.credit.hide_render = group != fitted_to
            studio.look(stands["parts"])
            rows.append(scratch / f"range-{group}.png")
            studio.draw(rows[-1])
        base.stacked(rows, (scratch if args.verify else args.out) / "range.webp")
        print(f"parts: {len(views) + 1} pictures")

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
    studio.look(stands["parts"])
    notes = bpy.data.texts.new("Read me · parts")
    notes.write(
        "\n".join(
            [
                "Five copies of the licensed adult, all in metres. The first four",
                "are the third refit's and are unchanged: see 'Read me · wrap'.",
                f"'{TITLES['parts']}' is a copy of the fourth with",
                "that study's shape keys taken off and its own made. Its skin has",
                f"{len(keys)} shape keys named '{PREFIX}…', each made with the",
                "Shrinkwrap modifier: the skin of one region moved towards a solid",
                "round its bones, set to leave a point already inside that solid",
                "where it is. A key at nothing is the second refit's skin.",
                "",
                f"The neck's, tail's and trunk's keys go towards '{ENVELOPE}'.",
                "The animal is cut straight across its length where one published",
                "region's hulls end and the next begin. The skin the spine's bones",
                "hold is shared among those three keys by where it lies along the",
                f"body, one giving way to the next over {RAMP} m. The neck's key is set where",
                "its stretch holds the neck's estimate, the tail's likewise, and the",
                "trunk's where the whole skin holds the whole body's. At rest one",
                "foot stands behind the last cut: the legs' skin is left out of the",
                "tail's measure. The head's stretch is not fitted.",
                "",
                f"A thigh's keys go towards '{HIPS}': that envelope and both",
                "thigh bones' hulls as one solid. They are set where what they hold",
                "over those bones, with the thigh bone's own hull outside the",
                "envelope, is the thigh's estimate. The other limb segments' keys go",
                "towards the published hulls of their own bones.",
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
    path = (made / "adult-parts.blend").resolve()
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
    print(f"parts: study saved as {made / 'adult-parts.blend'} and reopened")


def reopened(path, control, fitted_skin, third_values, values, numbers, clips):
    """Open the saved study again and check that it holds what was built."""
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    first, skin = bpy.data.objects.get(control), bpy.data.objects.get(fitted_skin)
    if first is None or skin is None:
        fail("the saved study has lost an animal")
    if TITLES["parts"] not in [group.name for group in skin.users_collection]:
        fail(f"the saved skin is not in the collection '{TITLES['parts']}'")
    for thing, wanted, whose in ((first, third_values, "third refit's"), (skin, values, "new")):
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
    for thing, label in ((first, "third"), (skin, "after")):
        turn = np.array(thing.matrix_world.inverted())
        points = base.drawn(thing) @ turn[:3, :3].T + turn[:3, 3]
        holds, told = wrap.enclosed(points, faces) * scale**3, numbers["skin_volume_m3"][label]
        if abs(holds / told - 1) > base.VERIFY:
            fail(f"the saved skin holds {holds:.4f} m3 for '{label}', not {told:.4f}")
    missing = [name for name in clips if name not in bpy.data.actions]
    if missing:
        fail(f"the saved study has lost the clips {missing}")
    names = [thing.name for thing in bpy.data.collections[BONES["parts"]].objects]
    if not any(name.startswith("Head 1") for name in names) or not any(name.startswith(HIPS) for name in names):
        fail("the saved study has lost the bone hulls or the envelope round the hips")


if __name__ == "__main__":
    main()
