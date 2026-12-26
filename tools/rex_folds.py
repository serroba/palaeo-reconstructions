"""Part the refitted adult's skin where narrowing it passed it through itself.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_folds.py

`rex_motion.py` found that the refitted adult's skin passes through itself
before any clip plays. The inner face of the left thigh lies inside the
belly, and the skin of each upper arm inside the chest. The second refit
made both when it narrowed the animal. A rig moves each point of a skin by
the bones that hold it. The inner face of a limb and the body wall beside
it are two sheets of one skin, a few centimetres apart and joined at a
fold, and different bones hold them. Narrowing took each limb inward with
its joint and the wall beside it less far, and one sheet went through the
other.

This opens the study `rex_seat.py` built and adds one more animal: a copy
of its last one with all its shape keys kept. Near the places where the
skin crosses itself, the skin is then moved as the space round it is
moved. Each point takes the mean of the moves of all the skin that lay
within reach of it in the first refit's skin, which changed lengths and no
widths and does not cross itself there. Two sheets that lay side by side
take nearly the same move, and stay side by side.

The places are found, not chosen. Blender's tree of the skin's triangles
gives every pair of triangles that cross, as `rex_motion.py` asks it. The
corners of the pairs the fifth refit's skin has and the first refit's has
not are the seeds. A point within FULL of a seed takes the whole mean,
one beyond FADE keeps its own move, and between them a point takes part of
each. All lengths are measured in the first refit's skin.

The reach is found too. A reach must be several times the distance
between two sheets to part them. One longer than a limb is thick takes
the mean of the moves all round the limb, which is where the limb went
and not how it was narrowed, and so widens the limb again. Seeds within
twice FADE of each other are one fold, and each fold takes the shortest
of REACHES at which no pair of its triangles is left crossing between
two parts of the body, with the keys fitted again each time.

What is parted is each move the skin has taken since the first refit: the
second refit's narrowing, and each of the fifth refit's shape keys. The
narrowing's change is kept as one more shape key, and each of the fifth's
keys has its own change put into it. So a key can still be set anywhere,
and the keys are fitted again as the fifth refit fits them, each to the
same estimate, because parting the skin changes what it holds.

The run fails as `rex_seat.py` does: if a fitted volume misses what it was
fitted to while its value was free, if Blender's own mix of the keys is not
the skin the arithmetic gives, or if a foot that the fifth refit has on
the ground leaves it in any frame of any clip. It also fails if the fifth
refit's skin does not measure here as that refit and the motion check
saved it, or if a point the animal stands on is moved.

The study is opened and never saved over. The new one goes under `build/`.
`--verify` compares the numbers with the saved ones and writes nothing
beside the review page. `--no-views` draws no pictures. `--film` draws the
four clips for a phone and needs ffmpeg; `--every 6` draws one frame in
six and `--no-frames` sets every frame up without drawing any. `--stride 8`
measures one frame in eight, for a quick look. `--self-test` checks this
tool's arithmetic against Blender's own on made-up solids and needs no
study.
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
from mathutils import Vector
from mathutils.kdtree import KDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_body_maths as body
import refit_fold_chart as drawing
import refit_fold_maths as fold
import refit_motion_chart as chart
import refit_motion_maths as motion
import refit_wrap_maths as wrap
import rex_body as second
import rex_motion as moving
import rex_parts as fourth
import rex_refit as base
import rex_seat as fifth
import rex_wrap as third

VERSION = "refit-v6"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
STUDY = fifth.BUILD / "adult-seat.blend"
FIFTH = fifth.REVIEW / "refit.json"
SECOND = second.REVIEW / "refit.json"
MOTION = moving.REVIEW / "motion.json"
# The animals drawn one above another, and those measured in every frame. The artist's comes first.
KEYS = ("seat", "folds")
MEASURED = ("original", *KEYS)
TITLES = {
    "original": second.TITLES["original"],
    "lengths": second.TITLES["lengths"],
    "seat": fifth.TITLES["seat"],
    "folds": "Folds beside the limbs parted",
}
BONES = {key: f"Bones · published hulls · {key}" for key in KEYS}
CREDIT = third.CREDIT
PREFIX = third.PREFIX
# The fifth refit's: the stretches along the body, the solids and how closely things must agree.
SPINE, PARTS, MEASURED_IN, ALONG, LIMBS = fifth.SPINE, fifth.PARTS, fifth.MEASURED, fifth.ALONG, fifth.LIMBS
ENVELOPE, HIPS = fifth.ENVELOPE, fifth.HIPS
CLOSED, ROUNDS, SETTLED, SHARP = fifth.CLOSED, fifth.ROUNDS, fifth.SETTLED, fifth.SHARP
# Metres, all measured in the first refit's skin. A point takes the mean of the moves of the skin
# within its fold's reach of it. It takes all of that mean within FULL of a seed and none of it
# beyond FADE. Seeds within twice FADE of each other are one fold, and each fold takes the shortest
# of REACHES that leaves no pair of its triangles crossing between two parts of the body.
REACHES = (0.15, 0.20, 0.25, 0.30, 0.40)
FULL = 0.10
FADE = 0.30
# Two things tried and left off, kept so that the trials can be run again. Skin of the limbs named
# by KEPT is carried with the space round it and keeps its own shape, by how much of it their bones
# hold: the mean of the moves all round a limb thinner than the reach is where the limb went, not how it
# was narrowed. And such skin counts LEAD times as much as other skin in the mean.
KEEP = {"none": (), "arms": second.ARMS, "limbs": (*fifth.LIMBS["legs"][1], *second.ARMS)}
KEPT = "none"
LEAD = 1.0
# Other settings, each tried at rest alone to say what the settings above were chosen over. A trial
# names only what it changes.
TRIALS = {
    "as fitted": {},
    "every fold at 0.15 m": {"reach": 0.15},
    "every fold at 0.20 m": {"reach": 0.20},
    "every fold at 0.25 m": {"reach": 0.25},
    "every fold at 0.30 m": {"reach": 0.30},
    "every fold at 0.40 m": {"reach": 0.40},
    "all of the mean within 0.05 m": {"full": 0.05},
    "none of the mean beyond 0.20 m": {"fade": 0.20},
    "none of the mean beyond 0.40 m": {"fade": 0.40},
    "none of the mean beyond 0.60 m": {"fade": 0.60},
    "arms keep their shape": {"keep": "arms"},
    "arms keep their shape and count 8 times": {"keep": "arms", "lead": 8.0},
}
# The shape key that holds what parting does to the second refit's narrowing.
PARTED = "Folds parted · the narrowing"
# The parts of the body a crossing is named for in the pictures of cuts, and the bones the motion check names them by.
CUTS = {
    "hips": {"between": ("thigh", "trunk"), "drawn": (("trunk", "Trunk and tail", ("trunk", "tail")), ("thigh", "Thigh", ("thigh",)))},
    "chest": {"between": ("upper arm", "neck"), "drawn": (("neck", "Neck and chest", ("neck", "trunk")), ("arm", "Upper arm", ("upper arm",)), ("forearm", "Forearm", ("forearm",)))},
}
# Metres of skin shown round a crossing in those pictures, and how tall a picture is at least for its width.
MARGIN = 0.2
TALL = 0.7
MOVIE = "tyrannosaurus-folds.mp4"


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the study rex_seat.py built")
    parser.add_argument("--numbers", type=Path, default=FIFTH, help="the fifth refit's numbers")
    parser.add_argument("--estimates", type=Path, default=SECOND, help="the second refit's numbers, for the estimates")
    parser.add_argument("--motion", type=Path, default=MOTION, help="the motion check's numbers")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and pictures")
    parser.add_argument("--build", type=Path, default=BUILD, help="the study and film")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="draw one frame of the film in this many")
    parser.add_argument("--no-frames", action="store_true", help="set the film up, draw nothing")
    parser.add_argument("--stride", type=int, default=1, help="measure one frame in this many")
    parser.add_argument("--reach", type=float, help="one reach in metres for every fold, in place of the shortest of REACHES that parts each")
    parser.add_argument("--full", type=float, default=FULL, help="metres from a seed within which a point takes all of the mean")
    parser.add_argument("--fade", type=float, default=FADE, help="metres from a seed beyond which a point keeps its own move")
    parser.add_argument("--keep", choices=tuple(KEEP), default=KEPT, help="a trial: the limbs whose skin keeps its own shape")
    parser.add_argument("--lead", type=float, default=LEAD, help="a trial: how many times as much that skin counts in the mean as other skin")
    parser.add_argument("--no-trials", action="store_true", help="leave out the other settings tried at rest")
    parser.add_argument("--self-test", action="store_true", help="check the arithmetic against Blender's own and stop")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def fail(message):
    raise SystemExit(f"folds: {message}")


def at_places(values, place, count):
    """The mean, for each place of a skin, of what its points have."""
    total = np.zeros((count, values.shape[1]))
    np.add.at(total, place, values)
    return total / np.bincount(place, minlength=count)[:, None]


def sided(pairs, owner, names):
    """How many pairs lie between each two parts of the body, a part's side kept, the most first."""
    found = {}
    for a, b in pairs:
        kind = " × ".join(sorted({names[owner[a]], names[owner[b]]}))
        found[kind] = found.get(kind, 0) + 1
    return dict(sorted(found.items(), key=lambda item: (-item[1], item[0])))


# --- a check that needs no study --------------------------------------------


def self_test():
    """Part two made-up solids pushed into each other, and check this tool's arithmetic against Blender's own."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    group = bpy.context.scene.collection

    def solid(name, at=(0.0, 0.0, 0.0), **how):
        found = bmesh.new()
        bmesh.ops.create_uvsphere(found, **how)
        bmesh.ops.triangulate(found, faces=found.faces)
        mesh = bpy.data.meshes.new(name)
        found.to_mesh(mesh)
        found.free()
        thing = bpy.data.objects.new(name, mesh)
        thing.location = at
        group.objects.link(thing)
        return thing

    def copy_at(thing, points, name):
        """A copy of a solid with its points where they are told to be, in the scene's space."""
        twin = thing.copy()
        twin.data = thing.data.copy()
        twin.name = name
        twin.data.vertices.foreach_set("co", np.asarray(points - np.array(thing.location), dtype=np.float32).ravel())
        twin.data.update()
        group.objects.link(twin)
        return twin

    def shared(one, other):
        """What two solids both hold, by Blender's own Boolean modifier."""
        cut_by = one.modifiers.new("Both", "BOOLEAN")
        cut_by.operation, cut_by.object, cut_by.solver = "INTERSECT", other, "EXACT"
        bpy.context.view_layer.update()
        result = bmesh.new()
        result.from_object(one, bpy.context.evaluated_depsgraph_get())
        holds = abs(result.calc_volume()) if result.faces else 0.0
        result.free()
        one.modifiers.remove(cut_by)
        return holds

    # A body and a limb beside it, a tenth of a metre apart: one skin of two sheets.
    trunk = solid("Body", u_segments=48, v_segments=24, radius=1.0)
    limb = solid("Limb", at=(1.6, 0.0, 0.0), u_segments=32, v_segments=16, radius=0.5)
    bpy.context.view_layer.update()
    first, many = base.drawn(trunk), len(trunk.data.vertices)
    before = np.vstack([first, base.drawn(limb)])
    faces = np.vstack([second.triangles(trunk.data), second.triangles(limb.data) + many])
    of_limb = np.arange(len(before)) >= many
    # The limb is taken a quarter of a metre towards the body, as narrowing takes a limb with its joint.
    move = np.where(of_limb[:, None], [-0.25, 0.0, 0.0], 0.0)
    place, count, corners, index = moving.joined(before, faces)
    welded = place[faces]

    def pairs_of(points):
        return moving.crossing(points, place, count, corners, index)

    def both(points, name):
        return shared(copy_at(trunk, points[:many], f"Body · {name}"), copy_at(limb, points[many:], f"Limb · {name}"))

    crossed = {"before": pairs_of(before), "moved": pairs_of(before + move)}
    held = {"moved": both(before + move, "moved")}
    if len(crossed["before"]) or not len(crossed["moved"]) or held["moved"] < 0.01:
        fail(f"self-test: a limb pushed into a body crosses it in {len(crossed['moved'])} pairs and shares {held['moved']:.4f} m3 with it")
    here, went = at_places(before, place, count), at_places(move, place, count)
    weight = fold.area_of(here, welded)
    seeds = fold.seeded(crossed["moved"], crossed["before"], welded, count)
    reach, full, fade = 0.5, 0.2, 0.6
    change, share = fold.parted(here, went, weight, seeds, reach, full, fade)
    after = before + move + change[place]
    crossed["parted"], held["parted"] = pairs_of(after), both(after, "parted")
    twice = motion.layered(after, faces, moving.STEP)["again"]
    if len(crossed["parted"]) or held["parted"] > 1e-9 or twice > 0:
        fail(f"self-test: parted, the limb still crosses the body in {len(crossed['parted'])} pairs and shares {held['parted']:.2e} m3 with it")
    # Far from the fold nothing is changed, and at it the two sheets take one move between their own.
    far = fold.nearest(here, here[seeds])
    if np.abs(change[far >= fade]).max() > 0 or not (share[far <= full] == 1).all() or not 0 < share[(far > full) & (far < fade)].mean() < 1:
        fail("self-test: the share of the mean a point takes does not fall from all to none between the two lengths")
    # At the fold each sheet takes something between the two sheets' own moves: the body gives way and the limb comes less far.
    of_limb_place = np.zeros(count, dtype=bool)
    of_limb_place[place[of_limb]] = True
    taken = (went + change)[:, 0]
    gives, short = -taken[seeds & ~of_limb_place], 0.25 + taken[seeds & of_limb_place]
    if not len(gives) or not len(short) or min(gives.min(), short.min()) <= 0 or max(gives.max(), short.max()) >= 0.25:
        fail("self-test: at the fold a sheet does not take a move between the body's and the limb's own")

    # A move that is the same everywhere is the move of the space round every point: it is not changed.
    level = np.tile([0.1, -0.2, 0.3], (count, 1))
    if np.abs(fold.parted(here, level, weight, seeds, reach, full, fade)[0]).max() > 1e-12:
        fail("self-test: a move that is the same everywhere was changed by parting it")

    # The mean is the one made from Blender's own search of the points in reach, and the nearest seed is Blender's nearest.
    tree = KDTree(count)
    for at, point in enumerate(here):
        tree.insert(Vector(point), at)
    tree.balance()
    some = np.flatnonzero(share > 0)[:: max(1, int((share > 0).sum()) // 40)]
    mine = fold.mean_move(here, went, weight, reach, some)
    worst = 0.0
    for row, at in zip(mine, some, strict=True):
        near = tree.find_range(Vector(here[at]), reach)
        ids, apart = np.array([found[1] for found in near]), np.array([found[2] for found in near])
        counted = weight[ids] * wrap.beside(apart, reach)
        worst = max(worst, float(np.abs(counted @ went[ids] / counted.sum() - row).max()))
    # Blender's search keeps its points in single precision.
    if len(some) < 20 or worst > 1e-6:
        fail(f"self-test: the mean of the moves in reach is {worst:.2e} from the one made with Blender's own search, over {len(some)} points")
    seeds_tree = KDTree(int(seeds.sum()))
    for at, point in enumerate(here[seeds]):
        seeds_tree.insert(Vector(point), at)
    seeds_tree.balance()
    theirs = np.array([seeds_tree.find(Vector(point))[2] for point in here])
    if np.abs(far - theirs).max() > 1e-6:
        fail("self-test: the distance to the nearest seed is not Blender's")

    # The area a point stands for adds up to the area Blender gives the solids' faces.
    area = sum(face.area for thing in (trunk, limb) for face in thing.data.polygons)
    if abs(weight.sum() / area - 1) > 1e-6:
        fail(f"self-test: the points stand for {weight.sum():.5f} m2 of skin and Blender's faces have {area:.5f}")

    # Where a plane meets a skin is where Blender's own cut of it runs.
    across, where = 0, 0.3137
    lengths, _ = fold.cut(first, second.triangles(trunk.data), where, axis=across)
    sliced = bmesh.new()
    sliced.from_mesh(trunk.data)
    made = bmesh.ops.bisect_plane(sliced, geom=[*sliced.verts, *sliced.edges, *sliced.faces], plane_co=(where, 0.0, 0.0), plane_no=(1.0, 0.0, 0.0))
    theirs = sum(edge.calc_length() for edge in made["geom_cut"] if isinstance(edge, bmesh.types.BMEdge))
    sliced.free()
    mine = float(np.linalg.norm(lengths[:, 0] - lengths[:, 1], axis=1).sum())
    if not len(lengths) or abs(mine / theirs - 1) > 1e-5 or np.abs(lengths[:, :, across] - where).max() > 1e-9:
        fail(f"self-test: a plane meets a ball along {mine:.5f} m and Blender's own cut runs {theirs:.5f} m")

    # A key that holds a change is mixed by Blender as the arithmetic mixes it.
    rest = base.stored(trunk)
    trunk.shape_key_add(name="Basis", from_mix=False)
    key = trunk.shape_key_add(name=PARTED, from_mix=False)
    fifth.put(key, rest + change[place][:many])
    trunk.data.update()
    key.value = 1.0
    bpy.context.view_layer.update()
    if np.abs(change[place][:many]).max() < 0.01 or np.abs(base.drawn(trunk) - (rest + change[place][:many])).max() > 1e-6:
        fail("self-test: Blender's mix of a key that holds a change is not the arithmetic's")
    print(
        f"folds: self-test passed · a limb pushed into a body crossed it in {len(crossed['moved'])} pairs and shared {held['moved']:.4f} m3 with it by Blender's Boolean · "
        f"parted, no pair and nothing shared · at the fold the body gives way by up to {gives.max():.3f} m and the limb comes up to {short.max():.3f} m short of its 0.250 · "
        f"the mean agrees with Blender's own search over {len(some)} points"
    )


# --- the study --------------------------------------------------------------


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    if not args.study.exists():
        fail(f"{args.study} is missing: build the fifth refit first (just rex-seat)")
    if args.stride < 1 or args.every < 1:
        fail("a stride and a step must be at least one frame")
    told = json.loads(args.numbers.read_text(encoding="utf-8"))
    estimates = json.loads(args.estimates.read_text(encoding="utf-8"))
    played = json.loads(args.motion.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene

    # The animals the fifth refit's study has: the artist's, the first refit's and the fifth's.
    groups, rigs, skins = {}, {}, {}
    for key in ("original", "lengths", "seat"):
        groups[key] = bpy.data.collections.get(TITLES[key])
        if groups[key] is None:
            fail(f"{args.study.name} has no '{TITLES[key]}' animal: build it with just rex-seat")
        rigs[key] = next(thing for thing in groups[key].objects if thing.type == "ARMATURE")
        dressed = [thing for thing in rigs[key].children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
        skins[key] = max(dressed, key=lambda thing: len(thing.data.vertices))
    hull_groups = {"seat": bpy.data.collections.get(BONES["seat"])}
    if hull_groups["seat"] is None or not hull_groups["seat"].objects:
        fail(f"{args.study.name} has no hulls for '{TITLES['seat']}': build it with just rex-seat")
    rig, control = rigs["seat"], skins["seat"]
    scale = float(rig.matrix_world.to_scale()[0])
    if abs(scale / told["metres_for_one_file_unit"] - 1) > base.VERIFY:
        fail(f"the study is at {scale:.4f} metres a unit, the fifth refit's numbers at {told['metres_for_one_file_unit']}")
    blocks = control.data.shape_keys.key_blocks if control.data.shape_keys else []
    if len(blocks) != 14:
        fail(f"the fifth refit's skin has {max(len(blocks) - 1, 0)} shape keys, not 13")
    for key in list(blocks)[1:]:
        saved = told["amount"].get(key.name.removeprefix(PREFIX).split()[0])
        if saved is None or abs(key.value - saved) > base.VERIFY * max(saved, 1e-3):
            fail(f"the fifth refit's key '{key.name}' is at {key.value:.5f}, not at its saved value")
    if skins["lengths"].data.shape_keys is not None:
        fail("the first refit's skin has shape keys: it is not the skin that refit left")
    faces = second.triangles(control.data)
    polygons = [tuple(face.vertices) for face in control.data.polygons]
    # The groups a shape key was made with are on the skin too. They are no bones' and hold nothing.
    bones = [group.name for group in control.vertex_groups if not group.name.startswith(PREFIX)]
    held_by = [name for name in bones if name in rig.data.bones]
    shares = base.weights(control, bones)
    for key in ("original", "lengths"):
        if not np.array_equal(second.triangles(skins[key].data), faces):
            fail(f"the skin of '{TITLES[key]}' is not the same triangles as the fifth refit's")
        if np.abs(base.weights(skins[key], held_by) - base.weights(control, held_by)).max() > 1e-6:
            fail(f"the skin of '{TITLES[key]}' is not held by its bones as the fifth refit's is")

    # The seventh animal: a copy of the fifth's with data of its own, two stands along.
    family = [rig, *rig.children]
    twins = base.copy_of(family, scene)
    groups["folds"] = bpy.data.collections.new(TITLES["folds"])
    hull_groups["folds"] = bpy.data.collections.new(BONES["folds"])
    for group in (groups["folds"], hull_groups["folds"]):
        scene.collection.children.link(group)
    for thing, twin in zip(family, twins, strict=True):
        scene.collection.objects.unlink(twin)
        (hull_groups if hull_groups["seat"] in thing.users_collection else groups)["folds"].objects.link(twin)
    rigs["folds"], skins["folds"] = twins[0], twins[family.index(control)]
    new_rig, skin = rigs["folds"], skins["folds"]
    was = rig.parent
    stand = bpy.data.objects.new("Stand · folds", None)
    groups["folds"].objects.link(stand)
    stand.location, stand.scale = (was.location[0] + 2 * base.APART, 0.0, 0.0), was.scale
    new_rig.parent = stand
    floors = [thing for thing in groups["seat"].objects if thing.name.startswith("Floor")]
    floors.append(bpy.data.objects.new("Floor · folds", floors[0].data))
    groups["folds"].objects.link(floors[-1])
    floors[-1].location, floors[-1].color = stand.location, second.GROUND
    stands = {key: rigs[key].parent.location.copy() for key in MEASURED}
    if skin.data.shape_keys is None or skin.data.shape_keys == control.data.shape_keys:
        fail("the copy's skin has not shape keys of its own")
    clips = {key: {name: bpy.data.actions.get(name if key == "original" else f"{name} · body") for name in base.CLIPS} for key in MEASURED}
    if any(None in mine.values() for mine in clips.values()):
        fail("the study has lost a clip")
    planted = base.PLANTED * scale
    # Skin the animal stands on in any clip must be left where it is, so its feet meet the ground as they did.
    standing = third.stood_on(scene, new_rig, skin, list(clips["folds"].values()), planted)
    if int(standing.sum()) != told["points_stood_on"]:
        fail(f"the animal stands on {int(standing.sum())} points, the fifth refit's on {told['points_stood_on']}")
    for one in rigs.values():
        base.at_rest(one)
    scene.frame_set(0)
    bpy.context.view_layer.update()
    for key in ("lengths", "seat", "folds"):
        if np.abs(np.array(skins[key].matrix_world) - np.array(rigs[key].matrix_world)).max() > 1e-6:
            fail(f"the skin of '{TITLES[key]}' is not in its rig's own space")
        if abs(float(rigs[key].matrix_world.to_scale()[0]) / scale - 1) > 1e-9:
            fail(f"'{TITLES[key]}' is not at the fifth refit's scale")

    # Three skins in one rig's space: the first refit's, the second's, and the fifth's with its keys at their values.
    keys = list(skin.data.shape_keys.key_blocks)[1:]
    rest, fifth_skin = fourth.mixed(skin.data.shape_keys.key_blocks)
    if np.abs(fifth_skin - fourth.mixed(blocks)[1]).max() > 0:
        fail("the copy's skin is not the fifth refit's")
    lengths_skin = base.stored(skins["lengths"])
    as_made = {key.name: third.keyed(key) - rest for key in keys}
    region_of = {key.name: key.name.removeprefix(PREFIX).split()[0] for key in keys}
    theirs = {region_of[key.name]: float(key.value) for key in keys}
    # Points that lie in one place in the skin the refits start from are one place in all of them.
    place, count, corners, index = moving.joined(rest, faces)
    if len(index) != len(faces):
        fail(f"{len(faces) - len(index)} triangles of the skin have two corners in one place")
    welded = place[faces]
    for label, points in (("first", lengths_skin), ("fifth", fifth_skin)):
        if motion.opened(points * scale, place) > moving.TOGETHER:
            fail(f"points of the {label} refit's skin that lie in one place in the second's are apart")
    names, owner = motion.owners(base.weights(control, held_by), faces, [motion.region_of(name, moving.REGIONS, moving.PAIRED) for name in held_by])
    if "other" in names:
        fail("a bone that holds skin has no part of the body named for it")

    # Where the fifth refit's skin crosses itself and the first refit's does not, each as its rig draws it at rest.
    crossed = {"first": moving.crossing(base.drawn(skins["lengths"]), place, count, corners, index), "fifth": moving.crossing(base.drawn(control), place, count, corners, index)}
    seeds = fold.seeded(crossed["fifth"], crossed["first"], welded, count)
    if not seeds.any():
        fail("the fifth refit's skin crosses itself nowhere that the first refit's does not")
    fresh_pairs = [pair for pair in crossed["fifth"] if (int(pair[0]), int(pair[1])) not in {(int(a), int(b)) for a, b in crossed["first"]}]
    seeded_by = sided(fresh_pairs, owner, names)

    # Every move the skin has taken since the first refit, side by side: the narrowing, then each key's.
    before = at_places(lengths_skin, place, count) * scale
    taken = np.hstack([at_places(rest - lengths_skin, place, count), *(at_places(as_made[key.name], place, count) for key in keys)]) * scale
    area = fold.area_of(before, welded)
    # Seeds that lie near each other are one fold, and each place is parted with the fold it lies nearest.
    seed_at = np.flatnonzero(seeds)
    fold_of_seed = fold.grouped(before[seed_at], 2 * args.fade)
    fold_of = fold_of_seed[fold.nearest_of(before, before[seed_at])[1]]
    number_of = np.full(count, -1, dtype=np.int64)
    number_of[seed_at] = fold_of_seed
    part_of = [name.rsplit(" ", 1)[0] if name.endswith((" L", " R")) else name for name in names]
    folds = []
    for number in range(int(fold_of_seed.max()) + 1):
        mine = [pair for pair in fresh_pairs if number_of[welded[pair[0], 0]] == number]
        folds.append(
            {
                "named_for": next(iter(sided(mine, owner, names)), "nothing"),
                "seeds": int((fold_of_seed == number).sum()),
                "pairs": len(mine),
                "between_two_parts": sum(1 for a, b in mine if part_of[owner[a]] != part_of[owner[b]]),
            }
        )
    if sum(one["pairs"] for one in folds) != len(fresh_pairs):
        fail("a crossing pair is of no fold")

    def parted_by(reach, full, fade, keep, lead):
        """What parting changes: in the narrowing, in each key's move, and how much of the mean each place takes.

        `reach` is one length for every fold, or a length for each.
        """
        each = reach if np.isscalar(reach) else np.asarray(reach, dtype=np.float64)[fold_of]
        kept = [at for at, name in enumerate(bones) if KEEP[keep] and name.startswith(KEEP[keep])]
        keeps = at_places(shares[:, kept].sum(axis=1, keepdims=True), place, count)[:, 0]
        change, share = fold.parted(before, taken, area * (1.0 + (lead - 1.0) * keeps), seeds, each, full, fade, keeps)
        change = change[place] / scale
        if np.abs(change[standing]).max() > 0:
            fail("parting the skin would move a point the animal stands on")
        return change[:, :3], {key.name: as_made[key.name] + change[:, 3 * at + 3 : 3 * at + 6] for at, key in enumerate(keys)}, share

    # What the fifth refit measures, as it measures it.
    owner_bone = shares[faces].sum(axis=1).argmax(axis=1)
    hulls = {thing.name.split(".")[0]: thing for thing in hull_groups["folds"].objects}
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
        some = faces[np.isin(owner_bone, mine)]
        some = some[body.between(points, some, start, end - start, float(np.linalg.norm(end - start)))]
        return body.under(points, some, start, end - start) * scale**3

    def both(points, region):
        return sum(segment(points, region, side) for side in base.SIDES) / 2

    solids = {}
    for name, solid in ((ENVELOPE, round_spine), (HIPS, round_hips)):
        turn = np.array(solid.matrix_world)[:3, :3]
        solids[name] = third.held(solid.data)[0] * abs(float(np.linalg.det(turn)))
        if abs(solids[name] / told["envelope_m3" if name == ENVELOPE else "hips_m3"] - 1) > base.VERIFY:
            fail(f"the {name.lower()} holds {solids[name]:.4f} m3, not what the fifth refit's numbers say")
    stands_out = (solids[HIPS] - solids[ENVELOPE]) / 2
    row = sorted(
        ((name.split()[0], third.in_space_of(thing, skin)[:, 1]) for name, thing in hulls.items() if name.split()[0] in ALONG),
        key=lambda found: float(found[1].mean()),
    )
    if tuple(dict.fromkeys(region for region, _ in row)) != ALONG:
        fail("the hulls of the head, neck, trunk and tail are not in that order along the body")
    cuts = {(a, b): float(ends.max() + starts.min()) / 2 for (a, ends), (b, starts) in pairwise(row) if a != b}
    for (a, b), cut in cuts.items():
        if abs(cut * scale - told["cuts_m"][f"{a} | {b}"]) > 1e-3:
            fail(f"the cut between the {a.lower()} and the {b.lower()} is not where the fifth refit has it")
    stretch = dict(zip(ALONG, pairwise([-math.inf, *cuts.values(), math.inf]), strict=True))
    outward = wrap.wound(rest, faces)
    of_a_leg = np.isin(owner_bone, columns(LIMBS["legs"][1]))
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

    def fitted_by(start, moves):
        """The skin at some values of its keys, and the fifth refit's measure of each region of it."""
        by_region = {}
        for name, move in moves.items():
            by_region[region_of[name]] = by_region.get(region_of[name], 0.0) + move

        def at(amounts):
            return wrap.blended(start, by_region, amounts)

        measures = {"Thigh": lambda amounts: stands_out + (whole(at(amounts)) - whole(at({**amounts, "Thigh": 1.0}))) / 2}
        for region in second.FITTED:
            if region != "Thigh":
                measures[region] = lambda amounts, region=region: both(at(amounts), region)
        for part, region in MEASURED_IN.items():
            measures[part] = lambda amounts, region=region: wrap.slab(at(amounts), measured_on[region], *stretch[region], facing=outward) * scale**3
        measures["Trunk"] = lambda amounts: whole(at(amounts))
        return at, measures

    # The fifth refit's skin measures here as that refit saved it, or these are not its measures.
    fitted_to = told["fitted_to"]
    at_fifth, measures_fifth = fitted_by(rest, as_made)
    if np.abs(at_fifth(theirs) - fifth_skin).max() > 1e-9:
        fail("the fifth refit's keys do not add up to its skin")
    held_fifth = {name: measure(theirs) for name, measure in measures_fifth.items()}
    for name, value in held_fifth.items():
        saved = told["for_each_estimate"][fitted_to]["holds_m3"][name]
        if abs(value / saved - 1) > base.VERIFY:
            fail(f"the fifth refit's {name.lower()} measures {value:.5f} m3 here and {saved} in its own numbers")
    regions = estimates["estimated_m3"][fitted_to]["regions"]
    wanted = {**{region: regions[region] for region in second.FITTED}, **{part: regions[region] for part, region in MEASURED_IN.items()}, "Trunk": estimates["estimated_m3"][fitted_to]["body"]}
    for name, value in wanted.items():
        if abs(value / told["for_each_estimate"][fitted_to]["estimated_m3"][name] - 1) > base.VERIFY:
            fail(f"the {name.lower()} is not fitted to the estimate the fifth refit fitted it to")

    turn = np.array(skin.matrix_world)

    def tried(reach, full, fade, keep, lead):
        """The skin parted with these settings and fitted again, and where it then crosses itself.

        The skin is worked out and not drawn by the rig, and nothing in the study is changed.
        """
        narrowing_, parted_, share_ = parted_by(reach, full, fade, keep, lead)
        at_, measures_ = fitted_by(rest + narrowing_, parted_)
        amounts_, _ = wrap.settled(measures_, wanted, rounds=ROUNDS, near=SETTLED)
        skin_ = at_(amounts_)
        pairs_ = moving.crossing(skin_ @ turn[:3, :3].T + turn[:3, 3], place, count, corners, index)
        return {"share": share_, "measures": measures_, "amounts": amounts_, "skin": skin_, "pairs": pairs_}

    def between(found_, number):
        """How many crossing pairs between two parts of the body have a corner in one fold's skin."""
        inside = (found_["share"] > 0) & (fold_of == number)
        return sum(1 for a, b in found_["pairs"] if part_of[owner[a]] != part_of[owner[b]] and (inside[welded[a]].any() or inside[welded[b]].any()))

    # Each fold takes the shortest reach that parts its two sheets, because a longer one widens a thin limb again.
    if args.reach is None:
        reaches = [REACHES[0]] * len(folds)
        for number, one in enumerate(folds):
            one["left_between_two_parts"] = {}
            for reach in REACHES:
                reaches[number] = reach
                left = between(tried(list(reaches), args.full, args.fade, args.keep, args.lead), number)
                one["left_between_two_parts"][f"{reach:.2f}"] = left
                if not left:
                    break
            else:
                # None parts it: the one that leaves fewest, and of those the shortest.
                reaches[number] = min(REACHES, key=lambda reach, one=one: (one["left_between_two_parts"][f"{reach:.2f}"], reach))
            one["reach_m"] = reaches[number]
    else:
        reaches = [args.reach] * len(folds)
        for one in folds:
            one["reach_m"] = args.reach
    narrowing, parted_as, share = parted_by(reaches, args.full, args.fade, args.keep, args.lead)
    extra = skin.shape_key_add(name=PARTED, from_mix=False)
    fifth.put(extra, rest + narrowing)
    extra.value = 1.0
    for key in keys:
        fifth.put(key, rest + parted_as[key.name])
    skin.data.update()
    print(
        f"folds: {len(crossed['fifth'])} pairs of the fifth refit's skin cross, {motion.fresh(crossed['fifth'], crossed['first'])} of them not the first refit's · "
        f"{int(seeds.sum())} places are seeds · {int((share > 0).sum())} places of {count} take some of the mean move, {int((share >= 1).sum())} all of it"
    )
    for one in folds:
        print(f"folds: a fold at {one['named_for']} · {one['seeds']} seeds from {one['pairs']} pairs, {one['between_two_parts']} of them between two parts · reach {one['reach_m']:.2f} m · left at each reach tried {one.get('left_between_two_parts', {})}")

    # Parted, the skin holds something else. Every key is fitted again, to the same estimates.
    at, measures = fitted_by(rest + narrowing, parted_as)
    unfitted = at(theirs)
    held_unfitted = {name: measure(theirs) for name, measure in measures.items()}
    amounts, rounds = wrap.settled(measures, wanted, rounds=ROUNDS, near=SETTLED)
    found = {name: measure(amounts) for name, measure in measures.items()}
    final = at(amounts)
    for name, value in found.items():
        if wrap.missed(value, wanted[name], amounts[name]) > third.NEAR:
            fail(f"the {name.lower()} is fitted to {wanted[name]:.5f} m3 and the skin holds {value:.5f}")
    for key in keys:
        key.value = amounts[region_of[key.name]]
    bpy.context.view_layer.update()
    apart = float(np.abs(base.drawn(skin) - (final @ turn[:3, :3].T + turn[:3, 3])).max())
    if apart > third.SAME:
        fail(f"Blender's mix of the keys is {apart:.2e} m from the arithmetic")
    print(
        f"folds: {len(keys)} keys fitted again in {rounds} rounds · "
        + " · ".join(f"{name.lower()} {theirs[name]:.3f} to {value:.3f}" for name, value in amounts.items())
        + f" · skin {held_fifth['Trunk']:.4f}, parted {held_unfitted['Trunk']:.4f}, fitted again {found['Trunk']:.4f} m3 for an estimate of {wanted['Trunk']:.4f}"
    )

    # At rest: each skin as the rig draws it, measured as the motion check measures it.
    hull_things = {key: [(thing, base.stored(thing)) for thing in hull_groups[key].objects if not thing.name.startswith("Envelope")] for key in KEYS}

    def measured(keys_=MEASURED, bones_too=True):
        """Each of these animals as the rig draws it now. The artist's comes first."""
        out = {}
        for key in keys_:
            points = base.drawn(skins[key])
            pairs = moving.crossing(points, place, count, corners, index)
            one = {"points": points, "pairs": pairs, "volume_m3": wrap.enclosed(points, faces), "seams_open_m": motion.opened(points, place)}
            if one["seams_open_m"] > moving.TOGETHER:
                fail(f"points of '{TITLES[key]}' that lie in one place at rest are {one['seams_open_m'] * 1000:.2f} mm apart")
            lines = motion.layered(points, faces, moving.STEP)
            if lines["open"] or abs(lines["whole"] / one["volume_m3"] - 1) > moving.AGREE:
                fail(f"lines sent through the skin of '{TITLES[key]}' find it to hold {lines['whole']:.4f} m3 and the sum {one['volume_m3']:.4f}")
            one["twice_m3"], one["lowest_m"] = lines["again"], float(points[:, 2].min())
            if "original" in out:
                one["not_in_original"] = motion.fresh(pairs, out["original"]["pairs"])
            if bones_too and key in hull_things:
                one["bones"] = moving.covered(points, polygons, hull_things[key])
            out[key] = one
        return out

    def crossing_of(one, first=None):
        out = {"pairs": len(one["pairs"]), "triangles": motion.touched(one["pairs"]), "kinds": motion.kinds(one["pairs"], owner, names), "sided": sided(one["pairs"], owner, names)}
        if "not_in_original" in one:
            out["not_in_original"] = one["not_in_original"]
        if first is not None:
            out["not_in_first"] = motion.fresh(one["pairs"], first["pairs"])
        return out

    def report_of(one, first=None):
        out = {"volume_m3": one["volume_m3"], "twice_m3": one["twice_m3"], "crossing": crossing_of(one, first)}
        if "bones" in one:
            out["bones"] = one["bones"]
        return out

    still = measured(("original", "lengths", "seat", "folds"))
    for key in keys:
        key.value = theirs[region_of[key.name]]
    bpy.context.view_layer.update()
    still["unfitted"] = measured(("original", "folds"))["folds"]
    for key in keys:
        key.value = amounts[region_of[key.name]]
    bpy.context.view_layer.update()
    at_rest = {
        "original": report_of(still["original"]),
        "first": report_of(still["lengths"]),
        "fifth": report_of(still["seat"], still["lengths"]),
        "parted_at_the_fifths_values": report_of(still["unfitted"], still["lengths"]),
        "after": report_of(still["folds"], still["lengths"]),
    }
    # The fifth refit's skin and the artist's measure here as the motion check saved them.
    for mine, theirs_, whose in ((at_rest["fifth"], played["at_rest"]["seat"], "fifth refit's"), (at_rest["original"], played["at_rest"]["original"], "artist's")):
        same = mine["crossing"]["pairs"] == theirs_["crossing"]["pairs"] and abs(mine["twice_m3"] - theirs_["twice_m3"]) <= base.VERIFY * max(theirs_["twice_m3"], 1e-3)
        if not same or abs(mine["volume_m3"] / theirs_["volume_m3"] - 1) > base.VERIFY:
            fail(f"at rest the {whose} skin does not measure as the motion check saved it")
    for region, one in at_rest["fifth"]["bones"].items():
        saved = told["bones"]["after"][region]
        if abs(one["outside_share"] - saved["outside_share"]) > 0.02 or abs(one["farthest_outside_m"] - saved["farthest_outside_m"]) > 1e-3:
            fail(f"at rest the {region} hulls of the fifth refit's skin are not covered as its numbers say")
    for label in ("fifth", "parted_at_the_fifths_values", "after"):
        one = at_rest[label]
        print(
            f"folds: at rest · {label} · holds {one['volume_m3']:.4f} m3, {one['twice_m3'] * 1000:.2f} litres of it twice · crosses itself in {one['crossing']['pairs']} pairs, "
            f"{one['crossing']['not_in_first']} of them not the first refit's · " + " · ".join(f"{kind} {many}" for kind, many in list(one["crossing"]["kinds"].items())[:5])
        )
    print(f"folds: at rest · first refit {at_rest['first']['crossing']['pairs']} pairs · artist's {at_rest['original']['crossing']['pairs']} pairs")

    # Other settings, each at rest alone. The skin is worked out and not drawn by the rig, and nothing in the study is changed.
    trials = {}
    for label, how in {} if args.no_trials else TRIALS.items():
        set_to = {"reach": reaches, "full": args.full, "fade": args.fade, "keep": args.keep, "lead": args.lead, **how}
        found_ = tried(**set_to)
        kinds_ = motion.kinds(found_["pairs"], owner, names)
        trials[label] = {
            "reach_m": set_to["reach"],
            "full_m": set_to["full"],
            "fade_m": set_to["fade"],
            "keeps_its_shape": list(KEEP[set_to["keep"]]),
            "lead": set_to["lead"],
            "places": int((found_["share"] > 0).sum()),
            "pairs": len(found_["pairs"]),
            "not_in_first": motion.fresh(found_["pairs"], still["lengths"]["pairs"]),
            "upper_arm_with_chest": kinds_.get("neck × upper arm", 0),
            "thigh_with_trunk": kinds_.get("thigh × trunk", 0),
            "upper_arm_at_the_fifths_values_m3": found_["measures"]["Humeral"](theirs),
            "upper_arm_m3": found_["measures"]["Humeral"](found_["amounts"]),
            "amount_of_the_upper_arms": found_["amounts"]["Humeral"],
            "farthest_m": float(np.linalg.norm(found_["skin"] - fifth_skin, axis=1).max()) * scale,
        }
        print(
            f"folds: tried · {label} · {trials[label]['pairs']} pairs, {trials[label]['not_in_first']} not the first refit's · "
            f"an upper arm holds {trials[label]['upper_arm_m3'] * 1000:.2f} litres with its keys at {trials[label]['amount_of_the_upper_arms']:.3f} · farthest {trials[label]['farthest_m'] * 1000:.0f} mm"
        )
    if trials and abs(trials["as fitted"]["pairs"] - at_rest["after"]["crossing"]["pairs"]) > 4:
        fail("the skin as worked out and the skin as the rig draws it do not cross themselves alike")

    # Where the volume lies, how sharply the skin was moved, and how far.
    along = {
        "estimated": {**{region: regions[region] for region in ALONG}, **{limb: 2 * sum(regions[region] for region in own) for limb, (own, _) in LIMBS.items()}},
        "fifth": stretches(fifth_skin),
        "after": stretches(final),
    }
    sharp = {"edges": 0}
    for label, points, since in (("fifth", fifth_skin, rest), ("after", final, rest), ("parting", final, fifth_skin)):
        jumps = wrap.steps(rest, points - since, faces) * scale
        sharp[label] = {"largest_m": float(jumps.max()), **{f"over_{round(100 * least)}cm": int((jumps > least).sum()) for least in SHARP}}
        sharp["edges"] = len(jumps)
    far = np.linalg.norm(final - fifth_skin, axis=1) * scale
    far_unfitted = np.linalg.norm(unfitted - fifth_skin, axis=1) * scale
    print(
        f"folds: parting and fitting again moves {int((far > third.MOVED).sum())} points over 1 cm, the farthest {far.max() * 1000:.0f} mm · "
        f"parting alone {int((far_unfitted > third.MOVED).sum())}, the farthest {far_unfitted.max() * 1000:.0f} mm · steps {sharp}"
    )

    # The feet in every clip, against the fifth refit's.
    feet = {side: base.owned(bones, shares, second.SOLE, f".{side}") for side in base.SIDES}
    ground = {}
    for name in base.CLIPS:
        for key in KEYS:
            base.play(rigs[key], clips[key][name])
        lowest, hanging = third.footing(scene, control, skin, clips["folds"][name], feet, planted)
        ground[name] = {"lowest_points_apart_m": lowest, "planted_foot_left_hanging_m": hanging}
        if max(lowest, hanging) > third.GROUNDED:
            fail(f"in {name} the feet are {max(lowest, hanging) * 1000:.1f} mm from where the fifth refit has them")
    print("folds: the feet stay where the fifth refit has them · " + " · ".join(f"{name} {max(one.values()) * 1000:.2f} mm" for name, one in ground.items()))

    # In motion: every frame of every clip, the artist's animal, the fifth refit's and this one.
    in_motion, by_frame, worst = {}, {}, {}
    for name in base.CLIPS:
        for key in MEASURED:
            base.play(rigs[key], clips[key][name])
        start, end = (round(value) for value in clips["folds"][name].frame_range)
        frames = list(range(start, max(end, start + 1), args.stride))
        series = {key: {"volume_m3": [], "twice_m3": [], "pairs": [], "not_in_original": [], "kinds": [], "bones": []} for key in MEASURED}
        for frame in frames:
            scene.frame_set(frame)
            now = measured()
            for key in MEASURED:
                mine, one = series[key], now[key]
                mine["volume_m3"].append(one["volume_m3"])
                mine["twice_m3"].append(one["twice_m3"])
                mine["pairs"].append(len(one["pairs"]))
                mine["kinds"].append(motion.kinds(one["pairs"], owner, names))
                if key != "original":
                    mine["not_in_original"].append(one["not_in_original"])
                    mine["bones"].append(one["bones"])
        in_motion[name], by_frame[name] = {}, {"frames": frames}
        for key in MEASURED:
            mine = series[key]
            by_frame[name][key] = {"twice_m3": mine["twice_m3"], "pairs": mine["pairs"]}
            if key == "original":
                continue
            by_frame[name][key]["not_in_original"] = mine["not_in_original"]
            every_kind = sorted({kind for kinds in mine["kinds"] for kind in kinds})
            most = {kind: max(kinds.get(kind, 0) for kinds in mine["kinds"]) for kind in every_kind}
            mean = {kind: sum(kinds.get(kind, 0) for kinds in mine["kinds"]) / len(frames) for kind in every_kind}
            report = {
                "volume_m3": motion.over(mine["volume_m3"]),
                "twice_m3": motion.over(mine["twice_m3"]),
                "crossing": {
                    "pairs": motion.over(mine["pairs"]),
                    "not_in_original": motion.over(mine["not_in_original"]),
                    "kinds_most": dict(sorted(most.items(), key=lambda item: (-item[1], item[0]))),
                    "kinds_mean": dict(sorted(mean.items(), key=lambda item: (-item[1], item[0]))),
                },
                "bones_farthest_outside_m": {region: max(one[region]["farthest_outside_m"] for one in mine["bones"]) for region in mine["bones"][0]},
            }
            # Frame numbers, not places in the list, where one frame in several was measured.
            for one in (report["volume_m3"], report["twice_m3"], report["crossing"]["pairs"], report["crossing"]["not_in_original"]):
                one["at_most"] = frames[one["at_most"]]
            in_motion[name][key] = report
            pairs = report["crossing"]["pairs"]
            print(
                f"folds: {name} · {key} · {len(frames)} frames · up to {report['twice_m3']['most'] * 1000:.1f} litres held twice · crosses itself in "
                f"{pairs['least']:.0f} to {pairs['most']:.0f} pairs, {pairs['mean']:.0f} on average, {report['crossing']['not_in_original']['mean']:.0f} on average not the artist's"
            )
        worst[name] = in_motion[name]["seat"]["crossing"]["pairs"]["at_most"]
        if args.stride == 1:
            # The artist's animal and the fifth refit's measure in every frame as the motion check saved them.
            for key in ("original", "seat"):
                saved = played["by_frame"][name][key]
                if by_frame[name][key]["pairs"] != saved["pairs"] or base.differing(base.tidy(by_frame[name][key]["twice_m3"]), saved["twice_m3"]):
                    fail(f"in {name} the skin of '{TITLES[key]}' does not measure as the motion check saved it")

    numbers = {
        "about": {
            "units": "metres and cubic metres, at the second refit's scale. Frames are counted from the start of each clip",
            "animals": "seat is the fifth refit's animal, unchanged. folds is a copy of it with all thirteen of its shape keys kept, each with a change put into it, and one more key. original is the artist's animal and first the first refit's, which changed lengths and no widths: both are the study's own and are only measured",
            "method": "a rig moves each point of a skin by the bones that hold it, so two sheets of skin a few centimetres apart that different bones hold can be taken through each other. Near where that has happened, each point takes in place of its own move the mean of the moves of all the skin that lay within reach of it in the first refit's skin, each point counted by the area of skin it stands for and by how near it lay: wholly at no distance, not at all at the reach, easing between. Sheets that lay side by side take nearly the same move and stay side by side",
            "seeds": "where the skin is parted is found, not chosen. Blender's tree of the skin's triangles gives every pair of triangles that cross, as the motion check asks it. pairs_in_the_fifth is how many the fifth refit's skin has at rest, of_them_not_the_firsts how many of those the first refit's skin has not, and by_part names those by the parts of the body that hold their two triangles most, a part's side kept. The corners of their triangles are the seeds: places is how many, counting points that lie in one place as one",
            "folds": "seeds within twice fade_m of each other are one fold, and each place is parted with the fold whose seeds it lies nearest. named_for is the kind most of a fold's pairs are of, seeds its places, pairs the crossing pairs it comes from and between_two_parts how many of those lie between two different parts of the body, which is one sheet through another and not a crease. reach_m is the reach of the mean taken in that fold: the shortest of reaches_tried_m at which no pair between two parts is left with a corner in the fold's skin, the keys fitted again each time and the folds taken in turn with those after at the shortest. left_between_two_parts is how many were left at each reach tried. A fold with no such pair takes the shortest",
            "parted": "a point within full_m of a seed takes the whole mean, one beyond fade_m keeps its own move, and between them a point takes part of each, easing in and out. All lengths are measured in the first refit's skin. places is how many places take some of the mean and places_wholly how many all of it. What is parted is each move the skin has taken since the first refit: the second refit's narrowing, whose change is kept as the shape key named in settings, and each of the fifth refit's thirteen keys, whose change is put into the key",
            "settings": "reaches_tried_m, full_m and fade_m are the lengths above. keeps_its_shape and lead belong to two trials that are left off: the limbs whose skin was carried with the space round it while keeping its own shape, here none, and how many times as much such skin counted in the mean, here once. measured_in is the skin the lengths are measured in and key the shape key that holds what parting does to the narrowing. epsilon_m2 and step_m are the motion check's, and one_frame_in is how many frames go by for each one measured",
            "trials": "other settings, each tried at rest alone, to say what the settings were chosen over. A trial changes what its name says and keeps the rest, and 'as fitted' changes nothing. reach_m is one length for every fold or a length for each, in the order of folds. Each is parted and fitted again as above, and its skin is worked out and not drawn by the rig, so its count can differ by a pair or two from at_rest. pairs and not_in_first are as in at_rest, upper_arm_with_chest and thigh_with_trunk the pairs of those two kinds, upper_arm_at_the_fifths_values_m3 and upper_arm_m3 what an upper arm holds before and after its keys are fitted again, amount_of_the_upper_arms the value they are fitted to, and farthest_m how far any point goes from the fifth refit's skin",
            "amount": "the value of a region's keys, fitted again as the fifth refit fits them, to the same estimates, because the parted skin holds something else. amount_of_the_fifth is what that refit left them at",
            "missed_by": "by what share a fitted volume misses what it was fitted to. Nothing where it was reached or where the value stopped at nothing or at one",
            "at_rest": "each skin with no clip and no pose, measured as the motion check measures it. original is the artist's, first the first refit's, fifth the fifth refit's, parted_at_the_fifths_values this one with its keys at the fifth refit's values, and after this one with its keys fitted again. volume_m3 is what the closed skin holds, counting space it holds twice once for each time, and twice_m3 the space it holds more than once. crossing is as the motion check reports it: pairs of triangles that cross, how many triangles are in some pair, kinds by the parts of the body with a part's side left out, sided the same with the side kept, not_in_original how many pairs the artist's animal has not, and not_in_first how many the first refit's has not. bones is as the fifth refit reports it",
            "held_m3": "what the fifth refit fits, measured its way: fifth is that refit's skin, parted_at_the_fifths_values this one before its keys are fitted again, after this one, estimated what each was fitted to. Thigh is one thigh with its hip, the other limb segments are one side between its two joints, Neck and Tail are those stretches of the body, and Trunk is the whole closed skin",
            "along_m3": "what the closed skin holds in each stretch between the fifth refit's cuts across the body, as that refit measures it",
            "steps": "how sharply a move changes from one point of the skin to the next: over every edge of the skin, counting points that lie in the same place as one, the largest change and how many edges change by more than 5 and 10 cm. fifth and after are those skins' moves from the second refit's skin. parting is the move from the fifth refit's skin to this one",
            "moved": "how far points of the skin went from the fifth refit's skin, by parting alone and by parting and fitting again, and how many triangles face the other way afterwards",
            "ground": "over each clip, the most this animal's lowest point parts from the fifth refit's, and the most a foot that the fifth refit has on the ground is left above it",
            "in_motion": "over every frame of each clip, for the fifth refit's animal and this one, as the motion check measures them. least, most and mean are over the frames and at_most is the first frame of the most. kinds_most is the most pairs of each kind in any one frame and kinds_mean the mean over the frames. bones_farthest_outside_m is, by region, the farthest any corner of a published hull reaches outside the skin in any frame",
            "by_frame": "frames is the frames measured. For the artist's animal, the fifth refit's and this one: the pairs and the space held twice, frame by frame, and for the two refits the pairs the artist's animal has not at the same frame",
        },
        "version": VERSION,
        "source": {
            "model": told["source"]["model"],
            "model_sha256": told["source"]["model_sha256"],
            "skeleton": told["source"]["skeleton"],
            "built_on": fifth.VERSION,
            "numbers_of_that": str(args.numbers.resolve().relative_to(ROOT)),
            "numbers_sha256": hashlib.sha256(args.numbers.read_bytes()).hexdigest(),
            "estimates_from": str(args.estimates.resolve().relative_to(ROOT)),
            "estimates_sha256": hashlib.sha256(args.estimates.read_bytes()).hexdigest(),
            "motion_check": str(args.motion.resolve().relative_to(ROOT)),
            "motion_check_sha256": hashlib.sha256(args.motion.read_bytes()).hexdigest(),
            "factors": told["source"]["factors"],
        },
        "fitted_to": fitted_to,
        "metres_for_one_file_unit": scale,
        "settings": {
            "reaches_tried_m": list(REACHES) if args.reach is None else [args.reach],
            "full_m": args.full,
            "fade_m": args.fade,
            "keeps_its_shape": list(KEEP[args.keep]),
            "lead": args.lead,
            "measured_in": TITLES["lengths"],
            "key": PARTED,
            "epsilon_m2": moving.EPSILON,
            "step_m": moving.STEP,
            "one_frame_in": args.stride,
        },
        "skin": {"points": len(rest), "places": count, "triangles": len(faces)},
        "seeds": {
            "pairs_in_the_fifth": len(crossed["fifth"]),
            "of_them_not_the_firsts": motion.fresh(crossed["fifth"], crossed["first"]),
            "by_part": seeded_by,
            "places": int(seeds.sum()),
        },
        "folds": folds,
        "parted": {"places": int((share > 0).sum()), "places_wholly": int((share >= 1).sum()), "points": int((share[place] > 0).sum()), "keys_changed": len(keys)},
        "amount": amounts,
        "amount_of_the_fifth": theirs,
        "trials": trials,
        "rounds_to_settle": rounds,
        "missed_by": {name: wrap.missed(found[name], wanted[name], amounts[name]) for name in measures},
        "at_rest": at_rest,
        "held_m3": {"estimated": wanted, "fifth": held_fifth, "parted_at_the_fifths_values": held_unfitted, "after": found},
        "thigh_between_its_joints_m3": {"fifth": both(fifth_skin, "Thigh"), "after": both(final, "Thigh")},
        "along_m3": along,
        "steps": sharp,
        "moved": {
            "points": len(rest),
            "by_parting": {"points_moved_over_1cm": int((far_unfitted > third.MOVED).sum()), "farthest_m": float(far_unfitted.max())},
            "by_parting_and_fitting_again": {"points_moved_over_1cm": int((far > third.MOVED).sum()), "farthest_m": float(far.max())},
            "triangles": len(faces),
            "triangles_turned_over": third.turned_over(faces, fifth_skin, final),
        },
        "planted_within_m": planted,
        "points_stood_on": int(standing.sum()),
        "ground": ground,
        "clips": {name: {"frames_measured": len(by_frame[name]["frames"])} for name in base.CLIPS},
        "in_motion": in_motion,
        "by_frame": by_frame,
    }
    numbers = base.tidy(numbers)
    saved = args.out / "refit.json"
    if args.verify:
        wrong = base.differing(numbers, json.loads(saved.read_text(encoding="utf-8")))
        if wrong:
            fail("the numbers differ from the saved ones:\n  " + "\n  ".join(wrong[:20]))
        print(f"folds: the numbers agree with {saved.name}")
        if args.no_views and not args.film:
            return
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
        # The chart is drawn from the numbers as they are saved, so it cannot say anything else.
        (args.out / "folds.svg").write_text(chart.figure(numbers, **drawing.IN_MOTION), encoding="utf-8")

    made = args.build
    made.mkdir(parents=True, exist_ok=True)
    scratch = made / "views"
    if not args.no_views:
        scratch.mkdir(parents=True, exist_ok=True)
        # Cuts straight across the body through each crossing: the first refit's skin, the fifth's and this one.
        three = (("First refit · lengths only", lengths_skin), ("Fifth refit", fifth_skin), ("This one · folds parted", final))
        for label, how in CUTS.items():
            mine = [pair for pair in fresh_pairs if {part_of[owner[pair[0]]], part_of[owner[pair[1]]]} == set(how["between"])]
            if not mine:
                fail(f"the fifth refit's skin has no crossing between the {how['between'][0]} and the {how['between'][1]} to cut through")
            where = float(np.median(fifth_skin[faces[np.unique(mine)]][:, :, 1])) * scale
            # What is shown is wide enough for the same triangles in the first refit's skin, which is wider.
            corners_of = np.vstack([points[faces[np.unique(mine)]].reshape(-1, 3) for _, points in three[:2]]) * scale
            left, right = float(corners_of[:, 0].min()) - MARGIN, float(corners_of[:, 0].max()) + MARGIN
            low, high = float(corners_of[:, 2].min()) - MARGIN, float(corners_of[:, 2].max()) + MARGIN
            more = max(TALL * (right - left) - (high - low), 0.0) / 2
            window = (left, right, low - more, high + more)
            colour_of = {part: key for key, _, parts in how["drawn"] for part in parts}
            panels = []
            for title, points in three:
                lengths, of = fold.cut(points * scale, faces, where, axis=1)
                panels.append((title, [(float(a[0]), float(a[2]), float(b[0]), float(b[2]), colour_of.get(part_of[owner[at]], "")) for (a, b), at in zip(lengths, of, strict=True)]))
            picture = drawing.sections(
                f"A cut straight across the body through the {label}, {abs(where):.2f} m {'ahead of' if where < 0 else 'behind'} the rig's origin",
                "Seen from the front, so the animal's left is on the right. Each line is the skin where the cut meets it.",
                panels,
                window,
                [(key, title) for key, title, _ in how["drawn"]],
            )
            ((scratch if args.verify else args.out) / f"cut-{label}.svg").write_text(picture, encoding="utf-8")

    # A studio of this study's own. Everything but the two animals drawn is put away.
    marks_group = bpy.data.collections.new("Marks · folds")
    scene.collection.children.link(marks_group)
    for group in scene.collection.children:
        group.hide_render = group not in (*(groups[key] for key in KEYS), marks_group)
    base.CREDIT = CREDIT
    studio_group = bpy.data.collections.new("Studio · folds")
    scene.collection.children.link(studio_group)
    reach = rest[:, 1] * scale
    wide = float(reach.max() - reach.min()) / 0.92
    middle_y = float(reach.max() + reach.min()) / 2
    studio = base.Studio(scene, wide, (0.0, middle_y, 0.18 * wide), studio_group)
    studio.credit.data.body = CREDIT
    hip = base.head_of(rig, f"{second.THIGH}.L") * scale
    shoulder = base.head_of(rig, "DEF-upperarm.L") * scale
    quarter = {"round_": math.radians(-38), "tilt": base.TILT}
    behind = {"zoom": 11.5 / wide, "focus": (0.0, float(hip[1]) + 0.3, float(hip[2]) - 0.8), "round_": math.radians(118), "tilt": math.radians(24)}
    hips = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]) + 0.5, float(hip[2]) - 0.3)}
    under = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]), float(hip[2]) - 0.5), "round_": math.radians(-90), "tilt": math.radians(-20)}
    chest = {"zoom": 4.6 / wide, "focus": (0.0, float(shoulder[1]) - 0.3, float(shoulder[2]) + 0.1), "round_": math.radians(-50), "tilt": base.TILT / 2}
    high = wide * base.HEIGHT / base.WIDTH
    sheet = bpy.data.meshes.new("Plate · folds")
    sheet.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet.materials.append(bpy.data.materials.new("Plate · folds"))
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
    marks = {}

    def show(key, ghost=False, floor=True, near=False):
        """One animal alone: painted, or as a ghost with the triangles that cross marked."""
        plate.hide_render = not near
        foot.hide_render = not (near and key == KEYS[-1])
        plate.scale = ((0.04 + 0.0118 * len(TITLES[key])) * wide, 0.066 * wide, 1.0)
        for other in KEYS:
            groups[other].hide_render = other != key
        for other, thing in marks.items():
            thing.hide_render = not (ghost and other == key)
        for thing in floors:
            thing.hide_render = not floor
        scene.display.shading.color_type = "OBJECT" if ghost else "TEXTURE"
        for thing in painted[key]:
            thing.color = base.GHOST if ghost else (1.0, 1.0, 1.0, 1.0)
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
        hardest = max(base.CLIPS, key=lambda name: in_motion[name]["seat"]["crossing"]["pairs"]["most"])
        views = [
            ("side", None, 0, {}, False, "At rest · from the left"),
            ("hips", None, 0, hips, False, "At rest · the hips and the root of the tail"),
            ("behind", None, 0, behind, False, "At rest · the hips from behind and above"),
            ("chest", None, 0, chest, False, "At rest · the neck, the chest and the arms"),
            ("crossing-rest", None, 0, {}, True, "At rest · triangles that pass through others, marked"),
            ("crossing-chest", None, 0, chest, True, "At rest · the chest and the arms · triangles that pass through others, marked"),
            ("crossing-hips", None, 0, hips, True, "At rest · the hips · triangles that pass through others, marked"),
            ("crossing-under", None, 0, under, True, "At rest · the hips from the front and below · triangles that pass through others, marked"),
        ]
        views += [(name.split("_")[1].lower(), name, frame, {}, False, f"{name.split('_')[1]} · frame {frame}") for name, frame in moving.STILLS.items()]
        views += [
            ("run-behind", "03_Run", moving.STILLS["03_Run"], behind, False, f"Run · frame {moving.STILLS['03_Run']} · the hips from behind and above"),
            ("crossing-most", hardest, worst[hardest], {}, True, f"{hardest.split('_')[1]} · frame {worst[hardest]}, where the fifth refit crosses itself most"),
        ]
        for label, name, frame, angle, ghost, caption in views:
            pose(name, frame)
            if ghost:
                marked()
            studio.caption.data.body = caption
            rows = []
            for key in KEYS:
                show(key, ghost, floor=angle.get("tilt", 0.0) >= 0, near="zoom" in angle)
                studio.look(stands[key], **angle)
                rows.append(scratch / f"{label}-{key}.png")
                studio.draw(rows[-1])
            base.stacked(rows, (scratch if args.verify else args.out) / f"{label}.webp")
        print(f"folds: {len(views)} pictures and {len(CUTS)} cuts")

    if args.film:
        lengths_of = {name: float(clips["folds"][name].frame_range[1]) for name in base.CLIPS}
        moving.film(args, studio, show, pose, marked, stands, lengths_of, quarter, behind, made, drawn=KEYS, called=MOVIE)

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
    studio.caption.hide_render = studio.credit.hide_render = False
    pose(None, 0)
    studio.caption.data.body = "At rest · from the left"
    studio.look(stands["folds"])
    notes = bpy.data.texts.new("Read me · folds")
    notes.write(
        "\n".join(
            [
                "Seven copies of the licensed adult, all in metres. The first six",
                "are the fifth refit's and are unchanged: see 'Read me · seat'.",
                f"'{TITLES['folds']}' is a copy of the sixth with all",
                f"{len(keys)} of that study's shape keys kept, and one more.",
                "",
                "The second refit's narrowing took the inner face of the left",
                "thigh through the belly and the skin of each upper arm through",
                "the chest. Near those places each point of this skin takes the",
                "mean of the moves of all the skin that lay within reach of it in",
                "the first refit's skin, in place of its own move. Sheets of skin",
                "that lay side by side stay side by side. The reach is "
                + " and ".join(f"{one['reach_m']:.2f} m" for one in folds if one["between_two_parts"])
                + ",",
                "at each fold the shortest that parts it.",
                "",
                f"The key '{PARTED}' holds what that does",
                "to the narrowing. Set it to nothing to see the narrowing as the",
                "second refit left it. Each of the other keys has what parting",
                "does to its own move put into it, and all are fitted again to",
                "the fifth refit's estimates. The volumes are estimates with a",
                "wide range.",
                "",
                "The skin is parted for the rig at rest. In the attack a thigh",
                "still passes into the belly: the pose does that, not the shape.",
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
    path = (made / "adult-folds.blend").resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    reopened(path, control.name, skin.name, {key.name: key.value for key in list(blocks)[1:]}, {**{key.name: key.value for key in keys}, PARTED: 1.0}, numbers)
    print(f"folds: study saved as {made / 'adult-folds.blend'} and reopened")


def reopened(path, control, parted_skin, fifth_values, values, numbers):
    """Open the saved study again and check that it holds what was built."""
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    first, skin = bpy.data.objects.get(control), bpy.data.objects.get(parted_skin)
    if first is None or skin is None:
        fail("the saved study has lost an animal")
    if TITLES["folds"] not in [group.name for group in skin.users_collection]:
        fail(f"the saved skin is not in the collection '{TITLES['folds']}'")
    for thing, wanted, whose in ((first, fifth_values, "fifth refit's"), (skin, values, "new")):
        found = thing.data.shape_keys.key_blocks if thing.data.shape_keys else {}
        if len(found) != len(wanted) + 1:
            fail(f"the saved study has {len(found)} keys on the {whose} skin, not {len(wanted) + 1}")
        for name, value in wanted.items():
            key = found.get(name)
            if key is None or abs(key.value - value) > 1e-6:
                fail(f"the saved study has lost the {whose} key '{name}' or its value")
    for one in (first.parent, skin.parent):
        base.at_rest(one)
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()
    faces = second.triangles(skin.data)
    place, count, corners, index = moving.joined(third.keyed(skin.data.shape_keys.key_blocks[0]), faces)
    for thing, label in ((first, "fifth"), (skin, "after")):
        points = base.drawn(thing)
        holds, pairs = wrap.enclosed(points, faces), len(moving.crossing(points, place, count, corners, index))
        told = numbers["at_rest"][label]
        if abs(holds / told["volume_m3"] - 1) > base.VERIFY or pairs != told["crossing"]["pairs"]:
            fail(f"the saved skin holds {holds:.4f} m3 and crosses itself in {pairs} pairs for '{label}', not {told['volume_m3']:.4f} and {told['crossing']['pairs']}")
    missing = [f"{name} · body" for name in base.CLIPS if f"{name} · body" not in bpy.data.actions]
    if missing:
        fail(f"the saved study has lost the clips {missing}")
    names = [thing.name for thing in bpy.data.collections[BONES["folds"]].objects]
    if not any(name.startswith("Head 1") for name in names) or not any(name.startswith(HIPS) for name in names):
        fail("the saved study has lost the bone hulls or the envelope round the hips")
    note = bpy.data.texts.get("Read me · folds")
    if note is None or TITLES["folds"] not in note.as_string():
        fail("the saved study has lost its note")


if __name__ == "__main__":
    main()
