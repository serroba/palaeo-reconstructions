"""Share the refitted adult's skin weights across the folds its clips make.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_weights.py

`rex_folds.py` parted the refitted adult's skin where narrowing it had
passed it through itself, for the rig at rest. In motion a thigh still
goes into the belly. A rig moves each point of a skin by the bones that
hold it, each counted by the point's weight for it. The inner face of a
thigh and the body wall beside it are two sheets of one skin a hand
apart, and different bones hold them. When the thigh swings, its bone
takes one sheet and leaves the other.

This opens the study `rex_folds.py` built and adds one more animal: a
copy of its last one with every shape key kept as it is. Its weights are
then shared across those folds. Each point near a fold takes the mean of
the weights of all the skin within reach of it at rest, whichever sheet
that skin is of. Two sheets that lie side by side then take nearly the
same weights, are moved by nearly the same mixture of the bones, and stay
side by side, in every pose and not only in those of the clips. No shape
is changed: with every bone at rest the skin is the sixth refit's, point
for point.

The folds are found, not chosen. Every frame of the four clips is played
and Blender's tree of the skin's triangles gives every pair that cross,
as `rex_motion.py` asks it. Of the pairs with one triangle on a limb and
the other on the body, those whose two triangles lie within NEAR of each
other at rest are two sheets side by side: a fold. Their corners are the
seeds. The others are parts of the body that lie apart at rest and that
a pose brings together, a knee drawn up into the flank. Sharing weights
across those would tie the knee to the flank in every pose, so they are
counted and left alone.

A point within FULL of a seed takes the whole mean, one beyond FADE keeps
its own weights, and between them a point takes part of each. Seeds
within twice FADE of each other are one fold. A longer reach drags the
skin farther from where its own bones would take it, so each fold takes
the shortest reach, of REACHES, that leaves none of its pairs over all
the frames, or else the shortest from which the next longer one leaves
less than a tenth fewer. A point keeps its MOST largest weights, as the
artist's skin does and as one set of weights in a glTF file holds.

The run fails if the skin moves at rest, if a point the animal stands on
has its weights changed, if a foot that the sixth refit has on the ground
leaves it in any frame, if Blender does not draw the skin where the
weights and the bones put it by arithmetic, or if the sixth refit's skin
does not measure here as that refit saved it.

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
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_fold_maths as fold
import refit_motion_chart as chart
import refit_motion_maths as motion
import refit_weight_chart as drawing
import refit_weight_maths as weigh
import refit_wrap_maths as wrap
import rex_body as second
import rex_folds as sixth
import rex_motion as moving
import rex_parts as fourth
import rex_refit as base
import rex_wrap as third

VERSION = "refit-v7"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
STUDY = sixth.BUILD / "adult-folds.blend"
SIXTH = sixth.REVIEW / "refit.json"
# The animals drawn one above another, and those measured in every frame. The artist's comes first.
KEYS = ("folds", "shared")
MEASURED = ("original", *KEYS)
TITLES = {
    "original": sixth.TITLES["original"],
    "folds": sixth.TITLES["folds"],
    "shared": "Weights shared across the folds",
}
BONES = {"folds": sixth.BONES["folds"], "shared": "Bones · published hulls · shared"}
CREDIT = (
    "Model by AnimalAnimator.com, CC BY 4.0, lengths, widths, skin and weights changed here ·"
    " bone hulls adapted from Dempsey (2025), CC BY 4.0 · not reviewed by a specialist"
)
PREFIX = third.PREFIX
# The parts of the body, as the motion check names them, that are limbs and that are the body they hang from.
LIMBS = moving.PAIRED
BODY = ("head", "neck", "trunk", "tail")
# Metres, all measured in the skin at rest. A pair of crossing triangles that lie within NEAR of each
# other at rest is two sheets side by side, a fold, and its corners are seeds. A point takes the mean
# of the weights of the skin within its fold's reach of it: all of that mean within FULL of a seed
# and none of it beyond FADE. Seeds within twice FADE of each other are one fold.
NEAR = 0.15
REACHES = (0.15, 0.20, 0.25, 0.30, 0.40)
FULL = 0.10
FADE = 0.30
# A longer reach is taken only if it leaves at least this share fewer of a fold's pairs than the one before it.
GAIN = 0.1
# How many bones may hold a point: the artist's skin has four at most, and one set of weights in a glTF file holds four.
MOST = 4
# What the skin of a limb does at a fold. The first is what is built.
LIMB_SKIN = {
    "shared": "both sheets take the mean of both",
    "kept": "a limb's skin keeps its weights and the body's skin takes the mean of both",
    "leads": "a limb's skin keeps its weights and the body's skin takes the mean of the limb's alone",
}
LIMB_SKIN_KEYS = tuple(LIMB_SKIN)
# Metres. Blender's drawing of the skin and the arithmetic's may differ by this.
SAME = third.SAME
# A count of crossing pairs changes with rounding. At rest the skin's may differ by this many from what it was before its weights were changed.
PAIRS = 4
# Other settings, each played through every frame to say what the settings above were chosen over.
# A trial names only what it changes. No limit on the bones a point may have is written as nothing.
# Where `bones` is set, how far the hulls stand out of the skin is measured in every frame too.
TRIALS = {
    "as fitted": {"bones": True},
    "every fold at 0.15 m": {"reach": 0.15, "bones": True},
    "every fold at 0.20 m": {"reach": 0.20},
    "every fold at 0.25 m": {"reach": 0.25},
    "every fold at 0.30 m": {"reach": 0.30},
    "every fold at 0.40 m": {"reach": 0.40, "bones": True},
    "a limb's skin keeps its weights, the body's takes the mean of both": {"limb": "kept", "bones": True},
    "a limb's skin keeps its weights, the body's takes the limb's": {"limb": "leads", "bones": True},
    "all of the mean within 0.05 m": {"full": 0.05},
    "none of the mean beyond 0.20 m": {"fade": 0.20, "bones": True},
    "none of the mean beyond 0.60 m": {"fade": 0.60},
    "sheets within 0.40 m of each other at rest": {"near": 0.40},
    "every limb through the body, however far apart at rest": {"near": math.inf},
    "as many bones a point as the mean gives": {"most": 0},
}
MOVIE = "tyrannosaurus-weights.mp4"


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the study rex_folds.py built")
    parser.add_argument("--numbers", type=Path, default=SIXTH, help="the sixth refit's numbers")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and pictures")
    parser.add_argument("--build", type=Path, default=BUILD, help="the study and film")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="draw one frame of the film in this many")
    parser.add_argument("--no-frames", action="store_true", help="set the film up, draw nothing")
    parser.add_argument("--stride", type=int, default=1, help="measure one frame in this many")
    parser.add_argument("--reach", type=float, help="one reach in metres for every fold, in place of the one of REACHES that leaves fewest of its pairs")
    parser.add_argument("--near", type=float, default=NEAR, help="metres apart at rest within which two crossing triangles are a fold")
    parser.add_argument("--full", type=float, default=FULL, help="metres from a seed within which a point takes all of the mean")
    parser.add_argument("--fade", type=float, default=FADE, help="metres from a seed beyond which a point keeps its own weights")
    parser.add_argument("--most", type=int, default=MOST, help="how many bones may hold a point; nothing for no limit")
    parser.add_argument("--limb-skin", choices=LIMB_SKIN_KEYS, default=LIMB_SKIN_KEYS[0], help="what a limb's skin does at a fold: " + "; ".join(f"{key}: {said}" for key, said in LIMB_SKIN.items()))
    parser.add_argument("--no-trials", action="store_true", help="leave out the other settings tried")
    parser.add_argument("--self-test", action="store_true", help="check the arithmetic against Blender's own and stop")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def fail(message):
    raise SystemExit(f"weights: {message}")


def turns_of(rig, bones):
    """For each bone, the three rows of the matrix that takes a point from where it lies at rest to where the bone has it now, in the rig's space."""
    return np.array([np.array(rig.pose.bones[name].matrix @ rig.data.bones[name].matrix_local.inverted())[:3] for name in bones])


def written(skin, bones, before, after):
    """Put new weights on a skin: every point whose row differs has its bones' groups set to the new row. Returns how many points."""
    column = [skin.vertex_groups[name] for name in bones]
    changed = np.flatnonzero((after != before).any(axis=1))
    for point in changed:
        for bone in np.flatnonzero((after[point] > 0) | (before[point] > 0)):
            if after[point, bone] > 0:
                column[bone].add([int(point)], float(after[point, bone]), "REPLACE")
            else:
                column[bone].remove([int(point)])
    skin.data.update()
    return len(changed)


def as_held(skin, bones):
    """Each point's weight for every bone in `bones` as the file holds it, not made to add up to one."""
    column = {name: at for at, name in enumerate(bones)}
    group = [column.get(held.name, -1) for held in skin.vertex_groups]
    out = np.zeros((len(skin.data.vertices), len(bones)))
    for vertex in skin.data.vertices:
        for held in vertex.groups:
            if group[held.group] >= 0:
                out[vertex.index, group[held.group]] = held.weight
    return out


def given_back(skin, bones, theirs, points):
    """Give these points of a skin the weights another skin's file holds for them, to the last digit."""
    column = [skin.vertex_groups[name] for name in bones]
    for point in points:
        for bone, group in enumerate(column):
            if theirs[point, bone] > 0:
                group.add([int(point)], float(theirs[point, bone]), "REPLACE")
            elif any(held.group == group.index for held in skin.data.vertices[point].groups):
                group.remove([int(point)])
    skin.data.update()


# --- a check that needs no study --------------------------------------------


def entered(tree, point, way):
    """How many times more a ray from a point leaves a skin than enters it, as the second refit's test counts it."""
    start, crossings, deep = Vector(point), 0, 0
    while crossings < 200:
        hit = tree.ray_cast(start, way)
        if hit[0] is None:
            break
        crossings += 1
        deep += 1 if hit[1].dot(way) > 0 else -1
        start = hit[0] + way * 1e-5
    return deep


def covered(points, polygons, faces, hulls):
    """By region, how far the published hulls stand outside a skin: by the second refit's test, and with its farthest corner checked.

    The second refit's test sends rays from each corner of a hull. A ray starts again a hundredth of a millimetre
    past each sheet it meets, and for a skin that stands far from the origin that is too little to clear the sheet:
    the ray meets the same triangle again, miscounts, and calls a corner that lies deep inside the animal outside it.
    `farthest_surely_outside_m` is the farthest corner that the winding number of the skin about it puts outside too, and `mistaken` how many
    corners the rays called farther out than that one which lie inside. Only the corners the rays call outside are
    asked: a corner they wrongly call inside is not found.
    """
    tree = BVHTree.FromPolygons([tuple(point) for point in points], polygons)
    report, sure = {}, {}
    for thing, corners in hulls:
        turn = np.array(thing.matrix_world)
        now = corners @ turn[:3, :3].T + turn[:3, 3]
        out = base.proud(tree, now)
        name = thing.name.split(".")[0]
        report[name] = {"outside_share": float((out > 0).mean()), "farthest_outside_m": float(out.max())}
        far, mistaken = 0.0, 0
        for at in np.argsort(-out):
            if out[at] <= 0:
                break
            if weigh.wound(points, faces, now[at : at + 1])[0] < 0.5:
                far = float(out[at])
                break
            mistaken += 1
        held = sure.setdefault(name.split()[0], {"farthest_surely_outside_m": 0.0, "mistaken": 0})
        held["farthest_surely_outside_m"], held["mistaken"] = max(held["farthest_surely_outside_m"], far), held["mistaken"] + mistaken
    found = base.summary(report)
    for region, held in sure.items():
        found[region].update(held)
    return found


def self_test():
    """Swing a made-up limb into a made-up body, share their weights, and check this tool's arithmetic against Blender's own."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    group = scene.collection

    def ball(radius, at, **how):
        found = bmesh.new()
        bmesh.ops.create_uvsphere(found, radius=radius, **how)
        bmesh.ops.triangulate(found, faces=found.faces)
        points = np.array([tuple(vertex.co) for vertex in found.verts]) + at
        faces = np.array([[vertex.index for vertex in face.verts] for face in found.faces], dtype=np.int64)
        found.free()
        return points, faces

    def solid(points, faces, name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([tuple(point) for point in points], [], [tuple(int(corner) for corner in face) for face in faces])
        mesh.update()
        thing = bpy.data.objects.new(name, mesh)
        group.objects.link(thing)
        return thing

    def both(one, other):
        """What two solids both hold, by Blender's own Boolean modifier."""
        cut_by = one.modifiers.new("Both", "BOOLEAN")
        cut_by.operation, cut_by.object, cut_by.solver = "INTERSECT", other, "EXACT"
        bpy.context.view_layer.update()
        result = bmesh.new()
        result.from_object(one, bpy.context.evaluated_depsgraph_get())
        holds = abs(result.calc_volume()) if result.faces else 0.0
        result.free()
        return holds

    # A body and a limb beside it, a tenth of a metre apart: one skin of two sheets, each held by its own bone.
    trunk, trunk_faces = ball(1.0, (0.0, 0.0, 0.0), u_segments=48, v_segments=24)
    limb, limb_faces = ball(0.5, (1.6, 0.0, 0.0), u_segments=32, v_segments=16)
    many = len(trunk)
    faces = np.vstack([trunk_faces, limb_faces + many])
    skin = solid(np.vstack([trunk, limb]), faces, "Skin")
    bones = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", bones)
    group.objects.link(rig)
    hinge = (1.6, 0.0, 1.0)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, head, tail in (("Body", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)), ("Limb", hinge, (1.6, 0.0, -0.5))):
        bone = bones.edit_bones.new(name)
        bone.head, bone.tail = head, tail
    bpy.ops.object.mode_set(mode="OBJECT")
    held_by = ["Body", "Limb"]
    skin.parent = rig
    skin.modifiers.new("Armature", "ARMATURE").object = rig
    skin.vertex_groups.new(name="Body").add(list(range(many)), 1.0, "REPLACE")
    skin.vertex_groups.new(name="Limb").add(list(range(many, len(skin.data.vertices))), 1.0, "REPLACE")
    rest, own = base.stored(skin), base.weights(skin, held_by)
    place, count, corners, index = moving.joined(rest, faces)
    welded = place[faces]
    names, owner = motion.owners(own, faces, ["trunk", "thigh L"])

    def swung(angle):
        """The skin as Blender draws it with the limb swung towards the body about its hinge, and where the bones are."""
        about = Matrix.Translation(hinge) @ Matrix.Rotation(angle, 4, "Y") @ Matrix.Translation(hinge).inverted()
        rig.pose.bones["Limb"].matrix = about @ bones.bones["Limb"].matrix_local
        bpy.context.view_layer.update()
        return base.drawn(skin), turns_of(rig, held_by)

    def crossing(points):
        pairs = moving.crossing(points, place, count, corners, index)
        return pairs[weigh.against(pairs, owner, names, ("thigh",), ("trunk",))]

    def held(points, name):
        return both(solid(points[:many], trunk_faces, f"Body · {name}"), solid(points[many:], limb_faces, f"Limb · {name}"))

    far, steps = math.radians(20.0), 8
    still, _ = swung(0.0)
    moved, turns = swung(far)
    crossed = {"rest": crossing(still), "swung": crossing(moved)}
    shared_before = held(moved, "swung")
    if np.abs(still - rest).max() > 1e-6 or len(crossed["rest"]) or not len(crossed["swung"]) or shared_before < 0.01:
        fail(f"self-test: a limb swung into a body crosses it in {len(crossed['swung'])} pairs and shares {shared_before:.4f} m3 with it")
    # Blender draws the skin where the weights and the bones put it by arithmetic.
    apart = float(np.abs(weigh.blended(rest, own, turns) - moved).max())
    if apart > 1e-6:
        fail(f"self-test: Blender draws a swung limb {apart:.2e} m from where the arithmetic puts it")

    # How many times the skin goes round a place, against rays that Blender sends from it: once in the body or the limb,
    # twice where the swung limb is inside the body, not at all outside.
    hold = BVHTree.FromPolygons([tuple(point) for point in moved], [tuple(int(corner) for corner in face) for face in faces])
    # Half of the places are about where the swung limb enters the body, for few of the rest would be held twice.
    dice = np.random.default_rng(3)
    into = moved[np.unique(faces[np.unique(crossed["swung"])])].mean(axis=0)
    spots = np.vstack([dice.uniform((-1.2, -1.2, -1.2), (2.3, 1.2, 1.2), (300, 3)), into + dice.uniform(-0.25, 0.25, (300, 3))])
    spots = spots[[hold.find_nearest(Vector(spot))[3] > 0.02 for spot in spots]]
    rounds = weigh.wound(moved, faces, spots)
    counted = np.array([[entered(hold, spot, Vector(way).normalized()) for way in base.WAYS] for spot in spots])
    agreed = (counted == counted[:, :1]).all(axis=1)
    whole = np.rint(rounds).astype(int)
    if agreed.mean() < 0.95 or np.abs(rounds - whole).max() > 1e-6 or (whole[agreed] != counted[agreed, 0]).any() or {0, 1, 2} - set(whole.tolist()):
        fail(
            f"self-test: the skin goes round {len(spots)} places {sorted(set(whole.tolist()))} times by its winding number, up to {np.abs(rounds - whole).max():.1e} from a whole number,"
            f" and rays from them agree with each other at {agreed.mean():.0%} and with it at {(whole[agreed] == counted[agreed, 0]).mean():.0%} of those"
        )
    twice_held = int((whole == 2).sum())

    # How far apart two crossing triangles lie at rest, against Blender's own vectors. The two solids are a tenth of a metre apart, so no pair is nearer.
    here, at = sixth.at_places(rest, place, count), sixth.at_places(own, place, count)
    gaps = weigh.gap(here, welded, crossed["swung"])
    theirs = [min((Vector(here[a]) - Vector(here[b])).length for a in welded[one] for b in welded[other]) for one, other in crossed["swung"]]
    if np.abs(gaps - np.array(theirs)).max() > 1e-6 or gaps.min() < 0.1 - 1e-6:
        fail(f"self-test: the triangles that cross lie {gaps.min():.3f} to {gaps.max():.3f} m apart at rest, and Blender's vectors say otherwise or the solids are nearer than they were made")
    area = fold.area_of(here, welded)
    seeds = fold.seeded(crossed["swung"], crossed["rest"], welded, count)
    reach, full, fade = 0.5, 0.2, 0.6
    mean, share = weigh.shared(here, at, area, seeds, reach, full, fade)
    new = own.copy()
    new[share[place] > 0] = weigh.limited(mean, MOST)[place][share[place] > 0]
    points = written(skin, held_by, own, new)
    if not points or np.abs(base.weights(skin, held_by) - new).max() > 1e-6:
        fail("self-test: the weights Blender holds are not the weights that were put on the skin")
    if np.abs(new.sum(axis=1) - 1).max() > 1e-9 or np.abs(new[share[place] == 0] - own[share[place] == 0]).max() > 0:
        fail("self-test: shared weights do not add up to one, or weights far from the fold were changed")

    # At rest nothing has moved. Swung, the sheets stay side by side all the way, and Blender still draws what the arithmetic gives.
    still, _ = swung(0.0)
    if np.abs(still - rest).max() > 1e-6:
        fail("self-test: sharing weights moved the skin with every bone at rest")
    most_left, worst = 0, 0.0
    for step in range(1, steps + 1):
        moved, turns = swung(far * step / steps)
        most_left = max(most_left, len(crossing(moved)))
        worst = max(worst, float(np.abs(weigh.blended(rest, new, turns) - moved).max()))
    shared_after = held(moved, "shared")
    twice = motion.layered(moved, faces, moving.STEP)["again"]
    if most_left or shared_after > 1e-9 or twice > 0:
        fail(f"self-test: with its weights shared the limb still crosses the body in up to {most_left} pairs and shares {shared_after:.2e} m3 with it")
    if worst > 1e-6:
        fail(f"self-test: Blender draws the shared skin {worst:.2e} m from where the arithmetic puts it")
    # The price: skin whose weights are mixed goes less far than its own bone would take it.
    own_way = weigh.blended(rest, own, turns)
    of_limb = np.arange(len(rest)) >= many
    lag = np.linalg.norm(moved - own_way, axis=1)
    gives = lag[~of_limb].max()
    if not 0 < lag[of_limb].max() < 2 * math.sin(far / 2) * 1.5 or not 0 < gives < 2 * math.sin(far / 2) * 1.5:
        fail("self-test: at the fold a sheet does not go part of the way its bone or the other's would take it")
    swung(0.0)

    # Keeping a point's largest weights is what Blender's own Limit Total and Normalize All do.
    loose, loose_faces = ball(1.0, (5.0, 0.0, 0.0), u_segments=16, v_segments=8)
    other = solid(loose, loose_faces, "Loose")
    kinds = [f"Bone {at}" for at in range(7)]
    given = np.random.default_rng(7).random((len(loose), len(kinds))) ** 3
    given[given < 0.05] = 0.0
    for at, name in enumerate(kinds):
        made = other.vertex_groups.new(name=name)
        for point in np.flatnonzero(given[:, at] > 0):
            made.add([int(point)], float(given[point, at]), "REPLACE")
    given = base.weights(other, kinds)
    for thing in scene.objects:
        thing.select_set(thing is other)
    bpy.context.view_layer.objects.active = other
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=MOST)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    theirs, mine = base.weights(other, kinds), weigh.limited(given, MOST)
    if int((given > 0).sum(axis=1).max()) <= MOST or int((theirs > 0).sum(axis=1).max()) != MOST or np.abs(theirs - mine).max() > 1e-6:
        fail(
            f"self-test: the {MOST} largest weights of a point are {np.abs(theirs - mine).max():.2e} from Blender's own Limit Total and Normalize All"
            f" · a point had up to {int((given > 0).sum(axis=1).max())} bones and Blender leaves {int((theirs > 0).sum(axis=1).max())}"
        )
    print(
        f"weights: self-test passed · a limb swung {math.degrees(far):.0f} degrees into a body crossed it in {len(crossed['swung'])} pairs and shared {shared_before:.4f} m3 with it by Blender's Boolean · "
        f"with the weights of {points} points shared, no pair and nothing shared at any of {steps} steps of the swing, and nothing moved at rest · "
        f"the body gives way by up to {gives:.3f} m and the limb comes up to {lag[of_limb].max():.3f} m short · Blender draws the skin within {max(apart, worst):.1e} m of the arithmetic · "
        f"the {MOST} largest weights of {len(loose)} points are Blender's own Limit Total and Normalize All · "
        f"the winding number of the skin about {len(spots)} places is what rays from them count, {twice_held} of them held twice"
    )


# --- the study --------------------------------------------------------------


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    if not args.study.exists():
        fail(f"{args.study} is missing: build the sixth refit first (just rex-folds)")
    if args.stride < 1 or args.every < 1:
        fail("a stride and a step must be at least one frame")
    if args.most < 0:
        fail("a point cannot have fewer than no bones")
    told = json.loads(args.numbers.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene

    # The animals the sixth refit's study has: the artist's and the sixth's.
    groups, rigs, skins = {}, {}, {}
    for key in ("original", "folds"):
        groups[key] = bpy.data.collections.get(TITLES[key])
        if groups[key] is None:
            fail(f"{args.study.name} has no '{TITLES[key]}' animal: build it with just rex-folds")
        rigs[key] = next(thing for thing in groups[key].objects if thing.type == "ARMATURE")
        dressed = [thing for thing in rigs[key].children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
        skins[key] = max(dressed, key=lambda thing: len(thing.data.vertices))
    hull_groups = {"folds": bpy.data.collections.get(BONES["folds"])}
    if hull_groups["folds"] is None or not hull_groups["folds"].objects:
        fail(f"{args.study.name} has no hulls for '{TITLES['folds']}': build it with just rex-folds")
    rig, control = rigs["folds"], skins["folds"]
    scale = float(rig.matrix_world.to_scale()[0])
    if abs(scale / told["metres_for_one_file_unit"] - 1) > base.VERIFY:
        fail(f"the study is at {scale:.4f} metres a unit, the sixth refit's numbers at {told['metres_for_one_file_unit']}")
    blocks = control.data.shape_keys.key_blocks if control.data.shape_keys else []
    if len(blocks) != 15:
        fail(f"the sixth refit's skin has {max(len(blocks) - 1, 0)} shape keys, not 14")
    for key in list(blocks)[1:]:
        saved = 1.0 if key.name == sixth.PARTED else told["amount"].get(key.name.removeprefix(PREFIX).split()[0])
        if saved is None or abs(key.value - saved) > base.VERIFY * max(saved, 1e-3):
            fail(f"the sixth refit's key '{key.name}' is at {key.value:.5f}, not at its saved value")
    faces = second.triangles(control.data)
    polygons = [tuple(face.vertices) for face in control.data.polygons]
    # The groups a shape key was made with are on the skin too. They are no bones' and hold nothing.
    held_by = [group.name for group in control.vertex_groups if group.name in rig.data.bones]
    shares = base.weights(control, held_by)
    if not np.array_equal(second.triangles(skins["original"].data), faces):
        fail("the artist's skin is not the same triangles as the sixth refit's")
    if np.abs(base.weights(skins["original"], held_by) - shares).max() > 1e-6:
        fail("the sixth refit's skin is not held by its bones as the artist's is")
    for modifier in control.modifiers:
        if modifier.type == "ARMATURE" and (modifier.use_deform_preserve_volume or modifier.use_bone_envelopes):
            fail("the skin is not moved by its weights alone: its rig keeps volume or uses envelopes")
    if any(bone.bbone_segments > 1 for bone in rig.data.bones):
        fail("a bone of the rig bends along its length, so the skin is not moved by its weights alone")

    # One more animal: a copy of the sixth's with data of its own, two stands along.
    family = [rig, *rig.children]
    twins = base.copy_of(family, scene)
    groups["shared"] = bpy.data.collections.new(TITLES["shared"])
    hull_groups["shared"] = bpy.data.collections.new(BONES["shared"])
    for group in (groups["shared"], hull_groups["shared"]):
        scene.collection.children.link(group)
    for thing, twin in zip(family, twins, strict=True):
        scene.collection.objects.unlink(twin)
        (hull_groups if hull_groups["folds"] in thing.users_collection else groups)["shared"].objects.link(twin)
    rigs["shared"], skins["shared"] = twins[0], twins[family.index(control)]
    new_rig, skin = rigs["shared"], skins["shared"]
    was = rig.parent
    stand = bpy.data.objects.new("Stand · shared", None)
    groups["shared"].objects.link(stand)
    stand.location, stand.scale = (was.location[0] + 2 * base.APART, 0.0, 0.0), was.scale
    new_rig.parent = stand
    floors = [thing for thing in groups["folds"].objects if thing.name.startswith("Floor")]
    floors.append(bpy.data.objects.new("Floor · shared", floors[0].data))
    groups["shared"].objects.link(floors[-1])
    floors[-1].location, floors[-1].color = stand.location, second.GROUND
    stands = {key: rigs[key].parent.location.copy() for key in MEASURED}
    if skin.data.shape_keys is None or skin.data.shape_keys == control.data.shape_keys:
        fail("the copy's skin has not shape keys of its own")
    clips = {key: {name: bpy.data.actions.get(name if key == "original" else f"{name} · body") for name in base.CLIPS} for key in MEASURED}
    if any(None in mine.values() for mine in clips.values()):
        fail("the study has lost a clip")
    planted = base.PLANTED * scale
    # Skin the animal stands on in any clip must keep its weights, so its feet meet the ground as they did.
    standing = third.stood_on(scene, new_rig, skin, list(clips["shared"].values()), planted)
    if int(standing.sum()) != told["points_stood_on"]:
        fail(f"the animal stands on {int(standing.sum())} points, the sixth refit's on {told['points_stood_on']}")

    def rested():
        for one in rigs.values():
            base.at_rest(one)
        scene.frame_set(0)
        bpy.context.view_layer.update()

    rested()
    for key in KEYS:
        if np.abs(np.array(skins[key].matrix_world) - np.array(rigs[key].matrix_world)).max() > 1e-6:
            fail(f"the skin of '{TITLES[key]}' is not in its rig's own space")
        if abs(float(rigs[key].matrix_world.to_scale()[0]) / scale - 1) > 1e-9:
            fail(f"'{TITLES[key]}' is not at the sixth refit's scale")

    # The skin at rest, in metres: where the lengths below are measured.
    rest, shaped = fourth.mixed(skin.data.shape_keys.key_blocks)
    if np.abs(shaped - fourth.mixed(blocks)[1]).max() > 0:
        fail("the copy's skin is not the sixth refit's")
    place, count, corners, index = moving.joined(rest, faces)
    if len(index) != len(faces):
        fail(f"{len(faces) - len(index)} triangles of the skin have two corners in one place")
    welded = place[faces]
    names, owner = motion.owners(shares, faces, [motion.region_of(name, moving.REGIONS, moving.PAIRED) for name in held_by])
    if "other" in names:
        fail("a bone that holds skin has no part of the body named for it")
    turn = np.array(skin.matrix_world)
    still = base.drawn(skin)
    if np.abs(still - (shaped @ turn[:3, :3].T + turn[:3, 3])).max() > SAME:
        fail("at rest Blender does not draw the skin its shape keys add up to")
    # The copy as it is drawn before anything is changed: what its count of crossings at rest is compared with.
    pairs_as_copied = len(moving.crossing(still, place, count, corners, index))
    here = sixth.at_places(still, place, count)
    area = fold.area_of(here, welded)
    at = sixth.at_places(shares, place, count)
    if np.abs(shares - at[place]).max() > 1e-9:
        fail("points of the skin that lie in one place are not held by their bones alike")
    if int((shares > 0).sum(axis=1).max()) > MOST:
        fail(f"a point of the artist's skin is held by more than {MOST} bones")

    def frames_of(name):
        start, end = (round(value) for value in clips["shared"][name].frame_range)
        return list(range(start, max(end, start + 1), args.stride))

    def played(name, keys_=MEASURED):
        for key in keys_:
            base.play(rigs[key], clips[key][name])

    def through(points, near):
        """The pairs with one triangle on a limb and the other on the body, and which of them are two sheets that lie side by side at rest."""
        pairs = moving.crossing(points, place, count, corners, index)
        pairs = pairs[weigh.against(pairs, owner, names, LIMBS, BODY)]
        return pairs, weigh.gap(here, welded, pairs) < near

    def worked_out(weights):
        """The skin as the weights and the bones put it now by arithmetic, in the scene's space."""
        return weigh.blended(shaped, weights, turns_of(new_rig, held_by)) @ turn[:3, :3].T + turn[:3, 3]

    # Every frame of every clip, before anything is changed: where a limb goes through the body.
    found = {}
    for name in base.CLIPS:
        played(name, ("shared",))
        for frame in frames_of(name):
            scene.frame_set(frame)
            found[name, frame] = through(base.drawn(skin), math.inf)[0]
    every = np.vstack(list(found.values()))
    if not len(every):
        fail("no limb goes through the body in any frame of any clip")
    apart = weigh.gap(here, welded, every)

    def seeded_by(near):
        """The corners of every pair whose two triangles lie within `near` of each other at rest."""
        marked = np.zeros(count, dtype=bool)
        marked[np.unique(welded[np.unique(every[apart < near])])] = True
        return marked

    seeds = seeded_by(args.near)
    if not seeds.any():
        fail(f"no limb goes through skin of the body that lies within {args.near} m of it at rest")
    side_by_side = {key: pairs[weigh.gap(here, welded, pairs) < args.near] for key, pairs in found.items()}
    seed_at = np.flatnonzero(seeds)
    fold_of_seed = fold.grouped(here[seed_at], 2 * args.fade)
    fold_of = fold_of_seed[fold.nearest_of(here, here[seed_at])[1]]
    number_of = np.full(count, -1, dtype=np.int64)
    number_of[seed_at] = fold_of_seed
    folds = []
    for number in range(int(fold_of_seed.max()) + 1):
        mine = [pair for pairs in side_by_side.values() for pair in pairs if number_of[welded[pair[0], 0]] == number]
        folds.append({"named_for": next(iter(sixth.sided(mine, owner, names)), "nothing"), "seeds": int((fold_of_seed == number).sum()), "pairs": len(mine), "by_part": sixth.sided(mine, owner, names)})
    if sum(one["pairs"] for one in folds) != sum(len(pairs) for pairs in side_by_side.values()):
        fail("a crossing pair is of no fold")

    # The skin of a limb: the places a limb's bones hold more than any other part's. It has a bone inside it to go on covering.
    part = [motion.region_of(name, moving.REGIONS, moving.PAIRED).removesuffix(" L").removesuffix(" R") for name in held_by]
    by_part = np.stack([at[:, [bone for bone, of in enumerate(part) if of == one]].sum(axis=1) for one in sorted(set(part))], axis=1)
    of_a_limb = np.isin(np.array(sorted(set(part)))[by_part.argmax(axis=1)], LIMBS)
    # The skin about the seeds of each fold, whichever sheet it is of.
    about = fold.nearest(here, here[seeds]) < args.fade

    def weights_for(reach, near, full, fade, most, limb):
        """The skin's weights shared with these settings, how much of the mean each place takes, and the most bones a mean has.

        `reach` is one length for every fold, or a length for each.
        `limb` is one of LIMB_SKIN.
        """
        each = reach if np.isscalar(reach) else np.asarray(reach, dtype=np.float64)[fold_of]
        mean, share = weigh.shared(here, at, area, seeds if near == args.near else seeded_by(near), each, full, fade, None if limb == "shared" else of_a_limb, limb == "leads")
        new = shares.copy()
        taken = share[place] > 0
        new[taken] = weigh.limited(mean, most or mean.shape[1])[place][taken]
        return new, share, int((mean > 0).sum(axis=1).max())

    filed = as_held(control, held_by)
    now = {"weights": shares.copy()}

    def put(new):
        """Give the skin these weights. A point that had others and now has its own again has them as the file had them, to the last digit."""
        own_again = (now["weights"] != shares).any(axis=1) & ~(new != shares).any(axis=1)
        written(skin, held_by, now["weights"], new)
        given_back(skin, held_by, filed, np.flatnonzero(own_again))
        now["weights"] = new.copy()

    hull_things = {key: [(thing, base.stored(thing)) for thing in hull_groups[key].objects if not thing.name.startswith("Envelope")] for key in KEYS}

    def left(inside=None, far_too=False, bones_too=False):
        """Over the frames of each clip: pairs of sheets side by side at rest, pairs of parts apart at rest, and every pair.

        With `inside`, only the pairs with a corner in that skin are counted. With `far_too`, how far the skin goes from
        the sixth refit's too. With `bones_too`, how far each region's hulls stand out of the skin.
        """
        out = {}
        for name in base.CLIPS:
            played(name, KEYS)
            counts = {"side_by_side": [], "apart_at_rest": [], "pairs": [], "from_the_sixth_m": [], "bones": []}
            for frame in frames_of(name):
                scene.frame_set(frame)
                points = base.drawn(skin)
                if bones_too:
                    counts["bones"].append(covered(points, polygons, faces, hull_things["shared"]))
                everything = moving.crossing(points, place, count, corners, index)
                pairs = everything[weigh.against(everything, owner, names, LIMBS, BODY)]
                near = weigh.gap(here, welded, pairs) < args.near
                if inside is not None:
                    near &= inside[welded[pairs[:, 0]]].any(axis=1) | inside[welded[pairs[:, 1]]].any(axis=1)
                counts["side_by_side"].append(int(near.sum()))
                counts["apart_at_rest"].append(len(pairs) - int(near.sum()))
                counts["pairs"].append(len(everything))
                if far_too:
                    counts["from_the_sixth_m"].append(float(np.linalg.norm(points - np.array(stands["shared"]) - base.drawn(control) + np.array(stands["folds"]), axis=1).max()))
            out[name] = counts
        return out

    # Each fold takes the shortest reach that leaves none of its pairs over all the frames, or else the shortest
    # from which the next longer one leaves less than a tenth fewer. The folds are taken in turn, those after at the shortest.
    if args.reach is None:
        reaches = [REACHES[0]] * len(folds)
        for number, one in enumerate(folds):
            one["left"], taken = {}, REACHES[0]
            for reach in REACHES:
                reaches[number] = reach
                new, share, _ = weights_for(list(reaches), args.near, args.full, args.fade, args.most, args.limb_skin)
                put(new)
                counts = left(about & (fold_of == number))
                found_ = {"pairs": sum(sum(mine["side_by_side"]) for mine in counts.values()), "most_in_a_frame": max(max(mine["side_by_side"]) for mine in counts.values())}
                before_ = one["left"][f"{taken:.2f}"]["pairs"] if one["left"] else None
                one["left"][f"{reach:.2f}"] = found_
                if before_ is not None and found_["pairs"] > (1 - GAIN) * before_:
                    break
                taken = reach
                if not found_["pairs"]:
                    break
            reaches[number] = one["reach_m"] = taken
    else:
        reaches = [args.reach] * len(folds)
        for one in folds:
            one["reach_m"] = args.reach
    for one in folds:
        print(f"weights: a fold at {one['named_for']} · {one['seeds']} seeds from {one['pairs']} pairs over the frames · reach {one['reach_m']:.2f} m · left at each reach tried {one.get('left', {})}")

    # Other settings, each played through every frame. The study is left with the weights as fitted.
    trials = {}
    fitted = weights_for(reaches, args.near, args.full, args.fade, args.most, args.limb_skin)[0]
    for label, how in {} if args.no_trials else TRIALS.items():
        set_to = {"reach": reaches, "near": args.near, "full": args.full, "fade": args.fade, "most": args.most, "limb": args.limb_skin, **how}
        bones_too = set_to.pop("bones", False)
        new, share, bones_of_mean = weights_for(**set_to)
        put(new)
        counts = left(far_too=True, bones_too=bones_too)
        trials[label] = {
            "reach_m": set_to["reach"],
            "near_m": set_to["near"] if math.isfinite(set_to["near"]) else None,
            "full_m": set_to["full"],
            "fade_m": set_to["fade"],
            "most_bones_a_point": set_to["most"] or None,
            "seeds": int((seeds if set_to["near"] == args.near else seeded_by(set_to["near"])).sum()),
            "points": int((new != shares).any(axis=1).sum()),
            "bones_a_point": int((new > 0).sum(axis=1).max()),
            "side_by_side_mean": {name: float(np.mean(mine["side_by_side"])) for name, mine in counts.items()},
            "apart_at_rest_mean": {name: float(np.mean(mine["apart_at_rest"])) for name, mine in counts.items()},
            "pairs_mean": {name: float(np.mean(mine["pairs"])) for name, mine in counts.items()},
            "side_by_side": sum(sum(mine["side_by_side"]) for mine in counts.values()),
            "pairs": sum(sum(mine["pairs"]) for mine in counts.values()),
            "farthest_from_the_sixth_m": max(max(mine["from_the_sixth_m"]) for mine in counts.values()),
            "limb_skin": set_to["limb"],
            "most_of_a_weight_from_the_fitted": float(np.abs(new - fitted).max()),
        }
        if bones_too:
            for what in ("farthest_outside_m", "farthest_surely_outside_m"):
                trials[label][f"bones_{what}"] = {name: {region: max(one[region][what] for one in mine["bones"]) for region in mine["bones"][0]} for name, mine in counts.items()}
        print(
            f"weights: tried · {label} · {trials[label]['points']} points · side by side at rest {trials[label]['side_by_side']} over the frames, every pair {trials[label]['pairs']} · "
            + " · ".join(f"{name.split('_')[1]} {trials[label]['side_by_side_mean'][name]:.1f} and {trials[label]['apart_at_rest_mean'][name]:.1f}" for name in base.CLIPS)
            + f" · farthest {trials[label]['farthest_from_the_sixth_m'] * 100:.0f} cm"
            + (
                " · hulls surely out at most (and by the rays), cm: "
                + " ".join(
                    f"{region} {max(mine[region] for mine in trials[label]['bones_farthest_surely_outside_m'].values()) * 100:.1f}"
                    f" ({max(mine[region] for mine in trials[label]['bones_farthest_outside_m'].values()) * 100:.1f})"
                    for region in ("Thigh", "Shank", "MT", "Humeral", "Torso")
                )
                if bones_too
                else ""
            )
        )

    final, share, bones_of_mean = weights_for(reaches, args.near, args.full, args.fade, args.most, args.limb_skin)
    put(final)
    changed = (final != shares).any(axis=1)
    if np.abs(as_held(skin, held_by) - filed)[~changed].max() > 0:
        fail("a point whose weights are not shared has not the weights the sixth refit's file holds for it")
    went = weigh.handed(shares, final)
    if np.abs(final[changed].sum(axis=1) - 1).max() > 1e-9 or (args.most and int((final > 0).sum(axis=1).max()) > args.most):
        fail("the shared weights of a point do not add up to one, or more bones hold it than may")
    if changed[standing].any():
        fail("sharing the weights would change those of a point the animal stands on")
    if np.abs(base.weights(skin, held_by) - final).max() > 1e-6:
        fail("the weights Blender holds are not the weights that were put on the skin")
    if np.abs(base.weights(control, held_by) - shares).max() > 0:
        fail("the sixth refit's own skin has had its weights changed")
    rested()
    moved_at_rest = float(np.abs(base.drawn(skin) - still).max())
    if moved_at_rest > 1e-6:
        fail(f"sharing the weights moved the skin by {moved_at_rest:.2e} m with every bone at rest")
    gained = {held_by[bone]: float(amount) for bone, amount in sorted(enumerate(((final - shares) * area[place][:, None]).sum(axis=0)), key=lambda item: -abs(item[1]))[:8]}
    print(
        f"weights: {int(seeds.sum())} places are seeds · {int((share > 0).sum())} places of {count} take some of the mean, {int((share >= 1).sum())} all of it · "
        f"{int(changed.sum())} points have new weights, {int((went > 0.1).sum())} with over a tenth of their weight on other bones, the most {went.max():.2f} · "
        f"a mean has up to {bones_of_mean} bones, a point is left {int((final > 0).sum(axis=1).max())}"
    )

    # At rest: each skin as the rig draws it, measured as the motion check measures it.

    def measured(keys_=MEASURED):
        """Each of these animals as the rig draws it now. The artist's comes first."""
        out = {}
        for key in keys_:
            points = base.drawn(skins[key])
            pairs = moving.crossing(points, place, count, corners, index)
            limb = pairs[weigh.against(pairs, owner, names, LIMBS, BODY)]
            near = weigh.gap(here, welded, limb) < args.near
            one = {"points": points, "pairs": pairs, "side_by_side": int(near.sum()), "apart_at_rest": len(limb) - int(near.sum())}
            one["volume_m3"], one["seams_open_m"] = wrap.enclosed(points, faces), motion.opened(points, place)
            if one["seams_open_m"] > moving.TOGETHER:
                fail(f"points of '{TITLES[key]}' that lie in one place at rest are {one['seams_open_m'] * 1000:.2f} mm apart")
            lines = motion.layered(points, faces, moving.STEP)
            if lines["open"] or abs(lines["whole"] / one["volume_m3"] - 1) > moving.AGREE:
                fail(f"lines sent through the skin of '{TITLES[key]}' find it to hold {lines['whole']:.4f} m3 and the sum {one['volume_m3']:.4f}")
            one["twice_m3"] = lines["again"]
            if "original" in out:
                one["not_in_original"] = motion.fresh(pairs, out["original"]["pairs"])
            if key in hull_things:
                one["bones"] = covered(points, polygons, faces, hull_things[key])
            out[key] = one
        return out

    def report_of(one):
        crossing = {"pairs": len(one["pairs"]), "side_by_side": one["side_by_side"], "apart_at_rest": one["apart_at_rest"], "kinds": motion.kinds(one["pairs"], owner, names), "sided": sixth.sided(one["pairs"], owner, names)}
        if "not_in_original" in one:
            crossing["not_in_original"] = one["not_in_original"]
        out = {"volume_m3": one["volume_m3"], "twice_m3": one["twice_m3"], "crossing": crossing}
        if "bones" in one:
            out["bones"] = one["bones"]
        return out

    quiet = measured()
    at_rest = {"original": report_of(quiet["original"]), "sixth": report_of(quiet["folds"]), "after": report_of(quiet["shared"])}
    # The sixth refit's skin and the artist's measure here as that refit saved them, and the new skin is the sixth's.
    for mine, theirs, whose in ((at_rest["sixth"], told["at_rest"]["after"], "sixth refit's"), (at_rest["original"], told["at_rest"]["original"], "artist's")):
        same = mine["crossing"]["pairs"] == theirs["crossing"]["pairs"] and abs(mine["twice_m3"] - theirs["twice_m3"]) <= base.VERIFY * max(theirs["twice_m3"], 1e-3)
        if not same or abs(mine["volume_m3"] / theirs["volume_m3"] - 1) > base.VERIFY:
            fail(f"at rest the {whose} skin does not measure as the sixth refit saved it")
    # At rest the copy is the sixth refit's skin on another stand. It holds the same, and it crosses itself as it did
    # before its weights were changed. Its count may differ from the sixth's own by a few pairs: a count changes with rounding.
    if abs(at_rest["after"]["volume_m3"] / at_rest["sixth"]["volume_m3"] - 1) > 1e-6 or abs(at_rest["after"]["twice_m3"] - at_rest["sixth"]["twice_m3"]) > 1e-4:
        fail(
            f"at rest the skin with its weights shared holds {at_rest['after']['volume_m3']:.6f} m3 and {at_rest['after']['twice_m3'] * 1000:.3f} litres twice,"
            f" the sixth refit's {at_rest['sixth']['volume_m3']:.6f} and {at_rest['sixth']['twice_m3'] * 1000:.3f}"
        )
    if abs(at_rest["after"]["crossing"]["pairs"] - pairs_as_copied) > PAIRS:
        fail(f"at rest the skin crosses itself in {at_rest['after']['crossing']['pairs']} pairs with its weights shared and in {pairs_as_copied} before")

    # The feet in every clip, against the sixth refit's.
    feet = {side: base.owned(held_by, shares, second.SOLE, f".{side}") for side in base.SIDES}
    ground = {}
    for name in base.CLIPS:
        played(name, KEYS)
        lowest, hanging = third.footing(scene, control, skin, clips["shared"][name], feet, planted)
        ground[name] = {"lowest_points_apart_m": lowest, "planted_foot_left_hanging_m": hanging}
        if max(lowest, hanging) > third.GROUNDED:
            fail(f"in {name} the feet are {max(lowest, hanging) * 1000:.1f} mm from where the sixth refit has them")
    print("weights: the feet stay where the sixth refit has them · " + " · ".join(f"{name} {max(one.values()) * 1000:.2f} mm" for name, one in ground.items()))

    # In motion: every frame of every clip, the artist's animal, the sixth refit's and this one.
    in_motion, by_frame, worst, drawn_apart = {}, {}, {}, 0.0
    for name in base.CLIPS:
        played(name)
        frames = frames_of(name)
        series = {key: {"volume_m3": [], "twice_m3": [], "pairs": [], "side_by_side": [], "apart_at_rest": [], "not_in_original": [], "kinds": [], "bones": []} for key in MEASURED}
        far, many_far = [], []
        for frame in frames:
            scene.frame_set(frame)
            seen = measured()
            for key in MEASURED:
                mine, one = series[key], seen[key]
                for what in ("volume_m3", "twice_m3", "side_by_side", "apart_at_rest"):
                    mine[what].append(one[what])
                mine["pairs"].append(len(one["pairs"]))
                mine["kinds"].append(motion.kinds(one["pairs"], owner, names))
                if key != "original":
                    mine["not_in_original"].append(one["not_in_original"])
                    mine["bones"].append(one["bones"])
            gone = np.linalg.norm(seen["shared"]["points"] - np.array(stands["shared"]) - seen["folds"]["points"] + np.array(stands["folds"]), axis=1)
            far.append(float(gone.max()))
            many_far.append(int((gone > third.MOVED).sum()))
            # Blender draws the skin where its new weights and the bones put it by arithmetic.
            drawn_apart = max(drawn_apart, float(np.abs(worked_out(final) - seen["shared"]["points"]).max()))
        in_motion[name], by_frame[name] = {}, {"frames": frames}
        for key in MEASURED:
            mine = series[key]
            by_frame[name][key] = {what: mine[what] for what in ("twice_m3", "pairs", "side_by_side", "apart_at_rest")}
            report = {
                "volume_m3": motion.over(mine["volume_m3"]),
                "twice_m3": motion.over(mine["twice_m3"]),
                "crossing": {what: motion.over(mine[what]) for what in ("pairs", "side_by_side", "apart_at_rest")},
            }
            every_kind = sorted({kind for kinds in mine["kinds"] for kind in kinds})
            most = {kind: max(kinds.get(kind, 0) for kinds in mine["kinds"]) for kind in every_kind}
            mean = {kind: sum(kinds.get(kind, 0) for kinds in mine["kinds"]) / len(frames) for kind in every_kind}
            report["crossing"]["kinds_most"] = dict(sorted(most.items(), key=lambda item: (-item[1], item[0])))
            report["crossing"]["kinds_mean"] = dict(sorted(mean.items(), key=lambda item: (-item[1], item[0])))
            lists = [report["volume_m3"], report["twice_m3"], *(report["crossing"][what] for what in ("pairs", "side_by_side", "apart_at_rest"))]
            if key != "original":
                by_frame[name][key]["not_in_original"] = mine["not_in_original"]
                report["crossing"]["not_in_original"] = motion.over(mine["not_in_original"])
                for what in ("farthest_outside_m", "farthest_surely_outside_m"):
                    report[f"bones_{what}"] = {region: max(one[region][what] for one in mine["bones"]) for region in mine["bones"][0]}
                report["bones_mistaken"] = {region: {"frames": sum(1 for one in mine["bones"] if one[region]["mistaken"]), "most_in_a_frame": max(one[region]["mistaken"] for one in mine["bones"])} for region in mine["bones"][0]}
                lists.append(report["crossing"]["not_in_original"])
            if key == "shared":
                report["from_the_sixth_m"], report["points_over_1cm_from_the_sixth"] = motion.over(far), motion.over(many_far)
                lists += [report["from_the_sixth_m"], report["points_over_1cm_from_the_sixth"]]
            # Frame numbers, not places in the list, where one frame in several was measured.
            for one in lists:
                one["at_most"] = frames[one["at_most"]]
            in_motion[name][key] = report
            crossing = report["crossing"]
            print(
                f"weights: {name} · {key} · {len(frames)} frames · crosses itself in {crossing['pairs']['mean']:.1f} pairs on average and {crossing['pairs']['most']:.0f} at most · "
                f"sheets side by side at rest {crossing['side_by_side']['mean']:.1f} and {crossing['side_by_side']['most']:.0f} · parts apart at rest {crossing['apart_at_rest']['mean']:.1f} and {crossing['apart_at_rest']['most']:.0f} · "
                f"up to {report['twice_m3']['most'] * 1000:.1f} litres held twice"
                + (
                    " · hulls surely out at most (and by the rays), cm: "
                    + " ".join(f"{region} {report['bones_farthest_surely_outside_m'][region] * 100:.1f} ({report['bones_farthest_outside_m'][region] * 100:.1f})" for region in ("Thigh", "Shank", "MT", "Humeral", "Torso"))
                    + f" · corners the rays wrongly call outside in {sum(one['frames'] for one in report['bones_mistaken'].values())} frames by region"
                    if key != "original"
                    else ""
                )
            )
        worst[name] = in_motion[name]["folds"]["crossing"]["side_by_side"]["at_most"]
        if args.stride == 1:
            # The artist's animal and the sixth refit's measure in every frame as that refit saved them.
            for key in ("original", "folds"):
                saved = told["by_frame"][name][key]
                if by_frame[name][key]["pairs"] != saved["pairs"] or base.differing(base.tidy(by_frame[name][key]["twice_m3"]), saved["twice_m3"]):
                    fail(f"in {name} the skin of '{TITLES[key]}' does not measure as the sixth refit saved it")
    if drawn_apart > SAME:
        fail(f"Blender draws the skin {drawn_apart:.2e} m from where its weights and the bones put it by arithmetic")
    print(f"weights: in every frame Blender draws the skin within {drawn_apart * 1000:.4f} mm of where its weights and the bones put it by arithmetic")

    limb_pairs = len(every)
    numbers = {
        "about": {
            "units": "metres and cubic metres, at the second refit's scale. Frames are counted from the start of each clip",
            "animals": "folds is the sixth refit's animal, unchanged. shared is a copy of it with every shape key kept as it is and the weights of some of its points changed. original is the artist's animal: it is the study's own and is only measured",
            "method": "a rig moves each point of a skin by the bones that hold it, each counted by the point's weight for it, so two sheets of skin a few centimetres apart that different bones hold are taken through each other when those bones turn against each other. Near where a clip does that, each point takes in place of its own weights the mean of the weights of all the skin within reach of it at rest, each point counted by the area of skin it stands for and by how near it lies: wholly at no distance, not at all at the reach, easing between. Sheets that lie side by side take nearly the same weights, are moved by nearly the same mixture of the bones, and stay side by side. No shape key is changed, so with every bone at rest the skin is the sixth refit's",
            "seeds": "where the weights are shared is found, not chosen. Every frame of every clip is played on the sixth refit's skin and Blender's tree of the skin's triangles gives every pair that cross, as the motion check asks it. limb_through_body is how many of those, summed over the frames, have one triangle on a limb and the other on the head, neck, trunk or tail, and different how many different pairs those are. apart_at_rest_m counts them by how far apart their two triangles lie in the skin at rest, from each length to the next: the least distance from a corner of one to a corner of the other. side_by_side is how many lie within near_m: two sheets side by side at rest, a fold. apart_at_rest is the others: parts of the body that lie apart at rest and that a pose brings together. by_clip gives the same two counts for each clip. The corners of the side-by-side pairs are the seeds: places is how many, counting points that lie in one place as one",
            "folds": "seeds within twice fade_m of each other are one fold, and each place takes the reach of the fold whose seeds it lies nearest. named_for is the kind most of a fold's pairs are of, by_part all of them by the parts of the body that hold their two triangles most, a part's side kept, seeds its places and pairs its pairs summed over the frames. reach_m is the reach of the mean taken in that fold. The reaches of reaches_tried_m are tried from the shortest, and left gives for each one tried the side-by-side pairs left with a corner in the fold's skin, summed over the frames, and the most in any one frame. The fold takes the first reach that leaves none, or else the last one before a reach that leaves less than gain fewer than it, and no longer reach is tried. The folds are taken in turn with those after at the shortest",
            "shared": "a point within full_m of a seed takes the whole mean, one beyond fade_m keeps its own weights, and between them a point takes part of each, easing in and out. All lengths are measured in the skin at rest. places is how many places take some of the mean and places_wholly how many all of it, points how many points have new weights, counting each point of a place. A mean has weights for up to bones_of_a_mean bones and a point keeps its most_bones_a_point largest, made to add up to one again. handed is how much of a point's weight is held by other bones than held it before: the most, how many points have over a tenth and over a half of it so, and the mean over the points changed. gained_m2 is, for the eight bones whose hold changed most, the area of skin they gained or lost, a point's area counted by its weight",
            "settings": "near_m, reaches_tried_m, gain, full_m, fade_m and most_bones_a_point are as above. limb_skin is what the skin of a limb does at a fold, one of limb_skin_means: the skin of a limb is every place that a limb's bones hold more than any other part's. limbs and body are the parts of the body, as the motion check names them, that a pair must lie between. epsilon_m2 and step_m are the motion check's, and one_frame_in is how many frames go by for each one measured",
            "trials": "other settings, each played through every frame, to say what the settings were chosen over. A trial changes what its name says and keeps the rest, and 'as fitted' changes nothing. reach_m is one length for every fold or a length for each, in the order of folds. seeds, points and bones_a_point are as above. For each clip, side_by_side_mean, apart_at_rest_mean and pairs_mean are the mean over its frames of the three counts in_motion gives, side_by_side and pairs their sums over all frames, and farthest_from_the_sixth_m how far any point of the skin goes from the sixth refit's in any frame. limb_skin is as in settings, and most_of_a_weight_from_the_fitted the most that any weight of any point differs from the one fitted. Where they were measured, bones_farthest_outside_m and bones_farthest_surely_outside_m are, for each clip and region, what in_motion gives under those names. With another near_m the seeds are other seeds, and each place still takes the reach of the fitted fold it lies nearest",
            "at_rest": "each skin with no clip and no pose, measured as the motion check measures it. original is the artist's, sixth the sixth refit's and after this one, which is the sixth's skin point for point: moved_m is how far any point of it is from where it was before its weights were changed, and pairs_as_copied in how many pairs it crossed itself then. The sixth refit's skin and this one stand in different places and are drawn with other rounding, and a count of pairs changes with that. volume_m3 is what the closed skin holds, counting space it holds twice once for each time, and twice_m3 the space it holds more than once. crossing gives the pairs of triangles that cross, how many of them are a limb through the body as side_by_side and apart_at_rest count it, kinds by the parts of the body with a part's side left out, sided the same with the side kept, and not_in_original how many pairs the artist's animal has not. bones is as the fifth refit reports it, by rays sent from each corner of a hull, with two more numbers. A ray starts again a hundredth of a millimetre past each sheet it meets, and for a skin that stands far from the origin that is too little to clear the sheet: the ray meets the same triangle again, miscounts, and calls a corner that lies deep inside the animal outside it. farthest_surely_outside_m is the farthest corner that the winding number of the skin about it puts outside too, and mistaken how many corners the rays called farther out than that one which lie inside. Only corners that the rays call outside are asked",
            "arithmetic": "Blender moves this skin by its weights alone: the rig does not keep volume, uses no envelopes and has no bone that bends along its length. drawn_within_m is how far, at most, in any frame measured, a point Blender draws is from where the weights and the bones put it by arithmetic, the sum a glTF viewer makes",
            "ground": "over each clip, the most this animal's lowest point parts from the sixth refit's, and the most a foot that the sixth refit has on the ground is left above it",
            "in_motion": "over every frame of each clip, for the artist's animal, the sixth refit's and this one, as the motion check measures them. least, most and mean are over the frames and at_most is the first frame of the most. crossing gives every pair, the side-by-side and the apart-at-rest pairs of a limb through the body, and for the two refits the pairs the artist's animal has not at the same frame. kinds_most is the most pairs of each kind in any one frame and kinds_mean the mean over the frames. bones_farthest_outside_m is, by region, the farthest any corner of a published hull reaches outside the skin in any frame by the rays of the second refit's test, and bones_farthest_surely_outside_m the farthest that the winding number of the skin puts outside too, as at_rest explains. bones_mistaken is in how many frames the rays called some corner farther out that lies inside, and the most such corners in one frame. For this animal, from_the_sixth_m is how far any point of its skin is from the sixth refit's in each frame, and points_over_1cm_from_the_sixth how many points are over a centimetre from it",
            "by_frame": "frames is the frames measured. For all three animals, how far apart two triangles lie at rest is measured in the refitted skin. For the artist's animal, the sixth refit's and this one, frame by frame: every pair, the side-by-side and apart-at-rest pairs of a limb through the body, and the space held twice. For the two refits also the pairs the artist's animal has not at the same frame",
        },
        "version": VERSION,
        "source": {
            "model": told["source"]["model"],
            "model_sha256": told["source"]["model_sha256"],
            "skeleton": told["source"]["skeleton"],
            "built_on": sixth.VERSION,
            "numbers_of_that": str(args.numbers.resolve().relative_to(ROOT)),
            "numbers_sha256": hashlib.sha256(args.numbers.read_bytes()).hexdigest(),
            "factors": told["source"]["factors"],
        },
        "metres_for_one_file_unit": scale,
        "settings": {
            "near_m": args.near,
            "reaches_tried_m": list(REACHES) if args.reach is None else [args.reach],
            "gain": GAIN,
            "full_m": args.full,
            "fade_m": args.fade,
            "most_bones_a_point": args.most or None,
            "limb_skin": args.limb_skin,
            "limb_skin_means": dict(LIMB_SKIN),
            "limbs": list(LIMBS),
            "body": list(BODY),
            "epsilon_m2": moving.EPSILON,
            "step_m": moving.STEP,
            "one_frame_in": args.stride,
        },
        "skin": {"points": len(rest), "places": count, "triangles": len(faces), "bones": len(held_by), "most_bones_a_point": int((shares > 0).sum(axis=1).max())},
        "seeds": {
            "limb_through_body": limb_pairs,
            "different": len(np.unique(every, axis=0)),
            "apart_at_rest_m": {f"{low:g} to {high:g}": int(((apart >= low) & (apart < high)).sum()) for low, high in zip((0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0), (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0, 3.0), strict=True)},
            "side_by_side": int((apart < args.near).sum()),
            "apart_at_rest": int((apart >= args.near).sum()),
            "by_clip": {
                name: {
                    "side_by_side": sum(len(side_by_side[key]) for key in found if key[0] == name),
                    "apart_at_rest": sum(len(found[key]) - len(side_by_side[key]) for key in found if key[0] == name),
                }
                for name in base.CLIPS
            },
            "places": int(seeds.sum()),
        },
        "folds": folds,
        "shared": {
            "places": int((share > 0).sum()),
            "places_wholly": int((share >= 1).sum()),
            "points": int(changed.sum()),
            "bones_of_a_mean": bones_of_mean,
            "most_bones_a_point": int((final > 0).sum(axis=1).max()),
            "handed": {"most": float(went.max()), "points_over_a_tenth": int((went > 0.1).sum()), "points_over_a_half": int((went > 0.5).sum()), "mean_of_the_changed": float(went[changed].mean())},
            "gained_m2": gained,
        },
        "trials": trials,
        "at_rest": {**at_rest, "moved_m": moved_at_rest, "pairs_as_copied": pairs_as_copied},
        "arithmetic": {"drawn_within_m": drawn_apart},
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
        print(f"weights: the numbers agree with {saved.name}")
        if args.no_views and not args.film:
            return
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
        # The chart is drawn from the numbers as they are saved, so it cannot say anything else.
        (args.out / "weights.svg").write_text(chart.figure(numbers, **drawing.IN_MOTION), encoding="utf-8")

    made = args.build
    made.mkdir(parents=True, exist_ok=True)
    scratch = made / "views"

    # A studio of this study's own. Everything but the two animals drawn is put away.
    marks_group = bpy.data.collections.new("Marks · shared")
    scene.collection.children.link(marks_group)
    for group in scene.collection.children:
        group.hide_render = group not in (*(groups[key] for key in KEYS), marks_group)
    base.CREDIT = CREDIT
    studio_group = bpy.data.collections.new("Studio · shared")
    scene.collection.children.link(studio_group)
    reach = rest[:, 1] * scale
    wide = float(reach.max() - reach.min()) / 0.92
    middle_y = float(reach.max() + reach.min()) / 2
    studio = base.Studio(scene, wide, (0.0, middle_y, 0.18 * wide), studio_group)
    studio.credit.data.body = CREDIT
    hip = base.head_of(rig, f"{second.THIGH}.L") * scale
    quarter = {"round_": math.radians(-38), "tilt": base.TILT}
    behind = {"zoom": 11.5 / wide, "focus": (0.0, float(hip[1]) + 0.3, float(hip[2]) - 0.8), "round_": math.radians(118), "tilt": math.radians(24)}
    hips = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]) - 0.4, float(hip[2]) - 0.6)}
    right = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]) - 0.4, float(hip[2]) - 0.6), "round_": math.radians(180)}
    under = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]) - 0.2, float(hip[2]) - 0.6), "round_": math.radians(-70), "tilt": math.radians(-25)}
    high = wide * base.HEIGHT / base.WIDTH
    sheet = bpy.data.meshes.new("Plate · shared")
    sheet.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet.materials.append(bpy.data.materials.new("Plate · shared"))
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
        scratch.mkdir(parents=True, exist_ok=True)
        views = [("rest", None, 0, {}, False, "At rest · from the left · one skin, point for point")]
        views += [(name.split("_")[1].lower(), name, frame, {}, False, f"{name.split('_')[1]} · frame {frame}") for name, frame in moving.STILLS.items()]
        for name in ("02_Walk", "03_Run", "04_Attack"):
            clip, frame = name.split("_")[1], worst[name]
            views += [
                (f"{clip.lower()}-hips", name, frame, hips, False, f"{clip} · frame {frame}, where most sheets cross · the hips from the left"),
                (f"{clip.lower()}-right", name, frame, right, False, f"{clip} · frame {frame} · the hips from the right"),
                (f"{clip.lower()}-under", name, frame, under, False, f"{clip} · frame {frame} · the hips from the front and below"),
                (f"{clip.lower()}-crossing", name, frame, hips, True, f"{clip} · frame {frame} · triangles that pass through others, marked"),
                (f"{clip.lower()}-crossing-right", name, frame, right, True, f"{clip} · frame {frame} · from the right · triangles that pass through others, marked"),
            ]
        views.append(("run-behind", "03_Run", worst["03_Run"], behind, False, f"Run · frame {worst['03_Run']} · the hips from behind and above"))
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
        print(f"weights: {len(views)} pictures")

    if args.film:
        lengths_of = {name: float(clips["shared"][name].frame_range[1]) for name in base.CLIPS}
        scenes = [
            ("Walk · the hips from the left", "02_Walk", 2, hips, False),
            ("Run · the hips from the left", "03_Run", 4, hips, False),
            ("Attack · the hips from the right", "04_Attack", 1, right, False),
            ("Walk", "02_Walk", 2, {}, False),
            ("Run", "03_Run", 4, {}, False),
            ("Attack", "04_Attack", 1, {}, False),
            ("Walk · triangles that pass through others, marked", "02_Walk", 2, hips, True),
            ("Run · triangles that pass through others, marked", "03_Run", 4, hips, True),
            ("Attack · from the right · triangles that pass through others, marked", "04_Attack", 1, right, True),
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
    studio.caption.hide_render = studio.credit.hide_render = False
    pose(None, 0)
    studio.caption.data.body = "At rest · from the left"
    studio.look(stands["shared"])
    notes = bpy.data.texts.new("Read me · shared")
    notes.write(
        "\n".join(
            [
                "Eight copies of the licensed adult, all in metres. The first seven",
                "are the sixth refit's and are unchanged: see 'Read me · folds'.",
                f"'{TITLES['shared']}' is a copy of the seventh with",
                "every shape key kept as it is. At rest it is that animal's skin,",
                "point for point.",
                "",
                "What is changed is the weights by which its bones hold its skin,",
                f"on {int(changed.sum())} of its {len(rest)} points. Where a clip takes a",
                "limb's skin through skin of the body that lies beside it at rest,",
                "each point takes the mean of the weights of the skin within reach",
                "of it, so that the two sheets are moved by nearly the same bones",
                "and stay side by side. The reach is "
                + " and ".join(f"{one['reach_m']:.2f} m" for one in folds)
                + ".",
                f"A point is held by {MOST} bones at most, as before.",
                "",
                "A knee drawn up into the flank is not such a fold: the two lie",
                "apart at rest. Those crossings are left as they were.",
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
    path = (made / "adult-weights.blend").resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    name, frame = max(worst.items(), key=lambda item: in_motion[item[0]]["folds"]["crossing"]["side_by_side"]["most"])
    reopened(path, control.name, skin.name, held_by, final, shares, name, by_frame[name]["frames"].index(frame), frame, numbers)
    print(f"weights: study saved as {made / 'adult-weights.blend'} and reopened")


def reopened(path, control, shared_skin, held_by, final, shares, clip, at, frame, numbers):
    """Open the saved study again and check that it holds what was built."""
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    first, skin = bpy.data.objects.get(control), bpy.data.objects.get(shared_skin)
    if first is None or skin is None:
        fail("the saved study has lost an animal")
    if TITLES["shared"] not in [group.name for group in skin.users_collection]:
        fail(f"the saved skin is not in the collection '{TITLES['shared']}'")
    if np.abs(base.weights(first, held_by) - shares).max() > 1e-6 or np.abs(base.weights(skin, held_by) - final).max() > 1e-6:
        fail("the saved study has not the weights that were built")
    mine, theirs = skin.data.shape_keys.key_blocks, first.data.shape_keys.key_blocks
    if len(mine) != len(theirs) or any(abs(a.value - b.value) > 1e-6 or np.abs(third.keyed(a) - third.keyed(b)).max() > 0 for a, b in zip(mine, theirs, strict=True)):
        fail("the saved skin has not the sixth refit's shape keys as they were")
    faces = second.triangles(skin.data)
    place, count, corners, index = moving.joined(third.keyed(mine[0]), faces)
    for one in (first.parent, skin.parent):
        base.at_rest(one)
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()
    for thing, label in ((first, "sixth"), (skin, "after")):
        points = base.drawn(thing)
        holds, pairs = wrap.enclosed(points, faces), len(moving.crossing(points, place, count, corners, index))
        told = numbers["at_rest"][label]
        if abs(holds / told["volume_m3"] - 1) > base.VERIFY or pairs != told["crossing"]["pairs"]:
            fail(f"at rest the saved skin holds {holds:.4f} m3 and crosses itself in {pairs} pairs for '{label}', not {told['volume_m3']:.4f} and {told['crossing']['pairs']}")
    action = bpy.data.actions.get(f"{clip} · body")
    if action is None or any(f"{name} · body" not in bpy.data.actions for name in base.CLIPS):
        fail("the saved study has lost a clip")
    for one in (first.parent, skin.parent):
        base.play(one, action)
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    for thing, key in ((first, "folds"), (skin, "shared")):
        pairs = len(moving.crossing(base.drawn(thing), place, count, corners, index))
        if pairs != numbers["by_frame"][clip][key]["pairs"][at]:
            fail(f"in frame {frame} of {clip} the saved skin of '{key}' crosses itself in {pairs} pairs, not {numbers['by_frame'][clip][key]['pairs'][at]}")
    names = [thing.name for thing in bpy.data.collections[BONES["shared"]].objects]
    if not any(name.startswith("Head 1") for name in names):
        fail("the saved study has lost the bone hulls")
    note = bpy.data.texts.get("Read me · shared")
    if note is None or TITLES["shared"] not in note.as_string():
        fail("the saved study has lost its note")


if __name__ == "__main__":
    main()
