"""Play the refitted adult through its four clips and measure what was only fitted at rest.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_motion.py

Five refits fitted the licensed adult's skin to one published skeleton with
the rig at rest. Their own limits say that the keys are fitted at rest,
that the clips were looked at as numbers only, and that no test was run
for the skin passing through itself. This runs that test.

It opens the study `rex_seat.py` built and changes no animal in it. Four
of its animals are played through every frame of the four clips: the
artist's, the second refit's, the fourth's and the fifth's. In each frame
four things are measured on each skin as the rig draws it.

Where it passes through itself. Blender's own tree of the skin's triangles
says which pairs of them cross, as its 3D Print Toolbox asks it to. Points
that lie in one place are counted as one first, so that two triangles that
only meet along a seam of the skin are neighbours and not a crossing. Each
pair is named by the parts of the body that hold its two triangles.

How much space it holds twice. Where a skin passes through itself the sum
that says what it holds counts some space twice, and every refit was
fitted to that sum. Straight lines two centimetres apart are sent through
the skin, and along each the skin is entered and left: the space a line is
in after entering twice is held twice.

Whether the bones stay inside. The published hulls ride on the rig's
bones. The second refit's test says what share of each hull's corners
stands outside the skin and how far the farthest stands out. It is not run
on the artist's animal, whose hulls were never fitted to it.

What it holds. The volume inside the closed skin.

Nothing here is a pass or a fail for the animal. The run fails only if the
study is not the one the fifth refit's numbers describe: if a skin at rest
does not hold what those numbers say or cover its bones as they say, if
the four skins are not the same triangles, if a point that should lie
with another has come away from it, or if the lines sent through a skin
do not find what the sum says it holds.

The study is opened and never saved, and no study is written. Numbers, a
chart of them and pictures go beside the review page. `--verify` compares
the numbers with the saved ones and writes nothing beside the review page.
`--no-views` draws no pictures. `--film` draws all four clips for a phone
and needs ffmpeg; `--every 6` draws one frame in six and `--no-frames`
sets every frame up without drawing any. `--stride 8` measures one frame
in eight, for a quick look: the saved numbers are for every frame.
`--draw-only` measures the animals at rest, checks that against the saved
numbers and draws from those, measuring no clip. `--self-test` checks the
crossing test on made-up solids, and the space held twice against
Blender's own Boolean modifier, and needs no study.
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_motion_chart as chart
import refit_motion_maths as motion
import refit_wrap_maths as wrap
import rex_body as second
import rex_parts as fourth
import rex_refit as base
import rex_seat as fifth
import rex_wrap as third

VERSION = "refit-motion-v1"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
STUDY = fifth.BUILD / "adult-seat.blend"
FIFTH = fifth.REVIEW / "refit.json"
# The animals that are measured, and those that are drawn one above another.
MEASURED = ("original", "body", "parts", "seat")
DRAWN = ("original", "body", "seat")
# Two more of the study's animals, measured at rest only: the first refit, which changed lengths and
# no widths, and the third. They say which step first made a skin pass through itself.
AT_REST_ONLY = ("lengths", "wrap")
TITLES = {
    "original": second.TITLES["original"],
    "body": second.TITLES["body"],
    "parts": fourth.TITLES["parts"],
    "seat": fifth.TITLES["seat"],
    "lengths": second.TITLES["lengths"],
    "wrap": third.TITLES["wrap"],
}
BONES = {key: f"Bones · published hulls · {key}" for key in MEASURED}
# What the fifth refit's numbers call each of these skins.
SKIN_AS = {"body": "before", "parts": "fourth", "seat": "after"}
BONES_AS = {"body": "second", "parts": "fourth", "seat": "after"}
CREDIT = third.CREDIT
# The parts of the body, by the start of the names of the bones that hold them.
REGIONS = {
    "head": ("DEF-head", "DEF-jaw", "DEF-eye", "DEF-tongue"),
    "neck": ("DEF-neck",),
    "trunk": ("DEF-pelvis", "DEF-spine", "DEF-scapula"),
    "tail": ("DEF-tail",),
    "thigh": ("DEF-thigh", "DEF-hip_helper", "DEF-knee_helper"),
    "shank": ("DEF-shin",),
    "metatarsus": ("DEF-metatarsus",),
    "toes": ("DEF-toe",),
    "upper arm": ("DEF-upperarm",),
    "forearm": ("DEF-forearm",),
    "hand": ("DEF-hand", "DEF-finger"),
}
# Those of them that come in a left and a right.
PAIRED = ("thigh", "shank", "metatarsus", "toes", "upper arm", "forearm", "hand")
# Square metres: the 3D Print Toolbox's own setting. Two triangles that share one corner cross where
# the square of the length of what else they share is more than this, which is 3.2 mm. Triangles with
# no corner in common cross wherever they meet, and those with two in common are never a pair.
EPSILON = 1e-5
# Metres between the straight lines sent through a skin to find the space it holds twice.
STEP = 0.02
# What those lines find a skin to hold must be what the sum says it holds, to this share of it.
AGREE = 1e-3
# Metres. Points that lie in one place at rest must stay this close when the rig moves them.
TOGETHER = 1e-4
MARK = (0.86, 0.1, 0.08, 1.0)
MOVIE = "tyrannosaurus-motion.mp4"
# Frames looked at in the pictures, one of each clip.
STILLS = {"01_Idle": 96, "02_Walk": 18, "03_Run": 7, "04_Attack": 60}


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the study rex_seat.py built")
    parser.add_argument("--numbers", type=Path, default=FIFTH, help="the fifth refit's numbers")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and pictures")
    parser.add_argument("--build", type=Path, default=BUILD, help="the film and working pictures")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="draw one frame of the film in this many")
    parser.add_argument("--no-frames", action="store_true", help="set the film up, draw nothing")
    parser.add_argument("--stride", type=int, default=1, help="measure one frame in this many")
    parser.add_argument("--draw-only", action="store_true", help="draw from the saved numbers, measure no clip")
    parser.add_argument("--self-test", action="store_true", help="check the crossing test on made-up solids and stop")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def fail(message):
    raise SystemExit(f"motion: {message}")


# --- what this tool leaves to Blender ----------------------------------------


def joined(points, faces):
    """A skin with the points that lie in one place counted as one: where each point goes, how many places, and its triangles."""
    place, _ = wrap.welded(points, faces)
    corners = place[faces]
    whole = (corners[:, 0] != corners[:, 1]) & (corners[:, 1] != corners[:, 2]) & (corners[:, 0] != corners[:, 2])
    return place, int(place.max()) + 1, [tuple(int(corner) for corner in row) for row in corners[whole]], np.flatnonzero(whole)


def crossing(points, place, count, corners, index):
    """Which triangles of a skin pass through which, by Blender's own tree of them, as its 3D Print Toolbox asks."""
    places = np.zeros((count, 3))
    places[place] = points
    tree = BVHTree.FromPolygons([tuple(point) for point in places], corners, all_triangles=True, epsilon=EPSILON)
    return motion.ordered([(int(index[a]), int(index[b])) for a, b in tree.overlap(tree)])


def covered(points, polygons, hulls):
    """By region, how much of the published hulls stands outside a skin, by the second refit's test."""
    tree = BVHTree.FromPolygons([tuple(point) for point in points], polygons)
    report = {}
    for thing, corners in hulls:
        turn = np.array(thing.matrix_world)
        share, far = base.outside(tree, corners @ turn[:3, :3].T + turn[:3, 3])
        report[thing.name.split(".")[0]] = {"outside_share": share, "farthest_outside_m": far}
    return base.summary(report)


# --- a check that needs no study --------------------------------------------


def self_test():
    """Check on made-up solids that the crossing test finds what passes through and nothing that only touches."""
    bpy.ops.wm.read_factory_settings(use_empty=True)

    def box(at=(0.0, 0.0, 0.0), size=1.0):
        found = bmesh.new()
        bmesh.ops.create_cube(found, size=size)
        bmesh.ops.triangulate(found, faces=found.faces)
        points = np.array([tuple(vertex.co) for vertex in found.verts]) + at
        faces = np.array([[vertex.index for vertex in face.verts] for face in found.faces], dtype=np.int64)
        found.free()
        return points, faces

    def both(first, second_):
        return np.vstack([first[0], second_[0]]), np.vstack([first[1], second_[1] + len(first[0])])

    def pairs_of(points, faces):
        return crossing(points, *joined(points, faces))

    # A box alone does not pass through itself.
    alone = box()
    if len(pairs_of(*alone)):
        fail("self-test: a box alone is said to pass through itself")
    # Two boxes half way into each other do, and every pair has a triangle of each.
    points, faces = both(box(), box((0.5, 0.5, 0.5)))
    found = pairs_of(points, faces)
    if not len(found) or not ((found[:, 0] < 12) & (found[:, 1] >= 12)).all():
        fail(f"self-test: two boxes half way into each other cross in {len(found)} pairs, not all of them a triangle of each")
    # Three sides of each box enter the other. Each has a triangle in some pair, and no other side has one.
    entering = set()
    for at in np.unique(found):
        flat = [(axis, round(float(value), 6)) for axis in range(3) for value in {*np.round(points[faces[at], axis], 6)} if np.ptp(points[faces[at], axis]) < 1e-9]
        if len(flat) != 1 or flat[0][1] != (0.5 if at < 12 else 0.0):
            fail("self-test: a side of a box that does not enter the other is said to cross it")
        entering.add((at < 12, flat[0][0]))
    if len(entering) != 6:
        fail(f"self-test: {len(entering)} sides of two boxes cross, not the six that enter")
    # Apart, they do not. Nor do they where they only meet at one corner, counted as one point.
    for at, what in (((3.0, 0.0, 0.0), "two boxes apart"), ((1.0, 1.0, 1.0), "two boxes that meet at a corner")):
        if len(pairs_of(*both(box(), box(at)))):
            fail(f"self-test: {what} are said to cross")
    # One triangle through the middle of another is one pair.
    points = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, -3.0, 0.0]])
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    if pairs_of(points, faces).tolist() != [[0, 1]]:
        fail("self-test: one triangle through the middle of another is not one pair")
    # A flat sheet does not cross itself, whether its triangles share their points or each has its own.
    sheet = np.array([[x, y, 0.0] for y in range(4) for x in range(4)], dtype=float)
    cut = []
    for y in range(3):
        for x in range(3):
            a = 4 * y + x
            cut += [(a, a + 1, a + 5), (a, a + 5, a + 4)]
    cut = np.array(cut, dtype=np.int64)
    apart = sheet[cut].reshape(-1, 3), np.arange(3 * len(cut), dtype=np.int64).reshape(-1, 3)
    if len(pairs_of(sheet, cut)) or len(pairs_of(*apart)):
        fail("self-test: a flat sheet is said to pass through itself")
    # A strip bent round until its end passes through its start does, there and nowhere else,
    # and the same whether its triangles share their points or each has its own.
    path = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, -1.0)]
    strip = np.array([[x, y, z] for x, z in path for y in (0.0, 1.0)])
    quads = np.array([row for at in range(len(path) - 1) for row in ((2 * at, 2 * at + 2, 2 * at + 3), (2 * at, 2 * at + 3, 2 * at + 1))], dtype=np.int64)
    folded = pairs_of(strip, quads)
    loose = pairs_of(strip[quads].reshape(-1, 3), np.arange(3 * len(quads), dtype=np.int64).reshape(-1, 3))
    if not len(folded) or not ((folded[:, 0] < 2) & (folded[:, 1] >= 6)).all() or folded.tolist() != loose.tolist():
        fail(f"self-test: a strip bent through itself crosses in {folded.tolist()}, and in {loose.tolist()} with a point for every corner")
    # Two triangles with one corner in common are a pair where the rest of what they share is long
    # enough, by the square of its length: Blender's rule, at the 3D Print Toolbox's setting.
    for far, wanted in ((0.002, 0), (0.005, 1)):
        through = far / math.sqrt(2)
        fan = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [through, through, 1.0], [through, through, -1.0]])
        if len(pairs_of(fan, np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64))) != wanted:
            fail(f"self-test: two triangles with a corner in common that share {far * 1000:.0f} mm more are not {wanted} pairs")
    # What the test cannot see: two triangles that share an edge and are folded flat onto each other.
    flap = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.5, 0.0]])
    blind = len(pairs_of(flap, np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64)))
    # The space held twice is what Blender's Boolean modifier says two balls have in common, and the
    # space held at all what it says the two make together.
    group = bpy.context.scene.collection

    def ball(name, at):
        made = bmesh.new()
        bmesh.ops.create_icosphere(made, subdivisions=4, radius=1.0)
        bmesh.ops.triangulate(made, faces=made.faces)
        mesh = bpy.data.meshes.new(name)
        made.to_mesh(mesh)
        made.free()
        thing = bpy.data.objects.new(name, mesh)
        thing.location = at
        group.objects.link(thing)
        return thing

    one, other = ball("One", (0.0, 0.0, 0.0)), ball("Other", (0.8, 0.3, 0.2))
    bpy.context.view_layer.update()
    theirs = {}
    for how in ("UNION", "INTERSECT"):
        cut_by = one.modifiers.new(how, "BOOLEAN")
        cut_by.operation, cut_by.object, cut_by.solver = how, other, "EXACT"
        bpy.context.view_layer.update()
        result = bmesh.new()
        result.from_object(one, bpy.context.evaluated_depsgraph_get())
        theirs[how] = abs(result.calc_volume())
        result.free()
        one.modifiers.remove(cut_by)
    points, faces = both((base.drawn(one), second.triangles(one.data)), (base.drawn(other), second.triangles(other.data)))
    mine = motion.layered(points, faces, STEP)
    if not 0.5 < theirs["INTERSECT"] < theirs["UNION"]:
        fail("self-test: Blender's Boolean modifier made nothing of two balls")
    for what, how in (("covered", "UNION"), ("again", "INTERSECT")):
        if abs(mine[what] / theirs[how] - 1) > 2e-3:
            fail(f"self-test: two balls hold {mine[what]:.5f} m3 by the lines sent through them and {theirs[how]:.5f} m3 by Blender's Boolean {how.lower()}")
    if mine["open"] or abs(mine["whole"] / wrap.enclosed(points, faces) - 1) > AGREE:
        fail("self-test: the lines sent through two balls do not find what the sum says they hold")
    print(
        f"motion: self-test passed · two balls hold {mine['again']:.4f} m3 twice, Blender's Boolean {theirs['INTERSECT']:.4f} · "
        f"two boxes cross in {len(found)} pairs on {motion.touched(found)} triangles · "
        f"a strip bent through itself in {len(folded)} · two neighbours folded flat onto each other are counted as {blind}"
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
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene

    # The animals, as the fifth refit's study has them.
    groups, rigs, skins, hulls, stands = {}, {}, {}, {}, {}
    for key in MEASURED:
        groups[key] = bpy.data.collections.get(TITLES[key])
        hull_group = bpy.data.collections.get(BONES[key])
        if groups[key] is None or hull_group is None:
            fail(f"{args.study.name} has no '{TITLES[key]}' animal with its hulls: build it with just rex-seat")
        rigs[key] = next(thing for thing in groups[key].objects if thing.type == "ARMATURE")
        dressed = [thing for thing in rigs[key].children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
        skins[key] = max(dressed, key=lambda thing: len(thing.data.vertices))
        hulls[key] = [(thing, base.stored(thing)) for thing in hull_group.objects if not thing.name.startswith("Envelope")]
        stands[key] = rigs[key].parent.location.copy()
    for key in AT_REST_ONLY:
        groups[key] = bpy.data.collections.get(TITLES[key])
        if groups[key] is None:
            fail(f"{args.study.name} has no '{TITLES[key]}' animal: build it with just rex-seat")
        rigs[key] = next(thing for thing in groups[key].objects if thing.type == "ARMATURE")
        dressed = [thing for thing in rigs[key].children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
        skins[key] = max(dressed, key=lambda thing: len(thing.data.vertices))
    rig, skin = rigs["seat"], skins["seat"]
    scale = float(rig.matrix_world.to_scale()[0])
    if abs(scale / told["metres_for_one_file_unit"] - 1) > base.VERIFY:
        fail(f"the study is at {scale:.4f} metres a unit, the fifth refit's numbers at {told['metres_for_one_file_unit']}")
    blocks = skin.data.shape_keys.key_blocks if skin.data.shape_keys else []
    for key in list(blocks)[1:]:
        saved = told["amount"].get(key.name.removeprefix(third.PREFIX).split()[0])
        if saved is None or abs(key.value - saved) > base.VERIFY * max(saved, 1e-3):
            fail(f"the fifth refit's key '{key.name}' is at {key.value:.5f}, not at its saved value")
    if len(blocks) != 14:
        fail(f"the fifth refit's skin has {max(len(blocks) - 1, 0)} shape keys, not 13")
    clips = {}
    for key in MEASURED:
        clips[key] = {name: bpy.data.actions.get(name if key == "original" else f"{name} · body") for name in base.CLIPS}
        if None in clips[key].values():
            fail(f"the study has lost a clip of the animal '{TITLES[key]}'")

    # One skin, four shapes: the same triangles, held by the same bones.
    faces = second.triangles(skin.data)
    polygons = [tuple(face.vertices) for face in skin.data.polygons]
    bones = [group.name for group in skin.vertex_groups if group.name in rig.data.bones]
    shares = base.weights(skin, bones)
    for key in MEASURED + AT_REST_ONLY:
        if not np.array_equal(second.triangles(skins[key].data), faces):
            fail(f"the skin of '{TITLES[key]}' is not the same triangles as the fifth refit's")
        if np.abs(base.weights(skins[key], bones) - shares).max() > 1e-6:
            fail(f"the skin of '{TITLES[key]}' is not held by its bones as the fifth refit's is")
    names, owner = motion.owners(shares, faces, [motion.region_of(name, REGIONS, PAIRED) for name in bones])
    if "other" in names:
        fail(f"no part of the body is named for the bones {sorted({name for name in bones if motion.region_of(name, REGIONS, PAIRED) == 'other'})}")
    # Points that lie in one place in the skin the refits start from are one place in all four.
    place, count, corners, index = joined(base.stored(skins["body"]), faces)
    if len(index) != len(faces):
        fail(f"{len(faces) - len(index)} triangles of the skin have two corners in one place")

    def measured(keys=MEASURED, bones_too=True):
        """Each of these animals as the rig draws it now. The artist's comes first."""
        found = {}
        for key in keys:
            points = base.drawn(skins[key])
            pairs = crossing(points, place, count, corners, index)
            found[key] = {"points": points, "pairs": pairs, "volume_m3": wrap.enclosed(points, faces), "seams_open_m": motion.opened(points, place)}
            if found[key]["seams_open_m"] > TOGETHER:
                fail(f"points of '{TITLES[key]}' that lie in one place at rest are {found[key]['seams_open_m'] * 1000:.2f} mm apart")
            lines = motion.layered(points, faces, STEP)
            if lines["open"] or abs(lines["whole"] / found[key]["volume_m3"] - 1) > AGREE:
                fail(
                    f"lines sent through the skin of '{TITLES[key]}' find it to hold {lines['whole']:.4f} m3 and the sum {found[key]['volume_m3']:.4f}, "
                    f"with {lines['open']} of {lines['lines']} lines left inside it"
                )
            found[key]["twice_m3"], found[key]["inside_out_m3"] = lines["again"], lines["inside_out"]
            found[key]["lowest_m"] = float(points[:, 2].min())
            if key != "original":
                found[key]["not_in_original"] = motion.fresh(pairs, found["original"]["pairs"])
                if bones_too and key in hulls:
                    found[key]["bones"] = covered(points, polygons, hulls[key])
        return found

    def crossing_of(one):
        out = {"pairs": len(one["pairs"]), "triangles": motion.touched(one["pairs"]), "kinds": motion.kinds(one["pairs"], owner, names)}
        if "not_in_original" in one:
            out["not_in_original"] = one["not_in_original"]
        return out

    # At rest, where the refits were fitted. The fifth refit's numbers describe three of these skins.
    for one in rigs.values():
        base.at_rest(one)
    scene.frame_set(0)
    bpy.context.view_layer.update()
    still = measured(MEASURED + AT_REST_ONLY)
    at_rest_only = {}
    for key in AT_REST_ONLY:
        at_rest_only[key] = {"volume_m3": still[key]["volume_m3"], "twice_m3": still[key]["twice_m3"], "inside_out_m3": still[key]["inside_out_m3"], "crossing": crossing_of(still[key])}
        print(
            f"motion: at rest only · {key} · holds {still[key]['volume_m3']:.3f} m3, {still[key]['twice_m3'] * 1000:.1f} litres of it twice · crosses itself in {len(still[key]['pairs'])} pairs, "
            f"{still[key]['not_in_original']} of them not the artist's · " + " · ".join(f"{kind} {many}" for kind, many in list(at_rest_only[key]["crossing"]["kinds"].items())[:4])
        )
    at_rest = {}
    for key in MEASURED:
        at_rest[key] = {"volume_m3": still[key]["volume_m3"], "twice_m3": still[key]["twice_m3"], "inside_out_m3": still[key]["inside_out_m3"], "crossing": crossing_of(still[key])}
        if key == "original":
            continue
        at_rest[key]["bones"] = still[key]["bones"]
        saved = told["skin_volume_m3"][SKIN_AS[key]]
        if abs(still[key]["volume_m3"] / saved - 1) > base.VERIFY:
            fail(f"at rest the skin of '{TITLES[key]}' holds {still[key]['volume_m3']:.4f} m3, the fifth refit's numbers say {saved}")
        for region, found in still[key]["bones"].items():
            was = told["bones"][BONES_AS[key]][region]
            if abs(found["outside_share"] - was["outside_share"]) > 0.02 or abs(found["farthest_outside_m"] - was["farthest_outside_m"]) > 1e-3:
                fail(f"at rest the {region} hulls of '{TITLES[key]}' are not covered as the fifth refit's numbers say")
        print(
            f"motion: at rest · {key} · holds {still[key]['volume_m3']:.3f} m3, {still[key]['twice_m3'] * 1000:.1f} litres of it twice · crosses itself in {len(still[key]['pairs'])} pairs, "
            f"{still[key]['not_in_original']} of them not the artist's · " + " · ".join(f"{kind} {many}" for kind, many in list(at_rest[key]["crossing"]["kinds"].items())[:4])
        )
    print(
        f"motion: at rest · original · holds {still['original']['volume_m3']:.3f} m3, {still['original']['twice_m3'] * 1000:.1f} litres of it twice · "
        f"crosses itself in {len(still['original']['pairs'])} pairs"
    )

    saved = args.out / "motion.json"
    if args.draw_only:
        # Pictures or the film again, from the numbers already saved: no clip is measured.
        if not saved.exists():
            fail(f"{saved} is missing: there are no saved numbers to draw from")
        kept = json.loads(saved.read_text(encoding="utf-8"))
        wrong = base.differing(base.tidy({"at_rest": at_rest, "at_rest_only": at_rest_only}), {"at_rest": kept["at_rest"], "at_rest_only": kept.get("at_rest_only")})
        if wrong or kept["settings"]["one_frame_in"] != 1:
            fail("the saved numbers are not this study's, every frame of it:\n  " + "\n  ".join(wrong[:10]))
        in_motion = kept["in_motion"]
        worst = {name: in_motion[name]["seat"]["crossing"]["pairs"]["at_most"] for name in base.CLIPS}
        print(f"motion: drawing from {saved.name}, no clip measured")
    else:
        # In motion: every frame of every clip.
        in_motion, by_frame, worst = {}, {}, {}
        for name in base.CLIPS:
            for key in MEASURED:
                base.play(rigs[key], clips[key][name])
            start, end = (round(value) for value in clips["seat"][name].frame_range)
            frames = list(range(start, max(end, start + 1), args.stride))
            series = {
                key: {"volume_m3": [], "twice_m3": [], "inside_out_m3": [], "lowest_m": [], "pairs": [], "triangles": [], "not_in_original": [], "seams_open_m": [], "bones": [], "kinds": []}
                for key in MEASURED
            }
            for frame in frames:
                scene.frame_set(frame)
                found = measured()
                for key in MEASURED:
                    mine, one = series[key], found[key]
                    mine["volume_m3"].append(one["volume_m3"])
                    mine["twice_m3"].append(one["twice_m3"])
                    mine["inside_out_m3"].append(one["inside_out_m3"])
                    mine["lowest_m"].append(one["lowest_m"])
                    mine["pairs"].append(len(one["pairs"]))
                    mine["triangles"].append(motion.touched(one["pairs"]))
                    mine["seams_open_m"].append(one["seams_open_m"])
                    mine["kinds"].append(motion.kinds(one["pairs"], owner, names))
                    if key != "original":
                        mine["not_in_original"].append(one["not_in_original"])
                        mine["bones"].append(one["bones"])
            in_motion[name], by_frame[name] = {}, {"frames": frames}
            for key in MEASURED:
                mine = series[key]
                volume = motion.over(mine["volume_m3"])
                every_kind = sorted({kind for kinds in mine["kinds"] for kind in kinds})
                most = {kind: max(kinds.get(kind, 0) for kinds in mine["kinds"]) for kind in every_kind}
                mean = {kind: sum(kinds.get(kind, 0) for kinds in mine["kinds"]) / len(frames) for kind in every_kind}
                report = {
                    "volume_m3": {**volume, "of_rest": {"least": volume["least"] / at_rest[key]["volume_m3"], "most": volume["most"] / at_rest[key]["volume_m3"]}},
                    "twice_m3": motion.over(mine["twice_m3"]),
                    "inside_out_m3": max(mine["inside_out_m3"]),
                    "crossing": {
                        "pairs": motion.over(mine["pairs"]),
                        "triangles": motion.over(mine["triangles"]),
                        "kinds_most": dict(sorted(most.items(), key=lambda item: (-item[1], item[0]))),
                        "kinds_mean": dict(sorted(mean.items(), key=lambda item: (-item[1], item[0]))),
                    },
                    "seams_open_m": max(mine["seams_open_m"]),
                }
                by_frame[name][key] = {"volume_m3": mine["volume_m3"], "twice_m3": mine["twice_m3"], "pairs": mine["pairs"]}
                if key in ("parts", "seat"):
                    # How far under the second refit's lowest point this skin's lowest point is, frame by frame.
                    report["lowest_under_second_m"] = motion.over([theirs - own for theirs, own in zip(series["body"]["lowest_m"], mine["lowest_m"], strict=True)])
                if key != "original":
                    report["crossing"]["not_in_original"] = motion.over(mine["not_in_original"])
                    by_frame[name][key]["not_in_original"] = mine["not_in_original"]
                    report["bones"] = {}
                    for region in mine["bones"][0]:
                        share = motion.over([found[region]["outside_share"] for found in mine["bones"]])
                        far = motion.over([found[region]["farthest_outside_m"] for found in mine["bones"]])
                        report["bones"][region] = {
                            "outside_share": {"at_rest": at_rest[key]["bones"][region]["outside_share"], "most": share["most"], "mean": share["mean"], "at_most": share["at_most"]},
                            "farthest_outside_m": {"at_rest": at_rest[key]["bones"][region]["farthest_outside_m"], "most": far["most"], "mean": far["mean"], "at_most": far["at_most"]},
                        }
                in_motion[name][key] = report
                pairs = report["crossing"]["pairs"]
                print(
                    f"motion: {name} · {key} · {len(frames)} frames · holds {volume['least']:.3f} to {volume['most']:.3f} m3, "
                    f"up to {report['twice_m3']['most'] * 1000:.1f} litres of it twice · "
                    f"crosses itself in {pairs['least']:.0f} to {pairs['most']:.0f} pairs, {pairs['mean']:.0f} on average, most at frame {frames[pairs['at_most']]}"
                    + (f" · {report['crossing']['not_in_original']['mean']:.0f} on average not the artist's" if key != "original" else "")
                )
            # Frame numbers, not places in the list, where one frame in several was measured.
            for key in MEASURED:
                for found in (
                    in_motion[name][key]["volume_m3"],
                    in_motion[name][key]["twice_m3"],
                    *([in_motion[name][key]["lowest_under_second_m"]] if "lowest_under_second_m" in in_motion[name][key] else []),
                    *(in_motion[name][key]["crossing"][what] for what in ("pairs", "triangles", "not_in_original") if what in in_motion[name][key]["crossing"]),
                ):
                    found["at_most"] = frames[found["at_most"]]
                for region in in_motion[name][key].get("bones", {}).values():
                    for found in region.values():
                        found["at_most"] = frames[found["at_most"]]
            worst[name] = in_motion[name]["seat"]["crossing"]["pairs"]["at_most"]
            grown = {
                region: found["farthest_outside_m"]["most"] - found["farthest_outside_m"]["at_rest"] for region, found in in_motion[name]["seat"]["bones"].items()
            }
            print(f"motion: {name} · seat · bones farther out than at rest by, m · " + " · ".join(f"{region} {by:.3f}" for region, by in sorted(grown.items(), key=lambda item: -item[1])[:5]))

        numbers = {
            "about": {
                "units": "metres and cubic metres, at the second refit's scale. Frames are counted from the start of each clip",
                "animals": "original is the artist's animal, at the size the first refit set it. body is the second refit's: the published skeleton's lengths, narrowed, its feet replanted. parts is the fourth refit's and seat the fifth's: the second refit's skin with their shape keys at their fitted values. All four are the fifth refit's study's own and none is changed. The original plays the artist's clips and the other three the second refit's",
                "skin": "all four skins are the same triangles held by the same bones. points is how many points the skin keeps, places how many once points that lie in one place are counted as one, triangles how many triangles",
                "crossing": "where a skin passes through itself. Blender's tree of the skin's triangles gives every pair of triangles that cross, as its 3D Print Toolbox uses it. Points in one place are counted as one first, so triangles that meet along a seam are neighbours. Two triangles with no corner in common are a pair wherever they meet. Two with one corner in common are a pair where the square of the length of what else they share is more than epsilon_m2. Two with an edge in common are never a pair, so a fold of two neighbours flat onto each other is not seen. pairs is how many pairs, triangles how many triangles are in some pair, not_in_original how many pairs are not pairs of the artist's animal at the same frame of the same clip",
                "twice_m3": "the space a skin holds more than once, counted once for each further time. Straight lines step_m apart are sent through the skin from side to side, and a line is in such space after it has entered the skin twice and not left it. volume_m3 counts this space once for each time, as every refit's fitting did. inside_out_m3 is the space the skin is turned inside out round, at its most in any frame. The run fails if what the lines find a skin to hold differs from volume_m3 by more than agree of it, or if any line is left inside the skin",
                "kinds": "each pair named by the parts of the body that hold its two triangles most, by the table in settings: one name where both are of one part. The parts in paired come in a left and a right. A part's side is left out, so a left thigh with the trunk and a right thigh with the trunk are one kind. A pair with a triangle on each side of the body is a kind of its own, marked left with right: a limb through its fellow, not through itself",
                "at_rest": "each animal with no clip and no pose, where the refits were fitted. bones is as the fifth refit reports it",
                "at_rest_only": "two more of the study's animals, measured at rest and in no clip: lengths is the first refit's, the published skeleton's lengths with no width changed, and wrap is the third's. They say which step first made a skin pass through itself",
                "in_motion": "over every frame of each clip. least, most and mean are over the frames and at_most is the first frame of the most. of_rest is the volume as a share of the same animal's at rest. kinds_most is the most pairs of each kind in any one frame and kinds_mean the mean over the frames",
                "bones": "by region, the largest share of a published hull's corners outside the skin and the farthest any reaches, by the second refit's test, with the hulls riding on the rig's bones. Not measured for the original, whose hulls were never fitted to it",
                "lowest_under_second_m": "how far the lowest point of a skin is under the lowest point of the second refit's skin in the same frame of the same clip: the second refit replanted the feet, and the later refits changed the skin and not the rig. Above it where less than nothing",
            "seams_open_m": "the farthest that points which lie in one place at rest come from each other's middle in any frame. The run fails above a tenth of a millimetre",
                "by_frame": "frames is the frames measured. For each animal: the volume, the space held twice, the pairs, and the pairs not the artist's, frame by frame",
            },
            "version": VERSION,
            "source": {
                "study_of": told["version"],
                "numbers_of_that": str(args.numbers.resolve().relative_to(ROOT)),
                "numbers_sha256": hashlib.sha256(args.numbers.read_bytes()).hexdigest(),
                "model_sha256": told["source"]["model_sha256"],
                "skeleton": told["source"]["skeleton"],
            },
            "animals": {key: TITLES[key] for key in MEASURED},
            "animals_at_rest_only": {key: TITLES[key] for key in AT_REST_ONLY},
            "metres_for_one_file_unit": scale,
            "settings": {"epsilon_m2": EPSILON, "step_m": STEP, "agree": AGREE, "together_m": TOGETHER, "one_frame_in": args.stride, "regions": {region: list(starts) for region, starts in REGIONS.items()}, "paired": list(PAIRED)},
            "skin": {"points": len(shares), "places": count, "triangles": len(faces)},
            "clips": {name: {"frames_measured": len(by_frame[name]["frames"]), "length": float(clips["seat"][name].frame_range[1] - clips["seat"][name].frame_range[0])} for name in base.CLIPS},
            "at_rest": at_rest,
            "at_rest_only": at_rest_only,
            "in_motion": in_motion,
            "by_frame": by_frame,
        }
        numbers = base.tidy(numbers)
        if args.verify:
            wrong = base.differing(numbers, json.loads(saved.read_text(encoding="utf-8")))
            if wrong:
                fail("the numbers differ from the saved ones:\n  " + "\n  ".join(wrong[:20]))
            print(f"motion: the numbers agree with {saved.name}")
            if args.no_views and not args.film:
                return
        else:
            args.out.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
            # The chart is drawn from the numbers as they are saved, so it cannot say anything else.
            saved.with_suffix(".svg").write_text(chart.figure(numbers), encoding="utf-8")

    # A studio of this study's own. Everything but the three animals drawn is put away.
    marks_group = bpy.data.collections.new("Marks · motion")
    scene.collection.children.link(marks_group)
    for group in scene.collection.children:
        group.hide_render = group not in (*(groups[key] for key in DRAWN), marks_group)
    base.CREDIT = CREDIT
    studio_group = bpy.data.collections.new("Studio · motion")
    scene.collection.children.link(studio_group)
    reach = np.concatenate([still[key]["points"][:, 1] for key in DRAWN])
    wide = float(reach.max() - reach.min()) / 0.92
    middle_y = float(reach.max() + reach.min()) / 2
    studio = base.Studio(scene, wide, (0.0, middle_y, 0.18 * wide), studio_group)
    studio.credit.data.body = CREDIT
    hip = base.head_of(rig, f"{second.THIGH}.L") * scale
    shoulder = base.head_of(rig, "DEF-upperarm.L") * scale
    quarter = {"round_": math.radians(-38), "tilt": base.TILT}
    behind = {"zoom": 11.5 / wide, "focus": (0.0, float(hip[1]) + 0.3, float(hip[2]) - 0.8), "round_": math.radians(118), "tilt": math.radians(24)}
    hips = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]) + 0.5, float(hip[2]) - 0.3)}
    chest = {"zoom": 4.6 / wide, "focus": (0.0, float(shoulder[1]) - 0.3, float(shoulder[2]) + 0.1), "round_": math.radians(-50), "tilt": base.TILT / 2}
    high = wide * base.HEIGHT / base.WIDTH
    sheet = bpy.data.meshes.new("Plate · motion")
    sheet.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet.materials.append(bpy.data.materials.new("Plate · motion"))
    sheet.materials[0].diffuse_color = second.PLATE
    plate = bpy.data.objects.new("View · plate", sheet)
    studio_group.objects.link(plate)
    plate.parent, plate.color = studio.overlay, second.PLATE
    plate.location = (-wide / 2, high / 2 - 0.066 * wide, -1.01)
    foot = bpy.data.objects.new("View · plate at the foot", sheet)
    studio_group.objects.link(foot)
    foot.parent, foot.color = studio.overlay, second.PLATE
    foot.location, foot.scale = (-wide / 2, -high / 2, -1.01), (wide, 0.066 * wide, 1.0)
    floors = [thing for key in DRAWN for thing in groups[key].objects if thing.name.startswith("Floor")]
    painted = {key: [thing for thing in groups[key].objects if thing.type == "MESH" and thing not in floors] for key in DRAWN}
    marks = {}

    def show(key, ghost=False, floor=True, near=False):
        """One animal alone: painted, or as a ghost with the triangles that cross marked."""
        plate.hide_render = not near
        foot.hide_render = not (near and key == DRAWN[-1])
        plate.scale = ((0.04 + 0.0118 * len(TITLES[key])) * wide, 0.066 * wide, 1.0)
        for other in DRAWN:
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
        studio.caption.hide_render = studio.credit.hide_render = key != DRAWN[-1]

    def pose(name, time):
        """Every animal at one moment of a clip, or at rest where no clip is named."""
        for key in MEASURED:
            if name is None:
                base.at_rest(rigs[key])
            else:
                base.play(rigs[key], clips[key][name])
        base.moment(scene, time)
        bpy.context.view_layer.update()

    def marked():
        """The triangles of each drawn animal that cross another of its own, as it stands now, to be drawn in the ghost of it."""
        for thing in marks.values():
            bpy.data.objects.remove(thing)
        marks.clear()
        counted = {}
        for key in DRAWN:
            points = base.drawn(skins[key])
            pairs = crossing(points, place, count, corners, index)
            some = faces[np.unique(pairs)] if len(pairs) else faces[:0]
            mesh = bpy.data.meshes.new(f"Crossing · {key}")
            mesh.from_pydata([tuple(point) for point in points[some].reshape(-1, 3)], [], [tuple(range(3 * at, 3 * at + 3)) for at in range(len(some))])
            marks[key] = bpy.data.objects.new(f"Crossing · {key}", mesh)
            marks_group.objects.link(marks[key])
            marks[key].color = MARK
            counted[key] = len(pairs)
        return counted

    made = args.build
    made.mkdir(parents=True, exist_ok=True)
    if not args.no_views:
        scratch = made / "views"
        scratch.mkdir(parents=True, exist_ok=True)
        # The clip with the frame in which the fifth refit crosses itself most.
        hardest = max(base.CLIPS, key=lambda name: in_motion[name]["seat"]["crossing"]["pairs"]["most"])
        views = [(name.split("_")[1].lower(), name, frame, {}, False, f"{name.split('_')[1]} · frame {frame}") for name, frame in STILLS.items()]
        views += [
            ("attack-quarter", "04_Attack", STILLS["04_Attack"], quarter, False, f"Attack · frame {STILLS['04_Attack']} · from the front and left"),
            ("run-behind", "03_Run", STILLS["03_Run"], behind, False, f"Run · frame {STILLS['03_Run']} · the hips from behind and above"),
            ("crossing-rest", None, 0, {}, True, "At rest · triangles that pass through others, marked"),
            ("crossing-chest", None, 0, chest, True, "At rest · the chest and the arms · triangles that pass through others, marked"),
            ("crossing-hips", None, 0, hips, True, "At rest · the hips · triangles that pass through others, marked"),
            ("crossing-most", hardest, worst[hardest], {}, True, f"{hardest.split('_')[1]} · frame {worst[hardest]}, where the fifth refit crosses itself most"),
            ("crossing-most-quarter", hardest, worst[hardest], quarter, True, f"{hardest.split('_')[1]} · frame {worst[hardest]} · from the front and left"),
        ]
        for label, name, frame, angle, ghost, caption in views:
            pose(name, frame)
            if ghost:
                marked()
            studio.caption.data.body = caption
            rows = []
            for key in DRAWN:
                show(key, ghost, near="zoom" in angle)
                studio.look(stands[key], **angle)
                rows.append(scratch / f"{label}-{key}.png")
                studio.draw(rows[-1])
            base.stacked(rows, (scratch if args.verify else args.out) / f"{label}.webp")
        print(f"motion: {len(views)} pictures")

    if args.film:
        film(args, studio, show, pose, marked, stands, {name: float(clips["seat"][name].frame_range[1]) for name in base.CLIPS}, quarter, behind, made)


def film(args, studio, show, pose, marked, stands, lengths, quarter, behind, made, drawn=DRAWN, called=MOVIE, scenes=None):
    """All four clips, the animals in `drawn` one above another, as frames and an MP4 for a phone, `called` so.

    Another study says what it shows in `scenes`: for each, its caption,
    the clip, how many loops of it, the way it is looked at, and whether
    the animals are ghosts with their crossings marked.
    """
    out = made / "film"

    def times(name, loops):
        """Moments of a clip for whole loops of it, a frame apart. A clip need not be a whole number of frames long."""
        return [float(own % lengths[name]) for own in range(round(loops * lengths[name]))]

    if scenes is None:
        scenes = [
            ("Idle", "01_Idle", 1, {}, False),
            ("Walk", "02_Walk", 2, {}, False),
            ("Run", "03_Run", 4, {}, False),
            ("Attack", "04_Attack", 1, {}, False),
            ("Attack · from the front and left", "04_Attack", 1, quarter, False),
            ("Run · the hips from behind and above", "03_Run", 4, behind, False),
            ("Attack · triangles that pass through others, marked", "04_Attack", 1, {}, True),
        ]
    # What is drawn: caption, clip, moment of it, the way it is looked at, and whether as a ghost with its crossings marked.
    steps = [(caption, name, time, angle, ghost) for caption, name, loops, angle, ghost in scenes for time in times(name, loops)]
    kept = steps[:: args.every]
    frames = {key: out / key for key in drawn}
    if not args.no_frames:
        for folder in frames.values():
            folder.mkdir(parents=True, exist_ok=True)
    done = {}
    for count, (caption, name, time, angle, ghost) in enumerate(kept, start=1):
        same = (name, round(time, 4), tuple(sorted((key, str(value)) for key, value in angle.items())), ghost)
        pose(name, time)
        if ghost and same not in done and not args.no_frames:
            marked()
        studio.caption.data.body = caption
        for key in drawn:
            if args.no_frames:
                continue
            path = frames[key] / f"{count:04d}.png"
            if same in done:
                # A second time round a loop is the first time's pictures.
                shutil.copyfile(frames[key] / f"{done[same]:04d}.png", path)
                continue
            show(key, ghost, near="zoom" in angle)
            studio.look(stands[key], **angle)
            studio.draw(path)
        done.setdefault(same, count)
    seconds = len(steps) / base.FPS
    if args.no_frames:
        print(f"motion: film set up and not drawn: {len(kept)} frames, {seconds:.1f} seconds")
        return
    movie = out / called
    feeds = []
    for key in drawn:
        feeds += ["-framerate", f"{base.FPS}/{args.every}", "-i", str(frames[key] / "%04d.png")]
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y", *feeds,
            "-filter_complex", f"{''.join(f'[{at}:v]' for at in range(len(drawn)))}vstack=inputs={len(drawn)}",
            "-frames:v", str(len(kept)),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "21",
            str(movie),
        ],
        check=True,
    )  # fmt: skip
    print(f"motion: film {movie} · {len(kept)} frames, {seconds:.1f} seconds")


if __name__ == "__main__":
    main()
