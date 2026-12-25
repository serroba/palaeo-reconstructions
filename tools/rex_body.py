"""Fit a copy of the licensed adult's widths to one published skeleton and replant its feet.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_body.py -- --hulls build/tyrannosaurus-rex/refit-v1/hulls.npz

`rex_refit.py` gave a copy of the adult the skeleton's lengths. That copy is
built again here, unchanged, as the control. A third animal starts from the
same lengths and is changed in two more ways.

Widths. The hips and the shoulders are brought sideways to the distance the
skeleton has between them. The trunk is narrowed towards the width at
which the solid the body study draws round its bones still just lies
inside the animal's outline from above: the published hull, widened to the
volume estimated from it. The tail and the base of the neck are narrowed
with it, and the neck goes on narrowing to the width of the head. Their
depth is left alone. The skin round each shoulder goes inward with its
joint.

Girths. Each segment of a limb above the foot and the hand is a tube of
skin between two joints. It is made evenly thinner or thicker until the
skin holds the volume estimated from its bones, with one factor for both
sides.

Bones. Neither the trunk nor a segment is narrowed so far that the skin
covers the published hull of the trunk or of a fitted segment worse than
it did before anything was narrowed. Where a width or a volume asks for
more than that the bones win, and the numbers say by how much it is missed.
`--factors` says whose estimate: the published mix of factors by region,
living birds' or living crocodilians'. The head, the hands and the toes
keep the size their lengths give them.

Feet. In each clip every foot is put back where the artist had it, under
the narrower hips and as far above the ground as its new size makes it.
The metatarsus and the toes keep the artist's angles. The pelvis is set at
the height that leaves each leg as nearly as straight as it was, and the
thigh and the shank are turned to meet at a knee that bends the way it
did. Nothing else is turned.

The master is opened and never saved. The study goes under `build/` with
the three animals in metres, each with its clips. The run fails if a
fitted length, width or volume misses what it was fitted to, if the stored
skin is not what the rig draws at rest, if a foot's lowest point is not as
high as the original's at every key, or if a bone outside the legs was turned.

`--verify` compares the numbers with the saved ones and writes nothing
beside the review page. Without `--hulls` the width of the trunk's bones
and the girths the bones held are read from the saved numbers, and no
bones are set on the rigs. `--no-views` draws no pictures. `--film` draws
the walk and a turn for a phone and needs ffmpeg; `--every 6` draws one
frame in six and `--no-frames` sets every frame up without drawing any.
"""

import argparse
import hashlib
import itertools
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_body_maths as body
import refit_maths as maths
import rex_refit as base

VERSION = "refit-v2"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
ESTIMATE = ROOT / "docs" / "body-volume" / "tyrannosaurus" / "results.json"
PRESETS = ROOT / "docs" / "body-volume" / "results.json"
# The published mix of factors by region, as MuSkeMo ships it: birds' for the
# neck, shank, metatarsus and foot, the non-avian sauropsids' for the tail and
# the mean of the two for the rest.
MIXED = "Macaulay 2023 Mixed (Bird and Non-Avian Sauropsid)"
GROUPS = ("mixed", "bird", "crocodilian")
KEYS = ("original", "lengths", "body")
TITLES = {
    "original": "As the artist made it",
    "lengths": "Lengths refitted to one published skeleton",
    "body": "Lengths and widths refitted, feet replanted",
}
CREDIT = (
    "Model by AnimalAnimator.com, CC BY 4.0, lengths and widths changed here · bone"
    " hulls adapted from Dempsey (2025), CC BY 4.0 · not reviewed by a specialist"
)
SIDEWAYS = np.array([1.0, 0.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])
# The trunk's bones, by the start of their names. Their skin is narrowed about the middle of the back.
TRUNK = ("DEF-pelvis", "DEF-spine")
# A shoulder blade. Its skin is the skin round the shoulder and goes inward with the joint.
BLADE = "DEF-scapula"
# A limb segment fitted by volume: the estimate's name for it and the name
# of its length. Its skin is a tube round the line between two joints.
FITTED = {"Thigh": "thigh", "Shank": "shank", "MT": "metatarsus", "Humeral": "upper_arm", "Forearm": "forearm"}
# The region of the skeleton whose hull the trunk's skin has to cover.
TORSO = "Torso"
# The joint of the skeleton at which each fitted segment's hull begins.
JOINT = {"Thigh": "hip", "Shank": "knee", "MT": "ankle", "Humeral": "shoulder", "Forearm": "elbow"}
# Skin that follows these bones is the thigh's as well: they shape its ends.
THIGH_TOO = ("DEF-hip_helper", "DEF-knee_helper")
# Read and not fitted: the rig's bones do not start where the dataset's regions do.
READ = {"Neck": base.NECK, "Tail": base.TAIL}
# Skin left out of the animal's outline from above, where it is set against the trunk's bones.
ARMS = ("DEF-upperarm", "DEF-forearm", "DEF-hand", "DEF-finger")
# How many places between the hips and the shoulders the outline is read at.
STATIONS = 16
# Skin that is compared from side to side, by the bones it follows.
MIRRORED = {
    "foot": ("DEF-toe.", "DEF-metatarsus"),
    "below_knee": ("DEF-toe.", "DEF-metatarsus", "DEF-shin"),
    "hand": ("DEF-hand", "DEF-finger"),
    "arm": ("DEF-hand", "DEF-finger", "DEF-forearm", "DEF-upperarm"),
}
# The sole of a foot: the toes and the pad under the end of the metatarsus.
SOLE = ("DEF-toe.", "DEF-metatarsus")
THIGH, SHIN, FOOT = "DEF-thigh", "DEF-shin", "DEF-metatarsus"
TOE_BASE = base.LONG_TOE[0]
# Bones the leg solve turns, by the start of their names. A knee helper rides the thigh.
SOLVED = (THIGH, SHIN, "DEF-knee_helper")
# A fitted width may miss its target by this share, and a fitted volume by this.
WIDE, HOLDS = 0.002, 0.005
# Regions with one on each side.
PAIRED = ("Humeral", "Forearm", "Hand", "Thigh", "Shank", "MT", "Pes")
# How many times the search for the thinnest girth that holds a segment's bones is halved.
HALVINGS = 14
# Thinning a segment may leave its bones this many metres farther out of the
# skin, or this much more of them outside it, and no more.
FARTHER, MORE = 0.005, 0.02
# A girth counts as held by the bones when they ask for this share more than the volume does.
HELD = 1e-3
# How many times the widths are corrected for every fitted measure to settle.
ROUNDS_TO_FIT = 30
# How many times the legs are solved for a foot's lowest point to settle on the original's.
ROUNDS = 5
# File units. How far up or down the pelvis may be moved to suit the legs.
RISE = 0.08
GROUND = (0.62, 0.64, 0.66, 1.0)
# The paper put behind a title that lies over the animal.
PLATE = (*base.PAPER, 1.0)


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--skeleton", type=Path, default=base.REVIEW / "skeleton.json")
    parser.add_argument("--lengths", type=Path, default=base.REVIEW / "refit.json", help="the first refit's numbers")
    parser.add_argument("--estimate", type=Path, default=ESTIMATE, help="the body estimate's numbers")
    parser.add_argument("--presets", type=Path, default=PRESETS, help="the published factors, as the body-volume study saved them")
    parser.add_argument("--factors", choices=GROUPS, default=GROUPS[0], help="whose volumes the tubes are fitted to")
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
    raise SystemExit(f"body: {message}")


# --- widths -----------------------------------------------------------------


def triangles(mesh):
    """Every face of a mesh as a fan of triangles, wound as the face is."""
    found = []
    for face in mesh.polygons:
        corners = list(face.vertices)
        found += [(corners[0], b, c) for b, c in itertools.pairwise(corners[1:])]
    return np.array(found, dtype=np.int64)


def ways(rig, bones):
    """The line each bone's stretch runs along: to the next joint, or along the bone itself."""
    found = {
        name: base.tail_of(rig, name) - base.head_of(rig, name) for name in bones
    }
    for side in base.SIDES:
        for own, following in base.LIMB.values():
            found[f"{own}.{side}"] = base.head_of(rig, f"{following}.{side}") - base.head_of(rig, f"{own}.{side}")
    for name, following in zip(base.NECK, (*base.NECK[1:], base.HEAD), strict=True):
        found[name] = base.head_of(rig, following) - base.head_of(rig, name)
    for name, following in zip(base.TAIL, base.TAIL[1:], strict=False):
        found[name] = base.head_of(rig, following) - base.head_of(rig, name)
    return found


def targets(estimate, presets, scale):
    """What each set of factors asks of the trunk and of every fitted segment, in file units.

    Also the hull of each region's bones and each set's volumes by region,
    in cubic metres. No region is taken to hold less than its hull.
    """
    hulls = {name: region["each_piece"] for name, region in estimate["regions"].items()}
    mixed = presets["muskemo"]["rederived"][MIXED]
    asked = {MIXED: {name: hulls[name] * mixed[name]["shipped"] for name in hulls}}
    for group in GROUPS[1:]:
        asked[group] = estimate["estimates"][group]["median_ratio"]["each_piece"]["regions"]
    volumes = {
        group: {name: max(asked[source][name], hulls[name]) for name in hulls}
        for group, source in zip(GROUPS, asked, strict=True)
    }
    found = {
        group: {
            # How many times wider than its bones' hull the trunk's solid is drawn.
            "trunk": body.widened(hulls["Torso"], volumes[group]["Torso"]),
            # Both sides together.
            **{name: 2 * volumes[group][name] / scale**3 for name in FITTED},
        }
        for group in GROUPS
    }
    return found, hulls, volumes


def profile(placed, where):
    """How far from the middle the trunk's bone hull reaches, seen from above, at each station.

    `placed` are the hulls set on a rig. The stations run from the hips to
    the shoulders. In file units.
    """
    torso = [hull for hull in placed if hull["name"].startswith("Torso")]
    if not torso:
        fail("no hull of the trunk's bones was placed")
    hip, shoulder = float(where["hip"][1]), float(where["shoulder"][1])
    return [
        max(body.reach(hull["points"], hull["faces"], hip + part * (shoulder - hip)) for hull in torso)
        for part in STATIONED
    ]


STATIONED = [(own + 0.5) / STATIONS for own in range(STATIONS)]


class Widths:
    """The first refit's plan with the joints brought in and the skin made thinner."""

    def __init__(self, rig, skin, first, found, skeleton, scale, hull_half):
        self.first, self.found = first, found
        self.bones, self.place, self.parents = first["bones"], first["place"], first["parents"]
        self.pivots = first["pivots"]
        self.way = ways(rig, self.bones)
        self.points = base.stored(skin)
        self.shares = base.weights(skin, self.bones)
        self.faces = triangles(skin.data)
        self.held = self.shares[self.faces].sum(axis=1) / 3
        self.owner = self.held.argmax(axis=1)
        self.hull_half = np.array(hull_half)
        self.farther = FARTHER / scale
        arms = [at for name, at in self.place.items() if name.startswith(ARMS)]
        self.outline = self.faces[~np.isin(self.owner, arms)]
        # How much closer sideways the hips and the shoulders come.
        hips = [base.head_of(rig, f"{THIGH}.{side}") for side in base.SIDES]
        arms = [base.head_of(rig, f"DEF-upperarm.{side}") for side in base.SIDES]
        self.closer = {
            "hips": body.spaced(skeleton["widths"]["hip_apart"] / scale, hips[0] - hips[1]),
            "shoulders": body.spaced(skeleton["widths"]["shoulder_apart"] / scale, arms[0] - arms[1]),
        }
        # Every bone between an upper arm and the midline carries it inward.
        self.inward = {}
        for side in base.SIDES:
            bone = rig.data.bones[f"DEF-upperarm.{side}"].parent
            while bone is not None and not self.inward.get(bone.name):
                self.inward[bone.name] = True
                if abs(bone.head_local[0]) < base.SAME:
                    break
                bone = bone.parent
        if abs(base.head_of(rig, base.PELVIS)[0]) > base.SAME:
            fail("the pelvis's joint is not on the midline")
        # Each fitted segment on each side: its bone, the joint it ends at and the bones whose skin is its own.
        self.segments = {}
        for region, part in FITTED.items():
            own, following = base.LIMB[part]
            self.segments[region] = [
                (
                    self.place[f"{own}.{side}"],
                    self.place[f"{following}.{side}"],
                    [
                        at
                        for name, at in self.place.items()
                        if name.endswith(f".{side}") and name.startswith((own, *(THIGH_TOO if region == "Thigh" else ())))
                    ],
                )
                for side in base.SIDES
            ]
    def made(self, factors):
        """The plan for some factors: where every joint goes and how its skin is shaped."""
        first, found, place = self.first, self.found, self.place
        carries = np.array(first["stretches"])
        shapes = np.array(first["stretches"])
        narrow = factors["trunk"]
        # A neck bone carries the next joint by its length alone.
        for name in base.NECK:
            carries[place[name]] = maths.stretch(self.way[name], found["neck"])
        carries[place[base.PELVIS]] = np.diag([self.closer["hips"], 1.0, 1.0])
        for name in self.inward:
            carries[place[name]] = np.diag([self.closer["shoulders"], 1.0, 1.0])
        for name, at in place.items():
            if name.startswith(TRUNK):
                shapes[at] = np.diag([narrow, 1.0, 1.0])
            if name.startswith(BLADE):
                # The skin round a shoulder goes inward with the joint it covers.
                shapes[at] = carries[at]
        for region, part in FITTED.items():
            for side in base.SIDES:
                own = f"{base.LIMB[part][0]}.{side}"
                shapes[place[own]] = maths.stretch(self.way[own], found[f"{part}.{side}"], factors[region])
        # The neck is as narrow as the trunk where it leaves it and as the head
        # where it meets it. Its depth keeps the taper the first refit gave it.
        sideways = [narrow + (found["head"] - narrow) * (own + 0.5) / len(base.NECK) for own in range(len(base.NECK))]
        for name, across, deep in zip(base.NECK, sideways, first["girths"], strict=True):
            shapes[place[name]] = body.shaped(self.way[name], SIDEWAYS, found["neck"], across, deep)
        # The tail is narrowed with the trunk it leaves and keeps its depth.
        for name in base.TAIL:
            shapes[place[name]] = body.shaped(self.way[name], SIDEWAYS, found["tail"], narrow)
        moved = maths.carried(self.parents, self.pivots, carries)
        skin_pivots, skin_moved = np.array(self.pivots), np.array(moved)
        for name, at in place.items():
            if name.startswith(THIGH_TOO):
                thigh = place[f"{THIGH}.{base.side_of(name)}"]
                shapes[at], skin_pivots[at], skin_moved[at] = shapes[thigh], self.pivots[thigh], moved[thigh]
        return {
            **first,
            "stretches": carries,
            "shapes": shapes,
            "moved": moved,
            "skin_pivots": skin_pivots,
            "skin_moved": skin_moved,
        }

    def skin(self, plan):
        return maths.skinned(self.points, self.shares, plan["skin_pivots"], plan["skin_moved"], plan["shapes"])

    def stations(self, plan):
        """Where along the body the outline is read: from the hips to the shoulders."""
        hip, shoulder = (
            float(np.mean([plan["moved"][self.place[f"{bone}.{side}"]][1] for side in base.SIDES]))
            for bone in (THIGH, "DEF-upperarm")
        )
        return [hip + part * (shoulder - hip) for part in STATIONED]

    def half_widths(self, plan, points=None):
        """How far from the middle the animal's outline from above reaches at each station."""
        points = self.skin(plan) if points is None else points
        return np.array([body.reach(points, self.outline, at) for at in self.stations(plan)])

    def measured(self, plan):
        """How well the outline holds the trunk's bones, and what every segment holds, in file units."""
        points, moved = self.skin(plan), plan["moved"]
        found = {"trunk": float((self.half_widths(plan, points) / self.hull_half).min())}
        for region, sides in self.segments.items():
            found[region] = 0.0
            for own, following, mine in sides:
                way, long = self.way[self.bones[own]], float(np.linalg.norm(moved[following] - moved[own]))
                faces = self.faces[np.isin(self.owner, mine)]
                faces = faces[body.between(points, faces, moved[own], way, long)]
                found[region] += body.under(points, faces, moved[own], way)
        for region, chain in READ.items():
            found[region] = 0.0
            for name in chain:
                own = self.place[name]
                faces = self.faces[self.owner == own]
                found[region] += body.under(points, faces, moved[own], self.way[name])
        return found

    def seated(self, plan, skeleton, pieces, scale):
        """The published hull of each fitted segment set on a plan's joints: its corners, by side.

        As `rex_refit.placements` sets them on a rig: the top of the hull on
        the segment's first joint and its length along the line to the next.
        The skeleton gives the right limbs and the left are their mirror image.
        """
        joints = {name: np.array(at, dtype=float) for name, at in skeleton["joints"].items()}
        moved, place = plan["moved"], self.place
        found = {}
        for region, part in FITTED.items():
            own, following = base.LIMB[part]
            found[region] = {}
            for side in base.SIDES:
                flip = np.array([1.0, 1.0, -1.0]) if side == "L" else np.ones(3)
                top = moved[place[f"{own}.{side}"]]
                turn = base.turned(np.array([0.0, -1.0, 0.0]), moved[place[f"{following}.{side}"]] - top, base.RIGHT)
                found[region][side] = np.vstack(
                    [top + (hull * flip - joints[JOINT[region]] * flip) @ turn.T / scale for hull, _ in pieces[region]]
                )
        return found

    def cover(self, plan, seats):
        """How far the bones of each segment stand outside the skin a plan gives, and what share of them does, by side."""
        tree = BVHTree.FromPolygons(self.skin(plan).tolist(), self.faces.tolist())
        found = {}
        for region, sides in seats.items():
            found[region] = {}
            for side, corners in sides.items():
                out = base.proud(tree, corners)
                found[region][side] = (float(out.max()), float((out > 0).mean()))
        return found

    def mirrored(self, plan):
        """For each part compared from side to side: its skin's area on the left over the right."""
        points = self.skin(plan)
        a, b, c = (points[self.faces[:, corner]] for corner in range(3))
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        found = {}
        for name, starts in MIRRORED.items():
            sides = []
            for side in base.SIDES:
                mine = [at for bone, at in self.place.items() if bone.startswith(starts) and bone.endswith(f".{side}")]
                sides.append(float(area[self.held[:, mine].sum(axis=1) >= 0.5].sum()))
            found[name] = sides[0] / sides[1]
        return found

    def fit(self, wanted, seats=None, held=None):
        """The factors that bring the trunk's outline and every fitted segment to what is wanted.

        The trunk is narrowed until its outline just holds the solid round
        its bones, and a segment until it holds its estimate, but neither
        farther than the skin still covers the bones of the trunk and of
        every fitted segment as well as before anything was narrowed:
        `FARTHER` and `MORE` say how much worse is let pass. With the hulls
        in `seats` those factors are found here. The trunk is narrowed
        first and then the segments from the hip and the shoulder outward,
        each as far as the bones allow with those before it as they end and
        those after it not yet narrowed. Without the hulls, the factors the
        bones held are taken from `held`, as an earlier run found them.
        """
        asked = {name: wanted[name] for name in ("trunk", *FITTED)}
        power = {name: 2.0 if name in FITTED else 1.0 for name in asked}

        def around(kept):
            """Everything not kept by the bones, fitted to what is wanted round what is."""
            free = {name: value for name, value in asked.items() if name not in kept}
            fitted, _ = body.fitted(lambda trial: self.measured(self.made({**trial, **kept})), free, power, ROUNDS_TO_FIT)
            return {**fitted, **kept}

        def unthinned(factors):
            return {name: max(1.0, value) for name, value in factors.items()}

        def uncovered(factors):
            """How much worse some factors' skin covers the bones of the trunk or a segment, against what is let pass."""
            now = self.cover(self.made(factors), seats)
            return max(
                body.worse([now[region][side] for side in sides], [before[region][side] for side in sides], self.farther, MORE)
                for region, sides in seats.items()
            )

        by_volume = around({})
        before, thin = None, None
        if seats:
            before = self.cover(self.made(unthinned(by_volume)), seats)
            thin = self.cover(self.made(by_volume), seats)
            held, factors = {}, by_volume
            while True:
                trial, newly = {**unthinned(factors), **held}, {}
                for region in asked:
                    if region in held:
                        continue
                    trial[region] = body.thinnest(
                        lambda girth, region=region, trial=trial: uncovered({**trial, region: girth}),
                        factors[region],
                        trial[region],
                        1.0,
                        HALVINGS,
                    )
                    if trial[region] > factors[region] * (1 + HELD):
                        newly[region] = trial[region]
                if not newly:
                    break
                held.update(newly)
                factors = around(held)
            # The factors were found one at a time. Together they are checked once more, a little less strictly.
            if uncovered(factors) > 1.2:
                fail("the fitted skin covers its bones worse than is let pass")
        else:
            factors = around(held)
        found = self.measured(self.made(factors))
        for name, value in asked.items():
            gap = found[name] / value - 1
            if (gap < -HOLDS) if name in held else abs(gap) > (HOLDS if name in FITTED else WIDE):
                fail(f"the {name} is {gap:+.2%} off what it was fitted to")
        return factors, found, {"asked": asked, "by_volume": by_volume, "held": held, "before": before, "thin": thin}


# --- feet -------------------------------------------------------------------


def rest_of(rig, name):
    return np.array(rig.data.bones[name].matrix_local, dtype=float)


def turn_of(matrix):
    """The turn in a 4 by 4, with any scaling taken out."""
    turn = np.array(matrix, dtype=float)[:3, :3]
    return turn / np.linalg.norm(turn, axis=0)


def keyed(curves, path, count):
    found = sorted((curve for curve in curves if curve.data_path == path), key=lambda curve: curve.array_index)
    if len(found) != count:
        fail(f"{path} has {len(found)} curves, not {count}")
    return found


def rekey(curve, times, values):
    """Replace a curve's keys with one at each time, joined by straight lines."""
    curve.keyframe_points.clear()
    curve.keyframe_points.add(len(times))
    for key, time, value in zip(curve.keyframe_points, times, values, strict=True):
        key.co = (time, value)
        key.interpolation = "LINEAR"
    curve.update()


def replanted(scene, original, changed, clip, even, feet):
    """A copy of a clip in which the changed animal's feet are where the original's are.

    `feet` marks each side's foot on the skin. Returns the copy and what
    the solve did, in file units and degrees.
    """
    rig_a, rig_b = original[0], changed[0]
    for rig in (rig_a, rig_b):
        if not np.allclose(np.array(rig.matrix_world), np.eye(4), atol=1e-9):
            fail(f"{rig.name} is not standing where its own space begins")
    copy, pelvis = base.resized(clip, even, "body")
    curves = base.curves_of(copy)
    first, last = clip.frame_range
    whole = list(range(math.ceil(first), math.floor(last) + 1))
    times = sorted({round(float(key.co[0]), 6) for key in pelvis[0].keyframe_points} | {float(frame) for frame in whole})
    base.play(rig_a, clip)
    base.play(rig_b, copy)
    legs = {
        side: {
            "bones": [f"{name}.{side}" for name in (THIGH, SHIN, FOOT)],
            "toe": f"{TOE_BASE}.{side}",
        }
        for side in base.SIDES
    }
    for leg in legs.values():
        thigh, shin, foot = leg["bones"]
        rests = [rest_of(rig_b, name) for name in (base.PELVIS, thigh, shin, foot)]
        # Each bone's rest against the rest of the bone it hangs from.
        leg["hangs"] = [np.linalg.inv(a) @ b for a, b in itertools.pairwise(rests)]
        # The way to the next joint, in each bone's own axes.
        leg["reach"] = [
            turn_of(rest).T @ (base.head_of(rig_b, following) - base.head_of(rig_b, own))
            for rest, own, following in zip(rests[1:], leg["bones"], (shin, foot, leg["toe"]), strict=True)
        ]
        leg["first"], leg["second"] = (float(np.linalg.norm(reach)) for reach in leg["reach"][:2])
        # A foot goes sideways by as much as its hip did at rest.
        leg["inward"] = float(base.head_of(rig_b, thigh)[0] - base.head_of(rig_a, thigh)[0])
        leg["was"] = sum(
            float(np.linalg.norm(base.head_of(rig_a, following) - base.head_of(rig_a, own)))
            for own, following in ((thigh, shin), (shin, foot))
        )
        if rig_b.data.bones[thigh].parent.name != base.PELVIS:
            fail(f"{thigh} does not hang from {base.PELVIS}")

    # Read both animals at every time before any key is changed.
    read = []
    for time in times:
        base.moment(scene, time)
        now = {
            "pelvis": np.array(rig_b.pose.bones[base.PELVIS].matrix, dtype=float),
            "place": [curve.evaluate(time) for curve in pelvis],
        }
        skin = base.drawn(original[1])
        for side, leg in legs.items():
            poses = [rig_a.pose.bones[name] for name in leg["bones"]]
            now[side] = {
                "turns": [turn_of(pose.matrix) for pose in poses],
                "joints": [np.array(pose.head, dtype=float) for pose in poses],
                "toe": np.array(rig_a.pose.bones[leg["toe"]].head, dtype=float),
                "low": float(skin[feet[side], 2].min()),
            }
        read.append(now)
    ground = min(now[side]["low"] for now in read for side in legs)

    # One file unit straight up, in the axes the pelvis's place is keyed in.
    up = np.linalg.inv(np.array(rig_b.matrix_world.to_3x3()) @ base.axes_of(rig_b, base.PELVIS))[:, 2]

    def solved(lower):
        """Every key of the pelvis and the legs, with each foot's joint `lower` than first reckoned."""
        places, turns = [], {side: [[], [], []] for side in legs}
        told = {"rise": [], "straightest": 0.0, "held_back": 0, "thigh_turned": 0.0, "shank_turned": 0.0}
        for at, now in enumerate(read):
            hips, ankles, wanted, lengths, held = [], [], [], [], {}
            for side, leg in legs.items():
                was = now[side]
                hip_a, _knee_a, ankle_a = was["joints"]
                hip = (now["pelvis"] @ leg["hangs"][0])[:3, 3]
                # The foot goes where it was, under the narrower hips. A smaller
                # foot's joint is nearer the ground than the original's.
                toe = np.array(
                    [
                        was["toe"][0] + leg["inward"],
                        was["toe"][1],
                        was["low"] + even[leg["toe"]] * (was["toe"][2] - was["low"]) - lower[side][at],
                    ]
                )
                ankle = toe - was["turns"][2] @ leg["reach"][2]
                held[side] = (hip, ankle)
                hips.append(hip)
                ankles.append(ankle)
                lengths.append(leg["first"] + leg["second"])
                wanted.append(float(np.linalg.norm(ankle_a - hip_a)) / leg["was"])
            rise = body.level(np.array(hips), np.array(ankles), lengths, wanted, UP, RISE)
            told["rise"].append(rise)
            places.append([value + rise * float(up[axis]) for axis, value in enumerate(now["place"])])
            for side, leg in legs.items():
                was = now[side]
                hip, ankle = held[side]
                hip = hip + rise * UP
                hip_a, knee_a, ankle_a = was["joints"]
                line = body.unit(ankle_a - hip_a)
                pole = (knee_a - hip_a) - float(np.dot(knee_a - hip_a, line)) * line
                share = body.straightness(hip, ankle, leg["first"], leg["second"])
                told["straightest"] = max(told["straightest"], share)
                told["held_back"] += share > body.STRAIGHTEST - 1e-9
                knee = body.bent(hip, ankle, leg["first"], leg["second"], pole)
                thigh = body.swing(was["turns"][0] @ leg["reach"][0], knee - hip) @ was["turns"][0]
                shin = body.swing(was["turns"][1] @ leg["reach"][1], ankle - knee) @ was["turns"][1]
                foot = was["turns"][2]
                for name, new, old in (("thigh_turned", thigh, was["turns"][0]), ("shank_turned", shin, was["turns"][1])):
                    cosine = float(np.clip((np.trace(new @ old.T) - 1) / 2, -1.0, 1.0))
                    told[name] = max(told[name], math.degrees(math.acos(cosine)))
                # Each bone's own turn is what is left once the bone it hangs from has turned.
                above = turn_of(now["pelvis"])
                for bone, (new, hang) in enumerate(zip((thigh, shin, foot), leg["hangs"], strict=True)):
                    turns[side][bone].append((above @ turn_of(hang)).T @ new)
                    above = new
        return places, turns, told

    def keyed_in(places, turns):
        for curve, column in zip(pelvis, zip(*places, strict=True), strict=True):
            rekey(curve, times, column)
        for side, leg in legs.items():
            for name, listed in zip(leg["bones"], turns[side], strict=True):
                found = keyed(curves, f'pose.bones["{name}"].rotation_quaternion', 4)
                values, before = [], None
                for turn in listed:
                    now = np.array(Matrix(turn.tolist()).to_quaternion())
                    # A turn and its negative are one turn. Keep to the side the last key was on.
                    if before is not None and float(np.dot(now, before)) < 0:
                        now = -now
                    values.append(now)
                    before = now
                for curve, column in zip(found, zip(*values, strict=True), strict=True):
                    rekey(curve, times, [float(value) for value in column])

    def hanging():
        """How far above the original's each foot's lowest point is, at every key."""
        found = {side: [] for side in legs}
        for time, now in zip(times, read, strict=True):
            base.moment(scene, time)
            skin = base.drawn(changed[1])
            for side in legs:
                found[side].append(float(skin[feet[side], 2].min()) - now[side]["low"])
        return found

    # The toes do not all hang from one joint, so a foot that is rolled on
    # to them is not quite a small copy of the original's. Solve, see how far
    # each foot's lowest point is from the original's, and solve again.
    lower = {side: [0.0] * len(times) for side in legs}
    for _ in range(ROUNDS):
        places, turns, told = solved(lower)
        keyed_in(places, turns)
        left = hanging()
        worst = max(abs(gap) for gaps in left.values() for gap in gaps)
        if worst <= base.ON_THE_GROUND:
            break
        lower = {side: [a + b for a, b in zip(lower[side], left[side], strict=True)] for side in legs}
    else:
        fail(f"in {clip.name} a foot's lowest point stays {worst:.2e} file units from the original's")
    told.update({"ground": ground, "feet_from_the_originals": worst, "times": len(times)})
    return copy, told


def unturned(scene, original, changed, frame):
    """The largest difference between the two rigs' bone axes at one frame, outside the solved legs."""
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    worst = 0.0
    for bone in original[0].pose.bones:
        if bone.name.startswith(SOLVED):
            continue
        a = turn_of(bone.matrix)
        b = turn_of(changed[0].pose.bones[bone.name].matrix)
        worst = max(worst, float(np.abs(a - b).max()))
    return worst


# --- the run ----------------------------------------------------------------


def main():
    args = arguments()
    skeleton = json.loads(args.skeleton.read_text(encoding="utf-8"))
    lengths = json.loads(args.lengths.read_text(encoding="utf-8"))
    estimate = json.loads(args.estimate.read_text(encoding="utf-8"))
    wanted = skeleton["lengths"]
    bpy.ops.wm.open_mainfile(filepath=str(base.MASTER), use_scripts=False)
    scene = bpy.context.scene
    rig, skin = bpy.data.objects[base.RIG], bpy.data.objects[base.SKIN]
    original = [rig, skin] + [
        thing for thing in bpy.data.objects if thing.parent == rig and thing is not skin
    ]
    for thing in bpy.data.objects:
        if thing not in original:
            # A helper the artist left in the file.
            thing.hide_render = True
    clips = [bpy.data.actions[name] for name in base.CLIPS]
    base.at_rest(rig)
    bones = base.ordered(rig)
    shares = base.weights(skin, bones)

    before, where_before = base.measure(rig, skin, bones, shares)
    found = maths.factors(before, wanted)
    scale = found["scale"]
    if abs(scale / lengths["metres_for_one_file_unit"] - 1) > base.VERIFY:
        fail(f"{args.lengths.name} was made at another scale")
    # The head keeps the size the first refit gave it.
    found["head"] = lengths["factor"]["head"]
    # The first refit gave each side a factor of its own. The rig's joints are
    # not mirror images, though its skin is, so that left one side's toes
    # smaller than the other's. Here both sides take the factor of their mean.
    evenly = dict(found)
    for name in found:
        part, _, side = name.partition(".")
        if side in base.SIDES:
            evenly[name] = body.shared([before[f"{part}.{each}"] for each in base.SIDES], wanted[part], scale)

    families = {"original": original, "lengths": base.copy_of(original, scene), "body": base.copy_of(original, scene)}
    first = base.plan(families["lengths"][0], found)
    base.refit(families["lengths"], first)

    measured, where = {"original": before}, {"original": where_before}
    measured["lengths"], where["lengths"] = base.measure(families["lengths"][0], families["lengths"][1], bones, shares)

    # How wide the trunk's bones are, seen from above, from the hips to the shoulders.
    saved = args.out / "refit.json"
    pieces = base.pieces_of(args.hulls) if args.hulls else None
    if pieces:
        placed = base.placements(families["lengths"][0], where["lengths"], skeleton, pieces, scale)
        hull_half = profile(placed, where["lengths"])
    elif saved.exists():
        hull_half = [width / scale for width in json.loads(saved.read_text(encoding="utf-8"))["trunk"]["bones_half_width_m"]]
    else:
        fail("the trunk's bones are needed: give --hulls")

    presets = json.loads(args.presets.read_text(encoding="utf-8"))
    asked, hulls_m3, estimated = targets(estimate, presets, scale)
    widths = Widths(rig, skin, base.plan(families["body"][0], evenly), evenly, skeleton, scale, hull_half)
    seats, earlier = None, None
    if pieces:
        seats = widths.seated(widths.made(dict.fromkeys(("trunk", *FITTED), 1.0)), skeleton, pieces, scale)
        # The trunk's hull lies between the middles of the hips and of the shoulders, which stay where they are.
        seats = {TORSO: {"middle": np.vstack([hull["points"] for hull in placed if hull["name"].startswith(TORSO)])}, **seats}
    else:
        earlier = json.loads(saved.read_text(encoding="utf-8"))["held_by_the_bones"]
    factors, _, sought = widths.fit(asked[args.factors], seats, earlier)
    second = widths.made(factors)
    base.refit(families["body"], second)
    measured["body"], where["body"] = base.measure(families["body"][0], families["body"][1], bones, shares)
    for key in KEYS[1:]:
        after = {name: measured[key][name] for name in ("trunk", "neck", "tail", *found) if name in measured[key]}
        if key == "body":
            # Each part's two sides together are the skeleton's length.
            sided = {maths.part_of(name) for name in after if "." in name}
            after = {name: length for name, length in after.items() if "." not in name}
            after.update({part: float(np.mean([measured[key][f"{part}.{side}"] for side in base.SIDES])) for part in sided})
        missed = maths.off(after, wanted, scale)
        worst = max(missed, key=lambda name: abs(missed[name]))
        if abs(missed[worst]) > base.CLOSE:
            fail(f"the {worst} of the {key} animal is {missed[worst]:+.2%} off the skeleton's")
        drift = float(np.abs(base.drawn(families[key][1]) - base.stored(families[key][1])).max())
        if drift > base.SAME:
            fail(f"the {key} skin moves {drift:.2e} file units when the rig draws it at rest")
    for name in ("hip_apart", "shoulder_apart"):
        gap = measured["body"][name] * scale / skeleton["widths"][name] - 1
        if abs(gap) > WIDE:
            fail(f"the {name} is {gap:+.2%} off the skeleton's")
    print(
        f"body: one file unit is {scale:.3f} m; hips {measured['body']['hip_apart'] * scale:.3f} m and"
        f" shoulders {measured['body']['shoulder_apart'] * scale:.3f} m apart; trunk"
        f" {factors['trunk']:.3f} times as wide, {measured['body']['trunk_width'] * scale:.2f} m"
    )
    print("body: girths " + ", ".join(f"{name} {factors[name]:.3f}" for name in FITTED))
    if sought["held"]:
        print(
            "body: held by their bones short of what was asked: "
            + ", ".join(f"{name} (asked {sought['by_volume'][name]:.3f})" for name in sought["held"])
        )

    # What each tube holds on each animal, and the whole skin.
    plans = {"original": None, "lengths": {**first, "shapes": first["stretches"], "skin_pivots": first["pivots"], "skin_moved": first["moved"]}, "body": second}
    tubes, volumes, sides, outlines = {}, {}, {}, {}
    for key in KEYS:
        thing = families[key][1]
        volumes[key] = base.volume(thing, base.stored(thing)) * scale**3
        if plans[key] is None:
            same = np.repeat(np.eye(3)[None], len(bones), axis=0)
            plans[key] = {"moved": widths.pivots, "skin_pivots": widths.pivots, "skin_moved": widths.pivots, "shapes": same}
        held = widths.measured(plans[key])
        # One side of a paired region: half of what the two hold together.
        tubes[key] = {name: held[name] * scale**3 / (2 if name in PAIRED else 1) for name in (*FITTED, *READ)}
        sides[key] = widths.mirrored(plans[key])
        outlines[key] = [float(width) * scale for width in widths.half_widths(plans[key])]
        if abs(float(np.abs(widths.skin(plans[key]) - base.stored(thing)).max())) > base.SAME:
            fail(f"the {key} animal's skin is not what its plan gives")
    print(
        "body: the skin holds "
        + ", ".join(f"{volumes[key]:.1f} m³ ({key})" for key in KEYS)
        + f"; fitted to the {args.factors} estimate"
    )

    groups = {}
    for key in KEYS:
        groups[key] = bpy.data.collections.new(TITLES[key])
        scene.collection.children.link(groups[key])
        for thing in families[key]:
            for held in list(thing.users_collection):
                held.objects.unlink(thing)
            groups[key].objects.link(thing)

    # The published bones, set on every rig while it is at rest.
    bones_report, hulls, covered = {}, {}, None
    if pieces:
        for key in KEYS:
            group = bpy.data.collections.new(f"Bones · published hulls · {key}")
            scene.collection.children.link(group)
            hulls[key], report = base.bones_on(families[key], where[key], skeleton, pieces, scale, group, bones, shares)
            bones_report[key] = {"by_region": base.summary(report), "by_hull": report}
            far = max(report, key=lambda name: report[name]["farthest_outside_m"])
            print(f"body: bones on the {key} animal: farthest outside the skin is {far}, {report[far]['farthest_outside_m']:.2f} m")
        # The hulls the girths were held by are the hulls that were set on the rig.
        after = widths.cover(second, seats)
        for region, by_side in after.items():
            far = max(found[0] for found in by_side.values())
            drawn = max(report[name]["farthest_outside_m"] for name in report if name.split()[0] == region)
            if abs(far * scale - drawn) > 1e-3:
                fail(f"the {region}'s bones stand {far * scale:.4f} m out as fitted and {drawn:.4f} m as set on the rig")

        def told(found):
            return {side: {"farthest_outside_m": far * scale, "outside_share": share} for side, (far, share) in found.items()}

        covered = {
            region: {
                "before_narrowing": told(sought["before"][region]),
                "narrowed_as_asked": told(sought["thin"][region]),
                "as_fitted": told(after[region]),
            }
            for region in seats
        }

    # Clips for the two changed animals.
    feet = {side: base.owned(bones, shares, SOLE, f".{side}") for side in base.SIDES}
    ground, played, legs = {key: {} for key in KEYS[1:]}, {key: {} for key in KEYS[1:]}, {}
    for clip in clips:
        copy, _ = base.grounded(scene, original, families["lengths"], clip, first["even"])
        played["lengths"][clip.name] = copy
        copy, told = replanted(scene, original, families["body"], clip, second["even"], feet)
        played["body"][clip.name] = copy
        middle = round(sum(clip.frame_range) / 2)
        for key in KEYS[1:]:
            base.play(original[0], clip)
            base.play(families[key][0], played[key][clip.name])
            low_a, low_b, hanging = base.footing(scene, original, families[key], clip, feet)
            ground[key][clip.name] = {
                "lowest_points_apart_m": maths.followed(low_a, low_b) * scale,
                "planted_foot_left_hanging_m": hanging * scale,
            }
        turned = unturned(scene, original, families["body"], middle)
        if turned > base.SAME:
            fail(f"in {clip.name} a bone outside the legs is turned {turned:.1e} from the original's")
        legs[clip.name] = {
            "pelvis_raised_m": {"least": min(told["rise"]) * scale, "most": max(told["rise"]) * scale},
            "straightest_leg": told["straightest"],
            "times_a_leg_was_held_back": int(told["held_back"]),
            "thigh_turned_deg": told["thigh_turned"],
            "shank_turned_deg": told["shank_turned"],
            "feet_lowest_points_from_the_originals_m": told["feet_from_the_originals"] * scale,
            "ground_m": told["ground"] * scale,
        }
        print(
            f"body: {clip.name}: a planted foot hangs {ground['lengths'][clip.name]['planted_foot_left_hanging_m'] * 100:.1f} cm"
            f" with lengths alone, {ground['body'][clip.name]['planted_foot_left_hanging_m'] * 100:.1f} cm replanted;"
            f" thigh turned up to {told['thigh_turned']:.1f}°, shank {told['shank_turned']:.1f}°;"
            f" straightest leg {told['straightest']:.3f}"
        )

    # The three animals in metres, side by side, on a floor.
    stands = {}
    level = min(found["ground_m"] for found in legs.values())
    for key, x in zip(KEYS, (-2 * base.APART, 0.0, 2 * base.APART), strict=True):
        stand = bpy.data.objects.new(f"Stand · {key}", None)
        groups[key].objects.link(stand)
        stand.location, stand.scale = (x, 0.0, 0.0), (scale,) * 3
        families[key][0].parent = stand
        stands[key] = Vector((x, 0.0, 0.0))
    reach = [base.stored(families[key][1])[:, 1] * scale for key in KEYS]
    fore_most = min(float(ys.min()) for ys in reach)
    aft_most = max(float(ys.max()) for ys in reach)
    floors = []
    slab = bpy.data.meshes.new("Floor")
    half, thick = (aft_most - fore_most) * 0.6, 0.012
    middle_y = (fore_most + aft_most) / 2
    slab.from_pydata(
        [(x, middle_y + y, level - z) for x in (-1.6, 1.6) for y in (-half, half) for z in (0.0, thick)],
        [],
        [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)],
    )
    for key in KEYS:
        floor = bpy.data.objects.new(f"Floor · {key}", slab)
        groups[key].objects.link(floor)
        floor.location, floor.color = stands[key], GROUND
        floors.append(floor)
    idle, walk = clips[0], clips[1]
    base.play(original[0], idle)
    for key in KEYS[1:]:
        base.play(families[key][0], played[key][idle.name])
    scene.frame_start, scene.frame_end = (round(v) for v in idle.frame_range)
    scene.frame_set(0)
    bpy.context.view_layer.update()

    listed = [name for name in before if name not in ("neck_bones", "neck_before", "tail_bones", "tail_before")]
    numbers = {
        "about": {
            "units": "metres and cubic metres, at the scale that makes the model's trunk as long as the skeleton's",
            "animals": "original is the artist's. lengths is the first refit, built again unchanged. body has the same lengths with one factor for both sides, its widths fitted and its feet replanted",
            "length_factor": "how many times longer each part of the body animal was made. The first refit gave each side its own factor. The rig's joints are not mirror images inside skin that is, so here both sides take the factor that fits their mean length",
            "skin_left_over_right": "the area of a part's skin on the left over the right, by the bones the skin follows. Near one on the original",
            "fitted_to": "whose volumes the body animal is fitted to. mixed is the published mix of factors by region: birds' for the neck, shank, metatarsus and foot, the non-avian sauropsids' for the tail, the mean of the two for the rest. estimated_m3 gives what each set asks",
            "closer": "how many times as far apart sideways the hip joints and the shoulder joints are, to be as far apart as the skeleton's. The skin that follows a shoulder blade goes inward with the shoulder joint",
            "trunk": "the trunk's skin is narrowed towards the width at which the solid round the trunk's bones still just lies inside the animal's outline from above, and held_by_the_bones says if it stopped short of that. narrowed_by_its_outline_alone is that width. That solid is the published hull of the trunk's bones, made solid_wider times wider to hold the volume estimated from it. narrowed is how many times as wide the skin of the pelvis and the spine was made, and the tail's and the base of the neck's with it. at is how far from the hips to the shoulders each place is. The half widths are from the middle of the back, of the bones' hull, of that solid and of each animal's outline without its arms. From the hips to the middle of the trunk the outline is the thighs'. The trunk's depth is the artist's",
            "segments_m3": "what the skin of a limb segment holds between its two joints, measured straight out from the line between them, for one side: half of what the two sides hold together. Each is fitted to the estimate, or to the hull of its own bones where the estimate is smaller. The thigh's includes the skin of the helper bones at its two ends. Neck and tail are read on the skin of the rig's neck and tail bones and are not fitted: those bones do not start where the dataset's regions do. They are narrowed with the trunk",
            "girth": "how many times as thick each fitted segment's skin was made, the same on both sides. girth_by_volume is what makes the skin hold the estimate with nothing held back; a segment in held_by_the_bones was given the girth there instead, and the others were fitted again round it",
            "held_by_the_bones": "the trunk, if it could not be narrowed until its outline holds the solid, and the segments that could not be narrowed to their estimates, each with the least factor it was given. Narrower, and the published hull of the trunk or of some fitted segment would stand farther out of the skin, or more of the hull would, than before anything was narrowed, by more than thinning_may_leave_the_bones. The trunk was narrowed first and then the segments from the hip and the shoulder outward, each with those before it as they end and those after it not yet narrowed",
            "bones_of_fitted_segments": "how far the published hull of the trunk, and on each side of a fitted segment, stands outside the skin and what share of its corners does: before anything is narrowed, with everything narrowed as far as was asked, and as fitted. Read only when the hulls are given",
            "skin_volume_m3": "what the whole closed skin holds",
            "estimated_m3": "each set of factors on the published hulls, by region with one side for the limbs, and for the whole body. No region is taken to hold less than its hull",
            "legs": "in each clip every foot is put back where the artist's is, under the narrower hips, with its lowest point as high as the original's. The metatarsus and toes keep the artist's angles. The pelvis is moved up or down so each leg is as nearly as straight as it was, and the thigh and shank are turned to meet at the knee",
            "times_a_leg_was_held_back": f"keys at which the pelvis came down to keep a leg under {body.STRAIGHTEST} of its full length",
            "planted_foot_left_hanging_m": "the most a foot that the original has on the ground is left above it. A foot is its toes and the pad under the end of its metatarsus",
            "outside_share": "the share of a bone hull's corners that lie outside the skin at rest",
        },
        "version": VERSION,
        "source": {
            "model": str(base.MASTER.relative_to(ROOT)),
            "model_sha256": hashlib.sha256(base.MASTER.read_bytes()).hexdigest(),
            "skeleton": skeleton["source"],
            "skeleton_animal": skeleton["animal"],
            "estimate": str(args.estimate.resolve().relative_to(ROOT)),
            "factors": {
                "file": str(args.presets.resolve().relative_to(ROOT)),
                "preset": MIXED,
                "from": presets["source"]["doi"],
                "as_shipped_in": f"MuSkeMo {presets['muskemo']['version']}",
            },
        },
        "fitted_to": args.factors,
        "metres_for_one_file_unit": scale,
        "skeleton_m": wanted,
        "skeleton_widths_m": skeleton["widths"],
        "measured_m": {key: {name: measured[key][name] * scale for name in listed} for key in KEYS},
        "length_factor": {name: value for name, value in evenly.items() if name != "scale"},
        "skin_left_over_right": sides,
        "closer": widths.closer,
        "trunk": {
            "solid_wider": {group: asked[group]["trunk"] for group in GROUPS},
            "narrowed": factors["trunk"],
            "narrowed_by_its_outline_alone": sought["by_volume"]["trunk"],
            "at": STATIONED,
            "bones_half_width_m": [width * scale for width in hull_half],
            "solid_half_width_m": [width * scale * asked[args.factors]["trunk"] for width in hull_half],
            "outline_half_width_m": outlines,
        },
        "girth": {name: factors[name] for name in FITTED},
        "girth_by_volume": {name: sought["by_volume"][name] for name in FITTED},
        "held_by_the_bones": dict(sought["held"]),
        "thinning_may_leave_the_bones": {"farther_outside_by_m": FARTHER, "more_of_them_outside_by": MORE},
        "bones_of_fitted_segments": covered,
        "segments_wanted_m3": {name: sought["asked"][name] * scale**3 / 2 for name in FITTED},
        "segments_m3": {"hull": {name: hulls_m3[name] for name in (*FITTED, *READ)}, **tubes},
        "skin_volume_m3": volumes,
        "estimated_m3": {
            group: {
                "regions": estimated[group],
                "body": sum((2 if name in PAIRED else 1) * volume for name, volume in estimated[group].items()),
            }
            for group in GROUPS
        },
        "ground": ground,
        "legs": legs,
        "bones": bones_report,
    }
    numbers = base.tidy(numbers)
    if args.verify:
        was = json.loads(saved.read_text(encoding="utf-8"))
        if not args.hulls:
            was["bones"], was["bones_of_fitted_segments"] = numbers["bones"], numbers["bones_of_fitted_segments"]
        wrong = base.differing(numbers, was)
        if wrong:
            fail("the numbers differ from the saved ones:\n  " + "\n  ".join(wrong[:20]))
        print(f"body: the numbers agree with {saved.name}")
        if args.no_views and not args.film:
            return
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")

    # A studio that frames every animal the same way.
    base.CREDIT = CREDIT
    studio_group = bpy.data.collections.new("Studio")
    scene.collection.children.link(studio_group)
    wide = (aft_most - fore_most) / 0.92
    studio = base.Studio(scene, wide, (0.0, middle_y, 0.18 * wide), studio_group)
    studio.credit.data.body = CREDIT
    skins = {key: families[key][1:] for key in KEYS}
    hip_y = float(where["body"]["hip"][1]) * scale
    close = {"zoom": 4.6 / wide, "focus": (0.0, hip_y - 0.25, level + 0.88)}
    shoulder = np.array(where["body"]["shoulder"]) * scale
    arms = {
        "zoom": 3.0 / wide,
        "focus": (0.0, float(shoulder[1]) + 0.1, float(shoulder[2]) - 0.25),
        "round_": math.radians(-38),
        "tilt": base.TILT,
    }
    # Paper behind the title, for a view so close that the animal is under it.
    high = wide * base.HEIGHT / base.WIDTH
    sheet = bpy.data.meshes.new("Plate")
    sheet.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet.materials.append(bpy.data.materials.new("Plate"))
    sheet.materials[0].diffuse_color = PLATE
    plate = bpy.data.objects.new("View · plate", sheet)
    studio_group.objects.link(plate)
    plate.parent, plate.color = studio.overlay, PLATE
    plate.location = (-wide / 2, high / 2 - 0.066 * wide, -1.01)

    def show(key, bones_too, floor=True, near=False):
        """One animal alone: painted, or as a ghost with its bones."""
        plate.hide_render = not near
        plate.scale = ((0.04 + 0.0118 * len(TITLES[key])) * wide, 0.066 * wide, 1.0)
        for other in KEYS:
            groups[other].hide_render = other != key
            for thing in hulls.get(other, []):
                thing.hide_render = not (bones_too and other == key)
        for thing in floors:
            thing.hide_render = not floor
        scene.display.shading.color_type = "OBJECT" if bones_too else "TEXTURE"
        for thing in skins[key]:
            thing.color = base.GHOST if bones_too else (1.0, 1.0, 1.0, 1.0)
        studio.title.data.body = TITLES[key]
        # The stacked picture carries the caption and the credit once, at its foot.
        studio.caption.hide_render = studio.credit.hide_render = key != KEYS[-1]

    def pose(clip, frame):
        base.play(original[0], clip)
        for key in KEYS[1:]:
            base.play(families[key][0], played[key][clip.name])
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
            ("walk", walk, 18, {}, False, "Walking · frame 18"),
            ("feet", walk, 18, close, False, "Walking · frame 18 · the feet and the floor"),
            ("quarter", idle, 0, {"round_": math.radians(-38), "tilt": base.TILT}, False, "Standing · from the front and left"),
            ("arms", idle, 0, arms, False, "Standing · the arms and the chest"),
        ]
        if hulls:
            views += [
                ("side-bones", idle, 0, {}, True, "Published bone hulls set on each rig"),
                ("above-bones", idle, 0, {"above": True}, True, "Published bone hulls · from above"),
                ("front-bones", idle, 0, {"round_": math.radians(-90)}, True, "Published bone hulls · from the front"),
            ]
        for name, clip, frame, angle, bones_too, caption in views:
            pose(clip, frame)
            studio.caption.data.body = caption
            rows = []
            for key in KEYS:
                show(key, bones_too, floor=not angle.get("above"), near="zoom" in angle)
                studio.look(stands[key], **angle)
                rows.append(scratch / f"{name}-{key}.png")
                studio.draw(rows[-1])
            base.stacked(rows, (scratch if args.verify else args.out) / f"{name}.webp")
        print(f"body: {len(views)} pictures")

    if args.film:
        film(args, scene, studio, show, pose, stands, idle, walk, close, bool(hulls), made)

    # Leave the study with every animal showing and painted.
    show(KEYS[-1], False)
    for key, group in groups.items():
        group.hide_render = False
        for thing in hulls.get(key, []):
            thing.hide_render = False
    studio.caption.hide_render = studio.credit.hide_render = False
    pose(idle, 0)
    studio.look(stands[KEYS[1]])
    notes = bpy.data.texts.new("Read me · body")
    notes.write(
        "\n".join(
            [
                "Three copies of the licensed adult, all in metres.",
                f"'{TITLES['original']}' is unchanged.",
                f"'{TITLES['lengths']}' has every segment of its rig made as",
                "long as one published skeleton's and nothing else changed.",
                f"'{TITLES['body']}' also has its hips and shoulders brought",
                "to the skeleton's spacing and its trunk, tail and neck narrowed",
                "towards a solid drawn round the trunk's bones, as far as the skin",
                "still covers the trunk's bones as well as it did. The skin",
                "folds behind each arm where the shoulder came in. Its",
                "thighs, shanks, metatarsi, upper arms and forearms are narrowed",
                f"towards volumes estimated from their bones with the {args.factors}",
                "factors, each only as far as the skin still covers its bones.",
                "Its legs are solved again in every clip so the feet stay where",
                "the artist put them. The volumes are estimates with a wide range.",
                "",
                "The Action Editor holds each clip three times: the artist's, one",
                "ending in 'refit' for the lengths animal and one ending in 'body'.",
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
    kept = {key: (families[key][0].name, families[key][1].name) for key in KEYS}
    long = {key: float(np.ptp(base.stored(bpy.data.objects[names[1]])[:, 1])) for key, names in kept.items()}
    names = [f"{clip.name} · {ending}" for clip in clips for ending in ("refit", "body")]
    path = (made / "adult-body.blend").resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    base.reopened(path, kept, long, len(bones), names, bool(hulls), TITLES)
    print(f"body: study saved as {made / 'adult-body.blend'} and reopened")


def film(args, scene, studio, show, pose, stands, idle, walk, close, with_bones, made, keys=KEYS, name="tyrannosaurus-body.mp4"):
    """The walk, the feet and a turn, the animals in `keys` one above another, as frames and an MP4."""
    out = made / "film"
    loop = round(walk.frame_range[1] - walk.frame_range[0])
    turn = 6 * base.FPS

    def eased(part):
        return part * part * (3 - 2 * part)

    # What is drawn: caption, clip, frame of it, whether bones show, how far round, how close.
    steps = [("Walking", walk, own % loop, False, 0.0, None) for own in range(2 * loop)]
    steps += [("Walking · the feet and the floor", walk, own % loop, False, 0.0, close) for own in range(2 * loop)]
    steps += [("Standing · seen from all round", idle, 0, False, eased(own / (turn - 1)), None) for own in range(turn)]
    if with_bones:
        steps += [("Published bone hulls · seen from all round", idle, 0, True, eased(own / (turn - 1)), None) for own in range(turn)]
    kept = steps[:: args.every]
    frames = {key: out / key for key in keys}
    if not args.no_frames:
        for folder in frames.values():
            folder.mkdir(parents=True, exist_ok=True)
    done = {}
    for count, (caption, clip, frame, bones_too, round_, near) in enumerate(kept, start=1):
        same = (clip.name, frame, bones_too, round(round_, 6), near is None)
        pose(clip, frame)
        studio.caption.data.body = caption
        rise = eased(min(1.0, 4 * round_, 4 * (1 - round_))) if 0 < round_ < 1 else 0.0
        for key in keys:
            if args.no_frames:
                continue
            path = frames[key] / f"{count:04d}.png"
            if same in done:
                # The second time round the walk is the first time's pictures.
                shutil.copyfile(frames[key] / f"{done[same]:04d}.png", path)
                continue
            show(key, bones_too, near=near is not None)
            studio.look(stands[key], round_=2 * math.pi * round_, tilt=base.TILT * rise, **(near or {}))
            studio.draw(path)
        done.setdefault(same, count)
    seconds = len(steps) / base.FPS
    if args.no_frames:
        print(f"body: film set up and not drawn: {len(kept)} frames, {seconds:.1f} seconds")
        return
    movie = out / name
    rate = f"{base.FPS}/{args.every}"
    feeds = []
    for key in keys:
        feeds += ["-framerate", rate, "-i", str(frames[key] / "%04d.png")]
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y", *feeds,
            "-filter_complex", f"{''.join(f'[{at}:v]' for at in range(len(keys)))}vstack=inputs={len(keys)}",
            "-frames:v", str(len(kept)),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "21",
            str(movie),
        ],
        check=True,
    )  # fmt: skip
    print(f"body: film {movie} · {len(kept)} frames, {seconds:.1f} seconds")


if __name__ == "__main__":
    main()
