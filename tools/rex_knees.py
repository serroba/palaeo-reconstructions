"""Turn the refitted adult's knees out beside its body, where a clip draws a knee up into the flank.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_knees.py

`rex_weights.py` left one kind of crossing alone: a knee drawn up against
the flank. Those are two parts of the body that lie apart at rest and
that a pose brings together, and no weight and no shape parts them: in
the attack the bone of the shank comes within a hand's breadth of the
bones of the trunk, and both have flesh on them.

The cause is the second refit. It brought each hip in to the skeleton's
spacing and each foot in with it, and set each knee to bend the way the
artist's did. The legs came in by more than the trunk narrowed, so a
knee that passed the artist's flank meets this one. That is a clip made
for one body played on another, and the remedy is to fit the clip to the
new body: to retarget it (Gleicher 1998), keeping what the body touches
and letting no part of it pass into another (Ho, Komura and Tai 2010;
Villegas and others 2021).

A leg whose hip and ankle are set has one freedom left. Its knee may lie
anywhere on a circle about the line from the hip to the ankle: the
swivel angle of Tolani, Goswami and Badler (2000). Turning the thigh and
the shank as one about that line moves the knee and nothing else. The
hip stays, the ankle stays, the knee keeps its bend, and the foot is
turned back by as much and stays where it was.

This opens the study `rex_weights.py` built and adds one more animal: a
copy of its last one, with its skin, its weights and its shape keys as
they are. In each frame of each clip each knee is turned outward by the
least angle, of those tried, that leaves its leg crossing the body in no
more pairs of triangles than the artist's own animal's leg does in that
frame. Where no angle allowed does that, it takes the one that leaves
fewest. The angles are then eased over the frames so that a knee goes
out and comes back gently and is never short of what its frame needs. No
angle is more than a cap, and the cap is the smallest of CAPS from which
the next larger leaves less than a tenth fewer pairs over all the frames.

Only the clips are changed, and only where a knee is turned: a clip in
which none is turned is not copied, and in one that is, only the thigh's
and the foot's own turns are keyed anew, at the moments they were keyed
before.

How near the bones of a leg come to the bones of the trunk is measured
too, from the published hulls that ride on the rig: where two bones all
but touch, no shape of the skin over them can part what lies between.

The run fails if a foot leaves the ground it stood on, if any bone but a
turned thigh, its shank and its helper moves, if a turned knee does not
keep its bend, or if the seventh refit's skin and the artist's do not
measure here as that refit saved them. A job that holds its thighs also
fails if a turned knee leaves its thigh past the limit in a frame
measured.

What a run starts from and what it calls what it makes is a job
(`refit_knee_job.py`), and the eighth refit's is the default. A later
refit that changes the body gives `main` its own, and the knees are
found again for that body by this search as it stands.

A job may also hold its thighs. Then no knee is turned by an angle that
leaves its thigh farther out sideways from the body than the artist's
own animal ever holds one, in any frame of any clip: the most that
animal does is measured in the run. How far a thigh stands out is the
angle by which the line from its hip to its knee stands out of the plane
across the line through the two hips, and with the hip and the ankle set
it is known for every angle of the knee before any is tried. A frame
then needs the least angle as before, of those the limit leaves it, and
what the easing would give it is cut to the largest of them. A clip is
keyed between whole frames too, so the limit is asked at every half
frame. A job that holds no thigh runs as it ran before there was such a
setting, and saves the numbers it saved.

The study is opened and never saved over. The new one goes under `build/`.
`--verify` compares the numbers with the saved ones and writes nothing
beside the review page. `--no-views` draws no pictures. `--film` draws the
clips for a phone and needs ffmpeg; `--every 6` draws one frame in six
and `--no-frames` sets every frame up without drawing any. `--stride 8`
measures one frame in eight, for a quick look. `--self-test` checks this
tool's arithmetic against Blender's own on a made-up leg and needs no
study.
"""

import argparse
import hashlib
import itertools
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

import refit_knee_chart as drawing
import refit_knee_job as jobs
import refit_knee_maths as knee
import refit_motion_chart as chart
import refit_motion_maths as motion
import refit_weight_maths as weigh
import refit_wrap_maths as wrap
import rex_body as second
import rex_folds as sixth
import rex_motion as moving
import rex_parts as fourth
import rex_refit as base
import rex_weights as seventh
import rex_wrap as third

VERSION = "refit-v8"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
STUDY = seventh.BUILD / "adult-weights.blend"
SEVENTH = seventh.REVIEW / "refit.json"
# The animals drawn one above another, and those measured in every frame. The artist's comes first.
KEYS = ("shared", "knees")
MEASURED = ("original", *KEYS)
TITLES = {
    "original": seventh.TITLES["original"],
    "shared": seventh.TITLES["shared"],
    "knees": "Knees turned out beside the body",
}
BONES = {"shared": seventh.BONES["shared"], "knees": "Bones · published hulls · knees"}
CREDIT = (
    "Model by AnimalAnimator.com, CC BY 4.0, lengths, widths, skin, weights and two clips changed here ·"
    " bone hulls adapted from Dempsey (2025), CC BY 4.0 · not reviewed by a specialist"
)
# What the clips this animal plays are called after, where a knee is turned in them.
ENDING = "knees"
THIGH, SHIN, FOOT = second.THIGH, second.SHIN, second.FOOT
# The bones a turned knee carries, by the start of their names. Every other bone must stay where it was.
CARRIED = (THIGH, SHIN, "DEF-knee_helper")
# The parts of the body, as the motion check names them, that are a leg.
LEG = ("thigh", "shank", "metatarsus", "toes")
LIMBS, BODY, NEAR = seventh.LIMBS, seventh.BODY, seventh.NEAR
# The published hulls whose room is measured, by the first word of their names: a leg's, and the trunk's.
NEAREST = ("Thigh", "Shank")
TRUNK = "Torso"
# Degrees. A knee is tried at every STEP from none to FARTHEST, and CAPS are the most it may be given.
STEP = 2
FARTHEST = 40
CAPS = (8, 16, 24, 32, 40)
# A larger cap is taken only if it leaves at least this share fewer pairs than the one before it.
GAIN = 0.1
# Frames. A knee's angle is eased over this many frames before and after each.
EASE = 3
# What a leg is held to: the artist's own animal's leg in the same frame, or no pair at all.
ALLOWED = {"artist": "no more pairs than the artist's own animal's leg in that frame", "none": "no pair at all"}
# A first and a last key this close are one pose, and their clip comes round.
ROUND = 1e-4
# File units. A bone that is not carried, and a hip and an ankle that are, may be this far from the seventh refit's.
STILL = 1e-5
# Radians. A turned knee's bend may differ from the seventh refit's by this.
BEND = 1e-5
# A count of crossing pairs changes with rounding. One setting played twice may differ by this many over the frames of a clip.
PAIRS = 5
# Degrees. A thigh that is held may stand this far past what it is held to, for rounding.
HOLD_SLACK = 1e-3
# Degrees. The other limits a job that holds its thighs tries, to say what each degree of standing out buys.
HOLDS = (26, 28, 30, 32, 34, 36, 38, 40)
# Other settings, each played through every frame of the clips a knee is turned in, to say what the settings
# above were chosen over. A trial names only what it changes.
TRIALS = {
    "to none at all, no more than 24°": {"allowed": "none", "most": 24},
    "to none at all, no more than 40°": {"allowed": "none", "most": 40},
    "each frame its own angle": {"ease": 0},
    "eased over twice as many frames": {"ease": 2 * EASE},
}
MOVIE = "tyrannosaurus-knees.mp4"
# What the study's own note says, line by line. The braces are filled in when it is written.
NOTE = (
    "Nine copies of the licensed adult, all in metres. The first eight",
    "are the seventh refit's and are unchanged: see 'Read me · shared'.",
    "'{title}' is a copy of the eighth with its",
    "skin, its weights and its shape keys as they are. At rest it is that",
    "animal's skin, point for point.",
    "",
    "What is changed is the clips. Where a clip draws a knee up into the",
    "flank, the thigh and the shank are turned as one about the line from",
    "the hip to the ankle, so that the knee goes outward. The hip and the",
    "ankle stay, the knee keeps its bend and the foot stays where it was.",
    "No knee is turned more than {most}°. The angles are in refit.json.",
    "",
    "This animal plays {plays},",
    "and the clips ending in 'body' for the rest.",
    "",
    "No one has said how far a Tyrannosaurus could hold its knee out.",
    "The angles here are fitted to the triangles of this skin, not to",
    "its joints.",
    "",
    "Model by AnimalAnimator.com, CC BY 4.0. Bone hulls adapted from",
    "Dempsey (2025), Dinosaur Convex Hull Volumes, Figshare 27283401",
    "version 2, CC BY 4.0. No specialist has reviewed this study.",
)


# What the saved numbers say of themselves, by heading. A job that starts from another refit says its own.
ABOUT = {
    "units": "metres, cubic metres and degrees, at the second refit's scale. Frames are counted from the start of each clip",
    "animals": "shared is the seventh refit's animal, unchanged. knees is a copy of it with its skin, its weights and its shape keys as they are, which plays clips of its own where a knee is turned. original is the artist's animal: it is the study's own and is only measured",
    "method": "a leg whose hip and ankle are set has one freedom left: its knee may lie anywhere on a circle about the line from the hip to the ankle. The thigh and the shank are turned as one about that line, outward, away from the other hip. The hip and the ankle stay, the knee keeps its bend, and the foot is turned back by as much and stays where it was",
    "sweep": "for each clip and side, frames is every frame in which the seventh refit's leg crosses a part of the body that lies apart from it at rest, allowed how many such pairs the artist's own animal's leg has in that frame, and left how many this animal's has with its knee turned out by each of angles_deg. A pair is between a limb and the body as the seventh refit tells them, and apart at rest where its two triangles lie near_m or more from each other in the skin at rest",
    "settings": "each frame needs the least of the angles, no more than the cap, that leaves no more pairs than allowed, or else the one that leaves fewest. What a frame is given is what it needs eased: first the most that any frame within ease_frames of it needs, then the mean of that over the same frames, which is never less than the frame needs. caps_tried_deg are the caps tried, and cap_deg is the smallest of them from which the next larger leaves less than gain fewer pairs apart at rest over all the frames, or the one cap asked for",
    "turned": "by clip: whether it comes round to its first frame, which clip this animal plays, and for each side a knee is turned on, over the frames measured: in how many the seventh refit's leg has more pairs apart at rest than the artist's, in how many the knee is turned, what the frames need and are given, in how many the leg still has more than the artist's, the pairs summed for the artist's, the seventh refit's and this animal's leg, how far the knee goes from the seventh refit's, and of how many keys how many were written anew",
    "checks": "bones_apart_m is the most, in any frame measured, that a bone which is not a turned thigh, its shank or its helper, or a turned leg's hip or ankle, lies from the seventh refit's. bend_apart_deg is the most a turned knee's bend differs. foot_skin_apart_m is the most that skin held by a foot's bones alone lies from the seventh refit's. ground is, over each clip, the most this animal's lowest point parts from the seventh refit's and the most a foot that the seventh refit has on the ground is left above it",
    "trials": "other settings, each played through every frame with the knees stood as the setting gives them and nothing keyed. A trial changes what its name says and keeps the rest. Counts are summed over every frame of every clip",
    "at_rest": "moved_m is how far any point of this animal's skin lies from the seventh refit's with no clip and no pose",
    "in_motion": "over every frame of each clip, for the artist's animal, the seventh refit's and this one, as the motion check measures them. This animal is measured standing where the seventh refit's stands, and is moved to a stand of its own afterwards. least, most and mean are over the frames and at_most is the first frame of the most. apart_at_rest_by_part_mean is the pairs between a limb and a part of the body apart from it at rest, by the parts they lie between, a frame. bones_farthest_outside_m is how far a published hull stands out of the skin by the second refit's rays, bones_farthest_surely_outside_m the farthest corner that the winding number of the skin puts outside too, and bones_mistaken the frames in which the rays called a corner outside that lies inside. Blender draws a skin with a little other rounding on each stand and a count of pairs changes with it, so on one stand one pose is counted alike for both",
    "bones_room_m": "how near the bones of a leg come to the bones of the trunk: the least distance from a corner of a published hull of a shank, or of the half of a thigh's towards the knee, to the surface of a hull of the trunk, as the hulls ride on the rig. It is measured for the seventh refit's animal and for this one, frame by frame and for each side. tightest is the leg, of those that meet the body, whose bones come nearest in the seventh refit's animal, and in a trial bones_room_m is the least room that leg is left in any frame of that clip",
    "by_frame": "frames is the frames measured. For all three animals, frame by frame: every pair, the pairs side by side at rest, the pairs apart at rest, those of each leg, and the space held twice. For the seventh refit's animal and this one also the bones' room, and for this animal how far each knee is turned and how far it lies from the seventh refit's",
}


Job = jobs.Job
EIGHTH = Job(
    version=VERSION,
    review=REVIEW,
    build=BUILD,
    study=STUDY,
    numbers=SEVENTH,
    before="shared",
    after="knees",
    titles=TITLES,
    bones=BONES,
    ending=ENDING,
    saved_as="adult-knees.blend",
    chart="knees.svg",
    drawn=drawing.IN_MOTION,
    movie=MOVIE,
    note=NOTE,
    earlier="the seventh refit",
    built_on=seventh.VERSION,
    built_by="just rex-weights",
)
# The refit before, in words, for what this run says as it goes.
WORDS = {"earlier": EIGHTH.earlier}


def worded(text):
    """What is said of the seventh refit, said of whichever refit this run starts from."""
    return text.replace("the seventh refit", WORDS["earlier"])


def say(text):
    print(worded(text))


def arguments(job=EIGHTH):
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=job.study, help="the study this one is built on")
    parser.add_argument("--numbers", type=Path, default=job.numbers, help="the numbers of the refit that built it")
    parser.add_argument("--out", type=Path, default=job.review, help="numbers and pictures")
    parser.add_argument("--build", type=Path, default=job.build, help="the study and film")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="draw one frame of the film in this many")
    parser.add_argument("--no-frames", action="store_true", help="set the film up, draw nothing")
    parser.add_argument("--stride", type=int, default=1, help="measure one frame in this many")
    parser.add_argument("--most", type=int, help="one cap in degrees, in place of the one of CAPS that the pairs left choose")
    parser.add_argument("--ease", type=int, default=EASE, help="frames before and after each over which a knee's angle is eased")
    parser.add_argument("--no-trials", action="store_true", help="leave out the other settings tried")
    parser.add_argument("--self-test", action="store_true", help="check the arithmetic against Blender's own and stop")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def fail(message):
    raise SystemExit(worded(f"knees: {message}"))


# --- a leg, read off a rig and turned ----------------------------------------


def leg_now(rig, side):
    """What one leg's turn is worked out from, as the rig stands now, in the rig's own space."""
    thigh, shin, foot = (rig.pose.bones[f"{name}.{side}"] for name in (THIGH, SHIN, FOOT))
    other = rig.pose.bones[f"{THIGH}.{'R' if side == 'L' else 'L'}"]
    return {
        "hip": np.array(thigh.head, dtype=float),
        "knee": np.array(shin.head, dtype=float),
        "ankle": np.array(foot.head, dtype=float),
        "other_hip": np.array(other.head, dtype=float),
        "thigh": (np.array(thigh.matrix, dtype=float), np.array(thigh.matrix_basis, dtype=float)),
        "foot": (np.array(foot.matrix, dtype=float), np.array(foot.matrix_basis, dtype=float)),
    }


def way_out(leg):
    """Which way about the line from hip to ankle takes this knee away from the other hip."""
    return knee.outward(leg["hip"], leg["ankle"], leg["knee"], leg["hip"] - leg["other_hip"])


def out_of(leg, angle=0.0):
    """How far a leg's thigh stands out sideways from the body, in degrees, with its knee turned outward by an angle in radians."""
    return knee.stands_out(leg["hip"], leg["ankle"], leg["knee"], leg["other_hip"], angle)


def room_of(leg, limit):
    """The largest angle in degrees, of those the search may try, that leaves a leg's thigh no farther out than a limit."""
    return knee.farthest(leg["hip"], leg["ankle"], leg["knee"], leg["other_hip"], limit, FARTHEST)


def bases(leg, angle):
    """The thigh's and the foot's own turns for a knee turned outward by an angle, each as a 4 by 4.

    The thigh is turned about the line from hip to ankle and carries the
    shank. The foot hangs from the shank and is turned back by as much,
    so it stays where it was.
    """
    turn = knee.about(leg["hip"], leg["ankle"], way_out(leg) * angle)
    return leg["thigh"][1] @ knee.own(leg["thigh"][0], turn), leg["foot"][1] @ knee.own(leg["foot"][0], np.linalg.inv(turn))


def posed(rig, side, leg, angle):
    """Stand a rig's leg with its knee turned outward by an angle, until the next frame is set."""
    for name, basis in zip((THIGH, FOOT), bases(leg, angle), strict=True):
        rig.pose.bones[f"{name}.{side}"].matrix_basis = Matrix(basis.tolist())
    bpy.context.view_layer.update()


def bend_of(leg):
    """The angle at a knee between its thigh and its shank."""
    up, down = leg["hip"] - leg["knee"], leg["ankle"] - leg["knee"]
    return math.acos(float(np.clip(np.dot(up, down) / np.linalg.norm(up) / np.linalg.norm(down), -1.0, 1.0)))


def four(basis):
    """The turn in a 4 by 4 as the four numbers a clip keys."""
    return np.array(Matrix(second.turn_of(basis).tolist()).to_quaternion(), dtype=float)


def comes_round(clip):
    """Whether a clip ends in the pose it starts in, so that its last frame is followed by its first."""
    for curve in base.curves_of(clip):
        keys = curve.keyframe_points
        if len(keys) and abs(keys[0].co[1] - keys[-1].co[1]) > ROUND:
            return False
    return True


def turned_in(scene, rig, clip, given, length):
    """Key a clip's thighs and feet anew for knees turned outward, at the moments they were keyed before.

    `given` holds for each side an angle in radians for every whole frame
    of the clip, and `length` is when the clip comes round to its first
    frame, or nothing for a clip that ends. A key at a moment when its
    knee is not turned is left as it is. Returns how many keys there are
    and how many were written anew, for each side.
    """
    curves = base.curves_of(clip)
    base.play(rig, clip)
    told = {}
    for side, angles in given.items():
        if not np.any(angles):
            continue
        found = {name: second.keyed(curves, f'pose.bones["{name}.{side}"].rotation_quaternion', 4) for name in (THIGH, FOOT)}
        times = [float(key.co[0]) for key in found[THIGH][0].keyframe_points]
        for name, group in found.items():
            for curve in group:
                if [float(key.co[0]) for key in curve.keyframe_points] != times:
                    fail(f"in {clip.name} the turns of {name}.{side} are not all keyed at the same moments as the thigh's")
        at = knee.between(angles, times, length)
        was = {name: np.array([[key.co[1] for key in curve.keyframe_points] for curve in group]).T for name, group in found.items()}
        now, ways = {name: values.copy() for name, values in was.items()}, set()
        # Every moment is read before any key is changed.
        for row, (time, angle) in enumerate(zip(times, at, strict=True)):
            if angle <= 0:
                continue
            base.moment(scene, time)
            leg = leg_now(rig, side)
            ways.add(way_out(leg))
            for name, basis in zip((THIGH, FOOT), bases(leg, float(angle)), strict=True):
                turn = four(basis)
                # Four numbers and their negatives are one turn. Keep to the side the key was on.
                now[name][row] = -turn if float(np.dot(turn, was[name][row])) < 0 else turn
        if len(ways) > 1:
            fail(f"in {clip.name} the way out for the knee of side {side} is not the same throughout")
        for name, group in found.items():
            for curve, column in zip(group, now[name].T, strict=True):
                second.rekey(curve, times, [float(value) for value in column])
        told[side] = {"keys": len(times), "keyed_anew": int((at > 0).sum())}
    return told


# --- a check that needs no study --------------------------------------------


def sound(job):
    """Check, with no study, that a job names everything a run will ask it for."""
    wrong = jobs.unsound(job, ABOUT, CAPS[0], () if job is EIGHTH else (EIGHTH,))
    if wrong:
        fail(f"self-test: the job for {job.version} {wrong}")


def self_test(job=None):
    """Turn a made-up leg's knee out and check this tool's arithmetic against Blender's own rig, keys and tree of triangles."""
    for one in (EIGHTH, *(() if job in (None, EIGHTH) else (job,))):
        sound(one)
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

    # Two legs under a pelvis, each a thigh, a shank, a foot and a toe. The knees point forward, towards -y.
    joints = {"hip": (0.4, 0.0, 2.0), "knee": (0.4, -0.5, 1.2), "ankle": (0.4, 0.2, 0.5), "toe": (0.4, -0.1, 0.05), "tip": (0.4, -0.5, 0.05)}
    bones = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", bones)
    group.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    pelvis = bones.edit_bones.new(base.PELVIS)
    pelvis.head, pelvis.tail = (0.0, 0.3, 2.0), (0.0, -0.3, 2.0)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        above = pelvis
        for name, start, end in ((THIGH, "hip", "knee"), (SHIN, "knee", "ankle"), (FOOT, "ankle", "toe"), ("DEF-toe.III.01", "toe", "tip")):
            bone = bones.edit_bones.new(f"{name}.{side}")
            bone.head, bone.tail = ((sign * x, y, z) for x, y, z in (joints[start], joints[end]))
            bone.parent, above = above, bone
        helper = bones.edit_bones.new(f"DEF-knee_helper.{side}")
        helper.head, helper.tail = ((sign * x, y, z) for x, y, z in (joints["knee"], joints["ankle"]))
        helper.parent = bones.edit_bones[f"{THIGH}.{side}"]
    bpy.ops.object.mode_set(mode="OBJECT")
    for bone in rig.pose.bones:
        bone.rotation_mode = "QUATERNION"

    def keyed_clip(name, much=1.0):
        """A clip that swings both legs and bends their knees and ankles, keyed between whole frames as the artist's are."""
        rig.animation_data_create()
        clip = bpy.data.actions.new(name)
        rig.animation_data.action = clip
        moments = sorted({round(0.8 * count, 6) for count in range(11)} | {float(frame) for frame in range(9)})
        for time in moments:
            for side, lead in (("L", 0.0), ("R", 1.3)):
                swing = much * 0.35 * math.sin(0.7 * time + lead)
                for bone, turn in ((THIGH, Matrix.Rotation(swing, 4, "X") @ Matrix.Rotation(0.1 * swing, 4, "Z")), (SHIN, Matrix.Rotation(-0.5 * swing - 0.2, 4, "X")), (FOOT, Matrix.Rotation(0.3 * swing, 4, "X"))):
                    pose = rig.pose.bones[f"{bone}.{side}"]
                    pose.rotation_quaternion = turn.to_quaternion()
                    pose.keyframe_insert("rotation_quaternion", frame=time)
        for curve in base.curves_of(clip):
            for key in curve.keyframe_points:
                key.interpolation = "LINEAR"
            curve.update()
        return clip

    clip = keyed_clip("Made up")
    length = float(clip.frame_range[1])
    frames = list(range(round(length) + 1))

    def standing(frame):
        """Every bone's place at a whole frame, and each leg."""
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        return {bone.name: np.array(bone.matrix, dtype=float) for bone in rig.pose.bones}, {side: leg_now(rig, side) for side in base.SIDES}

    before = {frame: standing(frame) for frame in frames}

    # One leg turned where it stands: the hip and the ankle stay, the foot and its toe stay, the knee keeps its bend and goes out.
    for side in base.SIDES:
        for degrees in (4, 18, 33):
            angle = math.radians(degrees)
            places, legs = standing(3)
            leg = legs[side]
            posed(rig, side, leg, angle)
            after = leg_now(rig, side)
            for joint in ("hip", "ankle"):
                if np.abs(after[joint] - leg[joint]).max() > 1e-6:
                    fail(f"self-test: turning a knee by {degrees}° moved its {joint}")
            for bone in rig.pose.bones:
                carried = bone.name.endswith(f".{side}") and bone.name.startswith(CARRIED)
                if not carried and np.abs(np.array(bone.matrix) - places[bone.name]).max() > 1e-6:
                    fail(f"self-test: turning the knee of side {side} moved {bone.name}")
            if abs(bend_of(after) - bend_of(leg)) > 1e-6:
                fail(f"self-test: a knee turned by {degrees}° did not keep its bend")
            went = float(np.linalg.norm(after["knee"] - leg["knee"]))
            if abs(went - knee.moved(leg["hip"], leg["ankle"], leg["knee"], angle)) > 1e-6:
                fail(f"self-test: a knee turned by {degrees}° went {went:.6f}, not the chord of its circle")
            sideways = (after["knee"] - leg["knee"]) @ (leg["hip"] - leg["other_hip"])
            if sideways <= 0:
                fail(f"self-test: the knee of side {side} was turned towards the other leg")
            # The same turn by Blender's own hand: set where the thigh stands, then put the foot back.
            mine = [np.array(rig.pose.bones[f"{name}.{side}"].matrix_basis, dtype=float) for name in (THIGH, FOOT)]
            scene.frame_set(3)
            thigh, foot = rig.pose.bones[f"{THIGH}.{side}"], rig.pose.bones[f"{FOOT}.{side}"]
            kept = foot.matrix.copy()
            thigh.matrix = Matrix(knee.about(leg["hip"], leg["ankle"], way_out(leg) * angle).tolist()) @ thigh.matrix
            bpy.context.view_layer.update()
            foot.matrix = kept
            bpy.context.view_layer.update()
            for name, own in zip((THIGH, FOOT), mine, strict=True):
                theirs = np.array(rig.pose.bones[f"{name}.{side}"].matrix_basis, dtype=float)
                if np.abs(theirs - own).max() > 1e-5:
                    fail(f"self-test: Blender turns {name}.{side} otherwise than the arithmetic does")
            # A thigh held to a limit: how far out it is foretold to stand is how far out it stands once its knee is turned,
            # and the largest angle a limit leaves brings it to the limit and no farther.
            if abs(out_of(leg, angle) - out_of(after)) > 1e-4:
                fail(f"self-test: with its knee turned by {degrees}° the thigh of side {side} stands {out_of(after):.5f}° out and was foretold {out_of(leg, angle):.5f}°")
            if out_of(after) <= out_of(leg):
                fail(f"self-test: turning the knee of side {side} outward did not take its thigh farther out from the body")
            limit = 0.4 * out_of(leg) + 0.6 * out_of(after)
            fits = room_of(leg, limit)
            if not 0 < fits < degrees:
                fail(f"self-test: a thigh held to {limit:.3f}° is left {fits:.3f}° of a turn of {degrees}° that takes it to {out_of(after):.3f}°")
            scene.frame_set(3)
            posed(rig, side, leg, math.radians(fits))
            if abs(out_of(leg_now(rig, side)) - limit) > 1e-4:
                fail(f"self-test: turned by the {fits:.4f}° a limit of {limit:.4f}° leaves it, the thigh of side {side} stands {out_of(leg_now(rig, side)):.4f}° out")
            if room_of(leg, out_of(leg) - 1.0) != 0 or room_of(leg, 89.0) != FARTHEST:
                fail("self-test: a thigh past its limit is left a turn, or one far within it is not left the farthest tried")

    # A clip keyed anew: the left knee out in some frames, the right in none.
    needed = [0, 0, 6, 14, 0, 0, 0, 0, 0]
    given = {"L": np.radians(knee.eased(needed, 1, False)), "R": np.zeros(len(needed))}
    shin_was = [[key.co[1] for key in curve.keyframe_points] for curve in second.keyed(base.curves_of(clip), f'pose.bones["{SHIN}.L"].rotation_quaternion', 4)]
    right_was = [[tuple(key.co) for key in curve.keyframe_points] for curve in second.keyed(base.curves_of(clip), f'pose.bones["{THIGH}.R"].rotation_quaternion', 4)]
    left_was = [[tuple(key.co) for key in curve.keyframe_points] for curve in second.keyed(base.curves_of(clip), f'pose.bones["{THIGH}.L"].rotation_quaternion', 4)]
    told = turned_in(scene, rig, clip, given, None)
    if set(told) != {"L"} or told["L"]["keys"] != len(left_was[0]) or not 0 < told["L"]["keyed_anew"] < told["L"]["keys"]:
        fail(f"self-test: a clip keyed anew says {told}")
    left_now = [[tuple(key.co) for key in curve.keyframe_points] for curve in second.keyed(base.curves_of(clip), f'pose.bones["{THIGH}.L"].rotation_quaternion', 4)]
    if [[time for time, _ in curve] for curve in left_now] != [[time for time, _ in curve] for curve in left_was]:
        fail("self-test: a clip keyed anew is not keyed at the moments it was")
    at = knee.between(given["L"], [time for time, _ in left_was[0]])
    for row, angle in enumerate(at):
        same = all(now[row] == was[row] for now, was in zip(left_now, left_was, strict=True))
        if (angle <= 0) != same:
            fail("self-test: a key was written anew where its knee is not turned, or left where it is")
    if [[key.co[1] for key in curve.keyframe_points] for curve in second.keyed(base.curves_of(clip), f'pose.bones["{SHIN}.L"].rotation_quaternion', 4)] != shin_was:
        fail("self-test: keying a clip anew changed a shank's own turn")
    if [[tuple(key.co) for key in curve.keyframe_points] for curve in second.keyed(base.curves_of(clip), f'pose.bones["{THIGH}.R"].rotation_quaternion', 4)] != right_was:
        fail("self-test: keying a clip anew changed the leg whose knee is not turned")
    for frame in frames:
        places, legs = before[frame]
        now, now_legs = standing(frame)
        angle = float(given["L"][frame])
        for name, place in places.items():
            carried = name.endswith(".L") and name.startswith(CARRIED) and angle > 0
            if not carried and np.abs(now[name] - place).max() > 1e-5:
                fail(f"self-test: in frame {frame} of the clip keyed anew {name} is not where it was")
        went = float(np.linalg.norm(now_legs["L"]["knee"] - legs["L"]["knee"]))
        if abs(went - knee.moved(legs["L"]["hip"], legs["L"]["ankle"], legs["L"]["knee"], angle)) > 1e-5 or abs(bend_of(now_legs["L"]) - bend_of(legs["L"])) > 1e-5:
            fail(f"self-test: in frame {frame} of the clip keyed anew the left knee is not turned by what it was given")
    if comes_round(clip) or not comes_round(keyed_clip("Still", much=0.0)):
        fail("self-test: a clip that ends was taken for one that comes round, or the other way about")

    # A body and a knee that a pose brings into it: counted, and turned out by the least angle that clears it.
    rig.animation_data.action = None
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    trunk, trunk_faces = ball(0.45, (0.0, -0.45, 1.25), u_segments=32, v_segments=16)
    cap, cap_faces = ball(0.2, joints["knee"], u_segments=24, v_segments=12)
    many = len(trunk)
    faces = np.vstack([trunk_faces, cap_faces + many])
    mesh = bpy.data.meshes.new("Skin")
    mesh.from_pydata([tuple(point) for point in np.vstack([trunk, cap])], [], [tuple(int(corner) for corner in face) for face in faces])
    skin = bpy.data.objects.new("Skin", mesh)
    group.objects.link(skin)
    skin.parent = rig
    skin.modifiers.new("Armature", "ARMATURE").object = rig
    skin.vertex_groups.new(name=base.PELVIS).add(list(range(many)), 1.0, "REPLACE")
    skin.vertex_groups.new(name=f"{SHIN}.L").add(list(range(many, len(mesh.vertices))), 1.0, "REPLACE")
    held_by = [base.PELVIS, f"{SHIN}.L"]
    place, count, corners, index = moving.joined(base.stored(skin), faces)
    names, owner = motion.owners(base.weights(skin, held_by), faces, [motion.region_of(name, moving.REGIONS, moving.PAIRED) for name in held_by])
    if sorted(names) != ["shank L", "trunk"]:
        fail(f"self-test: the made-up skin's parts are {list(names)}")
    bpy.context.view_layer.update()

    def meeting(angle):
        # No clip plays, so nothing puts the leg back: it is stood at rest again before each turn.
        for bone in rig.pose.bones:
            bone.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        leg = leg_now(rig, "L")
        posed(rig, "L", leg, angle)
        pairs = moving.crossing(base.drawn(skin), place, count, corners, index)
        return int(weigh.against(pairs, owner, names, LIMBS, BODY).sum())

    angles = list(range(0, 62, STEP))
    counts = [meeting(math.radians(degrees)) for degrees in angles]
    first = knee.least(counts, 0)
    if not counts[0] or counts[first] or not first or not all(counts[:first]):
        fail(f"self-test: a knee in a body is counted {counts} as it is turned out")
    if knee.least(counts, counts[0]) != 0 or knee.least(counts[:first], 0) != int(np.argmin(counts[:first])):
        fail("self-test: the least angle is not the first that does, or else the one that leaves fewest")
    print(
        f"knees: self-test passed · the job for {' and for '.join(one.version for one in (EIGHTH, *(() if job in (None, EIGHTH) else (job,))))} names everything a run asks it for · "
        f"a knee turned about the line from hip to ankle leaves its hip, its ankle, its foot and its bend within 0.001 mm and goes out by the chord of its circle · "
        f"Blender's own hand turns the thigh and the foot as the arithmetic does · a clip keyed anew keeps its moments and every key whose knee is not turned · "
        f"a made-up knee in a made-up body crosses it in {counts[0]} pairs and in none from {angles[first]}°"
    )


def main(job=EIGHTH):
    args = arguments(job)
    if args.self_test:
        self_test(job)
        return
    WORDS["earlier"] = job.earlier
    B, A = job.before, job.after
    KEYS, TITLES, BONES = (B, A), job.titles, job.bones
    if not args.study.exists():
        fail(f"{args.study} is missing: build the seventh refit first ({job.built_by})")
    if args.stride < 1 or args.every < 1:
        fail("a stride and a step must be at least one frame")
    if args.ease < 0 or (args.most is not None and not 0 < args.most <= FARTHEST):
        fail(f"an easing cannot be less than no frames, and a cap must be more than none and no more than {FARTHEST}°")
    told = json.loads(args.numbers.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene

    # The animals the study has that are measured here: the artist's and the one copied.
    groups, rigs, skins = {}, {}, {}
    for key in ("original", B):
        groups[key] = bpy.data.collections.get(TITLES[key])
        if groups[key] is None:
            fail(f"{args.study.name} has no '{TITLES[key]}' animal: build it with {job.built_by}")
        rigs[key] = next(thing for thing in groups[key].objects if thing.type == "ARMATURE")
        dressed = [thing for thing in rigs[key].children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
        skins[key] = max(dressed, key=lambda thing: len(thing.data.vertices))
    hull_groups = {B: bpy.data.collections.get(BONES[B])}
    if hull_groups[B] is None or not hull_groups[B].objects:
        fail(f"{args.study.name} has no hulls for '{TITLES[B]}': build it with {job.built_by}")
    rig, control = rigs[B], skins[B]
    scale = float(rig.matrix_world.to_scale()[0])
    if abs(scale / told["metres_for_one_file_unit"] - 1) > base.VERIFY:
        fail(f"the study is at {scale:.4f} metres a unit, the seventh refit's numbers at {told['metres_for_one_file_unit']}")
    faces = second.triangles(control.data)
    polygons = [tuple(face.vertices) for face in control.data.polygons]
    held_by = [group.name for group in control.vertex_groups if group.name in rig.data.bones]
    shares = base.weights(control, held_by)
    artists = base.weights(skins["original"], held_by)
    if not np.array_equal(second.triangles(skins["original"].data), faces):
        fail("the artist's skin is not the same triangles as the seventh refit's")
    if any(bone.constraints for bone in rig.pose.bones) or (rig.animation_data and rig.animation_data.drivers):
        fail("the rig holds a bone by more than its keys, so a knee cannot be turned by keys alone")

    # One more animal: a copy of that one with data of its own, two stands along.
    family = [rig, *rig.children]
    twins = base.copy_of(family, scene)
    groups[A] = bpy.data.collections.new(TITLES[A])
    hull_groups[A] = bpy.data.collections.new(BONES[A])
    for group in (groups[A], hull_groups[A]):
        scene.collection.children.link(group)
    for thing, twin in zip(family, twins, strict=True):
        scene.collection.objects.unlink(twin)
        (hull_groups if hull_groups[B] in thing.users_collection else groups)[A].objects.link(twin)
    rigs[A], skins[A] = twins[0], twins[family.index(control)]
    new_rig, skin = rigs[A], skins[A]
    was = rig.parent
    stand = bpy.data.objects.new(f"Stand · {A}", None)
    groups[A].objects.link(stand)
    # Blender draws a skin with a little other rounding on each stand, and a count of pairs changes with it. So this
    # animal is measured standing where the seventh refit's stands, and is moved to a stand of its own once it has been.
    # A refit that measured its own animal on another's stand has it measured there again.
    kept = was.location.copy()
    home = (kept[0] + 2 * base.APART, 0.0, 0.0)
    if job.measured_on:
        there = bpy.data.collections.get(job.measured_on)
        if there is None:
            fail(f"{args.study.name} has no '{job.measured_on}' animal, on whose stand the seventh refit measured its own")
        was.location = next(thing for thing in there.objects if thing.type == "ARMATURE").parent.location
    stand.location, stand.scale = was.location, was.scale
    new_rig.parent = stand
    floors = [thing for thing in groups[B].objects if thing.name.startswith("Floor")]
    floors.append(bpy.data.objects.new(f"Floor · {A}", floors[0].data))
    groups[A].objects.link(floors[-1])
    floors[-1].location, floors[-1].color = home, second.GROUND
    body_clips = {name: bpy.data.actions.get(f"{name} · body") for name in base.CLIPS}
    # What the animal copied plays. Where a knee of it is turned already, the search still starts from the second
    # refit's clips: the copy is measured in them first, with no knee turned, and that is where its knees are turned from.
    own = {name: bpy.data.actions.get(told[job.plays][name]["plays"]) for name in base.CLIPS} if job.plays else dict(body_clips)
    clips = {"original": {name: bpy.data.actions.get(name) for name in base.CLIPS}, B: own, A: dict(body_clips)}
    if any(None in mine.values() for mine in clips.values()):
        fail("the study has lost a clip")
    already = any(own[name] is not body_clips[name] for name in base.CLIPS)
    if already and not (job.start and job.had):
        fail("the animal copied plays a clip with a knee turned already, and this job has no name for the copy before its own are")
    S = job.start if already else B
    MEASURED = ("original", B, S, A) if already else ("original", B, A)
    planted = base.PLANTED * scale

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
            fail(f"'{TITLES[key]}' is not at the seventh refit's scale")

    # The copy is the seventh refit's skin: its shape keys, its weights, and at rest its every point.
    rest, shaped = fourth.mixed(skin.data.shape_keys.key_blocks)
    if np.abs(shaped - fourth.mixed(control.data.shape_keys.key_blocks)[1]).max() > 0 or np.abs(base.weights(skin, held_by) - shares).max() > 0:
        fail("the copy's skin is not the seventh refit's")
    place, count, corners, index = moving.joined(rest, faces)
    if len(index) != len(faces):
        fail(f"{len(faces) - len(index)} triangles of the skin have two corners in one place")
    welded = place[faces]
    # The parts of the body are told by the artist's weights, as the seventh refit tells them.
    names, owner = motion.owners(artists, faces, [motion.region_of(name, moving.REGIONS, moving.PAIRED) for name in held_by])
    names = list(names)
    if "other" in names:
        fail("a bone that holds skin has no part of the body named for it")
    leg_face = {side: np.isin(owner, [names.index(f"{part} {side}") for part in LEG if f"{part} {side}" in names]) for side in base.SIDES}
    # How far apart two triangles lie at rest is measured in the seventh refit's skin where it stands, as that refit measured it.
    here = sixth.at_places(base.drawn(control), place, count)
    # The artist's animal is one yardstick for every refit. Where the animal copied has another skin at rest than the
    # refits before it, the artist's pairs are still told apart in the skin they were told apart in before.
    yard = None
    if job.yardstick:
        group = bpy.data.collections.get(job.yardstick)
        if group is None:
            fail(f"{args.study.name} has no '{job.yardstick}' animal, in whose skin at rest the artist's animal's pairs are told apart")
        its_rig = next(thing for thing in group.objects if thing.type == "ARMATURE")
        its_skin = max((thing for thing in its_rig.children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)), key=lambda thing: len(thing.data.vertices))
        if not np.array_equal(second.triangles(its_skin.data), faces):
            fail(f"the skin of '{job.yardstick}' is not the same triangles as the seventh refit's")
        played_before = its_rig.animation_data.action if its_rig.animation_data else None
        base.at_rest(its_rig)
        yard = sixth.at_places(base.drawn(its_skin), place, count)
        # That animal is left as it was found.
        if played_before is not None:
            base.play(its_rig, played_before)
        bpy.context.view_layer.update()
    moved_at_rest = float(np.linalg.norm(base.drawn(skin) - base.drawn(control), axis=1).max())
    if moved_at_rest > third.SAME:
        fail(f"at rest the copy's skin is {moved_at_rest * 1000:.3f} mm from the seventh refit's")
    hull_things = {key: [(thing, base.stored(thing)) for thing in hull_groups[key].objects if not thing.name.startswith("Envelope")] for key in KEYS}
    trunk_hulls = {key: [(thing, stored, [tuple(face.vertices) for face in thing.data.polygons]) for thing, stored in hull_things[key] if thing.name.split()[0] == TRUNK] for key in KEYS}
    leg_hulls = {key: {side: [(thing, stored) for thing, stored in hull_things[key] if thing.name.split()[0] in NEAREST and f" {side}" in thing.name] for side in base.SIDES} for key in KEYS}
    if any(not found for found in trunk_hulls.values()) or any(not found for sides in leg_hulls.values() for found in sides.values()):
        fail("an animal has no hull for its trunk, or none for a thigh or a shank")
    whole = {name: list(range(round(body_clips[name].frame_range[0]), max(round(body_clips[name].frame_range[1]), round(body_clips[name].frame_range[0]) + 1))) for name in base.CLIPS}
    asked = {name: whole[name][:: args.stride] for name in base.CLIPS}
    around = {name: comes_round(body_clips[name]) for name in base.CLIPS}
    length = {name: float(body_clips[name].frame_range[1]) if around[name] else None for name in base.CLIPS}

    def played(name, keys_=MEASURED):
        for key in keys_:
            base.play(rigs[key], clips[key][name])

    def room(key):
        """How near the bones of each leg come to the bones of the trunk, as the rig stands now.

        The least distance from a corner of a shank's hull, or of the knee
        half of a thigh's, to the surface of a hull of the trunk. A thigh's
        hull meets the hips' at the hip in every pose, so only its half
        towards the knee is asked.
        """

        def placed(thing, stored):
            world = np.array(thing.matrix_world)
            return stored @ world[:3, :3].T + world[:3, 3]

        trees = [BVHTree.FromPolygons([tuple(point) for point in placed(thing, stored)], polygons_) for thing, stored, polygons_ in trunk_hulls[key]]
        world, out = np.array(rigs[key].matrix_world), {}
        for side in base.SIDES:
            hip, bend = (world[:3, :3] @ np.array(rigs[key].pose.bones[f"{name}.{side}"].head) + world[:3, 3] for name in (THIGH, SHIN))
            least = math.inf
            for thing, stored in leg_hulls[key][side]:
                corners = placed(thing, stored)
                if thing.name.split()[0] == NEAREST[0]:
                    corners = corners[(corners - hip) @ (bend - hip) > 0.5 * float((bend - hip) @ (bend - hip))]
                for tree in trees:
                    least = min(least, *(tree.find_nearest(Vector(corner))[3] for corner in corners))
            out[side] = float(least)
        return out

    def through(points, told_in=None):
        """Every pair of triangles that cross, those of them between a limb and the body, and which of those lie side by side at rest."""
        everything = moving.crossing(points, place, count, corners, index)
        limb = everything[weigh.against(everything, owner, names, LIMBS, BODY)]
        return everything, limb, weigh.gap(here if told_in is None else told_in, welded, limb) < NEAR

    def of_leg(limb, near, side):
        """How many pairs between one leg and a part of the body that lies apart from it at rest."""
        return int((leg_face[side][limb].any(axis=1) & ~near).sum()) if len(limb) else 0

    def seen(key, bones_too=False):
        """One animal as its rig draws it now, measured as the motion check measures it."""
        points = base.drawn(skins[key])
        everything, limb, near = through(points, yard if key == "original" else None)
        one = {"points": points, "pairs": everything, "side_by_side": int(near.sum()), "apart_at_rest": len(limb) - int(near.sum())}
        one["legs"] = {side: of_leg(limb, near, side) for side in base.SIDES}
        one["kinds"] = sixth.sided(limb[~near], owner, names) if len(limb) else {}
        one["volume_m3"], one["seams_open_m"] = wrap.enclosed(points, faces), motion.opened(points, place)
        if one["seams_open_m"] > moving.TOGETHER:
            fail(f"points of '{TITLES[key]}' that lie in one place at rest are {one['seams_open_m'] * 1000:.2f} mm apart")
        lines = motion.layered(points, faces, moving.STEP)
        if lines["open"] or abs(lines["whole"] / one["volume_m3"] - 1) > moving.AGREE:
            fail(f"lines sent through the skin of '{TITLES[key]}' find it to hold {lines['whole']:.4f} m3 and the sum {one['volume_m3']:.4f}")
        one["twice_m3"] = lines["again"]
        if key in KEYS:
            one["room"] = room(key)
        if bones_too:
            one["bones"] = seventh.covered(points, polygons, faces, hull_things[key])
        return one

    # Every frame of every clip, before anything is changed: the artist's animal and the seventh refit's.
    series = {name: {key: {"volume_m3": [], "twice_m3": [], "pairs": [], "side_by_side": [], "apart_at_rest": [], "legs": {side: [] for side in base.SIDES}, "room": {side: [] for side in base.SIDES}, "kinds": []} for key in MEASURED} for name in base.CLIPS}

    def noted(mine, one):
        for what in ("volume_m3", "twice_m3", "side_by_side", "apart_at_rest", "kinds"):
            mine[what].append(one[what])
        mine["pairs"].append(len(one["pairs"]))
        for side in base.SIDES:
            mine["legs"][side].append(one["legs"][side])
            if "room" in one:
                mine["room"][side].append(one["room"][side])

    for name in base.CLIPS:
        played(name, ("original", B))
        for frame in asked[name]:
            scene.frame_set(frame)
            for key in ("original", B):
                noted(series[name][key], seen(key))
        if args.stride == 1:
            # Both measure in every frame as the seventh refit saved them.
            for key in ("original", B):
                mine, saved = series[name][key], told["by_frame"][name][key]
                if any(mine[what] != saved[what] for what in ("pairs", "side_by_side", "apart_at_rest")) or base.differing(base.tidy(mine["twice_m3"]), saved["twice_m3"]):
                    fail(f"in {name} the skin of '{TITLES[key]}' does not measure as the seventh refit saved it")
        if already:
            # The copy, with no knee turned: the second refit's clips under the skin it was given.
            played(name, (A,))
            for frame in asked[name]:
                scene.frame_set(frame)
                noted(series[name][S], seen(A))
            if own[name] is body_clips[name] and any(series[name][S][what] != series[name][B][what] for what in ("pairs", "side_by_side", "apart_at_rest")):
                fail(f"in {name}, which the animal copied plays with no knee turned, the copy does not measure as it does")
        say(f"knees: {name} · {len(asked[name])} frames · a leg crosses a part of the body apart from it at rest in {sum(series[name][S]['apart_at_rest'])} pairs over the frames, the artist's in {sum(series[name]['original']['apart_at_rest'])}")

    # A job that holds its thighs: how far out each animal's stand in every frame before anything is changed, and the
    # legs of the copy with no knee turned at every half frame, from which what a limit leaves a knee is worked out.
    held, held_at, stood, legs_then, touched, rooms = None, None, {}, {}, {}, {}
    if job.hold:
        for name in base.CLIPS:
            played(name, ("original", B))
            base.play(new_rig, body_clips[name])
            stood[name] = {key: {side: [] for side in base.SIDES} for key in dict.fromkeys(("original", B, S))}
            for frame in asked[name]:
                scene.frame_set(frame)
                for side in base.SIDES:
                    for key, one in (("original", rigs["original"]), (B, rig)):
                        stood[name][key][side].append(out_of(leg_now(one, side)))
                    if S != B:
                        stood[name][S][side].append(out_of(leg_now(new_rig, side)))
            # A clip is keyed between whole frames too, and there a knee is turned by what lies between the two frames
            # either side. So the legs are read at every half frame to the clip's end, and each whole frame is told the
            # moments its angle reaches: itself, the half frames either side, and past the last frame whatever is left.
            last, end = len(whole[name]) - 1, float(body_clips[name].frame_range[1])
            moments = [whole[name][0] + step / 2 for step in range(int(2 * (end - whole[name][0])) + 1)]
            legs_then[name] = {side: [] for side in base.SIDES}
            touched[name] = [[] for _ in whole[name]]
            for at, time in enumerate(moments):
                base.moment(scene, time)
                for side in base.SIDES:
                    legs_then[name][side].append(leg_now(new_rig, side))
                low = math.floor(time - whole[name][0])
                for frame in {low, low if time == math.floor(time) else low + 1}:
                    if frame <= last or around[name]:
                        touched[name][frame % len(whole[name]) if around[name] else min(frame, last)].append(at)
                    else:
                        touched[name][last].append(at)
        held, held_at = max((value, (name, side, asked[name][at])) for name in base.CLIPS for side in base.SIDES for at, value in enumerate(stood[name][job.hold][side]))
        unturned = max(value for name in base.CLIPS for side in base.SIDES for value in stood[name][S][side])
        say(f"knees: held · no thigh may stand farther out from the body than the artist's own animal ever holds one: {held:.2f}°, side {held_at[1]} in frame {held_at[2]} of {held_at[0]} · with no knee turned this animal's stand {unturned:.2f}° out at most")

    def room_under(limit):
        """For each clip and side, the largest angle that a limit on how far a thigh stands out leaves each whole frame, in degrees.

        It is the least of what the limit leaves at each moment the frame's angle reaches.
        The limit is one number of degrees for every clip, or one for each clip by its name.
        """
        each = limit if isinstance(limit, dict) else dict.fromkeys(base.CLIPS, limit)
        known = tuple(each[name] for name in base.CLIPS)
        if known not in rooms:
            rooms[known] = {}
            for name in base.CLIPS:
                at_moments = {side: [room_of(leg, each[name]) for leg in legs_then[name][side]] for side in base.SIDES}
                rooms[known][name] = {side: np.array([min(at_moments[side][at] for at in reaches) for reaches in touched[name]]) for side in base.SIDES}
        return rooms[known]

    # Each leg in each frame where it meets the body: how many pairs are left as its knee is turned out, step by step.
    degrees = list(range(0, FARTHEST + STEP, STEP))
    sweep = {}
    for name in base.CLIPS:
        played(name, KEYS)
        sweep[name] = {}
        for side in base.SIDES:
            mine, theirs = series[name][S]["legs"][side], series[name]["original"]["legs"][side]
            rows = {}
            for at, frame in enumerate(asked[name]):
                if not mine[at]:
                    continue
                scene.frame_set(frame)
                leg, counts = leg_now(new_rig, side), []
                for one in degrees:
                    if one:
                        posed(new_rig, side, leg, math.radians(one))
                    _, limb, near = through(base.drawn(skin))
                    counts.append(of_leg(limb, near, side))
                if counts[0] != mine[at]:
                    fail(f"in frame {frame} of {name} the copy's leg on side {side} crosses the body in {counts[0]} pairs before it is turned and the seventh refit's in {mine[at]}")
                rows[at] = counts
            if rows:
                sweep[name][side] = {"frames": [asked[name][at] for at in rows], "allowed": [theirs[at] for at in rows], "left": list(rows.values())}
        if sweep[name]:
            say(f"knees: {name} · " + " · ".join(f"side {side}: {len(one['frames'])} frames tried at {len(degrees) - 1} angles" for side, one in sweep[name].items()))
    if not any(sweep.values()):
        fail("no leg meets a part of the body that lies apart from it at rest in any frame of any clip")

    # The leg whose bones come nearest the trunk's in the seventh refit's animal, of those that meet the body: a trial is asked what room it leaves that leg.
    tight_m, tight_clip, tight_side = min((min(series[name][S]["room"][side]), name, side) for name, found in sweep.items() for side in found)

    def plan(allowed, most, ease, hold=held):
        """For each clip and side a knee is turned in: what each whole frame needs and what it is given, in degrees.

        With a `hold`, a frame may need no angle that takes its thigh
        farther out than that many degrees, and is given none: what the
        easing would give it is cut to what the hold leaves it.
        """
        out = {}
        left = None if hold is None else room_under(hold)
        for name, sides in sweep.items():
            for side, one in sides.items():
                needed = np.zeros(len(asked[name]))
                for frame, limit, counts in zip(one["frames"], one["allowed"], one["left"], strict=True):
                    within = counts[: most // STEP + 1] if left is None else counts[: int(min(most, float(left[name][side][whole[name].index(frame)])) // STEP) + 1]
                    needed[asked[name].index(frame)] = degrees[knee.least(within, limit if allowed == "artist" else 0)]
                # Where one frame in several is measured, the frames between take what lies between.
                every = np.interp(whole[name], asked[name], needed)
                if every.any():
                    given = knee.eased(every, ease, around[name])
                    out.setdefault(name, {})[side] = {"needed": every, "given": given if left is None else np.minimum(given, left[name][side])}
        return out

    def tried(turns):
        """Over the frames of each clip a knee is turned in, with the knees stood so and nothing keyed: the pairs left and how far a knee goes."""
        out = {"clips": {}, "knee_moved_m": 0.0, "most_out_deg": 0.0, "bones_room_m": math.inf if tight_clip in turns else tight_m}
        for name in base.CLIPS:
            mine = series[name][S]
            if name not in turns:
                out["clips"][name] = {what: int(sum(mine[what])) for what in ("pairs", "side_by_side", "apart_at_rest")}
                continue
            # The seventh refit's clip, whatever this animal has been given to play since.
            base.play(new_rig, body_clips[name])
            counts = {"pairs": 0, "side_by_side": 0, "apart_at_rest": 0}
            for frame in asked[name]:
                scene.frame_set(frame)
                for side, one in turns[name].items():
                    angle = math.radians(float(one["given"][whole[name].index(frame)]))
                    if angle > 0:
                        leg = leg_now(new_rig, side)
                        posed(new_rig, side, leg, angle)
                        out["knee_moved_m"] = max(out["knee_moved_m"], knee.moved(leg["hip"], leg["ankle"], leg["knee"], angle) * scale)
                        out["most_out_deg"] = max(out["most_out_deg"], out_of(leg, angle))
                everything, limb, near = through(base.drawn(skin))
                counts["pairs"] += len(everything)
                counts["side_by_side"] += int(near.sum())
                counts["apart_at_rest"] += len(limb) - int(near.sum())
                if name == tight_clip:
                    out["bones_room_m"] = min(out["bones_room_m"], room(A)[tight_side])
            out["clips"][name] = counts
            base.play(new_rig, clips[A][name])
        for what in ("pairs", "side_by_side", "apart_at_rest"):
            out[what] = sum(one[what] for one in out["clips"].values())
        given = [one["given"] for sides in turns.values() for one in sides.values()]
        out["frames_turned"] = int(sum((one > 0).sum() for one in given))
        out["most_deg"] = float(max((one.max() for one in given), default=0.0))
        out["mean_deg_where_turned"] = float(np.concatenate([one[one > 0] for one in given]).mean()) if out["frames_turned"] else 0.0
        out["most_change_a_frame_deg"] = float(max((np.abs(np.diff(np.append(one, one[0]) if around[name] else one)).max() for name, sides in turns.items() for one in (side["given"] for side in sides.values())), default=0.0))
        return out

    # The cap: the smallest from which the next larger leaves less than a tenth fewer pairs between a limb and a part of the body apart from it.
    caps = {}
    if args.most is None:
        for cap in CAPS:
            caps[cap] = tried(plan("artist", cap, args.ease))
            say(f"knees: no knee turned more than {cap}° · {caps[cap]['apart_at_rest']} pairs between a limb and a part of the body apart from it at rest · {caps[cap]['pairs']} pairs in all · a knee goes {caps[cap]['knee_moved_m'] * 100:.0f} cm at most · the bones of the tightest leg come within {caps[cap]['bones_room_m'] * 100:.1f} cm of the trunk's")
        most = CAPS[-1]
        for cap, larger in itertools.pairwise(CAPS):
            if caps[cap]["apart_at_rest"] - caps[larger]["apart_at_rest"] < GAIN * caps[cap]["apart_at_rest"]:
                most = cap
                break
    else:
        most = args.most
    turns = plan("artist", most, args.ease)
    if not turns:
        fail("no knee needs turning: no leg crosses the body in more pairs than the artist's own")

    # The clips a knee is turned in are copied for this animal and keyed anew. The others it plays as the seventh refit's does.
    keyed_anew = {}
    for name, sides in turns.items():
        copy = body_clips[name].copy()
        copy.name = f"{name} · {job.ending}"
        copy.use_fake_user = True
        clips[A][name] = copy
        keyed_anew[name] = turned_in(scene, new_rig, copy, {side: np.radians(one["given"]) for side, one in sides.items()}, length[name])
        say(f"knees: {name} · " + " · ".join(f"side {side}: turned in {int((one['given'] > 0).sum())} of {len(whole[name])} frames, {one['given'].max():.1f}° at most, {keyed_anew[name][side]['keyed_anew']} of {keyed_anew[name][side]['keys']} keys written anew" for side, one in sides.items()))

    # A thigh that is held, at every quarter of a frame to the clip's end: a clip is keyed at the moments the artist keyed
    # it, and between two keys a player goes its own way from one turn to the other.
    past_between = 0.0
    if job.hold:
        for name, sides in turns.items():
            base.play(new_rig, clips[A][name])
            for step in range(int(4 * (float(body_clips[name].frame_range[1]) - whole[name][0])) + 1):
                time = whole[name][0] + step / 4
                base.moment(scene, time)
                for side, one in sides.items():
                    if float(knee.between(one["given"], [time], length[name])[0]) > 0:
                        past_between = max(past_between, out_of(leg_now(new_rig, side)) - held)
        say(f"knees: held · at every quarter of a frame a turned knee's thigh stands at most {max(past_between, 0.0):.4f}° past what it is held to")

    # The feet in every clip, against the seventh refit's, and every bone that is not carried.
    feet = {side: base.owned(held_by, artists, second.SOLE, f".{side}") for side in base.SIDES}
    all_foot = {side: base.owned(held_by, shares, second.SOLE, f".{side}", least=1 - 1e-6) for side in base.SIDES}
    ground, bones_apart, bends_apart, feet_apart = {}, 0.0, 0.0, 0.0
    for name in base.CLIPS:
        played(name, KEYS)
        # Every bone is held to where the second refit's clip has it, whatever the animal copied plays.
        base.play(rig, body_clips[name])
        lowest, hanging = third.footing(scene, control, skin, body_clips[name], feet, planted)
        ground[name] = {"lowest_points_apart_m": lowest, "planted_foot_left_hanging_m": hanging}
        if max(lowest, hanging) > third.GROUNDED:
            fail(f"in {name} the feet are {max(lowest, hanging) * 1000:.1f} mm from where the seventh refit has them")
        for frame in asked[name]:
            scene.frame_set(frame)
            turned_now = {side for side, one in turns.get(name, {}).items() if one["given"][whole[name].index(frame)] > 0}
            for bone in new_rig.pose.bones:
                if bone.name.startswith(CARRIED) and bone.name[-1] in turned_now:
                    continue
                bones_apart = max(bones_apart, float(np.abs(np.array(bone.matrix) - np.array(rig.pose.bones[bone.name].matrix)).max()))
            for side in turned_now:
                mine, theirs = leg_now(new_rig, side), leg_now(rig, side)
                bones_apart = max(bones_apart, *(float(np.abs(mine[joint] - theirs[joint]).max()) for joint in ("hip", "ankle")))
                bends_apart = max(bends_apart, abs(bend_of(mine) - bend_of(theirs)))
            gone = np.linalg.norm(base.drawn(skin) - base.drawn(control), axis=1)
            feet_apart = max(feet_apart, *(float(gone[all_foot[side]].max()) for side in base.SIDES))
    if bones_apart > STILL or bends_apart > BEND or feet_apart > third.SAME:
        fail(f"a bone that is not carried is {bones_apart:.2e} file units from the seventh refit's, a turned knee's bend {bends_apart:.2e} radians from it, and skin of a foot {feet_apart * 1000:.3f} mm")
    say(f"knees: every bone but the turned thighs, their shanks and their helpers is within {bones_apart * scale * 1000:.4f} mm of the seventh refit's · a turned knee keeps its bend within {math.degrees(bends_apart):.5f}° · the skin of a foot stays within {feet_apart * 1000:.4f} mm")

    # In motion: every frame of every clip, this animal beside the two measured above.
    in_motion, by_frame, worst = {}, {}, {}
    for name in base.CLIPS:
        played(name, KEYS)
        base.play(rig, body_clips[name])
        frames = asked[name]
        mine = series[name][A]
        mine.update({"bones": [], job.apart: [], "knee_moved_m": {side: [] for side in base.SIDES}, "turned_deg": {side: [] for side in base.SIDES}})
        if job.hold:
            stood[name][A] = {side: [] for side in base.SIDES}
        for frame in frames:
            scene.frame_set(frame)
            one = seen(A, bones_too=True)
            noted(mine, one)
            mine["bones"].append(one["bones"])
            mine[job.apart].append(float(np.linalg.norm(one["points"] - base.drawn(control), axis=1).max()))
            for side in base.SIDES:
                angle = float(turns.get(name, {}).get(side, {"given": np.zeros(len(whole[name]))})["given"][whole[name].index(frame)])
                theirs = leg_now(rig, side)
                went = float(np.linalg.norm(leg_now(new_rig, side)["knee"] - theirs["knee"])) * scale
                if abs(went - knee.moved(theirs["hip"], theirs["ankle"], theirs["knee"], math.radians(angle)) * scale) > third.SAME:
                    fail(f"in frame {frame} of {name} the knee of side {side} is {went * 100:.2f} cm from the seventh refit's, which is not what {angle:.2f}° takes it")
                mine["turned_deg"][side].append(angle)
                mine["knee_moved_m"][side].append(went)
                if job.hold:
                    stood[name][A][side].append(out_of(leg_now(new_rig, side)))
                    if angle > 0 and stood[name][A][side][-1] > held + HOLD_SLACK:
                        fail(f"in frame {frame} of {name} the thigh of side {side} stands {stood[name][A][side][-1]:.4f}° out from the body, past the {held:.4f}° it is held to")
        in_motion[name], by_frame[name] = {}, {"frames": frames}
        for key in MEASURED:
            mine = series[name][key]
            by_frame[name][key] = {what: mine[what] for what in ("twice_m3", "pairs", "side_by_side", "apart_at_rest")}
            by_frame[name][key]["leg_apart_at_rest"] = mine["legs"]
            if key != "original":
                by_frame[name][key]["bones_room_m"] = mine["room"]
            if job.hold:
                by_frame[name][key]["thigh_out_deg"] = stood[name][key]
            report = {
                "volume_m3": motion.over(mine["volume_m3"]),
                "twice_m3": motion.over(mine["twice_m3"]),
                "crossing": {what: motion.over(mine[what]) for what in ("pairs", "side_by_side", "apart_at_rest")},
            }
            every_kind = sorted({kind for kinds in mine["kinds"] for kind in kinds})
            mean = {kind: sum(kinds.get(kind, 0) for kinds in mine["kinds"]) / len(frames) for kind in every_kind}
            report["crossing"]["apart_at_rest_by_part_mean"] = dict(sorted(mean.items(), key=lambda item: (-item[1], item[0])))
            lists = [report["volume_m3"], report["twice_m3"], *(report["crossing"][what] for what in ("pairs", "side_by_side", "apart_at_rest"))]
            if key != "original":
                report["bones_room_m"] = {side: {"least": min(mine["room"][side]), "at_least": frames[int(np.argmin(mine["room"][side]))], "mean": float(np.mean(mine["room"][side]))} for side in base.SIDES}
            if key == A:
                by_frame[name][key]["turned_deg"] = mine["turned_deg"]
                by_frame[name][key]["knee_moved_m"] = mine["knee_moved_m"]
                if job.hold:
                    by_frame[name][key]["turn_left_by_the_hold_deg"] = {side: [float(room_under(held)[name][side][whole[name].index(frame)]) for frame in frames] for side in base.SIDES}
                for what in ("farthest_outside_m", "farthest_surely_outside_m"):
                    report[f"bones_{what}"] = {region: max(one[region][what] for one in mine["bones"]) for region in mine["bones"][0]}
                report["bones_mistaken"] = {region: {"frames": sum(1 for one in mine["bones"] if one[region]["mistaken"]), "most_in_a_frame": max(one[region]["mistaken"] for one in mine["bones"])} for region in mine["bones"][0]}
                report[job.apart] = motion.over(mine[job.apart])
                lists.append(report[job.apart])
            # Frame numbers, not places in the list, where one frame in several was measured.
            for one in lists:
                one["at_most"] = frames[one["at_most"]]
            in_motion[name][key] = report
            crossing = report["crossing"]
            say(
                f"knees: {name} · {key} · {len(frames)} frames · crosses itself in {crossing['pairs']['mean']:.1f} pairs on average and {crossing['pairs']['most']:.0f} at most · "
                f"parts apart at rest {crossing['apart_at_rest']['mean']:.1f} and {crossing['apart_at_rest']['most']:.0f} · sheets side by side at rest {crossing['side_by_side']['mean']:.1f} and {crossing['side_by_side']['most']:.0f} · "
                f"up to {report['twice_m3']['most'] * 1000:.1f} litres held twice"
                + (" · the bones of a leg come within " + " and ".join(f"{report['bones_room_m'][side]['least'] * 100:.1f} cm ({side}, frame {report['bones_room_m'][side]['at_least']})" for side in base.SIDES) + " of the trunk's" if key != "original" else "")
                + (
                    " · hulls surely out at most (and by the rays), cm: "
                    + " ".join(f"{region} {report['bones_farthest_surely_outside_m'][region] * 100:.1f} ({report['bones_farthest_outside_m'][region] * 100:.1f})" for region in ("Thigh", "Shank", "MT", "Humeral", "Torso"))
                    if key == A
                    else ""
                )
            )
        worst[name] = in_motion[name][B]["crossing"]["apart_at_rest"]["at_most"]
        if name not in turns and any(series[name][A][what] != series[name][S][what] for what in ("pairs", "side_by_side", "apart_at_rest", "twice_m3")):
            fail(f"no knee is turned in {name}, and this animal does not measure in it as the seventh refit's does")

    # What the turning did, clip by clip and side by side.
    turned = {}
    # What the same cap would need and give were no thigh held: arithmetic on the sweep, with nothing played.
    free = plan("artist", most, args.ease, None) if job.hold else {}
    for name in base.CLIPS:
        turned[name] = {"comes_round": around[name], "plays": clips[A][name].name, "sides": {}}
        for side, one in turns.get(name, {}).items():
            at = [whole[name].index(frame) for frame in asked[name]]
            theirs, before, after = (np.array(series[name][key]["legs"][side]) for key in ("original", S, A))
            needed, given = one["needed"][at], one["given"][at]
            found = {
                "frames_over_the_artists": int((before > theirs).sum()),
                "frames_turned": int((given > 0).sum()),
                "needed_deg": motion.over(needed),
                "given_deg": motion.over(given),
                "mean_deg_where_turned": float(given[given > 0].mean()),
                "frames_still_over_the_artists": int((after > theirs).sum()),
                "pairs": {"artists": int(theirs.sum()), job.was: int(before.sum()), "after": int(after.sum())} | ({job.had: int(sum(series[name][B]["legs"][side]))} if already else {}),
                "knee_moved_m": motion.over(series[name][A]["knee_moved_m"][side]),
                **keyed_anew[name][side],
            }
            for what in ("needed_deg", "given_deg", "knee_moved_m"):
                found[what]["at_most"] = asked[name][found[what]["at_most"]]
            if job.hold:
                left_here = room_under(held)[name][side][at]
                unheld = free.get(name, {}).get(side, {"needed": np.zeros(len(whole[name])), "given": np.zeros(len(whole[name]))})
                found["thigh_out_deg"] = {who: motion.over(stood[name][key][side]) for who, key in (("artists", "original"), (job.was, S), ("after", A), *(((job.had, B),) if already else ()))}
                for one in found["thigh_out_deg"].values():
                    one["at_most"] = asked[name][one["at_most"]]
                # A frame is held where its knee is turned as far as the hold leaves it, and needs more where, with no thigh held, it would need a larger angle.
                found["frames_held"] = int(((given > 0) & (given >= left_here - 1e-9)).sum())
                found["frames_needing_more_than_the_hold_leaves"] = int((unheld["needed"][at] > needed).sum())
                found["given_were_no_thigh_held_deg"] = motion.over(unheld["given"][at])
                found["given_were_no_thigh_held_deg"]["at_most"] = asked[name][found["given_were_no_thigh_held_deg"]["at_most"]]
            turned[name]["sides"][side] = found

    # The other settings, each played through the clips a knee is turned in.
    trials = {}
    cap_before = told.get("settings", {}).get("cap_deg", most)
    if not args.no_trials:
        settings = {f"no knee turned more than {cap}°": {"most": cap} for cap in (CAPS if args.most is None else ())} | TRIALS
        if job.hold:
            # With no thigh held and the cap the refit before took, the search is that refit's again.
            settings |= {f"no thigh held, no knee turned more than {cap}°": {"hold": None, "most": cap} for cap in dict.fromkeys((most, cap_before))}
            # Each clip held to what the artist's animal holds in that clip, and every clip to other limits.
            by_clip = {name: max(value for side in base.SIDES for value in stood[name][job.hold][side]) for name in base.CLIPS}
            settings |= {"held in each clip to the artist's most in that clip": {"hold": by_clip}}
            settings |= {f"held to {limit}°": {"hold": float(limit)} for limit in HOLDS}
        for label, changes in settings.items():
            how = {"allowed": "artist", "most": most, "ease": args.ease, "hold": held} | changes
            found = caps[how["most"]] if set(changes) == {"most"} else tried(plan(how["allowed"], how["most"], how["ease"], how["hold"]))
            trials[label] = {
                "allowed": how["allowed"],
                "cap_deg": how["most"],
                "ease_frames": how["ease"],
                **{what: found[what] for what in ("pairs", "side_by_side", "apart_at_rest", "frames_turned", "mean_deg_where_turned", "most_change_a_frame_deg", "knee_moved_m", "bones_room_m")},
                "most_given_deg": found["most_deg"],
                "apart_at_rest_by_clip": {name: one["apart_at_rest"] for name, one in found["clips"].items()},
            }
            if job.hold:
                trials[label] |= {"held_to_deg": how["hold"], "most_out_deg": found["most_out_deg"]}
            say(f"knees: tried · {label} · {found['apart_at_rest']} pairs between a limb and a part of the body apart from it at rest · {found['side_by_side']} beside it · {found['pairs']} in all · {found['most_deg']:.1f}° at most · a knee goes {found['knee_moved_m'] * 100:.0f} cm at most · the tightest leg's bones within {found['bones_room_m'] * 100:.1f} cm")

    totals = {key: {what: int(sum(sum(series[name][key][what]) for name in base.CLIPS)) for what in ("pairs", "side_by_side", "apart_at_rest")} for key in MEASURED}
    numbers = {
        "about": {heading: worded(text) for heading, text in ABOUT.items()} | job.about,
        "version": job.version,
        "source": {
            "model": told["source"]["model"],
            "model_sha256": told["source"]["model_sha256"],
            "skeleton": told["source"]["skeleton"],
            "built_on": job.built_on,
            "numbers_of_that": str(args.numbers.resolve().relative_to(ROOT)),
            "numbers_sha256": hashlib.sha256(args.numbers.read_bytes()).hexdigest(),
            "factors": told["source"]["factors"],
        },
        "metres_for_one_file_unit": scale,
        "settings": {
            "step_deg": STEP,
            "farthest_tried_deg": FARTHEST,
            "caps_tried_deg": list(CAPS) if args.most is None else [args.most],
            "gain": GAIN,
            "cap_deg": most,
            "ease_frames": args.ease,
            "allowed": "artist",
            "allowed_means": dict(ALLOWED),
            "near_m": NEAR,
            "limbs": list(LIMBS),
            "body": list(BODY),
            "leg": list(LEG),
            "one_frame_in": args.stride,
        },
        "skin": {"points": len(rest), "places": count, "triangles": len(faces), "bones": len(held_by)},
        "sweep": {"angles_deg": degrees, "clips": sweep},
        "tightest": {"clip": tight_clip, "side": tight_side, "bones_room_m": tight_m},
        "caps": {str(cap): {what: one[what] for what in ("pairs", "side_by_side", "apart_at_rest", "frames_turned", "most_deg", "knee_moved_m", "bones_room_m", *(("most_out_deg",) if job.hold else ()))} for cap, one in caps.items()},
        "turned": turned,
        "checks": {"bones_apart_m": bones_apart * scale, "bend_apart_deg": math.degrees(bends_apart), "foot_skin_apart_m": feet_apart, "ground": ground},
        "trials": trials,
        "at_rest": {"moved_m": moved_at_rest},
        "totals": totals,
        "clips": {name: {"frames_measured": len(by_frame[name]["frames"])} for name in base.CLIPS},
        "in_motion": in_motion,
        "by_frame": by_frame,
    }
    if job.hold:
        numbers["settings"] |= {
            "held_to": job.hold,
            "held_to_deg": held,
            "held_to_at": {"clip": held_at[0], "side": held_at[1], "frame": held_at[2]},
            "hold_slack_deg": HOLD_SLACK,
            "holds_tried_deg": list(HOLDS),
            "cap_before_deg": cap_before,
        }
        numbers["checks"]["thigh_out_past_the_hold_deg"] = max(
            0.0, max(value for name in turns for side in turns[name] for value, angle in zip(stood[name][A][side], series[name][A]["turned_deg"][side], strict=True) if angle > 0) - held
        )
        numbers["checks"]["thigh_out_past_the_hold_at_quarter_frames_deg"] = max(0.0, past_between)
    numbers = base.tidy(numbers)
    saved = args.out / "refit.json"
    if args.verify:
        wrong = base.differing(numbers, json.loads(saved.read_text(encoding="utf-8")))
        if wrong:
            fail("the numbers differ from the saved ones:\n  " + "\n  ".join(wrong[:20]))
        say(f"knees: the numbers agree with {saved.name}")
        if args.no_views and not args.film:
            return
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
        # The chart is drawn from the numbers as they are saved, so it cannot say anything else.
        (args.out / job.chart).write_text(chart.figure(numbers, **job.drawn), encoding="utf-8")

    made = args.build
    made.mkdir(parents=True, exist_ok=True)
    scratch = made / "views"
    # Measured. Now the animal goes to a stand of its own, six metres along from the seventh refit's.
    stand.location, was.location = home, kept
    bpy.context.view_layer.update()
    stands = {key: rigs[key].parent.location.copy() for key in rigs}

    # A studio of this study's own. Everything but the two animals drawn is put away.
    marks_group = bpy.data.collections.new(f"Marks · {A}")
    scene.collection.children.link(marks_group)
    for group in scene.collection.children:
        group.hide_render = group not in (*(groups[key] for key in KEYS), marks_group)
    base.CREDIT = CREDIT
    studio_group = bpy.data.collections.new(f"Studio · {A}")
    scene.collection.children.link(studio_group)
    reach = rest[:, 1] * scale
    wide = float(reach.max() - reach.min()) / 0.92
    middle_y = float(reach.max() + reach.min()) / 2
    studio = base.Studio(scene, wide, (0.0, middle_y, 0.18 * wide), studio_group)
    studio.credit.data.body = CREDIT
    hip = base.head_of(rig, f"{THIGH}.L") * scale
    quarter = {"round_": math.radians(-38), "tilt": base.TILT}
    behind = {"zoom": 11.5 / wide, "focus": (0.0, float(hip[1]) + 0.3, float(hip[2]) - 0.8), "round_": math.radians(118), "tilt": math.radians(24)}
    right = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]) - 0.4, float(hip[2]) - 0.6), "round_": math.radians(180)}
    back = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]), float(hip[2]) - 0.9), "round_": math.radians(90)}
    under = {"zoom": 5.4 / wide, "focus": (0.0, float(hip[1]) - 0.2, float(hip[2]) - 0.6), "round_": math.radians(-110), "tilt": math.radians(-25)}
    high = wide * base.HEIGHT / base.WIDTH
    sheet = bpy.data.meshes.new(f"Plate · {A}")
    sheet.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet.materials.append(bpy.data.materials.new(f"Plate · {A}"))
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
        # The film is not told the angle it is drawn from, only its caption. Seen from below, a floor would hide the animal.
        floor = floor and "below" not in studio.caption.data.body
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
        for name in turns:
            clip, frame = name.split("_")[1], worst[name]
            views += [
                (f"{clip.lower()}-right", name, frame, right, False, f"{clip} · frame {frame}, where a leg meets the body most · the hips from the right"),
                (f"{clip.lower()}-behind", name, frame, back, False, f"{clip} · frame {frame} · the legs from behind"),
                (f"{clip.lower()}-under", name, frame, under, False, f"{clip} · frame {frame} · the hips from the front, the right and below"),
                (f"{clip.lower()}-crossing-right", name, frame, right, True, f"{clip} · frame {frame} · from the right · triangles that pass through others, marked"),
                (f"{clip.lower()}-crossing-behind", name, frame, back, True, f"{clip} · frame {frame} · from behind · triangles that pass through others, marked"),
            ]
        if job.hold:
            # And the frame of each such clip where this animal's limbs meet the body in most pairs more than the animal copied: where holding the thigh costs most.
            for name in turns:
                clip, dearest = name.split("_")[1], asked[name][int(np.argmax(np.array(series[name][A]["apart_at_rest"]) - np.array(series[name][B]["apart_at_rest"])))]
                views += [
                    (f"{clip.lower()}-held-behind", name, dearest, back, False, f"{clip} · frame {dearest}, where holding the thigh costs most · the legs from behind"),
                    (f"{clip.lower()}-held-crossing-right", name, dearest, right, True, f"{clip} · frame {dearest} · from the right · triangles that pass through others, marked"),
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
        say(f"knees: {len(views)} pictures")

    if args.film:
        lengths_of = {name: float(body_clips[name].frame_range[1]) for name in base.CLIPS}
        scenes = [
            ("Attack · the hips from the front, the right and below", "04_Attack", 1, under, False),
            ("Attack · the legs from behind", "04_Attack", 1, back, False),
            ("Run · the legs from behind", "03_Run", 4, back, False),
            ("Attack", "04_Attack", 1, {}, False),
            ("Run", "03_Run", 4, {}, False),
            ("Attack · from the right · triangles that pass through others, marked", "04_Attack", 1, right, True),
            ("Run · from behind · triangles that pass through others, marked", "03_Run", 4, back, True),
        ]
        moving.film(args, studio, show, pose, marked, stands, lengths_of, quarter, behind, made, drawn=KEYS, called=job.movie, scenes=scenes)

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
    studio.look(stands[A])
    notes = bpy.data.texts.new(f"Read me · {A}")
    notes.write("\n".join(job.note).format(title=TITLES[A], most=most, plays=" and ".join(f"'{clips[A][name].name}'" for name in turns)) + "\n")
    if args.verify:
        # A check leaves the built study as it was.
        return
    path = (made / job.saved_as).resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    name = max(turns, key=lambda one: in_motion[one][B]["crossing"]["apart_at_rest"]["most"])
    reopened(job, path, control.name, skin.name, held_by, shares, name, worst[name], by_frame[name]["frames"].index(worst[name]), own[name].name, [clips[A][one].name for one in base.CLIPS], numbers)
    say(f"knees: study saved as {made / job.saved_as} and reopened")


def reopened(job, path, control, knees_skin, held_by, shares, clip, frame, at, played, plays, numbers):
    """Open the saved study again and check that it holds what was built."""
    TITLES, BONES = job.titles, job.bones
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    first, skin = bpy.data.objects.get(control), bpy.data.objects.get(knees_skin)
    if first is None or skin is None:
        fail("the saved study has lost an animal")
    if TITLES[job.after] not in [group.name for group in skin.users_collection]:
        fail(f"the saved skin is not in the collection '{TITLES[job.after]}'")
    if np.abs(base.weights(first, held_by) - shares).max() > 1e-6 or np.abs(base.weights(skin, held_by) - shares).max() > 1e-6:
        fail("the saved study has not the seventh refit's weights on both skins")
    mine, theirs = skin.data.shape_keys.key_blocks, first.data.shape_keys.key_blocks
    if len(mine) != len(theirs) or any(abs(a.value - b.value) > 1e-6 or np.abs(third.keyed(a) - third.keyed(b)).max() > 0 for a, b in zip(mine, theirs, strict=True)):
        fail("the saved skin has not the seventh refit's shape keys as they were")
    if any(bpy.data.actions.get(name) is None for name in plays) or any(f"{name} · body" not in bpy.data.actions for name in base.CLIPS):
        fail("the saved study has lost a clip")
    faces = second.triangles(skin.data)
    place, count, corners, index = moving.joined(third.keyed(mine[0]), faces)
    base.play(first.parent, bpy.data.actions[played])
    base.play(skin.parent, bpy.data.actions[plays[base.CLIPS.index(clip)]])
    if abs(skin.parent.parent.location[0] - first.parent.parent.location[0] - 2 * base.APART) > 1e-6:
        fail("the saved animal is not on a stand of its own, six metres along from the seventh refit's")
    # It was measured standing where the seventh refit's stands, so it is counted there. Nothing is saved.
    if job.measured_on:
        first.parent.parent.location = next(thing for thing in bpy.data.collections[job.measured_on].objects if thing.type == "ARMATURE").parent.location
    skin.parent.parent.location = first.parent.parent.location
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    for thing, key in ((first, job.before), (skin, job.after)):
        pairs = len(moving.crossing(base.drawn(thing), place, count, corners, index))
        if pairs != numbers["by_frame"][clip][key]["pairs"][at]:
            fail(f"in frame {frame} of {clip} the saved skin of '{key}' crosses itself in {pairs} pairs, not {numbers['by_frame'][clip][key]['pairs'][at]}")
    names = [thing.name for thing in bpy.data.collections[BONES[job.after]].objects]
    if not any(name.startswith("Head 1") for name in names):
        fail("the saved study has lost the bone hulls")
    note = bpy.data.texts.get(f"Read me · {job.after}")
    if note is None or TITLES[job.after] not in note.as_string():
        fail("the saved study has lost its note")


if __name__ == "__main__":
    main()
