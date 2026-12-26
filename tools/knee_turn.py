"""Say what each knee turned out beside the body asks of the hip, the knee and the ankle.

Run through Blender, for example:

    just knee-turn

Three refits turned a knee out beside the body: the eighth, the tenth and
the twelfth. Each turned a leg about the line from its hip to its ankle
and left the foot where it was, and each of their pages says that no one
has said how far a Tyrannosaurus could hold a knee out. Papers on how a
leg moves do not speak of that line. They speak of a joint's flexion,
its abduction and the rotation of a bone about its own length. How large
is each knee turn in those terms, and at which joint is it asked?

The twelfth refit's study holds every refit's animal. This opens it and
reads the leg bones of nine skins in every frame the refits counted: the
artist's, and for each of the three searches the animal it copied, that
animal with no knee turned and the animal it made. No skin is read and
no animal is moved. For each leg in each frame it gives:

- how far the thigh stands out sideways from the body, which is the
  hip's abduction, against the line through the two hips;
- how far the thigh is rotated about its own length from where it
  stands at rest, by the same joint coordinate system;
- how far the line a hinge at the knee would turn about, and the line a
  hinge at the ankle would, each lie from their mean place on the bone
  above, which is nothing for a joint that is keyed as a hinge;
- and, for an animal whose knee is turned, the turn itself set beside
  the same animal with no knee turned in the same frame: what it changes
  in the hip's flexion, abduction and rotation, what it changes at the
  knee, and what it changes in the ankle's, the ankle's hinge being the
  line across shank and foot with no knee turned.

The foot here is the rig's metatarsus bone, from the ankle to the toes.
Each turn is also split a second way, with no axis chosen for a joint,
into a twist about a bone's own length and a swing of its direction. The
run fails unless every turn it finds is the one the refit's own numbers
describe: as many frames turned, by as many degrees at most, with the
knee carried as far. `--verify` measures again and compares with the
saved numbers. `--self-test` needs no study: on a made-up rig it sets a
thigh by three known angles and reads them back, turns a knee as the
searches do and checks each angle against the arithmetic, and checks a
twist against the one Blender's own quaternions give.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import crossing_recount as recount
import knee_turn_chart as drawing
import knee_turn_maths as turning
import refit_knee_maths as knee
import refit_motion_chart as chart
import rex_knees as eighth
import rex_refit as base

VERSION = "knee-turn-v1"
REVIEW = base.SPECIES / "reviews" / VERSION
# The study that holds every refit's animal: the twelfth refit's.
STUDY = recount.STUDY
NUMBERS, CHART = "turn.json", "turn.svg"
# A leg's three bones by what they are called here, from the hip down. The foot is the metatarsus, from the ankle to the toes.
BONES = {"thigh": eighth.THIGH, "shank": eighth.SHIN, "foot": eighth.FOOT}
# Each bone and the bone above it, which sees it turn.
ABOVE = {"thigh": "pelvis", "shank": "thigh", "foot": "shank"}
# Each skin whose knee is turned, and the skin of the same animal with no knee turned that it is set beside.
TURNED = {"knees": "shared", "belly": "belly_unturned", "again": "belly_unturned", "flank": "flank_unturned", "third": "flank_unturned"}
# Skins whose legs must stand exactly as another's in every frame: a skin with no knee turned as the seventh refit's, and an animal
# that copied its knees as the animal it copied them from. Only the other is saved.
ALIKE = {"belly_unturned": "shared", "flank_unturned": "shared", "belly": "knees", "flank": "again"}
# The three searches' own animals, and the refit whose numbers describe each one's turns.
SEARCHED = {"knees": "eighth", "again": "tenth", "third": "twelfth"}
# What is measured of a leg in a frame, and what of it is saved frame by frame for each side.
HELD = ("abduction_deg", "thigh_rotation_deg", "knee_hinge_off_deg", "ankle_hinge_off_deg")
KEPT = ("abduction_deg", "thigh_rotation_deg", "ankle_hinge_off_deg")
# What a turn asks, each as a size in a frame.
ASKED = (
    "turn_deg",
    "hip_rotation_deg",
    "abduction_added_deg",
    "hip_flexion_deg",
    "hip_twist_deg",
    "hip_swing_deg",
    "knee_deg",
    "ankle_rotation_deg",
    "ankle_abduction_deg",
    "ankle_flexion_deg",
    "ankle_twist_deg",
    "ankle_swing_deg",
    "knee_moved_m",
    "knee_moved_out_m",
)
# Degrees. A turn smaller than this is no turn: a rig holds its bones to single precision.
STILL = 1e-3
# File units and parts of a turn. Two legs that should stand alike may differ by this.
SAME = 1e-5
# Degrees. A turn about the line from hip to ankle is split as the arithmetic foretells to within this.
FORETOLD = 0.02
ABOUT = {
    "abduction_deg": (
        "How far a thigh stands out sideways from the body, in degrees: the angle by which the line from hip to knee stands out of the"
        " plane across the line through the two hips. More than nothing where the knee lies farther out than its hip. It is the hip's"
        " abduction by a joint coordinate system whose first axis is the line through the hips."
    ),
    "thigh_rotation_deg": (
        "How far a thigh is rotated about its own length from where it stands at rest, in degrees, by the same joint coordinate"
        " system: read about the line from hip to knee, from the axis square to that line and to the line through the hips, to an"
        " axis the thigh carries. More than nothing where the thigh's front is turned outward. The rig's stance at rest is the"
        " artist's and is not a stance of an animal standing square, so the spread within a clip says more than either end of it."
    ),
    "hinge_off_deg": (
        "knee_hinge_off_deg and ankle_hinge_off_deg ask whether a joint is keyed as a hinge. The line a hinge would turn about lies"
        " across the two bones that meet at the joint. As the bone above sees it, that line stays where it is for a hinge. Each"
        " number is the angle between that line in a frame and its mean place over every frame of the animal with no knee turned:"
        " the artist's own frames for the artist's animal, and the seventh refit's for every refit's. The foot is the rig's"
        " metatarsus bone."
    ),
    "asked": (
        "For an animal whose knee is turned, each frame is set beside the same animal with no knee turned. turn_deg is the angle"
        " between the two stances of the thigh. hip_rotation_deg, abduction_added_deg and hip_flexion_deg are what the turn changes"
        " in the hip's three angles: the rotation outward, the abduction more, the flexion as a size. hip_twist_deg and"
        " hip_swing_deg split the same turn a second way, about the thigh's own length with no axis chosen for the joint: the"
        " twist, and how far the thigh's direction changes. knee_deg is the angle between the two stances of the shank as the"
        " thigh sees it. ankle_rotation_deg, ankle_abduction_deg and ankle_flexion_deg are what the turn changes in the ankle's"
        " three angles, each as a size, the first axis being the line across shank and foot with no knee turned, carried round"
        " with the shank: the foot is rotated inward as the shank sees it, and ankle_abduction_deg is the angle by which the foot"
        " leaves the plane a hinge would keep it in. ankle_twist_deg and ankle_swing_deg split the foot's turn, as the shank sees"
        " it, about the foot's own length. knee_moved_m is how far the knee is carried, and knee_moved_out_m how far of that is"
        " sideways, away from the body."
    ),
    "by_frame": (
        "Frame by frame, for each side, for the artist's animal, an animal with no knee turned and the three searches' animals."
        " The other four skins stand exactly as one of these in every frame, and stand_as says which."
    ),
}


def fail(message):
    raise SystemExit(f"knee turn: {message}")


def need(condition, message):
    if not condition:
        fail(message)


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the twelfth refit's study")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and chart")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="numbers only, no chart")
    parser.add_argument("--self-test", action="store_true", help="a made-up rig, no study")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


# --- one leg in one frame -------------------------------------------------------


def other(side):
    return "R" if side == "L" else "L"


def stood(rig, side):
    """One leg as the rig stands now, in the rig's own space: its joints, the way the animal faces, and the turn of the pelvis and of each bone."""
    bones = {name: rig.pose.bones[f"{bone}.{side}"] for name, bone in BONES.items()}
    pelvis = rig.pose.bones[base.PELVIS]
    out = {
        "hip": np.array(bones["thigh"].head, dtype=float),
        "knee": np.array(bones["shank"].head, dtype=float),
        "ankle": np.array(bones["foot"].head, dtype=float),
        "toe": np.array(bones["foot"].tail, dtype=float),
        "other_hip": np.array(rig.pose.bones[f"{BONES['thigh']}.{other(side)}"].head, dtype=float),
        "front": np.array(rig.pose.bones[base.HEAD].head, dtype=float) - np.array(pelvis.head, dtype=float),
        "pelvis": turning.turn_of(np.array(pelvis.matrix, dtype=float)[:3, :3]),
    }
    for name, bone in bones.items():
        out[name] = turning.turn_of(np.array(bone.matrix, dtype=float)[:3, :3])
    return out


def fronts(rest):
    """For each bone of a leg at rest, whether a rotation by the right hand about its length turns its front outward: 1, or -1."""
    out = turning.outward(rest["hip"], rest["other_hip"])
    return {name: turning.turns_front_out(rest[name][:, 1], rest["front"], out) for name in BONES}


def hip_angles(leg):
    """The hip's flexion, abduction and rotation: about the line through the two hips, with the pelvis's own length to read flexion from and the thigh's own first axis to read rotation to."""
    return turning.joint_angles(turning.outward(leg["hip"], leg["other_hip"]), leg["knee"] - leg["hip"], leg["thigh"][:, 0], leg["pelvis"][:, 1])


def hinges(leg):
    """The line a hinge at the knee would turn about as the thigh sees it, and the line a hinge at the ankle would as the shank sees it."""
    return {
        "knee": leg["thigh"].T @ turning.hinge(leg["hip"] - leg["knee"], leg["ankle"] - leg["knee"]),
        "ankle": leg["shank"].T @ turning.hinge(leg["knee"] - leg["ankle"], leg["toe"] - leg["ankle"]),
    }


def held(now, rest, way):
    """A leg in a frame: how far its thigh stands out, and how far it is rotated about its own length from where it stands at rest."""
    _, abduction, rotation = hip_angles(now)
    return {"abduction_deg": abduction, "thigh_rotation_deg": way["thigh"] * turning.wrapped(rotation - hip_angles(rest)[2])}


def asked(turned, unturned, way):
    """What a turned knee asks of a leg in a frame, set beside the same leg with no knee turned. Sizes, in degrees and file units."""
    turn = turned["thigh"] @ unturned["thigh"].T
    thigh = unturned["knee"] - unturned["hip"]
    twist, swing = turning.swing_twist(turn, thigh)
    before, after = hip_angles(unturned), hip_angles(turned)
    # Were the ankle a hinge, its axis would lie across shank and foot, and the shank would carry it round.
    axis = turning.hinge(unturned["knee"] - unturned["ankle"], unturned["toe"] - unturned["ankle"])
    carried = turned["shank"] @ unturned["shank"].T @ axis
    was = turning.joint_angles(axis, unturned["toe"] - unturned["ankle"], unturned["foot"][:, 0], unturned["shank"][:, 1])
    now = turning.joint_angles(carried, turned["toe"] - turned["ankle"], turned["foot"][:, 0], turned["shank"][:, 1])
    # The foot as the shank sees it, before and after: the turn of the ankle, in the shank's own axes.
    back = (turned["shank"].T @ turned["foot"]) @ (unturned["shank"].T @ unturned["foot"]).T
    ankle_twist, ankle_swing = turning.swing_twist(back, (unturned["shank"].T @ unturned["foot"])[:, 1])
    line = unturned["ankle"] - unturned["hip"]
    return {
        "turn_deg": turning.angle_of(turn),
        "hip_rotation_deg": way["thigh"] * turning.wrapped(after[2] - before[2]),
        "abduction_added_deg": after[1] - before[1],
        "hip_flexion_deg": abs(turning.wrapped(after[0] - before[0])),
        "hip_twist_deg": abs(twist),
        "hip_swing_deg": swing,
        "knee_deg": turning.angle_of((turned["thigh"].T @ turned["shank"]) @ (unturned["thigh"].T @ unturned["shank"]).T),
        "ankle_rotation_deg": abs(turning.wrapped(now[2] - was[2])),
        "ankle_abduction_deg": abs(now[1] - was[1]),
        "ankle_flexion_deg": abs(turning.wrapped(now[0] - was[0])),
        "ankle_twist_deg": abs(ankle_twist),
        "ankle_swing_deg": ankle_swing,
        "knee_moved_m": float(np.linalg.norm(turned["knee"] - unturned["knee"])),
        "knee_moved_out_m": turning.out_by(unturned["hip"], turned["knee"], unturned["other_hip"]) - turning.out_by(unturned["hip"], unturned["knee"], unturned["other_hip"]),
        # Not saved: which way each turns, and what ties the turn to the line it is said to be about.
        "front_out": way["thigh"] * (1 if twist > 0 else -1),
        "foot_in": way["foot"] * turning.wrapped(now[2] - was[2]) < 0 and way["foot"] * ankle_twist < 0,
        "ankle_was_on_its_hinge_deg": abs(was[1]),
        "thigh_to_line_deg": turning.between(thigh, line),
        "foot_to_line_deg": turning.between(unturned["toe"] - unturned["ankle"], line),
    }


def apart(one, two):
    """The most by which two stances of a leg differ, in any joint or any bone's turn."""
    return max(float(np.abs(one[name] - two[name]).max()) for name in one)


# --- a check that needs no study ------------------------------------------------


def turn_about(axis, degrees, through):
    """A turn of the rig's whole space about a line through a point, as Blender's own 4 by 4."""
    return Matrix.Translation(through) @ Matrix.Rotation(math.radians(degrees), 4, axis) @ Matrix.Translation([-value for value in through])


def made_up():
    """A made-up rig in an empty file: two legs of three bones each under a pelvis, and a head before it. It is left standing at rest."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Two legs under a pelvis and a head before it. The animal faces -y. The right leg stands 12 degrees out and the left knee 0.1 m in.
    lean = 0.8 * math.tan(math.radians(12.0))
    joints = {
        "L": {"hip": (0.4, 0.0, 2.0), "knee": (0.3, -0.5, 1.2), "ankle": (0.4, 0.2, 0.5), "toe": (0.4, -0.1, 0.05)},
        "R": {"hip": (-0.4, 0.0, 2.0), "knee": (-0.4 - lean, 0.0, 1.2), "ankle": (-0.4, 0.6, 0.6), "toe": (-0.45, 0.3, 0.05)},
    }
    bones = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", bones)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    pelvis = bones.edit_bones.new(base.PELVIS)
    pelvis.head, pelvis.tail = (0.0, 0.3, 2.0), (0.0, -0.3, 2.0)
    head = bones.edit_bones.new(base.HEAD)
    head.head, head.tail = (0.0, -3.0, 2.4), (0.0, -3.5, 2.4)
    head.parent = pelvis
    for side, at in joints.items():
        above = pelvis
        for name, start, end in (("thigh", "hip", "knee"), ("shank", "knee", "ankle"), ("foot", "ankle", "toe")):
            bone = bones.edit_bones.new(f"{BONES[name]}.{side}")
            bone.head, bone.tail = at[start], at[end]
            bone.parent, above = above, bone
    bpy.ops.object.mode_set(mode="OBJECT")
    for bone in rig.pose.bones:
        bone.rotation_mode = "QUATERNION"
    base.at_rest(rig)
    return rig


def self_test():
    """Set a made-up rig's thigh by three known angles, turn its knee out as the searches do, and check each angle against the arithmetic and against Blender's own quaternions."""
    rig = made_up()
    rest = {side: stood(rig, side) for side in base.SIDES}
    way = {side: fronts(rest[side]) for side in base.SIDES}
    need(way["R"] == {"thigh": 1, "shank": 1, "foot": 1} and way["L"] == {"thigh": -1, "shank": -1, "foot": -1}, "self-test: a rotation by the right hand should turn a right leg's front out and a left leg's in")
    at_rest = {side: held(rest[side], rest[side], way[side]) for side in base.SIDES}
    need(all(abs(at_rest[side]["thigh_rotation_deg"]) < STILL for side in base.SIDES), "self-test: a thigh at rest is rotated about its own length")
    need(abs(at_rest["R"]["abduction_deg"] - 12.0) < 1e-4, "self-test: a thigh that stands 12 degrees out is not measured as 12 degrees out")
    expected = -math.degrees(math.asin(0.1 / math.sqrt(0.1**2 + 0.5**2 + 0.8**2)))
    need(abs(at_rest["L"]["abduction_deg"] - expected) < 1e-4, "self-test: a knee that stands in under the body is not measured as abducted by less than nothing")

    # A thigh flexed about the line through the hips, abducted about the floating axis and rotated about its own length: the three are read back.
    for side in base.SIDES:
        thigh = rig.pose.bones[f"{BONES['thigh']}.{side}"]
        first = turning.outward(rest[side]["hip"], rest[side]["other_hip"])
        for flexed, abducted, rotated in ((25.0, 0.0, 0.0), (0.0, 9.0, 0.0), (0.0, 0.0, 21.0), (-30.0, 14.0, -18.0), (50.0, -6.0, 33.0)):
            base.at_rest(rig)
            hip = rest[side]["hip"].tolist()
            flex = turn_about(first.tolist(), flexed, hip)
            floating = np.array(flex.to_3x3(), dtype=float) @ turning.unit(np.cross(rest[side]["knee"] - rest[side]["hip"], first))
            leaned = turn_about(floating.tolist(), abducted, hip) @ flex
            long = np.array(leaned.to_3x3(), dtype=float) @ (rest[side]["knee"] - rest[side]["hip"])
            thigh.matrix = turn_about(turning.unit(long).tolist(), rotated, hip) @ leaned @ thigh.matrix
            bpy.context.view_layer.update()
            now = stood(rig, side)
            told = held(now, rest[side], way[side])
            flexion = turning.wrapped(hip_angles(now)[0] - hip_angles(rest[side])[0])
            need(
                abs(flexion - flexed) < 1e-3 and abs(told["abduction_deg"] - at_rest[side]["abduction_deg"] - abducted) < 1e-3 and abs(told["thigh_rotation_deg"] - way[side]["thigh"] * rotated) < 1e-3,
                f"self-test: a {side} thigh flexed {flexed}, abducted {abducted} and rotated {rotated} degrees is read as {flexion:.4f}, {told['abduction_deg'] - at_rest[side]['abduction_deg']:.4f} and {way[side]['thigh'] * told['thigh_rotation_deg']:.4f}",
            )
            # The three angles say all there is to say: the thigh set again from them stands as it stands.
            long_again, across_again = turning.bone_at(first, now["pelvis"][:, 1], *hip_angles(now))
            need(float(np.abs(long_again - turning.unit(now["knee"] - now["hip"])).max()) < 1e-5 and float(np.abs(across_again - now["thigh"][:, 0]).max()) < 1e-5, "self-test: a thigh set again from its three angles does not stand as it stood")
            # A joint that only flexes keeps its hinge line where it was on the bone above. This one does not only flex, but the knee below it is untouched.
            need(turning.between(hinges(now)["knee"], hinges(rest[side])["knee"]) < STILL and turning.between(hinges(now)["ankle"], hinges(rest[side])["ankle"]) < STILL, "self-test: a turn of the thigh moves the knee's or the ankle's hinge line")
    base.at_rest(rig)

    # A foot bent about its ankle's hinge keeps the hinge line, and one spun about its own length keeps it too, but one leaned sideways does not.
    for side in base.SIDES:
        foot = rig.pose.bones[f"{BONES['foot']}.{side}"]
        ankle, was = rest[side]["ankle"].tolist(), hinges(rest[side])["ankle"]
        axis = turning.hinge(rest[side]["knee"] - rest[side]["ankle"], rest[side]["toe"] - rest[side]["ankle"])
        foot.matrix = turn_about(axis.tolist(), 35.0, ankle) @ foot.matrix
        bpy.context.view_layer.update()
        need(turning.between(hinges(stood(rig, side))["ankle"], was) < STILL, "self-test: a foot bent about its hinge moves the hinge line")
        base.at_rest(rig)
        foot.matrix = turn_about(turning.unit(rest[side]["knee"] - rest[side]["ankle"]).tolist(), 20.0, ankle) @ foot.matrix
        bpy.context.view_layer.update()
        need(abs(turning.between(hinges(stood(rig, side))["ankle"], was) - 20.0) < 1e-3, "self-test: a foot turned 20 degrees about the shank does not move its hinge line by 20 degrees")
        base.at_rest(rig)

    # A knee bent about its hinge takes the shank and the foot with it. Neither joint's line moves on the bone above it: the knee's on the thigh, the ankle's on the shank.
    for side in base.SIDES:
        shank = rig.pose.bones[f"{BONES['shank']}.{side}"]
        axis = turning.hinge(rest[side]["hip"] - rest[side]["knee"], rest[side]["ankle"] - rest[side]["knee"])
        shank.matrix = turn_about(axis.tolist(), 30.0, rest[side]["knee"].tolist()) @ shank.matrix
        bpy.context.view_layer.update()
        now = stood(rig, side)
        need(float(np.linalg.norm(now["ankle"] - rest[side]["ankle"])) > 0.1, "self-test: a bent knee does not carry the ankle")
        need(turning.between(hinges(now)["knee"], hinges(rest[side])["knee"]) < STILL, "self-test: a knee bent about its hinge moves the hinge's line on the thigh")
        need(turning.between(hinges(now)["ankle"], hinges(rest[side])["ankle"]) < STILL, "self-test: a knee bent about its hinge moves the ankle's line on the shank")
        base.at_rest(rig)

    # A bone twisted about its own length and bent: the twist of its turn is the one keyed, and the one Blender's own quaternion gives.
    for name, twisted, bent in (("thigh", 17.0, 30.0), ("shank", -9.0, -40.0), ("foot", 26.0, 12.0)):
        bone = rig.pose.bones[f"{BONES[name]}.R"]
        bone.matrix_basis = Matrix.Rotation(math.radians(bent), 4, "X") @ Matrix.Rotation(math.radians(twisted), 4, "Y")
        bpy.context.view_layer.update()
        mine = turning.swing_twist(np.array(bone.matrix_basis.to_3x3(), dtype=float), (0.0, 1.0, 0.0))
        theirs = math.degrees(bone.matrix_basis.to_quaternion().to_swing_twist("Y")[1])
        need(abs(mine[0] - twisted) < 1e-3 and abs(mine[1] - abs(bent)) < 1e-3, f"self-test: a {name} twisted by {twisted} degrees and bent by {bent} is split as {mine[0]:.4f} and {mine[1]:.4f}")
        need(abs(mine[0] - theirs) < 1e-3, f"self-test: Blender's own quaternion gives a twist of {theirs:.4f} degrees where this gives {mine[0]:.4f}")
        base.at_rest(rig)

    # A knee turned out as the searches turn one: about the line from hip to ankle, with the foot left where it was.
    for side in base.SIDES:
        for given in (8.0, 24.0, 40.0):
            base.at_rest(rig)
            eighth.posed(rig, side, eighth.leg_now(rig, side), math.radians(given))
            now = stood(rig, side)
            told = asked(now, rest[side], way[side])
            need(abs(told["turn_deg"] - given) < 1e-3, f"self-test: a knee turned by {given} degrees is measured as turned by {told['turn_deg']:.4f}")
            need(told["knee_deg"] < STILL, "self-test: a turned knee bends or twists at the knee")
            need(max(float(np.abs(now[name] - rest[side][name]).max()) for name in ("hip", "ankle", "toe", "foot", "pelvis")) < SAME, "self-test: a turned knee moves the hip, the ankle or the foot")
            twist, swing = turning.foretold(given, told["thigh_to_line_deg"])
            need(abs(told["hip_twist_deg"] - twist) < 1e-3 and abs(told["hip_swing_deg"] - swing) < 1e-3, "self-test: the hip is not asked for the twist and the swing the arithmetic foretells")
            twist, swing = turning.foretold(given, told["foot_to_line_deg"])
            need(abs(told["ankle_twist_deg"] - twist) < 1e-3 and abs(told["ankle_swing_deg"] - swing) < 1e-3, "self-test: the ankle is not asked for the twist and the swing the arithmetic foretells")
            need(told["front_out"] == 1 and told["foot_in"] and told["knee_moved_out_m"] > 0, "self-test: a knee turned out does not go out, or does not turn the thigh's front out and the foot's in")
            need(told["hip_rotation_deg"] > 0 and told["abduction_added_deg"] > 0, "self-test: a knee turned out is not rotated outward and abducted at the hip")
            need(abs(told["knee_moved_m"] - knee.moved(rest[side]["hip"], rest[side]["ankle"], rest[side]["knee"], math.radians(given))) < 1e-6, "self-test: the knee is not carried as far as the chord of its circle")
            need(told["ankle_was_on_its_hinge_deg"] < STILL and told["ankle_abduction_deg"] > 1.0, "self-test: a turned knee leaves the foot on a hinge")
            # What the turn changes in the hip's angles is the difference of the two stances, and the hinge line of the ankle moves as the shank's turn moves it.
            mine = held(now, rest[side], way[side])
            need(abs(mine["abduction_deg"] - at_rest[side]["abduction_deg"] - told["abduction_added_deg"]) < 1e-9 and abs(mine["thigh_rotation_deg"] - told["hip_rotation_deg"]) < 1e-9, "self-test: what a turn adds at the hip is not the difference of the two stances")
            need(turning.between(hinges(now)["knee"], hinges(rest[side])["knee"]) < STILL, "self-test: a turned knee moves the knee's hinge line")
            need(turning.between(hinges(now)["ankle"], hinges(rest[side])["ankle"]) > 1.0, "self-test: a turned knee leaves the ankle's hinge line where it was")
    base.at_rest(rig)
    print(
        "knee turn: self-test passed · a thigh set by three known angles on each side is read back as them · a knee turned 8, 24 and 40 degrees on each side"
        " asks the hip and the ankle for the twist and swing the arithmetic foretells, and the knee for nothing · three bones twisted and bent are split as Blender's own quaternions split them"
    )


# --- the study ------------------------------------------------------------------


def spread(values, frames):
    """The least and the most of a series, and the frames they are in."""
    low, high = int(np.argmin(values)), int(np.argmax(values))
    return {"least": values[low], "most": values[high], "spread": values[high] - values[low], "at_least": frames[low], "at_most": frames[high]}


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    need(args.study.is_file(), f"{args.study} is missing: build the twelfth refit first (just rex-knees-flank)")
    jobs = {name: job for name, (job, *_) in recount.SEARCHES.items()}
    saved = {name: json.loads((job.review / "refit.json").read_text(encoding="utf-8")) for name, job in jobs.items()}
    clips = {name: recount.played(job) for name, job in jobs.items()}
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene
    rigs = {key: recount.animal(title)[0] for key, title in recount.TITLES.items()}
    scale = float(rigs["shared"].matrix_world.to_scale()[0])
    need(all(abs(scale / numbers["metres_for_one_file_unit"] - 1) <= base.VERIFY for numbers in saved.values()), f"the study is at {scale:.4f} metres a unit, and a refit's numbers are not")
    frames = {clip: saved["twelfth"]["by_frame"][clip]["frames"] for clip in base.CLIPS}
    need(all(numbers["by_frame"][clip]["frames"] == frames[clip] for numbers in saved.values() for clip in base.CLIPS), "the three refits did not count the same frames")

    for rig in rigs.values():
        base.at_rest(rig)
    scene.frame_set(0)
    bpy.context.view_layer.update()
    rest = {key: {side: stood(rig, side) for side in base.SIDES} for key, rig in rigs.items()}
    way = {key: {side: fronts(rest[key][side]) for side in base.SIDES} for key in rigs}
    need(all(way[key] == {"L": dict.fromkeys(BONES, -1), "R": dict.fromkeys(BONES, 1)} for key in rigs), "a bone at rest does not point down from its joint, so its front has no outward")
    need(all(apart(rest[key][side], rest["shared"][side]) < SAME for key in rigs if key != "original" for side in base.SIDES), "the refits' rigs do not stand alike at rest")

    # Every leg of every skin in every frame.
    stands, plays = {}, {}
    for key, (who, kind, _, _) in recount.SKINS.items():
        rig = rigs[who]
        plays[key] = {clip: clip if kind is None else clips[kind[0]][kind[1]][clip] for clip in base.CLIPS}
        stands[key] = {}
        for clip in base.CLIPS:
            action = bpy.data.actions.get(plays[key][clip])
            need(action is not None, f"the study has lost the clip '{plays[key][clip]}'")
            base.play(rig, action)
            stands[key][clip] = []
            for frame in frames[clip]:
                scene.frame_set(frame)
                bpy.context.view_layer.update()
                stands[key][clip].append({side: stood(rig, side) for side in base.SIDES})
        base.at_rest(rig)
    for key, as_key in ALIKE.items():
        worst = max(apart(mine[side], theirs[side]) for clip in base.CLIPS for mine, theirs in zip(stands[key][clip], stands[as_key][clip], strict=True) for side in base.SIDES)
        need(worst < SAME, f"{recount.CALLED[key]} does not stand as {recount.CALLED[as_key]} in every frame: they differ by {worst:.2e}")

    kept = [key for key in recount.SKINS if key not in ALIKE]
    # Where a hinge's line lies on the bone above, in every frame, and its mean place with no knee turned: the artist's own frames, and the seventh refit's for every refit.
    lines = {key: {clip: [{side: hinges(now[side]) for side in base.SIDES} for now in stands[key][clip]] for clip in base.CLIPS} for key in kept}
    mean = {
        key: {side: {joint: turning.unit(np.sum([one[side][joint] for clip in base.CLIPS for one in lines[key][clip]], axis=0)) for joint in ("knee", "ankle")} for side in base.SIDES}
        for key in ("original", "shared")
    }
    by_frame = {clip: {"frames": frames[clip]} for clip in base.CLIPS}
    legs = {}
    for key in kept:
        who = recount.SKINS[key][0]
        middle = mean["original" if key == "original" else "shared"]
        legs[key] = {}
        for clip in base.CLIPS:
            series = {what: {} for what in HELD}
            for side in base.SIDES:
                told = [held(now[side], rest[who][side], way[who][side]) for now in stands[key][clip]]
                series["abduction_deg"][side] = [one["abduction_deg"] for one in told]
                series["thigh_rotation_deg"][side] = [one["thigh_rotation_deg"] for one in told]
                for joint in ("knee", "ankle"):
                    series[f"{joint}_hinge_off_deg"][side] = [turning.between(one[side][joint], middle[side][joint]) for one in lines[key][clip]]
            by_frame[clip][key] = {what: series[what] for what in KEPT}
            legs[key][clip] = {side: {what: spread(series[what][side], frames[clip]) for what in HELD} for side in base.SIDES}

    # Each turned knee, set beside the same animal with no knee turned.
    still = ("hip", "ankle", "toe", "foot", "pelvis")
    turns, ties = {}, {"foretold": 0.0, "moved": 0.0, "bone_off_its_joints": 0.0, "two_ways": 0.0}
    for key, name in SEARCHED.items():
        before, who = TURNED[key], recount.SKINS[key][0]
        described = saved[name]["turned"]
        turns[key] = {"beside": before, "refit": jobs[name].version, "clips": {}}
        for clip in base.CLIPS:
            sides = {}
            for side in base.SIDES:
                both = list(zip(stands[key][clip], stands[before][clip], strict=True))
                told = [asked(now[side], was[side], way[who][side]) for now, was in both]
                turned = [at for at, one in enumerate(told) if one["turn_deg"] > STILL]
                moved = max(apart({part: now[side][part] for part in still}, {part: was[side][part] for part in still}) for now, was in both)
                need(moved < SAME, f"a knee turn of {recount.CALLED[key]} moves the hip, the ankle or the foot in {clip}: by {moved:.2e}")
                ties["moved"] = max(ties["moved"], moved)
                theirs = described.get(clip, {}).get("sides", {}).get(side)
                need((theirs is None) == (not turned), f"{jobs[name].version} and the study disagree on whether the {side} knee is turned in {clip}")
                if not turned:
                    continue
                need(all(told[at]["front_out"] == 1 and told[at]["foot_in"] and told[at]["knee_moved_out_m"] > 0 and told[at]["hip_rotation_deg"] > 0 for at in turned), f"a {side} knee of {recount.CALLED[key]} is turned inward in {clip}")
                for at in turned:
                    one = told[at]
                    ties["foretold"] = max(
                        ties["foretold"],
                        *(abs(a - b) for a, b in zip((one["hip_twist_deg"], one["hip_swing_deg"]), turning.foretold(one["turn_deg"], one["thigh_to_line_deg"]), strict=True)),
                        *(abs(a - b) for a, b in zip((one["ankle_twist_deg"], one["ankle_swing_deg"]), turning.foretold(one["turn_deg"], one["foot_to_line_deg"]), strict=True)),
                    )
                    ties["two_ways"] = max(ties["two_ways"], abs(one["hip_rotation_deg"] - one["hip_twist_deg"]), abs(one["ankle_rotation_deg"] - one["ankle_twist_deg"]))
                most = max(turned, key=lambda at: told[at]["turn_deg"])
                unturned_key = before if before in kept else ALIKE[before]
                mine = {
                    "frames_turned": len(turned),
                    "frame_of_the_largest_turn": frames[clip][most],
                    "most": {what: max(told[at][what] for at in turned) * (scale if what.endswith("_m") else 1.0) for what in ASKED},
                    "at_the_largest_turn": {what: told[most][what] * (scale if what.endswith("_m") else 1.0) for what in ASKED},
                    "mean_turn_deg_where_turned": float(np.mean([told[at]["turn_deg"] for at in turned])),
                    "most_abduction_deg": max(by_frame[clip][key]["abduction_deg"][side]),
                    "most_abduction_deg_with_no_knee_turned": max(by_frame[clip][unturned_key]["abduction_deg"][side]),
                }
                # The turn is the one the refit's own numbers describe.
                need(theirs["frames_turned"] == mine["frames_turned"], f"{jobs[name].version} turned the {side} knee in {theirs['frames_turned']} frames of {clip}, and the study has it turned in {mine['frames_turned']}")
                need(abs(theirs["given_deg"]["most"] - mine["most"]["turn_deg"]) < 0.01, f"{jobs[name].version} turned the {side} knee by {theirs['given_deg']['most']} degrees at most in {clip}, and the study has {mine['most']['turn_deg']:.4f}")
                need(abs(theirs["knee_moved_m"]["most"] - mine["most"]["knee_moved_m"]) <= base.VERIFY * theirs["knee_moved_m"]["most"], f"{jobs[name].version} carried the {side} knee {theirs['knee_moved_m']['most']} m at most in {clip}, and the study has {mine['most']['knee_moved_m']:.5f}")
                sides[side] = mine
            if sides:
                turns[key]["clips"][clip] = sides
    need(ties["foretold"] < FORETOLD, f"a turn is not split as a turn about the line from hip to ankle is: off by {ties['foretold']:.4f} degrees")
    for key in kept:
        for clip in base.CLIPS:
            for now in stands[key][clip]:
                for side in base.SIDES:
                    for name, start, end in (("thigh", "hip", "knee"), ("shank", "knee", "ankle"), ("foot", "ankle", "toe")):
                        ties["bone_off_its_joints"] = max(ties["bone_off_its_joints"], turning.between(now[side][name][:, 1], now[side][end] - now[side][start]))
    need(ties["bone_off_its_joints"] < 0.01, f"a bone's own length does not run between its joints: off by {ties['bone_off_its_joints']:.4f} degrees")

    def at_rest_of(key):
        one = rest[key]["R"]
        left = rest[key]["L"]
        return {
            "hips_apart_m": float(np.linalg.norm(one["hip"] - one["other_hip"])) * scale,
            "thigh_m": float(np.linalg.norm(one["knee"] - one["hip"])) * scale,
            "shank_m": float(np.linalg.norm(one["ankle"] - one["knee"])) * scale,
            "foot_m": float(np.linalg.norm(one["toe"] - one["ankle"])) * scale,
            "abduction_deg": {side: turning.abduction(rest[key][side]["hip"], rest[key][side]["knee"], rest[key][side]["other_hip"]) for side in base.SIDES},
            # How far from mirror images the two legs stand at rest: the angle between one foot and the other mirrored.
            "feet_off_mirrored_deg": turning.between(one["toe"] - one["ankle"], (left["toe"] - left["ankle"]) * np.array([-1.0, 1.0, 1.0])),
        }

    every = sum(len(frames[clip]) for clip in base.CLIPS)
    numbers = base.tidy(
        {
            "about": ABOUT,
            "version": VERSION,
            "study": args.study.name,
            "metres_for_one_file_unit": scale,
            "settings": {"no_turn_under_deg": STILL, "alike_within": SAME, "foretold_within_deg": FORETOLD, "a_stance_is_a_turn_within": turning.SLACK},
            "frames": {clip: len(frames[clip]) for clip in base.CLIPS},
            "frames_in_all": every,
            "at_rest": {"the_artists_rig": at_rest_of("original"), "the_refits_rig": at_rest_of("shared")},
            "stand_as": {key: {"stands_as": as_key, "called": recount.CALLED[key]} for key, as_key in ALIKE.items()},
            "skins": {key: {"animal": recount.CALLED[key], "plays": plays[key], "legs": legs[key]} for key in kept},
            "turns": turns,
            "checks": {
                "most_a_turn_differs_from_one_about_the_line_from_hip_to_ankle_deg": ties["foretold"],
                "most_the_two_ways_of_telling_a_rotation_differ_deg": ties["two_ways"],
                "most_a_bones_length_lies_off_the_line_between_its_joints_deg": ties["bone_off_its_joints"],
                "every_turn_is_the_one_its_refit_describes": True,
                "every_turn_turns_the_thighs_front_out_and_the_foots_in": True,
            },
            "by_frame": by_frame,
        }
    )
    for key, one in numbers["turns"].items():
        for clip, sides in one["clips"].items():
            for side, told in sides.items():
                most = told["most"]
                print(
                    f"knee turn: {recount.CALLED[key]} · {clip} · {side} · {told['frames_turned']} frames turned, by {most['turn_deg']}° at most ·"
                    f" hip: rotation {most['hip_rotation_deg']}°, abduction +{most['abduction_added_deg']}° to {told['most_abduction_deg']}°, flexion {most['hip_flexion_deg']}° (split: twist {most['hip_twist_deg']}°, swing {most['hip_swing_deg']}°) ·"
                    f" knee: {most['knee_deg']}° · ankle: rotation {most['ankle_rotation_deg']}°, abduction {most['ankle_abduction_deg']}°, flexion {most['ankle_flexion_deg']}° (split: twist {most['ankle_twist_deg']}°, swing {most['ankle_swing_deg']}°) ·"
                    f" knee carried {most['knee_moved_m']} m, {most['knee_moved_out_m']} m of it outward"
                )
    for key in ("original", "shared", "third"):
        for joint in ("knee", "ankle"):
            print(f"knee turn: {recount.CALLED[key]} · the {joint}'s hinge line strays from its mean place by at most " + ", ".join(f"{max(numbers['skins'][key]['legs'][clip][side][f'{joint}_hinge_off_deg']['most'] for clip in base.CLIPS)}° ({side})" for side in base.SIDES))
    out = args.out / NUMBERS
    drawn = chart.figure(drawing.shaped(numbers), **drawing.DRAWN)
    if args.verify:
        need(out.is_file(), f"{out} is missing")
        gaps = base.differing(numbers, json.loads(out.read_text(encoding="utf-8")))
        need(not gaps, f"the numbers differ from {NUMBERS}: " + "; ".join(gaps[:6]))
        need(args.no_views or (args.out / CHART).read_text(encoding="utf-8") == drawn, f"{CHART} is not what the numbers draw")
        print(f"knee turn: the numbers agree with {NUMBERS}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.no_views:
        (args.out / CHART).write_text(drawn, encoding="utf-8")
        print(f"knee turn: drew {args.out / CHART}")
    print(f"knee turn: wrote {out}")


if __name__ == "__main__":
    main()
