"""Say what the knees turned with the thighs held ask of each joint, and what a knee that took part of a turn would leave the ankle.

Run through Blender, for example:

    just knee-turn-held

The knee-turn study said what a knee turned out beside the body asks of
a leg's joints, for the three refits that turned one. The thirteenth
refit then turned the knees again with one limit: no thigh farther out
sideways than the artist's own animal ever holds one. Its page says what
that left unmeasured: a turn asks more of the hip's rotation about the
thigh's own length than of its abduction, and takes the ankle out of the
plane a hinge would keep it in, and neither was read for that animal.

This opens the thirteenth refit's study, which holds every refit's
animal, and reads the leg bones of four of them in every frame the
refits counted: the artist's, a refit with no knee turned, the twelfth
refit's and the thirteenth's. It reads them as `knee_turn.py` does, with
that tool's own code, so the two refits are told in the same terms, and
the run fails unless the twelfth refit's animal measures here as that
study saved it. No skin is read and no animal is moved.

It then asks one thing the first study left open. The searches turn the
thigh and the shank as one and turn the foot back, so the whole of the
foot's turn is asked of the ankle. The first study read reports that
living birds' knees rotate, and said that a turn that let the knee take
part of the answer was not tried. A hinge's axis is one line in both the
bones it joins. So for each turned frame the ankle's axis, which is the
line across shank and foot with no knee turned, is carried by the shank
and by the foot, and the angle between the two places it then lies is
how far the ankle is from having turned as a hinge. Spinning the shank
about its own length is rotation at the knee, and it carries the axis
round a circle. The spin that brings the two places nearest is found,
with what is then left: the least the ankle can be off a hinge whatever
is asked of the knee, while the hip, the knee and the foot stay where
the search put them. Nothing is built with that spin. It is what a turn
would ask, read from the bones.

`--verify` measures again and compares with the saved numbers.
`--self-test` needs no study: on a made-up rig it turns a knee as the
searches do, spins the shank in Blender by the spin found and puts the
foot back, and checks that the ankle is then as far off its axis as was
foretold, that no spin a degree either side does better, and that the
knee has been asked for that rotation about the shank's length and for
nothing else.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import crossing_recount as recount
import knee_turn as first
import knee_turn_chart as drawing
import knee_turn_maths as turning
import refit_motion_chart as chart
import rex_knees as eighth
import rex_knees_flank as twelfth
import rex_knees_held as thirteenth
import rex_refit as base

VERSION = "knee-turn-v2"
REVIEW = base.SPECIES / "reviews" / VERSION
# The study that holds every refit's animal: the thirteenth refit's.
STUDY = thirteenth.JOB.build / thirteenth.JOB.saved_as
NUMBERS, CHART = "turn.json", "turn.svg"
# The two searches read, by the refit that ran each.
JOBS = {"twelfth": twelfth.JOB, "thirteenth": thirteenth.JOB}
# The animals read, by the names the refits' own jobs give them.
TITLES = {
    "original": eighth.TITLES["original"],
    "shared": eighth.TITLES["shared"],
    "flank": twelfth.TITLES["flank"],
    "third": twelfth.TITLES["third"],
    "held": thirteenth.TITLES["held"],
}
# Each stance read: the animal whose rig it is, and the search and the kind of clip it plays (none: the artist's own).
SKINS = {
    "original": ("original", None),
    "shared": ("shared", ("twelfth", "unturned")),
    "flank_unturned": ("flank", ("twelfth", "unturned")),
    "third": ("third", ("twelfth", "turned")),
    "held_unturned": ("held", ("thirteenth", "unturned")),
    "held": ("held", ("thirteenth", "turned")),
}
CALLED = {
    "original": "the artist's animal",
    "shared": "the seventh refit's animal, with no knee turned",
    "flank_unturned": "the eleventh refit's skin with no knee turned",
    "third": "the twelfth refit's animal",
    "held_unturned": "the thirteenth refit's animal with no knee turned",
    "held": "the thirteenth refit's animal",
}
# Each animal whose knee is turned, and the same animal with no knee turned that it is set beside.
TURNED = {"third": "flank_unturned", "held": "held_unturned"}
# Stances that must be exactly another's in every frame. Only the other is saved.
ALIKE = {"flank_unturned": "shared", "held_unturned": "shared"}
# The two searches' own animals, and the refit whose numbers describe each one's turns.
SEARCHED = {"third": "twelfth", "held": "thirteenth"}
# What the first study saved of the twelfth refit's animal, which this run must measure again.
FIRST = ROOT / "species" / "tyrannosaurus-rex" / "reviews" / first.VERSION / first.NUMBERS
# What sharing a turn with the knee would leave, each as a size in a frame, beside what the first study asked of a turn.
SHARED = ("ankle_off_its_axis_deg", "ankle_off_its_axis_at_least_deg", "knee_rotation_for_that_deg")
# What decides the least: how far the shank leans from the line the knee is turned about. It is a size of the leg before the turn.
LEAN = "shank_to_line_deg"
ASKED = (*first.ASKED, *SHARED, LEAN)
# Degrees. The least an ankle can be off its axis is told two ways, from the bones' turns and from where the joints lie, and a rig
# holds both to single precision.
LEANS = 1e-3
ABOUT = {
    "abduction_deg": first.ABOUT["abduction_deg"],
    "thigh_rotation_deg": first.ABOUT["thigh_rotation_deg"],
    "hinge_off_deg": first.ABOUT["hinge_off_deg"],
    "asked": first.ABOUT["asked"],
    "shared": (
        "A hinge's axis is one line in both the bones it joins. For a frame with a knee turned, the ankle's axis is taken as the line across"
        " shank and foot in the same frame with no knee turned. The shank carries it to one place and the foot, which the searches leave"
        " where it was, holds it in another. ankle_off_its_axis_deg is the angle between the two: how far the ankle is from having turned as"
        " a hinge, as the search built it. A shank spun about its own length, which is rotation at the knee, carries the axis round a circle."
        " ankle_off_its_axis_at_least_deg is the nearest that circle comes to where the foot holds the axis, which is the least the ankle"
        " can be off a hinge whatever is asked of the knee, and knee_rotation_for_that_deg is the spin that reaches it. In every frame it"
        " turns the shank's front inward. Nothing was built with that spin. shank_to_line_deg is the angle, before the turn, between the"
        " shank and the line from hip to ankle that the knee is turned about. The least is decided by the turn and by that lean, and the"
        " run requires it to be what Rodrigues' formula for a turned line foretells from them."
    ),
    "by_frame": (
        "Frame by frame, for each side, for the artist's animal, a refit with no knee turned and the twelfth and thirteenth refits' animals."
        " The two refits also have what sharing a turn with the knee would leave, which is nothing in a frame with no knee turned. The"
        " other stances read are exactly the refit's with no knee turned in every frame, and stand_as says which."
    ),
}


def fail(message):
    raise SystemExit(f"knee turn held: {message}")


def need(condition, message):
    if not condition:
        fail(message)


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the thirteenth refit's study")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and chart")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="numbers only, no chart")
    parser.add_argument("--self-test", action="store_true", help="a made-up rig, no study")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


# --- one leg in one frame -------------------------------------------------------


def ankle_axis(leg):
    """The line a hinge at the ankle would turn about: across shank and foot."""
    return turning.hinge(leg["knee"] - leg["ankle"], leg["toe"] - leg["ankle"])


def shared(turned, unturned, way):
    """What a turned knee leaves the ankle, as built and were the knee to take what it can of the turn. Sizes, in degrees."""
    axis = ankle_axis(unturned)
    above, below = (unturned["shank"], turned["shank"]), (unturned["foot"], turned["foot"])
    spin, least = turning.least_off_its_axis(above, below, axis)
    # The turn the search gave, by the right hand about the line from hip to ankle, and the shank's length before it.
    line, length = unturned["ankle"] - unturned["hip"], unturned["ankle"] - unturned["knee"]
    given, strays = turning.swing_twist(turned["shank"] @ unturned["shank"].T, line)
    return {
        "ankle_off_its_axis_deg": turning.off_its_axis(above, below, axis),
        "ankle_off_its_axis_at_least_deg": least,
        "knee_rotation_for_that_deg": abs(spin),
        LEAN: turning.between(length, line),
        # Not saved: the spin itself, whether it turns the shank's front outward, and the least as the turn alone foretells it.
        "spin_deg": spin,
        "shank_front_out": way["shank"] * spin > 0,
        "least_foretold_deg": turning.least_foretold(given, line, length, axis),
        "line_strays_deg": strays,
    }


def knee_angles(leg, axis):
    """The knee's flexion, abduction and rotation about an axis the thigh carries, with the thigh's length to read flexion from and the shank's own first axis to read rotation to."""
    return turning.joint_angles(axis, leg["ankle"] - leg["knee"], leg["shank"][:, 0], leg["thigh"][:, 1])


# --- a check that needs no study ------------------------------------------------


def self_test():
    """Turn a made-up knee as the searches do, spin its shank in Blender by the spin found, and check the ankle and the knee against the arithmetic."""
    rig = first.made_up()
    rest = {side: first.stood(rig, side) for side in base.SIDES}
    way = {side: first.fronts(rest[side]) for side in base.SIDES}
    tried = 0
    for side in base.SIDES:
        shank, foot = (rig.pose.bones[f"{first.BONES[name]}.{side}"] for name in ("shank", "foot"))
        axis = ankle_axis(rest[side])
        need(shared(rest[side], rest[side], way[side])["ankle_off_its_axis_deg"] < first.STILL, "self-test: a leg at rest is off its ankle's axis")
        for given in (8.0, 24.0, 40.0):
            base.at_rest(rig)
            eighth.posed(rig, side, eighth.leg_now(rig, side), math.radians(given))
            now = first.stood(rig, side)
            told = shared(now, rest[side], way[side])
            spin, least = told["spin_deg"], told["ankle_off_its_axis_at_least_deg"]
            need(told["ankle_off_its_axis_deg"] > 1.0, "self-test: a turned knee leaves the ankle on its axis")
            need(least <= told["ankle_off_its_axis_deg"] + 1e-9 and abs(spin) > 1.0, "self-test: sharing a turn with the knee leaves the ankle farther off its axis, or asks the knee for nothing")
            # The axis leans out of the plane across the shank by what is left, and nothing the shank does about its own length changes that.
            lean = abs(turning.off_the_hinge(now["ankle"] - now["knee"], axis))
            need(abs(least - lean) < LEANS, f"self-test: the least is {least:.6f} degrees and the axis leans {lean:.6f} out of the plane across the shank")
            need(abs(least - told["least_foretold_deg"]) < LEANS and told["line_strays_deg"] < LEANS, f"self-test: the least is {least:.6f} degrees and the turn alone foretells {told['least_foretold_deg']:.6f}")
            # Spin the shank in Blender, put the foot back where it was, and read the leg again.
            kept = foot.matrix.copy()
            length = turning.unit(now["ankle"] - now["knee"])
            before = knee_angles(now, now["thigh"] @ rest[side]["thigh"].T @ turning.hinge(rest[side]["hip"] - rest[side]["knee"], rest[side]["ankle"] - rest[side]["knee"]))
            off = {}
            for more in (-1.0, 0.0, 1.0):
                base.at_rest(rig)
                eighth.posed(rig, side, eighth.leg_now(rig, side), math.radians(given))
                shank.matrix = first.turn_about(length.tolist(), spin + more, now["knee"].tolist()) @ shank.matrix
                bpy.context.view_layer.update()
                foot.matrix = kept
                bpy.context.view_layer.update()
                again = first.stood(rig, side)
                need(max(float(np.abs(again[name] - now[name]).max()) for name in ("hip", "knee", "ankle", "toe", "foot", "thigh", "pelvis")) < first.SAME, "self-test: a spun shank moves a joint, the thigh or the foot")
                off[more] = turning.off_its_axis((rest[side]["shank"], again["shank"]), (rest[side]["foot"], again["foot"]), axis)
                need(abs(off[more] - turning.off_its_axis((rest[side]["shank"], now["shank"]), (rest[side]["foot"], now["foot"]), axis, spin + more)) < 1e-3, "self-test: a shank spun in Blender does not carry the axis where the arithmetic has it")
                if more == 0.0:
                    after = knee_angles(again, now["thigh"] @ rest[side]["thigh"].T @ turning.hinge(rest[side]["hip"] - rest[side]["knee"], rest[side]["ankle"] - rest[side]["knee"]))
                    need(abs(turning.wrapped(after[0] - before[0])) < 1e-3 and abs(after[1] - before[1]) < 1e-3, "self-test: a shank spun about its own length flexes the knee or leans it sideways")
                    need(abs(turning.wrapped(after[2] - before[2]) - spin) < 1e-3, f"self-test: a shank spun by {spin:.4f} degrees is read at the knee as rotated by {turning.wrapped(after[2] - before[2]):.4f}")
            need(abs(off[0.0] - least) < 1e-3, f"self-test: with the shank spun the ankle is {off[0.0]:.4f} degrees off its axis, and {least:.4f} was foretold")
            need(off[-1.0] > off[0.0] and off[1.0] > off[0.0], "self-test: a spin a degree to one side leaves the ankle nearer a hinge")
            need(not told["shank_front_out"], "self-test: the spin turns the shank's front outward")
            tried += 1
    base.at_rest(rig)
    print(
        f"knee turn held: self-test passed · {tried} knees turned 8, 24 and 40 degrees on each side · a shank spun in Blender by the spin found leaves the ankle as far off its axis"
        " as foretold, and a degree either side leaves it farther · the knee is asked for that rotation about the shank's length and for nothing else"
    )


# --- the study ------------------------------------------------------------------


def most_of(values, frames):
    """The most of a series, and the frame it is in."""
    at = int(np.argmax(values))
    return {"most": values[at], "at_most": frames[at]}


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    need(args.study.is_file(), f"{args.study} is missing: build the thirteenth refit first (just rex-knees-held)")
    need(FIRST.is_file(), f"{FIRST} is missing")
    saved = {name: json.loads((job.review / "refit.json").read_text(encoding="utf-8")) for name, job in JOBS.items()}
    earlier = json.loads(FIRST.read_text(encoding="utf-8"))
    clips = {name: recount.played(job) for name, job in JOBS.items()}
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene
    rigs = {key: recount.animal(title)[0] for key, title in TITLES.items()}
    scale = float(rigs["shared"].matrix_world.to_scale()[0])
    need(all(abs(scale / numbers["metres_for_one_file_unit"] - 1) <= base.VERIFY for numbers in (*saved.values(), earlier)), f"the study is at {scale:.4f} metres a unit, and a saved table is not")
    frames = {clip: saved["thirteenth"]["by_frame"][clip]["frames"] for clip in base.CLIPS}
    need(all(saved["twelfth"]["by_frame"][clip]["frames"] == frames[clip] == earlier["by_frame"][clip]["frames"] for clip in base.CLIPS), "the refits and the first study did not read the same frames")
    held_to = saved["thirteenth"]["settings"]["held_to_deg"]

    for rig in rigs.values():
        base.at_rest(rig)
    scene.frame_set(0)
    bpy.context.view_layer.update()
    rest = {key: {side: first.stood(rig, side) for side in base.SIDES} for key, rig in rigs.items()}
    way = {key: {side: first.fronts(rest[key][side]) for side in base.SIDES} for key in rigs}
    need(all(way[key] == {"L": dict.fromkeys(first.BONES, -1), "R": dict.fromkeys(first.BONES, 1)} for key in rigs), "a bone at rest does not point down from its joint, so its front has no outward")
    need(all(first.apart(rest[key][side], rest["shared"][side]) < first.SAME for key in rigs if key != "original" for side in base.SIDES), "the refits' rigs do not stand alike at rest")

    # Every leg of every stance in every frame.
    stands, plays = {}, {}
    for key, (who, kind) in SKINS.items():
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
                stands[key][clip].append({side: first.stood(rig, side) for side in base.SIDES})
        base.at_rest(rig)
    for key, as_key in ALIKE.items():
        worst = max(first.apart(mine[side], theirs[side]) for clip in base.CLIPS for mine, theirs in zip(stands[key][clip], stands[as_key][clip], strict=True) for side in base.SIDES)
        need(worst < first.SAME, f"{CALLED[key]} does not stand as {CALLED[as_key]} in every frame: they differ by {worst:.2e}")

    kept = [key for key in SKINS if key not in ALIKE]
    lines = {key: {clip: [{side: first.hinges(now[side]) for side in base.SIDES} for now in stands[key][clip]] for clip in base.CLIPS} for key in kept}
    mean = {
        key: {side: {joint: turning.unit(np.sum([one[side][joint] for clip in base.CLIPS for one in lines[key][clip]], axis=0)) for joint in ("knee", "ankle")} for side in base.SIDES}
        for key in ("original", "shared")
    }
    by_frame = {clip: {"frames": frames[clip]} for clip in base.CLIPS}
    legs = {}
    for key in kept:
        who = SKINS[key][0]
        middle = mean["original" if key == "original" else "shared"]
        legs[key] = {}
        for clip in base.CLIPS:
            series = {what: {} for what in first.HELD}
            for side in base.SIDES:
                told = [first.held(now[side], rest[who][side], way[who][side]) for now in stands[key][clip]]
                series["abduction_deg"][side] = [one["abduction_deg"] for one in told]
                series["thigh_rotation_deg"][side] = [one["thigh_rotation_deg"] for one in told]
                for joint in ("knee", "ankle"):
                    series[f"{joint}_hinge_off_deg"][side] = [turning.between(one[side][joint], middle[side][joint]) for one in lines[key][clip]]
            by_frame[clip][key] = {what: series[what] for what in first.KEPT}
            legs[key][clip] = {side: {what: first.spread(series[what][side], frames[clip]) for what in first.HELD} for side in base.SIDES}

    # Each turned knee, set beside the same animal with no knee turned.
    still = ("hip", "ankle", "toe", "foot", "pelvis")
    turns, ties = {}, {"foretold": 0.0, "moved": 0.0, "two_ways": 0.0, "least_is_the_lean": 0.0, "least_foretold": 0.0}
    for key, name in SEARCHED.items():
        before, who = TURNED[key], SKINS[key][0]
        described = saved[name]["turned"]
        turns[key] = {"beside": ALIKE[before], "refit": JOBS[name].version, "clips": {}}
        for clip in base.CLIPS:
            sides = {}
            by_frame[clip][key].update({what: {} for what in SHARED})
            for side in base.SIDES:
                both = list(zip(stands[key][clip], stands[before][clip], strict=True))
                told = [{**first.asked(now[side], was[side], way[who][side]), **shared(now[side], was[side], way[who][side])} for now, was in both]
                turned = [at for at, one in enumerate(told) if one["turn_deg"] > first.STILL]
                for what in SHARED:
                    by_frame[clip][key][what][side] = [one[what] if at in turned else 0.0 for at, one in enumerate(told)]
                moved = max(first.apart({part: now[side][part] for part in still}, {part: was[side][part] for part in still}) for now, was in both)
                need(moved < first.SAME, f"a knee turn of {CALLED[key]} moves the hip, the ankle or the foot in {clip}: by {moved:.2e}")
                ties["moved"] = max(ties["moved"], moved)
                theirs = described.get(clip, {}).get("sides", {}).get(side)
                need((theirs is None) == (not turned), f"{JOBS[name].version} and the study disagree on whether the {side} knee is turned in {clip}")
                if not turned:
                    continue
                need(all(told[at]["front_out"] == 1 and not told[at]["shank_front_out"] and told[at]["foot_in"] and told[at]["knee_moved_out_m"] > 0 and told[at]["hip_rotation_deg"] > 0 for at in turned), f"a {side} knee of {CALLED[key]} is not turned out in {clip}, or the knee's share would turn the shank's front out")
                for at in turned:
                    one, (now, was) = told[at], both[at]
                    ties["foretold"] = max(
                        ties["foretold"],
                        *(abs(a - b) for a, b in zip((one["hip_twist_deg"], one["hip_swing_deg"]), turning.foretold(one["turn_deg"], one["thigh_to_line_deg"]), strict=True)),
                        *(abs(a - b) for a, b in zip((one["ankle_twist_deg"], one["ankle_swing_deg"]), turning.foretold(one["turn_deg"], one["foot_to_line_deg"]), strict=True)),
                    )
                    ties["two_ways"] = max(ties["two_ways"], abs(one["hip_rotation_deg"] - one["hip_twist_deg"]), abs(one["ankle_rotation_deg"] - one["ankle_twist_deg"]))
                    # The least is how far the axis leans out of the plane across the turned shank, and the spin found reaches it.
                    axis = ankle_axis(was[side])
                    lean = abs(turning.off_the_hinge(now[side]["ankle"] - now[side]["knee"], axis))
                    reached = turning.off_its_axis((was[side]["shank"], now[side]["shank"]), (was[side]["foot"], now[side]["foot"]), axis, one["spin_deg"])
                    ties["least_is_the_lean"] = max(ties["least_is_the_lean"], abs(one["ankle_off_its_axis_at_least_deg"] - lean), abs(reached - one["ankle_off_its_axis_at_least_deg"]))
                    ties["least_foretold"] = max(ties["least_foretold"], abs(one["least_foretold_deg"] - one["ankle_off_its_axis_at_least_deg"]))
                    need(one["knee_rotation_for_that_deg"] <= one["turn_deg"] + 1e-6, f"the knee's share of a turn of {one['turn_deg']:.3f} degrees is {one['knee_rotation_for_that_deg']:.3f}, which is more than the turn")
                    need(one["ankle_off_its_axis_at_least_deg"] <= one["ankle_off_its_axis_deg"] + 1e-9, "sharing a turn with the knee leaves an ankle farther off its axis than the search built it")
                most = max(turned, key=lambda at: told[at]["turn_deg"])
                far = max(turned, key=lambda at: told[at]["ankle_off_its_axis_deg"])
                mine = {
                    "frames_turned": len(turned),
                    "frame_of_the_largest_turn": frames[clip][most],
                    "most": {what: max(told[at][what] for at in turned) * (scale if what.endswith("_m") else 1.0) for what in ASKED},
                    "at_the_largest_turn": {what: told[most][what] * (scale if what.endswith("_m") else 1.0) for what in ASKED},
                    "frame_where_the_ankle_is_farthest_off_its_axis": frames[clip][far],
                    "where_the_ankle_is_farthest_off_its_axis": {what: told[far][what] for what in ("turn_deg", *SHARED, LEAN)},
                    "mean_turn_deg_where_turned": float(np.mean([told[at]["turn_deg"] for at in turned])),
                    "mean_where_turned": {what: float(np.mean([told[at][what] for at in turned])) for what in (*SHARED, LEAN)},
                    "frames_the_ankle_is_left_off_its_axis_by_more_than": {f"{over}_deg": sum(told[at]["ankle_off_its_axis_at_least_deg"] > over for at in turned) for over in (5, 10)},
                    "most_abduction_deg": max(by_frame[clip][key]["abduction_deg"][side]),
                    "most_abduction_deg_with_no_knee_turned": max(by_frame[clip]["shared"]["abduction_deg"][side]),
                    "most_abduction_deg_in_the_artists_animal": max(by_frame[clip]["original"]["abduction_deg"][side]),
                    "thigh_rotated_outward_deg": most_of(by_frame[clip][key]["thigh_rotation_deg"][side], frames[clip]),
                    "thigh_rotated_outward_deg_with_no_knee_turned": most_of(by_frame[clip]["shared"]["thigh_rotation_deg"][side], frames[clip]),
                    "thigh_rotated_outward_deg_in_the_artists_animal": most_of(by_frame[clip]["original"]["thigh_rotation_deg"][side], frames[clip]),
                }
                # The turn is the one the refit's own numbers describe.
                need(theirs["frames_turned"] == mine["frames_turned"], f"{JOBS[name].version} turned the {side} knee in {theirs['frames_turned']} frames of {clip}, and the study has it turned in {mine['frames_turned']}")
                need(abs(theirs["given_deg"]["most"] - mine["most"]["turn_deg"]) < 0.01, f"{JOBS[name].version} turned the {side} knee by {theirs['given_deg']['most']} degrees at most in {clip}, and the study has {mine['most']['turn_deg']:.4f}")
                need(abs(theirs["knee_moved_m"]["most"] - mine["most"]["knee_moved_m"]) <= base.VERIFY * theirs["knee_moved_m"]["most"], f"{JOBS[name].version} carried the {side} knee {theirs['knee_moved_m']['most']} m at most in {clip}, and the study has {mine['most']['knee_moved_m']:.5f}")
                sides[side] = mine
            if sides:
                turns[key]["clips"][clip] = sides
    need(ties["foretold"] < first.FORETOLD, f"a turn is not split as a turn about the line from hip to ankle is: off by {ties['foretold']:.4f} degrees")
    need(ties["least_is_the_lean"] < LEANS, f"the least an ankle is off its axis is not the lean of the axis out of the plane across the shank: off by {ties['least_is_the_lean']:.2e} degrees")
    need(ties["least_foretold"] < LEANS, f"the least an ankle is off its axis is not what the turn alone foretells: off by {ties['least_foretold']:.2e} degrees")
    # The thirteenth refit holds its thighs to the artist's reach, and the study reads them as held.
    reach = max(max(by_frame[clip]["original"]["abduction_deg"][side]) for clip in base.CLIPS for side in base.SIDES)
    need(abs(reach - held_to) < 1e-3, f"the artist's animal holds a thigh {reach:.4f} degrees out at most here, and the thirteenth refit was held to {held_to}")
    farthest = max(max(by_frame[clip]["held"]["abduction_deg"][side]) for clip in base.CLIPS for side in base.SIDES)
    need(farthest <= held_to + saved["thirteenth"]["settings"]["hold_slack_deg"] + 1e-3, f"the thirteenth refit's animal holds a thigh {farthest:.4f} degrees out, past the {held_to} it was held to")

    every = sum(len(frames[clip]) for clip in base.CLIPS)
    numbers = base.tidy(
        {
            "about": ABOUT,
            "version": VERSION,
            "study": args.study.name,
            "metres_for_one_file_unit": scale,
            "settings": {"no_turn_under_deg": first.STILL, "alike_within": first.SAME, "foretold_within_deg": first.FORETOLD, "a_stance_is_a_turn_within": turning.SLACK, "the_least_is_the_lean_within_deg": LEANS},
            "frames": {clip: len(frames[clip]) for clip in base.CLIPS},
            "frames_in_all": every,
            "thighs_held_to_deg": held_to,
            "farthest_a_thigh_stands_out_deg": {"the_artists_animal": reach, "the_thirteenth_refits": farthest},
            "stand_as": {key: {"stands_as": as_key, "called": CALLED[key]} for key, as_key in ALIKE.items()},
            "skins": {key: {"animal": CALLED[key], "plays": plays[key], "legs": legs[key]} for key in kept},
            "turns": turns,
            "checks": {
                "most_a_turn_differs_from_one_about_the_line_from_hip_to_ankle_deg": ties["foretold"],
                "most_the_two_ways_of_telling_a_rotation_differ_deg": ties["two_ways"],
                "most_the_least_differs_from_the_lean_of_the_axis_deg": ties["least_is_the_lean"],
                "most_the_least_differs_from_what_the_turn_alone_foretells_deg": ties["least_foretold"],
                "every_turn_is_the_one_its_refit_describes": True,
                "every_turn_turns_the_thighs_front_out_and_the_foots_in": True,
                "the_knees_share_turns_the_shanks_front_inward_in_every_frame": True,
                "the_knees_share_is_never_more_than_the_turn": True,
            },
            "by_frame": by_frame,
        }
    )
    # The twelfth refit's animal measures here as the first study saved it: every number that study has of it.
    again = {
        "legs": base.differing(numbers["skins"]["third"]["legs"], earlier["skins"]["third"]["legs"]),
        "artists": base.differing(numbers["skins"]["original"]["legs"], earlier["skins"]["original"]["legs"]),
        "no_turn": base.differing(numbers["skins"]["shared"]["legs"], earlier["skins"]["shared"]["legs"]),
    }
    for clip, sides in earlier["turns"]["third"]["clips"].items():
        for side, theirs in sides.items():
            mine = numbers["turns"]["third"]["clips"].get(clip, {}).get(side)
            need(mine is not None, f"the first study has the twelfth refit's {side} knee turned in {clip} and this run does not")
            again[f"{clip} {side}"] = base.differing({what: {name: mine[what][name] for name in first.ASKED} if isinstance(theirs[what], dict) else mine[what] for what in theirs}, theirs)
    for clip in base.CLIPS:
        for key in ("original", "shared", "third"):
            again[f"{clip} {key}"] = base.differing({what: numbers["by_frame"][clip][key][what] for what in first.KEPT}, earlier["by_frame"][clip][key])
    gaps = [f"{where}: {gap}" for where, found in again.items() for gap in found]
    need(not gaps, "the twelfth refit's animal does not measure here as the first study saved it: " + "; ".join(gaps[:6]))
    numbers["checks"]["the_twelfth_refits_animal_measures_as_the_first_study_saved_it"] = True

    for key, one in numbers["turns"].items():
        for clip, sides in one["clips"].items():
            for side, told in sides.items():
                most = told["most"]
                print(
                    f"knee turn held: {CALLED[key]} · {clip} · {side} · {told['frames_turned']} frames turned, by {most['turn_deg']}° at most ·"
                    f" hip: rotation {most['hip_rotation_deg']}°, abduction +{most['abduction_added_deg']}° to {told['most_abduction_deg']}°, flexion {most['hip_flexion_deg']}° ·"
                    f" ankle: rotation {most['ankle_rotation_deg']}°, out of a hinge's plane {most['ankle_abduction_deg']}°, flexion {most['ankle_flexion_deg']}° ·"
                    f" ankle off its axis {most['ankle_off_its_axis_deg']}° as built, {most['ankle_off_its_axis_at_least_deg']}° at least, for {most['knee_rotation_for_that_deg']}° of rotation at the knee ·"
                    f" thigh rotated outward {told['thigh_rotated_outward_deg']['most']}° past rest ({told['thigh_rotated_outward_deg_with_no_knee_turned']['most']}° with no knee turned,"
                    f" {told['thigh_rotated_outward_deg_in_the_artists_animal']['most']}° in the artist's)"
                )
    out = args.out / NUMBERS
    drawn = chart.figure(drawing.shaped(numbers, drawing.HELD, drawing.HELD_FROM), **drawing.HELD)
    if args.verify:
        need(out.is_file(), f"{out} is missing")
        gaps = base.differing(numbers, json.loads(out.read_text(encoding="utf-8")))
        need(not gaps, f"the numbers differ from {NUMBERS}: " + "; ".join(gaps[:6]))
        need(args.no_views or (args.out / CHART).read_text(encoding="utf-8") == drawn, f"{CHART} is not what the numbers draw")
        print(f"knee turn held: the numbers agree with {NUMBERS}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.no_views:
        (args.out / CHART).write_text(drawn, encoding="utf-8")
        print(f"knee turn held: drew {args.out / CHART}")
    print(f"knee turn held: wrote {out}")


if __name__ == "__main__":
    main()
