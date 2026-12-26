"""Turn the refitted adult's knees out with its thighs held to the artist's own reach.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_knees_held.py

`rex_knees.py` turns each knee outward by the least angle that leaves
its leg meeting the body no more than the artist's own animal's leg
does. It asks nothing of the joints: the angles are fitted to the
triangles of a skin. `knee_turn.py` then measured what the twelfth
refit's turns ask of the hip. They stand the right thigh up to 40.5° out
sideways from the body in the run, where the artist's own animal never
holds a thigh farther out than 29.8° in any frame of any clip.

This tool asks what the same search finds when it may not do that. It
has no arithmetic of its own. It gives `rex_knees.py` a fourth job: the
study `rex_knees_flank.py` built, the twelfth refit's animal to copy,
names for what it makes, and one thing more. No thigh may stand farther
out sideways from the body than the artist's own animal ever holds one.
The limit is measured in this run, over every frame of every clip and
both legs, and is not written here. A frame may need no angle that takes
its thigh past it and is given none.

How far a thigh stands out is the hip's abduction as `knee_turn.py`
measures it: the angle by which the line from hip to knee stands out of
the plane across the line through the two hips. With its hip and its
ankle set, a leg's thigh stands out by the angle whose sine is
a + b cos(angle) + c sin(angle) as its knee is turned, so the largest
turn a limit leaves is found and not searched for.

As in the twelfth refit, the search starts from the second refit's
clips, in which no knee is turned. The copy is measured three ways:
playing what the twelfth refit plays, playing the clips with no knee
turned, and playing the clips this run keys. The run also plays the
search with no thigh held, which must be the twelfth refit's again, with
each clip held to what the artist's animal holds in that clip, and with
every clip held to other limits, to say what each degree buys.

The run fails as `rex_knees.py` fails, and also if the twelfth refit's
skin and the artist's do not measure here as the twelfth refit saved
them, if a turned knee leaves its thigh past the limit in any frame
measured, or if the search with no thigh held is not the twelfth
refit's.

The study is opened and never saved over. The new one goes under `build/`.
`--verify` compares the numbers with the saved ones and writes nothing
beside the review page. `--no-views` draws no pictures. `--film` draws the
clips for a phone and needs ffmpeg; `--every 6` draws one frame in six
and `--no-frames` sets every frame up without drawing any. `--stride 8`
measures one frame in eight, for a quick look. `--self-test` checks that
this job names everything a run asks it for and would write over nothing
the first three jobs made, and `rex_knees.py`'s arithmetic against
Blender's own on a made-up leg, the limit's with it. It needs no study.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_knee_job as jobs
import refit_knees_held_chart as drawing
import refit_motion_chart as chart
import rex_knees as eighth
import rex_knees_again as tenth
import rex_knees_flank as twelfth
import rex_refit as base

VERSION = "refit-v13"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
# The animal copied, the copy with no knee turned, and the copy once its knees are.
BEFORE, START, AFTER = twelfth.AFTER, "unturned", "held"
TITLES = {
    "original": twelfth.TITLES["original"],
    "shared": twelfth.TITLES["shared"],
    BEFORE: twelfth.TITLES[twelfth.AFTER],
    AFTER: "Knees turned, thighs held to the artist's reach",
}
BONES = {BEFORE: twelfth.BONES[twelfth.AFTER], AFTER: "Bones · published hulls · thighs held"}
# The second picture, of the leg every search turned.
HELD_CHART = "held.svg"
NOTE = (
    "Fourteen copies of the licensed adult, all in metres. The first",
    "thirteen are the twelfth refit's and are unchanged: see 'Read me ·",
    "third'. '{title}' is a copy of the last of them,",
    "with its skin, its weights and its shape keys as they are. At rest it",
    "is that animal's skin, point for point.",
    "",
    "What is changed is the clips. That animal's knees are turned outward",
    "by whatever angle leaves its legs meeting the body no more than the",
    "artist's animal's do, and its right thigh then stands farther out",
    "sideways from the body than the artist's animal ever holds a thigh.",
    "This one's knees are turned by the same search from the clips in",
    "which no knee is turned, with one thing more: no thigh may stand",
    "farther out than the artist's own animal ever holds one, in any",
    "frame of any clip. The thigh and the shank turn as one about the",
    "line from the hip to the ankle. The hip and the ankle stay, the knee",
    "keeps its bend and the foot stays where it was.",
    "No knee is turned more than {most}°. The limit and the angles are in",
    "refit.json.",
    "",
    "This animal plays {plays},",
    "and the clips ending in 'body' for the rest.",
    "",
    "The limit is the artist's keying, not a measurement of any animal.",
    "No one has said how far a Tyrannosaurus could hold its thigh out.",
    "",
    "Model by AnimalAnimator.com, CC BY 4.0. Bone hulls adapted from",
    "Dempsey (2025), Dinosaur Convex Hull Volumes, Figshare 27283401",
    "version 2, CC BY 4.0. No specialist has reviewed this study.",
)

ABOUT = {
    "units": eighth.ABOUT["units"],
    "animals": (
        "third is the twelfth refit's animal, unchanged: the skin whose flanks were brought out, playing the clips the twelfth refit turned the"
        " knees in. unturned is a copy of it, with its skin, its weights and its shape keys as they are, playing the second refit's clips, in"
        " which no knee is turned: what the search starts from. held is that copy playing clips of its own where this run turns a knee."
        " original is the artist's animal: it is the study's own and is only measured"
    ),
    "method": (
        eighth.ABOUT["method"] + ". How far a thigh stands out is the angle by which the line from its hip to its knee stands out of the plane"
        " across the line through the two hips, more than nothing where the knee lies farther out than the hip: the hip's abduction. No knee is"
        " turned by an angle that leaves its thigh farther out than held_to_deg"
    ),
    "sweep": twelfth.ABOUT["sweep"],
    "settings": (
        eighth.ABOUT["settings"] + ". held_to names the animal whose thighs this run's are held to, held_to_deg is the most that animal holds"
        " either thigh out in any frame measured of any clip, and held_to_at the clip, side and frame where it does. A frame needs the least"
        " angle as before, of those that leave its thigh no farther out than that, and what the easing would give it is cut to the largest such"
        " angle. A clip is keyed between whole frames too, where a knee is turned by what lies between the two frames either side, so what"
        " the limit leaves a frame is the least of what it leaves at that frame and at the half frames either side. hold_slack_deg is how far past the limit a turned knee's thigh may be found before the run fails. holds_tried_deg are the other"
        " limits tried, and cap_before_deg the cap the twelfth refit took"
    ),
    "turned": (
        "by clip: whether it comes round to its first frame, which clip this animal plays, and for each side a knee is turned on, over the"
        " frames measured: in how many the leg with no knee turned has more pairs apart at rest than the artist's, in how many the knee is"
        " turned, what the frames need and are given, in how many the leg still has more than the artist's, the pairs summed for the artist's"
        " leg, for the leg with no knee turned (unturned), for this animal's (after) and for the twelfth refit's as it plays its own knees"
        " (twelfth), how far the knee goes from where it is with no knee turned, and of how many keys how many were written anew."
        " thigh_out_deg is how far the thigh stands out for the same four. frames_held is the frames in which the knee is turned as far as"
        " the limit leaves it, frames_needing_more_than_the_hold_leaves those that would need a larger angle were no thigh held, and"
        " given_were_no_thigh_held_deg what the same cap would give the frames then"
    ),
    "checks": (
        "bones_apart_m is the most, in any frame measured, that a bone which is not a turned thigh, its shank or its helper, or a turned"
        " leg's hip or ankle, lies from where the second refit's clip has it. bend_apart_deg is the most a turned knee's bend differs."
        " foot_skin_apart_m is the most that skin held by a foot's bones alone lies from where it is with no knee turned. ground is, over"
        " each clip, the most this animal's lowest point parts from the one it has with no knee turned and the most a foot that is on the"
        " ground with no knee turned is left above it. thigh_out_past_the_hold_deg is the most a turned knee's thigh stands out past the"
        " limit in any frame measured, and thigh_out_past_the_hold_at_quarter_frames_deg the most it does at any quarter of a frame from a"
        " clip's first to its end"
    ),
    "trials": (
        eighth.ABOUT["trials"] + ". held_to_deg is the limit a trial holds every thigh to, one number for every clip or one for each, or nothing"
        " where no thigh is held, and most_out_deg the farthest a turned knee's thigh stands out in it. With no thigh held and the twelfth"
        " refit's cap the search is the twelfth refit's again"
    ),
    "at_rest": "moved_m is how far any point of this animal's skin lies from the twelfth refit's with no clip and no pose",
    "in_motion": (
        "over every frame of each clip, for the artist's animal, the twelfth refit's, the copy with no knee turned and the copy with its knees"
        " turned and its thighs held, as the motion check measures them. The twelfth refit's animal and its copy are measured standing where the"
        " seventh refit's stands, as the twelfth refit measured them, and each goes to a stand of its own afterwards. least, most and mean are"
        " over the frames and at_most is the first frame of the most. apart_at_rest_by_part_mean is the pairs between a limb and a part of the"
        " body apart from it at rest, by the parts they lie between, a frame. bones_farthest_outside_m is how far a published hull stands out of"
        " the skin by the second refit's rays, bones_farthest_surely_outside_m the farthest corner that the winding number of the skin puts"
        " outside too, and bones_mistaken the frames in which the rays called a corner outside that lies inside. from_no_knee_turned_m is"
        " how far any point of this animal's skin lies from where it is with no knee turned. Blender draws a skin with a little other"
        " rounding on each stand and a count of pairs changes with it, so on one stand one pose is counted alike for all"
    ),
    "bones_room_m": twelfth.ABOUT["bones_room_m"],
    "by_frame": (
        "frames is the frames measured. For all four animals, frame by frame: every pair, the pairs side by side at rest, the pairs apart at"
        " rest, those of each leg, the space held twice, and how far each thigh stands out sideways from the body. For every animal but the"
        " artist's also the bones' room, and for this animal how far each knee is turned, how far it lies from where it is with no knee"
        " turned, and the largest turn the limit leaves it"
    ),
}
JOB = jobs.Job(
    version=VERSION,
    review=REVIEW,
    build=BUILD,
    study=twelfth.BUILD / twelfth.JOB.saved_as,
    numbers=twelfth.REVIEW / "refit.json",
    before=BEFORE,
    after=AFTER,
    titles=TITLES,
    bones=BONES,
    ending="knees held",
    saved_as="adult-knees-held.blend",
    chart="knees.svg",
    drawn=drawing.IN_MOTION,
    movie="tyrannosaurus-knees-held.mp4",
    note=NOTE,
    earlier="the twelfth refit",
    built_on=twelfth.VERSION,
    built_by="just rex-knees-flank",
    plays="turned",
    start=START,
    had="twelfth",
    was="unturned",
    apart="from_no_knee_turned_m",
    measured_on=TITLES["shared"],
    yardstick=TITLES["shared"],
    about=ABOUT,
    hold=jobs.ARTISTS,
)


def unheld(numbers):
    """What is wrong where the search with no thigh held is not the refit before's again, in words, or nothing."""
    cap = numbers["settings"]["cap_before_deg"]
    here = numbers["trials"].get(f"no thigh held, no knee turned more than {cap}°")
    there = json.loads(JOB.numbers.read_text(encoding="utf-8"))["caps"].get(str(cap))
    if here is None or there is None:
        return f"the search with no thigh held and no knee turned more than {cap}° was not played here, or not by the twelfth refit"
    for what in ("pairs", "side_by_side", "apart_at_rest", "frames_turned"):
        if here[what] != there[what]:
            return f"with no thigh held and no knee turned more than {cap}° the search leaves {here[what]} for {what}, and the twelfth refit's left {there[what]}"
    return ""


def main():
    if "--self-test" in sys.argv:
        # The search checks a job against the first. This one must also leave alone what the second and the third made.
        wrong = jobs.unsound(JOB, eighth.ABOUT, eighth.CAPS[0], (eighth.EIGHTH, tenth.JOB, twelfth.JOB))
        if wrong:
            eighth.fail(f"self-test: the job for {JOB.version} {wrong}")
    eighth.main(JOB)
    if "--self-test" in sys.argv:
        return
    args = eighth.arguments(JOB)
    numbers = json.loads((args.out / "refit.json").read_text(encoding="utf-8"))
    if not args.no_trials and args.stride == 1 and args.most is None:
        wrong = unheld(numbers)
        if wrong:
            eighth.fail(wrong)
        eighth.say("knees: held · with no thigh held the search is the twelfth refit's again")
    if not args.verify:
        # The second picture is drawn from the numbers as they are saved, as the first is.
        (args.out / HELD_CHART).write_text(chart.figure(drawing.shaped(numbers), **drawing.HELD), encoding="utf-8")


if __name__ == "__main__":
    main()
