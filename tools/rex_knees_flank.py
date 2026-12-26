"""Turn the refitted adult's knees out a third time, for the body whose flanks were brought out.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/rex_knees_flank.py

`rex_knees.py` fits two clips to a body: it turns each knee outward by
the least angle that leaves its leg meeting the body no more than the
artist's own animal's leg does. `rex_knees_again.py` gave it the body
whose belly `rex_belly.py` had brought down. `rex_flank.py` then changed
that body again. It brought the flanks of the fore trunk out over the
bones and left the clips as they were, so the knees it plays were found
for a flank that is no longer there. In the attack its worst frame went
from 51 meetings between a limb and a part of the body apart from it to
72, every one of them the right thigh with the trunk.

The remedy is the one the tenth refit used: fit the clip to the body
that plays it. This tool has no arithmetic of its own. It gives
`rex_knees.py` a third job: the study `rex_flank.py` built, the eleventh
refit's animal to copy, and names for what it makes. The search, its
settings and its checks are that tool's, unchanged, so the angles found
here can be set beside the eighth refit's and the tenth's.

The search does not start from the tenth refit's knees. It starts from
the second refit's clips, in which no knee is turned, as the eighth and
the tenth did, and finds for each frame the least angle this body needs.
So the copy is measured three ways: playing what the eleventh refit
plays, playing the clips with no knee turned, and playing the clips this
run keys.

The run fails as `rex_knees.py` fails, and also if the eleventh refit's
skin and the artist's do not measure here as the eleventh refit saved
them.

The study is opened and never saved over. The new one goes under `build/`.
`--verify` compares the numbers with the saved ones and writes nothing
beside the review page. `--no-views` draws no pictures. `--film` draws the
clips for a phone and needs ffmpeg; `--every 6` draws one frame in six
and `--no-frames` sets every frame up without drawing any. `--stride 8`
measures one frame in eight, for a quick look. `--self-test` checks that
this job names everything a run asks it for and would write over nothing
the first two jobs made, and `rex_knees.py`'s arithmetic against
Blender's own on a made-up leg. It needs no study.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_knee_job as jobs
import refit_knees_flank_chart as drawing
import rex_flank as eleventh
import rex_knees as eighth
import rex_knees_again as tenth
import rex_refit as base

VERSION = "refit-v12"
REVIEW = base.SPECIES / "reviews" / VERSION
BUILD = ROOT / "build" / "tyrannosaurus-rex" / VERSION
# The animal copied, the copy with no knee turned, and the copy once its knees are.
BEFORE, START, AFTER = "flank", "unturned", "third"
TITLES = {
    "original": eleventh.TITLES["original"],
    "shared": eleventh.TITLES["shared"],
    BEFORE: eleventh.TITLES["flank"],
    AFTER: "Knees turned a third time for the wider flank",
}
BONES = {BEFORE: eleventh.BONES["flank"], AFTER: "Bones · published hulls · knees for the flank"}
NOTE = (
    "Thirteen copies of the licensed adult, all in metres. The first",
    "twelve are the eleventh refit's and are unchanged: see 'Read me ·",
    "flank'. '{title}' is a copy of the last of them,",
    "with its skin, its weights and its shape keys as they are. At rest it",
    "is that animal's skin, point for point.",
    "",
    "What is changed is the clips. That animal plays clips whose knees",
    "were turned for the body it had before its flanks were brought out.",
    "This one's are turned again for the body it has now, from the",
    "clips in which no knee is turned: the thigh and the shank as one",
    "about the line from the hip to the ankle, so that the knee goes",
    "outward. The hip and the ankle stay, the knee keeps its bend and the",
    "foot stays where it was.",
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

ABOUT = {
    "units": eighth.ABOUT["units"],
    "animals": (
        "flank is the eleventh refit's animal, unchanged: the skin whose flanks were brought out, playing the clips the tenth refit turned the"
        " knees in. unturned is a copy of it, with its skin, its weights and its shape keys as they are, playing the second refit's clips, in"
        " which no knee is turned: what the search starts from. third is that copy playing clips of its own where this run turns a knee."
        " original is the artist's animal: it is the study's own and is only measured"
    ),
    "method": eighth.ABOUT["method"],
    "sweep": (
        "for each clip and side, frames is every frame in which the leg of the copy with no knee turned crosses a part of the body that lies"
        " apart from it at rest, allowed how many such pairs the artist's own animal's leg has in that frame, and left how many the copy's has"
        " with its knee turned out by each of angles_deg. A pair is between a limb and the body as the seventh refit tells them, and apart at"
        " rest where its two triangles lie near_m or more from each other in the skin at rest: the eleventh refit's skin for that animal and"
        " its copy, and the seventh refit's for the artist's animal, as every refit since has told it, so that what a leg is allowed is"
        " what the eighth refit allowed it"
    ),
    "settings": eighth.ABOUT["settings"],
    "turned": (
        "by clip: whether it comes round to its first frame, which clip this animal plays, and for each side a knee is turned on, over the"
        " frames measured: in how many the leg with no knee turned has more pairs apart at rest than the artist's, in how many the knee is"
        " turned, what the frames need and are given, in how many the leg still has more than the artist's, the pairs summed for the artist's"
        " leg, for the leg with no knee turned (unturned), for this animal's (after) and for the eleventh refit's as it plays the tenth refit's"
        " knees (eleventh), how far the knee goes from where it is with no knee turned, and of how many keys how many were written anew"
    ),
    "checks": (
        "bones_apart_m is the most, in any frame measured, that a bone which is not a turned thigh, its shank or its helper, or a turned"
        " leg's hip or ankle, lies from where the second refit's clip has it. bend_apart_deg is the most a turned knee's bend differs."
        " foot_skin_apart_m is the most that skin held by a foot's bones alone lies from where it is with no knee turned. ground is, over"
        " each clip, the most this animal's lowest point parts from the one it has with no knee turned and the most a foot that is on the"
        " ground with no knee turned is left above it"
    ),
    "trials": eighth.ABOUT["trials"],
    "at_rest": "moved_m is how far any point of this animal's skin lies from the eleventh refit's with no clip and no pose",
    "in_motion": (
        "over every frame of each clip, for the artist's animal, the eleventh refit's, the copy with no knee turned and the copy with its knees"
        " turned a third time, as the motion check measures them. The eleventh refit's animal and its copy are measured standing where the seventh"
        " refit's stands, as the eleventh refit measured them, and each goes to a stand of its own afterwards. least, most and mean are over the"
        " frames and at_most is the first frame of the most. apart_at_rest_by_part_mean is the pairs between a limb and a part of the body"
        " apart from it at rest, by the parts they lie between, a frame. bones_farthest_outside_m is how far a published hull stands out of"
        " the skin by the second refit's rays, bones_farthest_surely_outside_m the farthest corner that the winding number of the skin puts"
        " outside too, and bones_mistaken the frames in which the rays called a corner outside that lies inside. from_no_knee_turned_m is"
        " how far any point of this animal's skin lies from where it is with no knee turned. Blender draws a skin with a little other"
        " rounding on each stand and a count of pairs changes with it, so on one stand one pose is counted alike for all"
    ),
    "bones_room_m": (
        "how near the bones of a leg come to the bones of the trunk: the least distance from a corner of a published hull of a shank, or of"
        " the half of a thigh's towards the knee, to the surface of a hull of the trunk, as the hulls ride on the rig. It is measured for"
        " every animal but the artist's, frame by frame and for each side. tightest is the leg, of those that meet the body, whose bones come"
        " nearest with no knee turned, and in a trial bones_room_m is the least room that leg is left in any frame of that clip"
    ),
    "by_frame": (
        "frames is the frames measured. For all four animals, frame by frame: every pair, the pairs side by side at rest, the pairs apart at"
        " rest, those of each leg, and the space held twice. For every animal but the artist's also the bones' room, and for this animal how"
        " far each knee is turned and how far it lies from where it is with no knee turned"
    ),
}
JOB = jobs.Job(
    version=VERSION,
    review=REVIEW,
    build=BUILD,
    study=eleventh.BUILD / "adult-flank.blend",
    numbers=eleventh.REVIEW / "refit.json",
    before=BEFORE,
    after=AFTER,
    titles=TITLES,
    bones=BONES,
    ending="knees flank",
    saved_as="adult-knees-flank.blend",
    chart="knees.svg",
    drawn=drawing.IN_MOTION,
    movie="tyrannosaurus-knees-flank.mp4",
    note=NOTE,
    earlier="the eleventh refit",
    built_on=eleventh.VERSION,
    built_by="just rex-flank",
    plays="clips",
    start=START,
    had="eleventh",
    was="unturned",
    apart="from_no_knee_turned_m",
    measured_on=TITLES["shared"],
    yardstick=TITLES["shared"],
    about=ABOUT,
)


def main():
    if "--self-test" in sys.argv:
        # The search checks a job against the first. This one must also leave alone what the second made.
        wrong = jobs.unsound(JOB, eighth.ABOUT, eighth.CAPS[0], (eighth.EIGHTH, tenth.JOB))
        if wrong:
            eighth.fail(f"self-test: the job for {JOB.version} {wrong}")
    eighth.main(JOB)


if __name__ == "__main__":
    main()
