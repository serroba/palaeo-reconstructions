"""Count the knee searches' animals again, by the length each crossing pair shares.

Run through Blender, for example:

    just crossing-recount

Three refits turned a knee out beside the body: the eighth, the tenth and
the twelfth. Each chose its knees by a count of the pairs of triangles in
which a leg passes through a part of the body that lies apart from it at
rest, and each set its animal beside the artist's by that count. The
count was Blender's own search, and the crossing-depth study found that
on a corner this search has only three in five of the pairs that are
there. Do the knee searches' gains hold when every pair is counted?

The twelfth refit's study holds every refit's animal. This opens it and
counts nine skins in every frame the refits counted: the artist's, and
for each of the three searches the animal it copied, that animal's skin
with no knee turned and the animal it made. Each is counted three ways:
by Blender's search as the refits counted it, by the length each pair
shares with no tree asked, and that way again with every pair left out
that a move of a tenth of a millimetre could undo. Each count is sorted
as the knee searches sorted theirs: every pair, pairs between a limb and
skin of the body beside it at rest, and pairs between a limb and a part
of the body apart from it at rest, which the refits' pages call meetings.

The refits counted each animal standing where the seventh refit's
stands, and moved it to a stand of its own afterwards. So each refit's
animal is put on that stand here while it is counted, and the run fails
unless Blender's search then gives every count the three refits saved,
frame by frame.

`--verify` counts again and compares with the saved numbers. `--stride`
counts one frame in several to look before a whole run, and saves
nothing. `--self-test` needs no study: on a made-up body and limb it
checks the sorting, and that a pair on a corner which Blender's search
does not have is counted by the lengths as skin beside skin and never as
a meeting.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import crossing_maths as depth
import crossing_recount_chart as drawing
import refit_motion_chart as chart
import refit_motion_maths as motion
import refit_weight_maths as weigh
import rex_body as second
import rex_folds as sixth
import rex_knees as eighth
import rex_knees_again as tenth
import rex_knees_flank as twelfth
import rex_motion as moving
import rex_parts as fourth
import rex_refit as base

VERSION = "crossing-recount-v1"
REVIEW = base.SPECIES / "reviews" / VERSION
# The study that holds every refit's animal: the twelfth refit's.
STUDY = twelfth.JOB.build / twelfth.JOB.saved_as
NUMBERS, CHART = "recount.json", "recount.svg"
# Two triangles that share one corner are a pair to the motion check where the line they share is longer than this, in metres.
FLOOR = math.sqrt(moving.EPSILON)
# Metres. With a floor, a pair is left out that a move of this length could undo: a tenth of a millimetre, as the crossing-depth study took it.
LEAST = 1e-4
# The three searches, by the refit that ran each: its job, and what this study calls the animal it copied, that animal's skin with no knee turned, and the animal it made.
SEARCHES = {
    "eighth": (eighth.EIGHTH, "shared", "shared", "knees"),
    "tenth": (tenth.JOB, "belly", "belly_unturned", "again"),
    "twelfth": (twelfth.JOB, "flank", "flank_unturned", "third"),
}
# The animals in the study, by the names the refits' own jobs give them.
TITLES = {
    "original": eighth.TITLES["original"],
    "shared": eighth.TITLES["shared"],
    "knees": eighth.TITLES["knees"],
    "belly": tenth.TITLES["belly"],
    "again": tenth.TITLES["again"],
    "flank": twelfth.TITLES["flank"],
    "third": twelfth.TITLES["third"],
}
# Each skin counted: the animal whose rig and skin it is, the search and the kind of clip it plays (none: the artist's own), the animal
# in whose skin at rest a meeting is told from a fold, and where the refits saved their own counts of it.
SKINS = {
    "original": ("original", None, "shared", (("refit-v8", "original"), ("refit-v10", "original"), ("refit-v12", "original"))),
    "shared": ("shared", ("eighth", "copied"), "shared", (("refit-v8", "shared"),)),
    "knees": ("knees", ("eighth", "turned"), "shared", (("refit-v8", "knees"),)),
    "belly_unturned": ("belly", ("tenth", "unturned"), "belly", (("refit-v10", "unturned"),)),
    "belly": ("belly", ("tenth", "copied"), "belly", (("refit-v10", "belly"),)),
    "again": ("again", ("tenth", "turned"), "belly", (("refit-v10", "again"),)),
    "flank_unturned": ("flank", ("twelfth", "unturned"), "flank", (("refit-v12", "unturned"),)),
    "flank": ("flank", ("twelfth", "copied"), "flank", (("refit-v12", "flank"),)),
    "third": ("third", ("twelfth", "turned"), "flank", (("refit-v12", "third"),)),
}
CALLED = {
    "original": "the artist's animal",
    "shared": "the seventh refit's animal, with no knee turned",
    "knees": "the eighth refit's animal",
    "belly_unturned": "the ninth refit's skin with no knee turned",
    "belly": "the ninth refit's animal, with the eighth's knees",
    "again": "the tenth refit's animal",
    "flank_unturned": "the eleventh refit's skin with no knee turned",
    "flank": "the eleventh refit's animal, with the tenth's knees",
    "third": "the twelfth refit's animal",
}
# The three counts, and the name each number of a count is saved under frame by frame: the first as the refits saved theirs.
COUNTS = ("by_blenders_search", "by_the_lengths", "by_the_lengths_with_a_floor")
ENDINGS = {"by_blenders_search": "", "by_the_lengths": "_by_the_lengths", "by_the_lengths_with_a_floor": "_with_a_floor"}
WHATS = ("pairs", "side_by_side", "apart_at_rest")
# What is saved frame by frame: Blender's search as the refits saved it, and of the two counts by the lengths every pair and the meetings.
# Skin beside skin and each leg's meetings by those two counts are saved added up, which keeps the numbers a size that opens on a phone.
KEPT = ("pairs", "side_by_side", "apart_at_rest", "leg_apart_at_rest", "pairs_by_the_lengths", "apart_at_rest_by_the_lengths", "pairs_with_a_floor", "apart_at_rest_with_a_floor")
ABOUT = {
    "what": (
        "Nine skins of the adult counted again in every frame the three knee searches counted: the artist's animal, and for the eighth, the tenth and"
        " the twelfth refit the animal it copied, that animal's skin with no knee turned and the animal it made. Each refit's animal stands where the"
        " seventh refit's stands while it is counted, as the refits counted them"
    ),
    "counts": (
        "by_blenders_search is the refits' own count, Blender's tree of the skin asked to overlap with itself. by_the_lengths asks no tree: two"
        " triangles with no corner in common are a pair where they share a line, and two with one corner in common where they share more than"
        " floor_on_a_corner_m. by_the_lengths_with_a_floor is that count with every pair left out that a move of least_m could undo: a pair with no"
        " corner in common that shares less, and a pair on a corner with a far corner nearer than that to the other triangle's plane"
    ),
    "sorted": (
        "pairs is every pair. side_by_side is pairs between a limb and skin of the body that lies within near_at_rest_m of it in the skin at rest."
        " apart_at_rest is pairs between a limb and a part of the body farther from it at rest, which the refits call meetings, and leg_apart_at_rest"
        " is those of each leg. Two triangles with a corner in common lie no way apart at rest, so a pair on a corner is never a meeting"
    ),
    "skins": (
        "for each skin: the animal it is, the clips it plays, the animal in whose skin at rest a meeting is told from a fold, where the refits saved"
        " their own counts of it, each count added up over the frames, how many pairs Blender's search has in any frame that the lengths do not name,"
        " each such pair with its clip, its frame, its two triangles, how many corners they have in common, the length they share by the arithmetic here"
        " and whether it is a meeting, how many meetings Blender's search has over the frames that the lengths have not and the lengths that the search"
        " has not, and in how many frames Blender's search gives the refit's own saved count here"
    ),
    "searches": (
        "for each knee search: its four animals, each count of each added up over all the frames and clip by clip, and the animal it made set beside"
        " the artist's and beside the animal it copied frame by frame. In such a setting mine is the animal the search made, frames_with_more is the"
        " frames in which it has more, and at_most_of_mine is the first frame in which it has most"
    ),
    "by_frame": (
        "frames is the frames counted. For each skin, frame by frame: pairs, side_by_side, apart_at_rest and leg_apart_at_rest by Blender's search,"
        " as the refits saved them, and pairs and apart_at_rest with _by_the_lengths after the name for the count that asks no tree and with"
        " _with_a_floor for that count with its floor. Skin beside skin and each leg's meetings by those two counts are saved added up, under skins"
        " and searches, and not frame by frame"
    ),
}


def fail(message):
    raise SystemExit(f"crossing recount: {message}")


def need(condition, message):
    if not condition:
        fail(message)


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--study", type=Path, default=STUDY, help="the twelfth refit's study")
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and chart")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="numbers only, no chart")
    parser.add_argument("--stride", type=int, default=1, help="count one frame in this many, to look before a whole run. Saves nothing unless it is 1")
    parser.add_argument("--self-test", action="store_true", help="a made-up body and limb, no study")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


# --- one skin in one frame ------------------------------------------------------


class Weld:
    """A skin's points counted as places by one skin at rest, its triangles by their places, and every two triangles with just one corner in common."""

    def __init__(self, basis, faces):
        self.place, self.count, self.corners, self.index = moving.joined(basis, faces)
        need(len(self.index) == len(faces), f"{len(faces) - len(self.index)} triangles of the skin have two corners in one place")
        self.welded = self.place[faces]
        self.cornered = depth.sharing_one_corner(self.welded)

    def by_the_search(self, points):
        """The pairs the refits counted: Blender's tree of the skin, asked to overlap with itself."""
        return moving.crossing(points, self.place, self.count, self.corners, self.index)

    def placed(self, points):
        """A skin's places as the single floats Blender's tree is given."""
        places = np.zeros((self.count, 3))
        places[self.place] = points
        return places.astype(np.float32).astype(np.float64)

    def by_the_lengths(self, points):
        """The pairs counted by the length each shares, with no tree, and beside each the length a move could undo it by."""
        return depth.crossings(self.placed(points), self.welded, self.cornered, FLOOR)


def sorted_as_the_refits_sort(pairs, weld, at_rest, owner, names, leg_face):
    """Some crossing pairs sorted as the knee searches sort theirs: every pair, those between a limb and skin of the body beside it at rest, those between a limb and a part of the body apart from it at rest, and the last by leg. With the counts come the pairs of the last kind."""
    found = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    limb = found[weigh.against(found, owner, names, eighth.LIMBS, eighth.BODY)]
    near = weigh.gap(at_rest, weld.welded, limb) < eighth.NEAR
    told = {
        "pairs": len(found),
        "side_by_side": int(near.sum()),
        "apart_at_rest": len(limb) - int(near.sum()),
        "legs": {side: int((leg_face[side][limb].any(axis=1) & ~near).sum()) if len(limb) else 0 for side in base.SIDES},
    }
    return told, limb[~near]


def named(pairs, faces):
    """Each pair as one number, whichever of its two triangles comes first."""
    found = np.sort(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=1)
    return found[:, 0] * faces + found[:, 1]


def counted(points, weld, at_rest, owner, names, leg_face):
    """One skin in one frame, counted the three ways and sorted each time.

    With the counts come the pairs Blender's search has that the lengths
    do not name, each with what it is, and how many meetings each of
    those two counts has that the other has not.
    """
    by_search = np.asarray(weld.by_the_search(points), dtype=np.int64).reshape(-1, 2)
    by_lengths, undone_by = weld.by_the_lengths(points)
    faces = len(weld.welded)
    out, meetings = {}, {}
    for count, pairs in zip(COUNTS, (by_search, by_lengths, by_lengths[undone_by >= LEAST]), strict=True):
        out[count], meetings[count] = sorted_as_the_refits_sort(pairs, weld, at_rest, owner, names, leg_face)
    lone = by_search[~np.isin(named(by_search, faces), named(by_lengths, faces))]
    those = []
    if len(lone):
        reach, flat = depth.shared(*depth.of_pairs(weld.placed(points), weld.welded, lone))
        a_meeting = np.isin(named(lone, faces), named(meetings["by_blenders_search"], faces))
        those = [
            {"triangles": [int(a), int(b)], "corners_in_common": int(common), "shares_m": float(length), "in_one_plane": bool(level), "a_meeting": bool(meets)}
            for (a, b), common, length, level, meets in zip(lone.tolist(), depth.corners_shared(weld.welded, lone).tolist(), reach.tolist(), flat.tolist(), a_meeting.tolist(), strict=True)
        ]
    search, lengths = named(meetings["by_blenders_search"], faces), named(meetings["by_the_lengths"], faces)
    return out, those, int((~np.isin(search, lengths)).sum()), int((~np.isin(lengths, search)).sum())


def played(job):
    """The clips a knee search's animals play, by name: the animal it copied, that animal with no knee turned, and the animal it made."""
    body = {name: f"{name} · body" for name in base.CLIPS}
    before = json.loads(job.numbers.read_text(encoding="utf-8"))
    after = json.loads((job.review / "refit.json").read_text(encoding="utf-8"))
    own = {name: before[job.plays][name]["plays"] for name in base.CLIPS} if job.plays else body
    return {"copied": own, "unturned": body, "turned": {name: after["turned"][name]["plays"] for name in base.CLIPS}}


# --- a check that needs no study ------------------------------------------------


def box(middle, half):
    """A box as eight points and twelve triangles."""
    points = np.array([(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]) * half + np.asarray(middle, dtype=np.float64)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return points, np.array(faces, dtype=np.int64)


def self_test():
    """Check the sorting on a made-up body and limb, and what becomes of a pair on a corner that Blender's search does not have."""
    # The three searches' jobs name the clips their animals play, in the numbers the refits saved.
    for name, (job, *_) in SEARCHES.items():
        clips = played(job)
        need(all(clips[kind][clip] for kind in clips for clip in base.CLIPS), f"self-test: the numbers of the {name} refit do not name a clip for each of its animals")
    for key, (animal, plays, rest, saved) in SKINS.items():
        need(animal in TITLES and rest in TITLES and saved and (plays is None or plays[0] in SEARCHES), f"self-test: '{key}' is not an animal of a search")

    # A body: a box a metre wide. A limb: a box that rests two metres off and, posed, stands through one face of the body.
    body, body_faces = box((0.0, 0.0, 0.0), 0.5)
    limb_at_rest, limb_faces = box((2.0, 0.07, 0.03), 0.2)
    limb_posed, _ = box((0.5, 0.07, 0.03), 0.2)
    # Two triangles on one corner, one of the body and one of the limb, that pass through each other for 0.42 m from that corner.
    # The corner is second in both lists, where Blender's search has no pair. They do not move.
    corner = np.array((3.0, 0.25, 1.5))
    flat = np.array([(1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)]) + corner
    upright = np.array([(0.3, 0.3, 0.5), (0.0, 0.0, 0.0), (0.3, 0.3, -0.5)]) + corner
    # A plate of the body and a blade of the limb. At rest the blade hangs a metre over the plate, and posed its tip is a hundredth of a millimetre through it.
    plate = np.array([(-1.0, -1.0, 5.0), (3.0, -1.0, 5.0), (-1.0, 3.0, 5.0)])
    blade = np.array([(0.2, 0.2, 5.5), (0.6, 0.2, 5.5), (0.4, 0.3, 5.0 - 1e-5)])
    rest = np.vstack([body, limb_at_rest, flat, upright, plate, blade + (0.0, 0.0, 1.0)])
    posed = np.vstack([body, limb_posed, flat, upright, plate, blade])
    lone = np.arange(12).reshape(4, 3) + 16
    faces = np.vstack([body_faces, limb_faces + 8, lone])
    names = ["thigh R", "trunk"]
    owner = np.array([1] * 12 + [0] * 12 + [1, 0, 1, 0], dtype=np.int64)
    leg_face = {"L": np.zeros(len(faces), dtype=bool), "R": owner == 0}
    weld = Weld(rest, faces)
    need(weld.count == len(rest) - 1, "self-test: the two triangles on a corner are not joined at it, or something else is")
    at_rest = sixth.at_places(rest, weld.place, weld.count)

    still, *_ = counted(rest, weld, at_rest, owner, names, leg_face)
    need(still["by_blenders_search"]["pairs"] == 0, "self-test: at rest Blender's search has a pair, and the only one there is on a corner listed second")
    need(still["by_the_lengths"] == {"pairs": 1, "side_by_side": 1, "apart_at_rest": 0, "legs": {"L": 0, "R": 0}}, f"self-test: at rest the lengths count {still['by_the_lengths']}, and one pair on a corner is there, skin beside skin")

    told, only_the_search, meetings_only_the_search_has, meetings_only_the_lengths_have = counted(posed, weld, at_rest, owner, names, leg_face)
    search, lengths, floored = (told[count] for count in COUNTS)
    through = floored["apart_at_rest"]
    need(through >= 4, f"self-test: a limb through a face of the body is counted in {through} pairs")
    need(floored == {"pairs": through + 1, "side_by_side": 1, "apart_at_rest": through, "legs": {"L": 0, "R": through}}, f"self-test: with a floor the lengths count {floored}")
    need(lengths == {"pairs": through + 2, "side_by_side": 1, "apart_at_rest": through + 1, "legs": {"L": 0, "R": through + 1}}, f"self-test: with no floor the lengths count {lengths}, and a graze is one meeting more")
    need(search["side_by_side"] == 0 and search["apart_at_rest"] in (through, through + 1) and search["pairs"] == search["apart_at_rest"], f"self-test: Blender's search counts {search}")
    need(not only_the_search and not meetings_only_the_search_has, "self-test: Blender's search has a pair the lengths do not name")
    need(meetings_only_the_lengths_have == lengths["apart_at_rest"] - search["apart_at_rest"], "self-test: the lengths have a meeting Blender's search has not, other than the graze")
    print(
        f"crossing recount: self-test passed · the three searches' numbers name a clip for each of their animals · a made-up limb through a made-up body is {through} meetings by Blender's search"
        f"{' and a graze' if search['apart_at_rest'] > through else ''}, {lengths['apart_at_rest']} by the lengths and {through} with a floor of {LEAST * 1000:g} mm · "
        f"two triangles on a corner that pass through each other for 0.42 m are no pair to Blender's search and one by the lengths, counted as skin beside skin and not as a meeting"
    )


# --- the run ----------------------------------------------------------------------


def animal(title):
    """An animal of the study: its rig and its skin."""
    group = bpy.data.collections.get(title)
    need(group is not None, f"the study has no '{title}' animal: build the twelfth refit first (just rex-knees-flank)")
    rig = next(thing for thing in group.objects if thing.type == "ARMATURE")
    dressed = [thing for thing in rig.children if any(modifier.type == "ARMATURE" for modifier in thing.modifiers)]
    return rig, max(dressed, key=lambda thing: len(thing.data.vertices))


def over(by_frame, key, count):
    """One count of one skin added up over a clip's frames."""
    mine = by_frame[key]
    ending = ENDINGS[count]
    meetings = mine[f"apart_at_rest{ending}"]
    return {
        "pairs": int(sum(mine[f"pairs{ending}"])),
        "side_by_side": int(sum(mine[f"side_by_side{ending}"])),
        "meetings": int(sum(meetings)),
        "meetings_by_leg": {side: int(sum(mine[f"leg_apart_at_rest{ending}"][side])) for side in base.SIDES},
        "frames_with_a_meeting": int(sum(1 for value in meetings if value)),
        "most_meetings_in_a_frame": int(max(meetings)),
        "at_most": by_frame["frames"][int(np.argmax(meetings))],
    }


def beside(by_frame, mine, theirs, what, count):
    """One skin's count set beside another's through a clip's frames, the first frame of its most given as a frame's number."""
    name = f"{what}{ENDINGS[count]}"
    told = depth.set_beside(by_frame[mine][name], by_frame[theirs][name])
    told["at_most_of_mine"] = by_frame["frames"][told["at_most_of_mine"]]
    return {key: int(value) for key, value in told.items()}


def added(parts):
    """Counts of several clips added up: the sums, and of the most in a frame the largest."""
    out = {what: sum(part[what] for part in parts) for what in ("pairs", "side_by_side", "meetings", "frames_with_a_meeting")}
    out["meetings_by_leg"] = {side: sum(part["meetings_by_leg"][side] for part in parts) for side in base.SIDES}
    out["most_meetings_in_a_frame"] = max(part["most_meetings_in_a_frame"] for part in parts)
    return out


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    need(args.stride >= 1, "a stride must be at least one frame")
    need(args.study.is_file(), f"{args.study} is missing: build the twelfth refit first (just rex-knees-flank)")
    jobs = {name: job for name, (job, *_) in SEARCHES.items()}
    saved = {job.version: json.loads((job.review / "refit.json").read_text(encoding="utf-8")) for job in jobs.values()}
    clips = {name: played(job) for name, job in jobs.items()}
    bpy.ops.wm.open_mainfile(filepath=str(args.study), use_scripts=False)
    scene = bpy.context.scene
    rigs, skins = {}, {}
    for key, title in TITLES.items():
        rigs[key], skins[key] = animal(title)
    faces = second.triangles(skins["shared"].data)
    held_by = [group.name for group in skins["shared"].vertex_groups if group.name in rigs["shared"].data.bones]
    for key, title in TITLES.items():
        need(np.array_equal(second.triangles(skins[key].data), faces), f"the skin of '{title}' is not the same triangles as the seventh refit's")
        need(key == "original" or [group.name for group in skins[key].vertex_groups if group.name in rigs[key].data.bones] == held_by, f"the skin of '{title}' is not held by the seventh refit's bones")
    # The parts of the body are told by the artist's weights, as the seventh refit tells them.
    names, owner = motion.owners(base.weights(skins["original"], held_by), faces, [motion.region_of(name, moving.REGIONS, moving.PAIRED) for name in held_by])
    names = list(names)
    need("other" not in names, "a bone that holds skin has no part of the body named for it")
    leg_face = {side: np.isin(owner, [names.index(f"{part} {side}") for part in eighth.LEG if f"{part} {side}" in names]) for side in base.SIDES}

    # Each refit's animal stands where the seventh refit's stands while it is counted, as the refits counted them. Nothing is saved, so none is moved back.
    there = rigs["shared"].parent.location.copy()
    for key in TITLES:
        if key != "original":
            rigs[key].parent.location = there
    for rig in rigs.values():
        base.at_rest(rig)
    scene.frame_set(0)
    bpy.context.view_layer.update()
    # A skin at rest joins the points that lie in one place, and tells a meeting from a fold: the skin of the animal each search copied.
    welds, at_rest = {}, {}
    for key in sorted({rest for _, _, rest, _ in SKINS.values()}):
        basis, _ = fourth.mixed(skins[key].data.shape_keys.key_blocks)
        welds[key] = Weld(basis, faces)
        at_rest[key] = sixth.at_places(base.drawn(skins[key]), welds[key].place, welds[key].count)

    frames = {clip: saved["refit-v12"]["by_frame"][clip]["frames"] for clip in base.CLIPS}
    for version, numbers in saved.items():
        need(all(numbers["by_frame"][clip]["frames"] == frames[clip] for clip in base.CLIPS), f"{version} did not count the frames the twelfth refit counted")
    asked = {clip: frames[clip][:: args.stride] for clip in base.CLIPS}
    by_frame = {clip: {"frames": asked[clip]} for clip in base.CLIPS}
    only_the_search, only_in_one, agreeing, plays = {}, {}, {}, {}
    for key, (who, kind, rest, refits) in SKINS.items():
        rig, skin, weld = rigs[who], skins[who], welds[rest]
        plays[key] = {clip: clip if kind is None else clips[kind[0]][kind[1]][clip] for clip in base.CLIPS}
        only_the_search[key], only_in_one[key] = [], {"search": 0, "lengths": 0}
        for clip in base.CLIPS:
            action = bpy.data.actions.get(plays[key][clip])
            need(action is not None, f"the study has lost the clip '{plays[key][clip]}'")
            base.play(rig, action)
            mine = {f"{what}{ending}": [] for ending in ENDINGS.values() for what in WHATS}
            mine.update({f"leg_apart_at_rest{ending}": {side: [] for side in base.SIDES} for ending in ENDINGS.values()})
            for frame in asked[clip]:
                scene.frame_set(frame)
                points = base.drawn(skin)
                need(motion.opened(points, weld.place) <= moving.TOGETHER, f"in frame {frame} of {clip} points of {CALLED[key]} that lie in one place at rest have come apart")
                told, lone, search_alone, lengths_alone = counted(points, weld, at_rest[rest], owner, names, leg_face)
                only_the_search[key] += [{"clip": clip, "frame": frame, **one} for one in lone]
                only_in_one[key]["search"] += search_alone
                only_in_one[key]["lengths"] += lengths_alone
                for count, ending in ENDINGS.items():
                    for what in WHATS:
                        mine[f"{what}{ending}"].append(told[count][what])
                    for side in base.SIDES:
                        mine[f"leg_apart_at_rest{ending}"][side].append(told[count]["legs"][side])
            by_frame[clip][key] = mine
        base.at_rest(rig)
        # Blender's search gives the count each refit saved for this skin, frame by frame.
        agreeing[key] = {}
        for version, theirs in refits:
            same = 0
            for clip in base.CLIPS:
                was, mine = saved[version]["by_frame"][clip][theirs], by_frame[clip][key]
                for at, frame in enumerate(asked[clip]):
                    where = frames[clip].index(frame)
                    same += int(all(mine[what][at] == was[what][where] for what in WHATS) and all(mine["leg_apart_at_rest"][side][at] == was["leg_apart_at_rest"][side][where] for side in base.SIDES))
            agreeing[key][version] = same
        total = {count: added([over(by_frame[clip], key, count) for clip in base.CLIPS]) for count in COUNTS}
        print(
            f"crossing recount: {key} · {sum(len(asked[clip]) for clip in base.CLIPS)} frames · Blender's search gives what {' and '.join(version for version, _ in refits)} saved in {' and '.join(str(same) for same in agreeing[key].values())} · "
            + " · ".join(f"{count.replace('_', ' ')}: {total[count]['pairs']} pairs, {total[count]['side_by_side']} beside, {total[count]['meetings']} meetings" for count in COUNTS)
            + f" · {len(only_the_search[key])} pairs the search has and the lengths do not name · meetings only the search has {only_in_one[key]['search']}, only the lengths have {only_in_one[key]['lengths']}",
            flush=True,
        )
    every = sum(len(asked[clip]) for clip in base.CLIPS)
    if args.stride == 1:
        for key, found in agreeing.items():
            need(all(same == every for same in found.values()), f"Blender's search does not give the counts the refits saved for {CALLED[key]}: {found} of {every} frames")

    searches = {}
    for name, (job, copied, unturned, made) in SEARCHES.items():
        role = {"the_artists": "original", "no_knee_turned": unturned, "copied": copied, "made": made}
        one = {
            "refit": job.version,
            "animals": role,
            "over_all_frames": {count: {who: added([over(by_frame[clip], key, count) for clip in base.CLIPS]) for who, key in role.items()} for count in COUNTS},
            "by_clip": {clip: {count: {who: over(by_frame[clip], key, count) for who, key in role.items()} for count in COUNTS} for clip in base.CLIPS},
            "the_animal_made_beside": {
                clip: {
                    count: {
                        "the_artists_in_meetings": beside(by_frame[clip], made, "original", "apart_at_rest", count),
                        "the_one_copied_in_meetings": beside(by_frame[clip], made, copied, "apart_at_rest", count),
                        "the_artists_in_pairs": beside(by_frame[clip], made, "original", "pairs", count),
                        "the_one_copied_in_pairs": beside(by_frame[clip], made, copied, "pairs", count),
                    }
                    for count in COUNTS
                }
                for clip in base.CLIPS
            },
        }
        searches[name] = one
    numbers = base.tidy(
        {
            "about": ABOUT,
            "version": VERSION,
            "blender": bpy.app.version_string,
            "study": args.study.name,
            "refits_numbers_sha256": {job.version: hashlib.sha256((job.review / "refit.json").read_bytes()).hexdigest() for job in jobs.values()},
            "floor_on_a_corner_m": FLOOR,
            "least_m": LEAST,
            "near_at_rest_m": eighth.NEAR,
            "frames": every,
            "skins": {
                key: {
                    "animal": TITLES[who],
                    "plays": plays[key],
                    "a_meeting_is_told_in_the_skin_at_rest_of": TITLES[rest],
                    "saved_by": [f"{version} · {theirs}" for version, theirs in refits],
                    "over_all_frames": {count: added([over(by_frame[clip], key, count) for clip in base.CLIPS]) for count in COUNTS},
                    "pairs_blenders_search_has_that_the_lengths_do_not_name": len(only_the_search[key]),
                    "those_pairs": only_the_search[key],
                    "meetings_only_blenders_search_has": only_in_one[key]["search"],
                    "meetings_only_the_lengths_have": only_in_one[key]["lengths"],
                    "frames_in_which_blenders_search_gives_the_refits_own_count": agreeing[key],
                }
                for key, (who, _, rest, refits) in SKINS.items()
            },
            "searches": searches,
            "by_frame": {clip: {"frames": by_frame[clip]["frames"], **{key: {what: by_frame[clip][key][what] for what in KEPT} for key in SKINS}} for clip in base.CLIPS},
        }
    )
    for name, one in numbers["searches"].items():
        told = one["over_all_frames"]
        print(
            f"crossing recount: the {name} refit's search · meetings over {every} frames, the artist's, no knee turned, the animal copied and the animal made · "
            + " · ".join(f"{count.replace('_', ' ')}: " + ", ".join(str(told[count][who]["meetings"]) for who in one["animals"]) for count in COUNTS)
        )
    if args.stride != 1:
        print("crossing recount: a quick look, nothing saved")
        return
    out = args.out / NUMBERS
    drawn = chart.figure(numbers, **drawing.DRAWN)
    if args.verify:
        need(out.is_file(), f"{out} is missing")
        gaps = base.differing(numbers, json.loads(out.read_text(encoding="utf-8")))
        need(not gaps, f"the numbers differ from {NUMBERS}: " + "; ".join(gaps[:6]))
        need(args.no_views or (args.out / CHART).read_text(encoding="utf-8") == drawn, f"{CHART} is not what the numbers draw")
        print(f"crossing recount: the numbers agree with {NUMBERS}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.no_views:
        (args.out / CHART).write_text(drawn, encoding="utf-8")
        print(f"crossing recount: drew {args.out / CHART}")
    print(f"crossing recount: wrote {out}")


if __name__ == "__main__":
    main()
