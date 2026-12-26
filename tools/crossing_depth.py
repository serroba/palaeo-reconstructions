"""Which of a skin's crossings a file and its study disagree on, and how long each crossing is.

The motion check counts the pairs of triangles of a skin that pass
through each other, and every refit since has been judged by that
count. Three exports found that a file which draws its study's animal
to a quarter of a millimetre still has other pairs than the study in
every frame. This asks which pairs those are.

The twelfth refit's study is opened and sampled by `export_refit.py`'s
own steps, and the third export's file is read from `build/` as that
export kept it. In each frame the twelfth refit counted, the skin's
crossing pairs are found by the motion check's own call for five
skins: the study where the export counts it, the study on its stand
where the refit counted it, the kept file, the same animal's
thirty-key file, and the study with every point moved by a made-up
length a thousand times smaller than a millimetre and up. For each
pair `crossing_maths.py` gives the length of the line the two
triangles share, by Möller's interval test in double precision on the
very numbers Blender's tree was given.

Nothing here changes a study or a file. The numbers are written beside
the review page.

Run: just crossing-depth [--verify]. Blender must be started with one
thread, as for an export.
"""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import candidate
import crossing_maths as depth
import export_refit as refit
import gltf_play as player
import refit_export_job as jobs
import rex_body as second
import rex_motion as moving
import rex_refit as base
import rex_wrap as third
from blender_rex import SPECIES

VERSION = "crossing-depth-v1"
REVIEW = SPECIES / "reviews" / VERSION
# The animal: the twelfth refit's, and the file the third export kept of it.
JOB = refit.JOBS["refit-v12"]
EXPORT = JOB.review / "export.json"
RIG, SKIN, PARTS = refit.RIG, refit.SKIN, refit.PARTS
# Two triangles that share one corner are a pair to the motion check where the line they share is longer than this, in metres.
FLOOR = math.sqrt(moving.EPSILON)
# Lengths a made-up move of every point is drawn from, in millimetres: the spread of each of its three numbers.
JOSTLES = (0.001, 0.01, 0.1)
SEED = 20261227
# Floors tried for the tree's own count with short crossings left out, in millimetres.
FLOORS = (0.01, 0.1, 1.0)
# Floors tried, in millimetres, for the count that asks no tree: with a floor, the pairs a move of that length could undo are left out. The first is no floor.
GRAZES = (0.0, 0.001, 0.01, 0.1, 1.0)
# The frame a map is drawn of: the attack's, where the twelfth refit's knee search found the most to gain.
MAPPED = ("04_Attack", 30)
MAP = "where-the-tree-misses.webp"
# The steps a length is sorted by, in millimetres. The fourth is the motion check's own floor for two triangles that share a corner.
STEPS = (0.001, 0.01, 0.1, 1.0, FLOOR * 1000, 10.0, 30.0)
SORTS = ("nothing", "under 0.001", "0.001 to 0.01", "0.01 to 0.1", "0.1 to 1", "1 to 3.16", "3.16 to 10", "10 to 30", "over 30")
CORNERS = ("none", "one")
SAYS = ("it is a pair in both", "it is a pair in neither", "it is a pair in the one that has it only", "it is a pair in the other only")


def fail(message):
    raise SystemExit(f"crossing depth: {message}")


def need(condition, message):
    if not condition:
        fail(message)


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--no-views", action="store_true", help="numbers only, no map")
    parser.add_argument("--quick", action="store_true", help="one frame in eight, to look before a whole run. Saves nothing")
    parser.add_argument("--self-test", action="store_true", help="made-up triangles, no study")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


# --- one skin in one frame ------------------------------------------------------


class Skin:
    """How a skin's points are counted as places, its triangles by their places, and every two triangles with just one corner in common."""

    def __init__(self, basis, faces):
        self.place, self.count, self.corners, self.index = moving.joined(basis, faces)
        self.welded = self.place[faces]
        self.cornered = depth.sharing_one_corner(self.welded)

    def places(self, points):
        """Where each place is, as Blender's tree is given it: single floats, the last point of a place standing for it."""
        out = np.zeros((self.count, 3))
        out[self.place] = points
        return out.astype(np.float32).astype(np.float64)

    def crossing(self, places):
        """The pairs the motion check counts for a skin with its places here."""
        return moving.crossing(places[self.place], self.place, self.count, self.corners, self.index)

    def read(self, places, pairs):
        """For some pairs, in a skin with its places here: the length each shares in metres, whether it lies in one plane, how far its planes lean, and its corners in common."""
        one, other = depth.of_pairs(places, self.welded, pairs)
        length, flat = depth.shared(one, other)
        return length, flat, depth.leaning(one, other), depth.corners_shared(self.welded, pairs)

    def on_a_corner(self, places):
        """Every two triangles with one corner in common that share a line longer than the motion check's floor, read one by one: the pairs, those lengths, how near a far corner of each pair stands to the other triangle's plane, and how nearly a side of one runs along a side of the other."""
        length, _ = depth.shared(*depth.of_pairs(places, self.welded, self.cornered))
        keep = length > FLOOR
        return self.cornered[keep], length[keep], depth.standing_off(places, self.welded, self.cornered[keep]), depth.side_along_side(places, self.welded, self.cornered[keep])

    def joins(self, places):
        """How many of the skin's pairs of triangles with one corner in common lie side along side, with its places here."""
        return int((depth.side_along_side(places, self.welded, self.cornered) < ALONG).sum())


# The map's colours: the first two of the chart palette this project's charts use, on white, with the skin in grey.
PAPER, SKIN_GREY, HAD, MISSED = (1.0, 1.0, 1.0), (0.62, 0.62, 0.62), (0x25 / 255, 0x7D / 255, 0xE0 / 255), (0xF4 / 255, 0x72 / 255, 0x30 / 255)
MAP_WIDE, MAP_EDGE = 1600, 40


def marked(seen):
    """What the map of one frame marks: the pairs on a corner that the lengths name, and how many of them Blender's tree has."""
    whole = as_set(seen.pairs)
    had = sum(tuple(pair) in whole for pair in seen.cornered.tolist())
    return {"pairs_on_a_corner_by_the_lengths": len(seen.cornered), "of_them_the_tree_has": had}


def drawn_map(skin, seen, path):
    """Draw where on the animal the pairs on a corner are: from the side above, from over it below.

    The skin's places are grey. A pair is drawn at its corner in common:
    a blue square where Blender's tree has the pair, an orange ring
    where the lengths name it and the tree has it not.
    """
    places = seen.places
    spread = places.max(axis=0) - places.min(axis=0)
    long = int(np.argmax(spread[:2]))
    wide = 1 - long
    scale = (MAP_WIDE - 2 * MAP_EDGE) / spread[long]
    tall = [int(np.rint(spread[2] * scale)) + 2 * MAP_EDGE, int(np.rint(spread[wide] * scale)) + 2 * MAP_EDGE]
    canvas = np.ones((sum(tall), MAP_WIDE, 3)) * PAPER

    def spots(points, view):
        up = 2 if view == 0 else wide
        across = np.round(MAP_EDGE + (points[:, long] - places[:, long].min()) * scale).astype(int)
        down = np.round(MAP_EDGE + (places[:, up].max() - points[:, up]) * scale).astype(int) + (0 if view == 0 else tall[0])
        return across, down

    tree_has = as_set(seen.pairs)
    corner = np.array([next(a for a in skin.welded[one] if a in skin.welded[other]) for one, other in seen.cornered.tolist()], dtype=np.int64)
    had = np.array([tuple(pair) in tree_has for pair in seen.cornered.tolist()], dtype=bool)
    for view in (0, 1):
        across, down = spots(places, view)
        canvas[down, across] = SKIN_GREY
        for marked, colour, reach, ring in ((~had, MISSED, 7, True), (had, HAD, 3, False)):
            across, down = spots(places[corner[marked]], view)
            for dx in range(-reach, reach + 1):
                for dy in range(-reach, reach + 1):
                    if ring and max(abs(dx), abs(dy)) < reach - 1:
                        continue
                    canvas[np.clip(down + dy, 0, canvas.shape[0] - 1), np.clip(across + dx, 0, MAP_WIDE - 1)] = colour
    image = bpy.data.images.new("crossing map", MAP_WIDE, canvas.shape[0], alpha=False)
    image.pixels.foreach_set(np.concatenate([canvas[::-1], np.ones((*canvas.shape[:2], 1))], axis=2).astype(np.float32).ravel())
    image.filepath_raw = str(path)
    image.file_format = "WEBP"
    image.save()
    bpy.data.images.remove(image)
    return {"pairs_on_a_corner_by_the_lengths": len(had), "of_them_the_tree_has": int(had.sum()), "places_with_a_pair_the_tree_has": len(set(corner[had].tolist())), "places_with_a_pair_the_tree_has_not": len(set(corner[~had].tolist()))}


def moved_onto(points, target):
    """A skin moved, turned and scaled onto another as well as one such move of all its points can: for a skin on its stand, read beside the same skin elsewhere."""
    lifted = np.hstack([points, np.ones((len(points), 1))])
    move, *_ = np.linalg.lstsq(lifted, target, rcond=None)
    return lifted @ move


def is_pair(length, corners):
    """Whether the length two triangles share makes them a pair by the motion check's rule, read in double precision."""
    return np.where(corners >= 1, length > FLOOR, length > 0)


def sorted_by_length(length):
    """How many lengths fall in each of the sorts, by name."""
    mm = np.asarray(length) * 1000
    at = np.where(mm <= 0, 0, 1 + np.searchsorted(np.array(STEPS), mm, side="right"))
    return {name: int((at == spot).sum()) for spot, name in enumerate(SORTS)}


def middle(values):
    return float(np.median(values)) if len(values) else 0.0


def as_set(pairs):
    return {tuple(pair) for pair in np.asarray(pairs, dtype=np.int64).reshape(-1, 2).tolist()}


class Seen:
    """One skin in one frame: the pairs Blender's tree has, what the lengths say of them, and the pairs a search that asks no tree finds."""

    def __init__(self, skin, places):
        self.places = places
        self.pairs = skin.crossing(places)
        self.length, self.flat, self.lean, self.corners = skin.read(places, self.pairs)
        self.cornered, self.cornered_length, self.cornered_off, self.cornered_along = skin.on_a_corner(places)
        self.apart, self.apart_length = depth.crossing_apart(places, skin.welded)
        self.read_length = {**depth.keyed(self.apart, self.apart_length), **depth.keyed(self.cornered, self.cornered_length)}
        self.read_off = depth.keyed(self.cornered, self.cornered_off)
        self.read_along = depth.keyed(self.cornered, self.cornered_along)

    def by_the_lengths(self, floor):
        """The pairs of a count that asks no tree: every two triangles with no corner in common that share a line, and every two with one that share more than the motion check's floor.

        With a floor, in metres, the pairs a move of that length could undo are left out: a pair with no corner
        in common that shares less than the floor, and a pair on a corner with a far corner nearer than the floor
        to the other triangle's plane.
        """
        return as_set(self.apart[self.apart_length >= floor]) | as_set(self.cornered[self.cornered_off >= floor])


class Tally:
    """What one skin's pairs are over the frames, and how they stand beside the study's."""

    def __init__(self):
        self.frames = 0
        self.pairs = 0
        self.theirs = 0
        self.same_pairs = 0
        self.same_count = 0
        self.largest_gap = 0
        self.on_a_corner = {"by_the_lengths": 0, "the_tree_has": 0, "of_them_by_the_lengths_too": 0}
        self.apart = {"by_the_lengths": 0, "the_tree_has": 0, "of_them_by_the_lengths_too": 0}
        self.missed = {"apart": [], "cornered": [], "found_cornered": [], "off": [], "found_off": [], "had": []}
        self.own = {"length": [], "flat": [], "lean": [], "corners": [], "cornered_length": [], "apart_length": [], "cornered_off": [], "cornered_along": []}
        self.differ = {"length_here": [], "length_there": [], "corners": [], "lean": [], "mine": []}
        blank = ("pairs", "pairs_of_the_study", "only_here", "only_in_the_study", "frames_with_the_same_pairs", "frames_with_the_same_count")
        self.floors = {floor: dict.fromkeys(blank, 0) for floor in FLOORS}
        self.lengths = {floor: dict.fromkeys(blank, 0) for floor in GRAZES}
        self.still = {"length": [], "other": [], "cornered": [], "off": [], "along": []}
        self.farthest = 0.0
        self.far_sum = 0.0
        self.clips = {clip: {"frames": 0, "by_the_tree": dict.fromkeys(blank, 0), "by_the_lengths": dict.fromkeys(blank, 0), "on_a_corner_by_the_lengths": 0, "of_them_the_tree_has": 0, "with_a_floor": dict.fromkeys(GRAZES, 0)} for clip in base.CLIPS}

    def add(self, skin, seen, study, clip, apart=None):
        """One frame: this skin's pairs and the study's, each read in its own skin, and those only one of them has read in both.

        `apart` is how far each of this skin's places is from the study's, in metres, where that was measured.
        """
        self.frames += 1
        if apart is not None:
            self.farthest = max(self.farthest, float(apart.max()))
            self.far_sum += float(apart.mean())
        mine_clip = self.clips[clip]
        mine_clip["frames"] += 1
        self.pairs += len(seen.pairs)
        for key in self.own:
            self.own[key].append(getattr(seen, key))
        mine = as_set(seen.pairs)
        real = as_set(seen.cornered)
        on_a_corner = as_set(seen.pairs[seen.corners == 1])
        self.on_a_corner["by_the_lengths"] += len(real)
        self.on_a_corner["the_tree_has"] += len(on_a_corner)
        self.on_a_corner["of_them_by_the_lengths_too"] += len(on_a_corner & real)
        mine_clip["on_a_corner_by_the_lengths"] += len(real)
        mine_clip["of_them_the_tree_has"] += len(on_a_corner & real)
        far, tree_far = as_set(seen.apart), as_set(seen.pairs[seen.corners == 0])
        self.apart["by_the_lengths"] += len(far)
        self.apart["the_tree_has"] += len(tree_far)
        self.apart["of_them_by_the_lengths_too"] += len(tree_far & far)
        if len(seen.apart):
            self.missed["apart"].append(seen.apart_length[[tuple(pair) not in tree_far for pair in seen.apart.tolist()]])
        if len(seen.cornered):
            had = np.array([tuple(pair) in on_a_corner for pair in seen.cornered.tolist()], dtype=bool)
            self.missed["cornered"].append(seen.cornered_length[~had])
            self.missed["found_cornered"].append(seen.cornered_length[had])
            self.missed["off"].append(seen.cornered_off[~had])
            self.missed["found_off"].append(seen.cornered_off[had])
            self.missed["had"].append(had)
        if study is None:
            mine_clip["by_the_tree"]["pairs"] += len(mine)
            mine_clip["by_the_lengths"]["pairs"] += len(real) + len(far)
            for floor in GRAZES:
                mine_clip["with_a_floor"][floor] += len(seen.by_the_lengths(floor / 1000))
            return
        theirs = as_set(study.pairs)
        self.theirs += len(theirs)
        self.count(mine_clip["by_the_tree"], len(mine), len(theirs), len(mine - theirs), len(theirs - mine))
        self.same_pairs += mine == theirs
        self.same_count += len(mine) == len(theirs)
        self.largest_gap = max(self.largest_gap, abs(len(mine) - len(theirs)))
        only = sorted(mine - theirs) + sorted(theirs - mine)
        if only:
            found = np.array(only, dtype=np.int64)
            here, _, lean_here, shared = skin.read(seen.places, found)
            there, _, _, _ = skin.read(study.places, found)
            had_by_me = np.arange(len(only)) < len(mine - theirs)
            self.differ["length_here"].append(np.where(had_by_me, here, there))
            self.differ["length_there"].append(np.where(had_by_me, there, here))
            self.differ["corners"].append(shared)
            self.differ["lean"].append(lean_here)
            self.differ["mine"].append(had_by_me)
        for floor, row in self.floors.items():
            told = depth.agreeing(depth.keyed(seen.pairs, seen.length), depth.keyed(study.pairs, study.length), floor / 1000)
            self.count(row, told["mine"], told["theirs"], told["only_mine"], told["only_theirs"])
        for floor, row in self.lengths.items():
            here_, there_ = seen.by_the_lengths(floor / 1000), study.by_the_lengths(floor / 1000)
            self.count(row, len(here_), len(there_), len(here_ - there_), len(there_ - here_))
            if floor == 0:
                self.count(mine_clip["by_the_lengths"], len(here_), len(there_), len(here_ - there_), len(there_ - here_))
                # What still differs: each pair's length in the skin that has it, and in the one that has it not.
                for only, has_it, lacks_it in ((sorted(here_ - there_), seen, study), (sorted(there_ - here_), study, seen)):
                    if only:
                        found = np.array(only, dtype=np.int64)
                        self.still["length"].append(np.array([has_it.read_length[pair] for pair in only]))
                        self.still["other"].append(skin.read(lacks_it.places, found)[0])
                        self.still["cornered"].append(depth.corners_shared(skin.welded, found) == 1)
                        self.still["off"].append(np.array([has_it.read_off.get(pair, np.inf) for pair in only]))
                        self.still["along"].append(np.array([has_it.read_along.get(pair, np.inf) for pair in only]))

    @staticmethod
    def count(row, mine, theirs, only_mine, only_theirs):
        row["pairs"] += mine
        row["pairs_of_the_study"] += theirs
        row["only_here"] += only_mine
        row["only_in_the_study"] += only_theirs
        row["frames_with_the_same_pairs"] += int(only_mine == 0 and only_theirs == 0)
        row["frames_with_the_same_count"] += int(mine == theirs)

    def own_report(self):
        """This skin's own pairs, sorted by the corners they share and by the length they share."""
        length, flat, lean, corners, cornered, apart, off, along = (np.concatenate(self.own[key]) if self.own[key] else np.zeros(0) for key in ("length", "flat", "lean", "corners", "cornered_length", "apart_length", "cornered_off", "cornered_along"))
        missed = {key: np.concatenate(value) if value else np.zeros(0) for key, value in self.missed.items()}
        had, beside, hair = missed["had"].astype(bool), along < ALONG, off < HAIR
        out = {"frames": self.frames, "pairs": self.pairs, "in_one_plane": int(flat.sum()), "planes_leaning_under_5_degrees": int((lean < 5).sum())}
        for many, name in enumerate(CORNERS):
            of = corners == many
            out[f"sharing_{name}"] = {
                "pairs": int(of.sum()),
                "a_pair_by_the_length_too": int(is_pair(length[of], corners[of]).sum()),
                "length_mm_half_under": middle(length[of] * 1000),
                "by_length_mm": sorted_by_length(length[of]),
            }
        out["sharing_one"]["read_one_by_one"] = {
            "pairs_by_the_lengths": self.on_a_corner["by_the_lengths"],
            "of_them_the_tree_has": self.on_a_corner["of_them_by_the_lengths_too"],
            "share_the_tree_has": self.on_a_corner["of_them_by_the_lengths_too"] / max(self.on_a_corner["by_the_lengths"], 1),
            "the_tree_has_that_the_lengths_do_not": self.on_a_corner["the_tree_has"] - self.on_a_corner["of_them_by_the_lengths_too"],
            "by_length_mm": sorted_by_length(cornered),
            "by_length_mm_of_those_the_tree_has": sorted_by_length(missed["found_cornered"]),
            "by_length_mm_of_those_the_tree_has_not": sorted_by_length(missed["cornered"]),
            "length_mm_half_under_of_those_the_tree_has": middle(missed["found_cornered"] * 1000),
            "length_mm_half_under_of_those_the_tree_has_not": middle(missed["cornered"] * 1000),
            "by_how_near_a_far_corner_stands_to_the_other_plane_mm": sorted_by_length(off),
            "of_those_the_tree_has": sorted_by_length(missed["found_off"]),
            "of_those_the_tree_has_not": sorted_by_length(missed["off"]),
            "lying_side_along_side": {
                "about": f"pairs in which a side of one triangle from the corner in common runs along a side of the other: the sine of the angle between the two is under {ALONG:g}. They touch along that side and pass through nothing",
                "pairs": int(beside.sum()),
                "of_them_the_tree_has": int((beside & had).sum()),
                "by_how_near_a_far_corner_stands_to_the_other_plane_mm": sorted_by_length(off[beside]),
            },
            "with_a_far_corner_under_a_thousandth_of_a_millimetre_off_the_other_plane": {
                "pairs": int(hair.sum()),
                "of_them_lying_side_along_side": int((hair & beside).sum()),
                "of_them_the_tree_has": int((hair & had).sum()),
                "pairs_farther_off_that_lie_side_along_side": int((~hair & beside).sum()),
            },
        }
        out["sharing_none"]["searched_with_no_tree"] = {
            "pairs_by_the_lengths": self.apart["by_the_lengths"],
            "of_them_the_tree_has": self.apart["of_them_by_the_lengths_too"],
            "the_tree_has_that_the_lengths_do_not": self.apart["the_tree_has"] - self.apart["of_them_by_the_lengths_too"],
            "by_length_mm": sorted_by_length(apart),
            "by_length_mm_of_those_the_tree_has_not": sorted_by_length(missed["apart"]),
            "longest_mm_the_tree_has_not": float(missed["apart"].max() * 1000) if len(missed["apart"]) else 0.0,
        }
        out["by_the_lengths"] = self.on_a_corner["by_the_lengths"] + self.apart["by_the_lengths"]
        out["by_clip"] = {
            clip: {
                "frames": row["frames"], "pairs_the_tree_has": row["by_the_tree"]["pairs"], "pairs_by_the_lengths": row["by_the_lengths"]["pairs"],
                "on_a_corner_by_the_lengths": row["on_a_corner_by_the_lengths"], "of_them_the_tree_has": row["of_them_the_tree_has"],
                "pairs_by_the_lengths_with_a_floor_mm": {f"{floor:g}": count for floor, count in row["with_a_floor"].items()},
            }
            for clip, row in self.clips.items()
        }  # fmt: skip
        out["by_the_lengths_with_a_floor_mm"] = {f"{floor:g}": sum(row["with_a_floor"][floor] for row in self.clips.values()) for floor in GRAZES}
        return out

    def beside(self):
        """How this skin's pairs stand beside the study's."""
        out = {
            "pairs": self.pairs, "pairs_of_the_study": self.theirs, "frames": self.frames, "frames_with_the_same_pairs": int(self.same_pairs), "frames_with_the_same_count": int(self.same_count),
            "largest_difference_in_a_frame": int(self.largest_gap),
            "farthest_from_the_study_mm": self.farthest * 1000, "from_the_study_on_average_mm": self.far_sum / max(self.frames, 1) * 1000,
        }  # fmt: skip
        if self.differ["corners"]:
            here, there, corners, lean, mine = (np.concatenate(self.differ[key]) for key in ("length_here", "length_there", "corners", "lean", "mine"))
        else:
            here = there = lean = np.zeros(0)
            corners, mine = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
        out["only_here"], out["only_in_the_study"] = int(mine.sum()), int((~mine).sum())
        out["in_both"] = self.pairs - out["only_here"]
        differing = {"pairs": len(here), "planes_leaning_under_5_degrees": int((lean < 5).sum())}
        for many, name in enumerate(CORNERS):
            of = corners == many
            has, lacks = is_pair(here[of], corners[of]), is_pair(there[of], corners[of])
            differing[f"sharing_{name}"] = {
                "pairs": int(of.sum()),
                "by_what_the_lengths_say": dict(zip(SAYS, (int((has & lacks).sum()), int((~has & ~lacks).sum()), int((has & ~lacks).sum()), int((~has & lacks).sum())), strict=True)),
                "by_length_mm_where_it_is_a_pair": sorted_by_length(here[of]),
                "by_length_mm_where_it_is_not": sorted_by_length(there[of]),
                "length_mm_half_under_where_it_is_a_pair": middle(here[of] * 1000),
                "lengths_mm_apart_half_under": middle(np.abs(here[of] - there[of]) * 1000),
                "lengths_mm_apart_most": float(np.abs(here[of] - there[of]).max() * 1000) if of.any() else 0.0,
            }
        out["that_differ"] = differing
        out["on_a_corner_read_one_by_one"] = {
            "pairs_by_the_lengths": self.on_a_corner["by_the_lengths"],
            "of_them_the_tree_has": self.on_a_corner["of_them_by_the_lengths_too"],
            "the_tree_has_that_the_lengths_do_not": self.on_a_corner["the_tree_has"] - self.on_a_corner["of_them_by_the_lengths_too"],
        }
        out["with_no_corner_searched_with_no_tree"] = {
            "pairs_by_the_lengths": self.apart["by_the_lengths"],
            "of_them_the_tree_has": self.apart["of_them_by_the_lengths_too"],
            "the_tree_has_that_the_lengths_do_not": self.apart["the_tree_has"] - self.apart["of_them_by_the_lengths_too"],
        }
        out["with_a_floor_mm"] = {f"{floor:g}": dict(row) for floor, row in self.floors.items()}
        out["by_the_lengths_with_a_floor_mm"] = {f"{floor:g}": dict(row) for floor, row in self.lengths.items()}
        length, other, cornered, off, along = (np.concatenate(self.still[key]) if self.still[key] else np.zeros(0) for key in ("length", "other", "cornered", "off", "along"))
        cornered = cornered.astype(bool)
        out["by_the_lengths_that_differ"] = {
            "pairs": len(length),
            "sharing_none": {
                "pairs": int((~cornered).sum()),
                "by_length_mm_where_it_is_a_pair": sorted_by_length(length[~cornered]),
                "length_mm_half_under": middle(length[~cornered] * 1000),
                "longest_mm": float(length[~cornered].max() * 1000) if (~cornered).any() else 0.0,
            },
            "sharing_one": {
                "pairs": int(cornered.sum()),
                "by_length_mm_where_it_is_a_pair": sorted_by_length(length[cornered]),
                "by_length_mm_where_it_is_not": sorted_by_length(other[cornered]),
                "within_a_tenth_of_a_millimetre_of_the_floor_in_both": int(((np.abs(length[cornered] - FLOOR) < 1e-4) & (np.abs(other[cornered] - FLOOR) < 1e-4)).sum()),
                "by_how_near_a_far_corner_stands_to_the_other_plane_mm": sorted_by_length(off[cornered]),
                "a_far_corner_stands_off_mm_half_under": middle(off[cornered] * 1000),
                "a_far_corner_stands_off_mm_most": float(off[cornered].max() * 1000) if cornered.any() else 0.0,
                "lying_side_along_side": int((along[cornered] < ALONG).sum()),
                "sharing_nothing_where_it_is_not": int((other[cornered] <= 0).sum()),
            },
        }
        out["by_clip"] = {clip: {"frames": row["frames"], "by_the_tree": dict(row["by_the_tree"]), "by_the_lengths": dict(row["by_the_lengths"])} for clip, row in self.clips.items()}
        return out


TURNS = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
# Two sides from one corner run along each other where the sine of the angle between them is under this: a side of 2 cm then lies within 0.02 mm of the other's line.
ALONG = 1e-3
# A far corner nearer than this to the other triangle's plane, in metres, stands in it for all a single float can tell of a place four metres from the origin.
HAIR = 1e-6
# Pairs on a corner the tool's own check makes up and lists eighteen ways.
MADE_UP = 200


def has(spots, polygons):
    """Whether Blender's tree of a few triangles calls any two of them a pair."""
    tree = BVHTree.FromPolygons([tuple(float(number) for number in spot) for spot in np.asarray(spots, dtype=np.float32)], polygons, all_triangles=True, epsilon=moving.EPSILON)
    return any(a != b for a, b in tree.overlap(tree))


def ways_of(faces, common):
    """The eighteen ways of listing two triangles that leave both where they are and as they face: either one first, each beginning at any of its three corners. Each comes as the two lists and where the corner in common stands in them."""
    for lead, follow in ((0, 1), (1, 0)):
        for turn_first in TURNS:
            for turn_second in TURNS:
                one, other = [faces[lead][at] for at in turn_first], [faces[follow][at] for at in turn_second]
                yield one, other, one.index(common), other.index(common)


def alone(skin, seen):
    """Each pair on a corner that the lengths name, asked of Blender's tree again with nothing else in it.

    For each such pair: whether the tree of the whole skin had it,
    whether a tree of the two triangles has it as they stand, whether it
    still has it a metre along, and what it answers for each of the
    eighteen ways of listing the same two triangles: either one first,
    and each beginning at any of its three corners, which turns neither
    over. The eighteen answers come with where the corner in common then
    stands in the first triangle's list and in the second's, and with
    what the arithmetic read from Blender's source foretells: a pair,
    unless the corner in common is second in a list and its height off
    the other triangle's plane comes out as exactly nothing.
    """
    whole = as_set(seen.pairs)
    out, ones, others, where, stood, shifted = [], [], [], [], [], []
    for pair, along in zip(seen.cornered.tolist(), seen.cornered_along.tolist(), strict=True):
        faces = [[int(corner) for corner in skin.welded[face]] for face in pair]
        common = next(corner for corner in faces[0] if corner in faces[1])
        local = {corner: at for at, corner in enumerate(dict.fromkeys(faces[0] + faces[1]))}
        spots = seen.places[list(local)]
        as_listed = [tuple(local[corner] for corner in face) for face in faces]
        ways = []
        for one, other, here, there in ways_of(faces, common):
            ways.append([here, there, has(spots, [tuple(local[corner] for corner in one), tuple(local[corner] for corner in other)])])
            ones.append(seen.places[one])
            others.append(seen.places[other])
            where.append((here, there))
        moved = (spots + (1.0, 0.0, 0.0)).astype(np.float32).astype(np.float64)
        stood.append([spots[list(face)] for face in as_listed])
        shifted.append([moved[list(face)] for face in as_listed])
        out.append([tuple(pair) in whole, has(spots, as_listed), has(moved, as_listed), ways, [faces[0].index(common), faces[1].index(common)], along < ALONG])
    if out:
        lost = depth.lost_on_a_corner(np.array(ones), np.array(others), *np.array(where).T)
        places = np.array([one[4] for one in out]).T
        here, there = (depth.lost_on_a_corner(np.array(told)[:, 0], np.array(told)[:, 1], *places) for told in (stood, shifted))
        for at, one in enumerate(out):
            for way, gone in zip(one[3], lost[18 * at : 18 * at + 18], strict=True):
                way.append(not bool(gone))
            one[4] = (not bool(here[at]), not bool(there[at]))
    return out


def listed(asked):
    """What the eighteen ways of listing two triangles gave, over every pair asked."""
    table = [[[0, 0] for _ in range(3)] for _ in range(3)]
    found_in = [0] * 19
    foretold = {"listings": 0, "the_tree_answers_as_foretold": 0, "a_pair_foretold": 0, "a_pair_foretold_and_the_tree_has_none": 0, "none_foretold_and_the_tree_has_one": 0}
    joins = {"pairs": 0, "listings": 0, "the_tree_answers_as_foretold": 0}
    for *_, ways, _, beside in asked:
        found_in[sum(yes for _, _, yes, _ in ways)] += 1
        joins["pairs"] += int(beside)
        for lead, follow, yes, said in ways:
            table[lead][follow][0] += int(yes)
            table[lead][follow][1] += 1
            foretold["listings"] += 1
            foretold["the_tree_answers_as_foretold"] += int(yes == said)
            foretold["a_pair_foretold"] += int(said)
            foretold["a_pair_foretold_and_the_tree_has_none"] += int(said and not yes)
            foretold["none_foretold_and_the_tree_has_one"] += int(yes and not said)
            joins["listings"] += int(beside)
            joins["the_tree_answers_as_foretold"] += int(beside and yes == said)
    return {
        "about": "each pair on a corner that the lengths name in the study, asked of a tree that holds only its two triangles: as they stand, a metre along, and listed in each of eighteen ways that leave both triangles where they are and as they face",
        "pairs": len(asked),
        "the_whole_skins_tree_has": sum(whole for whole, *_ in asked),
        "a_tree_of_the_two_has": sum(there for _, there, *_ in asked),
        "both_trees_answer_alike": sum(whole == there for whole, there, *_ in asked),
        "a_metre_along_the_tree_of_the_two_has": sum(moved for _, _, moved, *_ in asked),
        "the_tree_of_the_two_answers_alike_a_metre_along": sum(there == moved for _, there, moved, *_ in asked),
        "foretold": {
            "about": "what the arithmetic of crossing_maths.lost_on_a_corner foretells for each listing: no pair where the corner in common is second in a triangle's list and its height off the other triangle's plane, worked as Blender's source works it, is exactly nothing; a pair otherwise",
            **foretold,
            "the_whole_skins_tree_answers_as_foretold": sum(whole == said[0] for whole, *_, said, _ in asked),
            "a_metre_along_the_tree_of_the_two_answers_as_foretold": sum(moved == said[1] for _, _, moved, _, said, _ in asked),
            "of_pairs_lying_side_along_side": joins,
            "of_the_other_pairs": {key: (len(asked) if key == "pairs" else foretold[key]) - joins[key] for key in joins},
        },
        "pairs_by_how_many_of_18_listings_have_them": {f"{many}": count for many, count in enumerate(found_in) if count},
        "had_in_every_listing": found_in[18],
        "had_in_no_listing": found_in[0],
        "had_in_some_and_not_others": sum(found_in[1:18]),
        "by_where_the_corner_in_common_stands": {
            "about": "rows: its place in the first triangle's list of three. Columns: its place in the second's. Each cell: listings the tree called a pair, of listings asked",
            "had": [[cell[0] for cell in row] for row in table],
            "asked": [[cell[1] for cell in row] for row in table],
        },
    }


# --- a check that needs no study --------------------------------------------------


def self_test():
    """Check on made-up triangles that the length read here agrees with what Blender's tree calls a pair."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # A plate of two triangles in the ground, and blades that stand through it, beside it and on a corner of it.
    plate = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (2.0, 2.0, 0.0)]
    points, faces, asked = list(plate), [(0, 1, 2), (1, 3, 2)], []

    def blade(corners, pair_with, length, shares):
        own = []
        for corner in corners:
            if isinstance(corner, int):
                own.append(corner)
            else:
                own.append(len(points))
                points.append(corner)
        faces.append(tuple(own))
        asked.append((len(faces) - 1, pair_with, length, shares))

    # Through the first triangle of the plate along a line a quarter of a metre long, sharing no corner with it.
    blade([(0.5, 0.25, -1.0), (0.5, 0.75, -1.0), (0.5, 0.5, 1.0)], 0, 0.25, 0)
    # Above the plate by a hundredth of a millimetre at its lowest: no pair.
    blade([(1.5, 1.25, 1e-5), (1.5, 1.75, 1e-5), (1.5, 1.5, 1.0)], 1, 0.0, 0)
    # Its tip a hundredth of a millimetre below the plate: a pair, by a line of that order.
    blade([(1.2, 1.5, 1.0), (1.4, 1.5, 1.0), (1.3, 1.5, -1e-5)], 1, 2e-6, 0)
    # On a corner of the plate and through it along 2 mm of line, and on another along 5 mm: under and over the floor for triangles that share a corner.
    half = 0.01
    for corner, towards, reach, of in ((0, 1.0, 0.002, 0), (3, -1.0, 0.005, 1)):
        middle_x, middle_y = (plate[corner][axis] + towards * reach / math.sqrt(2) for axis in (0, 1))
        blade([corner, (middle_x + half, middle_y - half, half), (middle_x - half, middle_y + half, -half)], of, reach, 1)
    made = np.array(points)
    triangles = np.array(faces, dtype=np.int64)
    skin = Skin(made, triangles)
    need(skin.count == len(made) and len(skin.index) == len(triangles), "the made-up triangles are not kept as they were made")
    places = skin.places(made)
    pairs = skin.crossing(places)
    had = {tuple(pair) for pair in pairs.tolist()}
    every = np.array([(min(a, b), max(a, b)) for a in range(len(faces)) for b in range(a + 1, len(faces))], dtype=np.int64)
    length, flat, _, corners = skin.read(places, every)
    need(not flat[corners < 2].any() and bool(flat[corners == 2].all()), "only the two triangles of the plate lie in one plane, and the lengths read otherwise")
    by_length = {tuple(pair) for pair, yes, shared in zip(every.tolist(), is_pair(length, corners).tolist(), corners.tolist(), strict=True) if yes and shared < 2}
    need(by_length == had, f"Blender's tree has the pairs {sorted(had)} and the lengths say {sorted(by_length)}")
    read = depth.keyed(every, length)
    for face, other, expected, shares in asked:
        pair = (min(face, other), max(face, other))
        need(int(corners[every.tolist().index(list(pair))]) == shares, f"triangles {pair} are read as sharing another number of corners than {shares}")
        if expected is not None:
            need(abs(read[pair] - expected) <= 1e-6 + 0.6 * expected * (expected < 1e-5), f"triangles {pair} share {read[pair]:.6g} m, where {expected:g} was made")
    short, long = read[(0, 5)], read[(1, 6)]
    # The pair on a corner that shares 5 mm, asked of a tree of its own with its corners listed eighteen ways. Where the corner in common is second in neither list the tree must have it.
    ways = alone(skin, Seen(skin, places))
    need(len(ways) == 1, f"the lengths name {len(ways)} pairs on a corner where one was made")
    whole, as_listed, _, listings, _, _ = ways[0]
    need(whole and as_listed, "the tree does not have the made-up pair on a corner as it is listed")
    need(all(yes for lead, follow, yes, _ in listings if lead != 1 and follow != 1), "listed with the corner in common second in neither list, the tree does not have the made-up pair on a corner")
    need(not any(yes for lead, follow, yes, _ in listings if lead == 1 and follow == 1), "listed with the corner in common second in both lists, the tree has the made-up pair on a corner")
    need(all(yes == said for *_, yes, said in listings), "the tree does not answer for the made-up pair on a corner as the arithmetic read from Blender's source foretells")
    listed_as_a_pair = sum(yes for _, _, yes, _ in listings)
    # Pairs on a corner made anywhere within three metres, each through the other by centimetres, each listed eighteen ways: the tree must answer for every listing as the arithmetic read from Blender's source foretells.
    scatter = np.random.default_rng(SEED)
    foretold = {"asked": 0, "alike": 0, "had": 0}
    for _ in range(MADE_UP):
        corner = scatter.uniform(-3.0, 3.0, 3)
        far = np.array([(0.05, 0.0, 0.0), (0.0, 0.05, 0.0), (0.03, 0.03, 0.03), (0.03, 0.03, -0.03)]) + scatter.normal(0.0, 0.004, (4, 3))
        spots = np.vstack([corner, corner + far]).astype(np.float32).astype(np.float64)
        for one, other, here, there in ways_of([[0, 1, 2], [0, 3, 4]], 0):
            yes = has(spots, [tuple(one), tuple(other)])
            said = not bool(depth.lost_on_a_corner(spots[one][None], spots[other][None], np.array([here]), np.array([there]))[0])
            foretold["asked"] += 1
            foretold["alike"] += int(yes == said)
            foretold["had"] += int(yes)
    need(foretold["alike"] == foretold["asked"], f"of {foretold['asked']} listings of made-up pairs on a corner the tree answers as foretold for {foretold['alike']}")
    need(0.5 * foretold["asked"] < foretold["had"] < 0.8 * foretold["asked"], f"of {foretold['asked']} listings of made-up pairs on a corner the tree has {foretold['had']}")
    need(short < FLOOR < long and (0, 5) not in had and (1, 6) in had, f"on a corner of the plate the blades share {short * 1000:.3f} and {long * 1000:.3f} mm, and Blender's tree has {sorted(had)}")
    # A box through a box, by the toolbox's own kind of mesh: every pair Blender finds shares a line, and none it does not find does.
    found = bmesh.new()
    bmesh.ops.create_cube(found, size=1.0)
    bmesh.ops.triangulate(found, faces=found.faces)
    box = np.array([tuple(vertex.co) for vertex in found.verts])
    sides = np.array([[vertex.index for vertex in face.verts] for face in found.faces], dtype=np.int64)
    found.free()
    turn = np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    both = np.vstack([box, box @ turn.T * 0.9 + (0.31, 0.17, 0.43)])
    boxes = Skin(both, np.vstack([sides, sides + len(box)]))
    there = boxes.places(both)
    met = boxes.crossing(there)
    need(len(met) > 0, "two boxes that pass through each other have no pair")
    each = np.array([(a, b) for a in range(2 * len(sides)) for b in range(a + 1, 2 * len(sides))], dtype=np.int64)
    lengths, level, _, common = boxes.read(there, each)
    need({tuple(pair) for pair in met.tolist()} == {tuple(pair) for pair, yes, shared, same in zip(each.tolist(), is_pair(lengths, common).tolist(), common.tolist(), level.tolist(), strict=True) if yes and shared < 2 and not same}, "Blender's tree and the lengths do not name the same pairs of two boxes")
    searched = Seen(boxes, there)
    need(as_set(searched.apart) | as_set(searched.cornered) == as_set(met), "a search with no tree does not find the pairs of two boxes that Blender's tree has")
    print(
        f"crossing depth: self-test passed · of {len(every)} made-up pairs Blender's tree has {len(had)}, the ones the lengths name · a blade's tip a hundredth of a millimetre through the plate shares {read[(1, 4)] * 1000:.4f} mm with it · "
        f"on a corner, lines of {short * 1000:.2f} and {long * 1000:.2f} mm stand either side of the floor of {FLOOR * 1000:.2f} mm · the longer is a pair in {listed_as_a_pair} of 18 ways of listing its corners · {MADE_UP} more pairs on a corner made anywhere within three metres are a pair in {foretold['had']} of {foretold['asked']} listings, each as the arithmetic read from Blender's source foretells · two boxes cross in {len(met)} pairs by both the tree and a search with none"
    )


# --- the study ------------------------------------------------------------------------


def main():
    args = arguments()
    need(jobs.threads(sys.argv) == refit.THREADS, f"start Blender with --threads {refit.THREADS}, as `just crossing-depth` does")
    if args.self_test:
        self_test()
        return
    need(EXPORT.is_file(), f"{EXPORT} is missing")
    export = json.loads(EXPORT.read_text())
    kept = JOB.build / refit.NAME
    need(kept.is_file(), f"{kept} is missing. Write it: just refit-export --of refit-v12")
    data = kept.read_bytes()
    need(hashlib.sha256(data).hexdigest() == export["file"]["sha256"], f"{kept} is not the file {EXPORT.name} names")
    scene, found, clips, saved, scale, _ = refit.opened(JOB)
    rig, skin_thing = found[RIG], found[SKIN]
    things = [found[name] for name in PARTS]
    starts = np.cumsum([0, *[len(thing.data.vertices) for thing in things]])
    cut = {name: slice(int(starts[at]), int(starts[at + 1])) for at, name in enumerate(PARTS)}
    basis, faces = third.keyed(skin_thing.data.shape_keys.key_blocks[0]), second.triangles(skin_thing.data)
    skin = Skin(basis, faces)
    frames = {clip: sorted({*refit.FRAMES[clip][:: 8 if args.quick else 1], *([MAPPED[1]] if clip == MAPPED[0] else [])}) for clip in base.CLIPS}
    # On the stand the study keeps it on. The refit counted it standing where the seventh refit's animal stands, and moved it here afterwards.
    print("crossing depth: sampling the study on its stand")
    rate = scene.render.fps / scene.render.fps_base
    stood = {}
    for clip, action in clips.items():
        base.play(rig, action)
        stood[clip] = []
        for frame in frames[clip]:
            base.moment(scene, round(frame / base.FPS * rate, 9))
            bpy.context.view_layer.update()
            stood[clip].append(base.drawn(skin_thing))
    print("crossing depth: sampling the study as the export does")
    truth = refit.sampled(scene, rig, things, clips, ("keys", "frames"))
    base.at_rest(rig)
    with tempfile.TemporaryDirectory() as folder:
        thirty, _, rest, _ = refit.exported(scene, found, clips, Path(folder), JOB, Path(folder) / refit.THIRTY)
    need(len(thirty) == export["with_thirty_keys_a_second"]["bytes"], "the thirty-key file written here is not the size the third export measured")
    files = {"file": player.Model(*candidate.split_glb(data)), "thirty": player.Model(*candidate.split_glb(thirty))}
    laid = {name: refit.laid_out(model) for name, model in files.items()}
    need(refit.same_points(laid["file"], laid["thirty"]), "the kept file does not hold the same points in the same order as the thirty-key file")
    _, first, _ = refit.ordered(files["thirty"], laid["thirty"], truth, cut, rest)
    need(bool((first[SKIN][np.unique(faces)] >= 0).all()), "a point of the study's skin that a triangle uses is not in the file")

    names = ["stand", "file", "thirty", *[f"jostled {length:g}" for length in JOSTLES]]
    tallies = {name: Tally() for name in ("study", *names)}
    random = np.random.default_rng(SEED)
    saved_counts, stand_counts, asked_alone, joins, mapped = [], [], [], [], None
    for clip in base.CLIPS:
        print(f"crossing depth: {clip} · {len(frames[clip])} frames")
        all_frames = refit.FRAMES[clip]
        for at, frame in enumerate(frames[clip]):
            where = all_frames.index(frame)
            study = Seen(skin, skin.places(truth[clip]["frames"][where][cut[SKIN]].astype(np.float64) * scale))
            tallies["study"].add(skin, study, None, clip)
            asked_alone += alone(skin, study)
            joins.append(skin.joins(study.places))
            if (clip, frame) == MAPPED:
                mapped = study
            others = {
                "stand": stood[clip][at],
                "file": refit.played(files["file"], laid["file"], SKIN, clip, frame / base.FPS)[first[SKIN]] * scale,
                "thirty": refit.played(files["thirty"], laid["thirty"], SKIN, clip, frame / base.FPS)[first[SKIN]] * scale,
            }
            for name, points in others.items():
                # A skin on its stand is read beside the study where the study is: a pair is the same two triangles wherever the animal stands.
                seen = Seen(skin, skin.places(points))
                beside = moved_onto(seen.places, study.places) if name == "stand" else seen.places
                tallies[name].add(skin, seen, study, clip, np.linalg.norm(beside - study.places, axis=1))
                if name == "stand":
                    stand_counts.append(len(seen.pairs))
            for length in JOSTLES:
                moved = (study.places + random.normal(0.0, length / 1000, study.places.shape)).astype(np.float32).astype(np.float64)
                tallies[f"jostled {length:g}"].add(skin, Seen(skin, moved), study, clip, np.linalg.norm(moved - study.places, axis=1))
            saved_counts.append(int(saved["by_frame"][clip][JOB.key]["pairs"][where]))

    told = {name: tallies[name].beside() for name in names}
    numbers = {
        "about": "Which crossing pairs of the twelfth refit's skin a file, a thirty-key file, the study on its stand and the study with every point jostled have that the study where the export counts it has not, and the length of the line each pair shares",
        "version": VERSION,
        "blender": bpy.app.version_string,
        "study": export["study"]["file"],
        "study_numbers_sha256": export["study"]["numbers_sha256"],
        "file_sha256": export["file"]["sha256"],
        "metres_for_one_file_unit": scale,
        "rule": {
            "sharing_no_corner": "a pair wherever the two triangles meet",
            "sharing_one_corner_floor_mm": FLOOR * 1000,
            "sharing_two_corners": "never a pair",
            "read": "the length of the line two triangles share, by Möller's interval test in double precision on the single floats Blender's tree is given",
        },
        "frames": sum(len(found_) for found_ in frames.values()),
        "mapped": {"clip": MAPPED[0], "frame": MAPPED[1], **marked(mapped)},
        "the_study_where_the_export_counts_it": tallies["study"].own_report(),
        "the_study_on_its_stand": {
            **told["stand"],
            "frames_with_the_count_the_refit_saved": sum(a == b for a, b in zip(stand_counts, saved_counts, strict=True)),
            "pairs_the_refit_saved": sum(saved_counts),
            "largest_difference_from_the_count_the_refit_saved": max(abs(a - b) for a, b in zip(stand_counts, saved_counts, strict=True)),
        },
        "the_file": told["file"],
        "the_thirty_key_file": told["thirty"],
        "the_study_jostled_mm": {f"{length:g}": told[f"jostled {length:g}"] for length in JOSTLES},
        "jostled_with_seed": SEED,
        "two_triangles_alone": listed(asked_alone),
        "triangles_with_just_one_corner_in_common": len(skin.cornered),
        "of_them_lying_side_along_side": {
            "about": f"pairs of the skin's triangles with one corner in common in which a side of one from that corner runs along a side of the other, the sine of the angle between the two under {ALONG:g}, whether or not the lengths name them as a pair: the fewest and the most in a frame of the study",
            "fewest_in_a_frame": min(joins),
            "most_in_a_frame": max(joins),
        },
    }
    numbers = base.tidy(numbers)
    for name in ("stand", "file", "thirty", *[f"jostled {length:g}" for length in JOSTLES]):
        one = told[name]
        differing = one["that_differ"]
        print(
            f"crossing depth: {name} · within {one['farthest_from_the_study_mm']:.4g} mm of the study · {one['pairs']} pairs, the study {one['pairs_of_the_study']} · {one['only_here']} only here, {one['only_in_the_study']} only in the study · the same pairs in {one['frames_with_the_same_pairs']} frames · "
            f"of those that differ {differing['sharing_one']['pairs']} share a corner and {differing['sharing_none']['pairs']} none · by the lengths {one['by_the_lengths_with_a_floor_mm']['0']['only_here']} and {one['by_the_lengths_with_a_floor_mm']['0']['only_in_the_study']} differ, the same pairs in {one['by_the_lengths_with_a_floor_mm']['0']['frames_with_the_same_pairs']} frames, "
            f"and with grazes under 0.01 mm left out {one['by_the_lengths_with_a_floor_mm']['0.01']['only_here']} and {one['by_the_lengths_with_a_floor_mm']['0.01']['only_in_the_study']}, the same pairs in {one['by_the_lengths_with_a_floor_mm']['0.01']['frames_with_the_same_pairs']} frames"
        )
    own = numbers["the_study_where_the_export_counts_it"]
    print(
        f"crossing depth: the study has {own['pairs']} pairs · {own['sharing_one']['pairs']} share a corner, {own['sharing_one']['a_pair_by_the_length_too']} of them a pair by the length too · "
        f"{own['sharing_none']['pairs']} share none, {own['sharing_none']['a_pair_by_the_length_too']} of them a pair by the length too · read one by one, {own['sharing_one']['read_one_by_one']['pairs_by_the_lengths']} pairs on a corner share more than the floor and the tree has {own['sharing_one']['read_one_by_one']['of_them_the_tree_has']} of them · "
        f"alone, a tree of the two has {numbers['two_triangles_alone']['a_tree_of_the_two_has']} of {numbers['two_triangles_alone']['pairs']}, answers as the whole skin's for {numbers['two_triangles_alone']['both_trees_answer_alike']} and alike a metre along for {numbers['two_triangles_alone']['the_tree_of_the_two_answers_alike_a_metre_along']} · "
        f"listed eighteen ways, {numbers['two_triangles_alone']['had_in_every_listing']} are a pair in every one, {numbers['two_triangles_alone']['had_in_no_listing']} in none and {numbers['two_triangles_alone']['had_in_some_and_not_others']} in some · "
        f"with no corner in common a search with no tree finds {own['sharing_none']['searched_with_no_tree']['pairs_by_the_lengths']}, the tree has {own['sharing_none']['searched_with_no_tree']['of_them_the_tree_has']} of them and {own['sharing_none']['searched_with_no_tree']['the_tree_has_that_the_lengths_do_not']} more · on its stand the refit's own count in {numbers['the_study_on_its_stand']['frames_with_the_count_the_refit_saved']} of {numbers['frames']} frames"
    )
    if args.quick:
        if mapped is not None:
            print(f"crossing depth: a map of the quick look · {drawn_map(skin, mapped, Path(tempfile.gettempdir()) / 'crossing-map-quick.webp')}")
        print("crossing depth: a quick look, nothing saved · " + json.dumps({"alone": numbers["two_triangles_alone"], "the_study": own, "the_file": numbers["the_file"]["by_the_lengths_with_a_floor_mm"], "stand": numbers["the_study_on_its_stand"]["by_the_lengths_with_a_floor_mm"], "jostled": numbers["the_study_jostled_mm"]["0.001"]["by_the_lengths_with_a_floor_mm"]}))
        return
    need(numbers["the_file"]["pairs"] == export["crossings"]["all"]["pairs"] and numbers["the_file"]["pairs_of_the_study"] == export["crossings"]["all"]["pairs_of_the_study_in_the_same_place"], "the file's pairs and the study's are not the third export's counts")
    need(numbers["the_file"]["only_here"] == export["crossings"]["all"]["pairs_only_in_the_file"] and numbers["the_file"]["only_in_the_study"] == export["crossings"]["all"]["pairs_only_in_the_study"], "the pairs only one of the file and the study has are not the third export's counts")
    need(numbers["the_thirty_key_file"]["pairs"] == export["with_thirty_keys_a_second"]["crossings"]["all"]["pairs"], "the thirty-key file's pairs are not the third export's count")
    out = args.out / "depth.json"
    if args.verify:
        need(out.is_file(), f"{out} is missing")
        gaps = base.differing(numbers, json.loads(out.read_text()))
        need(not gaps, "the numbers differ from depth.json: " + "; ".join(gaps[:6]))
        print("crossing depth: the numbers agree with depth.json")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n")
    if not args.no_views:
        print(f"crossing depth: drew {args.out / MAP} · {drawn_map(skin, mapped, args.out / MAP)}")
    print(f"crossing depth: wrote {out}")


if __name__ == "__main__":
    main()
