"""Tests for walking a jointed model with its hips set wider and its feet set to a track, on a made-up pair of legs.

The pair hangs its legs 0.2 m apart, as the published leg does, and a
made-up joining table says another hip puts them 0.36 m apart. No deposit
is read.
"""

from __future__ import annotations

import copy
import functools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_balance
import bones_hip_walk
import bones_stand
import bones_step
from bones import balance, hips, simm, stand, trackway
from bones.made_up import HEAVY
from bones.table import differing
from bones_step import Moment

MODEL = simm.read_joints(HEAVY)
REAL_SCALES = bones_balance.scales
RIGHT, LEFT = "floor", "floor_L"
DROP = 0.2
WIDE = 0.36
TRACKS = (0.2, 0.1)
STEP = 0.45


def ready(model: simm.Model) -> bones_balance.Scales:
    """A made-up pair made ready to weigh, as the walking study's own tests make it."""
    st = bones_stand.stance(
        model, moved="hips", planted=(RIGHT, LEFT), stands_in=RIGHT, fold=("hip_extension", "knee_angle", "ankle_angle"), sideways=("roll", "knee_varus", "hip_abduction", "hip_rotation")
    )
    return REAL_SCALES(model, {RIGHT: ("sole", "ankle"), LEFT: ("sole_L", "ankle_L")}, "ankle_angle", RIGHT, st)


SCALES = ready(MODEL)
REST = simm.placed(MODEL, None, RIGHT)
WIDER = hips.spread(MODEL, WIDE, *bones_hip_walk.HIPS)
SOURCE = {"what": "a made-up pair", "doi": "none", "paper": "none", "file": "none.zip", "bytes": 1, "sha256": "aa", "licence": "none"}
STOOD = {
    "version": "made-up-v3",
    "source": {"sha256": "aa"},
    "stance": {"moved": "hips"},
    "solver": {"reach": "one way", "choose": "another"},
    "own_height": {"drop_m": DROP, "hip_height_m": 1.75},
}
CARRIED = {"right": [0.65, 0.12, 0.17], "left": [0.70, 0.13, -0.18]}
TURN = [2.0, -1.0, 0.5]
JOIN: dict[str, Any] = {
    "version": "made-up-v10",
    "source": {"leg": {"sha256": "aa"}, "tail": {"what": "a made-up hip"}},
    "right": {"centre": {"model": [float(part) for part in REST["thigh"][:3, 3]], "carried": CARRIED["right"]}},
    "left": {"centre": {"model": [float(part) for part in REST["thigh_L"][:3, 3]], "carried": CARRIED["left"]}},
    "both": {"hip_centres_apart": {"model": 0.2, "carried": WIDE}, "turned_alike": {"turn": TURN}},
}
# A study small enough to run as a test: one more height, two frames a second and a coarse search for the longest step.
SMALL = {"DROPS": (0.3,), "FPS": 2, "SAMPLES": 2, "DENSE": 3, "STRIDE": 0.3, "FINE": 0.1, "FAR": 1.5}
# What the study solved the one time it is run whole, in the order it was asked for.
CANNED: dict[str, list[Any]] = {"cased": [], "tracked": []}


def small() -> Any:
    return mock.patch.multiple(bones_step, **SMALL)


def made_up() -> Any:
    return mock.patch.object(bones_balance, "scales", side_effect=ready)


@functools.cache
def walked() -> dict[str, Any]:
    """The walking study's own table for the pair as it is."""
    weighed = {"at_rest": {"weight": [float(part) for part in balance.weighed(MODEL, SCALES.rest)[1]]}}
    with made_up(), small():
        table, _ = bones_step.study(MODEL, STOOD, weighed)
    return {"version": "made-up-v5", "source": {"sha256": "aa"}, **table}


@functools.cache
def studied() -> tuple[dict[str, Any], dict[str, Any]]:
    """The small study, made once, with what it solved kept."""

    def kept(name: str) -> Any:
        real = getattr(bones_hip_walk, name)

        def run(job: Any) -> Any:
            out = real(job)
            CANNED[name].append(copy.deepcopy(out))
            return out

        return mock.patch.object(bones_hip_walk, name, side_effect=run)

    with made_up(), small(), kept("cased"), kept("tracked"):
        return bones_hip_walk.study(MODEL, STOOD, walked(), JOIN, RIGHT, tracks=TRACKS)


def again(table: dict[str, Any] | None = None, join: dict[str, Any] | None = None, cased: list[Any] | None = None, tracked: list[Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The study run again on what it solved the first time, with something changed."""
    studied()
    with (
        made_up(),
        small(),
        mock.patch.object(bones_hip_walk, "cased", side_effect=copy.deepcopy(cased or CANNED["cased"])),
        mock.patch.object(bones_hip_walk, "tracked", side_effect=copy.deepcopy(tracked or CANNED["tracked"])),
    ):
        return bones_hip_walk.study(MODEL, STOOD, table or walked(), join or JOIN, RIGHT, tracks=TRACKS)


class ShapedTest(unittest.TestCase):
    def test_a_case_is_the_model_with_wider_hips_or_a_centred_pelvis_or_both(self) -> None:
        self.assertIs(bones_hip_walk.shaped(MODEL, None, False), MODEL)
        wide = bones_hip_walk.shaped(MODEL, WIDE, False)
        self.assertAlmostEqual(hips.apart(wide, "hip", "hip_L"), WIDE, places=12)
        self.assertEqual(wide.segments, MODEL.segments)
        centred = bones_hip_walk.shaped(MODEL, None, True)
        self.assertEqual(centred.joints, MODEL.joints)
        np.testing.assert_allclose(centred.segments["hips"].centre, (0.3, -0.1, -0.05), atol=1e-12)
        both = bones_hip_walk.shaped(MODEL, WIDE, True)
        self.assertAlmostEqual(hips.apart(both, "hip", "hip_L"), WIDE, places=12)
        np.testing.assert_allclose(both.segments["hips"].centre, (0.3, -0.1, -0.05), atol=1e-12)

    def test_the_four_cases_are_every_pairing_and_the_first_is_the_model_untouched(self) -> None:
        self.assertEqual([(case.name, case.wide, case.midline) for case in bones_hip_walk.CASES], [("file", False, False), ("wide", True, False), ("file_midline", False, True), ("wide_midline", True, True)])
        # The cases walked over the tracks are the two with the hips at the scanned width.
        self.assertEqual(list(bones_hip_walk.SERIES), [case.name for case in bones_hip_walk.CASES if case.wide])
        self.assertEqual(bones_hip_walk.HIPS, ("hip", "hip_L"))
        self.assertEqual(bones_hip_walk.TRACKS[-1], 0.0)
        self.assertEqual(sorted(bones_hip_walk.TRACKS, reverse=True), list(bones_hip_walk.TRACKS))


class SetInTest(unittest.TestCase):
    ASKED = (
        (-1, Moment({RIGHT: (0.0, 0.0, 0.0), LEFT: (0.45, 0.0, 0.0)}, (RIGHT, LEFT), {RIGHT: 1.0, LEFT: 0.0})),
        (3, Moment({RIGHT: (0.3, 0.12, 0.0), LEFT: (0.45, 0.0, 0.0)}, (LEFT,), {RIGHT: 0.0, LEFT: 1.0})),
    )

    def test_each_piece_of_ground_goes_across_towards_the_other_foots_line(self) -> None:
        out = bones_hip_walk.set_in(self.ASKED, {RIGHT: 0.0, LEFT: -0.32}, 0.06)
        self.assertEqual([which for which, _ in out], [-1, 3])
        for (_, was), (_, now) in zip(self.ASKED, out, strict=True):
            # The right foot's line is the one further to the right, so it goes left and the left foot right.
            np.testing.assert_allclose(now.feet[RIGHT], (was.feet[RIGHT][0], was.feet[RIGHT][1], -0.06), atol=1e-15)
            np.testing.assert_allclose(now.feet[LEFT], (was.feet[LEFT][0], was.feet[LEFT][1], 0.06), atol=1e-15)
            self.assertEqual((now.down, now.over), (was.down, was.over))
        # With the lines the other way round, each goes the other way.
        other = bones_hip_walk.set_in(self.ASKED, {RIGHT: -0.32, LEFT: 0.0}, 0.06)
        self.assertAlmostEqual(other[0][1].feet[RIGHT][2], 0.06, places=15)
        self.assertAlmostEqual(other[0][1].feet[LEFT][2], -0.06, places=15)
        # Set in by nothing, nothing is moved, and set in by less than nothing the feet go apart.
        self.assertEqual(bones_hip_walk.set_in(self.ASKED, {RIGHT: 0.0, LEFT: -0.32}, 0.0), list(self.ASKED))
        self.assertAlmostEqual(bones_hip_walk.set_in(self.ASKED, {RIGHT: 0.0, LEFT: -0.32}, -0.1)[1][1].feet[RIGHT][2], 0.1, places=15)

    def test_feet_that_rest_on_one_line_have_no_way_towards_each_other(self) -> None:
        with self.assertRaisesRegex(ValueError, "rest on one line"):
            bones_hip_walk.set_in(self.ASKED, {RIGHT: -0.1, LEFT: -0.1}, 0.05)
        self.assertEqual(bones_hip_walk.set_in(self.ASKED, {RIGHT: -0.1, LEFT: -0.1}, 0.0), list(self.ASKED))


class TrackedTest(unittest.TestCase):
    """One walk of the wide pair at each track."""

    walks: dict[float | None, tuple[dict[str, Any], list[dict[str, Any]]]]
    scales: bones_balance.Scales
    # How many frames the hips' distance was measured over, for each walk that was found.
    measured: list[int]

    @classmethod
    def setUpClass(cls) -> None:
        cls.scales = ready(WIDER)
        with made_up(), small(), mock.patch.object(bones_hip_walk, "held_apart", wraps=bones_hip_walk.held_apart) as held:
            cls.walks = {track: bones_hip_walk.tracked((WIDER, DROP, STEP, track)) for track in (None, 0.2, 0.1)}
        cls.measured = [len(call.args[1]) for call in held.call_args_list]

    def pieces(self, frame: dict[str, Any]) -> dict[str, np.ndarray]:
        return bones_step.placed(self.scales, frame["values"], frame["feet"])

    def test_with_no_track_set_the_feet_are_where_the_model_rests_them(self) -> None:
        told, frames = self.walks[None]
        self.assertAlmostEqual(told["track_m"], 0.32, places=12)
        self.assertEqual((told["set_in_m"], told["asked"], told["found"], told["gave_out"]), (0.0, 25, 25, None))
        self.assertEqual(len(frames), 25)
        for frame in frames:
            self.assertEqual([frame["feet"][foot][2] for foot in (RIGHT, LEFT)], [0.0, 0.0])
            world = self.pieces(frame)
            self.assertAlmostEqual(float(world[RIGHT][2, 3] - world[LEFT][2, 3]), 0.32, places=6)

    def test_a_track_sets_each_piece_of_ground_in_by_half_of_what_it_narrows_by(self) -> None:
        told, frames = self.walks[0.2]
        self.assertEqual((told["track_m"], told["asked"], told["found"], told["gave_out"]), (0.2, 25, 25, None))
        self.assertAlmostEqual(told["set_in_m"], 0.06, places=12)
        for frame, rests in zip(frames, self.walks[None][1], strict=True):
            self.assertAlmostEqual(frame["feet"][RIGHT][2], -0.06, places=7)
            self.assertAlmostEqual(frame["feet"][LEFT][2], 0.06, places=7)
            # Forward and up, each piece of ground is where the walk with no track set has it.
            for foot in (RIGHT, LEFT):
                np.testing.assert_allclose(frame["feet"][foot][:2], rests["feet"][foot][:2], atol=1e-9)
            self.assertEqual(frame["down"], rests["down"])
            world = self.pieces(frame)
            self.assertAlmostEqual(float(world[RIGHT][2, 3] - world[LEFT][2, 3]), 0.2, places=6)

    def test_the_weight_stays_over_the_feet_and_the_hips_stay_as_far_apart(self) -> None:
        for track in (None, 0.2):
            told, frames = self.walks[track]
            with self.subTest(track=track):
                self.assertIsNone(bones_hip_walk.unsound("a walk", told, told["reader"]))
                self.assertLessEqual(told["off_target_m"], bones_step.ON)
                self.assertGreaterEqual(told["least_inside_m"], -bones_step.ON)
                np.testing.assert_allclose(told["hips_held_m"], (WIDE, WIDE), atol=1e-6)
                gaps = [float(np.linalg.norm(world["thigh"][:3, 3] - world["thigh_L"][:3, 3])) for world in map(self.pieces, frames)]
                np.testing.assert_allclose((min(gaps), max(gaps)), told["hips_held_m"], atol=1e-12)
                sides = [frame["by"][2] for frame in frames]
                np.testing.assert_allclose(told["pelvis_right_m"], (min(sides), max(sides)), atol=1e-12)
                self.assertAlmostEqual(told["carried_m"], max(sides) - min(sides), places=12)

    def test_feet_set_nearer_one_line_carry_the_pelvis_less_far_from_side_to_side(self) -> None:
        rests, narrow = self.walks[None][0], self.walks[0.2][0]
        # The weight goes from over one foot's line to over the other's, so the pelvis goes about as far as the feet are apart.
        self.assertAlmostEqual(rests["carried_m"], 0.32, delta=0.03)
        self.assertAlmostEqual(narrow["carried_m"], 0.2, delta=0.03)
        self.assertAlmostEqual(rests["carried_m"] - narrow["carried_m"], 0.12, delta=0.02)

    def test_a_walk_is_told_as_the_walking_study_tells_one(self) -> None:
        told, frames = self.walks[0.2]
        film = bones_step.filmed(frames)
        self.assertEqual({key: told[key] for key in film}, film)
        # A walk's telling says how much a coordinate changes from one frame to the next, as a standing film's does.
        steady = bones_stand.steadiness(frames)
        self.assertEqual(set(steady), {"most_between_frames_deg", "coordinate"})
        self.assertEqual({key: film[key] for key in steady}, steady)
        self.assertEqual(told["joints"], bones_step.used(WIDER, frames))
        self.assertEqual(told["feet_down"], bones_step.trodden(self.scales, frames))
        self.assertEqual(told["reader"], bones_step.read_back(self.scales, frames))
        self.assertEqual(set(told), {"track_m", "set_in_m", "asked", "found", "gave_out", "carried_m", "hips_held_m", "joints", "feet_down", "reader", *film})
        self.assertEqual({frame["says"] for frame in frames} - {"standing"}, {move.says for move in bones_step.walk(self.scales, STEP)[1]})

    def test_a_track_no_pose_reaches_gives_out_and_says_at_which_move(self) -> None:
        told, frames = self.walks[0.1]
        self.assertEqual(set(told), {"track_m", "set_in_m", "asked", "found", "gave_out"})
        self.assertEqual((told["track_m"], told["asked"]), (0.1, 25))
        self.assertAlmostEqual(told["set_in_m"], 0.11, places=12)
        self.assertLess(told["found"], 25)
        self.assertEqual(len(frames), told["found"])
        self.assertIn(told["gave_out"], [move.says for move in bones_step.walk(self.scales, STEP)[1]])

    def test_the_hips_distance_is_the_least_and_the_most_over_every_frame_of_a_walk(self) -> None:
        _, one, two = hips.hang(WIDER, *bones_hip_walk.HIPS)

        def world(right: float, left: float) -> dict[str, np.ndarray]:
            out = {one: np.eye(4), two: np.eye(4)}
            out[one][2, 3], out[two][0, 3] = right, left
            return out

        # Three poses with the two joints 0.4, 0.3 and 0.5 apart.
        worlds = [world(0.0, 0.4), world(0.0, 0.3), world(0.3, 0.4)]
        with mock.patch.object(bones_step, "placed", side_effect=worlds) as placed:
            least, most = bones_hip_walk.held_apart(self.scales, [{"values": {}, "feet": {}}] * 3)
        self.assertEqual(placed.call_count, 3)
        self.assertAlmostEqual(least, 0.3, places=12)
        self.assertAlmostEqual(most, 0.5, places=12)
        # And a walk that is found has it measured over all of its frames.
        self.assertEqual(self.measured, [len(frames) for told, frames in self.walks.values() if told["gave_out"] is None])
        self.assertEqual(self.measured, [25, 25])

    def test_a_walk_lost_before_its_first_move_gave_out_standing(self) -> None:
        with made_up(), small(), mock.patch.object(bones_step, "walked", return_value=([], -1)) as asked:
            told, frames = bones_hip_walk.tracked((WIDER, DROP, STEP, 0.2))
        self.assertEqual((told["found"], told["gave_out"], frames), (0, "standing", []))
        # The walk is asked for at the height handed over, every frame of it set in.
        self.assertEqual(asked.call_args[0][2], DROP)
        self.assertEqual(len(asked.call_args[0][1]), 25)
        self.assertTrue(all(abs(moment.feet[RIGHT][2] + 0.06) < 1e-12 and abs(moment.feet[LEFT][2] - 0.06) < 1e-12 for _, moment in asked.call_args[0][1]))

    def test_a_track_less_than_nought_is_refused(self) -> None:
        with made_up(), small(), self.assertRaisesRegex(ValueError, "nought or more"):
            bones_hip_walk.tracked((WIDER, DROP, STEP, -0.01))


class SmallPartsTest(unittest.TestCase):
    def test_what_changes_from_run_to_run_is_left_out_at_any_depth(self) -> None:
        table = {"film": {"frames": 3, "off_line_m": 1e-8, "off_target_m": 2e-8}, "walks": [{"reader": {"poses": 3, "worst_pelvis_m": 1e-9, "worst_planted_m": 2e-9}}, 4.0], "kept": "as it is"}
        self.assertEqual(bones_hip_walk.quiet(table), {"film": {"frames": 3}, "walks": [{"reader": {"poses": 3}}, 4.0], "kept": "as it is"})
        self.assertEqual(set(bones_hip_walk.NOISE), {"worst_pelvis_m", "worst_planted_m", "off_line_m", "off_target_m"})

    def test_several_jobs_are_done_at_once_only_if_allowed_and_come_back_in_order(self) -> None:
        asked = [3, -1, -7]
        with mock.patch.object(bones_hip_walk, "ProcessPoolExecutor", side_effect=AssertionError("no pool is wanted")):
            self.assertEqual(bones_hip_walk.each(abs, asked, 1), [3, 1, 7])
            self.assertEqual(bones_hip_walk.each(abs, asked, 0), [3, 1, 7])
            self.assertEqual(bones_hip_walk.each(abs, [-5], 4), [5])
            self.assertEqual(bones_hip_walk.each(abs, [], 4), [])
        with mock.patch.object(bones_hip_walk, "ProcessPoolExecutor") as pool:
            pool.return_value.__enter__.return_value.map.side_effect = lambda job, things: map(job, things)
            self.assertEqual(bones_hip_walk.each(abs, asked, 2), [3, 1, 7])
            self.assertEqual(pool.call_args.kwargs, {"max_workers": 2})
            self.assertEqual(bones_hip_walk.each(abs, asked, 8), [3, 1, 7])
            self.assertEqual(pool.call_args.kwargs, {"max_workers": 3})

    def test_a_walk_that_is_off_is_said_to_be(self) -> None:
        film = {"off_target_m": 0.0, "off_line_m": 0.0, "least_inside_m": 0.0, "least_along_m": 0.1}
        reader = {"worst_pelvis_m": 0.0, "worst_planted_m": 0.0}
        self.assertIsNone(bones_hip_walk.unsound("one", film, reader))
        edge = {"off_target_m": bones_step.ON, "off_line_m": bones_step.ON, "least_inside_m": -bones_step.ON, "least_along_m": 0.0}
        self.assertIsNone(bones_hip_walk.unsound("one", edge, {"worst_pelvis_m": stand.HELD, "worst_planted_m": stand.HELD}))
        for key, value in (("off_target_m", 1e-3), ("off_line_m", 1e-3), ("least_inside_m", -1e-3), ("least_along_m", -1e-3)):
            self.assertRegex(str(bones_hip_walk.unsound("one", {**film, key: value}, reader)), "^one: a frame of the walk does not keep the weight over the feet")
        for key in reader:
            self.assertRegex(str(bones_hip_walk.unsound("one", film, {**reader, key: 1e-3})), "^one: read the file's own way, a pose is not where it was asked for")

    def test_the_tool_reads_the_tables_of_the_four_studies_before_it(self) -> None:
        args = bones_hip_walk.arguments(["--leg", "legs.zip"])
        root = Path(bones_hip_walk.__file__).resolve().parents[1]
        self.assertEqual(
            (args.found, args.stood, args.walked, args.joined, args.out, args.film),
            tuple(root / part for part in ("docs/bones/v1/bones.json", "docs/bones/v3/stand.json", "docs/bones/v5/step.json", "docs/bones/v10/join.json", "docs/bones/v11/walk.json", "build/bones/v11/film.npz")),
        )
        self.assertEqual((args.leg, args.jobs, args.verify), (Path("legs.zip"), 4, False))
        self.assertTrue(bones_hip_walk.arguments(["--leg", "legs.zip", "--verify", "--jobs", "1"]).verify)


# Three footprints on two lines 0.2 m apart, each 1.5 m forward of the one before, told in centimetres as a paper's table tells them.
PRINTS: dict[str, Any] = {"work": "a made-up trackway", "pace_cm": [math.hypot(150.0, 20.0), math.hypot(150.0, 20.0)], "stride_cm": 300.0, "hip_height_m": 2.0, "hip_height_straight_m": 2.5}


class PacedTest(unittest.TestCase):

    def test_the_lines_of_a_trackways_feet_are_told_beside_the_models(self) -> None:
        told = bones_hip_walk.paced(PRINTS, 3.0, {"file": 0.15, "wide": 0.33})
        self.assertEqual(list(told), ["read", "angulation_deg", "lines_apart_m", "lines_apart_if_stride_rounded_m", "of_hip_height", "of_hip_height_straight", "here"])
        self.assertEqual(told["read"], PRINTS)
        self.assertAlmostEqual(told["lines_apart_m"], 0.2, places=9)
        self.assertAlmostEqual(told["angulation_deg"], 2 * math.degrees(math.atan2(150.0, 20.0)), places=7)
        self.assertAlmostEqual(told["of_hip_height"], 0.1, places=9)
        self.assertAlmostEqual(told["of_hip_height_straight"], 0.08, places=9)
        self.assertEqual(told["here"]["hip_height_m"], 3.0)
        self.assertEqual(told["here"]["feet_m"], {"file": 0.15, "wide": 0.33})
        self.assertAlmostEqual(told["here"]["of_hip_height"]["file"], 0.05, places=12)
        self.assertAlmostEqual(told["here"]["of_hip_height"]["wide"], 0.11, places=12)

    def test_a_stride_given_to_the_centimetre_leaves_the_lines_that_far_unsure(self) -> None:
        told = bones_hip_walk.paced(PRINTS, 3.0, {})
        nearer, further = told["lines_apart_if_stride_rounded_m"]
        # A longer stride between the same two paces sets the middle footprint nearer the line.
        self.assertLess(nearer, told["lines_apart_m"])
        self.assertGreater(further, told["lines_apart_m"])
        pace = PRINTS["pace_cm"][0]
        self.assertAlmostEqual(nearer, trackway.beside(pace, pace, 300.5) / 100, places=12)
        self.assertAlmostEqual(further, trackway.beside(pace, pace, 299.5) / 100, places=12)
        self.assertEqual(bones_hip_walk.ROUNDED_CM, 1.0)

    def test_the_trackway_read_is_the_papers_first_trackway(self) -> None:
        read = bones_hip_walk.TRACKWAY
        self.assertEqual((read["doi"], read["trackway"], read["pace_cm"], read["stride_cm"]), ("10.1371/journal.pone.0103613", "A", [174.0, 173.0], 346.0))
        # The paper gives the trackmaker two hip heights, and the lower one is with the knee and the ankle bent.
        self.assertEqual((read["hip_height_m"], read["hip_height_straight_m"], read["footprint_wide_cm"], read["pace_angulation_printed_deg"]), (2.3, 2.87, 51.9, 117.0))
        told = bones_hip_walk.paced(read, 3.0, {})
        self.assertAlmostEqual(told["of_hip_height"] / told["of_hip_height_straight"], 2.87 / 2.3, places=9)
        # The table's own two paces and stride give an angle some 54 degrees wider than the one printed beside them.
        self.assertAlmostEqual(told["angulation_deg"], 171.3, delta=0.05)
        self.assertGreater(told["angulation_deg"] - read["pace_angulation_printed_deg"], 54.0)
        self.assertAlmostEqual(told["lines_apart_m"], 0.1316, delta=5e-5)
        np.testing.assert_allclose(told["lines_apart_if_stride_rounded_m"], (0.0931, 0.1611), atol=5e-5)
        # A footprint as wide as the paper's mean, set on such a line, reaches across the middle of the trackway.
        self.assertGreater(read["footprint_wide_cm"] / 2, 100 * told["lines_apart_m"] / 2)


class RodeTest(unittest.TestCase):
    def test_the_scan_is_put_on_the_pelvis_by_the_turn_and_the_place_midway_between_the_hips(self) -> None:
        told = bones_hip_walk.rode(JOIN, MODEL, WIDER, RIGHT)
        turn = hips.turning(np.array(TURN))
        theirs = (np.array(CARRIED["right"]) + np.array(CARRIED["left"])) / 2
        self.assertEqual(told["turn"], TURN)
        np.testing.assert_allclose(told["scan_point"], theirs, atol=1e-15)
        np.testing.assert_allclose(told["pelvis_point"], (0.0, 0.0, -0.05), atol=1e-15)
        onto = np.array(told["scan_to_pelvis"])
        np.testing.assert_allclose(onto @ [*theirs, 1.0], (0.0, 0.0, -0.05, 1.0), atol=1e-12)
        # A step along one of the model's directions is, in the scan's frame, that step turned. At rest the hips' frame is not turned from the ground's.
        np.testing.assert_allclose(REST["hips"][:3, :3], np.eye(3), atol=1e-12)
        for step in np.eye(3):
            np.testing.assert_allclose((onto @ [*(theirs + turn @ step), 1.0])[:3], np.array([0.0, 0.0, -0.05]) + step, atol=1e-12)

    def test_each_hip_joint_of_the_wide_model_is_told_how_far_it_lies_from_where_its_ilium_carried_it(self) -> None:
        told = bones_hip_walk.rode(JOIN, MODEL, WIDER, RIGHT)
        turn = hips.turning(np.array(TURN))
        theirs = (np.array(CARRIED["right"]) + np.array(CARRIED["left"])) / 2
        for side, across in (("right", 0.13), ("left", -0.23)):
            # Each wide hip joint is 0.18 m from the place midway, which is at -0.05 in the hips' frame.
            in_scan = theirs + turn @ np.array([0.0, 0.0, across + 0.05])
            self.assertAlmostEqual(told["joint_from_carried_cm"][side], 100 * float(np.linalg.norm(in_scan - np.array(CARRIED[side]))), places=9)
        between = turn.T @ (np.array(CARRIED["right"]) - np.array(CARRIED["left"]))
        apart = told["carried_apart_m"]
        np.testing.assert_allclose((apart["along"], apart["up"], apart["across"]), np.abs(between), atol=1e-12)
        self.assertAlmostEqual(apart["whole"], float(np.linalg.norm(np.array(CARRIED["right"]) - np.array(CARRIED["left"]))), places=12)
        self.assertEqual(set(told), {"turn", "scan_point", "pelvis_point", "scan_to_pelvis", "carried_apart_m", "joint_from_carried_cm"})

    def test_a_joining_table_of_another_model_is_refused(self) -> None:
        for side in ("right", "left"):
            moved = copy.deepcopy(JOIN)
            moved[side]["centre"]["model"][1] += 0.002
            with self.subTest(side=side), self.assertRaisesRegex(SystemExit, f"does not have the {side} hip joint where this model rests it"):
                bones_hip_walk.rode(moved, MODEL, WIDER, RIGHT)
        # Within what four written figures leave, it is the same model.
        near = copy.deepcopy(JOIN)
        near["right"]["centre"]["model"][1] += 0.0005
        self.assertEqual(bones_hip_walk.rode(near, MODEL, WIDER, RIGHT), bones_hip_walk.rode(JOIN, MODEL, WIDER, RIGHT))


class StudyTest(unittest.TestCase):
    """The whole study, on the made-up pair."""

    found: dict[str, Any]
    film: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.found, cls.film = studied()

    def test_the_table_holds_what_it_says_it_holds(self) -> None:
        self.assertEqual(set(self.found), set(bones_hip_walk.ABOUT) - {"units", "walking"} | {"solver", "height"})
        self.assertEqual((self.found["solver"], self.found["height"]), (walked()["solver"], walked()["height"]))

    def test_the_hips_are_told_as_the_file_has_them_and_as_the_other_hip_puts_them(self) -> None:
        told = self.found["hips"]
        self.assertEqual((told["joints"], told["hang_from"], told["scanned_m"], told["mass_kg"]), (["hip", "hip_L"], "hips", WIDE, 60.0))
        self.assertAlmostEqual(told["file_m"], 0.2, places=12)
        self.assertAlmostEqual(told["each_out_m"], 0.08, places=12)
        self.assertAlmostEqual(told["midway"], -0.05, places=12)
        self.assertEqual(told["mass_centre"]["file"], 0.0)
        self.assertAlmostEqual(told["mass_centre"]["midline"], -0.05, places=12)

    def test_each_case_is_the_walking_study_whole_on_its_own_model(self) -> None:
        cases = self.found["cases"]
        self.assertEqual(list(cases), ["file", "wide", "file_midline", "wide_midline"])
        for name, case in cases.items():
            with self.subTest(case=name):
                self.assertEqual(list(case), ["hips_m", "mass_centre", "carried_m", *bones_hip_walk.KEPT])
                self.assertAlmostEqual(case["hips_m"], WIDE if name.startswith("wide") else 0.2, places=12)
                self.assertEqual(case["mass_centre"], "midline" if name.endswith("midline") else "file")
                self.assertAlmostEqual(case["carried_m"], case["film"]["pelvis_right_m"][1] - case["film"]["pelvis_right_m"][0], places=12)
                # Each foot is as far inside its hip as the pair sets it: 0.02 m.
                self.assertAlmostEqual(abs(case["feet"]["lines_z"][LEFT] - case["feet"]["lines_z"][RIGHT]), case["hips_m"] - 0.04, places=9)
                self.assertEqual(case["film"]["frames"], 25)
        self.assertEqual(bones_hip_walk.KEPT, ("weight", "feet", "shift", "longest", "walk", "film", "joints", "feet_down", "reader"))

    def test_the_model_untouched_is_walked_as_the_walking_study_walked_it(self) -> None:
        control = self.found["control"]
        self.assertEqual(control, {"case": "file", "keys": list(bones_hip_walk.KEPT), "within": bones_step.AGREES, "differs": None})
        own = {key: self.found["cases"]["file"][key] for key in bones_hip_walk.KEPT}
        self.assertIsNone(differing(own, {key: walked()[key] for key in bones_hip_walk.KEPT}, within=1e-9))

    def test_a_walking_table_that_says_something_else_stops_the_study(self) -> None:
        other = copy.deepcopy(walked())
        other["film"]["pelvis_right_m"][1] += 0.01
        with self.assertRaisesRegex(SystemExit, r"the model untouched is not walked as the walking study walked it: film\.pelvis_right_m"):
            again(table=other)
        # What is not the same from one run to the next is not held against it.
        noisy = copy.deepcopy(walked())
        noisy["film"]["off_target_m"] = 5e-6
        noisy["reader"]["worst_planted_m"] = 5e-6
        self.assertIsNone(again(table=noisy)[0]["control"]["differs"])

    def test_a_joining_table_with_other_hips_stops_the_study_before_anything_is_solved(self) -> None:
        other = copy.deepcopy(JOIN)
        other["both"]["hip_centres_apart"]["model"] = 0.21
        with mock.patch.object(bones_hip_walk, "each", side_effect=AssertionError("nothing is to be solved")), self.assertRaisesRegex(SystemExit, "does not have the hips as far apart as this model's joint file does"):
            bones_hip_walk.study(MODEL, STOOD, walked(), other, RIGHT, tracks=TRACKS)

    def test_wider_hips_carry_the_pelvis_farther_and_a_centred_pelvis_carries_it_evenly(self) -> None:
        cases = self.found["cases"]
        for centre in ("", "_midline"):
            # The feet are 0.16 m further apart, and the pelvis is carried about that much further.
            self.assertAlmostEqual(cases[f"wide{centre}"]["carried_m"] - cases[f"file{centre}"]["carried_m"], WIDE - 0.2, delta=0.02)
        for hip in ("file", "wide"):
            to_left, to_right = cases[f"{hip}_midline"]["film"]["pelvis_right_m"]
            self.assertAlmostEqual(to_left + to_right, 0.0, delta=2e-3)
            # The pair puts its hips' mass centre 0.05 m to the right of the place midway, so untouched its pelvis is carried further to the left.
            off = sum(cases[hip]["film"]["pelvis_right_m"]) / 2
            self.assertLess(off, -0.03)
            self.assertGreater(off, -0.045)
            self.assertAlmostEqual(cases[hip]["carried_m"], cases[f"{hip}_midline"]["carried_m"], delta=2e-3)
        # At rest the weight falls where the walking study's own weighing has it, and with the pelvis centred the hips' share of 0.05 m to the left.
        rest = [cases[name]["weight"]["at_rest"][2] for name in ("file", "file_midline")]
        self.assertAlmostEqual(rest[0], float(balance.weighed(MODEL, SCALES.rest)[1][2]), places=12)
        self.assertAlmostEqual(rest[1] - rest[0], -0.05 * 60.0 / SCALES.total, places=12)

    def test_the_trackway_is_told_beside_the_models_own_feet(self) -> None:
        told = self.found["trackway"]
        lines = {name: self.found["cases"][name]["feet"]["lines_z"] for name in ("file", "wide")}
        feet = {name: abs(one[RIGHT] - one[LEFT]) for name, one in lines.items()}
        self.assertEqual(told, bones_hip_walk.paced(bones_hip_walk.TRACKWAY, STOOD["own_height"]["hip_height_m"], feet))
        self.assertAlmostEqual(told["here"]["feet_m"]["file"], 0.16, places=9)
        self.assertAlmostEqual(told["here"]["feet_m"]["wide"], 0.32, places=9)
        self.assertEqual(told["here"]["hip_height_m"], self.found["height"]["hip_height_m"])

    def test_both_wide_cases_are_walked_over_every_track_in_steps_of_one_length(self) -> None:
        track = self.found["track"]
        self.assertEqual((track["step_m"], list(track["series"])), (self.found["cases"]["wide"]["walk"]["step_m"], ["wide", "wide_midline"]))
        self.assertEqual(track["step_m"], STEP)
        for name, series in track["series"].items():
            with self.subTest(series=name):
                self.assertEqual(list(series), ["first_differs", "walks"])
                self.assertIsNone(series["first_differs"])
                np.testing.assert_allclose([one["track_m"] for one in series["walks"]], [0.32, *TRACKS], atol=1e-12)
                np.testing.assert_allclose([one["set_in_m"] for one in series["walks"]], [0.0, 0.06, 0.11], atol=1e-12)
                first = series["walks"][0]
                self.assertIsNone(first["gave_out"])
                # The first walk is the case's own: its feet where the model rests them.
                own = self.found["cases"][name]["film"]
                self.assertIsNone(differing({key: first[key] for key in own if key != "fps"}, {key: item for key, item in own.items() if key != "fps"}, within=1e-9))
                self.assertAlmostEqual(first["carried_m"], self.found["cases"][name]["carried_m"], places=9)

    def test_the_walks_were_asked_for_in_the_order_they_are_told_in(self) -> None:
        self.assertEqual(len(CANNED["cased"]), 4)
        self.assertEqual(len(CANNED["tracked"]), 2 * (1 + len(TRACKS)))
        told = [one for series in self.found["track"]["series"].values() for one in series["walks"]]
        self.assertEqual([one["track_m"] for one, _ in CANNED["tracked"]], [one["track_m"] for one in told])
        self.assertEqual([one["gave_out"] for one, _ in CANNED["tracked"]], [one["gave_out"] for one in told])

    def test_a_first_walk_that_is_not_its_case_stops_the_study(self) -> None:
        off = copy.deepcopy(CANNED["tracked"])
        off[3][0]["pelvis_right_m"][0] -= 0.01
        with self.assertRaisesRegex(SystemExit, r"the case named wide_midline is not walked as it was the first time: pelvis_right_m"):
            again(tracked=off)
        lost = copy.deepcopy(CANNED["tracked"])
        lost[0] = ({"track_m": 0.32, "set_in_m": 0.0, "asked": 25, "found": 3, "gave_out": "left foot forward, half a step"}, lost[0][1][:3])
        with self.assertRaisesRegex(SystemExit, r"the case named wide is not walked as it was the first time: left foot forward, half a step"):
            again(tracked=lost)
        short = copy.deepcopy(CANNED["tracked"])
        short[0] = (short[0][0], short[0][1][:-1])
        with self.assertRaisesRegex(SystemExit, "the case named wide is not walked as it was the first time"):
            again(tracked=short)

    def test_wide_cases_that_take_steps_of_two_lengths_stop_the_study(self) -> None:
        other = copy.deepcopy(CANNED["cased"])
        other[3][0]["walk"]["step_m"] = 0.5
        with self.assertRaisesRegex(SystemExit, r"do not take one length of step: \[0\.45, 0\.5\]"):
            again(cased=other)

    def test_every_walk_found_is_written_for_the_picture_tool_and_one_that_gave_out_is_not(self) -> None:
        series = self.found["track"]["series"]
        names = ["file", *(f"{name}.{at}" for name, told in series.items() for at, one in enumerate(told["walks"]) if one["gave_out"] is None)]
        gave_out = [f"{name}.{at}" for name, told in series.items() for at, one in enumerate(told["walks"]) if one["gave_out"] is not None]
        self.assertIn("wide.2", gave_out)
        self.assertEqual(names[:3], ["file", "wide.0", "wide.1"])
        self.assertEqual(self.found["film"], {"fps": 2, "walks": names, "segments": 9, "bones": 9})
        self.assertEqual(list(self.film["walks"]), names)
        self.assertEqual(set(self.film), {"segments", "feet", "pelvis", "rest", "scan_to_pelvis", "bones", "bone_segment", "walks", *(f"{name}.{key}" for name in names for key in ("world", "weight", "down", "by"))})
        order = sorted(MODEL.segments)
        self.assertEqual((list(self.film["segments"]), list(self.film["feet"]), list(self.film["pelvis"])), (order, [RIGHT, LEFT], ["hips"]))
        np.testing.assert_allclose(self.film["rest"], [REST[name] for name in order], atol=1e-15)
        np.testing.assert_allclose(self.film["scan_to_pelvis"], self.found["riding"]["scan_to_pelvis"], atol=1e-15)
        self.assertEqual(list(zip(self.film["bone_segment"], self.film["bones"], strict=True)), [(name, bone) for name in order for bone in MODEL.segments[name].bones])
        self.assertEqual(self.found["riding"], bones_hip_walk.rode(JOIN, MODEL, WIDER, RIGHT))

    def test_the_poses_written_are_the_walks_told(self) -> None:
        order = list(self.film["segments"])
        thighs = [order.index("thigh"), order.index("thigh_L")]
        cases = self.found["cases"]
        for name, told, apart in (("file", cases["file"]["film"], 0.2), ("wide.0", cases["wide"]["film"], WIDE), ("wide.1", self.found["track"]["series"]["wide"]["walks"][1], WIDE)):
            with self.subTest(walk=name):
                world, by, down, weight = (self.film[f"{name}.{key}"] for key in ("world", "by", "down", "weight"))
                self.assertEqual((world.shape, by.shape, down.shape, weight.shape), ((25, 9, 4, 4), (25, 3), (25, 2), (25, 3)))
                np.testing.assert_allclose((by[:, 2].min(), by[:, 2].max()), told["pelvis_right_m"], atol=1e-9)
                np.testing.assert_allclose(np.linalg.norm(world[:, thighs[0], :3, 3] - world[:, thighs[1], :3, 3], axis=1), apart, atol=1e-6)
                self.assertEqual((int(down.all(axis=1).sum()), int((down.sum(axis=1) == 1).sum())), (told["both_down"], told["one_down"]))
                # The pelvis is level and faces forward at every frame, so its matrix is its matrix at rest, shifted.
                hips_at = world[:, order.index("hips")]
                np.testing.assert_allclose(hips_at[:, :3, :3], np.broadcast_to(REST["hips"][:3, :3], (25, 3, 3)), atol=1e-6)
                np.testing.assert_allclose(hips_at[:, 1, 3], REST["hips"][1, 3] - DROP, atol=1e-6)

    def test_a_walks_poses_are_each_segments_matrix_at_each_frame(self) -> None:
        _, frames = CANNED["tracked"][1]
        scales = ready(WIDER)
        order = sorted(WIDER.segments)
        out = bones_hip_walk.posed(scales, frames, order)
        self.assertEqual(set(out), {"world", "weight", "down", "by"})
        for at in (0, 7, len(frames) - 1):
            world = bones_step.placed(scales, frames[at]["values"], frames[at]["feet"])
            np.testing.assert_allclose(out["world"][at], [world[name] for name in order], atol=1e-15)
            np.testing.assert_allclose(out["weight"][at], balance.weighed(WIDER, world)[1], atol=1e-9)
            self.assertEqual(list(out["down"][at]), [foot in frames[at]["down"] for foot in (RIGHT, LEFT)])
            np.testing.assert_allclose(out["by"][at], frames[at]["by"], atol=1e-15)
        self.assertEqual((out["world"].dtype, out["down"].dtype), (np.float64, np.bool_))


class ToolTest(unittest.TestCase):
    # What the study is made to find, in place of the small one.
    made: tuple[dict[str, Any], dict[str, Any]] | None = None

    def run_tool(self, folder: str, *flags: str, shas: tuple[str, str, str] = ("aa", "aa", "aa")) -> str:
        paths = {name: Path(folder) / f"{name}.json" for name in ("found", "stood", "walked", "joined", "out")}
        paths["film"] = Path(folder) / "film.npz"
        paths["found"].write_text(json.dumps({"sources": {"leg": SOURCE}}), encoding="utf-8")
        paths["stood"].write_text(json.dumps({**STOOD, "source": {"sha256": shas[0]}}), encoding="utf-8")
        paths["walked"].write_text(json.dumps({**walked(), "source": {"sha256": shas[1]}}), encoding="utf-8")
        paths["joined"].write_text(json.dumps({**JOIN, "source": {**JOIN["source"], "leg": {"sha256": shas[2]}}}), encoding="utf-8")
        asked = ["--leg", str(Path(folder) / "none.zip"), *(part for name, path in paths.items() for part in (f"--{name}", str(path))), *flags]
        with (
            mock.patch.object(bones_hip_walk, "joints", return_value=MODEL) as read,
            mock.patch.object(bones_hip_walk, "study", return_value=copy.deepcopy(self.made or studied())) as made,
            mock.patch("builtins.print") as said,
        ):
            bones_hip_walk.main(asked)
        # The archive is opened as the inventory names it, and the study is given the three tables and told how many walks to solve at once.
        self.assertEqual(read.call_args[0], (Path(folder) / "none.zip", SOURCE))
        self.assertEqual(made.call_args[0], (MODEL, STOOD, {**walked(), "source": {"sha256": "aa"}}, JOIN, "ground"))
        self.assertEqual(made.call_args[1], {"jobs": 3 if "3" in flags else 4})
        return str(said.call_args[0][0])

    def test_the_tool_writes_a_table_and_the_walks_poses_and_verifies_them(self) -> None:
        # One figure is made longer than the table keeps, to see how many places are written.
        found, poses = copy.deepcopy(studied())
        found["hips"]["each_out_m"] = 0.0812345678
        self.made = (found, poses)
        with tempfile.TemporaryDirectory() as folder:
            said = self.run_tool(folder, "--jobs", "3")
            self.assertRegex(
                said,
                r"^bones hip walk: hips 0\.200 m apart as the file has them, 0\.360 m as the scanned hip puts them · the pelvis carried 0\.169 m from side to side and then 0\.339 m"
                r" · \d of 6 walks found over the tracks set, the narrowest 0\.20 m with the pelvis carried 0\.2\d\d m$",
            )
            table = json.loads((Path(folder) / "out.json").read_text(encoding="utf-8"))
            self.assertEqual(list(table)[:3], ["about", "version", "source"])
            self.assertEqual(table["about"], bones_hip_walk.ABOUT)
            self.assertEqual((table["version"], table["source"]["leg"], table["source"]["tail"]), ("bones-v11", SOURCE, {"what": "a made-up hip"}))
            self.assertEqual(table["source"]["tables"], {"stood": "made-up-v3", "walked": "made-up-v5", "joined": "made-up-v10"})
            self.assertEqual(set(table) - {"about", "version", "source"}, set(studied()[0]))
            # Figures are written to seven places.
            self.assertEqual(table["hips"]["each_out_m"], 0.08123457)
            with np.load(Path(folder) / "film.npz", allow_pickle=False) as film:
                self.assertEqual(set(film.files), set(studied()[1]))
                self.assertEqual(list(film["walks"]), table["film"]["walks"])
                np.testing.assert_array_equal(film["file.world"], studied()[1]["file.world"])
            before = (Path(folder) / "out.json").read_bytes()
            self.assertTrue(self.run_tool(folder, "--verify").endswith(" · agrees with out.json"))
            self.assertEqual((Path(folder) / "out.json").read_bytes(), before)
            # What is not the same from one run to the next may differ, and a saved table that says something else is not agreed with.
            table["cases"]["wide"]["film"]["off_target_m"] = 5e-6
            table["track"]["series"]["wide"]["walks"][0]["reader"]["worst_pelvis_m"] = 5e-6
            (Path(folder) / "out.json").write_text(json.dumps(table), encoding="utf-8")
            self.assertTrue(self.run_tool(folder, "--verify").endswith(" · agrees with out.json"))
            table["track"]["series"]["wide_midline"]["walks"][1]["carried_m"] += 0.001
            (Path(folder) / "out.json").write_text(json.dumps(table), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, r"the saved table is not what was found: track\.series\.wide_midline\.walks"):
                self.run_tool(folder, "--verify")

    def test_a_walk_that_does_not_keep_its_weight_over_its_feet_is_not_written(self) -> None:
        found, film = studied()
        amiss = []
        for name in found["cases"]:
            wrong = copy.deepcopy(found)
            wrong["cases"][name]["film"]["off_target_m"] = 1e-3
            amiss.append((wrong, f"bones hip walk: {name}: a frame of the walk does not keep the weight"))
        for name in found["track"]["series"]:
            wrong = copy.deepcopy(found)
            wrong["track"]["series"][name]["walks"][1]["reader"]["worst_planted_m"] = 1e-3
            amiss.append((wrong, f"bones hip walk: {name} at a track of 0\\.200 m: read the file's own way, a pose is not where it was asked for"))
        for wrong, says in amiss:
            with self.subTest(says=says), tempfile.TemporaryDirectory() as folder:
                self.made = (wrong, film)
                with self.assertRaisesRegex(SystemExit, says):
                    self.run_tool(folder)
                self.assertFalse((Path(folder) / "out.json").exists())
                self.assertFalse((Path(folder) / "film.npz").exists())
        self.made = None

    def test_a_table_from_another_archive_is_refused(self) -> None:
        for other in (("bb", "aa", "aa"), ("aa", "bb", "aa"), ("aa", "aa", "bb")):
            with self.subTest(other=other), tempfile.TemporaryDirectory() as folder, mock.patch.object(bones_hip_walk, "joints", side_effect=AssertionError("no archive is to be opened")):
                with self.assertRaisesRegex(SystemExit, "was not written from the archive the inventory read"):
                    self.run_tool(folder, shas=other)
                self.assertFalse((Path(folder) / "out.json").exists())


if __name__ == "__main__":
    unittest.main()
