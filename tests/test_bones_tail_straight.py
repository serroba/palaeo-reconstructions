"""The tool that sets the scanned tail's joints straight by a rule, run on made-up tails.

One tail is laid straight and every joint then put out by a known swing
and a known turn, so the rule must bring it back. Another is laid
straight with one vertebra shorter below than above, so the rule must
bend it down by as much. No scan is read.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_tail_facets as facets_tool
import bones_tail_straight as tool
import test_bones_straight as made
from bones import bend, chain, straight
from test_bones_straight import BACK, GAPS, LONG, OUT, UP

HIGH, WIDE = 0.07, 0.10
FRONT, REAR = np.array([2, 3]), np.array([0, 1])
# How far the second vertebra of the wedged tail closes below: its front end leans by this, its underside the shorter.
WEDGE = 10.0
# The four triangles of a hollow front end, from the end's four corners in to a ninth point inside the bone, and the three of
# them taken for the end: the one on the under side is left out, as a steep part of a hollow end is left out of its patch.
DISH = np.array([[4, 6, 8], [6, 7, 8], [7, 5, 8], [5, 4, 8]], dtype=np.int64)
HOLLOW = np.array([10, 11, 12])
# How far each vertebra's back end leans in the tail whose back ends lean: two close their vertebra below and one above.
BEHIND = (6.0, 9.0, -4.0)
# A table's numbers are written to four figures, so one of some tens of degrees is told to the hundredth.
WRITTEN = 0.01
NAMES = ["hip", "vertebra_1", "vertebra_2", "vertebra_3"]
HOLDS = [["hip"], ["vertebra_1"], ["vertebra_2", "chevron_1"], ["vertebra_3"]]


def laid_boxes(wedge: float = 0.0, behind: tuple[float, ...] = ()) -> dict[str, np.ndarray]:
    """The corners of the bones of a tail laid straight: a hip part, three vertebrae and a chevron under the second."""
    _, ends = made.laid()
    out = {"hip": made.box((0.0, -HIGH, -WIDE), (0.4, HIGH, WIDE)).points}
    for k, (front, back) in enumerate(ends):
        out[f"vertebra_{k + 1}"] = made.box((float(back.centre[0]), -HIGH, -WIDE), (float(front.centre[0]), HIGH, WIDE)).points
    low = float(ends[1][1].centre[0])
    out["chevron_1"] = made.box((low + 0.10, -0.21, -0.02), (low + 0.12, -0.08, 0.02)).points
    if wedge:
        # The two lower corners of the second vertebra's front end are drawn back, about the end's middle.
        lean = HIGH * np.tan(np.radians(wedge))
        out["vertebra_2"][[4, 5], 0] -= lean
        out["vertebra_2"][[6, 7], 0] += lean
    for k, leans in enumerate(behind):
        # The two lower corners of a vertebra's back end are drawn forward, about the end's middle.
        lean = HIGH * np.tan(np.radians(leans))
        out[f"vertebra_{k + 1}"][[0, 1], 0] += lean
        out[f"vertebra_{k + 1}"][[2, 3], 0] -= lean
    return out


def tail(
    put_out: bool = True, wedge: float = 0.0, behind: tuple[float, ...] = (), hollow: bool = False, moved: bool = False
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray]]:
    """A made-up tail as the file the joints study hands over, the table that tells of it, and its bones as they were laid.

    With `moved` the whole tail is turned and carried as one thing, and its
    joints' up with it. With `hollow` the second vertebra's front end runs in
    to a point above its middle and the part of it on the under side is left
    out of the patch, so the two measures of that end differ.
    """
    root, ends = made.laid()
    boxes = laid_boxes(wedge, behind)
    placed = made.put_out(root, ends)[1] if put_out else [straight.Placed(made.TILT, made.PLACE) if moved else straight.STILL] * 4
    faces = made.box((0, 0, 0), (1, 1, 1)).faces
    held: dict[str, np.ndarray] = {}
    for k, link in enumerate(HOLDS):
        for name in link:
            held[f"{name}.points"], held[f"{name}.faces"] = placed[k].put(boxes[name]), faces
        held[f"{link[0]}.back"] = REAR
        if k:
            held[f"{link[0]}.front"] = FRONT
    if hollow:
        inside = boxes["vertebra_2"][4:].mean(axis=0) + np.array([-0.05, 0.4 * HIGH, 0.0])
        boxes["vertebra_2"] = np.vstack([boxes["vertebra_2"], inside])
        held["vertebra_2.points"] = placed[2].put(boxes["vertebra_2"])
        # The two triangles of the flat front end give way to the four of the hollow one, which come last.
        held["vertebra_2.faces"], held["vertebra_2.front"] = np.vstack([faces[:2], faces[4:], DISH]), HOLLOW
    hip = straight.face(held["hip.points"], faces, REAR)
    found = [
        (straight.face(held[f"{name}.points"], held[f"{name}.faces"], held[f"{name}.front"]), straight.face(held[f"{name}.points"], held[f"{name}.faces"], held[f"{name}.back"]))
        for name in NAMES[1:]
    ]
    joints = chain.joints(hip, found, made.TILT @ UP if moved else UP)
    held |= {"centres": np.array([one.centre for one in joints]), "axes": np.array([one.axes for one in joints]), "allow": np.array(10.0), "holds": np.array(json.dumps(HOLDS))}
    table = {
        "source": {"tail": {"doi": "made up"}},
        "hip_end": {"centre": hip.centre.tolist()},
        "vertebrae": [[*front.centre.tolist(), 0.1, *back.centre.tolist(), 0.1, LONG] for front, back in found],
        "joints": [[*one.centre.tolist(), one.gap] for one in joints],
        "model": {"segments": 4, "joints": 3, "coordinates": 9, "allow_deg": 10.0},
    }
    return held, table, boxes


class Files(unittest.TestCase):
    """A folder with a made-up tail's bones and its joints' table, and the tool run on them."""

    put_out, wedge = True, 0.0
    behind: tuple[float, ...] = ()
    hollow, moved = False, False

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.held, self.table, self.boxes = tail(self.put_out, self.wedge, self.behind, self.hollow, self.moved)
        self.shapes, self.joints, self.out, self.build = self.folder / "tail.npz", self.folder / "tail.json", self.folder / "v9", self.folder / "build"
        np.savez_compressed(self.shapes, **self.held)
        self.joints.write_text(json.dumps(self.table), encoding="utf-8")

    def run_tool(self, *more: str) -> str:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            tool.main(["--shapes", str(self.shapes), "--joints", str(self.joints), "--out", str(self.out), "--build", str(self.build), *more])
        return said.getvalue()

    def read(self, name: str) -> dict[str, Any]:
        found: dict[str, Any] = json.loads((self.out / name).read_text(encoding="utf-8"))
        return found


class PutOutTest(Files):
    def setUp(self) -> None:
        super().setUp()
        self.said = self.run_tool()
        self.main, self.half, self.whole = (self.read(name) for name in ("straight.json", "half.json", "whole.json"))

    def test_each_joint_is_measured_as_it_was_put_out(self) -> None:
        for measure in tool.MEASURES:
            for k, (row, (swing, _, turn, _)) in enumerate(zip(self.main["moves"][measure], OUT, strict=True)):
                with self.subTest(measure=measure, joint=k + 1):
                    self.assertAlmostEqual(row[0], abs(swing), places=3)
                    self.assertAlmostEqual(row[1], abs(turn), places=3)
                    self.assertAlmostEqual(row[2], 2 * GAPS[k] * np.sin(np.radians(abs(swing)) / 2), places=6)
        series = self.main["series"]
        self.assertEqual((series["vertebrae"], series["joints"]), (3, 3))
        # The greatest of each, and the joint it is at: the third joint was swung farthest and the first turned farthest.
        self.assertEqual(series["swing"]["area"][1:], [9.0, 3])
        self.assertEqual(series["turn"]["area"][1:], [11.0, 1])
        self.assertAlmostEqual(series["turn"]["area"][0], 8.0, places=3)
        self.assertAlmostEqual(series["turn_summed"]["area"], 25.0, places=3)

    def test_flat_ends_face_the_same_way_by_both_measures_and_a_box_has_its_own_ends_parallel(self) -> None:
        self.assertAlmostEqual(self.main["hip_end"][0], 0.0, places=5)
        for row in self.main["ends"]:
            for value in row:
                self.assertAlmostEqual(value, 0.0, places=5)
        series = self.main["series"]
        self.assertAlmostEqual(series["turn_measures_differ"][1], 0.0, places=5)
        self.assertAlmostEqual(series["close_below_summed"], 0.0, places=5)

    def test_as_it_lies_nothing_is_moved(self) -> None:
        for measure in tool.MEASURES:
            lies = self.main["posed"][measure]["as_it_lies"]
            self.assertEqual((lies["tip_moves"], lies["last_vertebra_turned"], lies["most_turned"]), (0.0, 0.0, [0.0, 1]))
            # A table's numbers are written to four figures.
            np.testing.assert_allclose(lies["tip"], straight.face(self.held["vertebra_3.points"], self.held["vertebra_3.faces"], REAR).centre, atol=1e-4)
            # The tail as it was put out is bent at both joints that have a centrum either side.
            self.assertGreater(lies["bent_down"][1], 1.0)
            self.assertGreater(lies["bent_right"][1], 1.0)

    def test_set_all_of_the_way_the_tail_lies_as_it_was_laid(self) -> None:
        _, ends = made.laid()
        tip = ends[-1][1].centre
        for measure in tool.MEASURES:
            whole = self.main["posed"][measure]["whole"]
            np.testing.assert_allclose(whole["tip"], tip, atol=1e-6)
            was = straight.face(self.held["vertebra_3.points"], self.held["vertebra_3.faces"], REAR).centre
            self.assertAlmostEqual(whole["tip_moves"], float(np.linalg.norm(tip - was)), places=4)
            for bent in (whole["bent_down"], whole["bent_right"]):
                self.assertAlmostEqual(bent[0], 0.0, places=5)
                self.assertAlmostEqual(bent[1], 0.0, places=5)
            # Boxes of one width, their ends parallel, are nearest each other across the narrowest gap.
            self.assertEqual(whole["closest_ends"][1], 3)
            self.assertAlmostEqual(whole["closest_ends"][0], GAPS[2], places=6)
            # A box has no process, so the facets study's rule finds no pair of marks anywhere.
            self.assertEqual(whole["sides_found"], [0, 0, 3])
            self.assertEqual(whole["none_found_at"], [1, 2, 3])
        x = 0.0
        for k, row in enumerate(self.whole["joints"]):
            with self.subTest(joint=k + 1):
                np.testing.assert_allclose(row[:3], [x - GAPS[k] / 2, 0.0, 0.0], atol=1e-6)
                self.assertAlmostEqual(row[3], GAPS[k], places=6)
                self.assertAlmostEqual(row[4], GAPS[k], places=6)
                # Two ends set parallel are written as parallel, and not as the rounding of an arccosine.
                self.assertEqual(row[5], 0.0)
                self.assertAlmostEqual(row[6], 0.0, places=6)
                self.assertEqual(row[7:] if k == 0 else [], [None, None] if k == 0 else [])
            x -= GAPS[k] + LONG
        for row in self.whole["axes"]:
            np.testing.assert_allclose(row[:3], -BACK, atol=1e-6)
            # A joint's up is the up it had as the tail lay, carried with the bone in front. As it lay that was the frame's
            # up made square to a joint that ran askew, which is no mark on a bone: it comes back rolled by under a degree.
            self.assertGreater(float(np.array(row[3:]) @ UP), float(np.cos(np.radians(1.0))))

    def test_ends_that_an_arccosine_cannot_tell_from_parallel_are_written_as_parallel(self) -> None:
        found = straight.jointed

        def roughly(*given: Any) -> list[chain.Joint]:
            # Every joint a few millionths of a degree from where it is, as the last bit of a sum leaves it on some machines.
            return [dataclasses.replace(one, wedge=one.wedge + 5e-6) for one in found(*given)]

        with mock.patch.object(straight, "jointed", roughly):
            self.run_tool("--build", str(self.build))
        self.assertEqual([row[5] for row in self.read("whole.json")["joints"]], [0.0, 0.0, 0.0])
        # A joint that is still out is written as far out as it is.
        for row, was in zip(self.read("half.json")["joints"], self.half["joints"], strict=True):
            self.assertAlmostEqual(row[5], was[5], places=4)
            self.assertGreater(row[5], 1.0)

    def test_the_bones_saved_are_the_bones_as_they_were_laid_and_a_chevron_goes_with_its_vertebra(self) -> None:
        with np.load(self.build / "whole.npz", allow_pickle=False) as data:
            self.assertEqual(json.loads(str(data["holds"])), HOLDS)
            self.assertEqual(float(data["allow"]), 10.0)
            for name, points in self.boxes.items():
                np.testing.assert_allclose(data[f"{name}.points"], points, atol=1e-12)
                np.testing.assert_array_equal(data[f"{name}.faces"], self.held[f"{name}.faces"])
            for name in NAMES:
                np.testing.assert_array_equal(data[f"{name}.back"], REAR)
            self.assertNotIn("hip.front", data.files)
            np.testing.assert_allclose(data["centres"], [row[:3] for row in self.whole["joints"]], atol=1e-4)
        # The hip part is not moved, whatever the share.
        with np.load(self.build / "half.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["hip.points"], self.held["hip.points"])
            self.assertFalse(np.allclose(data["chevron_1.points"], self.held["chevron_1.points"], atol=1e-4))

    def test_half_of_the_way_leaves_each_joint_half_as_far_from_parallel(self) -> None:
        self.assertEqual((self.half["pose"]["share"], self.half["pose"]["by"]), (0.5, "area"))
        self.assertEqual((self.whole["pose"]["share"], self.whole["pose"]["by"]), (1.0, "area"))
        for row, (_, _, turn, _) in zip(self.half["joints"], OUT, strict=True):
            self.assertAlmostEqual(row[5], abs(turn) / 2, places=3)
        for name, share in (("half", "half of the way"), ("whole", "all of the way")):
            says = self.read(f"{name}.json")["pose"]["says"]
            self.assertEqual(says, f"every bone moved {share} to having the two centrum ends at each joint parallel and in line, as docs/bones/v9/straight.json tells of")
        # Each vertebra is told of: how far it is turned from where the tail lies, and how far the middle of its front end has gone.
        self.assertEqual(len(self.whole["placed"]), 3)
        self.assertAlmostEqual(self.whole["placed"][0][0], 11.0, places=3)
        self.assertAlmostEqual(self.whole["placed"][0][1], 2 * GAPS[0] * np.sin(np.radians(7.0) / 2), places=6)
        self.assertAlmostEqual(self.half["placed"][0][0], 5.5, places=3)

    def test_the_tables_say_what_they_were_made_from(self) -> None:
        self.assertEqual(list(self.main), ["about", "version", "source", "rule", "hip_end", "ends", "moves", "posed", "series"])
        self.assertEqual(list(self.whole), ["about", "version", "source", "pose", "joints", "axes", "placed", "series", "model"])
        self.assertEqual(self.main["version"], "bones-v9")
        # A table outside the repository is told of by its name alone.
        self.assertEqual(self.main["source"], {"tail": {"doi": "made up"}, "joints": "tail.json"})
        self.assertEqual(self.half["source"], {"tail": {"doi": "made up"}, "joints": "tail.json", "posed_by": "docs/bones/v9/straight.json"})
        self.assertEqual(self.main["rule"], {"measures": ["area", "edge"], "posed_by": "area", "shares": {"half": 0.5, "whole": 1.0}, "near": 0.5, "least": 0.25})
        self.assertEqual(self.half["model"], self.table["model"])
        self.assertEqual(list(self.main["posed"]), ["area", "edge"])
        self.assertEqual(list(self.main["posed"]["area"]), ["as_it_lies", "half", "whole"])
        self.assertEqual(self.half["series"], self.main["posed"]["area"]["half"])
        self.assertEqual(self.whole["series"], self.main["posed"]["area"]["whole"])

    def test_a_posed_tail_is_one_the_bending_tools_take(self) -> None:
        for name in ("half", "whole"):
            table = self.read(f"{name}.json")
            pairs, shapes = bend.handed(self.build / f"{name}.npz", table, tool.SAME)
            self.assertEqual(len(pairs), 3)
            self.assertEqual([pair.hind for pair in pairs], [tuple(link) for link in HOLDS[1:]])
            for pair, gap in zip(pairs, GAPS, strict=True):
                self.assertAlmostEqual(pair.gap, gap, places=6)
            self.assertEqual(sorted(shapes), sorted(self.boxes))
            again, _ = facets_tool.read(self.build / f"{name}.npz", table)
            self.assertEqual(len(again), 3)

    def test_what_is_said_is_the_tables(self) -> None:
        whole = self.main["posed"]["area"]["whole"]
        self.assertIn("bones tail straight: 3 joints · the ends at a joint are 8.0° from parallel at the median", self.said)
        self.assertIn(f"set all of the way the tip goes {whole['tip_moves']:.2f} m and the last vertebra is turned {whole['last_vertebra_turned']:.0f}°", self.said)
        self.assertIn("wrote straight.json, half.json, whole.json", self.said)

    def test_the_tables_are_written_and_read_back_the_same(self) -> None:
        written = {name: (self.out / name).read_bytes() for name in ("straight.json", "half.json", "whole.json")}
        self.assertIn("agrees with straight.json, half.json, whole.json", self.run_tool("--verify"))
        self.assertEqual({name: (self.out / name).read_bytes() for name in written}, written)
        for one in written.values():
            self.assertTrue(one.endswith(b"\n"))

    def test_a_saved_table_that_differs_fails_the_check(self) -> None:
        for name, spoil in (
            ("straight.json", lambda table: table["moves"]["edge"][1].__setitem__(1, 5.5)),
            ("half.json", lambda table: table["joints"][2].__setitem__(3, 0.031)),
            ("whole.json", lambda table: table["pose"].__setitem__("share", 0.9)),
        ):
            with self.subTest(table=name):
                kept = (self.out / name).read_bytes()
                table = self.read(name)
                spoil(table)
                (self.out / name).write_text(json.dumps(table), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, f"{name} differs from the saved table at"):
                    self.run_tool("--verify")
                (self.out / name).write_bytes(kept)
        self.run_tool("--verify")

    def test_nothing_is_built_unless_asked(self) -> None:
        other = self.folder / "other"
        with contextlib.redirect_stdout(io.StringIO()):
            tool.main(["--shapes", str(self.shapes), "--joints", str(self.joints), "--out", str(other)])
        self.assertEqual(sorted(path.name for path in other.iterdir()), ["half.json", "straight.json", "whole.json"])
        self.assertEqual((other / "whole.json").read_bytes(), (self.out / "whole.json").read_bytes())


class RefusedTest(Files):
    def test_bones_whose_joints_are_not_the_tables_are_refused(self) -> None:
        self.table["joints"][1][0] += 0.01
        self.joints.write_text(json.dumps(self.table), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "bones tail straight: the joints in tail.npz are not the ones the table holds"):
            self.run_tool()
        self.assertFalse(self.out.exists())

    def test_ends_that_are_not_the_tables_are_refused(self) -> None:
        for spoil in (lambda table: table["hip_end"]["centre"].__setitem__(1, 0.01), lambda table: table["vertebrae"][2].__setitem__(4, table["vertebrae"][2][4] + 0.01)):
            _, table, _ = tail()
            spoil(table)
            self.joints.write_text(json.dumps(table), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "the ends found again are not the ones the joints table holds"):
                self.run_tool()
        self.assertFalse(self.out.exists())


class WedgedTest(Files):
    put_out, wedge = False, WEDGE

    def setUp(self) -> None:
        super().setUp()
        self.run_tool()
        self.main, self.whole = self.read("straight.json"), self.read("whole.json")

    def test_a_vertebra_shorter_below_has_ends_that_close_below(self) -> None:
        rows = self.main["ends"]
        self.assertAlmostEqual(rows[1][2], WEDGE, places=3)
        self.assertAlmostEqual(rows[1][3], WEDGE, places=3)
        self.assertAlmostEqual(rows[1][4], WEDGE, places=3)
        self.assertAlmostEqual(rows[1][5], 0.0, places=5)
        for row in (rows[0], rows[2]):
            self.assertAlmostEqual(row[2], 0.0, places=5)
            self.assertAlmostEqual(row[4], 0.0, places=5)
        # It is the front end that was made to lean, and the back end is square to the line between the two.
        self.assertAlmostEqual(rows[1][6], WEDGE, places=3)
        self.assertAlmostEqual(rows[1][7], 0.0, places=5)
        self.assertEqual([len(row) for row in rows], [8, 8, 8])
        series = self.main["series"]
        self.assertEqual((series["close_below"], series["close_above"]), (1, 0))
        self.assertAlmostEqual(series["close_below_summed"], WEDGE, places=3)
        self.assertAlmostEqual(series["front_ends_lean"][0], WEDGE, places=3)
        self.assertEqual(series["front_ends_lean"][1], 1)
        self.assertAlmostEqual(series["back_ends_lean"][0], 0.0, places=5)
        self.assertEqual(series["own_ends_from_parallel"]["area"][2], 2)

    def test_laid_in_a_line_its_joint_is_open_below_and_the_tail_is_not_bent(self) -> None:
        lies = self.main["posed"]["area"]["as_it_lies"]
        self.assertAlmostEqual(lies["bent_down"][0], 0.0, places=5)
        self.assertAlmostEqual(self.main["moves"]["area"][1][1], WEDGE, places=3)
        self.assertAlmostEqual(self.main["moves"]["area"][0][1], 0.0, places=5)

    def test_set_parallel_the_tail_bends_down_by_as_much_as_the_vertebra_closes_below(self) -> None:
        whole = self.main["posed"]["area"]["whole"]
        self.assertAlmostEqual(whole["bent_down"][0], WEDGE, places=3)
        self.assertAlmostEqual(whole["bent_down"][1], WEDGE, places=3)
        self.assertAlmostEqual(whole["bent_down"][0], self.main["series"]["close_below_summed"], places=3)
        self.assertAlmostEqual(whole["bent_right"][1], 0.0, places=5)
        # The tip drops, and the vertebra behind goes with the one that was turned.
        self.assertLess(whole["tip"][1], -0.01)
        self.assertAlmostEqual(whole["last_vertebra_turned"], WEDGE, places=3)
        self.assertEqual(whole["most_turned"][1], 2)
        self.assertAlmostEqual(self.whole["joints"][1][7], WEDGE, places=3)
        self.assertAlmostEqual(self.whole["joints"][2][7], 0.0, places=5)
        half = self.main["posed"]["area"]["half"]
        self.assertAlmostEqual(half["bent_down"][0], WEDGE / 2, places=3)

    def test_a_vertebra_shorter_above_or_on_one_side_is_told_apart(self) -> None:
        front = chain.Face(np.zeros(3), chain.unit(np.array([1.0, 0.0, 0.0])))
        axes = np.eye(3)
        for lean, wanted in (((0.0, 0.2, 0.0), (-1, 0)), ((0.0, -0.2, 0.0), (1, 0)), ((0.0, 0.0, 0.2), (0, 1)), ((0.0, 0.0, -0.2), (0, -1))):
            with self.subTest(lean=lean):
                # The back end faces up, down, right or left of straight back. An end that faces up of it has its upper
                # edge the farther forward, so the centrum is the shorter above and its ends close above.
                back = chain.Face(np.array([-0.3, 0.0, 0.0]), chain.unit(BACK + np.array(lean)))
                below, right = tool.closes(front, back, axes)
                self.assertEqual((int(np.sign(round(below, 9))), int(np.sign(round(right, 9)))), wanted)
                self.assertAlmostEqual(max(abs(below), abs(right)), float(np.degrees(np.arctan(0.2))))

    def test_a_closing_is_shared_between_the_end_that_leans_and_the_end_that_does_not(self) -> None:
        axes = np.eye(3)
        square_front = chain.Face(np.zeros(3), chain.unit(np.array([1.0, 0.0, 0.0])))
        square_back = chain.Face(np.array([-0.3, 0.0, 0.0]), chain.unit(BACK))
        tilt = float(np.degrees(np.arctan(0.2)))
        # A front end that faces down of straight forward has its lower edge the farther back, and a back end that faces down of straight back its lower edge the farther forward.
        leaning_front = chain.Face(np.zeros(3), chain.unit(np.array([1.0, -0.2, 0.0])))
        leaning_back = chain.Face(np.array([-0.3, 0.0, 0.0]), chain.unit(BACK + np.array([0.0, -0.2, 0.0])))
        for front, back, wanted in (
            (square_front, square_back, (0.0, 0.0)),
            (leaning_front, square_back, (tilt, 0.0)),
            (square_front, leaning_back, (0.0, tilt)),
            (leaning_front, leaning_back, (tilt, tilt)),
        ):
            with self.subTest(wanted=wanted):
                mine = tool.leans(front, back, axes)
                np.testing.assert_allclose(mine, wanted, atol=1e-9)
                self.assertAlmostEqual(sum(mine), tool.closes(front, back, axes)[0])
        # With the back end's middle set higher the line between the two rises towards the back, and each end leans from that line: what one gains the other loses.
        raised = chain.Face(np.array([-0.3, 0.03, 0.0]), chain.unit(BACK))
        front_lean, back_lean = tool.leans(square_front, raised, axes)
        self.assertAlmostEqual(front_lean, -back_lean)
        self.assertNotAlmostEqual(front_lean, 0.0, places=2)
        self.assertAlmostEqual(tool.closes(square_front, raised, axes)[0], 0.0)


class MovedTest(Files):
    """The wedged tail turned and carried as one thing: what a vertebra's ends do is told in the tail's own up and across."""

    put_out, wedge, moved = False, WEDGE, True

    def test_a_vertebra_closes_below_by_the_tails_own_up_wherever_the_tail_lies(self) -> None:
        self.run_tool()
        rows = self.read("straight.json")["ends"]
        for k, wanted in enumerate((0.0, WEDGE, 0.0)):
            with self.subTest(vertebra=k + 1):
                self.assertAlmostEqual(rows[k][4], wanted, places=4)
                self.assertAlmostEqual(rows[k][5], 0.0, places=4)
                self.assertAlmostEqual(rows[k][6], wanted, places=4)
                self.assertAlmostEqual(rows[k][7], 0.0, places=4)


class BehindTest(Files):
    """A tail laid straight whose back ends lean, two so that their vertebra closes below and one so that it closes above."""

    put_out, behind = False, BEHIND

    def test_back_ends_that_lean_are_counted_by_the_way_they_lean_and_summed_with_their_signs(self) -> None:
        self.run_tool()
        main = self.read("straight.json")
        for row, wanted in zip(main["ends"], BEHIND, strict=True):
            self.assertAlmostEqual(row[4], wanted, places=4)
            self.assertAlmostEqual(row[6], 0.0, places=4)
            self.assertAlmostEqual(row[7], wanted, places=4)
        series = main["series"]
        self.assertEqual((series["close_below"], series["back_ends_lean"][1]), (2, 2))
        self.assertAlmostEqual(series["close_below_summed"], sum(BEHIND), places=3)
        self.assertAlmostEqual(series["back_ends_lean"][0], sum(BEHIND), places=3)
        self.assertAlmostEqual(series["front_ends_lean"][0], 0.0, places=3)


class HollowTest(Files):
    """A tail laid straight whose second vertebra has a hollow front end with a part left out, so the two measures differ there."""

    put_out, hollow = False, True

    def setUp(self) -> None:
        super().setUp()
        self.run_tool()
        self.main = self.read("straight.json")
        points, faces, patch = (self.held[f"vertebra_2.{kind}"] for kind in ("points", "faces", "front"))
        area = straight.face(points, faces, patch)
        # How far the hollow end faces from straight forward, by each measure.
        self.leans = {"area": straight.between(area.normal, -BACK), "edge": straight.between(straight.edge(points, faces, patch, area.normal).normal, -BACK)}

    def test_the_two_measures_differ_at_the_hollow_end(self) -> None:
        self.assertGreater(abs(self.leans["area"] - self.leans["edge"]), 1.0)

    def test_each_measure_is_told_in_its_own_place(self) -> None:
        moves, series = self.main["moves"], self.main["series"]
        for measure in tool.MEASURES:
            with self.subTest(measure=measure):
                # The second joint is as far from parallel as the hollow end leans by that measure, and the joints either side are parallel.
                for k, wanted in enumerate((0.0, self.leans[measure], 0.0)):
                    self.assertAlmostEqual(moves[measure][k][1], wanted, delta=WRITTEN)
                self.assertAlmostEqual(series["turn"][measure][1], self.leans[measure], delta=WRITTEN)
                self.assertAlmostEqual(series["turn_summed"][measure], self.leans[measure], delta=WRITTEN)
                # Set parallel by that measure, everything behind the second joint is turned by as much.
                self.assertAlmostEqual(self.main["posed"][measure]["whole"]["last_vertebra_turned"], self.leans[measure], delta=WRITTEN)
        # The vertebra's back end is flat, so its own two ends are as far from parallel as its front end leans.
        row = self.main["ends"][1]
        self.assertAlmostEqual(row[2], self.leans["area"], delta=WRITTEN)
        self.assertAlmostEqual(row[3], self.leans["edge"], delta=WRITTEN)
        # The two measures part where an end is turned, and not where a bone is swung: the end's middle is one place by both.
        self.assertAlmostEqual(series["turn_measures_differ"][1], abs(self.leans["area"] - self.leans["edge"]), delta=WRITTEN)
        self.assertEqual(series["turn_measures_differ"][2], 2)


if __name__ == "__main__":
    unittest.main()
