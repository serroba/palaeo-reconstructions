"""How far a bone turns on the one in front before its rims or an overlap stop it.

Everything here is tried on a made-up joint between two flat ends, where
how far each pair of marks lies apart at any angle has a closed form. No
scan is read and no surface is measured: the overlap is given as numbers.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from math import asin, atan, degrees, floor, hypot, radians, sin, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import bend, chain, simm

# The made-up joint: the gap between the two ends, and how far the marks lie from the middle to the side and up.
GAP, WIDE, HIGH = 0.04, 0.10, 0.07
PLAIN = np.eye(3)
NOUGHT = np.zeros(3)
# A joint that is neither at nought nor square to the frame: the same joint, moved and turned as a whole.
TILT = bend.about(np.array([0.3, -0.5, 0.8]), 37.0)
PLACE = np.array([-1.2, 0.4, 0.25])
WAY = {way.name: way for way in bend.WAYS}


def ends(axes: np.ndarray = PLAIN, centre: np.ndarray = NOUGHT) -> tuple[np.ndarray, np.ndarray]:
    """The marks of the end in front and of the end behind: up, down, right, left, as the joint's own axes have them."""
    own = np.array([[0.0, HIGH, 0.0], [0.0, -HIGH, 0.0], [0.0, 0.0, WIDE], [0.0, 0.0, -WIDE]])
    front, hind = own + [GAP / 2, 0.0, 0.0], own - [GAP / 2, 0.0, 0.0]
    return front @ axes.T + centre, hind @ axes.T + centre


def chord(out: float, angle: float) -> float:
    """How far apart two marks `out` from the axis lie once the end behind has turned towards them by an angle in degrees.

    Both marks lie the same distance from the joint's centre, so the line
    between them is a chord of one circle. A negative angle turns away.
    """
    return 2 * hypot(GAP / 2, out) * sin(atan(GAP / 2 / out) - radians(angle) / 2)


def squeezed_at(out: float, strain: float) -> float:
    """The angle at which the marks on the inside have closed by a share of the gap."""
    return degrees(2 * (atan(GAP / 2 / out) - asin((1 - strain) * GAP / (2 * hypot(GAP / 2, out)))))


def cube() -> tuple[np.ndarray, np.ndarray]:
    points = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return points, faces


def swept(overlap: list[float], squeeze: list[float] | None = None, stretch: list[float] | None = None, count: int = 6) -> bend.Swept:
    return bend.Swept(np.array(overlap), np.array(squeeze or [0.0] * (count + 1)), np.array(stretch or [0.0] * (count + 1)))


class TurnTest(unittest.TestCase):
    def test_each_way_moves_the_tip_as_it_says(self) -> None:
        tip, top = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
        moved = {way.name: bend.turned(top if way.turn == "twist" else tip, NOUGHT, PLAIN[:, bend.ABOUT[way.turn]], way.sign * 10.0) for way in bend.WAYS}
        self.assertGreater(moved["right"][2], 0.1)
        self.assertLess(moved["left"][2], -0.1)
        self.assertLess(moved["down"][1], -0.1)
        self.assertGreater(moved["up"][1], 0.1)
        self.assertGreater(moved["roll_right"][2], 0.1)
        self.assertLess(moved["roll_left"][2], -0.1)
        for name, point in moved.items():
            with self.subTest(way=name):
                self.assertAlmostEqual(float(np.linalg.norm(point)), 1.0)

    def test_a_turn_is_the_one_the_armatures_number_of_that_name_makes(self) -> None:
        centre, axes = PLACE, TILT
        model = chain.model("made up", "hip", ["bone"], np.array([centre]), np.array([axes]), [["hip"], ["bone"]], 30.0)
        points = np.array([[-0.3, 0.1, 0.05], [-0.5, -0.2, 0.3], [0.1, 0.4, -0.2]]) + centre
        for way in bend.WAYS:
            for angle in (0.5, 7.0, 30.0):
                with self.subTest(way=way.name, angle=angle):
                    theirs = simm.moved(points - centre, simm.placed(model, {f"joint_1_{way.turn}": way.sign * angle}, "hip")["bone"])
                    np.testing.assert_allclose(bend.turned(points, centre, axes[:, bend.ABOUT[way.turn]], way.sign * angle), theirs, atol=1e-12)

    def test_a_turn_about_an_axis_leaves_the_axis_where_it_was_and_keeps_every_length(self) -> None:
        axis = np.array([0.2, 0.9, -0.4])
        points = np.array([[0.3, 0.1, 0.9], [-0.4, 0.5, 0.2]]) + PLACE
        after = bend.turned(points, PLACE, axis, 33.0)
        np.testing.assert_allclose(bend.turned(PLACE + 2 * axis, PLACE, axis, 33.0), PLACE + 2 * axis, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(after - PLACE, axis=1), np.linalg.norm(points - PLACE, axis=1))
        np.testing.assert_allclose(bend.turned(after, PLACE, axis, -33.0), points, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "an axis is needed"):
            bend.about(np.zeros(3), 5.0)

    def test_the_steps_come_out_even_at_the_cap(self) -> None:
        self.assertEqual(bend.steps(), 90)
        self.assertEqual(bend.steps(0.25, 10.0), 40)
        for step, cap in ((0.4, 45.0), (0.0, 45.0), (-0.5, 45.0)):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "come out even"):
                bend.steps(step, cap)


class SurfaceTest(unittest.TestCase):
    def test_a_cube_has_six_square_faces_and_is_closed(self) -> None:
        points, faces = cube()
        self.assertAlmostEqual(bend.area(points, faces), 6.0)
        self.assertAlmostEqual(bend.area(3 * points, faces), 54.0)
        self.assertTrue(bend.closed(faces))
        self.assertFalse(bend.closed(faces[1:]))


class MarkTest(unittest.TestCase):
    def test_the_marks_are_the_corners_farthest_up_down_right_and_left_by_the_joints_own_axes(self) -> None:
        for axes, centre in ((PLAIN, NOUGHT), (TILT, PLACE)):
            front, _ = ends(axes, centre)
            ring = np.array([[GAP / 2, 0.6 * HIGH * np.cos(a), 0.6 * WIDE * np.sin(a)] for a in np.linspace(0.3, 6.0, 9)]) @ axes.T + centre
            corners = np.concatenate([ring[:5], front[[2, 0]], ring[5:], front[[3, 1]]])
            with self.subTest(tilted=axes is TILT):
                np.testing.assert_allclose(bend.marks(corners, centre, axes), front, atol=1e-12)
        self.assertEqual(bend.MARKS, ("up", "down", "right", "left"))

    def test_an_end_of_three_corners_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "four corners or more"):
            bend.marks(np.eye(3), NOUGHT, PLAIN)

    def test_marks_in_one_place_are_refused(self) -> None:
        front, hind = ends()
        hind[2] = front[2]
        with self.assertRaisesRegex(ValueError, "lie in the same place"):
            bend.apart(front, hind)

    def test_at_rest_every_pair_of_marks_is_the_gap_apart(self) -> None:
        np.testing.assert_allclose(bend.apart(*ends(TILT, PLACE)), [GAP] * 4)

    def test_a_wider_gap_slides_the_bone_behind_away_from_the_hip(self) -> None:
        fore = TILT[:, 0]
        np.testing.assert_allclose(bend.spaced(0.1, GAP, fore), -0.1 * GAP * fore)
        np.testing.assert_allclose(bend.spaced(-0.1, GAP, fore), 0.1 * GAP * fore)
        front, hind = ends(TILT, PLACE)
        np.testing.assert_allclose(bend.apart(front, hind + bend.spaced(0.1, GAP, fore)), [1.1 * GAP] * 4)


class StrainTest(unittest.TestCase):
    def test_in_a_bend_the_inside_closes_and_the_outside_opens_as_a_chord_of_one_circle(self) -> None:
        count = 40
        for axes, centre in ((PLAIN, NOUGHT), (TILT, PLACE)):
            front, hind = ends(axes, centre)
            for name, out in (("right", WIDE), ("left", WIDE), ("down", HIGH), ("up", HIGH)):
                squeeze, stretch = bend.strains(WAY[name], front, hind, centre, axes, count)
                angles = bend.STEP * np.arange(count + 1)
                with self.subTest(way=name, tilted=axes is TILT):
                    np.testing.assert_allclose(squeeze, [1 - chord(out, a) / GAP for a in angles], atol=1e-12)
                    np.testing.assert_allclose(stretch, [chord(out, -a) / GAP - 1 for a in angles], atol=1e-12)
                    self.assertEqual((squeeze[0], stretch[0]), (0.0, 0.0))
                    self.assertTrue(np.all(np.diff(squeeze) > 0) and np.all(np.diff(stretch) > 0))

    def test_the_inside_of_each_bend_is_the_side_the_tip_goes_to(self) -> None:
        for way in bend.WAYS[:4]:
            self.assertEqual(bend.MARKS[way.squeezed if way.squeezed is not None else -1], way.name)
        self.assertEqual({(way.squeezed, way.stretched) for way in bend.WAYS[:4]}, {(2, 3), (3, 2), (1, 0), (0, 1)})
        # With the wrong pair watched, the "squeeze" would be an opening and come out below nought.
        front, hind = ends()
        for way in bend.WAYS[:4]:
            wrong = bend.Way(way.name, way.turn, -way.sign, way.squeezed, way.stretched, way.says)
            squeeze, stretch = bend.strains(wrong, front, hind, NOUGHT, PLAIN, 10)
            with self.subTest(way=way.name):
                self.assertTrue(np.all(squeeze[1:] < 0) and np.all(stretch[1:] < 0))

    def test_in_a_roll_nothing_is_squeezed_and_the_four_distances_open_together(self) -> None:
        count = 60
        for axes, centre in ((PLAIN, NOUGHT), (TILT, PLACE)):
            front, hind = ends(axes, centre)
            for name in ("roll_right", "roll_left"):
                squeeze, stretch = bend.strains(WAY[name], front, hind, centre, axes, count)
                wanted = [(2 * sqrt(GAP**2 + (2 * HIGH * sin(radians(a) / 2)) ** 2) + 2 * sqrt(GAP**2 + (2 * WIDE * sin(radians(a) / 2)) ** 2)) / (4 * GAP) - 1 for a in bend.STEP * np.arange(count + 1)]
                with self.subTest(way=name, tilted=axes is TILT):
                    np.testing.assert_array_equal(squeeze, np.zeros(count + 1))
                    np.testing.assert_allclose(stretch, wanted, atol=1e-12)


class ReachTest(unittest.TestCase):
    def setUp(self) -> None:
        self.count = bend.steps()
        self.front, self.hind = ends(TILT, PLACE)

    def measured(self, name: str, overlap: list[float] | None = None) -> bend.Swept:
        squeeze, stretch = bend.strains(WAY[name], self.front, self.hind, PLACE, TILT, self.count)
        return bend.Swept(np.array(overlap or [0.0]), squeeze, stretch)

    def test_a_bend_stops_at_the_last_half_degree_before_its_inside_rims_have_closed_too_far(self) -> None:
        for name, out in (("right", WIDE), ("left", WIDE), ("down", HIGH), ("up", HIGH)):
            for strain in (*bend.STRAINS, 0.2, 0.9):
                at = squeezed_at(out, strain)
                with self.subTest(way=name, strain=strain):
                    self.assertGreater(min(at % bend.STEP, bend.STEP - at % bend.STEP), 1e-6, "the made-up joint must not stop on a step")
                    self.assertEqual(bend.reach(self.measured(name), None, strain), (bend.STEP * floor(at / bend.STEP), "squeezed"))

    def test_rims_held_looser_let_a_bone_go_at_least_as_far(self) -> None:
        for way in bend.WAYS:
            tight, loose = (bend.reach(self.measured(way.name), None, strain)[0] for strain in bend.STRAINS)
            with self.subTest(way=way.name):
                self.assertLessEqual(tight, loose)
                self.assertLess(tight, bend.CAP)

    def test_a_roll_is_stopped_by_stretching(self) -> None:
        for name in ("roll_right", "roll_left"):
            angle, stop = bend.reach(self.measured(name), None, 0.5)
            mean = (sqrt(GAP**2 + (2 * HIGH * sin(radians(angle + bend.STEP) / 2)) ** 2) + sqrt(GAP**2 + (2 * WIDE * sin(radians(angle + bend.STEP) / 2)) ** 2)) / 2
            with self.subTest(way=name):
                self.assertEqual(stop, "stretched")
                self.assertGreater(mean, 1.5 * GAP)
                self.assertGreater(angle, 0.0)

    def test_with_no_limit_looked_at_a_turn_goes_to_the_cap(self) -> None:
        self.assertEqual(bend.reach(self.measured("right"), None, None), (bend.CAP, "nothing"))
        self.assertEqual(bend.reach(swept([0.0] * 7), 0.005, 0.5), (3.0, "nothing"))

    def test_an_overlap_stops_a_turn_once_it_has_grown_by_more_than_the_allowance(self) -> None:
        grows = [0.0, 0.0, 0.001, 0.0025, 0.0026, 0.004, 0.0051]
        self.assertEqual(bend.reach(swept(grows), 0.0025, None), (1.5, "overlap"))
        self.assertEqual(bend.reach(swept(grows), 0.005, None), (2.5, "overlap"))
        self.assertEqual(bend.reach(swept(grows), 0.0, None), (0.5, "overlap"))
        self.assertEqual(bend.reach(swept(grows), 0.01, None), (3.0, "nothing"))

    def test_the_overlap_is_counted_from_what_it_is_at_rest(self) -> None:
        grows = np.array([0.0, 0.0, 0.001, 0.0025, 0.0026, 0.004, 0.0051])
        for rest in (0.0, 0.003, 0.02):
            with self.subTest(rest=rest):
                self.assertEqual(bend.reach(swept(list(grows + rest)), 0.0025, None), (1.5, "overlap"))
        # An overlap that shrinks from what it was at rest stops nothing.
        self.assertEqual(bend.reach(swept([0.02, 0.015, 0.01, 0.005, 0.0, 0.0, 0.0]), 0.0025, None), (3.0, "nothing"))

    def test_the_overlap_is_looked_at_first_then_the_squeeze_then_the_stretch(self) -> None:
        over, tight, long = [0.0, 0.0, 0.0, 0.01, 0.01, 0.01, 0.01], [0.0, 0.1, 0.2, 0.6, 0.7, 0.8, 0.9], [0.0, 0.1, 0.2, 0.6, 0.7, 0.8, 0.9]
        self.assertEqual(bend.reach(swept(over, tight, long), 0.005, 0.5), (1.0, "overlap"))
        self.assertEqual(bend.reach(swept([0.0] * 7, tight, long), 0.005, 0.5), (1.0, "squeezed"))
        self.assertEqual(bend.reach(swept([0.0] * 7, None, long), 0.005, 0.5), (1.0, "stretched"))
        self.assertEqual(bend.reach(swept(over, tight, long), None, 0.5), (1.0, "squeezed"))
        # Whichever comes first by a step stops the turn, whatever the order they are looked at in.
        self.assertEqual(bend.reach(swept(over, None, [0.0, 0.1, 0.6, 0.6, 0.7, 0.8, 0.9]), 0.005, 0.5), (0.5, "stretched"))

    def test_a_limit_passed_at_the_first_step_leaves_no_turn_at_all(self) -> None:
        self.assertEqual(bend.reach(swept([0.0, 0.01, 0.01], count=2), 0.005, 0.5), (0.0, "overlap"))
        self.assertEqual(bend.reach(swept([0.0] * 3, [0.0, 0.6, 0.7], count=2), 0.005, 0.5), (0.0, "squeezed"))
        self.assertEqual(bend.reach(swept([0.0] * 3, None, [0.0, 0.6, 0.7], count=2), 0.005, 0.5), (0.0, "stretched"))

    def test_a_limit_met_and_not_passed_does_not_stop_a_turn(self) -> None:
        self.assertEqual(bend.reach(swept([0.0, 0.005, 0.005, 0.006], count=3), 0.005, 0.5), (1.0, "overlap"))
        self.assertEqual(bend.reach(swept([0.0] * 4, [0.0, 0.5, 0.5, 0.6], count=3), 0.005, 0.5), (1.0, "squeezed"))
        self.assertEqual(bend.reach(swept([0.0] * 4, None, [0.0, 0.5, 0.5, 0.6], count=3), 0.005, 0.5), (1.0, "stretched"))

    def test_an_overlap_measured_only_until_it_passed_every_allowance_is_enough(self) -> None:
        short = [0.001, 0.001, 0.002, 0.0062]
        self.assertEqual(bend.reach(swept(short), 0.005, None), (1.0, "overlap"))
        self.assertEqual(bend.reach(swept(short), 0.0005, None), (0.5, "overlap"))
        with self.assertRaisesRegex(ValueError, "not measured far enough"):
            bend.reach(swept(short), 0.01, None)
        # The rims may still stop it before the overlap runs out.
        self.assertEqual(bend.reach(swept(short, [0.0, 0.0, 0.6, 0.7, 0.8, 0.9, 1.0]), 0.01, 0.5), (0.5, "squeezed"))

    def test_a_turn_not_measured_at_rest_or_measured_unevenly_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "at rest and at every step"):
            bend.reach(bend.Swept(np.array([]), np.zeros(4), np.zeros(4)), 0.005, 0.5)
        with self.assertRaisesRegex(ValueError, "at rest and at every step"):
            bend.reach(bend.Swept(np.zeros(4), np.zeros(4), np.zeros(5)), 0.005, 0.5)


class RunsTest(unittest.TestCase):
    def test_there_are_eight_runs_each_setting_low_and_high(self) -> None:
        runs = bend.runs()
        self.assertEqual(len(runs), 8)
        self.assertEqual(len(set(runs)), 8)
        for index, pair in enumerate((bend.SPACINGS, bend.ALLOWANCES, bend.STRAINS)):
            with self.subTest(setting=index):
                self.assertEqual({run[index] for run in runs}, set(pair))
                self.assertLess(pair[0], pair[1])
        self.assertEqual(bend.SPACINGS[0], -bend.SPACINGS[1])
        self.assertAlmostEqual(sum(bend.STRAINS) / 2, 0.5)

    def test_runs_are_summed_as_their_least_mean_and_greatest_and_what_stopped_each(self) -> None:
        reached = [(4.0, "squeezed"), (6.5, "overlap"), (5.0, "squeezed"), (45.0, "nothing")]
        self.assertEqual(bend.summed(reached), [4.0, 15.125, 45.0, 1, 2, 0, 1])
        self.assertEqual(bend.summed([(3.5, "stretched")] * 8), [3.5, 3.5, 3.5, 0, 0, 8, 0])
        with self.assertRaisesRegex(ValueError, "no runs"):
            bend.summed([])


# In the cube's faces the first two triangles are the end at the lower x, towards the tip, and the next two the end at the higher x, towards the hip.
TIPWARD, HIPWARD = np.array([0, 1]), np.array([2, 3])


def block(low: list[float], high: list[float]) -> tuple[np.ndarray, np.ndarray]:
    points = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=np.float64)
    return points, cube()[1]


def made_up_chain() -> tuple[np.ndarray, np.ndarray, list[float], list[list[str]], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """A hip block and two vertebra blocks in line, a chevron block under the second joint, and the patches of their ends."""
    shapes = {
        "hip": block([0.02, -0.2, -0.3], [0.4, 0.2, 0.3]),
        "vertebra_1": block([-0.32, -HIGH, -WIDE], [-0.02, HIGH, WIDE]),
        "vertebra_2": block([-0.66, -0.05, -0.08], [-0.37, 0.05, 0.08]),
        "chevron_1": block([-0.40, -0.2, -0.02], [-0.37, -0.05, 0.02]),
    }
    holds = [["hip"], ["vertebra_1"], ["vertebra_2", "chevron_1"]]
    centres = np.array([[0.0, 0.0, 0.0], [-0.345, 0.0, 0.0]])
    data = {"hip.back": TIPWARD, "vertebra_1.front": HIPWARD, "vertebra_1.back": TIPWARD, "vertebra_2.front": HIPWARD, "vertebra_2.back": TIPWARD}
    return centres, np.stack([PLAIN, PLAIN]), [0.04, 0.05], holds, shapes, data


class PairsTest(unittest.TestCase):
    def test_each_link_has_the_two_ends_of_its_first_bone_and_the_root_only_its_back(self) -> None:
        *_, holds, _, data = made_up_chain()
        found = bend.ends(data, holds)
        self.assertEqual(list(found), ["hip", "vertebra_1", "vertebra_2"])
        self.assertIsNone(found["hip"][0])
        self.assertIs(found["hip"][1], TIPWARD)
        self.assertIs(found["vertebra_1"][0], HIPWARD)
        self.assertIs(found["vertebra_1"][1], TIPWARD)
        with self.assertRaises(KeyError):
            bend.ends({name: patch for name, patch in data.items() if name != "vertebra_2.front"}, holds)

    def test_a_joint_is_between_the_link_in_front_and_the_link_behind_with_their_bones(self) -> None:
        centres, axes, gaps, holds, shapes, data = made_up_chain()
        first, second = bend.pairs(centres, axes, gaps, holds, shapes, bend.ends(data, holds))
        self.assertEqual((first.front, first.hind), (("hip",), ("vertebra_1",)))
        self.assertEqual((second.front, second.hind), (("vertebra_1",), ("vertebra_2", "chevron_1")))
        self.assertEqual((first.gap, second.gap), (0.04, 0.05))
        np.testing.assert_array_equal(second.centre, centres[1])
        np.testing.assert_array_equal(second.axes, axes[1])

    def test_an_overlap_is_a_share_of_the_two_vertebrae_and_at_the_root_of_the_first_alone(self) -> None:
        centres, axes, gaps, holds, shapes, data = made_up_chain()
        first, second = bend.pairs(centres, axes, gaps, holds, shapes, bend.ends(data, holds))
        one, two = bend.area(*shapes["vertebra_1"]), bend.area(*shapes["vertebra_2"])
        self.assertNotAlmostEqual(one, two)
        self.assertAlmostEqual(first.area, one)
        self.assertAlmostEqual(second.area, (one + two) / 2)

    def test_the_marks_are_on_the_end_that_faces_the_joint_from_either_side(self) -> None:
        centres, axes, gaps, holds, shapes, data = made_up_chain()
        first, second = bend.pairs(centres, axes, gaps, holds, shapes, bend.ends(data, holds))
        # In front of the first joint the hip's end towards the tip, behind it the first vertebra's end towards the hip.
        np.testing.assert_allclose(first.front_marks[:, 0], 0.02)
        np.testing.assert_allclose(first.hind_marks[:, 0], -0.02)
        np.testing.assert_allclose(second.front_marks[:, 0], -0.32)
        np.testing.assert_allclose(second.hind_marks[:, 0], -0.37)
        # Up, down, right and left, each on its own side of its end.
        for found, high, wide in ((first.front_marks, 0.2, 0.3), (first.hind_marks, HIGH, WIDE), (second.front_marks, HIGH, WIDE), (second.hind_marks, 0.05, 0.08)):
            np.testing.assert_allclose([found[0, 1], found[1, 1], found[2, 2], found[3, 2]], [high, -high, wide, -wide])

    def test_a_chain_whose_joints_and_links_do_not_tally_is_refused(self) -> None:
        centres, axes, gaps, holds, shapes, data = made_up_chain()
        found = bend.ends(data, holds)
        for wrong in ((centres[:1], axes, gaps), (centres, axes[:1], gaps), (centres, axes, gaps[:1])):
            with self.assertRaisesRegex(ValueError, "in front of every link but the first"):
                bend.pairs(*wrong, holds, shapes, found)
        with self.assertRaisesRegex(ValueError, "in front of every link but the first"):
            bend.pairs(centres, axes, gaps, holds[:2], shapes, found)


def seven(mean: float, counts: tuple[int, int, int, int] = (8, 0, 0, 0)) -> list[float]:
    return [mean - 1, mean, mean + 1, *counts]


def made_up_rows() -> tuple[list[list[float]], dict[str, dict[str, list[list[float]]]], list[float]]:
    """Three joints: the first clear at rest, the second and third overlapping, the second with a chevron that adds to it and two marks close together."""
    rest = [
        [0.0, 0.0, 0.2, 0.04, 0.04, 0.04, 0.04],
        [0.003, 0.004, 0.1, 0.01, 0.05, 0.03, 0.03],
        [0.006, 0.006, 0.05, 0.02, 0.02, 0.02, 0.02],
    ]
    means = {"right": [10.0, 4.0, 20.0], "left": [12.0, 9.0, 14.0], "down": [30.0, 20.0, 45.0], "up": [8.0, 2.0, 3.0], "roll_right": [5.0, 1.0, 45.0], "roll_left": [6.0, 1.0, 2.0]}
    reach = {name: [seven(mean) for mean in found] for name, found in means.items()}
    reach["right"] = [seven(10.0), seven(4.0, (0, 8, 0, 0)), seven(20.0, (4, 0, 3, 1))]
    hung = {name: [list(row) for row in found] for name, found in reach.items()}
    hung["down"][0], hung["up"][1] = seven(12.0), seven(3.0)
    bones = {name: [[mean, mean + 2, mean + 4, k] for k, mean in enumerate(found)] for name, found in means.items()}
    rims = {name: [[mean + 1, mean + 3, mean + 5] for mean in found] for name, found in means.items()}
    return rest, {"reach": reach, "bones_alone": bones, "rims_alone": rims, "with_chevrons": hung}, [0.04, 0.04, 0.02]


class AlongTest(unittest.TestCase):
    def setUp(self) -> None:
        self.series = bend.along(*made_up_rows())

    def test_the_overlaps_at_rest_are_counted(self) -> None:
        series = self.series
        self.assertEqual(series["joints"], 3)
        self.assertEqual((series["overlap_at_rest"], series["past_the_smaller_allowance_at_rest"], series["past_the_larger_allowance_at_rest"]), (2, 2, 1))
        self.assertEqual(series["most_overlap_at_rest"], [0.006, 3])
        self.assertEqual(series["more_overlap_with_chevrons"], 1)

    def test_an_overlap_just_at_an_allowance_is_not_past_it(self) -> None:
        rest, rows, gaps = made_up_rows()
        rest[1][0], rest[2][0] = bend.ALLOWANCES
        series = bend.along(rest, rows, gaps)
        self.assertEqual((series["overlap_at_rest"], series["past_the_smaller_allowance_at_rest"], series["past_the_larger_allowance_at_rest"]), (2, 1, 0))

    def test_each_kind_is_summed_as_its_least_its_mean_and_its_greatest(self) -> None:
        self.assertEqual(self.series["reach_summed"]["right"], [31.0, 34.0, 37.0])
        self.assertEqual(self.series["with_chevrons_summed"]["down"], [74.0, 77.0, 80.0])
        self.assertEqual(self.series["bones_alone_summed"]["up"], [13.0, 19.0, 25.0])
        self.assertEqual(self.series["rims_alone_summed"]["left"], [38.0, 44.0, 50.0])
        self.assertEqual(list(self.series["reach_summed"]), [way.name for way in bend.WAYS])

    def test_the_least_and_the_greatest_reach_are_of_the_means_with_their_joints(self) -> None:
        self.assertEqual(self.series["least_reach"]["right"], [4.0, 2])
        self.assertEqual(self.series["greatest_reach"]["right"], [20.0, 3])
        self.assertEqual(self.series["least_reach"]["up"], [2.0, 2])
        self.assertEqual(self.series["greatest_reach"]["left"], [14.0, 3])
        self.assertEqual(self.series["median_reach"]["right"], 10.0)
        self.assertEqual(self.series["median_reach"]["down"], 30.0)

    def test_what_stopped_the_runs_is_added_up_by_what_it_was(self) -> None:
        self.assertEqual(self.series["stopped_by"]["right"], [12, 8, 3, 1])
        self.assertEqual(self.series["stopped_by"]["left"], [24, 0, 0, 0])
        self.assertEqual(self.series["bones_alone_unstopped"]["right"], 3)

    def test_the_chevrons_are_counted_where_they_take_degrees_and_where_they_give_them(self) -> None:
        fewer, more = self.series["fewer_degrees_with_chevrons"], self.series["more_degrees_with_chevrons"]
        self.assertEqual((fewer["down"], more["down"]), (1, 0))
        self.assertEqual((fewer["up"], more["up"]), (0, 1))
        self.assertEqual((fewer["right"], more["right"]), (0, 0))

    def test_the_two_sides_of_a_joint_are_compared(self) -> None:
        self.assertEqual(self.series["sides_differ"]["to_the_sides"], [5.0, 6.0, 3])
        self.assertEqual(self.series["sides_differ"]["rolled"], [1.0, 43.0, 3])

    def test_the_closest_marks_are_given_as_a_share_of_their_joints_gap(self) -> None:
        self.assertEqual(self.series["closest_marks_at_rest"], [0.25, 2])

    def test_the_median_reach_is_given_apart_for_joints_that_overlap_at_rest(self) -> None:
        self.assertEqual(self.series["median_reach_by_overlap_at_rest"]["right"], [10.0, 12.0])
        self.assertEqual(self.series["median_reach_by_overlap_at_rest"]["up"], [8.0, 2.5])
        rest, rows, gaps = made_up_rows()
        for row in rest:
            row[0] = row[1] = 0.0
        self.assertEqual(bend.along(rest, rows, gaps)["median_reach_by_overlap_at_rest"]["right"], [10.0, None])

    def test_rows_that_do_not_tally_are_refused(self) -> None:
        rest, rows, gaps = made_up_rows()
        with self.assertRaisesRegex(ValueError, "every joint has a row"):
            bend.along(rest, rows, gaps[:2])
        with self.assertRaisesRegex(ValueError, "every joint has a row"):
            bend.along([], rows, [])
        rows["rims_alone"]["up"] = rows["rims_alone"]["up"][:2]
        with self.assertRaisesRegex(ValueError, "every joint has a row"):
            bend.along(rest, rows, gaps)


def made_up_file(folder: str) -> tuple[Path, dict[str, object]]:
    """The made-up chain as a file of bones and joints, and the table that tells of its joints."""
    centres, axes, gaps, holds, shapes, data = made_up_chain()
    held = {"centres": centres, "axes": axes, "allow": np.array(10.0), "holds": np.array(json.dumps(holds)), **data}
    for name, (points, faces) in shapes.items():
        held[f"{name}.points"], held[f"{name}.faces"] = points, faces
    path = Path(folder) / "chain.npz"
    np.savez_compressed(path, **held)
    return path, {"joints": [[*centre, gap] for centre, gap in zip(centres.tolist(), gaps, strict=True)], "model": {"allow_deg": 10.0}}


class HandedTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path, self.table = made_up_file(folder.name)

    def test_a_file_of_bones_is_read_as_the_pairs_its_chain_makes(self) -> None:
        centres, axes, gaps, holds, shapes, data = made_up_chain()
        wanted = bend.pairs(centres, axes, gaps, holds, shapes, bend.ends(data, holds))
        found, read = bend.handed(self.path, self.table, 1e-3)
        self.assertEqual(list(read), ["hip", "vertebra_1", "vertebra_2", "chevron_1"])
        self.assertEqual(len(found), 2)
        for one, other in zip(found, wanted, strict=True):
            self.assertEqual((one.front, one.hind, one.gap, one.area), (other.front, other.hind, other.gap, other.area))
            for name in ("centre", "axes", "front_marks", "hind_marks"):
                np.testing.assert_array_equal(getattr(one, name), getattr(other, name))
        # The gap is the table's, and not one worked out again from the bones.
        self.table["joints"][1][3] = 0.07  # type: ignore[index]
        self.assertEqual(bend.handed(self.path, self.table, 1e-3)[0][1].gap, 0.07)

    def test_a_file_that_does_not_hold_the_tables_joints_is_refused(self) -> None:
        self.table["joints"][0][1] = 0.002  # type: ignore[index]
        with self.assertRaisesRegex(ValueError, "not the ones the table holds"):
            bend.handed(self.path, self.table, 1e-3)
        bend.handed(self.path, self.table, 3e-3)
        self.table["model"] = {"allow_deg": 12.0}
        with self.assertRaisesRegex(ValueError, "not the ones the table holds"):
            bend.handed(self.path, self.table, 3e-3)


class GapTest(unittest.TestCase):
    def setUp(self) -> None:
        front, hind = ends(TILT, PLACE)
        self.pair = bend.Pair(("front",), ("hind",), PLACE, TILT, GAP, front, hind, 1.0)

    def test_with_the_gap_as_it_is_the_rims_move_as_they_do_unchanged(self) -> None:
        for way in bend.WAYS:
            for found, wanted in zip(bend.strained(self.pair, way, 0.0, 8), bend.strains(way, self.pair.front_marks, self.pair.hind_marks, PLACE, TILT, 8), strict=True):
                np.testing.assert_array_equal(found, wanted)

    def test_a_wider_gap_slides_the_bone_behind_towards_the_tip_and_the_centre_half_as_far(self) -> None:
        fore = TILT[:, 0]
        for wider in (0.1, -0.1, 0.5):
            for way in bend.WAYS:
                with self.subTest(wider=wider, way=way.name):
                    wanted = bend.strains(way, self.pair.front_marks, self.pair.hind_marks - wider * GAP * fore, PLACE - wider * GAP / 2 * fore, TILT, 8)
                    for found, one in zip(bend.strained(self.pair, way, wider, 8), wanted, strict=True):
                        np.testing.assert_allclose(found, one, atol=1e-15)
                    # A centre left where it was is another turn, but for a roll, whose axis the centre is slid along.
                    left = np.allclose(bend.strained(self.pair, way, wider, 8, midway=0.0)[0], wanted[0], atol=1e-9)
                    self.assertEqual(left, way.name.startswith("roll"))

    def test_rims_farther_apart_at_rest_have_closed_by_a_smaller_share_at_the_same_angle(self) -> None:
        down = WAY["down"]
        narrow, wide = (bend.strained(self.pair, down, wider, 8)[0] for wider in (-0.1, 0.1))
        self.assertTrue(np.all(wide[1:] < narrow[1:]))
        # The same chord has closed, of a gap that is 0.9 and 1.1 of the made-up one.
        np.testing.assert_allclose(narrow[1:] * 0.9, wide[1:] * 1.1, rtol=0.02)


class RowsTest(unittest.TestCase):
    def turns(self) -> dict[float, tuple[bend.Swept, bend.Swept]]:
        """Six steps with each gap. With the narrower the bones overlap and the rims close; with the wider only the rims open."""
        closing = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.6]
        opening = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.6]
        alone = swept([0.0, 0.0, 0.0, 0.003, 0.003, 0.006, 0.006], squeeze=closing)
        hung = swept([0.0, 0.003, 0.006, 0.006, 0.006, 0.006, 0.006], squeeze=closing)
        apart = swept([0.0] * 7, stretch=opening)
        return {bend.SPACINGS[0]: (alone, hung), bend.SPACINGS[1]: (apart, apart)}

    def test_the_runs_of_one_way_are_summed_four_ways(self) -> None:
        rows = bend.rows(self.turns())
        self.assertEqual(list(rows), list(bend.KINDS))
        # Narrow: 1.0, 1.0 by the overlap, 1.5 by the rims, 2.0 by the overlap. Wide: 0.5, 2.5, 0.5, 2.5 by the rims opening.
        self.assertEqual(rows["reach"], [0.5, 1.4375, 2.5, 3, 1, 4, 0])
        # The bones alone: 1.0 and 2.0 with the narrower gap, and nothing stops the two with the wider.
        self.assertEqual(rows["bones_alone"], [1.0, 2.25, 3.0, 2])
        # The rims alone: 1.5 and 2.5, then 0.5 and 2.5.
        self.assertEqual(rows["rims_alone"], [0.5, 1.75, 2.5])
        # With the chevrons the narrower gap stops at 0.0, 0.0, 0.5 and 0.5, all by the overlap.
        self.assertEqual(rows["with_chevrons"], [0.0, 0.875, 2.5, 4, 0, 4, 0])

    def test_the_first_of_a_pair_is_the_vertebrae_alone_and_the_second_with_the_chevrons(self) -> None:
        turns = self.turns()
        swapped = {wider: (both[1], both[0]) for wider, both in turns.items()}
        rows = bend.rows(swapped)
        self.assertEqual(rows["reach"], [0.0, 0.875, 2.5, 4, 0, 4, 0])
        self.assertEqual(rows["with_chevrons"], [0.5, 1.4375, 2.5, 3, 1, 4, 0])

    def test_a_way_not_measured_once_with_each_gap_is_refused(self) -> None:
        turns = self.turns()
        for wrong in ({bend.SPACINGS[0]: turns[bend.SPACINGS[0]]}, {**turns, 0.0: turns[bend.SPACINGS[0]]}, {}):
            with self.assertRaisesRegex(ValueError, "once with each gap"):
                bend.rows(wrong)


if __name__ == "__main__":
    unittest.main()
