"""How far a bone bends down or up on the one in front before the facets of its zygapophyses have slid too far.

Everything here is tried on a made-up joint. The vertebra behind carries a
bar on each side that reaches forward over the gap, and the vertebra in
front a bar that lies on top of it and reaches back. How far the two
overlap at any angle has a closed form. No scan is read.
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from math import asin, atan2, degrees, floor, hypot
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import bend, facets

# The made-up joint: the gap between the two centrum ends, and how far their rims lie from the middle to the side and up.
GAP, WIDE, HIGH, LONG = 0.04, 0.10, 0.07, 0.30
# The bar of the vertebra behind reaches REACH forward of the joint's centre. The bar of the vertebra in front lies on
# top of it and reaches BACK, which is behind the centre. Both lie between INNER and OUTER to the side.
REACH, BACK, INNER, OUTER = 0.03, -0.005, 0.03, 0.05
# The bottom of the bar behind, and the bottom of the bar in front, above the joint's centre.
LOW, OVER = 0.09, 0.115
THICK, EVERY = 0.02, 0.01
PLAIN, NOUGHT = np.eye(3), np.zeros(3)
# A joint that is neither at nought nor square to the frame: the same joint, moved and turned as a whole.
TILT = bend.about(np.array([0.3, -0.5, 0.8]), 37.0)
PLACE = np.array([-1.2, 0.4, 0.25])
DOWN, UP = facets.way("down"), facets.way("up")
COUNT = bend.steps()


def bar(from_x: float, to_x: float, bottom: float, side: int) -> np.ndarray:
    """A bar along the tail as rows of corners a centimetre apart, on one side."""
    along = np.arange(round((to_x - from_x) / EVERY) + 1) * EVERY + from_x
    return np.array([[x, y, side * z] for x in along for y in (bottom, bottom + THICK) for z in (INNER, OUTER)])


def box(low: list[float], high: list[float]) -> np.ndarray:
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=np.float64)


def bones(sides: tuple[int, ...] = (-1, 1), reach: float = REACH, back: float = BACK, axes: np.ndarray = PLAIN, centre: np.ndarray = NOUGHT) -> tuple[np.ndarray, np.ndarray]:
    """The corners of the vertebra in front and of the vertebra behind, each a centrum with a bar on the sides asked for."""
    front = [box([GAP / 2, -HIGH, -WIDE], [GAP / 2 + LONG, HIGH, WIDE])] + [bar(back, back + 0.08, OVER, side) for side in sides]
    hind = [box([-GAP / 2 - LONG, -HIGH, -WIDE], [-GAP / 2, HIGH, WIDE])] + [bar(reach - 0.10, reach, LOW, side) for side in sides]
    return np.concatenate(front) @ axes.T + centre, np.concatenate(hind) @ axes.T + centre


def joint(axes: np.ndarray = PLAIN, centre: np.ndarray = NOUGHT) -> bend.Pair:
    """The made-up joint as a pair to bend, with the marks of its rims at the middles of the four sides of the gap."""
    own = np.array([[0.0, HIGH, 0.0], [0.0, -HIGH, 0.0], [0.0, 0.0, WIDE], [0.0, 0.0, -WIDE]])
    return bend.Pair(("front",), ("hind", "hangs"), centre, axes, GAP, (own + [GAP / 2, 0, 0]) @ axes.T + centre, (own - [GAP / 2, 0, 0]) @ axes.T + centre, 1.0)


def found(side: int = 1, axes: np.ndarray = PLAIN, centre: np.ndarray = NOUGHT, **made: float) -> facets.Facets | None:
    front, hind = bones(axes=axes, centre=centre, **made)
    return facets.marks(front, hind, centre, axes, GAP, HIGH, side)


def stops_at(name: str, strain: float, wider: float = 0.0, reach: float = REACH, back: float = BACK) -> float:
    """The angle at which the made-up facets have slid by a share of their overlap at rest, with the gap wider by a share.

    Seen from the bone that turns, its own mark stays `tip` forward of the
    centre and the mark of the bone in front, which lies `rear` forward
    and OVER up, turns back. A wider gap takes the bone behind and half of
    it the centre.
    """
    tip, rear = reach - wider * GAP / 2, back + wider * GAP / 2
    rest, round_ = tip - rear, hypot(rear, OVER)
    if name == "down":
        # The overlap is tip - rear cos t - OVER sin t, and stops the bend when it falls below (1 - strain) of rest.
        return degrees(asin((tip - (1 - strain) * rest) / round_) - atan2(rear, OVER))
    # The overlap is tip - rear cos t + OVER sin t, and stops the bend when it passes (1 + strain) of rest.
    return degrees(asin(((1 + strain) * rest - tip) / round_) + atan2(rear, OVER))


def last_step(angle: float) -> float:
    """The last half degree before an angle, which must not lie so near a step that rounding could put it on either side."""
    if abs(angle / bend.STEP - round(angle / bend.STEP)) < 1e-6:
        raise AssertionError(f"{angle} lies on a step")
    return bend.STEP * floor(angle / bend.STEP)


def swept(overlap: list[float] | None = None, squeeze: list[float] | None = None, stretch: list[float] | None = None, count: int = COUNT) -> bend.Swept:
    nothing = [0.0] * (count + 1)
    return bend.Swept(np.array(overlap or nothing), np.array(squeeze or nothing), np.array(stretch or nothing))


def clear() -> dict[str, dict[float, tuple[bend.Swept, bend.Swept]]]:
    """Turns in which no bone overlaps and no rim moves, so that only the facets can stop a bend."""
    return {name: {wider: (swept(), swept()) for wider in bend.SPACINGS} for name in facets.BENDS}


class MarksTest(unittest.TestCase):
    def test_the_process_is_what_reaches_past_the_centre_above_the_centrum_on_one_side(self) -> None:
        _, hind = bones()
        for side in (-1, 1):
            reaching = facets.process(hind, NOUGHT, PLAIN, HIGH, side)
            # Three rows of four corners lie forward of the centre: one, two and three centimetres.
            self.assertEqual(len(reaching), 12)
            self.assertTrue(np.all(reaching[:, 0] > 0) and np.all(reaching[:, 1] > HIGH) and np.all(side * reaching[:, 2] > 0))
        self.assertEqual(len(facets.process(hind, NOUGHT, PLAIN, LOW + THICK, 1)), 0)
        self.assertEqual(len(facets.process(hind, NOUGHT, PLAIN, LOW, 1)), 6)
        with self.assertRaises(ValueError):
            facets.process(hind, NOUGHT, PLAIN, HIGH, 0)

    def test_a_centrum_that_leans_past_the_centre_is_no_process(self) -> None:
        # Corners of the centrum's own end forward of the centre are no higher than its top.
        leaning = box([-GAP / 2 - LONG, -HIGH, -WIDE], [0.01, HIGH, WIDE])
        self.assertEqual(len(facets.process(leaning, NOUGHT, PLAIN, HIGH, 1)), 0)

    def test_what_is_near_is_within_a_distance_of_any_of_the_others(self) -> None:
        points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
        near = facets.close(points, np.array([[1.0, 0.5, 0.0], [2.0, -0.5, 0.0]]), 0.5)
        self.assertEqual(near.tolist(), [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        self.assertEqual(len(facets.close(points, np.array([[1.0, 0.6, 0.0]]), 0.5)), 0)
        self.assertEqual(len(facets.close(points, np.zeros((0, 3)), 0.5)), 0)

    def test_the_marks_are_the_front_of_the_process_and_the_back_of_what_lies_on_it(self) -> None:
        for side in (-1, 1):
            one = found(side)
            assert one is not None
            self.assertAlmostEqual(one.tip[0], REACH)
            self.assertAlmostEqual(one.rear[0], BACK)
            self.assertAlmostEqual(one.rear[1], OVER)
            self.assertGreater(side * one.tip[2], 0)
            self.assertGreater(side * one.rear[2], 0)
            self.assertEqual(one.corners, 12)
            self.assertAlmostEqual(facets.lap(one, PLAIN), REACH - BACK)

    def test_the_marks_go_with_the_joint_when_it_is_moved_and_turned_as_a_whole(self) -> None:
        plain, tilted = found(), found(axes=TILT, centre=PLACE)
        assert plain is not None and tilted is not None
        # Four corners end the bar behind and two of those near it end the bar in front, each as far along the tail as
        # the others. Which of them is taken hangs on the last bit of a sum, and that differs between machines. So each
        # mark is compared, in the joint's own axes, with what the rule says of it: how far forward it lies, how high
        # and on which side.
        ends = ((plain.tip, tilted.tip, REACH, (LOW, LOW + THICK)), (plain.rear, tilted.rear, BACK, (OVER,)))
        for still, moved, forward, heights in ends:
            for own in (still, (moved - PLACE) @ TILT):
                self.assertAlmostEqual(float(own[0]), forward)
                self.assertTrue(any(abs(float(own[1]) - height) < 1e-9 for height in heights), own)
                self.assertTrue(any(abs(float(own[2]) - aside) < 1e-9 for aside in (INNER, OUTER)), own)
        self.assertAlmostEqual(facets.lap(tilted, TILT), REACH - BACK)
        self.assertAlmostEqual(facets.lap(plain, PLAIN), REACH - BACK)

    def test_no_pair_is_found_without_a_process_or_with_nothing_near_it(self) -> None:
        # A bar that stops short of the centre, a side with no bars, and a bar in front that ends far forward of the process.
        self.assertIsNone(found(reach=0.0))
        front, hind = bones(sides=(1,))
        self.assertIsNone(facets.marks(front, hind, NOUGHT, PLAIN, GAP, HIGH, -1))
        self.assertIsNotNone(facets.marks(front, hind, NOUGHT, PLAIN, GAP, HIGH, 1))
        self.assertIsNone(found(back=REACH + 0.03))

    def test_marks_that_overlap_by_less_than_a_share_of_the_gap_are_no_pair(self) -> None:
        # The bars overlap by REACH - BACK, which is seven eighths of the gap.
        front, hind = bones()
        self.assertIsNotNone(facets.marks(front, hind, NOUGHT, PLAIN, GAP, HIGH, 1, least=0.87))
        self.assertIsNone(facets.marks(front, hind, NOUGHT, PLAIN, GAP, HIGH, 1, least=0.88))
        # A bar in front that ends forward of the tip of the process does not overlap it at all.
        front, hind = bones(back=REACH + 0.005)
        self.assertIsNone(facets.marks(front, hind, NOUGHT, PLAIN, GAP, HIGH, 1))
        loose = facets.marks(front, hind, NOUGHT, PLAIN, GAP, HIGH, 1, least=0.0)
        self.assertIsNone(loose)

    def test_what_is_near_is_a_share_of_the_gap(self) -> None:
        front, hind = bones()
        # The back of the bar in front lies 0.0158 m from the nearest corner of the process: 0.395 of the gap.
        self.assertAlmostEqual(hypot(0.01 - BACK, OVER - LOW - THICK) / GAP, 0.3953, places=4)
        self.assertIsNone(facets.marks(front, hind, NOUGHT, PLAIN, GAP, HIGH, 1, near=0.12))
        nearer = facets.marks(front, hind, NOUGHT, PLAIN, GAP, HIGH, 1, near=0.2)
        assert nearer is not None
        # Nearer than that, the rearmost corner of the bar in front that still lies near is one further forward.
        self.assertAlmostEqual(nearer.rear[0], BACK + EVERY)
        for wrong in ({"gap": 0.0}, {"near": 0.0}, {"least": -0.1}):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                facets.marks(front, hind, NOUGHT, PLAIN, **{"gap": GAP, "above": HIGH, "side": 1, **wrong})

    def test_the_top_of_the_centrum_end_behind_is_read_from_its_marks(self) -> None:
        self.assertAlmostEqual(facets.top(joint()), HIGH)
        self.assertAlmostEqual(facets.top(joint(TILT, PLACE)), HIGH)

    def test_the_top_is_that_of_the_end_behind_and_not_of_the_end_in_front(self) -> None:
        # The vertebra in front is taller: the process is what stands above its own bone's end.
        pair = joint(TILT, PLACE)
        taller = replace(pair, front_marks=pair.front_marks + 0.03 * TILT[:, 1])
        self.assertAlmostEqual(facets.top(taller), HIGH)
        lower = replace(pair, hind_marks=pair.hind_marks - 0.02 * TILT[:, 1])
        self.assertAlmostEqual(facets.top(lower), HIGH - 0.02)

    def test_each_side_of_a_joint_is_sought_between_its_two_vertebrae(self) -> None:
        front, hind = bones(sides=(1,), axes=TILT, centre=PLACE)
        # What hangs under the joint reaches forward too, and is not looked at.
        hangs = bar(-0.05, 0.03, LOW, -1) @ TILT.T + PLACE
        both = facets.sought(joint(TILT, PLACE), {"front": (front, None), "hind": (hind, None), "hangs": (hangs, None)})
        self.assertEqual(list(both), ["left", "right"])
        self.assertIsNone(both["left"])
        assert both["right"] is not None
        self.assertAlmostEqual(facets.lap(both["right"], TILT), REACH - BACK)
        self.assertIsNone(facets.sought(joint(TILT, PLACE), {"front": (front, None), "hind": (hind, None)}, least=0.9)["right"])


class SlideTest(unittest.TestCase):
    def test_the_overlap_at_every_step_is_what_the_closed_form_gives(self) -> None:
        for axes, centre in ((PLAIN, NOUGHT), (TILT, PLACE)):
            one = found(axes=axes, centre=centre)
            assert one is not None
            for turn, sign in ((DOWN, -1), (UP, 1)):
                over = facets.laps(turn, one, centre, axes, COUNT)
                angles = np.radians(bend.STEP * np.arange(COUNT + 1))
                np.testing.assert_allclose(over, REACH - BACK * np.cos(angles) + sign * OVER * np.sin(angles), atol=1e-12)
                self.assertAlmostEqual(over[0], facets.lap(one, axes))

    def test_a_bend_down_draws_the_facets_apart_and_a_bend_up_slides_them_together(self) -> None:
        one = found()
        assert one is not None
        down, up = facets.laps(DOWN, one, NOUGHT, PLAIN, 20), facets.laps(UP, one, NOUGHT, PLAIN, 20)
        self.assertTrue(np.all(np.diff(down) < 0))
        self.assertTrue(np.all(np.diff(up) > 0))

    def test_the_facets_are_looked_at_in_a_bend_down_or_up_and_in_no_other_turn(self) -> None:
        one = found()
        assert one is not None
        for other in bend.WAYS:
            if other.name not in facets.BENDS:
                with self.subTest(way=other.name):
                    with self.assertRaises(ValueError):
                        facets.laps(other, one, NOUGHT, PLAIN, 4)
                    with self.assertRaises(ValueError):
                        facets.held(other, np.array([1.0, 1.0]), 0.5)
                    with self.assertRaises(ValueError):
                        facets.reach(other, swept(count=2), None, None, None)
                    with self.assertRaises(ValueError):
                        facets.way(other.name)
        self.assertEqual((facets.way("down").sign, facets.way("up").sign), (1, -1))

    def test_a_bend_stops_at_the_last_half_degree_before_the_facets_have_slid_too_far(self) -> None:
        one = found()
        assert one is not None
        for turn in (DOWN, UP):
            for strain in (0.3, *bend.STRAINS, 0.5, 0.7):
                with self.subTest(way=turn.name, strain=strain):
                    over = facets.laps(turn, one, NOUGHT, PLAIN, COUNT)
                    self.assertEqual(facets.held(turn, over, strain), last_step(stops_at(turn.name, strain)))
        # Half the overlap is 0.0175 m, and the marks lie 0.115 m above the centre: between eight and nine degrees.
        self.assertEqual(facets.held(DOWN, facets.laps(DOWN, one, NOUGHT, PLAIN, COUNT), 0.5), 8.5)
        self.assertEqual(facets.held(UP, facets.laps(UP, one, NOUGHT, PLAIN, COUNT), 0.5), 8.5)

    def test_facets_held_looser_let_a_bone_go_at_least_as_far(self) -> None:
        one = found()
        assert one is not None
        for turn in (DOWN, UP):
            over = facets.laps(turn, one, NOUGHT, PLAIN, COUNT)
            reached = [facets.held(turn, over, strain) for strain in (0.2, 0.4, 0.6, 0.8)]
            self.assertEqual(reached, sorted(reached))  # type: ignore[type-var]
            self.assertLess(reached[0], reached[-1])  # type: ignore[operator]

    def test_facets_that_never_slide_too_far_stop_nothing(self) -> None:
        self.assertIsNone(facets.held(DOWN, np.array([1.0, 0.9, 0.8, 0.6]), 0.5))
        self.assertIsNone(facets.held(UP, np.array([1.0, 1.1, 1.3, 1.4]), 0.5))
        # A bend down is not stopped by facets that slide together, nor a bend up by facets that draw apart.
        self.assertIsNone(facets.held(DOWN, np.array([1.0, 1.4, 1.9]), 0.5))
        self.assertIsNone(facets.held(UP, np.array([1.0, 0.4, 0.1]), 0.5))

    def test_a_limit_met_and_not_passed_does_not_stop_a_bend(self) -> None:
        self.assertEqual(facets.held(DOWN, np.array([1.0, 0.5, 0.5, 0.4]), 0.5), 1.0)
        self.assertEqual(facets.held(UP, np.array([1.0, 1.5, 1.5, 1.6]), 0.5), 1.0)

    def test_a_limit_passed_at_the_first_step_leaves_no_bend_at_all(self) -> None:
        self.assertEqual(facets.held(DOWN, np.array([1.0, 0.4, 0.3]), 0.5), 0.0)
        self.assertEqual(facets.held(UP, np.array([1.0, 1.6, 1.7]), 0.5), 0.0)

    def test_marks_that_do_not_overlap_at_rest_are_refused(self) -> None:
        for wrong in (np.array([0.0, 0.1]), np.array([-0.2, 0.1]), np.array([])):
            with self.subTest(wrong=wrong.tolist()), self.assertRaises(ValueError):
                facets.held(DOWN, wrong, 0.5)

    def test_the_mark_on_the_bone_behind_goes_with_it_when_the_gap_is_changed(self) -> None:
        one = found()
        assert one is not None
        moved = facets.slid(one, np.array([-0.004, 0.0, 0.0]))
        np.testing.assert_allclose(moved.tip, one.tip - [0.004, 0.0, 0.0])
        np.testing.assert_array_equal(moved.rear, one.rear)
        self.assertEqual(moved.corners, one.corners)


class ReachTest(unittest.TestCase):
    def setUp(self) -> None:
        # Facets that pass their limit at the fourth step, drawing apart or sliding together.
        self.apart = np.array([1.0, 0.9, 0.8, 0.6, 0.4, 0.3, 0.2])
        self.together = np.array([1.0, 1.1, 1.2, 1.4, 1.6, 1.7, 1.8])

    def test_the_facets_stop_a_bend_that_nothing_else_stops(self) -> None:
        self.assertEqual(facets.reach(DOWN, swept(count=6), self.apart, 0.005, 0.5), (1.5, "facets"))
        self.assertEqual(facets.reach(UP, swept(count=6), self.together, 0.005, 0.5), (1.5, "facets"))

    def test_whatever_is_passed_first_stops_the_bend(self) -> None:
        early, late = [0.0, 0.0, 0.6, 0.6, 0.6, 0.6, 0.6], [0.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.6]
        over = [0.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
        for turn, slide in ((DOWN, self.apart), (UP, self.together)):
            with self.subTest(way=turn.name):
                self.assertEqual(facets.reach(turn, swept(squeeze=early, count=6), slide, 0.005, 0.5), (0.5, "squeezed"))
                self.assertEqual(facets.reach(turn, swept(stretch=early, count=6), slide, 0.005, 0.5), (0.5, "stretched"))
                self.assertEqual(facets.reach(turn, swept(squeeze=late, count=6), slide, 0.005, 0.5), (1.5, "facets"))
                self.assertEqual(facets.reach(turn, swept(over, squeeze=early, count=6), slide, 0.005, 0.5), (0.0, "overlap"))

    def test_of_two_limits_passed_at_one_step_the_one_the_published_code_looks_at_first_is_named(self) -> None:
        # The rims pass their limit at the fourth step too. A bend down looks at the facets before the rims, and a bend up after.
        rims = [0.0, 0.0, 0.0, 0.0, 0.6, 0.6, 0.6]
        over = [0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.01]
        self.assertEqual(facets.reach(DOWN, swept(squeeze=rims, count=6), self.apart, 0.005, 0.5), (1.5, "facets"))
        self.assertEqual(facets.reach(DOWN, swept(stretch=rims, count=6), self.apart, 0.005, 0.5), (1.5, "facets"))
        self.assertEqual(facets.reach(UP, swept(squeeze=rims, count=6), self.together, 0.005, 0.5), (1.5, "squeezed"))
        self.assertEqual(facets.reach(UP, swept(stretch=rims, count=6), self.together, 0.005, 0.5), (1.5, "stretched"))
        for turn, slide in ((DOWN, self.apart), (UP, self.together)):
            self.assertEqual(facets.reach(turn, swept(over, squeeze=rims, count=6), slide, 0.005, 0.5), (1.5, "overlap"))
        self.assertEqual(facets.ORDER["down"].index("facets"), 1)
        self.assertEqual(facets.ORDER["up"].index("facets"), 3)

    def test_without_marks_the_answer_is_that_of_the_other_two_limits(self) -> None:
        turns = (swept(count=6), swept([0.0, 0.0, 0.01, 0.01, 0.01, 0.01, 0.01], count=6), swept(squeeze=[0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9], count=6))
        for turn in (DOWN, UP):
            for one in turns:
                self.assertEqual(facets.reach(turn, one, None, 0.005, 0.5), bend.reach(one, 0.005, 0.5))
        self.assertEqual(facets.reach(DOWN, swept(count=6), None, 0.005, 0.5), (3.0, "nothing"))

    def test_a_limit_given_as_none_is_not_looked_at(self) -> None:
        over = swept([0.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01], squeeze=[0.0, 0.0, 0.6, 0.6, 0.6, 0.6, 0.6], count=6)
        self.assertEqual(facets.reach(DOWN, over, self.apart, None, 0.5), (0.5, "squeezed"))
        # With no strain neither the rims nor the facets are looked at.
        self.assertEqual(facets.reach(DOWN, over, self.apart, 0.005, None), (0.0, "overlap"))
        self.assertEqual(facets.reach(DOWN, swept(count=6), self.apart, None, None), (3.0, "nothing"))

    def test_runs_are_summed_as_least_mean_greatest_and_what_stopped_each(self) -> None:
        reached = [(2.0, "facets"), (4.0, "facets"), (3.0, "overlap"), (7.0, "nothing"), (4.0, "squeezed")]
        self.assertEqual(facets.summed(reached), [2.0, 4.0, 7.0, 1, 1, 0, 2, 1])
        self.assertEqual(facets.STOPS, ("overlap", "squeezed", "stretched", "facets", "nothing"))
        with self.assertRaises(ValueError):
            facets.summed([])


class BentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pair = joint(TILT, PLACE)
        front, hind = bones(axes=TILT, centre=PLACE)
        self.shapes = {"front": (front, None), "hind": (hind, None)}
        self.both = facets.sought(self.pair, self.shapes)

    def wanted(self, name: str) -> list[float]:
        """Where the made-up facets stop each of a side's eight runs."""
        return [last_step(stops_at(name, strain, wider)) for wider, _, strain in bend.runs()]

    def test_a_joint_with_a_pair_on_both_sides_has_sixteen_runs_and_each_stops_where_its_closed_form_puts_it(self) -> None:
        rows = facets.bent(self.pair, self.both, clear())
        for name in facets.BENDS:
            with self.subTest(way=name):
                wanted = self.wanted(name)
                self.assertEqual(rows["reach"][name], [min(wanted), float(np.mean(wanted)), max(wanted), 0, 0, 0, 16, 0])
                self.assertEqual(rows["with_chevrons"][name], rows["reach"][name])
                # The facets alone are run with each gap and each strain: the allowance for an overlap has no part.
                alone = [last_step(stops_at(name, strain, wider)) for wider in bend.SPACINGS for strain in bend.STRAINS]
                self.assertEqual(rows["facets_alone"][name], [min(alone), float(np.mean(alone)), max(alone), 0])
                self.assertEqual(rows["by_side"][name], [float(np.mean(wanted))] * 2)
                # A wider gap leaves less overlap at rest, and the same share of less is passed sooner.
                self.assertLess(stops_at(name, 0.5, 0.1), stops_at(name, 0.5, -0.1))

    def test_facets_that_stop_nothing_in_the_steps_given_are_counted_at_the_last_step(self) -> None:
        # Four steps, two degrees: the made-up facets let every run go further than that.
        short = {name: {wider: (swept(count=4), swept(count=4)) for wider in bend.SPACINGS} for name in facets.BENDS}
        rows = facets.bent(self.pair, self.both, short)
        last = 4 * bend.STEP
        for name in facets.BENDS:
            with self.subTest(way=name):
                self.assertGreater(min(self.wanted(name)), last)
                self.assertEqual(rows["facets_alone"][name], [last, last, last, 8])
                self.assertEqual(rows["reach"][name], [last, last, last, 0, 0, 0, 0, 16])

    def test_a_joint_with_a_pair_on_one_side_has_eight_runs(self) -> None:
        front, hind = bones(sides=(-1,), axes=TILT, centre=PLACE)
        one = facets.sought(self.pair, {"front": (front, None), "hind": (hind, None)})
        rows = facets.bent(self.pair, one, clear())
        for name in facets.BENDS:
            wanted = self.wanted(name)
            self.assertEqual(rows["reach"][name], [min(wanted), float(np.mean(wanted)), max(wanted), 0, 0, 0, 8, 0])
            self.assertEqual(rows["by_side"][name], [float(np.mean(wanted)), None])

    def test_marks_that_overlap_by_less_than_a_gap_is_widened_by_are_refused(self) -> None:
        # Three millimetres of overlap, and the wider gap draws the marks four apart.
        front, hind = bones(axes=TILT, centre=PLACE, back=0.027)
        self.assertIsNone(facets.marks(front, hind, PLACE, TILT, GAP, HIGH, -1))
        barely = facets.marks(front, hind, PLACE, TILT, GAP, HIGH, -1, least=0.0)
        assert barely is not None
        self.assertAlmostEqual(facets.lap(barely, TILT), 0.003)
        with self.assertRaisesRegex(ValueError, "they are not a pair"):
            facets.bent(self.pair, {"left": barely, "right": None}, clear())
        self.assertLess(bend.SPACINGS[1], facets.LEAST)
        self.assertLess(bend.SPACINGS[1], min(facets.TRIED["least"]))

    def test_a_joint_with_no_pair_keeps_the_answer_of_the_other_two_limits(self) -> None:
        turns = clear()
        squeeze = [0.0] + [0.6] * COUNT
        turns["down"] = {wider: (swept(squeeze=squeeze), swept([0.0] + [0.01] * COUNT, squeeze=squeeze)) for wider in bend.SPACINGS}
        rows = facets.bent(self.pair, {"left": None, "right": None}, turns)
        self.assertEqual(rows["reach"]["down"], [0.0, 0.0, 0.0, 0, 8, 0, 0, 0])
        self.assertEqual(rows["with_chevrons"]["down"], [0.0, 0.0, 0.0, 8, 0, 0, 0, 0])
        self.assertEqual(rows["reach"]["up"], [bend.CAP, bend.CAP, bend.CAP, 0, 0, 0, 0, 8])
        self.assertEqual(rows["facets_alone"], {"down": None, "up": None})
        self.assertEqual(rows["by_side"], {"down": [None, None], "up": [None, None]})

    def test_the_two_sides_are_run_apart_and_need_not_agree(self) -> None:
        # The right side's bar reaches a centimetre further forward: more overlap, and further to go before a share of it is lost.
        front, hind = bones(axes=TILT, centre=PLACE)
        _, longer = bones(sides=(1,), reach=REACH + EVERY, axes=TILT, centre=PLACE)
        left = facets.sought(self.pair, {"front": (front, None), "hind": (hind, None)})["left"]
        right = facets.sought(self.pair, {"front": (front, None), "hind": (longer, None)})["right"]
        rows = facets.bent(self.pair, {"left": left, "right": right}, clear())
        for name in facets.BENDS:
            near = self.wanted(name)
            far = [last_step(stops_at(name, strain, wider, reach=REACH + EVERY)) for wider, _, strain in bend.runs()]
            self.assertEqual(rows["by_side"][name], [float(np.mean(near)), float(np.mean(far))])
            self.assertEqual(rows["reach"][name][:3], [min(near), float(np.mean(near + far)), max(far)])
            self.assertLess(rows["by_side"][name][0], rows["by_side"][name][1])

    def test_a_chevron_that_meets_the_bone_in_front_stops_a_bend_the_facets_would_allow(self) -> None:
        turns = clear()
        # With the chevron counted the overlap passes its allowance at the third step, well before the facets have slid too far.
        hung = swept([0.0, 0.0, 0.0] + [0.02] * (COUNT - 2))
        turns["down"] = {wider: (swept(), hung) for wider in bend.SPACINGS}
        rows = facets.bent(self.pair, self.both, turns)
        self.assertEqual(rows["with_chevrons"]["down"], [1.0, 1.0, 1.0, 16, 0, 0, 0, 0])
        self.assertEqual(rows["reach"]["down"][3:], [0, 0, 0, 16, 0])
        self.assertEqual(rows["with_chevrons"]["up"], rows["reach"]["up"])

    def test_the_centre_goes_half_the_way_with_the_bone_when_the_gap_is_changed(self) -> None:
        # Left where it was, the centre would put every run's stop elsewhere.
        rows = facets.bent(self.pair, self.both, clear())
        left = facets.bent(self.pair, self.both, clear(), midway=0.0)
        self.assertNotEqual(left["reach"]["down"][:3], rows["reach"]["down"][:3])

    def test_a_row_at_rest_gives_each_side_its_overlap_its_corners_and_its_two_marks(self) -> None:
        front, hind = bones(sides=(1,), axes=TILT, centre=PLACE)
        found_ = facets.sought(self.pair, {"front": (front, None), "hind": (hind, None)})
        left, right = facets.rested(self.pair, found_)
        self.assertIsNone(left)
        assert right is not None and found_["right"] is not None
        self.assertAlmostEqual(right[0], REACH - BACK)
        self.assertEqual(right[1], 12)
        np.testing.assert_allclose(right[2:5], found_["right"].tip)
        np.testing.assert_allclose(right[5:8], found_["right"].rear)
        self.assertEqual(len(right), 8)


def eight(mean: float, counts: tuple[int, int, int, int, int] = (0, 0, 0, 16, 0)) -> list[float]:
    """A row of a bend: least, mean, greatest and what stopped its runs."""
    return [mean - 1.0, mean, mean + 2.0, *counts]


def made_up_rows() -> tuple[list[list[list[float] | None]], dict[str, dict[str, list]], dict[str, dict[str, list[list[float]]]], list[float]]:
    """Four joints: a pair on both sides of two, on one side of the third, and on neither side of the fourth."""
    mark = [0.0] * 6
    rest: list[list[list[float] | None]] = [[[0.03, 12, *mark], [0.04, 9, *mark]], [[0.02, 5, *mark], [0.02, 7, *mark]], [None, [0.01, 3, *mark]], [None, None]]
    rows: dict[str, dict[str, list]] = {
        "reach": {
            "down": [eight(4.0), eight(6.0, (1, 3, 0, 12, 0)), eight(10.0, (0, 5, 0, 3, 0)), eight(20.0, (0, 8, 0, 0, 0))],
            "up": [eight(5.0), eight(5.0, (8, 8, 0, 0, 0)), eight(9.0, (0, 0, 0, 8, 0)), eight(30.0, (0, 0, 0, 0, 8))],
        },
        "with_chevrons": {
            "down": [eight(3.0, (16, 0, 0, 0, 0)), eight(6.0, (1, 3, 0, 12, 0)), eight(10.0, (0, 5, 0, 3, 0)), eight(15.0, (8, 0, 0, 0, 0))],
            "up": [eight(5.0), eight(5.0, (8, 8, 0, 0, 0)), eight(9.0, (0, 0, 0, 8, 0)), eight(30.0, (0, 0, 0, 0, 8))],
        },
        "facets_alone": {
            "down": [[3.0, 4.0, 6.0, 0], [5.0, 7.0, 9.0, 0], [10.0, 20.0, 45.0, 1], None],
            "up": [[4.0, 5.0, 7.0, 0], [6.0, 8.0, 9.0, 0], [9.0, 9.0, 9.0, 0], None],
        },
        "by_side": {"down": [[3.0, 5.0], [6.5, 5.5], [None, 10.0], [None, None]], "up": [[5.0, 5.0], [4.0, 6.0], [None, 9.0], [None, None]]},
    }
    before = {
        "reach": {"down": [eight(20.0), eight(6.0), eight(25.0), eight(20.0)], "up": [eight(12.0), eight(5.0), eight(9.5), eight(30.0)]},
        "with_chevrons": {"down": [eight(3.0), eight(6.0), eight(11.0), eight(15.0)], "up": [eight(12.0), eight(5.0), eight(9.5), eight(30.0)]},
    }
    return rest, rows, before, [0.04, 0.04, 0.04, 0.02]


class AlongTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rest, self.rows, self.before, self.gaps = made_up_rows()
        self.series = facets.along(self.rest, self.rows, self.before, self.gaps)

    def test_the_sides_found_are_counted_and_the_joints_without_are_named(self) -> None:
        self.assertEqual(self.series["joints"], 4)
        self.assertEqual(self.series["sides_found"], [2, 1, 1])
        self.assertEqual(self.series["one_found_at"], [3])
        self.assertEqual(self.series["none_found_at"], [4])
        # Sixteen runs where both sides have a pair, and eight where one has or none.
        self.assertEqual(self.series["runs"], 16 + 16 + 8 + 8)

    def test_the_least_and_the_greatest_overlap_at_rest_are_shares_of_their_joints_gaps(self) -> None:
        self.assertEqual(self.series["least_overlap_at_rest"], [0.25, 3])
        self.assertEqual(self.series["greatest_overlap_at_rest"], [1.0, 1])

    def test_the_rows_are_summed_along_the_tail_with_the_facets_and_without(self) -> None:
        self.assertEqual(self.series["reach_summed"]["down"], [36.0, 40.0, 48.0])
        self.assertEqual(self.series["reach_summed_before"]["down"], [67.0, 71.0, 79.0])
        self.assertEqual(self.series["reach_summed"]["up"], [45.0, 49.0, 57.0])
        self.assertEqual(self.series["with_chevrons_summed"]["down"], [30.0, 34.0, 42.0])
        self.assertEqual(self.series["with_chevrons_summed_before"]["down"], [31.0, 35.0, 43.0])
        self.assertEqual(self.series["facets_alone_summed"]["down"], [18.0, 31.0, 60.0])
        self.assertEqual(self.series["facets_alone_unstopped"], {"down": 1, "up": 0})

    def test_what_stopped_the_runs_is_counted_along_the_tail(self) -> None:
        self.assertEqual(self.series["reach_stopped_by"]["down"], [1, 16, 0, 31, 0])
        self.assertEqual(self.series["reach_stopped_by"]["up"], [8, 8, 0, 24, 8])
        self.assertEqual(self.series["with_chevrons_stopped_by"]["down"], [25, 8, 0, 15, 0])
        self.assertEqual(sum(self.series["reach_stopped_by"]["down"]), self.series["runs"])
        # The facets stop a joint where they stop more of its runs than anything else does: not where they tie.
        self.assertEqual(self.series["stopped_mostly_by_facets"], {"down": 2, "up": 2})

    def test_the_joints_are_set_beside_what_they_were_without_the_facets(self) -> None:
        self.assertEqual(self.series["median_reach"], {"down": 8.0, "up": 7.0})
        self.assertEqual(self.series["median_reach_before"], {"down": 20.0, "up": 10.75})
        self.assertEqual(self.series["least_reach"], {"down": [4.0, 1], "up": [5.0, 1]})
        self.assertEqual(self.series["greatest_reach"], {"down": [20.0, 4], "up": [30.0, 4]})
        self.assertEqual(self.series["fewer_degrees"], {"down": 2, "up": 2})
        self.assertEqual(self.series["most_taken_off"], {"down": [16.0, 1], "up": [7.0, 1]})

    def test_the_two_sides_are_set_beside_each_other_where_both_have_a_pair(self) -> None:
        self.assertEqual(self.series["sides_differ"]["down"], [1.5, 2.0, 1])
        self.assertEqual(self.series["sides_differ"]["up"], [1.0, 2.0, 2])
        # One side alone: that side where it has a pair, else the other, else the joint's own answer.
        self.assertEqual(self.series["summed_by_side"]["down"], [3.0 + 6.5 + 10.0 + 20.0, 5.0 + 5.5 + 10.0 + 20.0])
        self.assertEqual(self.series["summed_by_side"]["up"], [5.0 + 4.0 + 9.0 + 30.0, 5.0 + 6.0 + 9.0 + 30.0])

    def test_a_tail_with_no_pair_anywhere_has_no_overlap_or_sides_to_tell_of(self) -> None:
        rest: list[list[list[float] | None]] = [[None, None]]
        rows = {kind: {name: [table[3]] for name, table in tables.items()} for kind, tables in self.rows.items()}
        before = {kind: {name: [table[3]] for name, table in tables.items()} for kind, tables in self.before.items()}
        series = facets.along(rest, rows, before, [0.02])
        self.assertEqual(series["sides_found"], [0, 0, 1])
        self.assertIsNone(series["least_overlap_at_rest"])
        self.assertIsNone(series["sides_differ"]["down"])
        self.assertEqual(series["facets_alone_summed"]["down"], [0.0, 0.0, 0.0])
        self.assertEqual(series["reach_summed"], series["reach_summed_before"])

    def test_rows_that_do_not_cover_every_joint_are_refused(self) -> None:
        short = {kind: {name: table[:3] for name, table in tables.items()} for kind, tables in self.rows.items()}
        for wrong in ((self.rest, short, self.before, self.gaps), (self.rest, self.rows, self.before, self.gaps[:3]), ([], {}, {}, [])):
            with self.assertRaises(ValueError):
                facets.along(*wrong)


if __name__ == "__main__":
    unittest.main()
