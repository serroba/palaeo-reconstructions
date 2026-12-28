"""Tests for what three footprints in a row say of how far apart the two feet's lines were."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import trackway


def lengths(step: float, apart: float) -> tuple[float, float, float]:
    """The two paces and the stride of three footprints set on two lines, each so far forward of the one before."""
    pace = math.hypot(step, apart)
    return pace, pace, 2 * step


class BesideTest(unittest.TestCase):
    def test_footprints_set_on_two_lines_are_found_as_far_apart_as_the_lines(self) -> None:
        for step, apart in ((1.7, 0.13), (1.0, 0.5), (0.6, 0.0), (2.0, 1e-3)):
            with self.subTest(step=step, apart=apart):
                self.assertAlmostEqual(trackway.beside(*lengths(step, apart)), apart, delta=1e-7)

    def test_paces_of_two_lengths_are_taken_as_they_are(self) -> None:
        # Footprints at (0, 0), (3, 4) and (9, 0): paces of 5 and of the root of 52, a stride of 9, and the middle one 4 from the line.
        self.assertAlmostEqual(trackway.beside(5.0, math.sqrt(52.0), 9.0), 4.0, places=12)
        self.assertAlmostEqual(trackway.beside(math.sqrt(52.0), 5.0, 9.0), 4.0, places=12)

    def test_the_unit_is_whatever_the_lengths_are_given_in(self) -> None:
        self.assertAlmostEqual(trackway.beside(174.0, 173.0, 346.0), 100 * trackway.beside(1.74, 1.73, 3.46), places=9)

    def test_three_footprints_in_one_line_lie_no_way_apart(self) -> None:
        self.assertEqual(trackway.beside(1.0, 2.0, 3.0), 0.0)
        self.assertAlmostEqual(trackway.angulation(1.0, 2.0, 3.0), 180.0, places=9)


class AngulationTest(unittest.TestCase):
    def test_the_angle_is_the_one_between_the_two_paces(self) -> None:
        for step, apart in ((1.7, 0.13), (1.0, 0.5), (1.0, 1.0)):
            with self.subTest(step=step, apart=apart):
                self.assertAlmostEqual(trackway.angulation(*lengths(step, apart)), 2 * math.degrees(math.atan2(step, apart)), places=7)
        # A right angle where the paces are 3 and 4 and the stride 5.
        self.assertAlmostEqual(trackway.angulation(3.0, 4.0, 5.0), 90.0, places=9)
        self.assertAlmostEqual(trackway.beside(3.0, 4.0, 5.0), 2.4, places=12)

    def test_feet_set_nearer_one_line_open_the_angle(self) -> None:
        angles = [trackway.angulation(*lengths(1.7, apart)) for apart in (0.6, 0.3, 0.1, 0.0)]
        self.assertEqual(angles, sorted(angles))
        self.assertAlmostEqual(angles[-1], 180.0, places=9)


class RefusedTest(unittest.TestCase):
    def test_lengths_that_are_the_sides_of_no_triangle_are_refused(self) -> None:
        for told in ((1.0, 1.0, 2.5), (1.0, 3.0, 1.5), (3.0, 1.0, 1.5)):
            for rule in (trackway.beside, trackway.angulation):
                with self.subTest(told=told, rule=rule.__name__), self.assertRaisesRegex(ValueError, "are the sides of no triangle"):
                    rule(*told)

    def test_a_length_of_nought_or_less_is_refused(self) -> None:
        for told in ((0.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 0.0)):
            for rule in (trackway.beside, trackway.angulation):
                with self.subTest(told=told, rule=rule.__name__), self.assertRaisesRegex(ValueError, "each more than nought"):
                    rule(*told)


if __name__ == "__main__":
    unittest.main()
