"""The hide's sums on pictures and triangles small enough to work out by hand."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import hide

SQUARE = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]])
FACES = np.array([[0, 1, 2], [0, 2, 3]])


class Colours(unittest.TestCase):
    def test_colours_are_turned_into_light(self) -> None:
        # The ends stay, the middle grey of a picture is a fifth of the light, and the darkest run straight.
        found = hide.linear(np.array([0.0, 1.0, 0.5, 0.0323, 0.1]))
        np.testing.assert_allclose(found, [0.0, 1.0, 0.21404114, 0.0025, 0.01002283], atol=1e-7)

    def test_a_picture_is_read_from_its_lowest_row_and_its_edges_hold(self) -> None:
        picture = np.arange(12.0).reshape(2, 2, 3)
        where = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [1.0, 1.0], [-0.5, 2.0]])
        self.assertEqual(hide.looked_up(picture, where)[:, 0].tolist(), [0.0, 3.0, 6.0, 9.0, 6.0])

    def test_a_point_is_coloured_by_the_triangles_round_it_and_no_others(self) -> None:
        # The two triangles lie on the two halves of a picture, one black and one white, far apart on it.
        picture = np.zeros((4, 8, 3))
        picture[:, 4:] = 1.0
        laid = np.array([[[0.05, 0.1], [0.4, 0.1], [0.4, 0.9]], [[0.55, 0.1], [0.95, 0.9], [0.55, 0.9]]])
        total, weight = hide.round_points(5, FACES, SQUARE[FACES], laid, picture)
        self.assertEqual(weight[4], 0.0)
        np.testing.assert_allclose(weight.sum(), 24 * 4.0)
        found = total[:4, 0] / weight[:4]
        np.testing.assert_allclose(found[[1, 3]], [0.0, 1.0], atol=1e-12)
        self.assertTrue(0.2 < found[0] < 0.8 and 0.2 < found[2] < 0.8)

    def test_a_larger_triangle_counts_for_more(self) -> None:
        points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-3.0, 0.0, 0.0]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        picture = np.zeros((4, 8, 3))
        picture[:, 4:] = 1.0
        laid = np.array([[[0.1, 0.1], [0.4, 0.1], [0.1, 0.9]], [[0.6, 0.1], [0.9, 0.1], [0.6, 0.9]]])
        total, weight = hide.round_points(4, faces, points[faces], laid, picture, each=4000)
        self.assertAlmostEqual(total[0, 0] / weight[0], 0.75, delta=0.02)
        # And it is light that is added up, not what the picture keeps.
        total, weight = hide.round_points(4, faces, points[faces], laid, np.full((4, 8, 3), 0.5))
        np.testing.assert_allclose(total / weight[:, None], 0.21404114, atol=1e-7)

    def test_a_value_is_spread_to_the_neighbours_once_for_each_edge(self) -> None:
        found = hide.spread(np.array([4.0, 0.0, 0.0, 0.0]), FACES, 1)
        # The corners 0 and 2 share an edge of both triangles, which counts once.
        np.testing.assert_allclose(found, [1.0, 4 / 3, 1.0, 4 / 3])
        np.testing.assert_allclose(hide.spread(np.ones((4, 3)), FACES, 5), np.ones((4, 3)))
        self.assertEqual(hide.spread(np.array([4.0, 0.0, 0.0, 0.0]), FACES, 0).tolist(), [4.0, 0.0, 0.0, 0.0])


class Sizes(unittest.TestCase):
    def test_triangles_have_their_areas_flat_and_in_space(self) -> None:
        np.testing.assert_allclose(hide.areas(SQUARE[FACES]), [2.0, 2.0])
        np.testing.assert_allclose(hide.areas(SQUARE[FACES][:, :, :2]), [2.0, 2.0])
        leaning = np.array([[[1.0, 1.0], [4.0, 2.0], [2.0, 5.0]]])
        np.testing.assert_allclose(hide.areas(leaning), [5.5])
        np.testing.assert_allclose(hide.areas(np.dstack([leaning, np.zeros((1, 3))])), [5.5])

    def test_a_texel_is_as_wide_as_the_skin_it_covers(self) -> None:
        # Two metres of skin laid over half a picture of a hundred texels: fifty texels, four centimetres each.
        laid = SQUARE[FACES][:, :, :2] / 4
        np.testing.assert_allclose(hide.texel(SQUARE[FACES], laid, 100), [0.04, 0.04])
        self.assertEqual(hide.texel(SQUARE[FACES], laid * 0, 100).tolist(), [0.0, 0.0])

    def test_a_share_is_of_the_weight_and_not_of_the_count(self) -> None:
        values, by = np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 8.0])
        self.assertEqual([hide.at_share(values, by, share) for share in (0.05, 0.5, 0.95)], [1.0, 2.0, 3.0])
        self.assertEqual(hide.at_share(values, np.array([6.0, 1.0, 1.0]), 0.5), 3.0)

    def test_a_running_mean_takes_what_is_in_the_picture_alone(self) -> None:
        row = hide.boxed(np.array([[0.0, 3.0, 6.0, 9.0]]), 1)
        np.testing.assert_allclose(row, [[1.5, 3.0, 6.0, 7.5]])
        np.testing.assert_allclose(hide.boxed(np.array([[0.0], [3.0], [6.0], [9.0]]), 1), row.T)
        np.testing.assert_allclose(hide.boxed(np.ones((5, 7)), 2), np.ones((5, 7)))

    def marks(self, apart: float) -> np.ndarray:
        up, across = np.mgrid[0:400, 0:400]
        return np.asarray(0.5 + 0.2 * np.sin(2 * np.pi * across / apart) * np.sin(2 * np.pi * up / apart) + 0.005 * across)

    def test_marks_are_found_as_far_apart_as_they_are(self) -> None:
        painted = np.ones((400, 400), dtype=bool)
        for apart in (8.0, 16.0):
            found, which = hide.pattern(self.marks(apart), painted, np.array([[200.0, 200.0]]))
            self.assertEqual(which.tolist(), [0])
            # Waves crossing at a right angle run slantwise, closer by the root of two.
            self.assertAlmostEqual(found[0] * np.sqrt(2), apart, delta=0.05 * apart)

    def test_places_off_the_paint_or_at_the_edge_are_left_out(self) -> None:
        painted = np.ones((400, 400), dtype=bool)
        painted[:, 230:] = False
        found, which = hide.pattern(self.marks(12.0), painted, np.array([[20.0, 200.0], [200.0, 390.0], [200.0, 200.0], [150.0, 200.0]]))
        self.assertEqual((which.tolist(), len(found)), ([3], 1))
        # Nor is anything found where there are no marks at all.
        self.assertEqual(len(hide.pattern(np.full((400, 400), 0.5), np.ones((400, 400), dtype=bool), np.array([[200.0, 200.0]]))[0]), 0)


class Baring(unittest.TestCase):
    def test_the_scales_are_gone_behind_and_whole_ahead(self) -> None:
        found = hide.bared(np.array([-5.0, 1.0, 1.25, 1.5, 9.0]), np.zeros(5), 1.0, 0.5)
        np.testing.assert_allclose(found, [1.0, 1.0, 0.5, 0.0, 0.0], atol=1e-12)

    def test_a_part_that_keeps_its_own_keeps_it(self) -> None:
        np.testing.assert_allclose(hide.bared(np.zeros(4), np.array([0.0, 0.25, 1.0, 1.0 + 1e-9]), 1.0, 0.5), [1.0, 0.75, 0.0, 0.0], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "a width"):
            hide.bared(np.zeros(1), np.zeros(1), 1.0, 0.0)


if __name__ == "__main__":
    unittest.main()
