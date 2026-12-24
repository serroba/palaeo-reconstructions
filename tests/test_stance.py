"""Sign conventions that turn the paper's femur angles into hip poses."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/alligator_v7"), str(ROOT / "tools/alligator_v6")]
try:
    import numpy as np
    import stance
except ImportError:
    stance = None

# The standard's pelvis axes: toward the head, down, to the animal's left.
HEAD, DOWN, LEFT = np.eye(3) if stance else (None, None, None)


@unittest.skipUnless(stance, "needs NumPy and SciPy")
class StanceTest(unittest.TestCase):
    def knee(self, *angles):
        return stance.standard_rotation(*angles)[:, 0]

    def fold(self, *angles):
        return stance.standard_rotation(*angles)[:, 1]

    def test_zero_pose_points_a_right_femur_sideways_and_folds_the_knee_down(self):
        np.testing.assert_allclose(self.knee(0, 0, 0), -LEFT, atol=1e-12)
        np.testing.assert_allclose(self.fold(0, 0, 0), DOWN, atol=1e-12)

    def test_positive_retraction_swings_the_knee_toward_the_tail(self):
        np.testing.assert_allclose(self.knee(90, 0, 0), -HEAD, atol=1e-12)

    def test_negative_abduction_lowers_the_knee(self):
        np.testing.assert_allclose(self.knee(0, -90, 0), DOWN, atol=1e-12)
        self.assertGreater(self.knee(-30, -50, 0) @ DOWN, 0.7)

    def test_negative_rotation_swings_the_lower_leg_backward(self):
        np.testing.assert_allclose(self.fold(0, 0, -90), -HEAD, atol=1e-12)

    def test_angles_survive_the_change_of_axes(self):
        for angles in [(-58.5, -26.8, -11.5), (31.4, -45.0, -42.6), (7.0, 18.9, -92.0)]:
            back = stance.paper_angles(stance.standard_rotation(*angles))
            np.testing.assert_allclose(back, angles, atol=1e-9)

    def test_posing_with_the_scan_pose_leaves_the_femur_where_it_is(self):
        rng = np.random.default_rng(3)
        frames_ = {}
        for key in ("pelvis", "femur"):
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            m = np.eye(4)
            m[:3, :3] = q * np.sign(np.linalg.det(q))
            m[:3, 3] = rng.normal(size=3) * 20
            frames_[key] = m
        rel = np.linalg.inv(frames_["pelvis"]) @ frames_["femur"]
        same = stance.femur_transform(frames_, rel[:3, :3], rel[:3, 3])
        np.testing.assert_allclose(same, np.eye(4), atol=1e-9)

    def test_left_femur_is_the_right_one_half_a_loop_later_in_the_mirror(self):
        frames_ = {"pelvis": np.eye(4), "femur": np.eye(4)}
        table = np.linspace([-60, -25, -10], [30, -45, -40], 21)
        plane = {"reflection": stance.MIRROR_Y}
        hip = stance.hip_from(frames_, table, plane)
        turn, shift = hip(-1, 0.25)
        left = hip(1, 0.75)
        flip = stance.MIRROR_Y[:3, :3]
        np.testing.assert_allclose(left[0], flip @ turn @ flip, atol=1e-12)
        np.testing.assert_allclose(left[1], flip @ shift, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(left[0]), 1)


if __name__ == "__main__":
    unittest.main()
