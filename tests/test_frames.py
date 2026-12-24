"""Anatomical frames must recover a known plane and round-trip joint coordinates.

These need NumPy, SciPy and trimesh from tools/alligator/requirements.txt. CI
installs them and fails if a test skips. Without them the tests skip locally.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

NEEDS = ("numpy", "scipy", "trimesh")
READY = all(importlib.util.find_spec(n) for n in NEEDS)
if READY:
    import numpy as np
    from scipy.spatial.transform import Rotation

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/alligator_v6"))
    import frames


@unittest.skipUnless(READY, "needs " + ", ".join(NEEDS))
class FrameTests(unittest.TestCase):
    def bilateral(self, normal, offset):
        rng = np.random.default_rng(7)
        half = rng.normal(size=(2500, 3)) * [40, 12, 9] + [0, 20, 0]
        half = half[half @ normal - offset > 1]
        m = frames.reflection(normal, offset)
        return np.vstack([half, half @ m[:3, :3].T + m[:3, 3]])

    def test_reflection_is_its_own_inverse(self):
        m = frames.reflection([0.1, 0.9, 0.3], 2.5)
        np.testing.assert_allclose(m @ m, np.eye(4), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(m[:3, :3]), -1)

    def test_recovers_a_rolled_sagittal_plane(self):
        # A body rolled 9° and yawed 2° in its file, like a specimen in a scanner.
        normal = Rotation.from_euler("xz", [9, -2], degrees=True).apply([0, 1, 0])
        found = frames.sagittal_plane(self.bilateral(normal, 1.7))
        self.assertGreater(found["normal"] @ normal, 1 - 1e-9)
        self.assertAlmostEqual(found["offset"], 1.7, places=6)
        self.assertGreater(found["tilt_deg"], 9)
        self.assertLess(found["rms_after"], 1e-6)
        self.assertLess(found["slip"], 1e-6)
        self.assertGreater(found["rms_before"], 1)

    def test_asymmetry_is_reported_not_hidden(self):
        pts = self.bilateral(np.array([0.0, 1, 0]), 0)
        pts[: len(pts) // 2, 2] += 0.15 * pts[: len(pts) // 2, 0]
        found = frames.sagittal_plane(pts)
        self.assertGreater(found["rms_after"], 0.5)

    def test_frame_axes_are_right_handed_in_any_order(self):
        for order in ("xyz", "zxy", "xzy", "yxz", "zyx", "yzx"):
            m = frames.frame([1, 2, 3], [0, 0, 2], [1, 0.2, 0.4], order)
            self.assertAlmostEqual(np.linalg.det(m[:3, :3]), 1)
            np.testing.assert_allclose(m[:3, "xyz".index(order[0])], [0, 0, 1])
            np.testing.assert_allclose(m[:3, 3], [1, 2, 3])

    def test_joint_coordinates_round_trip(self):
        pelvis = frames.frame([5, -3, 2], [0.1, 1, 0.2], [1, 0, 0], "zxy")
        for angles in ([30, -20, 45], [-65, 12, -80], [0, 0, 0]):
            femur = frames.from_joint_coordinates(pelvis, angles, [1, -2, 0.5])
            got, shift = frames.joint_coordinates(pelvis, femur)
            np.testing.assert_allclose(got, angles, atol=1e-9)
            np.testing.assert_allclose(shift, [1, -2, 0.5], atol=1e-9)

    def test_first_rotation_is_about_the_proximal_axis(self):
        pelvis = frames.frame([0, 0, 0], [0, 1, 0], [1, 0, 0], "zxy")
        femur = frames.from_joint_coordinates(pelvis, [40, 0, 0], [0, 0, 0])
        np.testing.assert_allclose(femur[:3, 2], pelvis[:3, 2], atol=1e-12)
        moved = frames.rigid(pelvis, femur)
        np.testing.assert_allclose(moved[:3, :3] @ [0, 1, 0], [0, 1, 0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
