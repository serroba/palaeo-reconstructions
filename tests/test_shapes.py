"""Sphere and cylinder fits recover shapes they were sampled from."""

import importlib.util
import sys
import unittest
from pathlib import Path

HAVE = all(importlib.util.find_spec(m) for m in ("numpy", "scipy", "trimesh"))
if HAVE:
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/alligator_v7"))
    import shapes


@unittest.skipUnless(HAVE, "needs numpy, scipy and trimesh")
class Shapes(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def unit(self, n):
        v = self.rng.normal(size=(n, 3))
        return v / np.linalg.norm(v, axis=1)[:, None]

    def test_sphere_from_a_cap(self):
        centre = np.array([3.0, -2.0, 5.0])
        cap = self.unit(4000)
        cap = cap[cap[:, 2] > 0.4]
        fit = shapes.fit_sphere(
            centre + 4.2 * cap + self.rng.normal(0, 0.01, cap.shape)
        )
        self.assertLess(np.linalg.norm(fit["centre"] - centre), 0.02)
        self.assertAlmostEqual(fit["radius"], 4.2, delta=0.02)
        self.assertLess(fit["rms"], 0.03)

    def test_cylinder_from_a_tilted_guess(self):
        axis = np.array([0.2, 0.9, -0.3])
        axis /= np.linalg.norm(axis)
        e1 = np.cross(axis, [0, 0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        a = self.rng.uniform(0, 2 * np.pi, 800)
        h = self.rng.uniform(-6, 6, 800)
        origin = np.array([10.0, 1.0, -4.0])
        p = (
            origin
            + np.outer(h, axis)
            + 3.1 * (np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2))
        )
        guess = axis + 0.25 * e1
        fit = shapes.fit_cylinder(p, guess)
        self.assertGreater(fit["axis"] @ axis, np.cos(np.radians(0.2)))
        self.assertAlmostEqual(fit["radius"], 3.1, delta=0.01)
        off = fit["centre"] - origin
        self.assertLess(np.linalg.norm(off - (off @ axis) * axis), 0.02)
        self.assertLess(abs(off @ axis), 0.5)

    def test_cylinder_ignores_a_stray_patch(self):
        a = self.rng.uniform(0, 2 * np.pi, 600)
        h = self.rng.uniform(-5, 5, 600)
        p = np.c_[h, 2.0 * np.cos(a), 2.0 * np.sin(a)]
        stray = np.c_[
            self.rng.uniform(-5, 5, 40), np.full(40, 6.0), self.rng.uniform(-1, 1, 40)
        ]
        fit = shapes.fit_cylinder(np.vstack([p, stray]), [1.0, 0.05, 0])
        self.assertAlmostEqual(fit["radius"], 2.0, delta=0.1)

    def test_socket_selects_only_surface_that_faces_in(self):
        centre = np.array([1.0, 2.0, 3.0])
        inner = self.unit(3000)
        inner = inner[inner[:, 0] < 0.2]
        vertices = np.vstack([centre + 5 * inner, centre + 6 * inner])
        normals = np.vstack([-inner, inner])
        fit = shapes.fit_socket(
            vertices, normals, centre + [0.8, 0, 0], 7.0, 0.3, rounds=4
        )
        self.assertLess(np.linalg.norm(fit["centre"] - centre), 0.05)
        self.assertAlmostEqual(fit["radius"], 5.0, delta=0.05)
        self.assertEqual(int(fit["mask"].sum()), len(inner))


if __name__ == "__main__":
    unittest.main()
