"""Protect the new lip attachment and retain v2 for reproducible comparisons."""

import math
import unittest

from tools.rex_v2 import margin as reference
from tools.rex_v3 import margin


class LipFitTests(unittest.TestCase):
    def test_mask_fades_only_at_root(self):
        for upper in (True, False):
            rest = margin(upper)
            self.assertEqual(rest["triangles"], reference(upper)["triangles"])
            alpha = [t[3] for t in rest["tint"]]
            for i in range(0, len(alpha), 29):
                row = alpha[i : i + 29]
                self.assertEqual(row, sorted(row))
                self.assertEqual(row[0], 0.25)
                self.assertEqual(row[-10:], [1] * 10)
            for shape in ("wide", "flex"):
                target = margin(upper, shape)
                for attr in ("uv", "tint", "triangles"):
                    self.assertEqual(target[attr], rest[attr])
                self.assertTrue(
                    all(math.isfinite(c) for p in target["points"] for c in p)
                )
                self.assertTrue(all(0 <= c <= 1 for uv in target["uv"] for c in uv))

    def test_lower_front_roots_stay_attached(self):
        roots = [
            margin(False, shape)["points"][100 * 29 : 269 * 29 : 29]
            for shape in ("rest", "flex", "wide")
        ]
        for shape in roots[1:]:
            for a, b in zip(roots[0], shape, strict=True):
                self.assertLess(math.dist(a, b), 1e-6)
