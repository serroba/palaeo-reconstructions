"""Motion checks for v2. The visual comparison still needs human review."""

import math
import unittest

from tools.rex_v2 import margin


class MotionTests(unittest.TestCase):
    def test_same_material_and_vertex_order(self):
        for upper in (True, False):
            base = margin(upper)
            for name in ("wide", "flex"):
                target = margin(upper, name)
                for k in ("triangles", "uv", "tint"):
                    self.assertEqual(target[k], base[k])
                self.assertTrue(all(0 <= c <= 1 for pair in target["uv"] for c in pair))
                self.assertEqual(len(base["points"]), len(target["points"]))
                self.assertTrue(
                    all(math.isfinite(v) for p in target["points"] for v in p)
                )

    def test_flex_reduces_front_gap_with_fixed_roots(self):
        for upper in (True, False):
            base = margin(upper)["points"]
            flex = margin(upper, "flex")["points"]
            self.assertEqual(base[::29], flex[::29])
            for a, b in zip(base[27::29], flex[27::29], strict=True):
                if a[1] > 150:
                    self.assertGreater((a[2] - b[2]) * (1 if upper else -1), 1)
            self.assertTrue(any(a[1] > 150 for a in base[27::29]))
