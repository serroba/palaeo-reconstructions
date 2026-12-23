import math
import unittest

from tools.rex_lips import margin


class MarginTests(unittest.TestCase):
    def test_topology_and_material(self):
        for upper in (True, False):
            rest = margin(upper)
            wide = margin(upper, 1)
            for key in ("uv", "tint", "triangles"):
                self.assertEqual(rest[key], wide[key])
            size = len(rest["points"])
            self.assertEqual(size, len(wide["points"]))
            self.assertEqual(size, len(rest["uv"]))
            self.assertEqual(size, len(rest["tint"]))
            self.assertTrue(all(0 <= c <= 1 for uv in rest["uv"] for c in uv))
            self.assertTrue(
                all(
                    len(set(t)) == 3 and min(t) >= 0 and max(t) < size
                    for t in rest["triangles"]
                )
            )
            for layer in (rest, wide):
                self.assertTrue(
                    all(math.isfinite(c) for v in layer["points"] for c in v)
                )

    def test_correctives_retract_away_from_the_opening(self):
        for upper in (True, False):
            rest = margin(upper)["points"]
            wide = margin(upper, 1)["points"]
            tip = [i for i, p in enumerate(rest) if p[1] > 155]
            self.assertTrue(tip)

            def edge(points, tip=tip, upper=upper):
                values = (points[i][2] for i in tip)
                return min(values) if upper else max(values)

            if upper:
                self.assertGreater(edge(wide), edge(rest))
            else:
                self.assertLess(edge(wide), edge(rest))
