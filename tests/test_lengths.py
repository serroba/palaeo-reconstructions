"""The lengths of a skeleton that a rigged model's lengths are fitted to.

The skeleton here is made up from boxes. No published dataset is needed to
run these tests and none of it is repeated.
"""

import importlib.util
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = all(importlib.util.find_spec(name) for name in ("numpy", "scipy"))
if HAVE:
    import numpy as np
    from bodyvolume import lengths, skeleton

NEEDS = "needs NumPy and SciPy"
CORNERS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
# The six faces of that box, each wound to face outward.
QUADS = [
    (1, 2, 4, 3),
    (5, 7, 8, 6),
    (1, 5, 6, 2),
    (3, 4, 8, 7),
    (1, 3, 7, 5),
    (2, 6, 8, 4),
]
# A made-up skeleton: name of each hull, its low corner and its size. X runs
# fore and aft with the head at +X, Y is up and the limbs are on +Z. A gap
# is left at the knee, the shank and the metatarsus overlap at the ankle,
# and the second toe is the shorter.
PARTS = (
    ("Torso", (0, 0, -1), (4, 2, 2)),
    ("Neck", (4, 1, -0.5), (1, 1, 1)),
    ("Head", (5, 1, -0.5), (2, 1, 1)),
    ("Tail", (-6, 1, -0.25), (6, 0.5, 0.5)),
    ("Thigh", (0.5, -1, 0.5), (0.5, 2, 0.5)),
    ("Shank", (0.5, -3.2, 0.5), (0.5, 2, 0.5)),
    ("MT", (0.5, -4, 0.5), (0.5, 1, 0.5)),
    ("PD1", (0.5, -5, 0.5), (0.2, 1, 0.2)),
    ("PD2", (0.5, -4.5, 0.9), (0.2, 0.5, 0.2)),
    ("UpperArm", (3.5, -1, 0.5), (0.25, 1, 0.25)),
    ("Forearm", (3.5, -1.5, 0.5), (0.25, 0.5, 0.25)),
    ("Wrist", (3.5, -1.7, 0.5), (0.1, 0.2, 0.1)),
    ("MD1", (3.5, -2, 0.5), (0.1, 0.3, 0.1)),
)


def animal(parts=PARTS, turned=False):
    """The regions of a made-up skeleton. `turned` faces it the other way along X."""
    text, first = [], 1
    for name, low, size in parts:
        if turned:
            low = (-(low[0] + size[0]), low[1], low[2])
        text.append(f"o {name}")
        text += [
            "v " + " ".join(f"{a + c * s:g}" for a, c, s in zip(low, corner, size, strict=True))
            for corner in CORNERS
        ]
        text += ["f " + " ".join(str(first + i - 1) for i in quad) for quad in QUADS]
        first += 8
    return skeleton.regions(skeleton.read_obj("\n".join(text) + "\n"))


@unittest.skipUnless(HAVE, NEEDS)
class LengthsTest(unittest.TestCase):
    def assertLengths(self, found, wanted):
        self.assertEqual(set(found), set(wanted))
        for name, value in wanted.items():
            self.assertAlmostEqual(found[name], value, places=9, msg=name)

    def test_a_limb_is_measured_from_joint_to_joint(self):
        found = lengths.measured(animal())
        self.assertEqual(found["faces"], "+x")
        self.assertLengths(
            found["lengths"],
            {
                # Top of the thigh to half way across the gap at the knee.
                "thigh": 2.1,
                # On to half way through the overlap at the ankle.
                "shank": 2.0,
                "metatarsus": 0.9,
                # The longer of the two toes.
                "toe": 1.0,
                "upper_arm": 1.0,
                "forearm": 0.5,
                # The wrist and the bone below it together.
                "hand": 0.5,
                "trunk": math.sqrt(2.875**2 + 1.0**2 + 0.125**2),
                "neck": 1.375,
                "tail": 6.75,
                "head_length": 2.0,
                "head_width": 1.0,
                "head_height": 1.0,
                "whole": 13.0,
            },
        )

    def test_the_parts_of_a_limb_add_up_to_its_whole(self):
        found = lengths.measured(animal())["lengths"]
        leg = sum(found[name] for name in ("thigh", "shank", "metatarsus", "toe"))
        self.assertAlmostEqual(leg, 6.0)
        arm = sum(found[name] for name in ("upper_arm", "forearm", "hand"))
        self.assertAlmostEqual(arm, 2.0)

    def test_each_joint_has_a_place(self):
        joints = lengths.measured(animal())["joints"]
        self.assertEqual(
            list(joints),
            [
                "hip", "knee", "ankle", "toe_base", "toe_tip",
                "shoulder", "elbow", "wrist", "finger_tip",
                "head_back", "snout", "tail_tip",
            ],
        )  # fmt: skip
        for name, wanted in (
            ("hip", (0.75, 1.0, 0.75)),
            ("knee", (0.75, -1.1, 0.75)),
            ("ankle", (0.75, -3.1, 0.75)),
            ("toe_base", (0.6, -4.0, 0.6)),
            ("toe_tip", (0.6, -5.0, 0.6)),
            ("shoulder", (3.625, 0.0, 0.625)),
            ("elbow", (3.625, -1.0, 0.625)),
            ("head_back", (5.0, 1.5, 0.0)),
            ("snout", (7.0, 1.5, 0.0)),
            ("tail_tip", (-6.0, 1.0, 0.0)),
        ):
            np.testing.assert_allclose(joints[name], wanted, atol=1e-9, err_msg=name)

    def test_widths_are_recorded_beside_the_lengths(self):
        self.assertLengths(
            lengths.measured(animal())["widths"],
            {"hip_apart": 1.5, "shoulder_apart": 1.25, "trunk_width": 2.0, "trunk_depth": 2.0},
        )

    def test_an_animal_facing_the_other_way_has_the_same_lengths(self):
        one, other = lengths.measured(animal()), lengths.measured(animal(turned=True))
        self.assertEqual(other["faces"], "-x")
        self.assertLengths(other["lengths"], one["lengths"])
        self.assertLengths(other["widths"], one["widths"])
        np.testing.assert_allclose(other["joints"]["snout"], (-7.0, 1.5, 0.0), atol=1e-9)

    def test_a_limb_that_does_not_hang_straight_is_refused(self):
        lying = tuple(
            (name, low, (2.0, 0.5, 0.5) if name == "Shank" else size)
            for name, low, size in PARTS
        )
        with self.assertRaisesRegex(ValueError, "Shank"):
            lengths.measured(animal(lying))

    def test_a_skeleton_without_a_shoulder_is_refused(self):
        armless = tuple(part for part in PARTS if part[0] not in ("Wrist", "MD1"))
        with self.assertRaisesRegex(ValueError, "shoulder"):
            lengths.measured(animal(armless))

    def test_every_hull_is_written_for_the_blender_step(self):
        found = lengths.hulls(animal())
        # One hull for each part: the two toes and the two hand bones stay apart.
        self.assertEqual(len(found), 2 * len(PARTS))
        self.assertIn("Pes.2.points", found)
        self.assertIn("Hand.2.faces", found)
        for name, array in found.items():
            if name.endswith(".points"):
                self.assertEqual(array.shape, (8, 3), name)
            else:
                self.assertEqual(array.shape, (12, 3), name)
        # Faces point outward: a box's enclosed volume comes out positive.
        corners, faces = found["Head.1.points"], found["Head.1.faces"]
        volume = sum(
            float(np.dot(corners[a], np.cross(corners[b], corners[c]))) for a, b, c in faces
        ) / 6
        self.assertAlmostEqual(volume, 2.0)


if __name__ == "__main__":
    unittest.main()
