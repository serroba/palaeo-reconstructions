"""Tests for the second by-direction study: several scanned animals read from one record.

The animals here are boxes and tubes whose answers are known, in made-up
archives. The last class checks the numbers and pictures the review holds.
"""

import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# Only a missing library skips these tests. A fault in the project's own
# modules must fail, so nothing here hides an ImportError.
HAVE = all(importlib.util.find_spec(name) for name in ("numpy", "scipy"))
if HAVE:
    import numpy as np
    from bodyvolume import direction, direction_chart, direction_scans, envelope
    from bodyvolume.estimate import Animal

NEEDS = "needs NumPy and SciPy"
FIRST = ROOT / "docs" / "body-volume" / "direction-v1"
REVIEW = ROOT / "docs" / "body-volume" / "direction-v2"
BOX = (
    (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
    (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
)  # fmt: skip


def box(low, high):
    """The corners and triangles of a box between two corners."""
    corners = [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    return np.array(corners, dtype=float), np.array(BOX, dtype=np.int64)


def obj(surface):
    points, faces = surface
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in points]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    return "\n".join(lines) + "\n"


def oval(half_wide, half_tall, lean, low=0.0, high=10.0, rings=41, round_=96):
    """The points and triangles of an oval tube along the second axis that leans over by `lean` degrees all its length."""
    turn = math.radians(lean)
    points = []
    for ring in range(rings):
        along = low + (high - low) * ring / (rings - 1)
        for step in range(round_):
            angle = 2 * math.pi * step / round_
            x, z = half_wide * math.cos(angle), half_tall * math.sin(angle)
            points.append((x * math.cos(turn) - z * math.sin(turn), along, x * math.sin(turn) + z * math.cos(turn)))
    faces = []
    for ring in range(rings - 1):
        for step in range(round_):
            a, b = ring * round_ + step, ring * round_ + (step + 1) % round_
            faces.extend(((a, b, b + round_), (a, b + round_, a + round_)))
    return np.array(points), np.array(faces, dtype=np.int64)


def bird(folder):
    """A made-up scan of a deep-bodied animal, and the record that describes it.

    Its length runs along x towards a head at -x, its up is +z and its
    right is therefore +y. The trunk's bones are deeper than they are
    wide. Its skin comes in two closed pieces. Its head and its limbs are
    known only as skins, and the limbs are the left ones.
    """
    files = {
        "Bird/ConvexHulls/Body_hull.obj": obj(box((0, -1, -2), (10, 1, 2))),
        "Bird/BodyVolumes/Front_Skin.obj": obj(box((0, -1.5, -2.5), (6, 1.5, 3))),
        "Bird/BodyVolumes/Back_Skin.obj": obj(box((6, -1.5, -2.5), (10, 1.5, 3))),
        "Bird/BodyVolumes/Head_Skin.obj": obj(box((-3, -0.5, 0), (-1, 0.5, 1))),
        "Bird/BodyVolumes/LeftLeg_Skin.obj": obj(box((4, -2.5, -5), (5, -1.5, -2))),
        "Bird/BodyVolumes/LeftWing_Skin.obj": obj(box((1, -4, 0), (3, -1.5, 1))),
    }
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as made:
        for name, text in files.items():
            made.writestr(name, text)
    path = Path(folder) / "Bird.zip"
    path.write_bytes(data.getvalue())
    scan = direction.Scan(
        key="bird",
        label="Made-up bird",
        archive="Bird.zip",
        sha256=hashlib.sha256(data.getvalue()).hexdigest(),
        table="Avis_ficta",
        trunk="Bird/ConvexHulls/Body_hull.obj",
        head=("Bird/BodyVolumes/Head_Skin.obj",),
        side=("Bird/BodyVolumes/LeftLeg_Skin.obj", "Bird/BodyVolumes/LeftWing_Skin.obj"),
        side_is_right=False,
        parts=(
            direction.Part(
                "Torso",
                ("Bird/ConvexHulls/Body_hull.obj",),
                ("Bird/BodyVolumes/Front_Skin.obj", "Bird/BodyVolumes/Back_Skin.obj"),
            ),
        ),
    )
    return path, scan


@unittest.skipUnless(HAVE, NEEDS)
class Records(unittest.TestCase):
    def test_every_animal_is_described_once_and_names_its_files(self):
        self.assertEqual(list(direction.SCANS), ["alligator", "caiman", "chicken"])
        for key, scan in direction.SCANS.items():
            self.assertEqual(scan.key, key)
            self.assertEqual(len(scan.sha256), 64, key)
            folder = scan.archive.removesuffix(".zip")
            names = [scan.trunk, *scan.head, *scan.side]
            for part in scan.parts:
                names += [*part.hulls, *part.skins]
                self.assertTrue(all("/ConvexHulls/" in name for name in part.hulls), key)
                self.assertTrue(all("/BodyVolumes/" in name for name in part.skins), key)
            self.assertTrue(all(name.startswith(folder + "/") and name.endswith(".obj") for name in names), key)

    def test_the_alligator_is_described_as_the_first_study_read_it(self):
        scan = direction.ALLIGATOR
        self.assertEqual(scan.sha256, direction.ALLIGATOR_SHA256)
        self.assertEqual([part.name for part in scan.parts], ["Neck", "Torso", "Tail"])
        tail = scan.parts[2]
        self.assertEqual((tail.hull_unit, tail.placed), (1000.0, False))
        self.assertEqual(len(tail.hulls), 2)

    def test_the_caimans_tail_is_nine_hulls_where_the_scan_has_them(self):
        tail = direction.CAIMAN.parts[2]
        self.assertEqual(len(tail.hulls), 9)
        self.assertTrue(tail.placed)
        self.assertFalse(direction.CAIMAN.side_is_right)

    def test_the_chickens_trunk_is_one_hull_and_two_skins(self):
        (trunk,) = direction.CHICKEN.parts
        self.assertEqual((len(trunk.hulls), len(trunk.skins)), (1, 2))
        self.assertTrue(all("/BodyVolumes/" in name for name in (*direction.CHICKEN.head, *direction.CHICKEN.side)))


@unittest.skipUnless(HAVE, NEEDS)
class Gathered(unittest.TestCase):
    def test_two_surfaces_are_one_with_their_triangles_renumbered(self):
        first, second = box((0, 0, 0), (1, 1, 1)), box((1, 0, 0), (3, 1, 1))
        points, faces = direction.gathered([first, second])
        self.assertEqual((len(points), len(faces)), (16, 24))
        self.assertEqual(int(faces[:12].max()), 7)
        self.assertEqual((int(faces[12:].min()), int(faces[12:].max())), (8, 15))
        np.testing.assert_allclose(points[faces[12:]], second[0][second[1]])


@unittest.skipUnless(HAVE, NEEDS)
class BodyAxes(unittest.TestCase):
    def test_a_deep_body_is_not_taken_to_be_widest_across(self):
        # Ten long, two wide and four deep: the second widest way is from back to belly.
        trunk = box((0, -1, -2), (10, 1, 2))[0]
        head, limbs = np.array([-2.0, 0.0, 0.5]), np.array([4.0, 3.0, -2.5])
        fore, across, up = direction.body_axes(trunk, head, limbs, side_is_right=True)
        np.testing.assert_allclose(fore, [-1, 0, 0], atol=1e-9)
        np.testing.assert_allclose(across, [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(up, [0, 0, 1], atol=1e-9)

    def test_limbs_of_the_left_side_point_away_from_the_right(self):
        trunk = box((0, -1, -2), (10, 1, 2))[0]
        head, limbs = np.array([-2.0, 0.0, 0.5]), np.array([4.0, -3.0, -2.5])
        _, across, up = direction.body_axes(trunk, head, limbs, side_is_right=False)
        np.testing.assert_allclose(across, [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(up, [0, 0, 1], atol=1e-9)

    def test_a_flat_body_keeps_its_second_widest_way(self):
        trunk = box((0, -3, -1), (10, 3, 1))[0]
        fore, across, up = direction.body_axes(trunk, np.array([12.0, 0, 0]), np.array([5.0, 5.0, -1.0]), side_is_right=True)
        np.testing.assert_allclose(fore, [1, 0, 0], atol=1e-9)
        np.testing.assert_allclose(across, [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(up, [0, 0, -1], atol=1e-9)


@unittest.skipUnless(HAVE, NEEDS)
class Stood(unittest.TestCase):
    """Bones that lie in their skin are turned with it, about the hull's middle."""

    def slabs(self, lean, lift=0.0):
        bones = oval(0.5, 1.0, lean)[0]
        points, faces = oval(1.0, 3.0, lean)
        turn = math.radians(lean)
        # Lifted along its own upright, so that the skin hangs higher above the bones than below them.
        points = points + lift * np.array([-math.sin(turn), 0.0, math.cos(turn)])
        return direction.cuts([envelope.solid(bones)], direction.mesh(points, faces), True)

    def test_an_animal_that_lies_over_is_measured_as_if_it_stood(self):
        lying, upright = self.slabs(25.0, 0.5), self.slabs(0.0, 0.5)
        self.assertNotAlmostEqual(direction.middles(lying, True)["wide"], 2.0, delta=0.1)
        found = direction.middles(direction.stood(lying), True)
        wanted = direction.middles(upright, True)
        self.assertAlmostEqual(wanted["above"], 3.5, delta=0.02)
        self.assertAlmostEqual(wanted["below"], 2.5, delta=0.02)
        for kind, value in wanted.items():
            self.assertAlmostEqual(found[kind], value, delta=0.03, msg=kind)

    def test_how_far_each_slab_was_turned_is_kept_and_an_upright_one_is_left(self):
        turned = [slab for slab in direction.stood(self.slabs(25.0)) if slab is not None]
        self.assertEqual(len(turned), direction.SLABS)
        # The line is followed from the body's end, and moves no more than the window from one slab to the next.
        self.assertAlmostEqual(abs(turned[-1].skin_lean), direction.WINDOW, delta=1.0)
        for slab in turned[:-1]:
            self.assertAlmostEqual(abs(slab.skin_lean), 25.0, delta=1.0)
            self.assertEqual(slab.skin_lean, slab.hull_lean)
        for slab in direction.stood(self.slabs(0.0)):
            self.assertAlmostEqual(slab.skin_lean, 0.0, delta=1.0)

    def test_a_slab_that_could_not_be_measured_stays_empty(self):
        found = self.slabs(10.0)
        found[3] = None
        again = direction.stood(found)
        self.assertIsNone(again[3])
        self.assertEqual(sum(slab is not None for slab in again), direction.SLABS - 1)

    def test_the_middle_values_leave_out_what_a_skin_by_itself_cannot_say(self):
        found = self.slabs(0.0)
        self.assertEqual(sorted(direction.middles(found, True)), ["above", "below", "tall", "wide"])
        self.assertEqual(sorted(direction.middles(found, False)), ["tall", "wide"])


@unittest.skipUnless(HAVE, NEEDS)
class MadeUpScans(unittest.TestCase):
    def table(self):
        return types.SimpleNamespace(animals=[Animal("Avis_ficta", "bird", {"Torso": 80e-9}, {"Torso": 165e-9})])

    def test_a_skin_in_two_pieces_is_cut_as_one_and_told_from_skins_which_way_it_faces(self):
        with tempfile.TemporaryDirectory() as folder:
            path, scan = bird(folder)
            found = direction.scanned(path, scan, self.table(), Path(folder) / "work", tried=True)
        np.testing.assert_allclose(found["axes_in_the_scan"]["along"], [-1, 0, 0], atol=1e-9)
        np.testing.assert_allclose(found["axes_in_the_scan"]["across"], [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(found["axes_in_the_scan"]["up"], [0, 0, 1], atol=1e-9)
        trunk = found["regions"]["Torso"]
        self.assertEqual(trunk["slabs"], 20)
        for kind, value in (("wide", 1.5), ("tall", 5.5 / 4), ("above", 1.5), ("below", 1.25)):
            self.assertAlmostEqual(trunk[kind]["median"], value, places=6, msg=kind)
            self.assertAlmostEqual(trunk[kind]["least"], value, places=6, msg=kind)
            self.assertAlmostEqual(trunk["in_finer_slabs"][kind], value, places=6, msg=kind)
            self.assertAlmostEqual(trunk["stood_upright"][kind], value, places=6, msg=kind)
        self.assertEqual(trunk["in_finer_slabs"]["slabs"], direction.FINER)
        self.assertAlmostEqual(trunk["stood_upright"]["most_lean_deg"], 0.0, delta=1.0)
        check = found["checks"]["Torso"]
        self.assertAlmostEqual(check["hull_m3"], 80e-9, places=15)
        self.assertAlmostEqual(check["skin_m3"], 165e-9, places=15)
        self.assertAlmostEqual(check["published_ratio"], 165 / 80)

    def test_an_archive_that_is_not_the_one_described_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path, scan = bird(folder)
            with self.assertRaises(ValueError):
                direction.scanned(path, direction.CHICKEN)
            with self.assertRaises(ValueError):
                direction.scanned(path, scan, types.SimpleNamespace(animals=[]))
            plain = direction.scanned(path, scan)
        self.assertNotIn("in_finer_slabs", plain["regions"]["Torso"])
        self.assertNotIn("published_hull_m3", plain["checks"]["Torso"])

    def results(self, folder):
        path, scan = bird(folder)
        found = direction.scanned(path, scan, self.table(), tried=True)
        other = json.loads(json.dumps(found))
        other["regions"]["Torso"]["wide"]["median"] = 1.25
        other["regions"]["Tail"] = {"wide": {"median": 2.0}, "tall": {"median": 3.0}}
        return {
            "scans": {
                "alligator": {"label": "one", **found},
                "caiman": {"label": "two", **other},
            }
        }

    def test_what_the_animals_show_together_is_their_least_and_most(self):
        with tempfile.TemporaryDirectory() as folder:
            both = direction_scans.together(self.results(folder)["scans"])
        self.assertEqual(sorted(both), ["Tail", "Torso"])
        self.assertEqual(both["Torso"]["wide"], {"least": 1.25, "most": 1.5, "animals": ["caiman", "alligator"]})
        self.assertEqual(both["Torso"]["below"]["animals"], ["alligator", "caiman"])
        self.assertEqual(both["Tail"]["tall"], {"least": 3.0, "most": 3.0, "animals": ["caiman"]})
        self.assertNotIn("above", both["Tail"])

    def test_the_fossil_is_copied_from_the_first_study_and_not_measured_again(self):
        animals, source = direction_scans.beside(FIRST / "results.json")
        saved = json.loads((FIRST / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(list(animals), ["original", "knees"])
        self.assertEqual(source["sha256"], hashlib.sha256((FIRST / "results.json").read_bytes()).hexdigest())
        for key, animal in animals.items():
            for name, found in animal["regions"].items():
                self.assertEqual(found["wide"], saved["animals"][key]["regions"][name]["wide"])
                self.assertEqual(found["outlines"], saved["animals"][key]["regions"][name]["outlines"])
                self.assertNotIn("by_slab", found)

    def test_the_second_studys_pictures_draw_four_animals_and_leave_out_what_one_lacks(self):
        with tempfile.TemporaryDirectory() as folder:
            path, scan = bird(folder)
            found = direction.scanned(path, scan, tried=True)
        results = {"scans": {key: {"label": key, **found} for key in ("alligator", "caiman", "chicken")}}
        results["animals"], _ = direction_scans.beside(FIRST / "results.json")
        drawn = direction_chart.figures_of_scans(direction.rounded(results))
        self.assertEqual(sorted(drawn), ["by-direction.svg", "cross-sections.svg"])
        for name, text in drawn.items():
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("svg"), name)
            for label in ("American alligator", "Spectacled caiman", "Chicken", "eighth refit"):
                self.assertIn(label, text, name)
            self.assertNotIn("as the artist made it", text, name)
        # The made-up scans have a trunk only: four animals in its four rows, the refit alone in the other eight.
        self.assertEqual(drawn["by-direction.svg"].count('stroke-linecap="round"'), 4 * 4 + 8)
        # A hull and a skin in three slabs: four animals' trunks, and the refit's neck and tail.
        self.assertEqual(drawn["cross-sections.svg"].count('stroke-linejoin="round"'), 3 * (4 + 2))

    def test_four_animals_keep_apart_by_marker_as_well_as_colour(self):
        keys = [entry[0] for entry in direction_chart.SCAN_SERIES]
        self.assertEqual(keys, ["alligator", "caiman", "chicken", "knees"])
        self.assertEqual(len({entry[2] for entry in direction_chart.SCAN_SERIES}), 4)
        self.assertEqual(len({entry[3] for entry in direction_chart.SCAN_SERIES}), 4)
        first = {entry[0]: entry[2:] for entry in direction_chart.SERIES}
        for key, _, colour, shape in direction_chart.SCAN_SERIES:
            if key in first:
                self.assertEqual((colour, shape), first[key], key)
        for shape in ("circle", "square", "triangle", "diamond"):
            ET.fromstring(direction_chart.marker(shape, 10, 10, "#000000"))

    def test_the_whole_study_is_built_from_archives_and_saved_numbers(self):
        with tempfile.TemporaryDirectory() as folder:
            path, scan = bird(folder)
            known = dict(direction.SCANS)
            direction.SCANS["bird"] = scan
            try:
                results = direction_scans.build({"bird": path}, None, FIRST / "results.json", Path(folder) / "work")
            finally:
                direction.SCANS.clear()
                direction.SCANS.update(known)
        self.assertEqual(list(results["scans"]), ["bird"])
        self.assertEqual(results["scans"]["bird"]["label"], "Made-up bird")
        self.assertIsNone(results["scans"]["bird"]["group"])
        self.assertEqual(results["together"]["Torso"]["wide"]["animals"], ["bird"])
        self.assertEqual(list(results["animals"]), ["original", "knees"])
        self.assertNotIn("tables_sha256", results)
        self.assertEqual(direction.differences(results, json.loads(direction.dump(results))), [])


@unittest.skipUnless(HAVE, NEEDS)
class Saved(unittest.TestCase):
    """The numbers and pictures the second review holds."""

    @classmethod
    def setUpClass(cls):
        cls.results = json.loads((REVIEW / "results.json").read_text(encoding="utf-8"))
        cls.first = json.loads((FIRST / "results.json").read_text(encoding="utf-8"))

    def test_the_pictures_are_the_saved_numbers_drawn_again(self):
        for name, drawn in direction_chart.figures_of_scans(self.results).items():
            self.assertEqual((REVIEW / name).read_text(encoding="utf-8"), drawn, name)

    def test_every_scan_was_read_as_its_authors_measured_it(self):
        self.assertEqual(list(self.results["scans"]), ["alligator", "caiman", "chicken"])
        for key, scan in self.results["scans"].items():
            self.assertEqual(scan["archive_sha256"], direction.SCANS[key].sha256)
            for name, check in scan["checks"].items():
                self.assertAlmostEqual(check["skin_m3"] / check["published_skin_m3"], 1.0, delta=0.001, msg=f"{key} {name}")
                # The paper's alligator tail is one hull over two that together hold less.
                held = "one_hull_m3" if (key, name) == ("alligator", "Tail") else "hull_m3"
                self.assertAlmostEqual(check[held] / check["published_hull_m3"], 1.0, delta=0.001, msg=f"{key} {name}")
        self.assertEqual([scan["group"] for scan in self.results["scans"].values()], ["crocodilian", "crocodilian", "bird"])

    def test_the_alligator_is_as_the_first_study_measured_it(self):
        again, before = self.results["scans"]["alligator"], self.first["alligator"]
        self.assertEqual(again["axes_in_the_scan"], before["axes_in_the_scan"])
        self.assertEqual(again["checks"], before["checks"])
        for name, found in before["regions"].items():
            for kept, value in found.items():
                self.assertEqual(again["regions"][name][kept], value, f"{name} {kept}")

    def test_the_fossil_is_the_first_studys(self):
        source = self.results["animals_from"]
        self.assertEqual(source["sha256"], hashlib.sha256((FIRST / "results.json").read_bytes()).hexdigest())
        for key in ("original", "knees"):
            for name, found in self.results["animals"][key]["regions"].items():
                self.assertEqual(found["wide"], self.first["animals"][key]["regions"][name]["wide"], f"{key} {name}")

    def test_the_numbers_the_review_quotes(self):
        quoted = {
            ("caiman", "Neck"): (2.91, 1.84, 1.73, 1.83),
            ("caiman", "Torso"): (1.21, 1.04, 1.06, 1.02),
            ("caiman", "Tail"): (2.75, 1.76, 2.18, 1.44),
            ("chicken", "Torso"): (1.22, 1.03, 1.06, 1.02),
            ("alligator", "Torso"): (1.13, 1.11, 1.12, 1.09),
        }
        for (key, name), values in quoted.items():
            found = self.results["scans"][key]["regions"][name]
            for kind, value in zip(("wide", "tall", "above", "below"), values, strict=True):
                self.assertAlmostEqual(found[kind]["median"], value, delta=0.005, msg=f"{key} {name} {kind}")
        root = self.results["scans"]["caiman"]["regions"]["Tail"]["thirds"]["head_end"]
        for kind, value in (("wide", 2.75), ("tall", 1.33), ("above", 1.34), ("below", 1.31)):
            self.assertAlmostEqual(root[kind], value, delta=0.005, msg=kind)

    def test_three_living_trunks_agree_and_the_refits_belly_does_not(self):
        both = self.results["together"]["Torso"]
        self.assertEqual(len(both["wide"]["animals"]), 3)
        for kind, least, most in (("wide", 1.13, 1.22), ("tall", 1.03, 1.11), ("above", 1.06, 1.12), ("below", 1.02, 1.09)):
            self.assertAlmostEqual(both[kind]["least"], least, delta=0.005, msg=kind)
            self.assertAlmostEqual(both[kind]["most"], most, delta=0.005, msg=kind)
        refit = self.results["animals"]["knees"]["regions"]["Torso"]
        self.assertLess(refit["below"]["median"], both["below"]["least"])
        self.assertLess(refit["tall"]["median"], both["tall"]["least"])
        self.assertGreater(refit["wide"]["median"], both["wide"]["most"])
        self.assertGreater(refit["above"]["median"], both["above"]["most"])

    def test_two_crocodilians_tails_agree(self):
        both = self.results["together"]["Tail"]
        self.assertEqual(both["wide"]["animals"], ["caiman", "alligator"])
        self.assertLess(both["wide"]["most"] / both["wide"]["least"], 1.05)
        self.assertLess(both["tall"]["most"] / both["tall"]["least"], 1.05)
        self.assertEqual(both["above"]["animals"], ["caiman"])

    def test_no_answer_hangs_on_how_the_slabs_were_cut_or_stood(self):
        most = 0.0
        for scan in self.results["scans"].values():
            for found in scan["regions"].values():
                for kind in ("wide", "tall", "above", "below"):
                    if kind not in found:
                        continue
                    most = max(most, abs(found["in_finer_slabs"][kind] / found[kind]["median"] - 1))
                    if "stood_upright" in found:
                        most = max(most, abs(found["stood_upright"][kind] / found[kind]["median"] - 1))
        self.assertLess(most, 0.06)
        self.assertGreater(most, 0.03)


if __name__ == "__main__":
    unittest.main()
