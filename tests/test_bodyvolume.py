"""Hull-times-factor volume estimates and their held-out scoring.

Every animal, table, tree and preset here is made up. The published table is
not needed to run these tests and none of it is repeated here.
"""

import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
try:
    import numpy as np
    from bodyvolume import chart, estimate, holdout, report, source
except ImportError:
    estimate = None

NEEDS = "needs NumPy"
# Skin ÷ hull in each made-up group. Only the tailed groups have a tail.
RATIOS = {
    "bird": {"Head": 1.0, "Neck": 4.0, "Torso": 1.5, "Thigh": 4.0},
    "crocodilian": {"Head": 1.0, "Neck": 8.0, "Torso": 3.0, "Tail": 3.0, "Thigh": 5.0},
    "lepidosaur": {"Head": 1.2, "Neck": 8.0, "Torso": 1.2, "Tail": 3.0, "Thigh": 5.0},
}


def creature(name, group, ratios, size=1.0):
    """An animal whose skin is an exact multiple of each region's hull."""
    hull = {region: size * (place + 1) for place, region in enumerate(ratios)}
    skin = {region: ratio * hull[region] for region, ratio in ratios.items()}
    return estimate.Animal(name, group, hull, skin)


def herd(group, count=6):
    """Animals of one group with the same ratios and different sizes."""
    return [
        creature(f"{group}_{i}", group, RATIOS[group], size=2.0**i)
        for i in range(count)
    ]


def errors(outcomes):
    return {outcome.species: outcome.error for outcome in outcomes}


@unittest.skipUnless(estimate, NEEDS)
class RuleTest(unittest.TestCase):
    def test_each_ratio_rule_gives_its_own_factor(self):
        hull, skin = [1.0] * 5, [0.5, 0.6, 0.7, 0.8, 2.4]
        expected = {
            estimate.PLAIN_HULL: 10.0,
            estimate.MEDIAN: 7.0,
            estimate.MEDIAN_FLOORED: 10.0,
            estimate.MEAN: 10.0,
        }
        for rule, volume in expected.items():
            self.assertAlmostEqual(estimate.fit(rule, hull, skin)(10.0), volume)

    def test_floor_leaves_a_factor_above_one_alone(self):
        rule = estimate.fit(estimate.MEDIAN_FLOORED, [1.0, 1.0, 1.0], [2.0, 3.0, 4.0])
        self.assertAlmostEqual(rule(1.0), 3.0)

    def test_log_fit_recovers_a_power_law(self):
        hull = [0.5, 1.0, 2.0, 4.0, 8.0]
        skin = [3.0 * h**1.1 for h in hull]
        intercept, slope = estimate.ols_line(np.log10(hull), np.log10(skin))
        self.assertAlmostEqual(intercept, math.log10(3.0))
        self.assertAlmostEqual(slope, 1.1)
        rule = estimate.fit(estimate.LOG_FIT, hull, skin)
        self.assertAlmostEqual(rule(7.0), 3.0 * 7.0**1.1)

    def test_tree_fit_needs_a_tree(self):
        with self.assertRaises(ValueError):
            estimate.fit(estimate.LOG_FIT_TREE, [1.0, 2.0], [1.0, 2.0])

    def test_uncertain_points_barely_move_the_line(self):
        x, y = np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 10.0])
        intercept, slope, _ = estimate.gls_line(x, y, np.diag([1.0, 1.0, 1e9]))
        self.assertAlmostEqual(intercept, 0.0, places=6)
        self.assertAlmostEqual(slope, 1.0, places=6)

    def test_unrelated_tips_give_the_ordinary_line(self):
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = np.array([0.1, 0.9, 2.2, 2.8, 4.1])
        intercept, slope, lam = estimate.pagel_line(x, y, 2.0 * np.eye(5))
        plain = estimate.ols_line(x, y)
        np.testing.assert_allclose((intercept, slope), plain, atol=1e-9)
        self.assertTrue(0.0 <= lam <= 1.0)

    def test_tree_fit_recovers_an_exact_line(self):
        tree = estimate.read_newick("((A:1,B:1):1,(C:1,D:1):1,E:2);")
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        intercept, slope, _ = estimate.pagel_line(x, 0.5 + 2.0 * x, tree.shared)
        self.assertAlmostEqual(intercept, 0.5, places=6)
        self.assertAlmostEqual(slope, 2.0, places=6)

    def test_departures_shared_by_sisters_raise_lambda(self):
        pairs = ",".join(f"({a}:0.1,{b}:0.1):0.9" for a, b in ("AB", "CD", "EF", "GH"))
        tree = estimate.read_newick(f"({pairs});")
        x = np.arange(8.0)
        y = x + 0.3 * np.array([1, 1, -1, -1, 1, 1, -1, -1])
        _, slope, lam = estimate.pagel_line(x, y, tree.shared)
        _, plain = estimate.ols_line(x, y)
        self.assertGreater(lam, 0.9)
        # Each pair of sisters differs by exactly the true slope of one.
        self.assertLess(abs(slope - 1.0), abs(plain - 1.0))


@unittest.skipUnless(estimate, NEEDS)
class TreeTest(unittest.TestCase):
    def test_shared_ancestry_is_the_path_from_the_root(self):
        tree = estimate.read_newick("((A:1,B:1):2,C:3);")
        self.assertEqual(tree.names, ("A", "B", "C"))
        np.testing.assert_allclose(tree.shared, [[3, 2, 0], [2, 3, 0], [0, 0, 3]])

    def test_tips_can_be_picked_in_any_order(self):
        tree = estimate.read_newick("((A:1,B:1):2,C:3);")
        np.testing.assert_allclose(tree.among(["C", "A"]), [[3, 0], [0, 3]])
        self.assertIn("B", tree)
        self.assertNotIn("D", tree)

    def test_time_apart_runs_up_to_the_last_common_ancestor(self):
        tree = estimate.read_newick("((A:1,B:1):2,C:3);")
        self.assertEqual(tree.apart("A", "B"), 1.0)
        self.assertEqual(tree.apart("C", "A"), 3.0)
        self.assertEqual(tree.apart("B", "B"), 0.0)

    def test_three_way_split_shares_one_height(self):
        tree = estimate.read_newick("((A:1,B:2,C:3):4,D:1);")
        np.testing.assert_allclose(tree.among(["A", "B", "C"]).diagonal(), [5, 6, 7])
        self.assertEqual(tree.shared[0, 1], 4.0)
        self.assertEqual(tree.shared[1, 2], 4.0)
        self.assertEqual(tree.shared[0, 3], 0.0)

    def test_broken_trees_are_refused(self):
        for text in ("(A:1,A:1);", "(A:1,B:1)(C:1);", "(A:1,:1);", "(A:1 B:1);"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                estimate.read_newick(text)

    def test_tree_is_found_in_a_nexus_file(self):
        nexus = "#NEXUS\nBEGIN TREES;\n\tTREE tree1 = ((A:1,B:1):1,C:2);\nEND;\n"
        self.assertEqual(source.newick(nexus), "((A:1,B:1):1,C:2);")
        with self.assertRaises(ValueError):
            source.newick("#NEXUS\nBEGIN TAXA;\nEND;\n")


@unittest.skipUnless(estimate, NEEDS)
class ScoreTest(unittest.TestCase):
    def test_whole_body_counts_each_limb_twice(self):
        animal = estimate.Animal(
            "a", "g", {"Torso": 10.0, "Thigh": 1.0}, {"Torso": 10.0, "Thigh": 3.0}
        )
        rules = {"Torso": estimate.factor(1.0), "Thigh": estimate.factor(1.0)}
        found = estimate.score(animal, rules, ("Torso", "Thigh"))
        self.assertAlmostEqual(found["Torso"], 0.0)
        self.assertAlmostEqual(found["Thigh"], -200.0 / 3.0)
        # Estimate 10 + 2 × 1 against 10 + 2 × 3.
        self.assertAlmostEqual(found[estimate.BODY], -25.0)

    def test_body_needs_every_part_measured_and_estimated(self):
        parts = ("Torso", "Tail", "Thigh")
        whole = creature("whole", "g", dict.fromkeys(parts, 2.0))
        no_tail_rule = {"Torso": estimate.factor(2.0), "Thigh": estimate.factor(2.0)}
        found = estimate.score(whole, no_tail_rule, parts)
        self.assertNotIn(estimate.BODY, found)
        self.assertNotIn("Tail", found)
        self.assertAlmostEqual(found[estimate.BODY_NO_TAIL], 0.0)
        legless = creature("legless", "g", {"Torso": 2.0, "Tail": 2.0})
        every_rule = {part: estimate.factor(2.0) for part in parts}
        found = estimate.score(legless, every_rule, parts)
        self.assertEqual(set(found), {"Torso", "Tail"})

    def test_test_animal_is_left_out_of_its_own_rule(self):
        animals = [
            creature(name, "g", {"Torso": ratio})
            for name, ratio in zip("abcde", (1.0, 1.0, 1.0, 1.0, 100.0), strict=True)
        ]
        found = estimate.holdout(animals, animals, rules=(estimate.MEAN,))
        outcomes = found["Torso"][estimate.MEAN]
        by_name = errors(outcomes)
        # Had "e" been one of its own donors its factor would be 20.8, not 1.
        self.assertAlmostEqual(by_name["e"], -99.0)
        # The others get the mean of three ones and the hundred.
        self.assertAlmostEqual(by_name["a"], 100.0 * (25.75 - 1.0))
        self.assertEqual({outcome.donors for outcome in outcomes}, {4})

    def test_another_group_lends_every_donor(self):
        tests = herd("crocodilian", 2)
        found = estimate.holdout(tests, herd("bird", 5), rules=(estimate.MEDIAN,))
        torso = found["Torso"][estimate.MEDIAN]
        self.assertEqual(set(errors(torso)), {"crocodilian_0", "crocodilian_1"})
        for error in errors(torso).values():
            self.assertAlmostEqual(error, -50.0)
        self.assertEqual({outcome.donors for outcome in torso}, {5})
        # Birds have no tail, so the tail and the whole body go unestimated.
        self.assertEqual(found["Tail"][estimate.MEDIAN], [])
        self.assertEqual(found[estimate.BODY][estimate.MEDIAN], [])
        self.assertEqual(len(found[estimate.BODY_NO_TAIL][estimate.MEDIAN]), 2)

    def test_exact_ratios_are_recovered_by_every_rule(self):
        animals = herd("crocodilian")
        names = ",".join(f"{animal.name}:1" for animal in animals)
        tree = estimate.read_newick(f"({names});")
        found = estimate.holdout(animals, animals, tree)
        for rule in estimate.RULES[1:]:
            for outcome in found[estimate.BODY][rule]:
                self.assertAlmostEqual(outcome.error, 0.0, places=6)
        # Hull ÷ skin of the whole body, with the thigh on both sides.
        hull = 1 + 2 + 3 + 4 + 2 * 5
        skin = 1 * 1.0 + 2 * 8.0 + 3 * 3.0 + 4 * 3.0 + 2 * 5 * 5.0
        for outcome in found[estimate.BODY][estimate.PLAIN_HULL]:
            self.assertAlmostEqual(outcome.error, 100.0 * (hull / skin - 1.0))

    def test_too_few_donors_give_no_estimate(self):
        animals = herd("bird", estimate.MIN_DONORS)
        found = estimate.holdout(animals, animals, rules=(estimate.MEDIAN,))
        self.assertEqual(found["Torso"][estimate.MEDIAN], [])
        more = herd("bird", estimate.MIN_DONORS + 1)
        found = estimate.holdout(more, more, rules=(estimate.MEDIAN,))
        self.assertEqual(len(found["Torso"][estimate.MEDIAN]), estimate.MIN_DONORS + 1)

    def test_tree_rule_uses_only_donors_on_the_tree(self):
        donors = herd("bird", 6)
        tree = estimate.read_newick("(bird_0:1,bird_1:1,bird_2:1,bird_3:1,bird_4:1);")
        _, count = estimate.learn(estimate.LOG_FIT_TREE, donors, "Torso", tree)
        self.assertEqual(count, 5)
        self.assertIsNone(estimate.learn(estimate.LOG_FIT_TREE, donors, "Torso"))
        self.assertIsNone(estimate.learn(estimate.MEDIAN, donors, "Tail"))

    def test_fixed_rules_are_scored_on_every_animal(self):
        rules = {region: estimate.factor(2.0) for region in RATIOS["bird"]}
        found = estimate.apply(herd("bird", 3), rules)
        self.assertEqual(len(found["Neck"]), 3)
        self.assertAlmostEqual(found["Neck"][0].error, -50.0)
        self.assertAlmostEqual(found["Torso"][0].error, 100.0 * (2.0 / 1.5 - 1.0))

    def test_summary_gives_median_and_range_of_both_errors(self):
        outcomes = [
            estimate.Outcome("low", -10.0, 5),
            estimate.Outcome("mid", 20.0, 6),
            estimate.Outcome("high", -30.0, 6),
        ]
        self.assertEqual(
            estimate.summarise(outcomes),
            {
                "n": 3,
                "donors": [5, 6],
                "signed": [-10.0, -30.0, 20.0],
                "absolute": [20.0, 10.0, 30.0],
                "worst": "high",
            },
        )
        self.assertEqual(estimate.summarise([]), {"n": 0})


@unittest.skipUnless(estimate, NEEDS)
class TrendTest(unittest.TestCase):
    def test_t_quantiles_match_published_tables(self):
        for spare, value in (
            (1, 12.7062),
            (3, 3.182446),
            (5, 2.570582),
            (30, 2.042272),
        ):
            self.assertAlmostEqual(estimate.t_quantile(0.975, spare), value, places=4)
        self.assertAlmostEqual(estimate.t_quantile(0.5, 7), 0.0, places=6)

    def test_trend_matches_a_worked_example(self):
        found = estimate.trend([1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 10.1])
        self.assertEqual(found.n, 5)
        self.assertAlmostEqual(found.slope, 1.99)
        self.assertAlmostEqual(found.intercept, 0.05)
        # Residual sum of squares 0.107 on 3 spare points, and t = 3.182446.
        reach = 3.182446 * math.sqrt(0.107 / 3 / 10)
        np.testing.assert_allclose(
            found.interval, (1.99 - reach, 1.99 + reach), atol=1e-5
        )
        self.assertEqual(found.x, (1, 5))

    def test_trend_needs_four_points_that_differ(self):
        self.assertIsNone(estimate.trend([1, 2, 3], [1, 2, 3]))
        self.assertIsNone(estimate.trend([2, 2, 2, 2], [1, 2, 3, 4]))

    def test_ratio_that_grows_with_size_shows_in_its_region_only(self):
        animals = []
        for i in range(6):
            body = creature(
                f"a{i}", "g", {"Head": 2.0, "Neck": 2.0, "Torso": 2.0}, 3.0**i
            )
            size = estimate.axial_volume(body)
            thigh = 0.1 * size
            animals.append(
                estimate.Animal(
                    body.name,
                    "g",
                    {**body.hull, "Thigh": thigh},
                    {**body.skin, "Thigh": thigh * 3.0 * size**0.2},
                )
            )
        found = estimate.size_trends(animals)
        self.assertAlmostEqual(found["Thigh"].slope, 0.2)
        self.assertAlmostEqual(found["Torso"].slope, 0.0)
        self.assertGreater(found[estimate.BODY].slope, 0.0)
        self.assertAlmostEqual(
            found["Thigh"].x[1] - found["Thigh"].x[0], 5 * math.log10(3)
        )

    def test_fixed_ratio_gives_an_exponent_of_one(self):
        found = estimate.exponents(herd("bird"))
        self.assertAlmostEqual(found["Neck"].slope, 1.0)
        self.assertAlmostEqual(found["Neck"].intercept, math.log10(4.0))


BIRDS = """TreeNames,Body mass,Head_CVHVol,Head_SkinVol,Torso_CVHVol,Torso_SkinVol,Thigh_CVHVol,Thigh_SkinVol,WholeBody,ModelSkinVol
Gallus_madeup,2.0,1,1.5,10,14,0.5,2,12,19.5
"""
OTHERS = """TreeNames,Head_CVHVol,Head_SkinVol,Torso_CVHVol,Torso_SkinVol,Tail_CVHVol,Tail_SkinVol,Thigh_CVHVol,Thigh_SkinVol,Whole body CVHVol,ModeSkinVol
Alligator_madeup,2,2,20,26,5,15,1,4,28,51
Varanus_madeup,1,1.2,8,9,NA,NA,0.4,1.6,,
,,,,,,,,,,
,,,,,,,,,,
"""
EVERYONE = """TreeNames,Head_CVHVol,Head_SkinVol,Torso_CVHVol,Torso_SkinVol,Thigh_CVHVol,Thigh_SkinVol
Gallus_madeup,1,1.5,10,14,0.5,2
Alligator_madeup,2,2,20,26,1,4
Varanus_madeup,1,1.2,8,9,0.4,1.6
"""
NEXUS = """#NEXUS
BEGIN TREES;
\tTREE tree1 = ((Alligator_madeup:1,Gallus_madeup:1):1,Varanus_madeup:2);
END;
"""
ADDON = """
InertialPropertiesPresets = {
    "Arithmetic scale factor": {
        "Macaulay 2023 Bird": [["head", "thigh"], [1.5, 4.0]],
        "Somebody 2001": [["head"], [9.0]],
    },
    "Logarithmic scale factor": {
        "Macaulay 2023 Logarithmic Bird": [["head"], [0.1], [1.0]],
    },
}
raise SystemExit("the presets file was run")
"""


def archive(everyone=EVERYONE):
    """A made-up archive laid out like the published one, as bytes."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as made:
        for name, text in (
            (source.BIRDS, BIRDS),
            (source.OTHERS, OTHERS),
            (source.EVERYONE, everyone),
            (source.TREE, NEXUS),
        ):
            made.writestr(source.FOLDER + name, text)
    return data.getvalue()


def read(data):
    """Read a made-up archive as if its checksum were the expected one."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made-up.zip"
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        with mock.patch.object(source, "SHA256", digest):
            return source.table(path)


@unittest.skipUnless(estimate, NEEDS)
class SourceTest(unittest.TestCase):
    def test_archive_with_another_checksum_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "made-up.zip"
            path.write_bytes(archive())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                source.table(path)

    def test_rows_become_animals_in_their_groups(self):
        found = read(archive())
        self.assertEqual(
            [(animal.name, animal.group) for animal in found.animals],
            [
                ("Gallus_madeup", "bird"),
                ("Alligator_madeup", "crocodilian"),
                ("Varanus_madeup", "lepidosaur"),
            ],
        )
        bird, alligator, monitor = found.animals
        self.assertEqual(bird.skin, {"Head": 1.5, "Torso": 14.0, "Thigh": 2.0})
        self.assertEqual(alligator.hull["Tail"], 5.0)
        # NA and blank cells are missing regions, and blank rows are no animals.
        self.assertFalse(monitor.has("Tail"))
        self.assertEqual(found.group("crocodilian", "lepidosaur"), [alligator, monitor])
        self.assertEqual(found.mass_kg, {"Gallus_madeup": 2.0})
        self.assertEqual(
            estimate.read_newick(found.newick).names[0], "Alligator_madeup"
        )

    def test_listed_totals_are_checked_against_the_parts(self):
        found = read(archive())
        self.assertTrue(found.agrees_with_combined_table)
        checks = source.total_checks(found)
        self.assertEqual(
            checks["skin"], {"limbs_twice": 2, "limbs_once": 0, "neither": {}}
        )
        # The alligator's listed hull total of 28 counts its thigh once.
        self.assertEqual(
            checks["hull"], {"limbs_twice": 1, "limbs_once": 1, "neither": {}}
        )

    def test_combined_table_that_differs_is_noticed(self):
        found = read(archive(EVERYONE.replace("0.4,1.6", "0.4,1.7")))
        self.assertFalse(found.agrees_with_combined_table)

    def test_unknown_genus_and_impossible_volume_are_refused(self):
        head = "TreeNames,Head_CVHVol,Head_SkinVol\n"
        with self.assertRaises(ValueError):
            source.animals(head + "Unicornus_madeup,1,2\n")
        with self.assertRaises(ValueError):
            source.animals(head + "Varanus_madeup,1,-2\n")

    def test_presets_are_read_without_running_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            addon = Path(folder)
            (addon / "scripts").mkdir()
            (addon / source.PRESET_FILE).write_text(ADDON, encoding="utf-8")
            (addon / "__init__.py").write_text(
                'bl_info = {"version": (1, 2, 3)}\nraise SystemExit("the add-on was run")\n',
                encoding="utf-8",
            )
            found = source.presets(addon)
        self.assertEqual(found.version, "1.2.3")
        self.assertEqual(found.sha256, hashlib.sha256(ADDON.encode()).hexdigest())
        self.assertEqual(
            found.factors, {"Macaulay 2023 Bird": {"Head": 1.5, "Thigh": 4.0}}
        )
        self.assertEqual(
            found.lines, {"Macaulay 2023 Logarithmic Bird": {"Head": (0.1, 1.0)}}
        )
        self.assertAlmostEqual(
            found.predictors("Macaulay 2023 Bird")["Thigh"](2.0), 8.0
        )
        line = found.predictors("Macaulay 2023 Logarithmic Bird")["Head"]
        self.assertAlmostEqual(line(100.0), 10**2.1)


@unittest.skipUnless(estimate, NEEDS)
class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        animals = [animal for group in RATIOS for animal in herd(group)]
        names = ",".join(f"{animal.name}:1" for animal in animals)
        table = source.Table(tuple(animals), f"({names});", {}, {}, True)
        tree = estimate.read_newick(table.newick)
        cls.results = holdout.tidy(
            {
                "holdouts": holdout.holdouts(table, tree),
                "factors": holdout.factors(table),
                "size": holdout.size(table),
            }
        )

    def test_every_design_scores_its_test_group(self):
        designs = self.results["holdouts"]
        self.assertEqual(len(designs), len(holdout.DESIGNS))
        own = designs["crocodilian_from_crocodilian"]
        self.assertEqual(own["left_out"], "one species")
        signed = own["cells"]["Torso"]["median_ratio"]["signed"]
        np.testing.assert_allclose(signed, [0.0, 0.0, 0.0], atol=1e-9)
        self.assertEqual(own["cells"]["Torso"]["median_ratio"]["donors"], [5, 5])
        far = designs["crocodilian_from_bird"]
        self.assertEqual(far["left_out"], "the whole group")
        self.assertEqual(far["cells"]["Torso"]["median_ratio"]["signed"], [-50.0] * 3)
        self.assertEqual(far["cells"]["Tail"]["median_ratio"], {"n": 0})
        self.assertEqual(far["cells"]["Body"]["median_ratio"], {"n": 0})
        self.assertEqual(len(far["median_ratio_by_animal"]["Body without tail"]), 6)
        back = designs["bird_from_crocodilian"]["cells"]
        self.assertEqual(back["Torso"]["median_ratio"]["signed"], [100.0] * 3)
        # Birds have no tail, so their one whole body is not listed twice.
        self.assertNotIn("Body", back)

    def test_floored_rule_is_listed_only_where_the_floor_acts(self):
        designs = self.results["holdouts"]
        tall = dict(RATIOS["bird"], Head=0.8)
        short = [creature(f"bird_{i}", "bird", tall, 2.0**i) for i in range(6)]
        table = source.Table(tuple(short), "", {}, {}, True)
        cells = holdout.holdouts(table, estimate.Tree((), np.zeros((0, 0))))
        head = cells["bird_from_bird"]["cells"]["Head"]
        self.assertAlmostEqual(head["median_ratio_floored"]["signed"][0], 25.0)
        self.assertAlmostEqual(head["median_ratio"]["signed"][0], 0.0)
        self.assertNotIn(
            "median_ratio_floored", designs["bird_from_bird"]["cells"]["Head"]
        )

    def test_nearest_relative_is_found_within_each_group(self):
        animals = [animal for group in RATIOS for animal in herd(group, 2)]
        table = source.Table(tuple(animals), "", {}, {}, True)
        pairs = ",".join(
            f"({group}_0:{depth},{group}_1:{depth}):{9 - depth}"
            for group, depth in (("bird", 1), ("crocodilian", 2))
        )
        tree = estimate.read_newick(f"(({pairs}):1,(lepidosaur_0:3,lepidosaur_1:3):7);")
        found = holdout.relatives(table, tree)
        self.assertEqual(found["bird"], {"n": 2, "nearest_in_group": [1.0, 1.0, 1.0]})
        self.assertEqual(found["crocodilian"]["nearest_in_group"], [2.0, 2.0, 2.0])
        self.assertEqual(found["bird_from_crocodilian"], 9.0)
        self.assertEqual(found["archosaur_from_lepidosaur"], 10.0)

    def test_factors_are_summarised_for_each_pool(self):
        factors = self.results["factors"]
        self.assertEqual(
            factors["bird"]["Neck"],
            {"n": 6, "median": 4.0, "mean": 4.0, "range": [4.0, 4.0]},
        )
        self.assertEqual(factors["non_avian"]["Torso"]["n"], 12)
        self.assertEqual(factors["non_avian"]["Torso"]["range"], [1.2, 3.0])
        self.assertNotIn("Tail", factors["bird"])

    def test_size_places_a_large_body_against_each_group(self):
        group = self.results["size"]["groups"]["bird"]
        largest = group["body_volume_m3"]["largest"]
        self.assertEqual(largest[1], "bird_5")
        first = group["nominal_bodies"][0]
        self.assertAlmostEqual(
            first["times_the_largest_body"], 1.0 / largest[0], places=6
        )
        self.assertNotIn("Body", group["ratio_against_body_size"])
        self.assertAlmostEqual(group["ratio_against_body_size"]["Torso"]["slope"], 0.0)

    def test_results_file_is_json_with_one_record_per_line(self):
        text = holdout.dump(self.results)
        self.assertEqual(json.loads(text), self.results)
        self.assertEqual(holdout.dump(self.results), text)
        line = next(line for line in text.splitlines() if '"worst"' in line)
        self.assertTrue(line.rstrip(",").endswith("}"))
        self.assertIn('"signed"', line)

    def test_numbers_are_rounded_to_four_figures(self):
        found = holdout.tidy(
            {
                "a": 1.23456789,
                "b": (0.000123456, 3),
                "c": estimate.trend(range(5), range(5)),
            }
        )
        self.assertEqual(found["a"], 1.235)
        self.assertEqual(found["b"], [0.0001235, 3])
        self.assertEqual(found["c"]["slope"], 1.0)
        self.assertEqual(found["c"]["x"], [0, 4])

    def test_tables_show_signed_and_absolute_errors_with_n(self):
        self.assertEqual(report.whole(-0.4), "0")
        self.assertEqual(report.whole(12.6), "+13")
        self.assertEqual(report.whole(-12.6), "−13")
        cell = {"n": 3, "signed": [-50.0, -60.4, 5.2], "absolute": [50.0, 5.2, 60.4]}
        self.assertEqual(report.signed(cell), "−50 (−60 to +5)")
        self.assertEqual(report.absolute(cell), "50 (5 to 60)")
        self.assertEqual(report.signed({"n": 0}), "–")
        design = self.results["holdouts"]["crocodilian_from_bird"]
        lines = report.region_table(design).splitlines()
        self.assertEqual(lines[1].count("---:"), 7)
        torso = next(line for line in lines if line.startswith("| Torso "))
        self.assertIn(
            "| 6 | −67 (−67 to −67) | 67 (67 to 67) | −50 (−50 to −50) |", torso
        )
        # Regions the donors lack are left out, not shown as a perfect score.
        self.assertFalse(any(line.startswith("| Tail ") for line in lines))
        self.assertFalse(any(line.startswith("| Whole body |") for line in lines))

    def test_headline_table_has_the_main_designs(self):
        lines = report.headline_table(self.results).splitlines()
        self.assertEqual(len(lines) - 2, len(report.MAIN))
        self.assertTrue(lines[-1].startswith("| Birds from crocodilians, unseen | 6 |"))
        self.assertEqual(report.tables(self.results).count("\n### "), 10)

    def test_whole_body_table_has_a_row_for_each_design_that_has_one(self):
        with_tail = report.body_table(self.results, "Body").splitlines()
        without = report.body_table(self.results, "Body without tail").splitlines()
        self.assertEqual(len(without) - 2, len(holdout.DESIGNS))
        # Only tailed animals estimated from tailed donors have a tail to add.
        self.assertEqual(len(with_tail) - 2, 6)
        self.assertIn("Crocodilians from birds, unseen", without[7])

    def test_figure_is_well_formed_and_draws_every_series(self):
        text = chart.figure(self.results)
        self.assertNotIn("nan", text)
        root = ElementTree.fromstring(text)
        space = "{http://www.w3.org/2000/svg}"
        self.assertEqual(root.tag, space + "svg")
        # A legend marker each, then one per row that could be estimated.
        circles = len(root.findall(space + "circle"))
        diamonds = len(root.findall(space + "polygon"))
        self.assertEqual(circles, 1 + 6 + 5)
        self.assertEqual(diamonds, 1 + 5 + 5)
        self.assertEqual(chart.figure(self.results), text)


if __name__ == "__main__":
    unittest.main()
