"""The saved tables of the scanned tail's joints and of its armature, and every figure their page states.

Nothing is read from the scan here and Blender is not run: neither is in
the repository's tests. These tests read the two tables saved beside the
page and check that each hangs together, that the armature's stands on the
joints', that both stand on the first bones study's table, and that each
row and each figure on the page is what the tables hold.
"""

import json
import re
import unittest
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "docs" / "bones" / "v6"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
# The tables keep four significant figures.
KEPT = 1.5e-3
# The joints the page lists, of the 41.
LISTED = (1, 2, 3, 4, 5, 10, 12, 15, 20, 25, 30, 35, 40, 41)
KINDS = {
    "rest": "At rest",
    "alone": "One number at a time, at four values across its allowance",
    "together": "Every number at once, each drawn from its allowance",
    "beyond": "One number pushed 20° past an end of its allowance",
}


def degrees(value: float | None) -> str:
    return "none" if value is None else f"{round(value, 1) + 0.0:.1f}°".replace("-", "−")


def centimetres(length: float) -> str:
    return f"{100 * length:.1f} cm"


def metres(length: float) -> str:
    return f"{length:.2f} m"


def micrometres(length: float) -> str:
    return f"{1e6 * length:.2g}"


def joint_rows(table: dict[str, Any]) -> list[str]:
    rows = []
    for number in LISTED:
        x, y, z, gap, near, wedge, aside, down, right = table["joints"][number - 1]
        between = "the hip part and vertebra 1" if number == 1 else f"vertebrae {number - 1} and {number}"
        rows.append(
            f"| {number} | {between} | {x:.3f}, {y:.3f}, {z:.3f} | {centimetres(gap)} | {centimetres(near)} | {degrees(wedge)} | {centimetres(aside)} | {degrees(down)} | {degrees(right)} |"
        )
    return rows


def steady_rows(table: dict[str, Any]) -> list[str]:
    return [
        f"| {float(setting):.0f}° | {100 * one['farthest_m']:.1f} cm, {100 * one['farthest_share_of_radius']:.0f}% of the radius, at joint {one['at_joint']} |"
        f" {100 * one['middle_share_of_radius']:.1f}% | {one['axis_turns_most_deg'][0]:.1f}° at joint {one['axis_turns_most_deg'][1]} | {one['axis_turns_middle_deg']:.1f}° |"
        f" {one['bend_changes_most_deg'][0]:.1f}° at joint {one['bend_changes_most_deg'][1]} | {one['bend_changes_middle_deg']:.1f}° |"
        for setting, one in table["steady"].items()
    ]


def check_rows(rig: dict[str, Any]) -> list[str]:
    check = rig["check"]
    return [f"| {said} | {check['poses'][kind]} | {micrometres(check['worst_m'][kind])} |" for kind, said in KINDS.items()]


def wide_figures(table: dict[str, Any]) -> list[str]:
    """What the page says of the two settings well outside the one used."""
    narrow, wide = (table["widths"][f"{setting:g}"] for setting in table["rule"]["tried_outside_deg"])
    low, high = table["rule"]["tried_outside_deg"]
    return [
        f"With {low:g}°, {narrow['narrower']} of the {narrow['ends']} ends come out narrower",
        f"the {narrow['narrowest'][2]} end of vertebra {narrow['narrowest'][1]}, which is hollow, comes out {narrow['narrowest'][0]:.2f} as wide",
        f"With {high:g}°, {wide['wider']} come out wider",
        f"the {wide['widest'][2]} end of vertebra {wide['widest'][1]} comes out {wide['widest'][0]:.2f} as wide",
    ]


def figures(table: dict[str, Any], rig: dict[str, Any]) -> list[str]:
    """Every figure the page states in a sentence, as the tables give it."""
    series, check, steady = table["series"], rig["check"], table["steady"]
    joints = np.array([row[:7] for row in table["joints"]], dtype=float)
    bends = np.array([row[7:] for row in table["joints"][1:]], dtype=float)
    vertebrae = np.array(table["vertebrae"])
    spans = np.linalg.norm(np.diff(joints[:, :3], axis=0), axis=1)
    tip = rig["rig"]["tip_moves"]
    worst = max(check["worst_m"].values())
    return [
        f"{series['joints']} joints",
        f"{series['vertebrae']} vertebrae",
        f"{series['chevrons']} chevrons",
        f"{metres(series['along_the_joints'])} along the joints",
        f"{centimetres(series['last_joint_to_tip'])} more",
        f"from {centimetres(float(spans.max()))} at the base to {centimetres(float(spans.min()))} near the tip",
        f"{metres(series['centra'])} of centra",
        f"{metres(series['gaps_between_vertebrae'])} of gaps",
        f"{100 * series['gap_share']:.0f}% of the tail",
        f"{centimetres(series['gap_to_hip'])} from the hip part",
        f"{centimetres(series['widest_gap'][0])} at joint {series['widest_gap'][1]}",
        f"{centimetres(series['narrowest_gap'][0])} at joint {series['narrowest_gap'][1]}",
        f"from {centimetres(float(joints[:, 4].min()))} to {centimetres(float(joints[:, 4].max()))}",
        f"{degrees(series['most_wedged'][0])} at joint {series['most_wedged'][1]}",
        f"in the middle {degrees(float(np.median(joints[:, 5])))}",
        f"{degrees(series['most_bent_down'][0])} at joint {series['most_bent_down'][1]}",
        f"{degrees(series['most_bent_aside'][0])} at joint {series['most_bent_aside'][1]}",
        f"in the middle {degrees(float(np.median(np.abs(bends[:, 0]))))} up or down and {degrees(float(np.median(np.abs(bends[:, 1]))))} to a side",
        f"{centimetres(vertebrae[0, 3])} at the front of the first vertebra",
        f"{centimetres(table['hip_end']['radius'])} on the hip part",
        f"{100 * table['hip_end']['share']:.0f}% of what faces the tail",
        f"within {table['rule']['facing_deg']:.0f}°",
        f"never less than {100 * series['least_share']:.0f}%",
        *(wide_figure for wide_figure in wide_figures(table)),
        f"{100 * max(one['farthest_share_of_radius'] for one in steady.values()):.0f}% of the radius",
        f"{max(one['axis_turns_most_deg'][0] for one in steady.values()):.1f}°",
        f"{max(one['bend_changes_most_deg'][0] for one in steady.values()):.1f}°",
        f"{check['bones']} bones",
        f"{check['numbers']} numbers",
        f"{check['drivers']} drivers",
        f"{check['meshes']} meshes",
        f"{check['corners']:,} corners",
        f"{sum(check['poses'].values())} poses",
        f"within {micrometres(worst)} micrometres",
        f"{rig['rig']['allow_deg']:g}° either way",
        f"ends {centimetres(float(np.linalg.norm(np.array(rig['rig']['tip']) - vertebrae[-1, 4:7])))} from the middle of the last vertebra's back end",
        f"{metres(tip['side'][0][2])} to the animal's right",
        f"{metres(-tip['down'][0][1])} down",
        f"Blender {check['blender']}",
        table["source"]["tail"]["sha256"],
        f"{table['source']['tail']['bytes']:,} bytes",
    ]


class SavedTailTest(unittest.TestCase):
    table: dict[str, Any]
    rig: dict[str, Any]
    found: dict[str, Any]
    page: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads((REVIEW / "tail.json").read_text())
        cls.rig = json.loads((REVIEW / "rig.json").read_text())
        cls.found = json.loads(FOUND.read_text())
        cls.page = (REVIEW / "README.md").read_text()

    def test_both_tables_stand_on_the_archive_the_first_study_read(self) -> None:
        for one in (self.table, self.rig):
            self.assertEqual(one["version"], "bones-v6")
            self.assertEqual(one["source"]["tail"], self.found["sources"]["tail"])
        self.assertEqual(self.table["source"]["found_by"], "docs/bones/v1/bones.json")
        self.assertEqual(self.rig["source"]["found_by"], "docs/bones/v6/tail.json")
        self.assertEqual(self.table["source"]["tail"]["licence"]["datacite"], "CC-BY-4.0")
        self.assertEqual(self.table["source"]["tail"]["licence"]["figshare"], "CC BY 4.0")

    def test_the_tail_is_the_one_the_first_study_counted(self) -> None:
        series = self.table["series"]
        self.assertEqual((series["vertebrae"], series["chevrons"]), (self.found["tail"]["vertebrae"], self.found["tail"]["chevrons"]))
        self.assertEqual(series["joints"], series["vertebrae"])
        for rows in (self.table["vertebrae"], self.table["joints"], self.table["axes"]):
            self.assertEqual(len(rows), series["joints"])
        self.assertEqual({len(row) for row in self.table["vertebrae"]}, {9})
        self.assertEqual({len(row) for row in self.table["joints"]}, {9})
        self.assertEqual({len(row) for row in self.table["axes"]}, {6})

    def test_every_joint_is_midway_between_the_two_ends_that_face_each_other(self) -> None:
        vertebrae, joints = np.array(self.table["vertebrae"]), self.table["joints"]
        before = [np.array(self.table["hip_end"]["centre"]), *vertebrae[:-1, 4:7]]
        for row, back, front in zip(joints, before, vertebrae[:, 0:3], strict=True):
            np.testing.assert_allclose(row[:3], (back + front) / 2, atol=KEPT)
            self.assertAlmostEqual(row[3], float(np.linalg.norm(front - back)), delta=KEPT)
            # The middles of two ends are never nearer than their nearest corners by more than the tables round.
            self.assertGreater(row[3], row[4] - KEPT)
            self.assertGreater(row[4], 0.0)
            self.assertLess(row[6], row[3] + KEPT)

    def test_every_vertebra_runs_back_from_its_front_end_and_they_follow_one_another(self) -> None:
        vertebrae = np.array(self.table["vertebrae"])
        np.testing.assert_allclose(vertebrae[:, 8], np.linalg.norm(vertebrae[:, 4:7] - vertebrae[:, 0:3], axis=1), atol=KEPT)
        self.assertTrue((vertebrae[:, 4] < vertebrae[:, 0]).all())
        self.assertTrue((vertebrae[1:, 0] < vertebrae[:-1, 4]).all())
        self.assertTrue((vertebrae[:, [3, 7]] > 0).all())
        # The tail tapers: the last vertebra's ends are a small part of the first's.
        self.assertLess(vertebrae[-1, 3], 0.1 * vertebrae[0, 3])

    def test_every_joints_axes_are_square_and_follow_the_tail(self) -> None:
        vertebrae, axes = np.array(self.table["vertebrae"]), np.array(self.table["axes"])
        lines = vertebrae[:, 0:3] - vertebrae[:, 4:7]
        lines = lines / np.linalg.norm(lines, axis=1)[:, None]
        for k, row in enumerate(axes):
            fore, up = row[:3], row[3:]
            self.assertAlmostEqual(float(np.linalg.norm(fore)), 1.0, delta=KEPT)
            self.assertAlmostEqual(float(np.linalg.norm(up)), 1.0, delta=KEPT)
            self.assertAlmostEqual(float(fore @ up), 0.0, delta=KEPT)
            # Up stays in the upright plane through the tail's direction.
            self.assertAlmostEqual(float(np.cross(fore, up)[1]), 0.0, delta=KEPT)
            self.assertGreater(float(up[1]), 0.9)
            wanted = lines[0] if k == 0 else lines[k - 1] + lines[k]
            np.testing.assert_allclose(fore, wanted / np.linalg.norm(wanted), atol=2 * KEPT)
        self.assertEqual(self.table["rule"]["up"], [0.0, 1.0, 0.0])

    def test_the_first_joint_has_no_bend_and_every_other_has_one(self) -> None:
        joints = self.table["joints"]
        self.assertEqual(joints[0][7:], [None, None])
        for row in joints[1:]:
            self.assertTrue(all(isinstance(part, float) for part in row[7:]))
            self.assertLess(max(abs(part) for part in row[7:]), 15.0)

    def test_what_the_series_sums_is_what_the_rows_hold(self) -> None:
        series = self.table["series"]
        joints, vertebrae = np.array([row[:7] for row in self.table["joints"]], dtype=float), np.array(self.table["vertebrae"])
        bends = np.array([row[7:] for row in self.table["joints"][1:]], dtype=float)
        spans = np.linalg.norm(np.diff(joints[:, :3], axis=0), axis=1)
        self.assertAlmostEqual(series["along_the_joints"], float(spans.sum()), delta=0.01)
        self.assertAlmostEqual(series["centra"], float(vertebrae[:, 8].sum()), delta=0.01)
        self.assertAlmostEqual(series["gaps_between_vertebrae"], float(joints[1:, 3].sum()), delta=0.01)
        self.assertAlmostEqual(series["gap_to_hip"], float(joints[0, 3]), delta=KEPT)
        self.assertAlmostEqual(series["gap_share"], series["gaps_between_vertebrae"] / (series["centra"] + series["gaps_between_vertebrae"]), delta=KEPT)
        self.assertAlmostEqual(series["last_joint_to_tip"], float(np.linalg.norm(vertebrae[-1, 4:7] - joints[-1, :3])), delta=KEPT)
        self.assertEqual(series["widest_gap"], [float(joints[1:, 3].max()), int(np.argmax(joints[1:, 3])) + 2])
        self.assertEqual(series["narrowest_gap"], [float(joints[1:, 3].min()), int(np.argmin(joints[1:, 3])) + 2])
        self.assertEqual(series["closest_ends"], [float(joints[:, 4].min()), int(np.argmin(joints[:, 4])) + 1])
        self.assertEqual(series["most_wedged"], [float(joints[:, 5].max()), int(np.argmax(joints[:, 5])) + 1])
        self.assertEqual(series["most_bent_down"], [float(np.abs(bends[:, 0]).max()), int(np.argmax(np.abs(bends[:, 0]))) + 2])
        self.assertEqual(series["most_bent_aside"], [float(np.abs(bends[:, 1]).max()), int(np.argmax(np.abs(bends[:, 1]))) + 2])
        self.assertGreater(series["least_share"], 0.5)

    def test_each_chevron_hangs_under_one_joint_and_is_drawn_with_the_vertebra_behind_it(self) -> None:
        under, far = self.table["chevrons"]["hang_under"], self.table["chevrons"]["top_from_centre"]
        self.assertEqual(under, list(range(2, 2 + self.table["series"]["chevrons"])))
        self.assertEqual(len(far), len(under))
        self.assertLess(max(far), 0.12)
        holds = self.rig["rig"]["holds"]
        self.assertEqual(holds, {f"vertebra_{joint}": [f"vertebra_{joint}", f"chevron_{k + 1}"] for k, joint in enumerate(under)})

    def test_the_answer_moves_little_with_the_setting(self) -> None:
        self.assertEqual(sorted(self.table["steady"]), [f"{setting:g}" for setting in self.table["rule"]["tried_beside_deg"]])
        self.assertTrue(all(setting != self.table["rule"]["facing_deg"] for setting in self.table["rule"]["tried_beside_deg"]))
        for one in self.table["steady"].values():
            self.assertLess(one["farthest_share_of_radius"], 0.25)
            self.assertLess(one["middle_share_of_radius"], 0.02)
            self.assertLess(one["axis_turns_most_deg"][0], 5.0)
            self.assertLess(one["axis_turns_middle_deg"], 1.0)
            self.assertLess(one["bend_changes_middle_deg"], 1.0)
            for worst in (one["at_joint"], one["axis_turns_most_deg"][1], one["bend_changes_most_deg"][1]):
                self.assertIn(worst, range(1, 42))

    def test_the_ends_keep_their_width_beside_the_setting_and_lose_it_well_outside(self) -> None:
        rule, widths = self.table["rule"], self.table["widths"]
        low, high = rule["tried_outside_deg"]
        self.assertLess(low, min(rule["tried_beside_deg"]))
        self.assertGreater(high, max(rule["tried_beside_deg"]))
        self.assertEqual(sorted(widths), sorted(f"{setting:g}" for setting in (*rule["tried_beside_deg"], *rule["tried_outside_deg"])))
        for one in widths.values():
            self.assertEqual(one["ends"], 2 * self.table["series"]["vertebrae"])
            self.assertEqual(one["narrower"] > 0, one["narrowest"][0] < 1 - rule["changed_share"])
            self.assertEqual(one["wider"] > 0, one["widest"][0] > 1 + rule["changed_share"])
        for setting in rule["tried_beside_deg"]:
            self.assertEqual((widths[f"{setting:g}"]["narrower"], widths[f"{setting:g}"]["wider"]), (0, 0))
        # A narrower angle only takes triangles away from what faces a way, and a wider one only adds them.
        self.assertGreater(widths[f"{low:g}"]["narrower"], 0)
        self.assertEqual(widths[f"{low:g}"]["wider"], 0)
        self.assertGreater(widths[f"{high:g}"]["wider"], 0)
        self.assertEqual(widths[f"{high:g}"]["narrower"], 0)

    def test_the_model_is_a_segment_to_a_bone_and_three_turns_to_a_joint(self) -> None:
        model, series = self.table["model"], self.table["series"]
        self.assertEqual((model["segments"], model["joints"], model["coordinates"]), (series["vertebrae"] + 1, series["joints"], 3 * series["joints"]))
        self.assertEqual([turn[:2] for turn in model["turns"]], [["side", "up"], ["down", "across"], ["twist", "along"]])
        self.assertEqual(model["allow_deg"], self.rig["rig"]["allow_deg"])

    def test_the_armature_has_a_bone_at_every_joint(self) -> None:
        rig, joints = self.rig["rig"], self.table["joints"]
        names = ["hip", *(f"vertebra_{k}" for k in range(1, 42))]
        self.assertEqual(list(rig["bones"]), names)
        self.assertEqual(rig["hangs_from"], "hip")
        self.assertEqual(rig["bones"]["hip"][0], None)
        for k, name in enumerate(names[1:]):
            parent, x, y, z, length, order, held = rig["bones"][name]
            self.assertEqual(parent, names[k])
            np.testing.assert_allclose([x, y, z], joints[k][:3], atol=KEPT)
            self.assertEqual(order, "YZX")
            self.assertEqual(held, 2 if name in rig["holds"] else 1)
            if k + 1 < len(joints):
                # A bone reaches the next joint but for what lies off its own axis.
                reach = float(np.linalg.norm(np.array(joints[k + 1][:3]) - np.array(joints[k][:3])))
                self.assertLessEqual(length, reach + KEPT)
                self.assertGreater(length, 0.97 * reach)
        self.assertAlmostEqual(rig["bones"]["vertebra_41"][4], self.table["series"]["last_joint_to_tip"], delta=KEPT)
        self.assertEqual(rig["meshes"], 1 + self.table["series"]["vertebrae"] + self.table["series"]["chevrons"])
        self.assertEqual(rig["numbers"], self.table["model"]["coordinates"])

    def test_giving_the_tail_joints_moved_no_bone_and_the_last_bone_ends_at_the_tails_tip(self) -> None:
        rig, last = self.rig["rig"], np.array(self.table["vertebrae"][-1])
        self.assertEqual(rig["rest_from_scan_m"], 0.0)
        tip, joint = np.array(rig["tip"]), np.array(self.table["joints"][-1][:3])
        self.assertAlmostEqual(float(np.linalg.norm(tip - joint)), self.table["series"]["last_joint_to_tip"], delta=KEPT)
        # It runs along its joint's axis, which is not quite its own centrum's line, so it ends a little off the end's middle.
        self.assertLess(float(np.linalg.norm(tip - last[4:7])), 0.005)
        self.assertLess(tip[0], joint[0])

    def test_the_title_states_the_tables_figures(self) -> None:
        title, check = self.page.split("\n", 1)[0], self.rig["check"]
        for said in (
            f"now has {self.table['series']['joints']} joints",
            f"an armature of {check['bones']} bones",
            f"within {micrometres(max(check['worst_m'].values()))} micrometres at {sum(check['poses'].values())} poses",
            "how far any joint could turn is not measured",
        ):
            with self.subTest(said=said):
                self.assertIn(said, title)

    def test_each_turn_carries_the_tip_the_way_it_is_named(self) -> None:
        tip = self.rig["rig"]["tip_moves"]
        self.assertEqual(tip["head_of"], "vertebra_41")
        for turn in ("side", "down", "twist"):
            self.assertEqual(len(tip[turn]), 41)
            # The last joint is at the head of the last bone, which no turn of its own moves.
            self.assertEqual(tip[turn][-1], [0.0, 0.0, 0.0])
        for side, down in zip(tip["side"][:-1], tip["down"][:-1], strict=True):
            self.assertGreater(side[2], 0.0)
            self.assertLess(down[1], 0.0)
        # A joint nearer the hip carries the tip farther.
        for turn, part, sign in (("side", 2, 1.0), ("down", 1, -1.0)):
            moved = [sign * row[part] for row in tip[turn]]
            self.assertEqual(moved, sorted(moved, reverse=True))

    def test_the_saved_file_agreed_with_the_joints_at_every_pose(self) -> None:
        check = self.rig["check"]
        self.assertEqual((check["bones"], check["numbers"], check["drivers"], check["meshes"]), (42, 123, 123, 79))
        self.assertEqual(check["poses"], {"rest": 1, "alone": 4 * 123, "together": 60, "beyond": 2 * 123})
        self.assertEqual(sorted(check["worst_m"]), sorted([*KINDS, "bone_matrix"]))
        self.assertLess(max(check["worst_m"].values()), check["tolerance_m"] / 10)
        self.assertEqual(check["corners"], sum(row[5] for rows in (self.found["tail"]["vertebra_rows"], self.found["tail"]["chevron_rows"]) for row in rows) + self.found["tail"]["hip_part"]["corners"])

    def test_every_row_of_the_pages_tables_is_what_the_tables_hold(self) -> None:
        for row in (*joint_rows(self.table), *steady_rows(self.table), *check_rows(self.rig)):
            with self.subTest(row=row):
                self.assertIn(row, self.page)

    def test_every_figure_the_page_states_in_a_sentence_is_what_the_tables_hold(self) -> None:
        for figure in figures(self.table, self.rig):
            with self.subTest(figure=figure):
                self.assertIn(figure, self.page)

    def test_the_pictures_the_page_shows_are_saved_beside_it(self) -> None:
        shown = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", self.page)
        self.assertEqual(shown, ["joints.webp", "ends.webp", "bent.webp"])
        self.assertEqual(sorted(path.name for path in REVIEW.iterdir()), ["README.md", "bent.webp", "ends.webp", "joints.webp", "rig.json", "tail.json"])

    def test_every_link_of_the_page_to_a_file_leads_to_one(self) -> None:
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", self.page):
            if not target.startswith("http"):
                with self.subTest(target=target):
                    self.assertTrue((REVIEW / target).exists())

    def test_the_page_says_what_the_bends_and_the_allowance_are_not(self) -> None:
        for said in ("not a range of motion", "No bone is moved", "Specialist review pending", "not a thickness of cartilage", "BHI 3033"):
            with self.subTest(said=said):
                self.assertIn(said, self.page)

    def test_the_figures_other_pages_quote_are_the_tables(self) -> None:
        check, series = self.rig["check"], self.table["series"]
        tried, worst = sum(check["poses"].values()), micrometres(max(check["worst_m"].values()))
        quoted = {
            ROOT / "README.md": [f"{series['joints']} joints", f"{check['bones']} bones", f"{tried} poses", f"within {worst} micrometres", "docs/bones/v6/README.md", "`just bones-tail`", "`just bones-tail-rig`", "`just bones-tail-check`", "`just bones-tail-view`"],
            ROOT / "ROADMAP.md": [f"{series['joints']} joints", f"{check['bones']} bones", f"{check['numbers']} numbers", f"{tried} poses", f"within {worst} micrometres", "docs/bones/v6/README.md"],
            ROOT / "docs" / "bones" / "v1" / "README.md": [f"{series['joints']} joints", "../v6/README.md"],
            ROOT / "docs" / "bones" / "v2" / "README.md": ["../v6/README.md"],
            ROOT / "CREDITS.md": ["docs/bones/v6/README.md", "10.1093/iob/obab026", "10.1098/rsos.250851"],
        }
        for path, wanted in quoted.items():
            text = path.read_text()
            for one in wanted:
                with self.subTest(path=path.name, one=one):
                    self.assertIn(one, text)


if __name__ == "__main__":
    unittest.main()
