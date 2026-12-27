"""The saved table of the armature built from the published leg, and every figure its page states.

Nothing is read from the archive here and Blender is not run: neither is in
the repository's tests. These tests read the table saved beside the page and
check that it hangs together, that it stands on the first bones study's
table, and that each row and each figure on the page is what the table holds.
"""

import json
import math
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "docs" / "bones" / "v2"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
# The right leg from the pelvis down, and its joints from the hip down.
CHAIN = ("pelvis", "femur", "tibiotarsus", "meta", "phalanx1", "pes", "ground")
JOINTS = ("hip", "knee", "ankle", "mtp", "phalanx_1", "foot")
KINDS = {
    "rest": "At rest",
    "alone": "One coordinate at a time, at four values across its range",
    "together": "Every coordinate at once, each drawn from its range",
    "beyond": "One coordinate pushed 20° past an end of its range",
}
# The first study's table keeps four significant figures.
KEPT = 1.5e-3


def degrees(value: float) -> str:
    return f"{value:g}°".replace("-", "−")


def metres(length: float) -> str:
    return f"{length:.3f} m"


def micrometres(length: float) -> str:
    return f"{1e6 * length:.2g}"


def carried(moved: list[float]) -> str:
    """Where a point went, in words: forward, up and to the right, leaving out what did not change."""
    said = [f"{words[part < 0]} {metres(abs(part))}" for part, words in zip(moved, (("forward", "back"), ("up", "down"), ("right", "left")), strict=True) if part]
    return ", ".join(said) or "stays"


def bone_rows(table: dict[str, Any]) -> list[str]:
    rig = table["rig"]
    rows = []
    for name in CHAIN:
        bone = rig["bones"][name]
        turned = ", ".join(f"`{one}`" for one, held in rig["coordinates"].items() if held["bone"] == name) or "nothing"
        hangs = f"`{bone['hangs_from']}` by `{bone['joint']}`" if bone["hangs_from"] else "nothing: it is the root"
        holds = ", ".join(f"`{one}`" for one in bone["holds"]) or "no mesh"
        rows.append(f"| `{name}` | {hangs} | {metres(bone['head'][1])} | {metres(bone['length'])} | {turned} | {holds} |")
    return rows


def coordinate_rows(table: dict[str, Any]) -> list[str]:
    rows = []
    for joint in JOINTS:
        for name, one in table["rig"]["coordinates"].items():
            if one["joint"] != joint:
                continue
            axis, low, high = one["turns"]
            moved = one["carries"]
            rows.append(
                f"| `{name}` | {degrees(one['range'][0])} to {degrees(one['range'][1])} | `{one['bone']}` about its {axis} | {degrees(low)} and {degrees(high)}"
                f" | {carried(moved['at_low'])} | {carried(moved['at_high'])} |"
            )
    return rows


def check_rows(table: dict[str, Any]) -> list[str]:
    check = table["check"]
    return [f"| {said} | {check['poses'][kind]} | {micrometres(check['worst_m'][kind])} |" for kind, said in KINDS.items()]


def stated(table: dict[str, Any]) -> list[str]:
    """Every figure the page states in a sentence, as the table gives it."""
    rig, check = table["rig"], table["check"]
    bones, coordinates = rig["bones"], rig["coordinates"]
    tried = sum(check["poses"].values())
    worst = max(check["worst_m"][kind] for kind in KINDS)
    meta, toe = bones["meta"], bones["phalanx1"]
    short = [toe["head"][k] - meta["head"][k] for k in range(3)]
    short[1] += meta["length"]
    out, turn_in = coordinates["hip_abduction"]["carries"]["at_high"], coordinates["hip_rotation"]["carries"]
    about = coordinates["hip_rotation"]["range"]
    return [
        f"{check['bones']} bones turned by the joint file's own {check['numbers']} coordinates",
        f"within {micrometres(worst)} micrometres of where the joint file puts it at {tried} poses",
        f"The armature has {check['bones']} bones, one for each segment of the joint file",
        f"{check['numbers']} numbers on the armature",
        f"set to {tried} poses",
        f"every one of the {check['corners']:,} corners of its {check['meshes']} bone meshes",
        f"lay within {micrometres(worst)} micrometres",
        f"{check['drivers']} drivers",
        f"a tolerance of {1000 * check['tolerance_m']:g} mm",
        f"no entry of any bone's matrix differs by more than {micrometres(check['worst_m']['bone_matrix'])} millionths",
        f"Blender {check['blender']}",
        f"its tail is {100 * math.hypot(short[0], short[2]):.0f} cm from the toe-base joint",
        f"carries the right foot {metres(out[2])} to the right and the left foot {metres(abs(coordinates['hip_abduction_L']['carries']['at_high'][2]))} to the left",
        f"{metres(abs(turn_in['at_low'][2]))} toward the midline at {degrees(about[0])} and {metres(turn_in['at_high'][2])} away from it at {degrees(about[1])}",
        f"`{rig['hangs_from']}` and `{rig['stands_in']}` are {metres(bones['pelvis']['length'])} long because the tool sets that length",
    ]


class SavedRigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads((REVIEW / "rig.json").read_text())
        cls.found = json.loads(FOUND.read_text())
        cls.page = (REVIEW / "README.md").read_text()
        cls.rig, cls.check = cls.table["rig"], cls.table["check"]

    def test_the_table_names_the_archive_the_first_study_read(self) -> None:
        self.assertEqual(self.table["version"], "bones-v2")
        self.assertEqual(self.table["source"]["leg"], self.found["sources"]["leg"])
        self.assertEqual(self.table["source"]["found_by"], "docs/bones/v1/bones.json")
        self.assertEqual(self.table["source"]["leg"]["licence"]["figshare"], "none stated")

    def test_there_is_a_bone_for_every_segment_hung_from_the_pelvis_with_parents_first(self) -> None:
        bones = self.rig["bones"]
        self.assertEqual(set(bones), set(self.found["leg"]["segments"]))
        self.assertEqual(self.rig["hangs_from"], "pelvis")
        seen: set[str | None] = {None}
        for name, bone in bones.items():
            self.assertIn(bone["hangs_from"], seen, name)
            seen.add(name)
        self.assertEqual([name for name, bone in bones.items() if bone["hangs_from"] is None], ["pelvis"])
        self.assertEqual({bone["joint"] for bone in bones.values()} - {None}, set(self.found["leg"]["joints"]))

    def test_a_bones_head_is_the_centre_the_first_study_read_for_its_joint(self) -> None:
        joints = self.found["leg"]["joints"]
        for name, bone in self.rig["bones"].items():
            if bone["joint"] is None:
                continue
            joint = joints[bone["joint"]]
            with self.subTest(bone=name):
                # The file runs from the ground up, so the bone below a joint is the segment the joint is written from.
                self.assertEqual({joint["from"], joint["to"]}, {name, bone["hangs_from"]})
                for mine, theirs in zip(bone["head"], joint["centre"], strict=True):
                    self.assertAlmostEqual(mine, theirs, delta=KEPT)
        # The pelvis hangs from nothing: its head is its segment's own origin, beside the right hip.
        self.assertAlmostEqual(self.rig["bones"]["pelvis"]["head"][1], joints["hip"]["centre"][1], delta=KEPT)

    def test_a_bone_runs_to_the_next_joint_along_one_axis_of_its_segment(self) -> None:
        bones = self.rig["bones"]
        for name, bone in bones.items():
            below = [one for one in bones.values() if one["hangs_from"] == name]
            sign, axis = (1 if bone["runs"][0] == "+" else -1), "XYZ".index(bone["runs"][1])
            with self.subTest(bone=name):
                if len(below) == 1:
                    self.assertAlmostEqual(sign * (below[0]["head"][axis] - bone["head"][axis]), bone["length"], delta=1e-6)
                else:
                    self.assertEqual((bone["runs"], bone["length"]), ("+X", 0.3))
        # The three long bones are as long as the first study found the joints apart.
        apart = self.found["leg"]["joint_to_joint"]
        for name, key in (("femur", "thigh"), ("tibiotarsus", "shank"), ("meta", "metatarsus")):
            if key in apart:
                self.assertAlmostEqual(bones[name]["length"], apart[key], delta=KEPT)

    def test_every_coordinate_keeps_its_published_range_and_rests_at_zero(self) -> None:
        coordinates = self.rig["coordinates"]
        self.assertEqual({name: one["range"] for name, one in coordinates.items()}, self.found["leg"]["coordinates"])
        for name, one in coordinates.items():
            joint = self.found["leg"]["joints"][one["joint"]]
            with self.subTest(coordinate=name):
                self.assertEqual(one["rest"], 0.0)
                self.assertIn(name, joint["turns_by"])
                self.assertEqual(self.rig["bones"][one["bone"]]["joint"], one["joint"])
                self.assertLessEqual(one["range"][0], 0.0)
                self.assertGreaterEqual(one["range"][1], 0.0)

    def test_a_bone_turns_degree_for_degree_about_one_axis_of_its_order(self) -> None:
        for name, one in self.rig["coordinates"].items():
            axis, low, high = one["turns"]
            order = self.rig["bones"][one["bone"]]["order"]
            with self.subTest(coordinate=name):
                self.assertEqual(sorted(order), ["X", "Y", "Z"])
                self.assertIn(axis, order)
                self.assertIn([low, high], ([one["range"][0], one["range"][1]], [-one["range"][0], -one["range"][1]]))
        # No two coordinates of one bone share an axis.
        held = [(one["bone"], one["turns"][0]) for one in self.rig["coordinates"].values()]
        self.assertEqual(len(held), len(set(held)))
        self.assertEqual({name for name, bone in self.rig["bones"].items() if bone["order"] is None}, {"pelvis"})

    def test_the_left_leg_is_the_right_one_mirrored(self) -> None:
        coordinates, bones = self.rig["coordinates"], self.rig["bones"]
        right = [name for name in coordinates if not name.endswith("_L")]
        self.assertEqual(len(right) * 2, len(coordinates))
        for name in right:
            mine, other = coordinates[name], coordinates[name + "_L"]
            axis, low, high = mine["turns"]
            # Flexion is about the axis across the body and is the same on both sides. The other two are reversed.
            sign = 1.0 if axis == "Z" else -1.0
            with self.subTest(coordinate=name):
                self.assertEqual(other["range"], mine["range"])
                self.assertEqual(other["turns"], [axis, sign * low or 0.0, sign * high or 0.0])
                for end in ("at_low", "at_high"):
                    there, here = other["carries"][end], mine["carries"][end]
                    self.assertEqual([there[0], there[1], -there[2] or 0.0], here)
        for name in CHAIN[1:-1]:
            mine, other = bones[name], bones[name + "_L"]
            self.assertEqual((other["runs"], other["length"], other["order"]), (mine["runs"], mine["length"], mine["order"]))
            self.assertEqual(other["head"][:2], mine["head"][:2])
        self.assertAlmostEqual(bones["femur"]["head"][2] - bones["femur_L"]["head"][2], self.found["leg"]["across"]["hips_apart"], delta=KEPT)

    def test_each_coordinate_carries_the_foot_the_way_its_name_says(self) -> None:
        moved = {name: one["carries"] for name, one in self.rig["coordinates"].items()}
        forward, up, right = 0, 1, 2
        for name, one in self.rig["coordinates"].items():
            self.assertEqual(one["carries"]["head_of"], "ground2" if name.endswith("_L") else "ground")
        # A coordinate at zero leaves the leg at rest.
        for name, one in self.rig["coordinates"].items():
            for end, value in zip(("at_low", "at_high"), one["range"], strict=True):
                if value == 0.0:
                    self.assertEqual(one["carries"][end], [0.0, 0.0, 0.0], name)
        self.assertGreater(moved["hip_extension"]["at_low"][forward], 2.0)
        self.assertLess(moved["hip_extension"]["at_high"][forward], -2.0)
        self.assertLess(moved["knee_angle"]["at_high"][forward], -2.0)
        self.assertGreater(moved["knee_angle"]["at_high"][up], 1.0)
        self.assertGreater(moved["ankle_angle"]["at_low"][up], 1.0)
        self.assertGreater(moved["mtp_angle"]["at_low"][up], 0.0)
        self.assertLess(moved["mtp_angle"]["at_high"][up], 0.0)
        self.assertGreater(moved["phalanx_angle"]["at_low"][up], 0.0)
        # Abduction is away from the body on both sides, varus toward the midline, and the ground turns where it is.
        self.assertGreater(moved["hip_abduction"]["at_high"][right], 2.0)
        self.assertLess(moved["hip_abduction_L"]["at_high"][right], -2.0)
        self.assertLess(moved["knee_varus"]["at_low"][right], 0.0)
        self.assertGreater(moved["knee_varus_L"]["at_low"][right], 0.0)
        self.assertLess(moved["hip_rotation"]["at_low"][right], 0.0)
        self.assertGreater(moved["hip_rotation"]["at_high"][right], 0.0)
        self.assertEqual(moved["toe_roll"], {"head_of": "ground", "at_low": [0.0, 0.0, 0.0], "at_high": [0.0, 0.0, 0.0]})
        for pair in (("hip_extension", "at_low"), ("knee_angle", "at_high"), ("ankle_angle", "at_low")):
            self.assertEqual(moved[pair[0]][pair[1]][right], 0.0)

    def test_the_check_counts_what_the_table_holds_and_passed(self) -> None:
        check, bones, coordinates = self.check, self.rig["bones"], self.rig["coordinates"]
        self.assertEqual(check["bones"], len(bones))
        self.assertEqual(check["numbers"], len(coordinates))
        self.assertEqual(check["drivers"], len(coordinates))
        self.assertEqual(check["meshes"], sum(len(bone["holds"]) for bone in bones.values()))
        kinds = self.found["leg"]["bone_files"]
        self.assertEqual({one for bone in bones.values() for one in bone["holds"]}, {name for name, file in kinds.items() if file["kind"] == "bone"})
        for name, bone in bones.items():
            for one in bone["holds"]:
                self.assertEqual(kinds[one]["segment"], name)
        self.assertEqual(check["corners"], sum(kinds[one]["corners"] for bone in bones.values() for one in bone["holds"]))
        self.assertEqual(check["poses"]["rest"], 1)
        self.assertEqual(check["poses"]["alone"], 4 * len(coordinates))
        self.assertEqual(check["poses"]["beyond"], 2 * len(coordinates))
        self.assertGreaterEqual(check["poses"]["together"], 100)
        self.assertEqual(set(check["worst_m"]), {*check["poses"], "bone_matrix"})
        for kind, worst in check["worst_m"].items():
            self.assertGreater(worst, 0.0, kind)
            self.assertLess(worst, check["tolerance_m"] / 10, kind)

    def test_every_row_of_the_pages_tables_is_what_the_table_holds(self) -> None:
        for row in (*bone_rows(self.table), *coordinate_rows(self.table), *check_rows(self.table)):
            with self.subTest(row=row):
                self.assertIn(row, self.page)

    def test_every_figure_the_page_states_in_a_sentence_is_what_the_table_holds(self) -> None:
        for figure in stated(self.table):
            with self.subTest(figure=figure):
                self.assertIn(figure, self.page)

    def test_the_pictures_the_page_shows_are_saved_beside_it(self) -> None:
        shown = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", self.page)
        self.assertEqual(shown, ["rig.webp", "ranges.webp"])
        for name in shown:
            self.assertGreater((REVIEW / name).stat().st_size, 20_000, name)
        self.assertEqual(sorted(path.name for path in REVIEW.iterdir()), ["README.md", "ranges.webp", "rig.json", "rig.webp"])

    def test_every_link_of_the_page_to_a_file_leads_to_one(self) -> None:
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", self.page):
            if target.startswith("http"):
                continue
            with self.subTest(link=target):
                self.assertTrue((REVIEW / target).resolve().exists())

    def test_the_figures_other_pages_quote_are_the_tables(self) -> None:
        check = self.check
        tried = sum(check["poses"].values())
        worst = micrometres(max(check["worst_m"][kind] for kind in KINDS))
        quoted = {
            ROOT / "README.md": [
                f"{check['bones']} bones turned by the joint file's own {check['numbers']} coordinates",
                f"within {worst} micrometres of where the joint file puts it at {tried} poses",
                f"with the reader at {tried} poses",
                "docs/bones/v2/README.md",
            ],
            ROOT / "ROADMAP.md": [f"{check['bones']} bones", f"{check['numbers']} coordinates", f"{tried} poses", f"within {worst} micrometres", "docs/bones/v2/README.md"],
            ROOT / "docs" / "bones" / "v1" / "README.md": [f"{check['bones']} bones", f"{tried} poses", f"within {worst} micrometres", "../v2/README.md"],
            ROOT / "CREDITS.md": ["docs/bones/v2/README.md", "simmToOpenSim"],
        }
        for path, figures in quoted.items():
            text = path.read_text()
            for figure in figures:
                with self.subTest(page=path.name, figure=figure):
                    self.assertIn(figure, text)

    def test_the_page_says_what_this_is_not_and_draws_no_plan(self) -> None:
        for said in (
            "not a gait",
            "Nothing here was measured on a moving animal",
            "SIMM was not run and OpenSim was not run",
            "Neither paper was read",
            "No specialist has reviewed this",
            "The adult's rig of 84 bones is untouched",
            "licence is not settled",
        ):
            with self.subTest(said=said):
                self.assertIn(said, self.page)
        self.assertNotRegex(self.page, r"(?im)^#+ .*next steps")


if __name__ == "__main__":
    unittest.main()
