"""The saved table of the bones study, and every figure its page states.

Nothing is read from an archive here: the two deposits are not in the
repository. These tests read the table saved beside the review page and
check that it hangs together, that it names the archives the tool checks
for, and that each row and each figure on the page is what the table holds.
"""

import json
import math
import re
import sys
import unittest
from itertools import pairwise
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bones_inventory as inventory

REVIEW = ROOT / "docs" / "bones" / "v1"
HULLS = ROOT / "species" / "tyrannosaurus-rex" / "reviews" / "refit-v1" / "skeleton.json"
# The right leg's joints from the hip down, and what each segment is called on the page.
JOINTS = ("hip", "knee", "ankle", "mtp", "phalanx_1", "foot")
CALLED = {"pelvis": "pelvis", "femur": "femur", "tibiotarsus": "tibiotarsus", "meta": "metatarsus", "phalanx1": "first phalanx", "pes": "toe", "ground": "ground"}
# The table keeps four significant figures, so a sum of its entries may be off by this much.
KEPT = 1.5e-3


def metres(length: float) -> str:
    return f"{length:.3f} m"


def cm(length: float) -> str:
    return f"{100 * length:.1f} cm"


def degrees(low: float, high: float) -> str:
    return f"{low:g}° to {high:g}°".replace("-", "−")


def beside_one(ratio: float) -> str:
    return f"{abs(ratio - 1) * 100:.1f}% {'longer' if ratio > 1 else 'shorter'}"


def joint_rows(table: dict[str, Any]) -> list[str]:
    leg = table["leg"]
    rows = []
    for name in JOINTS:
        joint = leg["joints"][name]
        turns = ", ".join(f"`{one}` {degrees(*leg['coordinates'][one])}" for one in joint["turns_by"])
        rows.append(f"| `{name}` | {CALLED[joint['to']]} on {CALLED[joint['from']]} | {turns} | {metres(joint['centre'][1])} |")
    return rows


def length_rows(table: dict[str, Any]) -> list[str]:
    b = table["beside"]
    rows = [
        f"| {said} | {metres(b[key]['joint_to_joint'])} | {metres(b[key]['rule_on_bones'])}, {beside_one(b[key]['rule_over_joints'])} | {metres(b[key]['hulls'])} |"
        for said, key in (("Thigh, hip to knee", "thigh"), ("Shank, knee to ankle", "shank"), ("Hip to ankle", "hip_to_ankle"))
    ]
    ratio = b["thigh_over_shank"]
    rows.append(f"| Thigh over shank | {ratio['joint_to_joint']:.3f} | {ratio['rule_on_bones']:.3f} | {ratio['hulls']:.3f} |")
    rows.append(f"| Metatarsus, ankle to the base of the toe | {metres(b['metatarsus']['joint_to_joint'])} | not applied: the model's toe lies flat | {metres(b['metatarsus']['hulls'])} |")
    return rows


def rule_rows(table: dict[str, Any]) -> list[str]:
    rule, ends = table["leg"]["rule_joints"], table["leg"]["bone_ends"]
    return [
        f"| Hip | the top of the femur | {cm(rule['hip_above_centre'])} above | the femur rises {cm(ends['femur_top_above_hip'])} above the centre its head turns about |",
        (
            f"| Knee | half way between the bottom of the femur and the top of the shank | {cm(rule['knee_below_centre'])} below |"
            f" the femur ends {cm(ends['femur_bottom_below_knee'])} below the centre and the shank begins {cm(ends['shank_top_below_knee'])} below it |"
        ),
        (
            f"| Ankle | half way between the bottom of the shank and the top of the metatarsus | {cm(rule['ankle_below_centre'])} below |"
            f" the shank ends {cm(ends['shank_bottom_above_ankle'])} above the centre and the metatarsus begins {cm(ends['metatarsus_top_below_ankle'])} below it |"
        ),
    ]


def tail_rows(table: dict[str, Any]) -> list[str]:
    tail = table["tail"]
    hip, series = tail["hip_part"], tail["series"]
    first, last = tail["vertebra_rows"][0], tail["vertebra_rows"][-1]
    under, end = tail["chevron_rows"][0], tail["chevron_rows"][-1]
    return [
        f"| The file | {tail['triangles']:,} triangles in {tail['surfaces']} separate surfaces, {tail['closed_surfaces']} of them closed |",
        f"| The hip part, the one surface not closed | {hip['corners']:,} corners; {metres(hip['length'])} long, {metres(hip['width'])} wide, {metres(hip['height'])} high |",
        f"| Behind it | {tail['vertebrae']} vertebrae in the upper row and {tail['chevrons']} chevrons in the lower |",
        f"| First vertebra | {metres(first[2])} long, {metres(first[3])} wide, {metres(first[4])} high; its centre {metres(series['first_centre_behind_front_of_hip_part'])} behind the front of the hip part |",
        f"| Last vertebra | {cm(last[2])} long, {cm(last[3])} wide, {cm(last[4])} high |",
        f"| First and last chevron | {cm(under[4])} and {cm(end[4])} high |",
        (
            f"| The row of vertebrae | {metres(series['fore_and_aft'])} from the front of the first to the back of the last; {metres(series['through_the_centres'])} along the line through their centres,"
            f" which drops {metres(series['drop_from_first_centre_to_last'])} from first to last |"
        ),
        f"| The tip | {metres(series['tip_behind_front_of_hip_part'])} behind the front of the hip part |",
    ]


def sentences(table: dict[str, Any]) -> list[str]:
    """Each sentence of the page that states a figure outside its tables."""
    leg, tail, b = table["leg"], table["tail"], table["beside"]
    files = leg["bone_files"]
    bones = [name for name, one in files.items() if one["kind"] == "bone"]
    mirrors = sorted(name for name, one in files.items() if one["mirror_of"] and one["kind"] == "bone")
    rule, across = leg["rule_joints"], leg["across"]
    return [
        f"the refits' rule puts the hip {cm(rule['hip_above_centre'])} above and the knee {cm(rule['knee_below_centre'])} below the joint centres its authors published",
        f"puts the hip {cm(rule['hip_above_centre'])} above the centre the published model turns the femur about and the knee {cm(rule['knee_below_centre'])} below its centre",
        f"the thigh comes out {beside_one(b['thigh']['rule_over_joints'])} and the shank {beside_one(b['shank']['rule_over_joints'])}",
        f"a thigh {b['thigh_over_shank']['rule_on_bones']:.3f} times its shank where the joints give {b['thigh_over_shank']['joint_to_joint']:.3f}",
        f"The hulls give {b['thigh_over_shank']['hulls']:.3f} by the same rule",
        f"{tail['vertebrae']} vertebrae and {tail['chevrons']} chevrons",
        f"holds {len(files)} bone files. {len(bones)} are meshes of bones and {len(files) - len(bones)} are stand-ins",
        f"{len(leg['joints'])} joints and {len(leg['coordinates'])} coordinates",
        f"The left leg's {len(mirrors)} bones are their right ones mirrored: {', '.join(f'`{name}`' for name in mirrors)}",
        f"its hip centre stands {metres(leg['joint_to_joint']['hip_above_ground'])} above the ground",
        f"The straight line from ankle to the base of the toe is {metres(leg['joint_to_joint']['metatarsus_straight'])}",
        f"the hulls' thigh and shank are {b['thigh']['hulls_over_rule']} and {b['shank']['hulls_over_rule']} of them",
        f"Set level at the ankle, the hulls' knee lies {cm(b['shank']['joint_to_joint'] - b['shank']['hulls'])} below the published one and their hip {cm(b['hip_to_ankle']['hulls'] - b['hip_to_ankle']['joint_to_joint'])} above",
        f"From the hip down, the hulls' knee is {cm(b['knee_below_hip']['hulls_lower_by'])} lower",
        f"The model's two hip centres are {metres(across['hips_apart'])} apart and its right femur reaches {cm(across['right_femur_past_the_middle'])} past the middle",
        f"its whole pelvis is {metres(across['pelvis_width'])} wide",
        f"The hulls' hips are {metres(b['hips_apart']['hulls'])} apart",
        f"The model's right ilium is {metres(files['ilium_R3.asc']['size'][0])} long and {metres(files['ilium_R3.asc']['size'][1])} high",
        f"The scan's hip part is {metres(tail['hip_part']['length'])} long, {metres(tail['hip_part']['height'])} high and {metres(tail['hip_part']['width'])} wide",
    ]


class SavedTableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads((REVIEW / "bones.json").read_text(encoding="utf-8"))
        cls.page = (REVIEW / "README.md").read_text(encoding="utf-8")
        cls.flat = re.sub(r"\s+", " ", cls.page)

    def said(self, words: str) -> None:
        self.assertIn(re.sub(r"\s+", " ", words), self.flat)

    def test_the_table_names_the_archives_the_tool_checks_for(self) -> None:
        self.assertEqual(self.table["version"], inventory.VERSION)
        sources = self.table["sources"]
        self.assertEqual({name: sources[name] for name in ("leg", "tail")}, {"leg": inventory.LEG, "tail": inventory.TAIL})
        # The hulls are the ones the first refit read, named as its own table names them.
        self.assertEqual(sources["hulls"], json.loads(HULLS.read_text(encoding="utf-8"))["source"])
        self.assertEqual(sorted(sources), ["hulls", "leg", "tail"])
        for source in (inventory.LEG, inventory.TAIL):
            self.assertRegex(str(source["sha256"]), r"^[0-9a-f]{64}$")
            self.said(f"`{source['file']}`, {source['bytes']:,} bytes, SHA-256 `{str(source['sha256'])[:8]}…{str(source['sha256'])[-8:]}`")
            self.said(f"https://doi.org/{source['doi']}")
            self.said(f"https://doi.org/{source['paper']}")

    def test_the_two_records_of_the_legs_licence_are_kept_apart(self) -> None:
        licence = inventory.LEG["licence"]
        assert isinstance(licence, dict)
        self.assertEqual((licence["datacite"], licence["figshare"], licence["readme"]), ("CC-BY-4.0", "none stated", "none stated"))
        self.said("The two records of its licence disagree")
        self.said("figshare's own record of the deposit states no licence")

    def test_every_bone_a_segment_carries_is_a_file_of_the_archive(self) -> None:
        leg = self.table["leg"]
        carried = [bone for bones in leg["segments"].values() for bone in bones]
        self.assertEqual(len(carried), len(set(carried)))
        for bone in carried:
            self.assertEqual(leg["bone_files"][bone]["segment"], next(name for name, bones in leg["segments"].items() if bone in bones))
        kinds = [one["kind"] for one in leg["bone_files"].values()]
        self.assertEqual((len(kinds), kinds.count("bone"), kinds.count("stand-in")), (23, 14, 9))
        # Every mesh of a bone is carried by a segment, so the picture draws all fourteen.
        self.assertEqual(sum(one["kind"] == "bone" and one["segment"] is not None for one in leg["bone_files"].values()), 14)
        # Every bone of the left leg is its right one mirrored, and no other bone is a mirror.
        self.assertEqual(
            {name: one["mirror_of"] for name, one in leg["bone_files"].items() if one["mirror_of"] and one["kind"] == "bone"},
            {name: name.replace("_L.asc", ".asc") for name, one in leg["bone_files"].items() if one["kind"] == "bone" and name.endswith("_L.asc")},
        )
        for name, one in leg["bone_files"].items():
            if one["mirror_of"]:
                self.assertEqual((one["corners"], one["faces"]), (leg["bone_files"][one["mirror_of"]]["corners"], leg["bone_files"][one["mirror_of"]]["faces"]), name)

    def test_the_lengths_between_joints_are_the_joint_files_own_translations(self) -> None:
        leg = self.table["leg"]
        lengths, joints = leg["joint_to_joint"], leg["joints"]
        self.assertEqual(lengths["thigh"], joints["knee"]["translation"][1])
        self.assertEqual(lengths["shank"], joints["ankle"]["translation"][1])
        self.assertEqual(lengths["metatarsus"], joints["mtp"]["translation"][1])
        self.assertAlmostEqual(lengths["metatarsus_straight"], math.hypot(*joints["mtp"]["translation"]), delta=KEPT)
        self.assertEqual(lengths["hip_above_ground"], joints["hip"]["centre"][1])
        self.assertAlmostEqual(joints["hip"]["centre"][1] - joints["knee"]["centre"][1], lengths["thigh"], delta=KEPT)
        self.assertAlmostEqual(joints["knee"]["centre"][1] - joints["ankle"]["centre"][1], lengths["shank"], delta=KEPT)
        for name, joint in joints.items():
            # Every joint translates last, which is what puts its centre at the lower segment's origin.
            self.assertEqual(joint["order"], "r1 r3 r2 t" if name.startswith("foot") else "r3 r1 r2 t", name)
            for turn in joint["turns_by"]:
                self.assertIn(turn, leg["coordinates"])
        self.assertEqual(sorted(one for joint in joints.values() for one in joint["turns_by"]), sorted(leg["coordinates"]))

    def test_the_rule_on_the_bones_is_the_joints_and_the_bones_ends(self) -> None:
        leg = self.table["leg"]
        rule, ends, lengths, on = leg["rule_joints"], leg["bone_ends"], leg["joint_to_joint"], leg["rule_on_bones"]
        self.assertEqual(rule["hip_above_centre"], ends["femur_top_above_hip"])
        self.assertAlmostEqual(rule["knee_below_centre"], (ends["femur_bottom_below_knee"] + ends["shank_top_below_knee"]) / 2, delta=1e-4)
        self.assertAlmostEqual(rule["ankle_below_centre"], (ends["metatarsus_top_below_ankle"] - ends["shank_bottom_above_ankle"]) / 2, delta=1e-4)
        self.assertAlmostEqual(on["thigh"], lengths["thigh"] + rule["hip_above_centre"] + rule["knee_below_centre"], delta=KEPT)
        self.assertAlmostEqual(on["shank"], lengths["shank"] - rule["knee_below_centre"] + rule["ankle_below_centre"], delta=KEPT)
        # Every bone ends within a few centimetres of the joint it meets, which is what the reading of the joint file rests on.
        self.assertLess(max(abs(end) for end in ends.values()), 0.1)

    def test_the_three_ways_are_set_side_by_side_as_the_table_says(self) -> None:
        leg, b = self.table["leg"], self.table["beside"]
        hulls = json.loads(HULLS.read_text(encoding="utf-8"))
        for name in ("thigh", "shank"):
            self.assertEqual(b[name]["joint_to_joint"], leg["joint_to_joint"][name])
            self.assertEqual(b[name]["rule_on_bones"], leg["rule_on_bones"][name])
            self.assertEqual(b[name]["hulls"], hulls["lengths"][name])
            self.assertAlmostEqual(b[name]["rule_over_joints"], b[name]["rule_on_bones"] / b[name]["joint_to_joint"], delta=KEPT)
            self.assertAlmostEqual(b[name]["hulls_over_rule"], b[name]["hulls"] / b[name]["rule_on_bones"], delta=KEPT)
        self.assertEqual(b["metatarsus"]["hulls"], hulls["lengths"]["metatarsus"])
        self.assertEqual(b["hips_apart"], {"model": leg["across"]["hips_apart"], "hulls": hulls["widths"]["hip_apart"]})
        for way in ("joint_to_joint", "rule_on_bones", "hulls"):
            self.assertAlmostEqual(b["hip_to_ankle"][way], b["thigh"][way] + b["shank"][way], delta=KEPT)
            self.assertAlmostEqual(b["thigh_over_shank"][way], b["thigh"][way] / b["shank"][way], delta=KEPT)
        self.assertAlmostEqual(b["knee_below_hip"]["hulls_lower_by"], b["thigh"]["hulls"] - b["thigh"]["joint_to_joint"], delta=KEPT)
        # The finding: the rule lengthens the thigh and shortens the shank on the same bones, and the hulls keep the rule's proportion.
        self.assertGreater(b["thigh"]["rule_over_joints"], 1.1)
        self.assertLess(b["shank"]["rule_over_joints"], 1.0)
        self.assertLess(b["thigh_over_shank"]["joint_to_joint"], 1.0)
        self.assertAlmostEqual(b["thigh_over_shank"]["hulls"], b["thigh_over_shank"]["rule_on_bones"], delta=0.01)

    def test_the_tail_is_one_hip_part_and_two_rows_in_order(self) -> None:
        tail = self.table["tail"]
        self.assertEqual((len(tail["vertebra_rows"]), len(tail["chevron_rows"])), (tail["vertebrae"], tail["chevrons"]))
        self.assertEqual(tail["surfaces"], 1 + tail["vertebrae"] + tail["chevrons"])
        self.assertEqual((tail["surfaces"] - tail["closed_surfaces"], tail["not_closed"]), (1, ["hip part 1"]))
        for rows in (tail["vertebra_rows"], tail["chevron_rows"]):
            places = [row[0] for row in rows]
            self.assertEqual(places, sorted(places))
            self.assertEqual(len(set(places)), len(places))
        # Each chevron hangs below the vertebrae either side of it.
        for place, height, *_ in tail["chevron_rows"]:
            near = min(tail["vertebra_rows"], key=lambda row: abs(row[0] - place))
            self.assertLess(height, near[1])
        series, rows = tail["series"], tail["vertebra_rows"]
        self.assertEqual(series["first_centre_behind_front_of_hip_part"], rows[0][0])
        self.assertAlmostEqual(series["drop_from_first_centre_to_last"], rows[0][1] - rows[-1][1], delta=KEPT)
        self.assertAlmostEqual(series["fore_and_aft"], rows[-1][0] - rows[0][0] + (rows[0][2] + rows[-1][2]) / 2, delta=KEPT)
        strung = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairwise(rows))
        self.assertGreaterEqual(series["through_the_centres"] + KEPT, strung)
        self.assertLess(series["through_the_centres"], strung * 1.01)
        self.assertAlmostEqual(series["tip_behind_front_of_hip_part"], rows[-1][0] + rows[-1][2] / 2, delta=KEPT)

    def test_every_row_of_the_pages_tables_is_what_the_table_holds(self) -> None:
        for rows in (joint_rows(self.table), length_rows(self.table), rule_rows(self.table), tail_rows(self.table)):
            for row in rows:
                with self.subTest(row=row[:60]):
                    self.assertIn(row, self.page)

    def test_every_figure_the_page_states_in_a_sentence_is_what_the_table_holds(self) -> None:
        for words in sentences(self.table):
            with self.subTest(words=words[:60]):
                self.said(words)

    def test_the_pictures_the_page_shows_are_saved_beside_it(self) -> None:
        shown = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", self.page)
        self.assertEqual(shown, ["deposits.webp", "joints.webp"])
        for name in shown:
            self.assertGreater((REVIEW / name).stat().st_size, 10_000)
        for target in re.findall(r"\]\((?!https?:)([^)#]+)(?:#[^)]*)?\)", self.page):
            self.assertTrue((REVIEW / target).exists(), target)

    def test_the_figures_other_pages_quote_are_the_tables(self) -> None:
        leg, tail, b = self.table["leg"], self.table["tail"], self.table["beside"]
        rule = leg["rule_joints"]
        quoted = (
            f"the hip {cm(rule['hip_above_centre'])} above",
            f"the knee {cm(rule['knee_below_centre'])} below",
            f"{beside_one(b['thigh']['rule_over_joints'])} and the shank {beside_one(b['shank']['rule_over_joints'])}",
        )
        counted = (f"{len(leg['joints'])} joints with centres, axes and ranges", f"{tail['vertebrae']} vertebrae and {tail['chevrons']} chevrons")
        pages = {
            "README.md": quoted,
            "ROADMAP.md": (*quoted, *counted),
            "species/tyrannosaurus-rex/reviews/refit-v1/README.md": quoted,
        }
        for name, each in pages.items():
            text = re.sub(r"\s+", " ", (ROOT / name).read_text(encoding="utf-8"))
            self.assertIn("docs/bones/v1/README.md", text, name)
            for words in each:
                with self.subTest(page=name, words=words):
                    self.assertIn(words, text)
        credits = (ROOT / "CREDITS.md").read_text(encoding="utf-8")
        for source in (inventory.LEG, inventory.TAIL):
            self.assertIn(f"https://doi.org/{source['doi']}", credits)
        self.assertIn("The two records of its licence disagree", credits)

    def test_the_page_says_what_was_not_read_and_draws_no_plan(self) -> None:
        self.said("was not taken from the SIMM manual")
        orders = [joint["order"] for joint in self.table["leg"]["joints"].values()]
        self.said(f"{orders.count('r3 r1 r2 t')} have the order `r3 r1 r2 t` and the {orders.count('r1 r3 r2 t')} that set a toe on the ground `r1 r3 r2 t`")
        self.said("Neither paper was read")
        self.said("Specialist review pending")
        self.assertNotRegex(self.page, r"(?im)^#+ .*next steps")


if __name__ == "__main__":
    unittest.main()
