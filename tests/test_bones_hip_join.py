"""Laying a model's two ilia on a scanned hip, and carrying its hip joints along.

Everything here is tried on made-up shapes. A lump whose two sides are
each the other mirrored stands for the scanned hip. Each ilium is one
side of it, moved into a frame of its own by a known turn and shift, with
a joint centre, a femur and a foot fixed to it. The tool must bring each
back. No deposit is read.
"""

from __future__ import annotations

import functools
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_hip_join as tool
from bones import bend, fit
from bones.straight import angle
from test_bones_fit import lump

FLIP = np.array([1.0, 1.0, -1.0])
# Where each side's ilium belongs in the hip's frame, from the frame the model has it in: a few degrees and about a metre.
BELONGS = {
    "right": fit.Placing(bend.about(np.array([1.0, 0.0, 0.0]), -3.0), np.array([0.9, -0.6, 0.05])),
    "left": fit.Placing(bend.about(np.array([1.0, 0.2, 0.0]), 4.0), np.array([0.95, -0.62, -0.04])),
}
# The right hip centre in the hip's frame, outside the lump, and how far the left one is from the right one mirrored, in the model.
CENTRE = np.array([0.1, -0.3, 0.45])
EXTRA = np.array([0.012, 0.016, 0.0])
DOWN = np.array([0.0, -1.0, 0.0])
# Where each foot is from its hip centre, in the hip's frame: the left one is not straight below, so the feet are not as far apart as the hips.
FEET = {"right": DOWN, "left": DOWN + np.array([0.0, 0.0, -0.1])}
# How far the hip's frame is moved across once all is made, so that the hip's middle is not at nought.
ACROSS = np.array([0.0, 0.0, 0.07])
PLAN = tool.Plan(points=3000, dense=240_000, steps=3000, along=(0.0, 0.03), up=(0.0,), across=(0.0,), rolls=(0.0, 5.0))
# How near a centre must come back, in the lump's units: the lump is 1.6 long.
NEAR = 0.004


def made() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The shapes as the first study would write them, and where each centre belongs in the hip's frame."""
    corners, faces = lump(even=True)
    middles = corners[faces].mean(axis=1)
    side = faces[middles[:, 2] > 0.02]
    small, small_faces = lump(6, 8)
    back = {name: placing.back() for name, placing in BELONGS.items()}
    held: dict[str, np.ndarray] = {
        "tail.hip.1.points": corners,
        "tail.hip.1.faces": faces.astype(np.float64),
        "tail.vertebra.1.points": small * 0.2 + np.array([-1.2, 0.0, 0.0]),
        "tail.vertebra.1.faces": small_faces.astype(np.float64),
        "leg.ilium_R3.asc.points": back["right"].put(corners),
        "leg.ilium_R3.asc.faces": side.astype(np.float64),
        "leg.ilium_L3.asc.points": back["left"].put(corners * FLIP),
        "leg.ilium_L3.asc.faces": side[:, ::-1].astype(np.float64),
        "leg.pubis3.asc.points": small,
        "leg.pubis3.asc.faces": small_faces.astype(np.float64),
        # The right femur hangs clear below the lump and the left one sits wholly inside it.
        "leg.femur.asc.points": back["right"].put(small * 0.15 + np.array([0.1, -0.75, 0.4])),
        "leg.femur.asc.faces": small_faces.astype(np.float64),
        "leg.femur_L.asc.points": back["left"].put(small * 0.1 + np.array([0.0, 0.0, -0.05])),
        "leg.femur_L.asc.faces": small_faces.astype(np.float64),
    }
    held["centre.hip"] = back["right"].put(CENTRE[None])[0]
    held["centre.hip_L"] = back["left"].put((CENTRE * FLIP)[None])[0] + EXTRA
    at = {"right": CENTRE, "left": BELONGS["left"].put(held["centre.hip_L"][None])[0]}
    held["centre.foot"] = back["right"].put((at["right"] + FEET["right"])[None])[0]
    held["centre.foot_L"] = back["left"].put((at["left"] + FEET["left"])[None])[0]
    # The hip's frame is then moved across, and one face of the hip is left out, as a scan is seldom closed.
    for name in ("tail.hip.1", "tail.vertebra.1"):
        held[f"{name}.points"] = held[f"{name}.points"] + ACROSS
    held["tail.hip.1.faces"] = held["tail.hip.1.faces"][1:]
    return held, {name: one + ACROSS for name, one in at.items()}


def first_table(held: dict[str, np.ndarray]) -> dict[str, object]:
    """As much of the first study's table as the tool reads."""
    source = {"what": "made up", "doi": "none", "paper": "none", "file": "none", "sha256": "none", "licence": {"datacite": "none"}}
    return {
        "sources": {"leg": dict(source), "tail": {**source, "other_specimen": "none"}},
        "leg": {"bone_files": {name: {"corners": len(held[f"leg.{name}.points"])} for name in ("ilium_R3.asc", "ilium_L3.asc")}},
        "tail": {"hip_part": {"corners": len(held["tail.hip.1.points"])}},
    }


@functools.cache
def studied() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], tool.Shapes, dict[str, dict], dict[str, tool.Laid]]:
    """The made-up shapes run through the study, once for every test here."""
    held, at = made()
    shapes = tool.Shapes(held)
    table, laid = tool.study(shapes, PLAN)
    return held, at, shapes, table, laid


class Made(unittest.TestCase):
    held: dict[str, np.ndarray]
    at: dict[str, np.ndarray]
    shapes: tool.Shapes
    table: dict[str, dict]
    laid: dict[str, tool.Laid]

    @classmethod
    def setUpClass(cls) -> None:
        cls.held, cls.at, cls.shapes, cls.table, cls.laid = studied()


class StudyTest(Made):
    def test_each_hip_centre_is_carried_to_where_it_belongs(self) -> None:
        for name in tool.SIDES:
            centre = self.table[name]["centre"]
            self.assertLess(float(np.linalg.norm(np.array(centre["carried"]) - self.at[name])), NEAR, name)
            np.testing.assert_allclose(centre["model"], self.held[tool.SIDES[name].centre])
        apart = self.table["both"]["hip_centres_apart"]
        self.assertAlmostEqual(apart["carried"], float(np.linalg.norm(self.at["right"] - self.at["left"])), delta=2 * NEAR)
        self.assertAlmostEqual(apart["model"], float(np.linalg.norm(self.held["centre.hip"] - self.held["centre.hip_L"])), places=12)
        self.assertAlmostEqual(apart["scanned_hip_wide"], float(np.ptp(self.held["tail.hip.1.points"][:, 2])), places=12)

    def test_each_ilium_is_turned_and_shifted_as_it_was_put_out(self) -> None:
        for name, belongs in BELONGS.items():
            found = self.laid[name].best.placing
            self.assertLess(angle(found.turn.T @ belongs.turn), 0.3, name)
            self.assertEqual(found.size, 1.0)
            placing = self.table[name]["placing"]
            np.testing.assert_allclose(placing["turn"], fit.about(found.turn))
            self.assertAlmostEqual(placing["turned"], angle(found.turn), places=12)
            np.testing.assert_allclose(placing["shift"], found.shift)

    def test_what_is_left_between_is_small_and_told_in_order(self) -> None:
        for name in tool.SIDES:
            left = self.table[name]["left_between"]
            self.assertLess(left["median_cm"], 0.3, name)
            self.assertLessEqual(left["median_cm"], left["nine_in_ten_cm"])
            self.assertLessEqual(left["nine_in_ten_cm"], left["most_cm"])
            best = self.laid[name].best
            self.assertAlmostEqual(left["counted_rms_cm"], 100 * best.near, places=12)
            self.assertAlmostEqual(left["most_cm"], 100 * float(best.apart.max()), places=12)
            self.assertAlmostEqual(left["median_cm"], 100 * float(np.median(best.apart)), places=12)
            self.assertAlmostEqual(left["nine_in_ten_cm"], 100 * float(np.percentile(best.apart, 90)), places=12)

    def test_the_startings_and_their_endings_are_counted(self) -> None:
        for name in tool.SIDES:
            told, laid = self.table[name], self.laid[name]
            settled = sum(1 for one in laid.fits if one.settled)
            self.assertEqual((told["starts"]["tried"], told["starts"]["settled"], told["points"]), (4, settled, 3000))
            self.assertEqual(told["starts"]["agree"], laid.endings[0].count)
            self.assertEqual(sum(ending.count for ending in laid.endings), settled)
            rows = told["endings"]
            self.assertEqual(rows[0]["centre_from_closest_cm"], 0.0)
            self.assertEqual([row["counted_rms_cm"] for row in rows], sorted(row["counted_rms_cm"] for row in rows))
            self.assertLessEqual(told["starts"]["steps"][0], told["starts"]["steps"][1])
            self.assertLessEqual(told["starts"]["steps"][1], PLAN.steps)

    def test_the_plan_and_the_hip_are_told(self) -> None:
        plan, hip = self.table["plan"], self.table["hip"]
        corners = len(self.held["tail.hip.1.points"])
        self.assertEqual((plan["points"], plan["hip_points"], plan["keep"], plan["steps"], plan["same"]), (3000, corners + 240_000, 0.8, 3000, 0.01))
        self.assertEqual((plan["shifts"], plan["rolls"]), ({"along": [0.0, 0.03], "up": [0.0], "across": [0.0]}, [0.0, 5.0]))
        self.assertEqual((hip["corners"], hip["open_edges"]), (corners, 3))
        points, faces = self.shapes.points(tool.HIP), self.shapes.faces(tool.HIP)
        given = fit.Onto(np.vstack([points, fit.spread(points, faces, 240_000, tool.ONTO)]))
        own = float(np.median(given.nearest(fit.spread(points, faces, 3000, tool.OWN))[0]))
        self.assertAlmostEqual(hip["own_surface_median_cm"], 100 * own, places=12)
        self.assertLess(hip["own_surface_median_cm"], 0.3)

    def test_a_centre_and_a_femur_are_measured_against_both_bones(self) -> None:
        hip = fit.Onto(self.held["tail.hip.1.points"])
        for name, side in tool.SIDES.items():
            centre, femur = self.table[name]["centre"], self.table[name]["femur"]
            own = self.held[f"{side.ilium}.points"]
            self.assertAlmostEqual(centre["to_own_ilium_cm"], 100 * float(np.linalg.norm(own - self.held[side.centre], axis=1).min()), places=9)
            self.assertAlmostEqual(centre["to_scanned_hip_cm"], 100 * float(hip.nearest(self.at[name][None])[0][0]), delta=100 * 2 * NEAR)
            self.assertFalse(centre["inside"])
            thigh = self.held[f"{side.femur}.points"]
            self.assertEqual(femur["corners"], len(thigh))
            # A femur is as far from a bone as its nearest corner is from that bone's nearest point.
            self.assertAlmostEqual(femur["to_own_ilium_cm"], 100 * float(np.linalg.norm(thigh[:, None] - own[None], axis=2).min()), places=9)
            given = tool.target(self.shapes, PLAN).onto.nearest(self.laid[name].best.placing.put(thigh))[0]
            self.assertAlmostEqual(femur["to_scanned_hip_cm"], 100 * float(given.min()), places=9)
            self.assertGreater(float(given.max()), float(given.min()) + 0.01)
        self.assertEqual(self.table["right"]["femur"]["inside"], 0)
        self.assertGreater(self.table["right"]["femur"]["to_scanned_hip_cm"], 10.0)
        self.assertEqual(self.table["left"]["femur"]["inside"], self.table["left"]["femur"]["corners"])

    def test_the_fit_started_again_with_one_thing_changed_stays_near(self) -> None:
        for name in tool.SIDES:
            runs = self.table[name]["moved_when"]
            self.assertEqual(sorted(runs), ["all_counted", "fewer_counted", "other_points", "size_free"])
            for what, run in runs.items():
                self.assertTrue(run["settled"], (name, what))
                self.assertLess(run["centre_moves_cm"], 1.0, (name, what))
                self.assertGreater(run["counted_rms_cm"], 0.0)
            self.assertEqual(runs["fewer_counted"]["share"], 0.6)
            self.assertAlmostEqual(runs["size_free"]["size"], 1.0, delta=0.03)
            self.assertNotIn("size", runs["other_points"])

    def test_how_the_two_sides_differ_is_told(self) -> None:
        differ = self.table["both"]["sides_differ"]
        right, left = self.at["right"], self.at["left"]
        self.assertAlmostEqual(differ["along_cm"], 100 * (left[0] - right[0]), delta=100 * 2 * NEAR)
        self.assertAlmostEqual(differ["up_cm"], 100 * (left[1] - right[1]), delta=100 * 2 * NEAR)
        # The lump's two sides are each the other mirrored, so its middle across is where its frame was moved to.
        self.assertAlmostEqual(differ["from_the_middle_cm"]["right"], 100 * (right[2] - ACROSS[2]), delta=100 * NEAR)
        self.assertAlmostEqual(differ["from_the_middle_cm"]["left"], 100 * (ACROSS[2] - left[2]), delta=100 * NEAR)
        self.assertAlmostEqual(differ["turn_between"], angle(BELONGS["left"].turn.T @ BELONGS["right"].turn), delta=0.5)

    def test_the_models_left_side_is_measured_against_its_right_mirrored(self) -> None:
        sides = self.table["both"]["model_sides"]
        self.assertLess(sides["left_ilium_from_right_mirrored_mm"], 1e-6)
        self.assertAlmostEqual(sides["left_centre_from_right_mirrored_cm"], 100 * float(np.linalg.norm(EXTRA)), places=6)

    def test_feet_and_femora_are_told_three_ways(self) -> None:
        feet, femora = self.table["both"]["feet_apart"], self.table["both"]["femora_least_apart_cm"]
        self.assertAlmostEqual(feet["model"], float(np.linalg.norm(self.held["centre.foot"] - self.held["centre.foot_L"])), places=12)
        # Carried whole, each foot is where it was made from its hip centre in the hip's frame.
        whole = [self.at[name] + FEET[name] for name in ("right", "left")]
        self.assertAlmostEqual(feet["carried_whole"], float(np.linalg.norm(whole[0] - whole[1])), delta=0.015)
        self.assertNotAlmostEqual(feet["carried_whole"], self.table["both"]["hip_centres_apart"]["carried"], delta=0.05)
        midway = fit.halfway(BELONGS["right"].turn, BELONGS["left"].turn)
        alike = [self.at[name] + midway @ BELONGS[name].turn.T @ FEET[name] for name in ("right", "left")]
        self.assertAlmostEqual(feet["turned_alike"], float(np.linalg.norm(alike[0] - alike[1])), delta=0.015)
        self.assertNotAlmostEqual(feet["turned_alike"], feet["carried_whole"], delta=0.03)
        for way in ("model", "carried_whole", "turned_alike"):
            self.assertGreater(femora[way], 0.0)
        between = self.held["leg.femur.asc.points"][:, None] - self.held["leg.femur_L.asc.points"][None]
        self.assertAlmostEqual(femora["model"], 100 * float(np.linalg.norm(between, axis=2).min()), places=9)
        turned = self.table["both"]["turned_alike"]
        self.assertAlmostEqual(turned["turned"], angle(midway), delta=0.3)

    def test_legs_hung_alike_keep_each_hip_centre_where_its_ilium_carried_it(self) -> None:
        hung = tool.hung(self.shapes, self.laid)
        np.testing.assert_array_equal(hung["right"].turn, hung["left"].turn)
        for name, side in tool.SIDES.items():
            centre = self.held[side.centre]
            np.testing.assert_allclose(hung[name].put(centre[None])[0], self.laid[name].best.placing.put(centre[None])[0], atol=1e-12)


class JoinedTest(Made):
    def test_every_bone_is_written_in_the_hips_frame(self) -> None:
        out = tool.joined(self.shapes, self.laid)
        hung = tool.hung(self.shapes, self.laid)
        for name in ("tail.hip.1", "tail.vertebra.1"):
            np.testing.assert_array_equal(out[f"{name}.points"], self.held[f"{name}.points"])
            self.assertEqual(out[f"{name}.faces"].dtype, np.int64)
        for name, side in tool.SIDES.items():
            np.testing.assert_allclose(out[f"laid.{name}.points"], self.laid[name].best.placing.put(self.held[f"{side.ilium}.points"]))
            np.testing.assert_allclose(out[f"{side.femur}.points"], hung[name].put(self.held[f"{side.femur}.points"]))
            np.testing.assert_allclose(out[side.centre], hung[name].put(self.held[side.centre][None])[0])
            np.testing.assert_allclose(out[side.foot], hung[name].put(self.held[side.foot][None])[0])
        # The model's own pelvis is left out: the scan has a hip, and the ilia are there as they were laid.
        self.assertEqual(sorted(key for key in out if "ilium" in key or "pubis" in key or "ischium" in key), [])
        self.assertEqual(len(out), 2 * 6 + 4)


class MainTest(Made):
    def run_main(self, folder: Path, *more: str) -> str:
        said = io.StringIO()
        with mock.patch.object(tool, "study", return_value=(self.table, self.laid)), redirect_stdout(said):
            tool.main(["--shapes", str(folder / "bones.npz"), "--bones", str(folder / "bones.json"), "--out", str(folder / "out"), *more])
        return said.getvalue()

    def test_the_table_is_written_and_read_again_and_a_changed_one_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            np.savez(folder / "bones.npz", **self.held)
            (folder / "bones.json").write_text(json.dumps(first_table(self.held)), encoding="utf-8")
            said = self.run_main(folder, "--build", str(folder / "built"))
            self.assertIn("wrote join.json", said)
            self.assertIn("apart and not", said)
            saved = json.loads((folder / "out" / "join.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["version"], "bones-v10")
            self.assertEqual(sorted(saved), ["about", "both", "hip", "left", "plan", "right", "source", "version"])
            self.assertEqual(saved["source"]["tail"]["other_specimen"], "none")
            self.assertEqual(sorted(saved["source"]["leg"]), ["doi", "file", "licence", "paper", "sha256", "what"])
            with np.load(folder / "built" / "joined.npz") as built:
                self.assertEqual(len(built.files), 16)
            self.assertIn("agrees with join.json", self.run_main(folder, "--verify"))
            saved["right"]["centre"]["carried"][0] += 0.001
            (folder / "out" / "join.json").write_text(json.dumps(saved), encoding="utf-8")
            with self.assertRaises(SystemExit) as failed:
                self.run_main(folder, "--verify")
            self.assertIn("right.centre.carried", str(failed.exception))

    def test_shapes_that_are_not_the_first_studys_are_refused(self) -> None:
        told = first_table(self.held)
        tool.agreed(self.shapes, told)
        told["tail"]["hip_part"]["corners"] += 1  # type: ignore[index]
        with self.assertRaises(SystemExit):
            tool.agreed(self.shapes, told)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            np.savez(folder / "bones.npz", **self.held)
            (folder / "bones.json").write_text(json.dumps(told), encoding="utf-8")
            with self.assertRaises(SystemExit) as failed:
                self.run_main(folder)
            self.assertIn("corners", str(failed.exception))
            self.assertFalse((folder / "out").exists())

    def test_a_side_is_started_from_every_shift_and_roll_of_the_plan(self) -> None:
        plan = tool.Plan(along=(0.0, 0.3), up=(0.0, 0.05), across=(0.0, 0.11), rolls=(0.0, 20.0))
        points, hip = self.held["leg.ilium_R3.asc.points"][:200], self.held["tail.hip.1.points"]
        for name, side in tool.SIDES.items():
            found = tool.starting(points, hip, side, plan)
            self.assertEqual(len(found), 16)
            # The first starting only sets the ilium's middle on the middle of its side of the hip.
            middle = found[0].put(points).mean(axis=0)
            half = hip[side.sign * (hip[:, 2] - ACROSS[2]) > 0]
            np.testing.assert_allclose(middle, half.mean(axis=0), atol=1e-12)
            np.testing.assert_array_equal(found[0].turn, np.eye(3))
            # The rest are shifted along x, up y and across z, the last of them changing soonest.
            shifts = [one.put(points).mean(axis=0) - middle for one in found]
            want = [(a, u, z) for a in (0.0, 0.3) for u in (0.0, 0.05) for z in (0.0, 0.11)]
            np.testing.assert_allclose(shifts, want + want, atol=1e-12)
            # And the second half are rolled about the length of the body first, about the ilium's middle.
            for one in found[8:]:
                np.testing.assert_allclose(one.turn, bend.about(np.array([1.0, 0.0, 0.0]), 20.0), atol=1e-12)
            self.assertEqual(name, "right" if side.sign > 0 else "left")

    def test_each_fit_is_run_as_the_plan_says(self) -> None:
        plan = tool.Plan(points=300, dense=2000, keep=0.7, fewer=0.5, steps=40, along=(0.0, 0.01), up=(0.0,), across=(0.0,), rolls=(0.0,), same=0.02)
        hip, side, laid = tool.target(self.shapes, plan), tool.SIDES["right"], self.laid["right"]
        with mock.patch.object(fit, "many", return_value=laid.fits) as many, mock.patch.object(fit, "endings", wraps=fit.endings) as endings:
            again = tool.lay(self.shapes, hip, side, plan)
        fits, probe, same = endings.call_args.args
        self.assertIs(fits, laid.fits)
        np.testing.assert_array_equal(probe, self.shapes.at(side.centre))
        self.assertEqual(same, 0.02)
        points, onto, starting, *rest = many.call_args.args
        self.assertEqual((points.shape, onto, len(starting), rest), ((300, 3), hip.onto, 2, [0.7, False, 40]))
        np.testing.assert_array_equal(points, fit.spread(self.shapes.points(side.ilium), self.shapes.faces(side.ilium), 300, tool.ILIUM))
        self.assertIs(again.best, laid.best)
        with mock.patch.object(fit, "settle", wraps=fit.settle) as settle:
            tool.moved_when(self.shapes, hip, side, laid, plan)
        calls = [call.args for call in settle.call_args_list]
        self.assertEqual([(args[3], args[4], args[5]) for args in calls], [(0.5, False, 40), (1.0, False, 40), (0.7, False, 40), (0.7, True, 40)])
        for args in calls:
            self.assertIs(args[1], hip.onto)
            self.assertIs(args[2], laid.best.placing)
        self.assertEqual([args[0] is laid.points for args in calls], [True, True, False, True])
        np.testing.assert_array_equal(calls[2][0], fit.spread(self.shapes.points(side.ilium), self.shapes.faces(side.ilium), 300, tool.OTHER))

    def test_a_side_none_of_whose_startings_settle_is_refused(self) -> None:
        with self.assertRaises(SystemExit) as failed:
            tool.study(self.shapes, tool.Plan(points=300, dense=2000, steps=1, along=(0.0,), up=(0.0,), across=(0.0,), rolls=(0.0,)))
        self.assertIn("settled", str(failed.exception))


if __name__ == "__main__":
    unittest.main()
