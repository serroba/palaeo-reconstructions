"""The adult's skin on one stride of three walks, on the made-up bones and the made-up skin of boxes the skin's own tests use. No deposit and no study is read.

Each made-up walk is the made-up swing there and back, with frames before and
after its stride that no table may count. On the second walk the shanks are
nearer the middle, and on the third farther out.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_fall_skin as tool
import bones_new_walk as before
import bones_skin as worn
import test_bones_new_walk as other
import test_bones_skin as made
from bones import clear, skin, walks
from bones.table import dump, tidy

USED, SAME, LONG = tool.WALKS
# Which of the made-up walk's five frames each frame of a stride is, and how many frames stand before and after it.
THERE_AND_BACK = [0, 1, 2, 3, 4, 3, 2, 1, 0]
BEFORE = {USED: 1, SAME: 3, LONG: 2}
AFTER = 2
# How much farther out each shank is, in metres.
OUT = {USED: 0.0, SAME: -0.05, LONG: 0.3}
SWING = {USED: (2, 3), SAME: (1, 4), LONG: (0, 5)}


def down(name: str) -> np.ndarray:
    """The left foot swings about frame 2 of the stride and the right about frame 6, on the new walks for longer."""
    first, last = SWING[name]
    out = np.ones((len(THERE_AND_BACK), 2), dtype=bool)
    out[first:last, 1] = out[first + 4 : last + 4, 0] = False
    return np.pad(out, ((BEFORE[name], AFTER), (0, 0)), mode="edge")


def film() -> dict[str, Any]:
    first = made.film()
    out: dict[str, Any] = {"segments": first["segments"], "rest": first["rest"], "walks": np.array(list(tool.WALKS)), **{key: item for key, item in made.shapes().items() if key.startswith("shape.")}}
    for name in tool.WALKS:
        worlds = np.array(first[f"{worn.WALK}.world"])[THERE_AND_BACK]
        for side, sign in zip(worn.SIDES, (1.0, -1.0), strict=True):
            worlds[:, made.ORDER.index(worn.LEGS[side]["shin"]), worn.RIGHT, 3] += sign * OUT[name]
        out[f"{name}.world"] = np.concatenate([np.repeat(worlds[:1], BEFORE[name], axis=0), worlds, np.repeat(worlds[-1:], AFTER, axis=0)])
        out[f"{name}.down"] = down(name)
        out[f"{name}.stride"] = np.array([BEFORE[name], BEFORE[name] + len(THERE_AND_BACK)])
    out["marked"] = np.array(clear.marked(out, list(tool.WALKS)))
    return out


def soft() -> dict[str, Any]:
    """The made-up skin with the shanks thinner than their bones, and the lower half of the right thigh's box held for two fifths by the body, so that it is pulled as the leg swings and the left one's is not."""
    out = made.adult(shank=0.03, past=0.05)
    bones = [str(name) for name in out["bones"]]
    thigh, body = bones.index("DEF-thigh.R"), bones.index("DEF-spine")
    lower = (out["shares"][:, thigh] == 1.0) & (out["points"][:, 1] < made.RIG[:2, 1].mean())
    # Not half and half, as a triangle goes to the bone that holds most of it.
    out["shares"][lower, thigh], out["shares"][lower, body] = 0.6, 0.4
    return out


class Strides(unittest.TestCase):
    def test_a_stride_is_cut_out_and_the_whole_walk_is_kept(self) -> None:
        held = film()
        found = tool.strides(held)
        self.assertEqual(list(found), list(tool.WALKS))
        for name, one in found.items():
            self.assertEqual((len(one.worlds), len(one.down), len(one.whole)), (9, 9, 9 + BEFORE[name] + AFTER))
            np.testing.assert_array_equal(one.worlds, held[f"{name}.world"][BEFORE[name] : BEFORE[name] + 9])
            np.testing.assert_array_equal(one.down, held[f"{name}.down"][BEFORE[name] : BEFORE[name] + 9])
            np.testing.assert_array_equal(one.whole, held[f"{name}.world"])
            np.testing.assert_allclose(one.rest, worn.straight(held, name))

    def test_the_middle_of_each_swing(self) -> None:
        np.testing.assert_array_equal(tool.swings(np.array([[True, False], [False, False], [False, True], [False, True]])), [2.0, 0.5])

    def test_strides_that_cannot_be_set_side_by_side_are_refused(self) -> None:
        held = film()
        late = np.array(held[f"{LONG}.down"])
        late[BEFORE[LONG] + 5, 1] = False
        # A stride cut one frame short, after both swings are over, has its swings where they were and is refused for its length.
        shorter = np.array([BEFORE[SAME], BEFORE[SAME] + 8])
        for name, wrong in ((LONG, {f"{LONG}.down": late}), (SAME, {f"{SAME}.stride": shorter})):
            with self.subTest(list(wrong)), self.assertRaisesRegex(SystemExit, f"the walk {name} does not swing"):
                tool.strides({**held, **wrong})

    def test_one_skin_is_laid_for_all_three_and_wider_hips_are_refused(self) -> None:
        held = film()
        one = tool.one_skin(made.adult(), held)
        for name, onto in worn.hung(made.adult(), held, held, USED).onto.items():
            np.testing.assert_array_equal(one.onto[name], onto)
        held[f"{LONG}.world"][0, made.ORDER.index("femur"), 2, 3] += 0.1
        with self.assertRaisesRegex(SystemExit, f"not as far apart on the walk {LONG}"):
            tool.one_skin(made.adult(), held)


class Told(unittest.TestCase):
    """The small sums, on numbers written out by hand."""

    def test_the_middle_frame_and_the_worst(self) -> None:
        rows = [[(0.1 * k + part, 0.5 - 0.1 * k) for part in range(len(tool.PARTS))] for k in (0, 1, 4)]
        found = tool.pulled(rows)
        self.assertEqual(list(found), ["leg", "thighs", "shanks", "feet"])
        np.testing.assert_allclose(found["leg"]["pulled"], [0.1, 0.4])
        np.testing.assert_allclose(found["feet"]["pulled"], [3.1, 3.4])
        np.testing.assert_allclose(found["shanks"]["squeezed"], [0.4, 0.5])

    def test_how_far_a_lifted_foot_goes_under_where_it_stood(self) -> None:
        stood = np.array([[True, True], [True, False], [False, True], [False, True]])
        sole = np.array([[-0.10, -0.2], [-0.12, -0.1], [-0.13, -0.2], [-0.15, -0.2]])
        found = tool.lifted(sole, stood)
        self.assertEqual(found["R"]["frames"], 2)
        self.assertAlmostEqual(found["R"]["under_m"], 0.03)
        self.assertEqual(found["L"], {"under_m": 0.0, "frames": 0})

    def test_from_which_frame_to_which_the_skins_meet(self) -> None:
        through = np.array([[9, 1, 0, 0], [9, 2, 0, 3], [9, 0, 0, 1], [9, 5, 0, 0]])
        self.assertEqual(tool.when(through), {"thighs": [[1, 2], [4, 4]], "shanks": [], "feet": [[2, 3]]})


class Studied(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.adult, cls.film = made.adult(), film()
        cls.one, cls.walked = tool.one_skin(cls.adult, cls.film), tool.strides(cls.film)
        cls.asked = worn.ready(cls.one, cls.film)
        first, _ = skin.welded(cls.adult["points"], cls.adult["faces"])
        cls.own = (cls.one.points, cls.adult["shares"][first])
        with mock.patch.multiple(tool, SET_OUT=(0.02, 0.4), FAR=1.2):
            cls.found, cls.series = tool.study(cls.one, cls.own, {"still": cls.adult["clip.still"]}, cls.walked, cls.film)

    def test_each_walk_is_the_skin_studys_own_answer_over_its_stride(self) -> None:
        for name, stride in self.walked.items():
            rows = [worn.measured(self.asked, (world, 0.0)) for world in stride.worlds]
            with self.subTest(name):
                self.assertEqual(self.found["as_scanned"][name], worn.summed(self.asked, stride.rest, rows, stride.down, 0.0))
                self.assertEqual(self.series[f"{name}.as_scanned.through"].tolist(), [row["through"] for row in rows])
                self.assertEqual(self.found["lifted"][name], tool.lifted(np.array([row["sole"] for row in rows]), stride.down))
                self.assertEqual(self.found["when"][name], tool.when(self.series[f"{name}.as_scanned.through"]))
        counts = {name: self.found["as_scanned"][name]["through"]["shanks"] for name in tool.WALKS}
        # Boxes 0.38 m wide whose middles are 0.3 m apart meet, and those 0.6 m farther apart do not, while the thighs above them and the feet below stay as they were.
        self.assertGreater(counts[USED], 0)
        self.assertEqual(counts[LONG], 0)
        for part in ("thighs", "feet"):
            self.assertEqual(len({self.found["as_scanned"][name]["through"][part] for name in tool.WALKS}), 1)
            self.assertGreater(self.found["as_scanned"][LONG]["through"][part], 0)

    # The made-up swing pulls the soft thigh little: at this yard-stick no triangle of it counts with the leg straight, and some do as it swings.
    @mock.patch.object(tool, "FAR", 1.205)
    def test_a_soft_skin_with_thin_shanks_on_its_own_poses(self) -> None:
        adult = soft()
        one = tool.one_skin(adult, self.film)
        asked = worn.ready(one, self.film)
        first, _ = skin.welded(adult["points"], adult["faces"])
        own = (one.points, adult["shares"][first])
        # On the third walk the left foot is said to stand in the first and the last frame alone: its skin then goes lower while it is lifted, and by another length than its bones do.
        brief = np.array(self.walked[LONG].down)
        brief[:, 1] = False
        brief[[0, -1], 1] = True
        walked = {**self.walked, LONG: dataclasses.replace(self.walked[LONG], down=brief)}
        found, _ = tool.study(one, own, {"still": adult["clip.still"]}, walked, self.film)
        self.assertGreater(found["lifted"][LONG]["L"]["frames"], 0)

        def at(world: Any) -> Any:
            return tool.pulls(asked.faces, one.points, skin.skinned(one.points, one.shares, one.carried(world)))

        for name, stride in walked.items():
            rows = [worn.measured(asked, (world, 0.0)) for world in stride.worlds]
            with self.subTest(name):
                self.assertEqual(found["as_scanned"][name], worn.summed(asked, stride.rest, rows, stride.down, 0.0))
                self.assertEqual(found["lifted"][name], tool.lifted(np.array([row["sole"] for row in rows]), stride.down))
                self.assertEqual(found["pulled"][name], tool.pulled([at(world) for world in stride.worlds]))
                # Where a bone comes out is told with the leg hanging straight, which is on its own side and no farther out than the bone is thick.
                self.assertLess(abs(abs(found["as_scanned"][name]["outside"]["shin.L"]["at"][worn.RIGHT]) - made.WALK_HALF), made.THIN + 1e-9)
        straight = self.walked[USED].rest
        self.assertEqual(found["pulled"]["straight"], tool.pulled([at(straight)]))
        self.assertNotEqual(found["pulled"]["straight"], tool.pulled([at(self.walked[USED].worlds[3])]))
        self.assertEqual(found["pulled"]["artist"]["still"], tool.pulled([tool.clipped(*own, asked.faces, matrices) for matrices in adult["clip.still"]]))

    def test_the_pulling_is_told_of_both_legs(self) -> None:
        thighs = {side: self.asked.faces[f"thighs.{side}"] for side in worn.SIDES}
        for side in worn.SIDES:
            # One leg's thigh made three times as thick, and the other's left as it was: half of the two is pulled, but for the caps no one of them has more of.
            now = np.array(self.one.points)
            mine = np.unique(thighs[side])
            now[mine] = now[mine] * 3.0
            found = tool.pulls(self.asked.faces, self.one.points, now)[tool.PARTS.index("thighs")]
            np.testing.assert_allclose(found, (0.5, 0.0), atol=1e-9)

    def test_the_artists_clip_is_told_against_the_artists_own_shape(self) -> None:
        # A right thigh whose upper end stays while its lower end goes 1 m down is longer by as much, whatever its size: at twice the size it would be longer by half of that.
        adult = soft()
        first, _ = skin.welded(adult["points"], adult["faces"])
        clip = np.tile(np.eye(4), (1, len(adult["bones"]), 1, 1))
        clip[0, [str(name) for name in adult["bones"]].index("DEF-spine"), 1, 3] = -2.5
        one = tool.one_skin(adult, self.film)
        found, _ = tool.study(one, (one.points, adult["shares"][first]), {"up": clip}, self.walked, self.film)
        # The box is 1.75 m long and goes to 2.75, which is 1.57 times.
        side = 4 * 2 * made.WIDE * 1.1 * np.hypot(0.2, 1.4)
        whole = 2 * (side + 2 * (2 * made.WIDE) ** 2 + 6 * 0.04**2)
        long = np.hypot(0.2, 1.4) * 1.1
        self.assertGreater((long + 1.0) / long, tool.FAR)
        self.assertLess((2 * long + 1.0) / (2 * long), tool.FAR)
        np.testing.assert_allclose(found["pulled"]["artist"]["up"]["thighs"]["pulled"], [side / whole] * 2, atol=0.01)

    def test_with_the_legs_set_out_the_meetings_are_counted_at_each_setting(self) -> None:
        out = self.found["set_out"]["each_leg_out_m"]
        self.assertAlmostEqual(out, 0.45)
        self.assertEqual(float(self.series["out"]), out)
        for name, stride in self.walked.items():
            rows = [worn.through(self.asked, (world, out)) for world in stride.worlds]
            self.assertEqual(self.found["set_out"][name], {"frames": 9, **worn.counted(rows)})
            self.assertEqual(self.series[f"{name}.set_out.through"].tolist(), rows)
            less = self.found["apart"][name]
            # Of nine frames the first and the seventh.
            self.assertEqual(less["of_frames"], 2)
            for by, row in zip((0.02, 0.4), less["rows"], strict=True):
                self.assertEqual(row, [by, *worn.counted([worn.through(self.asked, (stride.worlds[k], by)) for k in (0, 6)]).values()])
        self.assertNotEqual(self.found["apart"][USED]["rows"][0], self.found["apart"][USED]["rows"][1])

    def test_the_arrays_for_the_pictures(self) -> None:
        for name, stride in self.walked.items():
            for case, worlds, by in (("as_scanned", stride.worlds, 0.0), ("set_out", stride.worlds, 0.45), ("film", stride.whole, 0.45)):
                with self.subTest(walk=name, case=case):
                    np.testing.assert_allclose(self.series[f"{name}.{case}.carried"], [self.one.carried(world, by) for world in worlds], atol=1e-9)
                    np.testing.assert_allclose(self.series[f"{name}.{case}.knees"], before.across(self.one, worlds, by), atol=1e-9)
        for side in worn.SIDES:
            np.testing.assert_array_equal(self.series[f"faces.leg.{side}"], self.asked.faces[f"leg.{side}"])

    def test_the_width_across_the_knees(self) -> None:
        for name in tool.WALKS:
            np.testing.assert_allclose(self.found["knees"][name], [2 * (made.WALK_HALF + made.WIDE + OUT[name])] * 3, atol=1e-9)

    def test_the_skin_is_pulled_by_what_each_bone_was_stretched_in_the_laying(self) -> None:
        # Each part of the made-up skin is a box as stiff as its bone. The thigh's is laid 1.1 m long where it was the root of two, so along itself it is squeezed to 0.78.
        long, wide = (1 + 2 * made.PAST) * np.hypot(0.2, 1.4), 2 * made.WIDE
        side, ends, helper = 4 * wide * long, 2 * wide**2, 6 * 0.04**2
        for name in (*tool.WALKS, "straight"):
            found = self.found["pulled"][name]
            np.testing.assert_allclose(found["thighs"]["squeezed"], [side / (side + ends + helper)] * 2, atol=1e-9)
            self.assertEqual(found["thighs"]["pulled"], [0.0, 0.0])
            self.assertEqual(found["shanks"], {"pulled": [0.0, 0.0], "squeezed": [0.0, 0.0]})
        # The artist's rig in the made-up clip moves its bones and stretches none.
        self.assertEqual(self.found["pulled"]["artist"], {"still": {part: {"pulled": [0.0, 0.0], "squeezed": [0.0, 0.0]} for part in tool.PARTS}})

    def test_the_artists_clip_is_moved_by_the_artists_own_bones(self) -> None:
        clip = np.array(self.adult["clip.still"])
        bones = [str(name) for name in self.adult["bones"]]
        clip[:, bones.index("DEF-shin.R"), 0, 0] = 2.0
        found = tool.clipped(*self.own, self.asked.faces, clip[0])
        self.assertGreater(found[tool.PARTS.index("shanks")][0], 0.2)
        self.assertEqual(found[tool.PARTS.index("thighs")][0], 0.0)

    def test_the_walk_in_use_has_to_be_what_was_saved(self) -> None:
        stride = [int(k) for k in self.film[f"{USED}.stride"]]
        kept = {f"now.{case}.{what}": np.pad(self.series[f"{USED}.{case}.{what}"], [(BEFORE[USED], AFTER), *[(0, 0)] * (self.series[f"{USED}.{case}.{what}"].ndim - 1)], constant_values=7) for case in tool.CASES for what in ("carried", "through", "knees")}
        told = {"cases": {"as_scanned": {"now": json.loads(json.dumps(self.found["as_scanned"][USED]))}}}
        self.assertIsNone(tool.otherwise(self.series, self.found, kept, told, stride))
        for key, item in kept.items():
            wrong = {**kept, key: item + (item != 7) * np.array(1, dtype=item.dtype)}
            with self.subTest(key):
                self.assertEqual(tool.otherwise(self.series, self.found, wrong, told, stride), f"{key.split('.')[2]} with the legs {key.split('.')[1]}")
        self.assertRegex(str(tool.otherwise(self.series, self.found, {**kept, "now.set_out.knees": kept["now.set_out.knees"][:5]}, told, stride)), "knees")
        # Over the whole walk a bone may come out farther than over its stride, and never less far.
        told["cases"]["as_scanned"]["now"]["outside"]["hips"]["farthest_m"] += 1.0
        self.assertIsNone(tool.otherwise(self.series, self.found, kept, told, stride))
        told["cases"]["as_scanned"]["now"]["outside"]["toes.L"]["farthest_m"] -= 1e-3
        self.assertEqual(tool.otherwise(self.series, self.found, kept, told, stride), "how far toes.L comes out of the skin")


class Ran(unittest.TestCase):
    """The tool from its files to its table and back."""

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.adult, cls.film = made.adult(), film()
        raw = tool.one_skin(cls.adult, cls.film)
        cls.done = {**other.rounded_by(cls.adult, raw), "study_sha256": np.array("made up")}
        one = before.rounded(raw, cls.done)
        cls.counted = (len(one.points), len(one.faces))
        with mock.patch.object(tool, "SET_OUT", (0.4,)):
            cls.studied = tool.study(one, (raw.points, cls.adult["shares"][skin.welded(cls.adult["points"], cls.adult["faces"])[0]]), {}, tool.strides(cls.film), cls.film)
        table, series = cls.studied
        wide = [(BEFORE[USED], AFTER)]
        cls.kept = {f"now.{case}.{what}": np.pad(series[f"{USED}.{case}.{what}"], wide + [(0, 0)] * (series[f"{USED}.{case}.{what}"].ndim - 1)) for case in tool.CASES for what in ("carried", "through", "knees")}
        cls.kept |= {"marked": np.array(["old", "new"]), "study_sha256": np.array("made up")}
        cls.tables = {
            "fell": {"version": "v24", "source": {"poses_sha256": str(cls.film["marked"])}, "walks": {name: {"step_m": k + 1.0, "steps_a_second": k + 0.5} for k, name in enumerate(tool.WALKS)}},
            "told": {
                "version": "v22",
                "source": {"leg": {"what": "a leg"}, "adult": {"sha256": "made up"}, "tables": {"rounded": "v18"}},
                "walks": {"now": {"sha256_of_matrices": "new"}},
                "cases": {"as_scanned": {"now": json.loads(json.dumps(table["as_scanned"][USED]))}},
            },
        }
        for name, held in (("adult", cls.adult), ("round", cls.done), ("poses", cls.film), ("kept", cls.kept)):
            np.savez(cls.folder / f"{name}.npz", **held)

    def ran(self, *more: str, **swapped: Any) -> str:
        for name, table in {**self.tables, **swapped}.items():
            (self.folder / f"{name}.json").write_text(json.dumps(table), encoding="utf-8")
        files = {"adult": "adult.npz", "round": "round.npz", "poses": "poses.npz", "kept": "kept.npz", "fell": "fell.json", "told": "told.json", "out": "out/table.json", "carried": "out/carried.npz"}
        said = io.StringIO()
        with mock.patch.object(tool, "study", return_value=self.studied) as studied, contextlib.redirect_stdout(said):
            tool.main([*(f"--{name}={self.folder / file}" for name, file in files.items()), "--jobs=1", *more])
        one, own, clips, walked, *_ = studied.call_args.args
        # The rounded skin goes in, the artist's own shares rounded with it, and every clip.
        self.assertEqual((len(one.points), len(one.faces), len(own[0]), own[1].shape), (*self.counted, self.counted[0], (self.counted[0], len(self.adult["bones"]))))
        np.testing.assert_allclose(own[0], one.points, atol=1e-9)
        np.testing.assert_allclose(own[1].sum(axis=1), 1.0, atol=1e-9)
        self.assertEqual((list(clips), list(walked)), (["still"], list(tool.WALKS)))
        return said.getvalue()

    def test_it_writes_what_it_finds_agrees_with_it_and_sees_a_change(self) -> None:
        said = self.ran()
        self.assertNotEqual(*(self.studied[0]["as_scanned"][LONG]["through"][part] for part in ("shanks", "feet")))
        self.assertIn("of 9 frames the skins of the shanks meet in {} on the walk in use, in {} on the one that keeps going and in {} with".format(*(self.studied[0]["as_scanned"][name]["through"]["shanks"] for name in tool.WALKS)), said)
        text = (self.folder / "out" / "table.json").read_text(encoding="utf-8")
        table = json.loads(text)
        self.assertEqual((table["version"], table["about"]), ("bones-v25", tool.ABOUT))
        self.assertEqual(table["source"], {"leg": {"what": "a leg"}, "adult": {"sha256": "made up"}, "poses_sha256": str(self.film["marked"]), "tables": {"fell": "v24", "told": "v22", "rounded": "v18"}})
        self.assertEqual(table["walks"][USED], {"said": "the walk in use", "step_m": 1.0, "steps_a_second": 0.5, "frames": 9, "both_down": 7})
        self.assertEqual((table["walks"][LONG]["step_m"], table["walks"][LONG]["both_down"], table["walks"][SAME]["both_down"]), (3.0, 0, 3))
        self.assertEqual(table["skin"], dict(zip(("points", "triangles"), self.counted, strict=True)))
        self.assertEqual(table["as_scanned"], json.loads(dump(tidy(self.studied[0]["as_scanned"], worn.WRITTEN))))
        with np.load(self.folder / "out" / "carried.npz", allow_pickle=False) as held:
            self.assertEqual((str(held["marked"]), str(held["study_sha256"])), (str(self.film["marked"]), "made up"))
            self.assertEqual(set(held.files), {*self.studied[1], "marked", "study_sha256"})
        (self.folder / "out" / "carried.npz").unlink()
        self.assertIn("agrees with table.json", self.ran("--verify"))
        self.assertFalse((self.folder / "out" / "carried.npz").exists())
        self.assertEqual((self.folder / "out" / "table.json").read_text(encoding="utf-8"), text)
        table["knees"][LONG][1] += 1e-3
        (self.folder / "out" / "table.json").write_text(json.dumps(table), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "not what was found: knees.strides.1"):
            self.ran("--verify")

    def test_what_was_made_from_other_files_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "the saved table was written with"):
            self.ran(fell={**self.tables["fell"], "source": {"poses_sha256": "other"}})
        with self.assertRaisesRegex(SystemExit, "not the ones its table was made from"):
            self.ran(told={**self.tables["told"], "walks": {"now": {"sha256_of_matrices": "old"}}})
        with self.assertRaisesRegex(SystemExit, "not the one Bones V22 hung"):
            self.ran(told={**self.tables["told"], "source": {**self.tables["told"]["source"], "adult": {"sha256": "other"}}})
        nearer = json.loads(json.dumps(self.tables["told"]))
        nearer["cases"]["as_scanned"]["now"]["outside"]["thigh.R"]["farthest_m"] = -1.0
        with self.assertRaisesRegex(SystemExit, "not found as Bones V22 found it: how far thigh.R"):
            self.ran(told=nearer)

    def test_arrays_of_another_walk_or_another_skin_are_refused(self) -> None:
        moved = np.array(self.film[f"{SAME}.world"])
        moved[3, 2, 0, 3] += 1e-9
        carried = np.array(self.kept["now.set_out.carried"])
        carried[BEFORE[USED] + 2, 0, 0, 3] += 1e-6
        for name, key, item, said in (
            ("poses", f"{SAME}.world", moved, "the saved table was written with"),
            ("poses", "marked", np.array("other"), "the saved table was written with"),
            ("adult", "study_sha256", np.array("other"), "not the one Bones V22 hung"),
            ("round", "study_sha256", np.array("other"), "not the one Bones V22 hung"),
            ("kept", "study_sha256", np.array("other"), "not the one Bones V22 hung"),
            ("kept", "marked", np.array(["new", "old"]), "not the ones its table was made from"),
            ("kept", "now.set_out.carried", carried, "carried with the legs set_out"),
        ):
            path = self.folder / f"{name}.npz"
            whole = path.read_bytes()
            np.savez(path, **{**walks.held(path), key: item})
            try:
                with self.subTest(file=name, what=key), self.assertRaisesRegex(SystemExit, said):
                    self.ran()
            finally:
                path.write_bytes(whole)


if __name__ == "__main__":
    unittest.main()
