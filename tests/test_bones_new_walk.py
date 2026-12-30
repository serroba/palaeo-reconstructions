"""The adult's skin and tail on two walks, on the made-up bones and the made-up skin of boxes the skin's own tests use. No deposit and no study is read.

The second walk is the first with each shank and what hangs under it a set
way farther out, so how much wider the animal is across its knees and how
far its skin has gone can be written out by hand.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, Self
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_fall as fall
import bones_new_walk as tool
import bones_round as shaped
import bones_skin as worn
import bones_sway as sway
import test_bones_skin as made
from bones import clear, rounding, skin, walks
from bones.table import dump, tidy

# How much farther out each shank goes on the second walk, in metres.
FARTHER = 0.06
NAMES = {"before": worn.WALK, "now": "let out"}


def films() -> dict[str, dict[str, Any]]:
    """The made-up walk, and the same one with both shanks, feet and toes farther out."""
    first = made.film()
    worlds = np.array(first[f"{worn.WALK}.world"])
    for side, sign in zip(worn.SIDES, (1.0, -1.0), strict=True):
        for part in ("shin", "metatarsus", "toes", "toe_base"):
            worlds[:, made.ORDER.index(worn.LEGS[side][part]), worn.RIGHT, 3] += sign * FARTHER
    second = {**{key: first[key] for key in ("segments", "rest")}, "walks": np.array([NAMES["now"]]), f"{NAMES['now']}.world": worlds, f"{NAMES['now']}.down": first[f"{worn.WALK}.down"]}
    return {"before": first, "now": second}


def rounded_by(adult: dict[str, Any], one: worn.Hung) -> dict[str, Any]:
    """What the rounding study writes of a skin rounded once."""
    free = shaped.loose({**adult, "bones": np.array([*adult["bones"], *shaped.HELD]), "shares": np.pad(adult["shares"], ((0, 0), (0, 2)))})
    net = rounding.after(rounding.whole(one.points, one.faces, one.shares, free, shaped.TIP), 1)
    return {"points": net.points, "faces": net.faces, "free": free, "rounds": np.array(1), "tip": np.array(shaped.TIP)}


class Named(unittest.TestCase):
    """The one place that says which walk is in use."""

    def test_the_walk_in_use_is_the_one_that_keeps_going_and_the_old_ones_are_kept(self) -> None:
        self.assertEqual((walks.NOW, walks.BEFORE), (walks.KEEPS_GOING, walks.LET_OUT))
        self.assertEqual((walks.UPRIGHT.study, walks.LET_OUT.study, walks.KEEPS_GOING.study), ("bones-v11", "bones-v21", "bones-v24"))
        for walk, name in ((walks.UPRIGHT, "wide_midline.0"), (walks.LET_OUT, "own.under"), (walks.KEEPS_GOING, "strides")):
            self.assertEqual(walk.name, name)
            self.assertTrue(walk.table.is_file())
            self.assertEqual(json.loads(walk.table.read_text(encoding="utf-8"))["version"], walk.study)
            self.assertEqual(walk.table.parent.name, walk.study.removeprefix("bones-"))

    def test_the_time_of_each_frame_is_the_files_own_if_it_says_one(self) -> None:
        world = np.zeros((4, 1, 4, 4))
        np.testing.assert_allclose(walks.times({"slow.world": world}, "slow"), [0.0, 1 / 24, 2 / 24, 3 / 24])
        np.testing.assert_allclose(walks.times({"quick.world": world, "quick.times": np.arange(4) / 50, "slow.times": np.arange(9)}, "quick"), [0.0, 0.02, 0.04, 0.06])

    def test_the_studies_made_on_the_old_walks_still_name_them(self) -> None:
        self.assertEqual(tool.WALKS, {"before": walks.UPRIGHT, "now": walks.LET_OUT})
        self.assertEqual((sway.REX, fall.IN_USE), (walks.LET_OUT, walks.LET_OUT))
        # No study names the walk in use as that alone, or it would be another study once the walk is moved.
        for path in sorted((Path(__file__).resolve().parents[1] / "tools").rglob("*.py")):
            if path.name != "walks.py":
                self.assertNotRegex(path.read_text(encoding="utf-8"), r"\bwalks\.(NOW|BEFORE)\b", path.name)
        self.assertEqual((worn.WALK, worn.FILM, worn.SHAPES, worn.WALKED), (walks.UPRIGHT.name, walks.UPRIGHT.poses, walks.UPRIGHT.shapes, walks.UPRIGHT.table))
        self.assertEqual((tool.tailed.STANCE, tool.tailed.FILM, tool.tailed.LEGS), (walks.UPRIGHT.name, walks.UPRIGHT.poses, walks.UPRIGHT.shapes))

    def test_poses_are_held_to_the_mark_their_bones_were_handed_over_with(self) -> None:
        film = made.film()
        self.assertIsNone(walks.unlike(film, made.shapes()))
        film[f"{worn.WALK}.world"][3, 2, 0, 3] += 1e-12
        self.assertRegex(str(walks.unlike(film, made.shapes())), "not the ones")

    def test_two_walks_have_to_share_the_animal_and_its_steps(self) -> None:
        names = list(NAMES.values())

        def told(**other: Any) -> str | None:
            both = films()
            return walks.apart(both["before"], {**both["now"], **other}, names)

        now = films()["now"]
        self.assertIsNone(told())
        self.assertEqual(told(segments=now["segments"][::-1]), "their segments")
        self.assertEqual(told(rest=now["rest"] + 1e-12), "where the bones are at rest")
        self.assertEqual(told(**{"let out.world": now["let out.world"][1:]}), "how many frames they have")
        self.assertEqual(told(**{"let out.down": ~now["let out.down"]}), "when each foot is down")


class Compared(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.adult, cls.films, cls.shapes = made.adult(), films(), made.shapes()
        cls.one = tool.one_skin(cls.adult, cls.films, cls.shapes, NAMES)
        cls.thin = tool.one_skin(made.adult(shank=0.03, past=0.05), cls.films, cls.shapes, NAMES)
        with mock.patch.object(tool, "SET_OUT", (0.0, 0.02, 0.06, 0.2)):
            cls.found, cls.series = tool.study(cls.one, cls.films, cls.shapes, NAMES)
        cls.worlds = {key: cls.films[key][f"{name}.world"] for key, name in NAMES.items()}

    def test_one_skin_is_laid_for_both_walks_and_another_is_refused(self) -> None:
        for name, onto in worn.hung(self.adult, self.films["before"], self.shapes).onto.items():
            np.testing.assert_array_equal(self.one.onto[name], onto)
        wider = films()
        wider["now"]["let out.world"][0, made.ORDER.index("femur"), 2, 3] += 0.1
        with self.assertRaisesRegex(SystemExit, "lies otherwise"):
            tool.one_skin(self.adult, wider, self.shapes, NAMES)

    def test_each_case_is_the_skin_studys_own_answer_on_that_walk(self) -> None:
        asked = worn.ready(self.one, self.shapes)
        for case, by in (("as_scanned", 0.0), ("set_out", self.found["hips"]["each_leg_out_m"])):
            for key, name in NAMES.items():
                rows = [worn.measured(asked, (world, by)) for world in self.worlds[key]]
                wanted = worn.summed(asked, worn.straight(self.films[key], name), rows, self.films[key][f"{name}.down"], by)
                with self.subTest(case=case, walk=key):
                    self.assertEqual(self.found["cases"][case][key], wanted)
                    np.testing.assert_allclose(self.series[f"{key}.{case}.carried"][2], self.one.carried(self.worlds[key][2], by), atol=1e-12)
                    self.assertEqual(self.series[f"{key}.{case}.through"].tolist(), [row["through"] for row in rows])
        self.assertNotEqual(self.found["cases"]["as_scanned"]["before"], self.found["cases"]["as_scanned"]["now"])
        self.assertAlmostEqual(self.found["hips"]["each_leg_out_m"], 0.45)
        self.assertAlmostEqual(float(self.series["out"]), 0.45)

    def test_where_a_bone_comes_out_is_told_on_the_leg_as_that_walk_hangs_it(self) -> None:
        both, wide = films(), 0.2
        for side, sign in zip(worn.SIDES, (1.0, -1.0), strict=True):
            for part in worn.LEGS[side].values():
                both["now"]["let out.world"][:, made.ORDER.index(part), worn.RIGHT, 3] += sign * wide
        # The skin is laid for the first walk's hips, and only the second's bones hang farther out.
        found = {key: tool.study(self.thin, both, self.shapes, NAMES)[0]["cases"]["as_scanned"][key]["outside"]["shin.R"]["at"] for key in NAMES}
        # Any of the bone's corners may be the one told, as they are all as far out.
        for key, middle in (("before", made.WALK_HALF), ("now", made.WALK_HALF + wide)):
            self.assertAlmostEqual(abs(found[key][worn.RIGHT] - middle), made.THIN, places=6)

    def test_the_animal_is_wider_across_the_knees_by_what_both_shanks_went(self) -> None:
        before, now = (np.array(self.found["knees"][key]) for key in NAMES)
        np.testing.assert_allclose(now - before, 2 * FARTHER, atol=1e-9)
        np.testing.assert_allclose(self.found["knees"]["wider"], [2 * FARTHER] * 3, atol=1e-9)
        self.assertEqual(tool.spread(np.array([5.0, 1.0, 9.0, 2.0])), [1.0, 3.5, 9.0])
        # The shanks' boxes hang from the made-up walk's hips and are as wide as they are.
        np.testing.assert_allclose(before, 2 * (made.WALK_HALF + made.WIDE), atol=1e-9)
        for key in NAMES:
            scanned, aside = (self.series[f"{key}.{case}.knees"] for case in ("as_scanned", "set_out"))
            self.assertEqual(self.found["knees"][key], [float(scanned.min()), float(np.median(scanned)), float(scanned.max())])
            np.testing.assert_allclose(aside - scanned, 0.9, atol=1e-9)
            np.testing.assert_allclose(scanned, tool.across(self.one, self.worlds[key], 0.0))

    def test_the_width_is_the_knees_alone(self) -> None:
        # A foot far out to the side is not a knee.
        out = np.array(self.worlds["before"])
        out[:, made.ORDER.index("pes"), 2, 3] += 5.0
        np.testing.assert_allclose(tool.across(self.one, out, 0.0), self.series["before.as_scanned.knees"], atol=1e-9)

    def test_the_skin_at_the_knee_counts_as_well_as_the_shanks(self) -> None:
        points = np.array(self.one.points)
        most = self.one.shares.argmax(axis=1)
        points[most == worn.CARRIERS.index("knee.R"), worn.RIGHT] += 0.3
        self.assertGreater(float(tool.across(replace(self.one, points=points), self.worlds["before"], 0.0)[0]), float(self.series["before.as_scanned.knees"][0]) + 0.1)

    def test_the_farthest_point_of_a_part_that_turned(self) -> None:
        turned = np.array(self.worlds["before"])
        foot = made.ORDER.index(worn.LEGS["R"]["toes"])
        turned[:, foot] = turned[:, foot] @ made.about(1, 40.0)
        held = self.one.shares.argmax(axis=1) == worn.CARRIERS.index("toes.R")

        def there(world: Any) -> Any:
            return skin.skinned(self.one.points[held], self.one.shares[held], self.one.carried(world))

        gone = np.linalg.norm(there(turned[0]) - there(self.worlds["before"][0]), axis=1)
        self.assertGreater(gone.max() - gone.min(), 0.1)
        # The foot turns by as much in every frame, so the middle frame's farthest point and the most are one.
        np.testing.assert_allclose(tool.farther(self.one, self.worlds["before"], turned)["toes.R"], [gone.max()] * 2, atol=1e-9)

    def test_how_far_each_part_of_the_skin_went(self) -> None:
        farther = {name: row for name, row in self.found["farther"].items() if name != "columns"}
        self.assertEqual(set(farther), set(worn.CARRIERS))
        for side in worn.SIDES:
            for part in ("shin", "metatarsus", "toes"):
                np.testing.assert_allclose(farther[f"{part}.{side}"], [FARTHER, FARTHER], atol=1e-9)
            np.testing.assert_allclose(farther[f"thigh.{side}"], [0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(farther["body"], [0.0, 0.0], atol=1e-9)
        # Of a walk that is farther out in one frame alone, the middle frame has gone nowhere.
        once = np.array(self.worlds["before"])
        once[1] = self.worlds["now"][1]
        np.testing.assert_allclose(tool.farther(self.one, self.worlds["before"], once)["shin.R"], [0.0, FARTHER], atol=1e-9)

    def test_where_the_skins_no_longer_meet(self) -> None:
        apart = self.found["apart"]
        self.assertEqual(apart["columns"], ["each_leg_out_m", "any", "thighs", "shanks", "feet"])
        for key in NAMES:
            self.assertEqual([row[0] for row in apart[key]["rows"]], [0.0, 0.02, 0.06, 0.2])
            clean = apart[key]["clear"]
            self.assertEqual((clean["frames"], clean["any"]), (made.FRAMES, 0))
            self.assertEqual(clean["each_leg_out_m"], next(row[0] for row in apart[key]["rows"] if row[1] == 0))
            self.assertGreater(apart[key]["rows"][0][1], 0)
            np.testing.assert_array_equal(apart[key]["rows"][0][1:], [int(count > 0) for count in worn.through(worn.ready(self.one, self.shapes), (self.worlds[key][0], 0.0))])
        self.assertNotEqual(apart["before"]["rows"], apart["now"]["rows"])
        # Boxes 0.38 m wide whose middles are 0.36 m apart: 1 cm each is short of clear for a part that did not move, and enough for the shanks that did.
        self.assertGreater(self.found["cases"]["as_scanned"]["before"]["through"]["shanks"], self.found["cases"]["as_scanned"]["now"]["through"]["shanks"])
        self.assertEqual(self.found["cases"]["as_scanned"]["before"]["through"]["thighs"], self.found["cases"]["as_scanned"]["now"]["through"]["thighs"])

    def test_every_sixth_frame_is_asked_and_then_every_one(self) -> None:
        asked: list[tuple[float, float]] = []

        def met(_: Any, job: Any) -> list[int]:
            asked.append((float(job[0][0, 0, 0]), job[1]))
            return [1, 0, 0, 1] if job[1] < 0.25 else [0, 0, 0, 0]

        worlds = np.zeros((13, 1, 4, 4))
        worlds[:, 0, 0, 0] = np.arange(13)
        with mock.patch.object(worn, "through", side_effect=met):
            found = tool.parted(worn.ready(self.one, self.shapes), worlds, 1)
        self.assertEqual(found["of_frames"], 3)
        self.assertEqual(found["rows"][0], [0.0, 3, 0, 0, 3])
        self.assertEqual(found["clear"], {"each_leg_out_m": 0.25, "frames": 13, "any": 0, "thighs": 0, "shanks": 0, "feet": 0})
        self.assertEqual([frame for frame, by in asked if by == 0.0], [0.0, 6.0, 12.0])
        self.assertEqual([frame for frame, by in asked if by == 0.25], [0.0, 6.0, 12.0, *map(float, range(13))])
        with mock.patch.object(worn, "through", return_value=[1, 1, 1, 1]), self.assertRaisesRegex(SystemExit, "however far"):
            tool.parted(worn.ready(self.one, self.shapes), worlds, 1)

    def test_the_skin_is_rounded_as_it_was(self) -> None:
        done = rounded_by(self.adult, self.one)
        found = tool.rounded(self.one, done)
        np.testing.assert_array_equal(found.points, done["points"])
        self.assertEqual(len(found.faces), 4 * len(self.one.faces))
        np.testing.assert_allclose(found.shares.sum(axis=1), 1.0, atol=1e-12)
        self.assertIs(found.onto, self.one.onto)
        # A box's corners have 270 degrees of skin about them. Held as tips they stay, and the skin comes out another.
        held = rounding.after(rounding.whole(self.one.points, self.one.faces, self.one.shares, done["free"], 300.0), 1)
        self.assertGreater(float(np.abs(held.points - done["points"]).max()), 1e-3)
        np.testing.assert_array_equal(tool.rounded(self.one, {**done, "points": held.points, "tip": np.array(300.0)}).points, held.points)
        for key, wrong in (("points", done["points"] + 1e-6), ("points", done["points"][1:]), ("faces", done["faces"][:, ::-1])):
            with self.subTest(wrong=key), self.assertRaisesRegex(SystemExit, "rounded again"):
                tool.rounded(self.one, {**done, key: wrong})

    def test_the_legs_skins_are_handed_over_for_the_pictures(self) -> None:
        faces = worn.sorted_out(self.one)
        for side in worn.SIDES:
            np.testing.assert_array_equal(self.series[f"faces.leg.{side}"], faces[f"leg.{side}"])


SWING = {"stopped": {"by": "the ground", "turned_deg": 100.0}, "farthest": {"weight_moved_m": {"light": [0.0] * 3, "middle": [0.1, 0.2, 0.3], "heavy": [1.0] * 3}}, "leg": None}
TAIL: dict[str, Any] = {
    "animal": {"weight": [0.1, 2.0, -0.1], "inside_m": 0.15},
    "ways": {name: {"least": {}, "mean": {**SWING, "leg": [(3, "femur")] if name == "down" else None}, "most": {}} for name in tool.TOLD},
    "one_foot": [{"needs_m": 0.2, "right": {"light": 1, "middle": 2, "heavy": 3}, "left": {"light": 4, "middle": None, "heavy": 6}}, {"needs_m": 0.1}],
    "no_tail": {"light": {"ahead_of_feet_m": 7.0}, "middle": {"ahead_of_feet_m": 0.5}, "heavy": {"ahead_of_feet_m": 9.0}},
}


class Tail(unittest.TestCase):
    def test_what_is_told_is_the_middling_tails(self) -> None:
        found = tool.swung(TAIL)
        self.assertEqual(found["ways"]["left"], {"stopped_by": "the ground", "turned_deg": 100.0, "weight_moved_m": [0.1, 0.2, 0.3], "meets_a_leg": False})
        self.assertEqual({name: row["meets_a_leg"] for name, row in found["ways"].items()}, {"right": False, "left": False, "up": False, "down": True})
        self.assertEqual(found["one_foot"], {"needs_m": 0.2, "right": 2, "left": None})
        self.assertEqual((found["no_tail_ahead_of_feet_m"], found["inside_m"], found["weight"]), (0.5, 0.15, [0.1, 2.0, -0.1]))

    def test_the_new_walks_stance_goes_in_with_the_old_ones_scan(self) -> None:
        walked = {"cases": {tool.tailed.CASE: {"carried_m": 1.0, "feet": "as they were"}, "other": {}}, "hips": "as wide"}
        tables = {"weighed": "masses", "walked": walked, "swung": "swings"}
        stood: dict[str, Any] = {}

        def standing(film: Any, legs: Any, weighed: Any, table: Any, stance: str) -> str:
            stood.update(film=film, legs=legs, weighed=weighed, table=table, stance=stance)
            return "animal"

        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            np.savez(folder / "old.npz", scan_to_pelvis=np.full(3, 7.0), theirs=np.zeros(1))
            np.savez(folder / "new.npz", mine=np.ones(2))
            np.savez(folder / "legs.npz", bone=np.ones(4))
            new = replace(walks.LET_OUT, name="new", poses=folder / "new.npz", shapes=folder / "legs.npz")
            with (
                mock.patch.dict(tool.WALKS, {"before": replace(walks.UPRIGHT, poses=folder / "old.npz")}),
                mock.patch.object(tool.tailed, "handed", return_value=(tables, "tail", "own")),
                mock.patch.object(tool.tailed, "standing", side_effect=standing),
                mock.patch.object(tool.tailed, "study", return_value=TAIL) as studied,
            ):
                self.assertEqual(tool.tail_on(new, {"carried_m": 2.0}), tool.swung(TAIL))
        self.assertEqual((sorted(stood["film"]), list(stood["legs"]), stood["stance"], stood["weighed"]), (["mine", "scan_to_pelvis"], ["bone"], "new", "masses"))
        self.assertEqual(stood["film"]["scan_to_pelvis"].tolist(), [7.0] * 3)
        self.assertIs(stood["table"], walked)
        self.assertEqual(studied.call_args.args, ("animal", "tail", "own", "swings", {"cases": {tool.tailed.CASE: {"carried_m": 2.0, "feet": "as they were"}}, "hips": "as wide"}))
        # The old walk's own table is left as it was.
        self.assertEqual(walked["cases"][tool.tailed.CASE]["carried_m"], 1.0)


class Ran(unittest.TestCase):
    """The tool from its files to its table and back."""

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.adult, cls.films, shapes = made.adult(), films(), made.shapes()
        one = tool.one_skin(cls.adult, cls.films, shapes, NAMES)
        cls.marks = {key: clear.marked(film, [NAMES[key]]) for key, film in cls.films.items()}
        cls.done = {**rounded_by(cls.adult, one), "marked": np.array(cls.marks["before"]), "study_sha256": np.array("made up")}
        with mock.patch.object(tool, "SET_OUT", (0.0, 0.2)):
            cls.studied = tool.study(tool.rounded(one, cls.done), cls.films, shapes, NAMES)
        for name, held in (("adult", cls.adult), ("round", cls.done), ("before", cls.films["before"]), ("now", cls.films["now"]), ("before-shapes", shapes), ("now-shapes", {**shapes, "marked": np.array(cls.marks["now"])})):
            np.savez(cls.folder / f"{name}.npz", **held)
        cls.source = {"leg": {"what": "a leg"}, "adult": {"sha256": "made up"}, "poses": {"sha256_of_matrices": cls.marks["before"]}}
        cls.tables = {
            "round": {"version": "v18", "source": cls.source, "walk": {"after": json.loads(dump(tidy(cls.studied[0]["cases"]["set_out"]["before"], worn.WRITTEN)))}},
            "weighed": {**TAIL, "version": "v15"},
            "walked": {"version": "v11", "cases": {worn.CASE: {"carried_m": 0.3}}},
            "let_out": {"version": "v21", "source": {"poses_sha256": cls.marks["now"]}, "walks": {NAMES["now"]: {"carried_m": 0.4}}},
        }

    def ran(self, *more: str, **swapped: Any) -> str:
        """Run the tool on the made-up files, some of the tables changed. The study itself is not made again."""
        for name, table in {**self.tables, **swapped}.items():
            (self.folder / f"{name}.json").write_text(json.dumps(table), encoding="utf-8")

        def walk(key: str, table: str) -> walks.Walk:
            return walks.Walk(key, f"study {key}", NAMES[key], self.folder / f"{key}.npz", self.folder / f"{key}-shapes.npz", self.folder / f"{table}.json")

        before, now = walk("before", "walked"), walk("now", "let_out")
        asked = [f"--{name}={self.folder / file}" for name, file in (("adult", "adult.npz"), ("round", "round.npz"), ("rounded", "round.json"), ("weighed", "weighed.json"), ("out", "out/new.json"), ("carried", "out/carried.npz"))]

        class AtOnce:
            """Another process that is this one."""

            def __init__(self, **_: Any) -> None: ...
            def __enter__(self) -> Self:
                return self

            def __exit__(self, *_: object) -> None: ...
            def submit(self, _: Any, walk: walks.Walk, told: Any) -> Any:
                assert (walk, told) == (now, {"carried_m": 0.4})
                return mock.Mock(result=lambda: {"swung": "again"})

        said = io.StringIO()
        with (
            mock.patch.object(tool, "WALKS", {"before": before, "now": now}),
            mock.patch.object(tool, "ProcessPoolExecutor", AtOnce),
            mock.patch.object(tool, "study", return_value=self.studied) as studied,
            contextlib.redirect_stdout(said),
        ):
            tool.main([*asked, "--jobs=1", *more])
        self.assertEqual(len(studied.call_args.args[0].points), len(self.done["points"]))
        return said.getvalue()

    def test_it_writes_what_it_finds_agrees_with_it_and_sees_a_change(self) -> None:
        said = self.ran()
        counts = {key: self.studied[0]["cases"]["as_scanned"][key]["through"] for key in NAMES}
        self.assertIn(f"at the shanks in {counts['before']['shanks']} and now in {counts['now']['shanks']}", said)
        self.assertIn(f"at the thighs in {counts['before']['thighs']} frames and now in {counts['now']['thighs']}", said)
        text = (self.folder / "out" / "new.json").read_text(encoding="utf-8")
        table = json.loads(text)
        self.assertEqual((table["version"], table["about"]), ("bones-v22", tool.ABOUT))
        self.assertEqual(table["source"], {"leg": {"what": "a leg"}, "adult": {"sha256": "made up"}, "tables": {"walked": "v11", "let_out": "v21", "rounded": "v18", "weighed": "v15"}})
        self.assertEqual(table["walks"]["before"], {"said": "before", "study": "study before", "name": worn.WALK, "from": "before.npz", "sha256_of_matrices": self.marks["before"], "carried_m": 0.3})
        self.assertEqual((table["walks"]["now"]["carried_m"], table["walks"]["now"]["sha256_of_matrices"]), (0.4, self.marks["now"]))
        self.assertEqual(table["tail"], {"before": tool.swung(TAIL), "now": {"swung": "again"}})
        with np.load(self.folder / "out" / "carried.npz", allow_pickle=False) as held:
            self.assertEqual(held["marked"].tolist(), list(self.marks.values()))
            self.assertEqual(str(held["study_sha256"]), "made up")
            self.assertEqual(set(held.files), {*self.studied[1], "marked", "study_sha256"})
        (self.folder / "out" / "carried.npz").unlink()
        self.assertIn("agrees with new.json", self.ran("--verify"))
        self.assertFalse((self.folder / "out" / "carried.npz").exists())
        self.assertEqual((self.folder / "out" / "new.json").read_text(encoding="utf-8"), text)
        table["knees"]["now"][1] += 1e-3
        (self.folder / "out" / "new.json").write_text(json.dumps(table), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "not what was found: knees.now.1"):
            self.ran("--verify")

    def test_what_was_made_from_other_files_is_refused(self) -> None:
        other = json.loads(json.dumps(self.tables))
        other["round"]["walk"]["after"]["through"]["feet"] += 1
        with self.assertRaisesRegex(SystemExit, "not found as the rounding study found it: through.feet"):
            self.ran(round=other["round"])
        for name, source in (("round", {**self.source, "poses": {"sha256_of_matrices": "other"}}), ("let_out", {"poses_sha256": "other"})):
            with self.subTest(table=name), self.assertRaisesRegex(SystemExit, "saved tables were made from"):
                self.ran(**{name: {**self.tables[name], "source": source}})
        with self.assertRaisesRegex(SystemExit, "the rounding study rounded"):
            self.ran(round={**self.tables["round"], "source": {**self.source, "adult": {"sha256": "other"}}})

    def test_arrays_of_another_walk_or_another_skin_are_refused(self) -> None:
        for name, key, said in (("round", "marked", "saved tables were made from"), ("round", "study_sha256", "the rounding study rounded"), ("now-shapes", "marked", "handed over with"), ("before-shapes", "marked", "handed over with")):
            path = self.folder / f"{name}.npz"
            kept = path.read_bytes()
            np.savez(path, **{**walks.held(path), key: np.array("other")})
            try:
                with self.subTest(file=name, what=key), self.assertRaisesRegex(SystemExit, said):
                    self.ran()
            finally:
                path.write_bytes(kept)
        path = self.folder / "now.npz"
        kept = path.read_bytes()
        np.savez(path, **{**walks.held(path), "let out.down": np.zeros((made.FRAMES, 2), dtype=bool)})
        try:
            with self.assertRaisesRegex(SystemExit, "do not share when each foot is down"):
                self.ran()
        finally:
            path.write_bytes(kept)


if __name__ == "__main__":
    unittest.main()
