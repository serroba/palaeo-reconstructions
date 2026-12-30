"""Tests for walking a jointed model with its hips let out, on a made-up pair of legs with blocks for bones.

The pair is the one the walking studies' tests walk. No deposit is read.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_balance
import bones_clear
import bones_hip_walk
import bones_let_out
import bones_stand
import bones_step
from bones import clear, hips, legs, simm
from bones.made_up import HEAVY, block
from bones.simm import Array
from bones_let_out import OWN, UPRIGHT, Subject

FILED = simm.read_joints(HEAVY)
WIDE = 0.36
MODEL = bones_hip_walk.shaped(FILED, WIDE, True)
RIGHT, LEFT = "floor", "floor_L"
LEG = legs.Leg("a made-up pair", legs.BIRDS, "hips", RIGHT, ("hip_extension", "knee_angle", "ankle_angle"), ("hip_abduction", "hip_rotation"), ("knee_varus", "roll"), "hips", ("thigh", "shin", "foot"), "knee_angle")
PARTS = (("thigh", "shin", "foot"), ("thigh_L", "shin_L", "foot_L"))
WHO = Subject(LEG, PARTS, "hips", "bar", RIGHT)
THEIRS = {"other": {"hip_abduction": 40.0, "hip_rotation": 10.0}}
REAL_SCALES = bones_balance.scales
STEP = 0.3
STOOD = {"own_height": {"drop_m": 0.2}}


def ready(model: simm.Model) -> bones_balance.Scales:
    st = bones_stand.stance(
        model, moved="hips", planted=(RIGHT, LEFT), stands_in=RIGHT, fold=("hip_extension", "knee_angle", "ankle_angle"), sideways=("roll", "knee_varus", "hip_abduction", "hip_rotation")
    )
    return REAL_SCALES(model, {RIGHT: ("sole", "ankle"), LEFT: ("sole_L", "ankle_L")}, "ankle_angle", RIGHT, st)


def boned(model: simm.Model) -> simm.Model:
    """The same with its hips' bone named for the bar that stands in for a pubis."""
    return replace(model, segments={**model.segments, "hips": replace(model.segments["hips"], bones=("bar.asc",))})


def bones() -> dict[str, Any]:
    """A block for each bone, where the model rests it: slim ones for the legs, and between the thighs a bar set to the right of the middle."""
    rest = simm.placed(FILED, None, RIGHT)
    # The hips here lie about -0.05 across and are walked 0.36 m apart, so a thigh hanging straight has its near side 0.15 m from the middle.
    # The bar reaches 0.155 m to the right of the middle, which just meets the right thigh, and 0.12 m to the left, which does not meet the left.
    boxes: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {"bar": ((-0.3, -1.25, -0.17), (0.5, -0.4, 0.105))}
    for name, low, high in (("thigh", -1.15, 0.0), ("shin", -0.65, 0.0), ("foot", -0.03, 0.03)):
        boxes[name] = boxes[f"{name}_L"] = ((-0.031, low, -0.031), (0.032, high, 0.033))
    out: dict[str, Any] = {}
    for name, (low, high) in boxes.items():
        corners, faces = block(low, high, 2)
        out[f"leg.{name}.asc.points"] = simm.moved(corners, rest["hips" if name == "bar" else name])
        out[f"leg.{name}.asc.faces"] = faces
    return out


def made_up() -> Any:
    return mock.patch.object(bones_balance, "scales", side_effect=ready)


def pared() -> Any:
    """Few frames a second, and the made-up pair's own names where the clearance tool asks for its own."""
    return mock.patch.multiple(bones_step, FPS=3)


def named() -> Any:
    return mock.patch.object(bones_clear, "LEGS", PARTS)


@functools.cache
def before() -> tuple[dict[str, Any], dict[str, Any]]:
    """What the two studies before would have saved of the pair with the rule as written: the walks, and their crossings."""
    walks: list[Any] = []
    crossed: dict[str, Any] = {}
    film = {
        "segments": np.array(sorted(MODEL.segments)),
        "rest": np.array([simm.placed(FILED, None, RIGHT)[name] for name in sorted(MODEL.segments)]),
        "bones": np.array([bone for name in sorted(MODEL.segments) for bone in boned(MODEL).segments[name].bones]),
        "bone_segment": np.array([name for name in sorted(MODEL.segments) for _ in boned(MODEL).segments[name].bones]),
    }
    order = sorted(MODEL.segments)
    with made_up(), pared(), named():
        parts, hips, _ = bones_clear.shaped(bones(), film, PARTS, "hips")
        asked, hanging = bones_clear.pairs(PARTS), bones_clear.hung(list(hips), PARTS)
        for at, track in enumerate((None, None, 0.16)):
            w = ready(MODEL)
            told, frames = bones_hip_walk.trodden_to(w, 0.2, STEP, track)
            assert told["gave_out"] is None
            walks.append(json.loads(json.dumps(told)))
            pose = bones_hip_walk.posed(w, frames, order)
            series = bones_clear.measured((parts, hips, order, pose["world"], asked, hanging, "hips"))
            crossed[f"wide_midline.{at}"] = bones_clear.summed(series, asked, bones_clear.grouped(PARTS), hanging, pose["down"], PARTS, "hips")
    return {"track": {"step_m": STEP, "series": {"wide_midline": {"walks": walks}}}}, {"walks": crossed}


WALKS: dict[tuple[float, ...], Any] = {}
REAL_WALKED = bones_let_out.walked


def once(job: Any) -> Any:
    """A walk solved the first time it is asked for and handed out again after, for the study is asked for more than once."""
    leans = tuple(job[0].st.fold[f"{name}{side}"] for name in LEG.hip for side in ("", "_L"))
    key = (*leans, *job[1:3], -1.0 if job[3] is None else job[3])
    if key not in WALKS:
        WALKS[key] = REAL_WALKED(job)
    return copy.deepcopy(WALKS[key])


def study(walked: Any = None, cleared: Any = None, theirs: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
    own_walked, own_cleared = before()
    solving = mock.patch.object(bones_let_out, "walked", side_effect=once) if bones_let_out.walked is REAL_WALKED else contextlib.nullcontext()
    with solving, made_up(), pared(), named(), mock.patch.multiple(bones_let_out, PIECE=7, SHIFTS=(0.0, -0.04, -1.0)):
        return bones_let_out.study(boned(FILED), boned(MODEL), STOOD, walked or own_walked, cleared or own_cleared, bones(), THEIRS if theirs is None else theirs, 1, WHO)


@functools.cache
def studied() -> tuple[dict[str, Any], dict[str, Any]]:
    return study()


class LeanTest(unittest.TestCase):
    def test_halfway_is_the_middle_of_each_of_the_hips_two_sideways_ranges(self) -> None:
        ranges = {"hip_extension": [0.0, 90.0], "hip_abduction": [-2.0, 68.0], "hip_rotation": [-30.0, 10.0]}
        self.assertEqual(bones_let_out.halfway(ranges), {"hip_abduction": 33.0, "hip_rotation": -10.0})

    def test_the_rule_as_written_leaves_the_hip_upright_and_its_own_ranges_let_it_out_by_half(self) -> None:
        self.assertEqual(
            bones_let_out.leaned(MODEL, THEIRS, LEG),
            {UPRIGHT: {"hip_abduction": 0.0, "hip_rotation": 0.0}, OWN: {"hip_abduction": 22.5, "hip_rotation": 0.0}, "other": {"hip_abduction": 40.0, "hip_rotation": 10.0}},
        )

    def test_an_amount_the_file_does_not_let_the_hip_go_to_is_refused(self) -> None:
        for turns in ({"hip_abduction": 45.5, "hip_rotation": 0.0}, {"hip_abduction": -0.5, "hip_rotation": 0.0}, {"hip_abduction": 1.0, "hip_rotation": -31.0}):
            with self.subTest(turns=turns), self.assertRaisesRegex(ValueError, "does not let it go"):
                bones_let_out.leaned(MODEL, {"other": turns}, LEG)

    def test_both_hips_are_leant_and_nothing_else_of_the_stance_is_changed(self) -> None:
        w = ready(MODEL)
        out = bones_let_out.readied(w, {"hip_abduction": 12.0, "hip_rotation": -3.0})
        self.assertEqual(out.st.fold, {**w.st.fold, "hip_abduction": 12.0, "hip_abduction_L": 12.0, "hip_rotation": -3.0, "hip_rotation_L": -3.0})
        self.assertNotIn("hip_abduction", w.st.fold)
        self.assertIs(out.st.model, w.st.model)
        self.assertEqual((out.toes, out.middle, out.st.flat), (w.toes, w.middle, w.st.flat))
        again = bones_let_out.readied(out, {"hip_abduction": 5.0})
        self.assertEqual([again.st.fold[name] for name in ("hip_abduction", "hip_abduction_L", "hip_rotation")], [5.0, 5.0, -3.0])
        with self.assertRaisesRegex(ValueError, "no coordinate"):
            bones_let_out.readied(w, {"hip_wobble": 1.0})

    def test_a_left_leg_that_does_not_mirror_the_right_one_is_refused(self) -> None:
        turns = {"hip_abduction": 20.0, "hip_rotation": 10.0}
        bones_let_out.alike(MODEL, turns, "hips", LEG)
        for turn in ("hip_abduction", "hip_rotation"):
            wrong = simm.read_joints(HEAVY.replace(f"mirror({turn}_L)", f"same({turn}_L)"))
            with self.subTest(turn=turn), self.assertRaisesRegex(ValueError, "mirror image"):
                bones_let_out.alike(wrong, turns, "hips", LEG)
        # Tilted out and not turned, a knee that is no mirror image is as high and as far ahead as one that is, and off to the side only.
        wrong = simm.read_joints(HEAVY.replace("mirror(hip_abduction_L)", "same(hip_abduction_L)"))
        with self.assertRaisesRegex(ValueError, "left shin"):
            bones_let_out.alike(wrong, {"hip_abduction": 20.0, "hip_rotation": 0.0}, "hips", LEG)


class MeasureTest(unittest.TestCase):
    def test_a_knee_is_told_from_its_own_hip_and_outward_on_both_sides(self) -> None:
        order = ["thigh", "thigh_L", "shin", "shin_L"]
        control = np.tile(np.eye(4), (3, 4, 1, 1))
        control[:, 0, 2, 3], control[:, 1, 2, 3] = 0.2, -0.2
        control[:, 2, 2, 3], control[:, 3, 2, 3] = 0.2, -0.2
        world = control.copy()
        # The whole body moved aside does not count. The right knee goes 1, 2 and 6 cm out, the left one 3 cm out and 4 cm ahead throughout.
        world[:, :, 2, 3] += 0.5
        world[:, 2, 2, 3] += np.array([0.01, 0.02, 0.06])
        world[:, 3, 2, 3] -= 0.03
        world[:, 3, 0, 3] += 0.04
        found = bones_let_out.knees(world, control, order, LEG)
        np.testing.assert_allclose(found["right"]["out_m"], [0.01, 0.02, 0.06], atol=1e-12)
        np.testing.assert_allclose(found["right"]["moved_m"], [0.02, 0.06], atol=1e-12)
        np.testing.assert_allclose(found["left"]["out_m"], [0.03, 0.03, 0.03], atol=1e-12)
        np.testing.assert_allclose(found["left"]["moved_m"], [0.05, 0.05], atol=1e-12)

    def test_a_bone_is_moved_across_the_animal_and_no_other_way(self) -> None:
        corners, faces = block((0.1, 0.2, -0.1), (0.3, 0.5, 0.02))
        shape = clear.joined([(corners, faces)])
        rest = simm.turn((0.0, 1.0, 0.0), 90.0) @ simm.turn((1.0, 0.0, 0.0), 0.0)
        rest[:3, 3] = (1.0, 2.0, 3.0)
        was, now = shape.at(rest).corners, bones_let_out.aside(shape, rest, -0.3).at(rest).corners
        np.testing.assert_allclose(now - was, np.tile([0.0, 0.0, -0.3], (len(was), 1)), atol=1e-12)


    def test_one_pair_of_triangles_that_cross_is_a_part_through_a_bone_in_its_own_frame_and_column(self) -> None:
        def single(corners: Any) -> clear.Shape:
            return clear.joined([(np.array(corners, dtype=np.float64), np.array([[0, 1, 2]]))])

        flat, upright = single([[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]]), single([[0.0, -0.5, -0.1], [0.0, 0.5, -0.1], [0.0, 0.5, 0.2]])
        # Three frames of two parts and the pelvis. The first part is lifted clear in the first, and the pelvis goes with the second part in the last.
        world = np.tile(np.eye(4), (3, 3, 1, 1))
        world[:, 1, 1, 3] = 9.0
        world[0, 0, 1, 3] = 9.0
        world[2, 2, 1, 3] = 9.0
        found = bones_let_out.pressed(({"near": upright, "far": upright}, flat, "pelvis", ["near", "far", "pelvis"], world))
        self.assertEqual(found.tolist(), [[False, False], [True, False], [False, True]])


class StudyTest(unittest.TestCase):
    def test_every_lean_is_walked_with_the_feet_under_the_hips_and_set_in(self) -> None:
        found, film = studied()
        self.assertEqual(list(found["walks"]), ["upright.under", "upright.set_in", "own.under", "own.set_in", "other.under", "other.set_in"])
        self.assertEqual([str(name) for name in film["walks"]], list(found["walks"]))
        for name, one in found["walks"].items():
            with self.subTest(walk=name):
                self.assertIsNone(one["gave_out"])
                self.assertEqual(one["found"], one["asked"])
                self.assertEqual(f"{one['lean']}.{one['feet']}", name)
                self.assertAlmostEqual(one["track_m"], 0.16 if one["feet"] == "set_in" else found["walks"]["upright.under"]["track_m"], places=9)
                self.assertEqual(len(film[f"{name}.world"]), one["frames"])
                self.assertLess(one["off_target_m"], 1e-5)
                least, most = one["joints"]["knee_angle"]["used"]
                self.assertGreater(most, least + 1.0)
        self.assertAlmostEqual(found["hips_m"], WIDE, places=9)

    def test_the_hips_go_out_as_far_as_they_are_leant_and_the_knees_with_them(self) -> None:
        walks = studied()[0]["walks"]
        for feet in ("under", "set_in"):
            for side, mark in (("right", ""), ("left", "_L")):
                turned = [walks[f"{lean}.{feet}"]["joints"][f"hip_abduction{mark}"]["used"][1] for lean in (UPRIGHT, OWN, "other")]
                # The least a knee is held out in the walk, for at the most the feet and the body's lean decide it more than the rule does.
                out = [walks[f"{lean}.{feet}"]["knee"][side]["out_m"][0] for lean in (UPRIGHT, OWN, "other")]
                self.assertEqual(turned, sorted(turned))
                self.assertGreater(out[1], out[0] + 0.002)
                self.assertGreater(out[2], out[1] + 0.002)
                self.assertGreater(walks[f"{OWN}.{feet}"]["knee"][side]["moved_m"][1], 0.002)
                self.assertEqual(walks[f"{UPRIGHT}.{feet}"]["knee"][side]["moved_m"], [0.0, 0.0])

    def test_the_counts_are_the_frames_a_leg_is_through_the_bar_where_it_is_and_moved_across(self) -> None:
        found, film = studied()
        self.assertAlmostEqual(found["pubis"]["sideways_m"][0], -0.12, places=9)
        self.assertAlmostEqual(found["pubis"]["sideways_m"][1], 0.155, places=9)
        for name, one in found["walks"].items():
            with self.subTest(walk=name):
                through = np.asarray(film[f"{name}.hips.crossing"]) > 0
                told = one["crossing"]
                self.assertEqual(told["pelvis"], int(through.any(axis=1).sum()))
                self.assertEqual(told["by_leg"], {"right": int(through[:, :3].any(axis=1).sum()), "left": int(through[:, 3:].any(axis=1).sum())})
                self.assertEqual(told["by_bone"], {"bar": told["pelvis"]})
                self.assertEqual(told["legs"], int((np.asarray(film[f"{name}.crossing"]) > 0).any(axis=1).sum()))
                self.assertEqual([moved["by_m"] for moved in told["pubis_moved"]], [0.0, -0.04, -1.0])
                here, over, away = told["pubis_moved"]
                self.assertEqual((here["through"], here["by_leg"]), (told["pelvis"], told["by_leg"]))
                # Moved to the left the bar meets the right leg no more often and the left leg no less, and moved clean past both it meets neither.
                self.assertLessEqual(over["by_leg"]["right"], here["by_leg"]["right"])
                self.assertGreaterEqual(over["by_leg"]["left"], here["by_leg"]["left"])
                self.assertEqual((away["through"], away["by_leg"]), (0, {"right": 0, "left": 0}))
        uneven = found["walks"]["upright.set_in"]["crossing"]
        # The bar reaches farther to the right, so the right leg meets it more often. Moved over, the left one does.
        self.assertGreater(uneven["by_leg"]["right"], uneven["by_leg"]["left"])
        self.assertLess(uneven["pubis_moved"][1]["by_leg"]["right"], uneven["pubis_moved"][1]["by_leg"]["left"])
        self.assertEqual(bones_let_out.SHIFTS, (-0.01, -0.02, -0.03, -0.04))

    def test_the_bones_are_hung_as_the_file_rests_them_and_not_as_the_wider_model_does(self) -> None:
        _, film = studied()
        order = [str(name) for name in film["segments"]]
        rest = simm.placed(FILED, None, RIGHT)
        np.testing.assert_allclose(film["rest"], [rest[name] for name in order], atol=1e-12)
        corners: Array = simm.moved(film["shape.thigh_L.corners"], rest["thigh_L"])
        np.testing.assert_allclose(corners, bones()["leg.thigh_L.asc.points"], atol=1e-9)

    def test_a_walk_measured_in_pieces_is_the_walk_measured_whole(self) -> None:
        found, _ = studied()
        for feet, at in (("under", 0), ("set_in", 2)):
            whole = before()[1]["walks"][f"wide_midline.{at}"]
            mine = found["walks"][f"{UPRIGHT}.{feet}"]["crossing"]
            self.assertEqual((mine["legs"], mine["pelvis"], mine["neither"]), (whole["legs"]["through_frames"], whole["hips"]["through_frames"], whole["clear_frames"]))
            self.assertEqual(found["control"][feet], {"walk": f"wide_midline.{at}", "differs": None, "crosses_as_counted": [mine["legs"], mine["pelvis"], mine["neither"]]})

    def test_a_saved_walk_or_count_that_is_not_the_rule_as_written_is_refused(self) -> None:
        walked, cleared = before()
        other = copy.deepcopy(walked)
        other["track"]["series"]["wide_midline"]["walks"][2]["carried_m"] += 0.01
        fewer = copy.deepcopy(cleared)
        fewer["walks"]["wide_midline.2"]["hips"]["through_frames"] += 1
        for wrong, said in (({"walked": other}, "carried_m"), ({"cleared": fewer}, "crosses in")):
            with self.subTest(said=said), self.assertRaisesRegex(SystemExit, f"feet set_in, the walk is not the one saved.*{said}"):
                study(**wrong, theirs={})

    def test_no_lean_is_walked_before_the_two_legs_are_held_to_be_alike(self) -> None:
        asked: list[Any] = []

        def told(model: Any, turns: Any, *_: Any) -> None:
            asked.append(turns)
            if turns["hip_abduction"] == 40.0:
                raise ValueError("not its mirror image")

        with mock.patch.object(bones_let_out, "alike", side_effect=told), self.assertRaisesRegex(ValueError, "mirror image"):
            study()
        self.assertEqual([turns["hip_abduction"] for turns in asked], [0.0, 22.5, 40.0])

    def test_a_rule_as_written_that_loses_a_foot_is_refused_and_another_is_told(self) -> None:
        def losing(lost: float) -> Any:
            def one(job: Any) -> Any:
                told, pose = once(job)
                return ({**told, "gave_out": "a move", "found": 3}, {}) if job[0].st.fold["hip_abduction"] == lost else (told, pose)

            return mock.patch.object(bones_let_out, "walked", side_effect=one)

        with losing(0.0), self.assertRaisesRegex(SystemExit, "as written does not walk"):
            study(theirs={})
        with losing(22.5):
            found, film = study(theirs={})
        self.assertEqual([str(name) for name in film["walks"]], ["upright.under", "upright.set_in"])
        self.assertEqual((found["walks"]["own.under"]["gave_out"], found["walks"]["own.under"]["found"]), ("a move", 3))
        self.assertNotIn("crossing", found["walks"]["own.under"])


class MainTest(unittest.TestCase):
    def test_the_table_is_written_and_verified_and_a_changed_one_is_refused(self) -> None:
        found, film = studied()
        with tempfile.TemporaryDirectory() as folder:
            shapes, out, kept = Path(folder) / "bones.npz", Path(folder) / "let_out.json", Path(folder) / "let_out.npz"
            np.savez(shapes, nothing=np.zeros(1))
            asked = ["--leg", "none.zip", "--shapes", str(shapes), "--out", str(out), "--film", str(kept)]
            said = io.StringIO()
            with mock.patch.object(bones_let_out, "joints", return_value=FILED), mock.patch.object(bones_let_out, "study", return_value=(found, film)) as studies, contextlib.redirect_stdout(said):
                bones_let_out.main(asked)
                bones_let_out.main([*asked, "--verify"])
                table = json.loads(out.read_text(encoding="utf-8"))
                table["walks"]["own.under"]["crossing"]["pelvis"] += 1
                out.write_text(json.dumps(table), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "not what was found"):
                    bones_let_out.main([*asked, "--verify"])
                bad = copy.deepcopy(found)
                bad["walks"]["own.under"]["off_target_m"] = 1.0
                studies.return_value = (bad, film)
                with self.assertRaisesRegex(SystemExit, "own.under"):
                    bones_let_out.main(asked)
            self.assertIn("agrees with let_out.json", said.getvalue())
            self.assertEqual(table["version"], "bones-v21")
            theirs = studies.call_args.args[6]
            self.assertAlmostEqual(theirs["alligator"]["hip_abduction"], 32.48, delta=0.01)
            self.assertAlmostEqual(theirs["tinamou"]["hip_rotation"], 12.1, delta=0.01)
            # The model handed over has its hips as far apart as the joining study says, and the file's own is handed over beside it.
            filed, model = studies.call_args.args[:2]
            self.assertIs(filed, FILED)
            self.assertGreater(hips.apart(model, "hip", "hip_L"), 0.37)


if __name__ == "__main__":
    unittest.main()
