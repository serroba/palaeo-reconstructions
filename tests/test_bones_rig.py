"""The plan of an armature from a joint file, and the reading of a joint it stands on."""

from __future__ import annotations

import dataclasses
import sys
import unittest
from itertools import permutations
from math import cos, radians, sin
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bones import rig, simm
from bones.made_up import AXES, LEG

# An arm held straight out to the side, so that its bones run along the axis across the body.
SIDEWAYS = f"""name Made-up arm

beginsegment body
endsegment
beginsegment upper
endsegment
beginsegment lower
endsegment

beginjoint shoulder
segments body upper
order t r1 r2 r3
{AXES}
tx constant 0.0
ty constant 0.2
tz constant 0.3
r1 function same(lift)
r2 constant 0.0
r3 function same(swing)
endjoint

beginjoint elbow
segments upper lower
order t r3 r1 r2
{AXES}
tx constant 0.0
ty constant 0.0
tz constant 0.5
r1 constant 0.0
r2 function same(bend)
r3 constant 0.0
endjoint

begingencoord lift
range -40.0 60.0
endgencoord
begingencoord swing
range -30.0 30.0
endgencoord
begingencoord bend
range 0.0 120.0
endgencoord

beginnaturalcubicspline same
(-360.0, -360.0)
(360.0, 360.0)
endnaturalcubicspline
"""


def tilted(model: simm.Model, names: tuple[str, ...], by: np.ndarray) -> simm.Model:
    """The same model with the three axes of some joints turned together, so that they stay square to one another."""
    joints = tuple(
        dataclasses.replace(joint, axes=tuple((float(x), float(y), float(z)) for x, y, z in (by @ np.array(axis) for axis in joint.axes)))
        if joint.name in names
        else joint
        for joint in model.joints
    )
    return dataclasses.replace(model, joints=joints)


def anywhere(model: simm.Model, seed: int) -> dict[str, float]:
    """Every coordinate somewhere in its range."""
    random = np.random.default_rng(seed)
    return {name: float(random.uniform(one.low, one.high)) for name, one in model.coordinates.items()}


def as_the_importer_composes(
    order: tuple[str, ...], axes: tuple[tuple[float, float, float], ...], angles: tuple[float, float, float], step: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """A joint as the SIMM importer's source builds it, written again from what that source does.

    It works on row vectors. Each rotation carries the frame's axes and the
    joint's own axes along with it, so the next is about an axis that has
    already moved. The translation is taken along the axes as they stand
    when its turn comes, and is added after all three rotations. A point `p`
    of the second segment then lies at `p @ rows + shift` in the first.
    """
    frame = np.eye(3)
    spin = [np.array(axis, dtype=np.float64) / np.linalg.norm(axis) for axis in axes]
    rows, shift = np.eye(3), np.zeros(3)
    for word in order:
        if word == "t":
            shift = np.array(step) @ frame
            continue
        axis, angle = spin[int(word[1]) - 1], radians(angles[int(word[1]) - 1])

        def carried(vector: np.ndarray, axis: np.ndarray = axis, angle: float = angle) -> np.ndarray:
            turned: np.ndarray = vector * cos(angle) + np.cross(axis, vector) * sin(angle) + axis * float(axis @ vector) * (1 - cos(angle))
            return turned

        rows = rows @ np.stack([carried(one) for one in np.eye(3)])
        frame = np.stack([carried(one) for one in frame])
        spin = [carried(one) for one in spin]
    return rows, shift


class ReadingTest(unittest.TestCase):
    def test_the_reader_composes_a_joint_as_the_importers_source_does_in_every_order(self) -> None:
        random = np.random.default_rng(42)
        for order in permutations(("t", "r1", "r2", "r3")):
            for _ in range(5):
                axes = tuple(tuple(float(part) for part in random.normal(size=3)) for _ in range(3))
                angles = tuple(float(angle) for angle in random.uniform(-170, 170, size=3))
                step = tuple(float(part) for part in random.normal(size=3))
                moves = {word: simm.Move(constant=amount) for word, amount in zip(simm.MOVES, (*step, *angles), strict=True)}
                joint = simm.Joint("j", "first", "second", order, axes, moves)
                mine = simm.across(simm.Model("", {}, (joint,), {}, {}), joint, {})
                rows, shift = as_the_importer_composes(order, axes, angles, step)
                points = random.normal(size=(6, 3))
                with self.subTest(order=order):
                    np.testing.assert_allclose(simm.moved(points, mine), points @ rows + shift, atol=1e-12)

    def test_the_two_agree_on_which_way_a_turn_goes(self) -> None:
        rows, _ = as_the_importer_composes(("r3", "r1", "r2", "t"), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0, 0, 90), (0, 0, 0))
        np.testing.assert_allclose(np.array([1.0, 0.0, 0.0]) @ rows, [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(simm.moved(np.array([[1.0, 0.0, 0.0]]), simm.turn((0, 0, 1), 90))[0], [0, 1, 0], atol=1e-12)


class PlanTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = simm.read_joints(LEG)
        self.bones = rig.plan(self.model, "hips", "floor")
        self.named = {bone.name: bone for bone in self.bones}

    def test_every_segment_gets_a_bone_hung_from_the_root_with_parents_first(self) -> None:
        self.assertEqual({bone.name: bone.parent for bone in self.bones}, {
            "hips": None, "thigh": "hips", "thigh_L": "hips", "tail": "hips", "shin": "thigh", "foot": "shin", "floor": "foot",
        })
        seen: set[str | None] = {None}
        for bone in self.bones:
            self.assertIn(bone.parent, seen)
            seen.add(bone.name)
        self.assertEqual({bone.name: bone.joint for bone in self.bones}["floor"], "sole")

    def test_a_bones_head_is_the_centre_of_the_joint_it_hangs_by(self) -> None:
        rest = simm.placed(self.model, None, "floor")
        joints = {joint.name: joint for joint in self.model.joints}
        for bone in self.bones:
            if bone.joint is None or bone.joint == "tail_base":
                continue
            with self.subTest(bone=bone.name):
                np.testing.assert_allclose(bone.head, simm.centre(self.model, joints[bone.joint], rest), atol=1e-12)
        # A joint walked the way it runs carries its translation first, and turns about where that leads.
        np.testing.assert_allclose(self.named["tail"].head, rest["tail"][:3, 3], atol=1e-12)
        np.testing.assert_allclose(self.named["tail"].head - self.named["hips"].head, [-0.6, 0.1, 0.0], atol=1e-12)

    def test_the_bones_stand_where_the_reader_puts_the_segments_at_any_pose(self) -> None:
        for stand in ("floor", "hips", None):
            bones = rig.plan(self.model, "hips", stand)
            standing = simm.placed(self.model, None, stand or "hips")["hips"]
            for seed in range(60):
                values = anywhere(self.model, seed)
                mine = rig.segments(bones, values)
                theirs = simm.placed(self.model, values, "hips")
                for name in self.model.segments:
                    with self.subTest(stand=stand, seed=seed, segment=name):
                        np.testing.assert_allclose(mine[name], standing @ theirs[name], atol=1e-12)

    def test_at_rest_the_bones_stand_as_the_model_stands(self) -> None:
        rest = simm.placed(self.model, None, "floor")
        for name, matrix in rig.segments(self.bones).items():
            np.testing.assert_allclose(matrix, rest[name], atol=1e-12)

    def test_a_bone_runs_down_its_segment_toward_the_next_joint_along_one_of_its_axes(self) -> None:
        runs = {name: (bone.within[:, 1].tolist(), bone.length) for name, bone in self.named.items()}
        self.assertEqual(runs["thigh"], ([0.0, -1.0, 0.0], 1.2))
        self.assertEqual(runs["shin"], ([0.0, -1.0, 0.0], 0.7))
        self.assertEqual(runs["foot"], ([1.0, 0.0, 0.0], 0.4))
        # Nothing follows the floor, and three bones follow the hips: each runs forward at a set length.
        self.assertEqual(runs["floor"], ([1.0, 0.0, 0.0], rig.LEAF))
        self.assertEqual(runs["hips"], ([1.0, 0.0, 0.0], rig.LEAF))
        for bone in self.bones:
            with self.subTest(bone=bone.name):
                np.testing.assert_allclose(np.cross(bone.within[:, 0], bone.within[:, 1]), bone.within[:, 2], atol=1e-12)
                np.testing.assert_allclose(bone.axes, simm.placed(self.model, None, "floor")[bone.name][:3, :3] @ bone.within, atol=1e-12)

    def test_a_bone_that_runs_across_the_body_keeps_a_right_handed_frame(self) -> None:
        model = simm.read_joints(SIDEWAYS)
        bones = rig.plan(model, "body")
        upper = {bone.name: bone for bone in bones}["upper"]
        # The upper arm runs to the elbow along its segment's Z, so its own Z is the segment's X and its own X the segment's Y.
        np.testing.assert_allclose(upper.within, [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-12)
        self.assertEqual(upper.length, 0.5)
        for seed in range(40):
            values = anywhere(model, seed)
            theirs = simm.placed(model, values, "body")
            for name, mine in rig.segments(bones, values).items():
                with self.subTest(seed=seed, segment=name):
                    np.testing.assert_allclose(mine, theirs[name], atol=1e-12)

    def test_a_joint_walked_against_is_undone_the_other_way_in_the_other_order(self) -> None:
        thigh = self.named["thigh"]
        self.assertEqual(thigh.mode, "ZXY")
        told = {turn.coordinate: (rig.AXES[turn.axis], turn.low, turn.high) for turn in thigh.turns}
        # The thigh's bone keeps the segment's Z and turns its X and Y about, so only the turn about Z changes sign.
        self.assertEqual(told["hip_extension"], ("Z", (-65.0, 65.0), (45.0, -45.0)))
        self.assertEqual(told["hip_abduction"], ("X", (0.0, 0.0), (45.0, 45.0)))
        self.assertEqual(told["hip_rotation"], ("Y", (-30.0, -30.0), (30.0, 30.0)))
        # The other thigh's joint lists its turns in another order and reverses one. Nothing follows that thigh,
        # so its bone runs forward, and the segment's X is the bone's Y: the reversed turn is reversed back.
        other = self.named["thigh_L"]
        self.assertEqual(other.mode, "XZY")
        self.assertEqual({turn.coordinate: turn.high for turn in other.turns if turn.coordinate}, {"hip_extension_L": (45.0, -45.0), "hip_abduction_L": (45.0, 45.0)})
        self.assertEqual([turn.coordinate for turn in other.turns], [None, "hip_extension_L", "hip_abduction_L"])

    def test_a_joint_walked_the_way_it_runs_keeps_its_turns_and_applies_the_last_first(self) -> None:
        tail = self.named["tail"]
        self.assertEqual(tail.mode, "XYZ")
        self.assertEqual([turn.coordinate for turn in tail.turns], ["tail_swing", None, "tail_angle"])
        # The tail's bone runs along the segment's X, so the segment's Y is the bone's X turned round.
        self.assertEqual(tail.turns[0].high, (20.0, -20.0))
        self.assertEqual(tail.turns[2].high, (30.0, 30.0))

    def test_a_turn_stays_at_the_end_of_its_range_beyond_it(self) -> None:
        knee = next(turn for turn in self.named["shin"].turns if turn.coordinate == "knee_angle")
        self.assertEqual(rig.turned(knee, {"knee_angle": 40.0}), -40.0)
        self.assertEqual(rig.turned(knee, {"knee_angle": 130.0}), -90.0)
        self.assertEqual(rig.turned(knee, {"knee_angle": -55.0}), 10.0)
        self.assertEqual(rig.turned(knee, {}), 0.0)
        self.assertEqual(rig.turned(rig.Turn(1), {"knee_angle": 40.0}), 0.0)
        at_end = rig.posed(self.bones, {"knee_angle": 90.0, "hip_abduction": 0.0})
        beyond = rig.posed(self.bones, {"knee_angle": 115.0, "hip_abduction": -20.0})
        for name in at_end:
            np.testing.assert_allclose(beyond[name], at_end[name], atol=1e-12)
        self.assertGreater(float(np.abs(at_end["foot"] - rig.posed(self.bones, {"knee_angle": 60.0})["foot"]).max()), 0.1)

    def test_only_the_bones_below_a_joint_move_with_its_coordinate(self) -> None:
        rest, bent = rig.posed(self.bones), rig.posed(self.bones, {"knee_angle": 50.0})
        moved = {name for name in rest if float(np.abs(rest[name] - bent[name]).max()) > 1e-9}
        self.assertEqual(moved, {"shin", "foot", "floor"})
        # The knee is where the shin's head is, and it stays there.
        np.testing.assert_allclose(bent["shin"][:3, 3], rest["shin"][:3, 3], atol=1e-12)


    def test_a_joint_about_tilted_axes_that_are_square_turns_its_bone_about_them(self) -> None:
        by = simm.turn((1.0, 2.0, 3.0), 25.0)[:3, :3]
        # One joint walked against the way it runs, one walked the way it runs, and both with a third.
        for names in (("knee",), ("tail_base",), ("knee", "tail_base", "hip_L")):
            model = tilted(self.model, names, by)
            for stand in ("floor", "hips"):
                bones = rig.plan(model, "hips", stand)
                standing = simm.placed(model, None, stand)["hips"]
                for seed in range(40):
                    values = anywhere(model, seed)
                    mine, theirs = rig.segments(bones, values), simm.placed(model, values, "hips")
                    for name in model.segments:
                        with self.subTest(joints=names, stand=stand, seed=seed, segment=name):
                            np.testing.assert_allclose(mine[name], standing @ theirs[name], atol=1e-12)
        model = tilted(self.model, ("knee", "tail_base"), by)
        named = {bone.name: bone for bone in rig.plan(model, "hips", "floor")}
        joints = {joint.name: joint for joint in model.joints}
        rest = simm.placed(model, None, "floor")
        for bone, joint, toward in (("shin", "knee", "foot"), ("tail", "tail_base", None)):
            within, axes = named[bone].within, np.array(joints[joint].axes).T
            # Each of the bone's own axes is one of the joint's, along it or against it, and the three are right-handed.
            np.testing.assert_allclose(np.sort(np.abs(within.T @ axes), axis=0), [[0.0] * 3, [0.0] * 3, [1.0] * 3], atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(within)), 1.0)
            # None of them is one of the frame's.
            self.assertLess(float(np.abs(within).max()), 0.99)
            if toward is not None:
                # It runs along whichever of the joint's axes points nearest the next joint, for as far as that joint lies along it.
                reach = rest[bone][:3, :3].T @ (rest[toward][:3, 3] - rest[bone][:3, 3])
                along = within[:, 1]
                # The two are summed in different orders, so they agree to rounding and not to the last bit.
                self.assertAlmostEqual(float(np.abs(reach @ axes).max()), abs(float(reach @ along)), places=12)
                self.assertGreater(float(reach @ along), 0.0)
                self.assertAlmostEqual(named[bone].length, float(reach @ along))
        # Untilted, the plan is what it was: every bone's axes are its frame's own.
        for bone in self.bones:
            np.testing.assert_array_equal(np.sort(np.abs(bone.within), axis=0), [[0.0] * 3, [0.0] * 3, [1.0] * 3])

    def test_what_a_bone_may_turn_about_is_its_frames_axes_or_its_joints(self) -> None:
        joints = {joint.name: joint for joint in self.model.joints}
        np.testing.assert_array_equal(rig.laid(None), np.eye(3))
        np.testing.assert_array_equal(rig.laid(joints["knee"]), np.eye(3))
        by = simm.turn((0.0, 0.0, 1.0), 30.0)[:3, :3]
        turned = {joint.name: joint for joint in tilted(self.model, ("knee",), by).joints}["knee"]
        np.testing.assert_allclose(rig.laid(turned), by, atol=1e-15)
        # Whichever runs nearest a way, pointed along it; and the nearest of the other two when one is left out.
        np.testing.assert_allclose(rig.pointing(by, np.array([-1.0, -0.2, 0.0])), -by[:, 0], atol=1e-15)
        np.testing.assert_allclose(rig.pointing(by, np.array([-1.0, -0.2, 0.0]), but=by[:, 0]), by[:, 1], atol=1e-15)
        np.testing.assert_allclose(rig.pointing(by, np.array([-1.0, -0.9, 0.0]), but=by[:, 0]), -by[:, 1], atol=1e-15)
        np.testing.assert_array_equal(rig.pointing(np.eye(3), np.array([0.0, -2.0, 1.0])), [0.0, -1.0, 0.0])
        # No nought comes out with a minus sign, which would stand in a table as -0.
        self.assertEqual(np.signbit(rig.pointing(np.eye(3), np.array([0.0, -2.0, 1.0]))).tolist(), [False, True, False])

class RefusalTest(unittest.TestCase):
    def refused(self, text: str, said: str, root: str = "hips") -> None:
        with self.assertRaisesRegex(ValueError, said):
            rig.plan(simm.read_joints(text), root)

    def test_a_root_that_is_no_segment_and_a_segment_no_joint_reaches_are_refused(self) -> None:
        self.refused(LEG, "pelvis is no segment", root="pelvis")
        with self.assertRaisesRegex(ValueError, "pelvis is no segment of this model"):
            rig.tree(simm.read_joints(LEG), "pelvis")
        self.refused(LEG.replace("beginjoint sole", "beginsegment loose\nendsegment\n\nbeginjoint sole"), "no joint reaches loose from hips")

    def test_joints_that_close_a_loop_are_refused(self) -> None:
        loop = LEG.replace("beginjoint sole", f"beginjoint weld\nsegments floor hips\norder r3 r1 r2 t\n{AXES}\n" + "\n".join(f"{word} constant 0.0" for word in simm.MOVES) + "\nendjoint\n\nbeginjoint sole")
        self.refused(loop, "closes a loop, which a tree of bones cannot hold")

    def test_a_joint_that_slides_as_it_turns_is_refused(self) -> None:
        self.refused(LEG.replace("ty constant 1.2", "ty function same(knee_angle)"), "knee slides as it turns")

    def test_a_joint_that_does_not_turn_about_the_hung_segments_origin_is_refused(self) -> None:
        # Walked against, a joint must carry its translation last; walked the way it runs, first.
        self.refused(LEG.replace("segments shin thigh\norder r3 r1 r2 t", "segments shin thigh\norder t r3 r1 r2"), "knee does not turn about the origin of shin")
        self.refused(LEG.replace("order t r3 r1 r2", "order r3 r1 r2 t"), "tail_base does not turn about the origin of tail")
        self.refused(LEG.replace("segments shin thigh\norder r3 r1 r2 t", "segments shin thigh\norder r3 t r1 r2"), "knee does not turn about the origin of shin")

    def test_a_joint_already_turned_at_rest_is_refused(self) -> None:
        self.refused(LEG.replace("r2 constant 0.0\nr3 function same(knee_angle)", "r2 constant 12.0\nr3 function same(knee_angle)"), "knee is turned at rest")
        self.refused(LEG.replace("begingencoord knee_angle\nrange -10.0 90.0", "begingencoord knee_angle\nrange 10.0 90.0"), "knee is turned at rest")

    def test_a_joint_about_an_axis_that_is_not_its_frames_own_is_refused(self) -> None:
        knee = LEG.index("beginjoint knee")
        skew = LEG[:knee] + LEG[knee:].replace("axis3 0.0 0.0 1.0", "axis3 0.0 0.6 0.8", 1)
        self.refused(skew, "knee turns about axes that are neither its frame's own nor square to one another")
        twice = LEG[:knee] + LEG[knee:].replace("axis2 0.0 1.0 0.0", "axis2 0.0 0.0 1.0", 1)
        self.refused(twice, "two turns of the joint knee share an axis")

    def test_a_direction_is_one_of_a_frames_axes_or_it_is_not(self) -> None:
        self.assertEqual(rig.own_axis(np.array([0.0, -2.0, 0.0])), (1, -1.0))
        self.assertEqual(rig.own_axis(np.array([0.0, 0.0, 0.5])), (2, 1.0))
        with self.assertRaises(ValueError):
            rig.own_axis(np.array([1.0, 1e-3, 0.0]))


if __name__ == "__main__":
    unittest.main()
