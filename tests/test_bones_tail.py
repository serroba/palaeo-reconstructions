"""The ends of a scanned centrum, the joints between them, and the chain of bones as a model.

Everything here is tried on a made-up tail whose ends are known because it
was made with them. No scan is read.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from math import atan, cos, degrees, hypot, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_tail
from bones import chain, made_up, rig, simm, tail
from bones import parts as scan

UP = np.array([0.0, 1.0, 0.0])
# A scan's corners are welded at four decimals, so a made-up end comes back to about that.
WELDED = 2e-4


def part(triangles: np.ndarray) -> scan.Part:
    """One made-up bone as a scan gives it."""
    (only,) = scan.split(triangles)
    return only


def sorted_tail(count: int = 7) -> scan.Tail:
    return scan.tail(scan.split(made_up.scanned_tail(count)[0]), up=1)


def straight(count: int = 4, long: float = 0.3, gap: float = 0.05) -> tuple[chain.Face, list[tuple[chain.Face, chain.Face]]]:
    """The ends of a straight row of bones running back along X from a hip at the origin."""
    fore, back = np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])
    found = []
    for k in range(count):
        front = -gap - k * (long + gap)
        found.append((chain.Face(np.array([front, 0.0, 0.0]), fore), chain.Face(np.array([front - long, 0.0, 0.0]), back)))
    return chain.Face(np.zeros(3), back), found


def modelled(found_hip: chain.Face, found: list[tuple[chain.Face, chain.Face]], allow: float = 10.0) -> tuple[simm.Model, list[chain.Joint], list[str]]:
    turning = chain.joints(found_hip, found, UP)
    names = [f"vertebra_{k + 1}" for k in range(len(found))]
    model = chain.model("made up", "hip", names, np.array([one.centre for one in turning]), np.array([one.axes for one in turning]), [["hip"], *([name] for name in names)], allow)
    return model, turning, names


def made_ends() -> tuple[chain.Face, list[tuple[chain.Face, chain.Face]]]:
    """The made-up tail's ends as it was made, with no scan between."""
    _, made = made_up.tail_pieces()
    found = [(chain.Face(front, chain.unit(front - back)), chain.Face(back, chain.unit(back - front))) for front, back, _, _ in made]
    return chain.Face(made_up.HIP_END, np.array([-1.0, 0.0, 0.0])), found


class EndTest(unittest.TestCase):
    def test_a_flat_end_is_found_where_it_is(self) -> None:
        front, back = np.array([0.2, 0.1, -0.3]), np.array([-0.4, 0.0, -0.2])
        way = chain.unit(back - front)
        end = tail.facing(part(made_up.bar(front, back, 0.1, sides=24)), way)
        np.testing.assert_allclose(end.centre, back, atol=WELDED)
        np.testing.assert_allclose(end.normal, way, atol=1e-3)
        # A disc of the same area as the many-sided end it stands for.
        self.assertAlmostEqual(end.radius, 0.1 * sqrt(24 * sin(2 * pi / 24) / (2 * pi)), places=3)
        self.assertAlmostEqual(end.share, 1.0, places=6)
        self.assertLess(end.relief, 2 * WELDED)
        self.assertEqual(len(end.faces), 24)

    def test_the_middle_of_a_hollow_end_lies_inside_the_hollow_a_third_of_its_depth_down(self) -> None:
        front, back = np.array([0.0, 0.0, 0.0]), np.array([-0.5, 0.0, 0.0])
        end = tail.facing(part(made_up.bar(front, back, 0.1, hollow=0.03)), np.array([1.0, 0.0, 0.0]))
        np.testing.assert_allclose(end.centre, [-0.01, 0.0, 0.0], atol=WELDED)
        np.testing.assert_allclose(end.normal, [1.0, 0.0, 0.0], atol=1e-3)
        self.assertAlmostEqual(end.relief, 0.03, places=3)

    def test_an_end_sunk_more_steeply_than_the_angle_allows_is_not_taken_as_facing(self) -> None:
        bone = part(made_up.bar(np.zeros(3), np.array([-0.5, 0.0, 0.0]), 0.1, hollow=0.2))
        with self.assertRaisesRegex(ValueError, "no part of the surface faces that way"):
            tail.facing(bone, np.array([1.0, 0.0, 0.0]), within=45.0)
        # It is taken once the angle is wide enough for its slope.
        self.assertEqual(len(tail.facing(bone, np.array([1.0, 0.0, 0.0]), within=70.0).faces), 12)

    def test_the_largest_patch_is_taken_and_a_smaller_one_facing_the_same_way_left(self) -> None:
        centrum = made_up.bar(np.zeros(3), np.array([-0.5, 0.0, 0.0]), 0.1)
        process = made_up.bar(np.array([0.1, 0.3, 0.0]), np.array([-0.2, 0.3, 0.0]), 0.03)
        # Two bars that share no corner are two surfaces. Held as one part they stand for a bone with a process that reaches past its end.
        pieces = [part(one) for one in (centrum, process)]
        points = np.concatenate([one.points for one in pieces])
        starts = np.cumsum([0, *(len(one.points) for one in pieces[:-1])])
        bone = scan.Part(points, np.concatenate([one.faces + start for one, start in zip(pieces, starts, strict=True)]))
        end = tail.facing(bone, np.array([1.0, 0.0, 0.0]))
        np.testing.assert_allclose(end.centre, [0.0, 0.0, 0.0], atol=WELDED)
        self.assertAlmostEqual(end.share, 0.1**2 / (0.1**2 + 0.03**2), places=3)

    def test_every_vertebra_of_a_made_up_scan_gives_back_the_ends_it_was_made_with(self) -> None:
        _, made = made_up.scanned_tail()
        found = tail.ends(sorted_tail().vertebrae)
        self.assertEqual(len(found), len(made))
        for (front, back), (at_front, at_back, radius, hollow) in zip(found, made, strict=True):
            way = chain.unit(at_back - at_front)
            np.testing.assert_allclose(front.centre, at_front + way * hollow / 3, atol=WELDED)
            np.testing.assert_allclose(back.centre, at_back, atol=WELDED)
            np.testing.assert_allclose(front.normal, -way, atol=2e-3)
            np.testing.assert_allclose(back.normal, way, atol=2e-3)
            for end in (front, back):
                self.assertAlmostEqual(end.radius, radius * sqrt(3 / pi), places=3)
            self.assertAlmostEqual(front.relief, hollow, places=3)
            self.assertLess(back.relief, 2 * WELDED)

    def test_a_bone_whose_ends_come_out_back_to_front_is_refused(self) -> None:
        # Two wide cones joined at their points. The side of the cone in front faces the tip and is larger than
        # its flat base, and the side of the cone behind faces the hip, so each end is found on the wrong half.
        sides, radius, deep = 16, 1.0, 0.3
        triangles = []
        for sign in (1.0, -1.0):
            ring = [np.array([sign * deep, radius * cos(turn), radius * sin(turn)]) for turn in np.linspace(0.0, 2 * pi, sides, endpoint=False)]
            base, point, inside = np.array([sign * deep, 0.0, 0.0]), np.zeros(3), np.array([sign * 0.6 * deep, 0.0, 0.0])
            for k in range(sides):
                for one in ((base, ring[k], ring[(k + 1) % sides]), (point, ring[k], ring[(k + 1) % sides])):
                    out = np.cross(one[1] - one[0], one[2] - one[0])
                    triangles.append(one if float(out @ (np.mean(one, axis=0) - inside)) > 0 else one[::-1])
        spool = part(np.array(triangles))
        behind = part(made_up.bar(np.array([-1.0, 0.0, 0.0]), np.array([-2.0, 0.0, 0.0]), 0.5))
        way = np.array([-1.0, 0.0, 0.0])
        self.assertGreater(float(tail.facing(spool, way).centre[0]), 0.1)
        self.assertLess(float(tail.facing(spool, -way).centre[0]), -0.1)
        with self.assertRaisesRegex(ValueError, "vertebra 1: the end facing the hip is not in front of the end facing the tip"):
            tail.ends([spool, behind])
        tail.ends([behind, part(made_up.bar(np.array([-2.1, 0.0, 0.0]), np.array([-3.0, 0.0, 0.0]), 0.5))])

    def test_a_tail_of_one_vertebra_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "two vertebrae or more"):
            tail.ends(sorted_tail().vertebrae[:1])

    def test_vertebrae_handed_over_tip_first_are_still_read_front_to_back_each(self) -> None:
        vertebrae = sorted_tail().vertebrae
        forward, reversed_ = tail.ends(vertebrae), tail.ends(vertebrae[::-1])
        # Handed over the other way round, each bone's front is what was its back.
        for (front, back), (other_front, other_back) in zip(forward, reversed_[::-1], strict=True):
            np.testing.assert_allclose(front.centre, other_back.centre, atol=1e-9)
            np.testing.assert_allclose(back.centre, other_front.centre, atol=1e-9)

    def test_the_least_distance_between_two_ends_is_between_their_nearest_corners(self) -> None:
        one = part(made_up.bar(np.zeros(3), np.array([-0.5, 0.0, 0.0]), 0.1))
        other = part(made_up.bar(np.array([-0.56, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]), 0.1, hollow=0.02))
        back, front = tail.facing(one, np.array([-1.0, 0.0, 0.0])), tail.facing(other, np.array([1.0, 0.0, 0.0]))
        # The rims are 0.06 apart. The middles are farther, by the third of the hollow's depth the middle lies in.
        self.assertAlmostEqual(tail.nearest(one, back, other, front), 0.06, places=4)
        self.assertAlmostEqual(float(np.linalg.norm(front.centre - back.centre)), 0.06 + 0.02 / 3, places=4)


class JointTest(unittest.TestCase):
    def test_a_joint_is_midway_between_the_middles_of_the_two_ends(self) -> None:
        before = chain.Face(np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]))
        behind = chain.Face(np.array([-0.1, 0.02, 0.01]), chain.unit(np.array([1.0, 0.1, 0.0])))
        found = chain.joint(before, behind, np.array([2.0, 0.0, 0.0]), UP)
        np.testing.assert_allclose(found.centre, [-0.05, 0.01, 0.005])
        np.testing.assert_allclose(found.axes, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(found.gap, sqrt(0.1**2 + 0.02**2 + 0.01**2))
        self.assertAlmostEqual(found.wedge, degrees(atan(0.1)))
        self.assertAlmostEqual(found.aside, hypot(0.02, 0.01))

    def test_two_parallel_ends_in_line_have_no_wedge_and_lie_nothing_aside(self) -> None:
        fore = chain.unit(np.array([1.0, 0.3, -0.2]))
        before, behind = chain.Face(np.array([1.0, 1.0, 1.0]), -fore), chain.Face(np.array([1.0, 1.0, 1.0]) - 0.07 * fore, fore)
        found = chain.joint(before, behind, fore, UP)
        self.assertAlmostEqual(found.wedge, 0.0, places=5)
        self.assertAlmostEqual(found.aside, 0.0, places=12)
        self.assertAlmostEqual(found.gap, 0.07)

    def test_a_joints_axes_are_along_the_tail_then_up_then_across_square_and_right_handed(self) -> None:
        for fore in ([1.0, 0.2, 0.0], [1.0, -0.3, 0.4], [0.9, 0.0, -0.5]):
            way = chain.unit(np.array(fore))
            axes = chain.joint(chain.Face(np.zeros(3), -way), chain.Face(-0.1 * way, way), 3.0 * way, UP).axes
            np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(axes)), 1.0)
            np.testing.assert_allclose(axes[:, 0], way)
            # Up stays in the upright plane through the tail, and across stays level.
            self.assertGreater(float(axes[1, 1]), 0.0)
            self.assertAlmostEqual(float(axes[1, 2]), 0.0)
            self.assertGreater(float(axes[2, 2]), 0.0)

    def test_a_tail_that_runs_straight_up_has_no_up_of_its_own_and_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "no length"):
            chain.joint(chain.Face(np.zeros(3), -UP), chain.Face(-0.1 * UP, UP), UP, UP)

    def test_the_first_joint_runs_as_the_first_centrum_and_each_other_as_the_two_either_side_taken_together(self) -> None:
        hip, found = made_ends()
        turning = chain.joints(hip, found, UP)
        lines = [chain.unit(front.centre - back.centre) for front, back in found]
        self.assertEqual(len(turning), len(found))
        np.testing.assert_allclose(turning[0].axes[:, 0], lines[0])
        np.testing.assert_allclose(turning[0].centre, (hip.centre + found[0][0].centre) / 2)
        for k in range(1, len(found)):
            np.testing.assert_allclose(turning[k].axes[:, 0], chain.unit(lines[k - 1] + lines[k]))
            np.testing.assert_allclose(turning[k].centre, (found[k - 1][1].centre + found[k][0].centre) / 2)
            # The made-up joints were left 0.04 wide.
            self.assertAlmostEqual(turning[k].gap, 0.04)

    def test_a_straight_row_of_bones_is_not_bent(self) -> None:
        hip, found = straight()
        for down, right in chain.bends(found, chain.joints(hip, found, UP)):
            self.assertAlmostEqual(down, 0.0)
            self.assertAlmostEqual(right, 0.0)

    def test_a_bend_is_read_as_degrees_down_and_degrees_to_the_right(self) -> None:
        for down, right in ((7.0, 0.0), (-4.0, 0.0), (0.0, 9.0), (0.0, -5.0)):
            first = np.array([-1.0, 0.0, 0.0])
            # From behind a bone running back along X: down is -Y, and the animal's right is +Z.
            second = np.array([-cos(radians(down)) * cos(radians(right)), -sin(radians(down)), sin(radians(right))])
            found, at = [], np.zeros(3)
            for way in (first, second):
                found.append((chain.Face(at, -way), chain.Face(at + 0.3 * way, way)))
                at = at + 0.35 * way
            ((got_down, got_right),) = chain.bends(found, chain.joints(chain.Face(np.array([0.05, 0.0, 0.0]), first), found, UP))
            self.assertAlmostEqual(got_down, down, places=6)
            self.assertAlmostEqual(got_right, right, places=6)

    def test_bends_want_a_joint_in_front_of_every_bone(self) -> None:
        hip, found = straight()
        with self.assertRaisesRegex(ValueError, "a joint in front of every bone"):
            chain.bends(found, chain.joints(hip, found, UP)[:-1])

    def test_a_direction_of_no_length_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "no length"):
            chain.unit(np.zeros(3))


class ModelTest(unittest.TestCase):
    def test_at_rest_every_segment_stands_at_its_joint_with_the_frames_axes(self) -> None:
        model, turning, names = modelled(*made_ends())
        self.assertEqual((len(model.segments), len(model.joints), len(model.coordinates)), (8, 7, 21))
        placed = simm.placed(model, None, "hip")
        np.testing.assert_allclose(placed["hip"], np.eye(4), atol=1e-15)
        for name, one in zip(names, turning, strict=True):
            np.testing.assert_allclose(placed[name][:3, :3], np.eye(3), atol=1e-12)
            np.testing.assert_allclose(placed[name][:3, 3], one.centre, atol=1e-12)
        np.testing.assert_allclose(chain.origins(np.array([one.centre for one in turning]))[1:], [one.centre for one in turning])

    def test_each_turn_of_a_joint_carries_the_tip_the_way_it_is_named(self) -> None:
        model, _, names = modelled(*straight())
        rest = simm.placed(model, None, "hip")
        tip = np.array([-0.3, 0.0, 0.0, 1.0])
        top = np.array([0.0, 1.0, 0.0])
        for joint in (1, 2, 3):
            side = simm.placed(model, {f"joint_{joint}_side": 10.0}, "hip")[names[-1]] @ tip - rest[names[-1]] @ tip
            down = simm.placed(model, {f"joint_{joint}_down": 10.0}, "hip")[names[-1]] @ tip - rest[names[-1]] @ tip
            twist = simm.placed(model, {f"joint_{joint}_twist": 10.0}, "hip")[names[-1]]
            # To the side is to the animal's right, +Z. Down is -Y. Neither lifts or swings the tip the other way.
            self.assertGreater(float(side[2]), 0.05)
            self.assertAlmostEqual(float(side[1]), 0.0)
            self.assertLess(float(down[1]), -0.05)
            self.assertAlmostEqual(float(down[2]), 0.0)
            # A twist leaves a straight tail's tip where it is and rolls the top of its bones to the right.
            np.testing.assert_allclose(twist @ tip, rest[names[-1]] @ tip, atol=1e-12)
            self.assertAlmostEqual(float((twist[:3, :3] @ top)[2]), sin(radians(10.0)))
        self.assertEqual([turn for turn, _, _ in chain.TURNS], ["side", "down", "twist"])

    def test_a_joint_turns_its_bone_about_the_joints_centre_and_leaves_the_bones_in_front(self) -> None:
        model, turning, names = modelled(*made_ends())
        rest = simm.placed(model, None, "hip")
        turned = simm.placed(model, {"joint_4_side": 8.0, "joint_4_down": -6.0, "joint_4_twist": 5.0}, "hip")
        for name in ("hip", *names[:3]):
            np.testing.assert_allclose(turned[name], rest[name], atol=1e-15)
        centre = np.array([*turning[3].centre, 1.0])
        for name in names[3:]:
            # The joint's centre, carried with any bone behind the joint, stays where it is.
            np.testing.assert_allclose(turned[name] @ np.linalg.inv(rest[name]) @ centre, centre, atol=1e-12)
        self.assertGreater(float(np.abs(turned[names[3]] - rest[names[3]]).max()), 0.05)

    def test_the_turns_are_made_about_the_joints_own_tilted_axes(self) -> None:
        model, turning, names = modelled(*made_ends())
        axes = turning[5].axes
        for turn, column, _ in chain.TURNS:
            got = simm.placed(model, {f"joint_6_{turn}": 9.0}, "hip")[names[5]][:3, :3]
            # A turn about an axis leaves that axis where it is and no other.
            np.testing.assert_allclose(got @ axes[:, column], axes[:, column], atol=1e-12)
            self.assertGreater(float(np.abs(got - np.eye(3)).max()), 0.1)
        self.assertGreater(float(np.abs(axes - np.eye(3)).max()), 0.1)

    def test_every_number_is_allowed_the_same_either_way_and_no_farther(self) -> None:
        model, _, _ = modelled(*straight(), allow=6.0)
        for told in model.coordinates.values():
            self.assertEqual((told.low, told.high, told.default), (-6.0, 6.0, 0.0))
        simm.placed(model, {"joint_2_side": 6.0}, "hip")
        with self.assertRaises(ValueError):
            simm.placed(model, {"joint_2_side": 6.5}, "hip")

    def test_what_is_drawn_with_each_bone_is_kept(self) -> None:
        hip, found = straight(count=3)
        turning = chain.joints(hip, found, UP)
        names = ["a", "b", "c"]
        model = chain.model("made up", "root", names, np.array([one.centre for one in turning]), np.array([one.axes for one in turning]), [["root"], ["a"], ["b", "under b"], ["c"]], 5.0)
        self.assertEqual({name: one.bones for name, one in model.segments.items()}, {"root": ("root",), "a": ("a",), "b": ("b", "under b"), "c": ("c",)})
        self.assertEqual([(one.parent, one.child) for one in model.joints], [("root", "a"), ("a", "b"), ("b", "c")])

    def test_a_chain_that_does_not_hang_together_is_refused(self) -> None:
        hip, found = straight(count=3)
        turning = chain.joints(hip, found, UP)
        centres, axes = np.array([one.centre for one in turning]), np.array([one.axes for one in turning])
        names, holds = ["a", "b", "c"], [["root"], ["a"], ["b"], ["c"]]
        with self.assertRaisesRegex(ValueError, "a centre and three axes for every bone"):
            chain.model("made up", "root", names, centres[:2], axes, holds, 5.0)
        with self.assertRaisesRegex(ValueError, "a centre and three axes for every bone"):
            chain.model("made up", "root", names, centres, axes, holds[:-1], 5.0)
        with self.assertRaisesRegex(ValueError, "above nought"):
            chain.model("made up", "root", names, centres, axes, holds, 0.0)
        skew = axes.copy()
        skew[1][:, 1] = chain.unit(np.array([0.3, 1.0, 0.0]))
        with self.assertRaisesRegex(ValueError, "in front of b are not three directions square"):
            chain.model("made up", "root", names, centres, skew, holds, 5.0)
        mirrored = axes.copy()
        mirrored[2][:, 2] *= -1
        with self.assertRaisesRegex(ValueError, "in front of c are not three directions square"):
            chain.model("made up", "root", names, centres, mirrored, holds, 5.0)

    def test_the_armature_planned_from_the_chain_stands_where_the_reader_puts_it(self) -> None:
        model, turning, names = modelled(*made_ends())
        bones = rig.plan(model, "hip", "hip", np.array([-0.25, 0.0, 0.0]))
        self.assertEqual([bone.name for bone in bones], ["hip", *names])
        for bone, one in zip(bones[1:], turning, strict=True):
            np.testing.assert_allclose(bone.head, one.centre, atol=1e-12)
            # A bone runs back along its joint's axis along the tail, and turns about the joint's three.
            np.testing.assert_allclose(bone.within[:, 1], -one.axes[:, 0], atol=1e-12)
            self.assertEqual(sum(turn.coordinate is not None for turn in bone.turns), 3)
        # The last bone has no joint to run to. It runs the way and the length it is told, and forward by default.
        self.assertAlmostEqual(bones[-1].length, 0.25)
        np.testing.assert_allclose(rig.plan(model, "hip", "hip")[-1].within[:, 1], turning[-1].axes[:, 0], atol=1e-12)
        self.assertEqual(rig.plan(model, "hip", "hip")[-1].length, rig.LEAF)
        random = np.random.default_rng(41)
        for _ in range(40):
            values = {name: float(random.uniform(-10.0, 10.0)) for name in model.coordinates}
            planned, read = rig.segments(bones, values), simm.placed(model, values, "hip")
            for name in model.segments:
                np.testing.assert_allclose(planned[name], read[name], atol=1e-12)


    def test_a_chain_that_runs_steeply_aside_is_planned_with_its_bones_square(self) -> None:
        # A bone that runs 37 degrees off forward towards the animal's side leans more than half towards Z, and
        # forward is still the frame's axis its own length lies nearest to: its length must not also be its up.
        fore = np.array([0.8, 0.0, 0.6])
        axes = np.stack([fore, UP, np.cross(fore, UP)], axis=1)
        names = ["a", "b", "c"]
        model = chain.model("made up", "root", names, np.array([-0.5 * k * fore for k in (1, 2, 3)]), np.array([axes] * 3), [["root"], ["a"], ["b"], ["c"]], 10.0)
        bones = rig.plan(model, "root", "root", np.array([-0.3, 0.0, 0.0]))
        for bone in bones[1:]:
            np.testing.assert_allclose(bone.axes.T @ bone.axes, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(bone.axes)), 1.0)
            np.testing.assert_allclose(bone.axes[:, 1], -fore, atol=1e-12)
        self.assertAlmostEqual(bones[-1].length, 0.3)
        random = np.random.default_rng(7)
        for _ in range(20):
            values = {name: float(random.uniform(-10.0, 10.0)) for name in model.coordinates}
            planned, read = rig.segments(bones, values), simm.placed(model, values, "root")
            for name in model.segments:
                np.testing.assert_allclose(planned[name], read[name], atol=1e-12)


class HandedTest(unittest.TestCase):
    """The bones and joints as the study hands them to the armature's tool."""

    def setUp(self) -> None:
        self.table, shapes = bones_tail.study(sorted_tail())
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "tail.npz"
        np.savez_compressed(self.path, **shapes)
        self.joints = np.array([row[:3] for row in self.table["joints"]])

    def test_what_is_handed_over_is_read_back_and_at_rest_no_bone_has_moved(self) -> None:
        centres, axes, holds, shapes = chain.handed(self.path, self.joints, 10.0, 1e-3)
        self.assertEqual(centres.shape, (7, 3))
        self.assertEqual(holds[3], ["vertebra_3", "chevron_2"])
        self.assertEqual(sorted(shapes), sorted(name for held in holds for name in held))
        model, meshes = chain.jointed("made up", centres, axes, holds, 10.0, shapes)
        self.assertEqual(sorted(meshes), sorted(shapes))
        self.assertEqual(model.segments["vertebra_3"].bones, ("vertebra_3", "chevron_2"))
        # A mesh is kept in its segment's frame, which starts at the joint in front of it, and the hip's at the origin.
        np.testing.assert_allclose(meshes["chevron_2"].points, shapes["chevron_2"][0] - centres[2], atol=1e-15)
        np.testing.assert_allclose(meshes["hip"].points, shapes["hip"][0], atol=1e-15)
        self.assertEqual(len(meshes["vertebra_1"].faces), len(shapes["vertebra_1"][1]))
        self.assertLess(chain.astray(model, meshes, shapes, "hip"), 1e-12)

    def test_a_bone_left_where_the_scan_has_it_is_seen_to_stand_astray(self) -> None:
        centres, axes, holds, shapes = chain.handed(self.path, self.joints, 10.0, 1e-3)
        model, meshes = chain.jointed("made up", centres, axes, holds, 10.0, shapes)
        left = {**meshes, "vertebra_5": simm.Mesh(shapes["vertebra_5"][0], meshes["vertebra_5"].faces)}
        # It is then carried back by the whole of the way to its joint.
        self.assertAlmostEqual(chain.astray(model, left, shapes, "hip"), float(np.abs(centres[4]).max()))

    def test_joints_that_are_not_the_tables_are_refused(self) -> None:
        nudged = self.joints.copy()
        nudged[4, 1] += 5e-4
        chain.handed(self.path, nudged, 10.0, 1e-3)
        nudged[4, 1] += 1e-3
        with self.assertRaisesRegex(ValueError, "the joints in tail.npz are not the ones the table holds"):
            chain.handed(self.path, nudged, 10.0, 1e-3)
        with self.assertRaisesRegex(ValueError, "not the ones the table holds"):
            chain.handed(self.path, self.joints[:-1], 10.0, 1e-3)
        with self.assertRaisesRegex(ValueError, "not the ones the table holds"):
            chain.handed(self.path, self.joints, 12.0, 1e-3)


class StudyTest(unittest.TestCase):
    def test_a_made_up_scan_gives_back_its_joints_and_hangs_each_chevron_behind_its_joint(self) -> None:
        table, shapes = bones_tail.study(sorted_tail())
        _, made = made_up.scanned_tail()
        series = table["series"]
        self.assertEqual((series["vertebrae"], series["joints"], series["chevrons"]), (7, 7, 6))
        self.assertEqual(table["chevrons"]["hang_under"], [2, 3, 4, 5, 6, 7])
        holds = json.loads(str(shapes["holds"]))
        self.assertEqual(holds[0], ["hip"])
        self.assertEqual(holds[1], ["vertebra_1"])
        for k in range(2, 8):
            self.assertEqual(holds[k], [f"vertebra_{k}", f"chevron_{k - 1}"])
        for k in range(1, 7):
            (_, back, _, _), (front, after, _, hollow) = made[k - 1], made[k]
            sunk = front + chain.unit(after - front) * hollow / 3
            np.testing.assert_allclose(table["joints"][k][:3], (back + sunk) / 2, atol=WELDED)
            self.assertAlmostEqual(table["joints"][k][3], float(np.linalg.norm(sunk - back)), places=3)
            # The rims of the made-up ends are 0.04 apart at their middles and nearer where the tail bends.
            self.assertLess(table["joints"][k][4], 0.0401)
            self.assertGreater(table["joints"][k][4], 0.02)
        self.assertEqual(table["joints"][0][7:], [None, None])
        self.assertEqual((table["model"]["segments"], table["model"]["joints"], table["model"]["coordinates"]), (8, 7, 21))
        np.testing.assert_allclose(shapes["centres"], [row[:3] for row in table["joints"]])
        for name in ("hip", *(f"vertebra_{k}" for k in range(1, 8)), *(f"chevron_{k}" for k in range(1, 7))):
            self.assertEqual(shapes[f"{name}.faces"].shape[1], 3)
            self.assertLess(int(shapes[f"{name}.faces"].max()), len(shapes[f"{name}.points"]))

    def test_the_made_up_tail_droops_and_swings_as_it_was_made(self) -> None:
        table, _ = bones_tail.study(sorted_tail())
        for row in table["joints"][1:]:
            # Each bone was made a little lower and a little more to the right than the one in front.
            self.assertGreater(row[7], 1.0)
            self.assertGreater(row[8], 1.0)
            self.assertLess(max(row[7], row[8]), 3.0)

    def test_an_end_counts_as_narrower_or_wider_only_past_a_fifth(self) -> None:
        def end(radius: float) -> tail.End:
            return tail.End(np.zeros(3), np.array([1.0, 0.0, 0.0]), radius, 1.0, 0.0, np.array([0]))

        used = [(end(1.0), end(2.0)), (end(1.0), end(1.0)), (end(4.0), end(1.0))]
        other = [(end(0.79), end(1.62)), (end(1.21), end(1.19)), (end(2.0), end(1.0))]
        self.assertEqual(
            bones_tail.widths(used, other),
            {"ends": 6, "narrower": 2, "wider": 1, "narrowest": [0.5, 3, "front"], "widest": [1.21, 2, "front"]},
        )
        self.assertEqual(bones_tail.widths(used, used)["narrower"] + bones_tail.widths(used, used)["wider"], 0)
        with self.assertRaises(ValueError):
            bones_tail.widths(used, other[:2])

    def test_the_made_up_ends_are_as_wide_with_every_setting_tried(self) -> None:
        table, _ = bones_tail.study(sorted_tail())
        self.assertEqual(sorted(table["widths"]), ["30", "40", "50", "60"])
        self.assertEqual(table["rule"]["tried_outside_deg"], [30.0, 60.0])
        for one in table["widths"].values():
            self.assertEqual((one["ends"], one["narrower"], one["wider"]), (14, 0, 0))
            self.assertAlmostEqual(one["narrowest"][0], 1.0)
            self.assertAlmostEqual(one["widest"][0], 1.0)

    def test_the_made_up_answer_does_not_move_with_the_setting(self) -> None:
        table, _ = bones_tail.study(sorted_tail())
        self.assertEqual(sorted(table["steady"]), ["40", "50"])
        for one in table["steady"].values():
            self.assertLess(one["farthest_m"], 1e-9)
            self.assertLess(one["axis_turns_most_deg"][0], 1e-5)
            self.assertLess(one["bend_changes_most_deg"][0], 1e-5)

    def test_the_lengths_the_table_sums_are_its_rows(self) -> None:
        table, _ = bones_tail.study(sorted_tail())
        series, joints, vertebrae = table["series"], np.array([row[:7] for row in table["joints"]], dtype=float), np.array(table["vertebrae"])
        spans = np.linalg.norm(np.diff(joints[:, :3], axis=0), axis=1)
        self.assertAlmostEqual(series["along_the_joints"], float(spans.sum()))
        self.assertAlmostEqual(series["centra"], float(vertebrae[:, 8].sum()))
        self.assertAlmostEqual(series["gaps_between_vertebrae"], float(joints[1:, 3].sum()))
        self.assertAlmostEqual(series["gap_to_hip"], float(joints[0, 3]))
        self.assertAlmostEqual(series["gap_share"], series["gaps_between_vertebrae"] / (series["centra"] + series["gaps_between_vertebrae"]))
        self.assertEqual(series["widest_gap"], [float(joints[1:, 3].max()), int(np.argmax(joints[1:, 3])) + 2])
        self.assertEqual(series["closest_ends"], [float(joints[:, 4].min()), int(np.argmin(joints[:, 4])) + 1])
        self.assertEqual(series["most_wedged"], [float(joints[:, 5].max()), int(np.argmax(joints[:, 5])) + 1])
        np.testing.assert_allclose(vertebrae[:, 8], np.linalg.norm(vertebrae[:, 4:7] - vertebrae[:, 0:3], axis=1))

    def test_two_chevrons_under_one_joint_are_refused(self) -> None:
        found = sorted_tail()
        centres = np.array([row[:3] for row in bones_tail.study(found)[0]["joints"]])
        under, far = bones_tail.hung(found.chevrons, centres, found.up)
        self.assertEqual(under, [2, 3, 4, 5, 6, 7])
        self.assertLess(max(far), 0.2)
        with self.assertRaisesRegex(ValueError, "do not hang one to a joint, in order"):
            bones_tail.hung((*found.chevrons[:2], found.chevrons[1]), centres, found.up)
        with self.assertRaisesRegex(ValueError, "do not hang one to a joint, in order"):
            bones_tail.hung(found.chevrons[::-1], centres, found.up)

    def test_the_made_up_tail_is_as_many_closed_surfaces_as_it_has_pieces(self) -> None:
        pieces, made = made_up.tail_pieces()
        self.assertEqual(sorted(pieces), sorted(["hip", *(f"vertebra_{k}" for k in range(1, 8)), *(f"chevron_{k}" for k in range(1, 7))]))
        self.assertEqual(len(made), 7)
        found = scan.split(made_up.scanned_tail()[0])
        self.assertEqual(len(found), len(pieces))
        self.assertTrue(all(scan.closed(one) for one in found))
        self.assertEqual(sum(len(one.faces) for one in found), sum(len(one) for one in pieces.values()))


if __name__ == "__main__":
    unittest.main()
