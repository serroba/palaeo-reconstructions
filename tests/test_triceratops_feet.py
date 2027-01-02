"""The new upper arms and feet of a made-up Triceratops of boxes, with no scan, no rig and no published table."""

from __future__ import annotations

import io
import json
import math
import sys
import unittest
from contextlib import redirect_stdout
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_triceratops as made
import test_triceratops_legs as before
import triceratops as first
import triceratops_feet as tool
import triceratops_flesh as flesh
import triceratops_legs as legs
from bones import outlined, soft, tailor
from scipy.spatial import cKDTree


def bone(size: float = 1.0) -> tuple[Any, Any, Any]:
    """An upper arm 70 long, 16 wide and 10 thick where it is thinnest, with a crest 30 wide above the middle and a lower end as thick as it is wide: the corners of its outline as it hangs, and its surface where the scan's lies, with a box beside it."""
    up = np.linspace(0.0, 70.0, 141)
    wide = np.interp(up, [0.0, 12.0, 24.0, 28.0, 40.0, 50.0, 70.0], [26.0, 20.0, 16.0, 18.0, 30.0, 27.0, 24.0])
    thick = np.interp(up, [0.0, 14.0, 24.0, 36.0, 70.0], [28.0, 28.0, 10.0, 12.0, 18.0])
    round_ = np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False)
    rings = np.array([np.column_stack([0.5 * a * np.cos(round_), np.full(60, y), 0.5 * b * np.sin(round_)]) for y, a, b in zip(up, wide, thick, strict=True)])
    rings[:, :, 0] += 0.25 * np.maximum(wide - 20.0, 0.0)[:, None] * (rings[:, :, 0] > 0.0)
    points = np.concatenate([rings.reshape(-1, 3), [[0.0, 0.0, 0.0], [0.0, 70.0, 0.0]]])
    a = (np.arange(140)[:, None] * 60 + np.arange(60)).ravel()
    b = (np.arange(140)[:, None] * 60 + (np.arange(60) + 1) % 60).ravel()
    last, n = 140 * 60, np.arange(60)
    faces = np.concatenate([np.column_stack([a, a + 60, b]), np.column_stack([b, a + 60, b + 60]), np.column_stack([n, (n + 1) % 60, np.full(60, len(points) - 2)]), np.column_stack([last + n, np.full(60, len(points) - 1), last + (n + 1) % 60])])
    own = points - first.corners(points).mean(axis=0)
    turn = tailor.matrix(tool.TURN, tool.SLIDE)[:3, :3]
    other, sides = outlined.grown(made.box((60.0, -20.0, -20.0), (80.0, 20.0, 20.0)), 0.0)
    both = np.concatenate([own, other])
    return first.corners(points) + [140.0, -200.0, 30.0], size * both @ turn.T + tool.SLIDE, np.concatenate([faces, sides + len(own)])


class Arm(unittest.TestCase):
    """How thin the bone is, and how full the arm round it."""

    room: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.room = first.roomed(tool.ARM, made.fossil().parts["UpperArm"])

    def test_the_thinnest_place_is_found_on_the_scan(self) -> None:
        for size in (1.0, 0.85):
            one = tool.thinnest(*bone(size), size)
            self.assertLess(abs(one["crest"] - 16.0), 0.4)
            self.assertLess(abs(one["least"] - 10.0), 0.4)
            self.assertLess(one["off"], 0.3)
            self.assertLessEqual(one["off"], one["ninth"])
            self.assertLess(one["ninth"], 1.0)

    def test_an_outline_is_laid_at_its_size(self) -> None:
        own = made.walls((-5.0, -30.0, -8.0), (5.0, 30.0, 8.0), 0.0, 2.0) + [0.0, 0.0, 1.0]
        # The turn it starts from is rounded, so the nearest true one is taken.
        u, _, v = np.linalg.svd(tool.TURN)
        turn = u @ v
        have, slide = tool.laid(own, cKDTree(0.8 * own @ turn.T + tool.SLIDE), 0.8)
        np.testing.assert_allclose(have, turn, atol=1e-6)
        np.testing.assert_allclose(slide, tool.SLIDE, atol=1e-6)

    def test_a_knob_that_only_the_outline_has_does_not_shift_it(self) -> None:
        own, points, faces = bone()
        knob = own[own[:, 0] > np.quantile(own[:, 0], 0.93)]
        one = tool.thinnest(np.concatenate([own, knob + [14.0, 0.0, 0.0]]), points, faces, 1.0)
        self.assertLess(one["off"], 0.3)
        self.assertLess(abs(one["crest"] - 16.0), 0.5)

    def test_what_lies_beside_the_bone_is_left_out(self) -> None:
        own, points, faces = bone()
        # A second bone across the middle of this one, and outside its outline, like the shin that lies there. They touch.
        more, sides = outlined.grown(made.box((-9.0, -8.0, -60.0), (9.0, -4.0, -25.0)), 0.0)
        turn = tailor.matrix(tool.TURN, tool.SLIDE)[:3, :3]
        crossed = np.concatenate([points, more @ turn.T + tool.SLIDE]), np.concatenate([faces, sides + len(points), [[0, len(points), len(points) + 1]]])
        self.assertLess(abs(tool.thinnest(own, *crossed, 1.0)["least"] - 10.0), 0.4)

    def test_widths_are_told_by_height_and_way(self) -> None:
        points = made.walls((-4.0, 0.0, -1.0), (4.0, 10.0, 1.0), 0.0, 0.1)
        wide = tool.across(points, points[:, 1] / 10.0, np.array([0.3, 0.7]), np.radians([0.0, 90.0]))
        np.testing.assert_allclose(wide, [[8.0, 8.0], [2.0, 2.0]], atol=1e-6)

    def test_how_far_round_an_arm_is(self) -> None:
        # The made-up arm is a box 32 by 37, 138 round, and its flesh is told along rays that pass its corners by.
        bare = tool.girth(self.room, before.even(0.0))
        self.assertLess(bare, 138.0)
        self.assertGreater(bare, 130.0)
        self.assertLess(abs(tool.girth(self.room, before.even(5.0 / self.room.wide)) - bare - 2.0 * math.pi * 5.0), 2.5)

    def test_the_middle_of_its_length_is_measured(self) -> None:
        over = np.repeat(flesh.places()[:, None], flesh.ROUND, axis=1)
        one = flesh.Flesh(over, before.even(0.0).known)
        low, middle, high = (tool.girth(self.room, one, up) for up in (0.1, 0.5, 0.9))
        self.assertGreater(low, middle)
        self.assertGreater(middle, high)
        self.assertEqual(tool.girth(self.room, one), middle)

    def test_it_is_as_far_round_as_the_fossils(self) -> None:
        one = before.even(0.3)
        for thin in (18.0, 22.0):
            times = tool.filling(self.room, one, thin)
            self.assertLess(abs(tool.girth(self.room, flesh.filled(self.room, one, times, first.HIDE)[0]) - 2.0 * 4.5 * thin), 0.05)
        # A bone too thin for its outline still has its hide.
        self.assertAlmostEqual(tool.filling(self.room, one, 5.0), legs.bare(self.room) + 0.01, places=9)

    def test_the_upper_arm_is_taken_whole_too(self) -> None:
        rig, wanted = before.rig(), {"knee": 120.0, "elbow": 80.0}
        parts, wide = legs.opened(rig, wanted, tool.PARTS)
        plain, same = legs.opened(rig, wanted)
        self.assertEqual(sorted(parts), ["forearm", "shank", "upper arm"])
        self.assertEqual(wide, same)
        for part, (bones, skin) in plain.items():
            np.testing.assert_array_equal(parts[part][0], bones)
            np.testing.assert_array_equal(parts[part][1], skin)
        bones, skin = parts[tool.ARM]
        np.testing.assert_allclose(np.ptp(bones, axis=0), [6.0, 30.0, 4.0], atol=1e-6)
        np.testing.assert_allclose(np.ptp(skin, axis=0), [10.0, 34.0, 8.0], atol=1e-3)
        self.assertLess(np.abs(bones.mean(axis=0) - skin.mean(axis=0)).max(), 1.0)

    def test_the_hollow_behind_it_is_filled_to_the_elbow_and_the_shoulder_blade(self) -> None:
        arm, fore = made.box((0.0, 0.0, 0.0), (10.0, 40.0, 10.0)), np.array([[-9.0, 10.0, 3.0], [-8.0, 9.0, 5.0], [9.0, 10.0, 3.0], [-9.0, -40.0, 3.0], [9.0, -40.0, 3.0], [8.0, -40.0, 3.0], [-9.0, -12.0, 3.0], [9.0, -12.0, 3.0]])
        out = tool.behind({"UpperArm": arm, "Forearm": fore}, np.array([5.0, 38.0, 4.0]))
        np.testing.assert_allclose(out, [*arm, fore[0], fore[1], [-7.0, 68.0, 4.0]])


class Feet(unittest.TestCase):
    """How the toes and fingers stand, and the hooves and pads under them."""

    there: first.Fossil
    pose: first.Stood
    digits: dict[str, Any]
    slopes: dict[str, float]
    made: dict[str, Any]
    bones: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.there = made.fossil()
        cls.pose = first.stood(cls.there)
        cls.bones = {name: tailor.moved(cls.there.parts[name], cls.pose.places[part]) for name, part in (("Wrist", "hand"), ("MT", "foot"), ("UpperArm", "upper arm"), ("Forearm", "forearm"))}
        cls.digits, cls.slopes = tool.stepped(cls.there, cls.pose)
        same, cls.made = tool.shod(cls.there, cls.pose, cls.bones)
        assert list(same) == list(cls.digits)

    def ways(self) -> dict[str, float]:
        return {**{f"finger{n}": way for n, way in enumerate(tool.FINGERS, 1)}, **{f"toe{n}": way for n, way in enumerate(tool.TOES, 1)}}

    def test_a_digit_keeps_its_shape_and_its_knuckle(self) -> None:
        for name, one in self.digits.items():
            part, own = ("hand", self.there.fingers) if name.startswith("finger") else ("foot", self.there.toes)
            digit = own[int(name[-1]) - 1]
            with self.subTest(name):
                np.testing.assert_allclose(np.linalg.norm(one[:, None] - one, axis=2), np.linalg.norm(digit[:, None] - digit, axis=2), atol=1e-6)
                turn = np.linalg.lstsq(digit - digit.mean(axis=0), one - one.mean(axis=0), rcond=None)[0]
                self.assertAlmostEqual(float(np.linalg.det(turn)), 1.0, places=6)
                np.testing.assert_allclose((first.knuckle(digit) - digit.mean(axis=0)) @ turn + one.mean(axis=0), tailor.moved(first.knuckle(digit)[None], self.pose.places[part])[0], atol=1e-6)

    def test_each_points_its_own_way_down_to_the_ground(self) -> None:
        high = self.pose.ground + tool.HORN
        for name, way in self.ways().items():
            own = self.there.fingers if name.startswith("finger") else self.there.toes
            digit, one = own[int(name[-1]) - 1], self.digits[name]
            with self.subTest(name):
                # A box's corners are in the same order before and after, so its lower end is known.
                lower = digit[:, 1] < digit[:, 1].mean()
                run = one[lower].mean(axis=0) - one[~lower].mean(axis=0)
                run /= np.linalg.norm(run)
                np.testing.assert_allclose(run, tool.running(way, self.slopes[name]), atol=1e-6)
                # Its broad side is level, to the degree by which the ways round it are tried.
                broad = one[lower] @ [-math.sin(math.radians(way)), 0.0, math.cos(math.radians(way))]
                self.assertAlmostEqual(float(np.ptp(broad)), float(max(np.ptp(digit[:, 0]), np.ptp(digit[:, 2]))), delta=0.08)
                low = float(one[:, 1].min())
                if name in ("finger4", "finger5"):
                    self.assertEqual(self.slopes[name], tool.FREE)
                elif self.slopes[name] < tool.SLOPES[1] - 0.01:
                    self.assertGreater(self.slopes[name], tool.SLOPES[0])
                    self.assertAlmostEqual(low, high, places=5)
                else:
                    self.assertGreater(low, high)

    def test_a_digits_front_stays_in_front(self) -> None:
        digit = np.concatenate([made.box((-2.0, -20.0, -3.0), (2.0, 0.0, 3.0)), [[3.0, -10.0, 0.0]]])
        out, slope = tool.sloped(digit, np.array([1.0, 0.0, 0.0]), 0.0, np.zeros(3), 0.0, 30.0)
        self.assertEqual(slope, 30.0)
        # The mark on its front looks up and ahead once it lies.
        np.testing.assert_allclose(out[-1], 10.0 * tool.running(0.0, 30.0) + 3.0 * np.array([0.5, math.sqrt(0.75), 0.0]), atol=1e-6)

    def test_every_finger_and_toe_lies_with_its_front_up(self) -> None:
        # A mark inside each, half way down and towards its front: a finger's front is away from the middle of the hand, and a toe's ahead.
        fronts = [*(first.outwards(self.there) * [1.0, 0.0, 1.0]), *([[1.0, 0.0, 0.0]] * 4)]
        digits = [np.concatenate([one, [one.mean(axis=0) + 2.0 * np.array(front) / np.linalg.norm(front)]]) for one, front in zip([*self.there.fingers, *self.there.toes], fronts, strict=True)]
        marked = first.Fossil(self.there.parts, digits[:5], digits[5:], self.there.head, self.there.joints, self.there.hulls)
        for name, one in tool.stepped(marked, self.pose)[0].items():
            self.assertGreater(one[-1, 1], one[:-1, 1].mean() + 0.2, name)

    def test_an_end_is_moved_on_until_it_stands(self) -> None:
        # A toe 20 long that runs down at 45 degrees, with corners at its two ends only.
        run, side = tool.running(0.0, 45.0), np.array([0.0, 0.0, 1.0])
        digit = made.box((0.0, -2.0, -3.0), (20.0, 2.0, 3.0)) @ np.vstack([run, np.cross(side, run), side]) + [0.0, 30.0, 0.0]
        still, out = (tool.ended(digit, 0.0, 45.0, ground) for ground in (20.0, -10.0))
        for one in (still, out):
            # It is as much of the toe as was asked, though the outline has no corner there, and as wide and as thick.
            np.testing.assert_allclose([np.ptp(one @ way) for way in (run, side, np.cross(side, run))], [20.0 * tool.HOOF, 6.0, 4.0], atol=1e-9)
        self.assertAlmostEqual(float((still @ run).max()), float((digit @ run).max()), places=9)
        self.assertAlmostEqual(float(out[:, 1].min()), -10.0, places=9)
        # It moved along the toe's own way.
        np.testing.assert_allclose(np.cross((out - still).mean(axis=0), run), 0.0, atol=1e-9)

    def test_a_print_is_under_what_made_it(self) -> None:
        some = np.array([[1.0, 5.0, 2.0], [3.0, 9.0, -2.0]])
        np.testing.assert_allclose(tool.printed(some, 30.0, 1.0), [*some, [1.0, 1.0, 2.0], [3.0, 1.0, -2.0]])
        np.testing.assert_allclose(tool.printed(some, 90.0, 1.0, 0.5)[2:], [[1.0, 1.0, 4.0], [3.0, 1.0, 2.0]], atol=1e-9)
        np.testing.assert_allclose(tool.printed(some, 0.0, 1.0, 0.5)[2:], [[3.0, 1.0, 2.0], [7.0, 1.0, -2.0]], atol=1e-9)

    def test_an_oval_fills_what_it_is_given(self) -> None:
        one = tool.oval(-30.0, 10.0, 4.0, 24.0, 7.0)
        np.testing.assert_allclose([one.min(axis=0), one.max(axis=0)], [[-30.0, 7.0, 4.0], [10.0, 7.0, 24.0]], atol=1e-9)
        less = tool.oval(-30.0, 10.0, 4.0, 24.0, 7.0, 0.5)
        np.testing.assert_allclose([less.min(axis=0), less.max(axis=0)], [[-20.0, 7.0, 9.0], [0.0, 7.0, 19.0]], atol=1e-9)

    def test_what_is_made(self) -> None:
        standing = [*(f"finger{n}" for n in range(1, 4)), *(f"toe{n}" for n in range(1, 5))]
        outlines = {name for name, (_, _, kind) in self.made.items() if kind == "outline"}
        self.assertEqual(outlines, {*standing, "finger4", "finger5"})
        self.assertEqual({name for name, (_, _, kind) in self.made.items() if kind == "guessed"}, {*(f"{name} {what}" for name in standing for what in ("under", "hoof")), "foot pad", "hand pad", "upper arm pad"})
        for name, (points, faces, _) in self.made.items():
            self.assertGreater(soft.held(points, faces)[0], 0.0, name)
            self.assertEqual(int(made.sides(faces)[1].max()), 1, name)
        self.assertEqual({first.counted(f"right.{name}") for name in self.made}, {"hand", "foot", "upper arm"})

    def test_every_hoof_and_pad_stands_on_the_ground(self) -> None:
        for name, (points, _, _) in self.made.items():
            with self.subTest(name):
                low = float(points[:, 1].min()) - self.pose.ground
                if name.endswith(("hoof", "under", "foot pad", "hand pad")):
                    self.assertLess(abs(low), 0.05)
                else:
                    self.assertGreater(low, 0.0)

    def test_a_hoof_is_the_end_of_its_toe(self) -> None:
        for name, way in self.ways().items():
            if f"{name} hoof" in self.made:
                ahead = tool.heading(way)
                hoof, under, digit = self.made[f"{name} hoof"][0] @ ahead, self.made[f"{name} under"][0] @ ahead, self.digits[name] @ ahead
                self.assertGreater(hoof.max(), digit.max())
                self.assertGreater(hoof.max(), under.max())
                self.assertLess(under.min(), hoof.min())
                # Its front leans out towards the ground.
                end = tool.ended(self.digits[name], way, self.slopes[name], self.pose.ground + tool.HORN)
                self.assertAlmostEqual(float(hoof.max()), float((end @ ahead + tool.WALL * (end[:, 1] - self.pose.ground - tool.HORN)).max()) + tool.HORN, delta=0.05)

    def test_the_pads_are_as_long_as_footprints_ask(self) -> None:
        hooves = np.concatenate([one for name, (one, _, _) in self.made.items() if name.startswith("toe") and name.endswith("hoof")])
        pad = self.made["foot pad"][0]
        low = pad[pad[:, 1] < self.pose.ground + 7.0]
        under = self.bones["MT"][self.bones["MT"][:, 1] < self.bones["MT"][:, 1].min() + first.PAD["foot"][0] * np.ptp(self.bones["MT"][:, 1])]
        wide = max(hooves[:, 2].max(), under[:, 2].max() + first.PALM) - min(hooves[:, 2].min(), under[:, 2].min() - first.PALM)
        self.assertLess(abs(float(np.ptp(low[:, 2])) / wide - 1.0), 0.02)
        front = hooves[:, 0].max()
        self.assertLess(abs((front - low[:, 0].min()) / (tool.RATIO * wide) - 1.0), 0.03)
        # The toes stand clear of it by what is left of the print.
        self.assertLess(abs((front - low[:, 0].max()) / (tool.RATIO * wide) - (1.0 - tool.GAP)), 0.03)
        # It is a cushion: drawn in where it stands, and again on top.
        rings = [float(np.ptp(pad[np.abs(pad[:, 1] - self.pose.ground - up) < 0.3][:, 2])) for up, _ in tool.CUSHION]
        self.assertGreater(rings[1], rings[0])
        self.assertGreater(rings[1], rings[2])
        # Where the long bones are broader than the hooves, the pad goes round them.
        broad = {**self.bones, "MT": self.bones["MT"] * [1.0, 1.0, 3.0] - [0.0, 0.0, 2.0 * self.bones["MT"][:, 2].mean()]}
        wider = tool.shod(self.there, self.pose, broad)[1]["foot pad"][0]
        wider = wider[wider[:, 1] < self.pose.ground + 7.0]
        self.assertAlmostEqual(float(np.ptp(wider[:, 2])), float(np.ptp(broad["MT"][:, 2])) + 2.0 * first.PALM, delta=0.3)
        # The hand's reaches from behind the wrist to the middle of its hooves.
        hand = self.made["hand pad"][0]
        self.assertLess(abs(hand[:, 0].min() - self.bones["Wrist"][:, 0].min() + first.PALM), 0.5)

    def test_how_the_digits_stand_is_told_beside_the_version_before(self) -> None:
        out = tool.stands(self.there, self.pose)
        old = first.bent(self.there, self.pose.places)
        for name, (slope, now, was) in out.items():
            self.assertEqual(slope, self.slopes[name])
            self.assertAlmostEqual(now, float(self.digits[name][:, 1].min()) - self.pose.ground, places=9)
            self.assertAlmostEqual(was, float(old[name][:, 1].min()) - self.pose.ground, places=9)


class Beside(unittest.TestCase):
    """The two versions side by side, and what is written."""

    def test_the_two_arms(self) -> None:
        room = first.roomed(tool.ARM, made.fossil().parts["UpperArm"])
        was, now = (first.Dressed(room, before.even(by), 1.0) for by in (0.5, 0.2))
        out = tool.beside(now, was)
        self.assertEqual([len(one) for one in out["every"]], [10, 10, 10])
        for old, new, bare in zip(*out["every"], strict=True):
            self.assertGreater(old, new)
            self.assertGreater(new, bare)
        self.assertEqual(out["round"], [tool.girth(room, was.flesh), tool.girth(room, now.flesh)])

    def test_a_joined_foot_is_measured_near_the_ground(self) -> None:
        hind, fore = made.walls((-40.0, -200.0, 20.0), (15.0, -150.0, 70.0), 0.0, 2.0), made.walls((100.0, -200.0, 20.0), (130.0, -150.0, 62.0), 0.0, 2.0)
        # A leg that widens above what counts as the foot, and the left foot beside it.
        leg = made.walls((-90.0, -184.0, 0.0), (60.0, -100.0, 90.0), 0.0, 2.0)
        skin = {"points": np.concatenate([hind, leg, fore, hind * [3.0, 1.0, -1.0]]), "names": np.array(["right.foot pad", "right.shank", "right.finger1 hoof", "left.foot"]), "of": np.repeat([0, 1, 2, 3], [len(hind), len(leg), len(fore), len(hind)])}
        out = tool.footed(skin, 3.0)
        np.testing.assert_allclose(out["hind"], [55.0, 50.0], atol=1e-9)
        np.testing.assert_allclose(out["fore"], [30.0, 42.0], atol=1e-9)
        self.assertAlmostEqual(out["behind"], 43.0, places=9)

    def test_what_fills_the_hollows_is_added_up(self) -> None:
        names = np.array(["right.upper arm", "right.upper arm pad", "left.upper arm pad", "right.foot pad", "right.upper arm corner"])
        self.assertEqual(tool.filled({"names": names, "litres": np.array([1.0, 2.0, 4.0, 8.0, 16.0])}), 6.0)

    def test_what_is_taken_from_the_second_table(self) -> None:
        table = {"skin": {"litres": 7.0}, "balance": {"tonnes": 6.0, "told": [1.0, 0.5]}, "parts": {"upper arm": 3.0, "forearm": 4.0, "hand": 5.0, "foot": 2.0, "head": 9.0}}
        self.assertEqual(tool.compared(table), {"litres": 7.0, "tonnes": 6.0, "hands": 0.5, "upper arm": 3.0, "forearm": 4.0, "hand": 5.0, "foot": 2.0})

    def test_the_parts_are_written_with_the_new_arms_and_feet(self) -> None:
        there, base = made.fossil(), made.alligator()
        thin = {"crest": 19.0, "least": 12.0, "off": 0.5, "ninth": 1.0}
        with TemporaryDirectory() as folder:
            to = Path(folder)
            np.savez(to / "coat.npz", **before.rig())
            args = ["--outlines", "a", "--skull", "b", "--alligator", "c", "--rig", str(to / "coat.npz"), "--volumes", "d", "--lay"]
            with (
                mock.patch.object(first, "read", return_value=(there, made.head(), base)), mock.patch.object(first, "factors", side_effect=lambda *_: dict(made.FACTOR)), mock.patch.object(legs, "birds", return_value=[1.0, 1.5, 1.7, 2.0, 3.0, 9.0]),
                mock.patch.object(first, "scanned", return_value=(made.box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), np.array([[0, 1, 2]]))), mock.patch.object(tool, "thinnest", return_value=thin) as asked, redirect_stdout(io.StringIO()),
            ):  # fmt: skip
                legs.main([*args, "--pieces", str(to / "old.npz")])
                tool.main([*args, "--pieces", str(to / "new.npz")])
                whole, factor, said = tool.prepared(first.arguments(args), there, base, 0.9)
            with np.load(to / "new.npz") as new, np.load(to / "old.npz") as old:
                names, were = ({str(name) for name in one["pieces"]} for one in (new, old))
                differ = {name for name in names & were if name != "skull" and (new[f"{name}.points"].shape != old[f"{name}.points"].shape or np.abs(new[f"{name}.points"] - old[f"{name}.points"]).max() > 1e-9)}
                now, was = (json.loads(str(one["told"])) for one in (new, old))
        bare = {name.split(".", 1)[1] for name in differ}
        self.assertEqual(bare, {"upper arm", "upper arm corner", "elbow", *(f"finger{n}" for n in range(1, 6)), *(f"toe{n}" for n in range(1, 5)), "foot pad", "hand pad"})
        self.assertEqual({name.split(".", 1)[1] for name in names - were}, {"upper arm pad", *(f"{name} {what}" for name in ("finger1", "finger2", "finger3", "toe1", "toe2", "toe3", "toe4") for what in ("under", "hoof"))})
        self.assertFalse(were - names)
        self.assertEqual(now["pose"], was["pose"])
        # The scan is asked in centimetres, at the size the skull was laid by.
        np.testing.assert_allclose(asked.call_args.args[1].max(axis=0), 100.0 * made.box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))[:3].max(axis=0))
        self.assertEqual(asked.call_args.args[3], 0.9)
        # Only the upper arm is told and filled otherwise than in V2.
        self.assertEqual({part for part, one in whole.items() if one is not base.get(part)}, set(tool.PARTS))
        self.assertEqual({part for part in now["flesh"] if not np.allclose(now["flesh"][part], was["flesh"][part], rtol=1e-9)}, {tool.ARM})
        others = said["others"]
        self.assertEqual(factor["Humerus" if "Humerus" in factor else first.PARTS[tool.ARM][2]], [others["hide"], others["fossil"], others["crocodilians"]])
        self.assertEqual((others["least crocodilian"], others["crocodilians"]), (1.5, 3.0))
        self.assertLess(others["edge on"], others["fossil"])
        self.assertAlmostEqual(others["mammals"], 10.0**0.305 * (0.032 * 0.071 * 0.037 * 1e6) ** -0.12, delta=0.02)
        self.assertEqual(said["bone"], thin)
        self.assertEqual(said["opened"][2], first.ELBOW)
        self.assertEqual([len(one) for one in said["alligator"].values()], [8, 8])

    def test_steeper_runs_further_down(self) -> None:
        runs = [tool.running(20.0, slope) for slope in (0.0, 30.0, 60.0, 90.0)]
        self.assertTrue(all(a[1] > b[1] for a, b in pairwise(runs)))
        np.testing.assert_allclose(runs[-1], [0.0, -1.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(runs[0], tool.heading(20.0), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
