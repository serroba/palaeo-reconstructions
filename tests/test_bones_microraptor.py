"""What the Microraptor needed beyond the Velociraptor, on made-up shapes whose answer is known."""

from __future__ import annotations

import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import mock

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_microraptor as tool
import bones_velociraptor as draft
from bodyvolume import estimate
from bones import cuts


def box(low: Any, high: Any) -> Any:
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)


def solid(*boxes: Any) -> tuple[Any, Any]:
    """Some shapes of eight corners each, as one skin of triangles."""
    points, faces = [], []
    for n, one in enumerate(boxes):
        points.append(one)
        faces.append(ConvexHull(one).simplices + 8 * n)
    return np.concatenate(points), np.concatenate(faces)


def fossil(plan: draft.Plan) -> draft.Fossil:
    """A made-up animal whose trunk is 3 mm to the right of the middle."""
    parts = {
        "Torso": box((-30.0, -50.0, -27.0), (140.0, 15.0, 33.0)), "Head": box((190.0, -20.0, -10.0), (260.0, 5.0, 14.0)), "Neck": box((140.0, -15.0, -4.0), (190.0, 0.0, 5.0)),
        "Tail1": box((-80.0, -10.0, -9.0), (-20.0, 10.0, 11.0)), "Tail2": box((-170.0, -8.0, -5.0), (-78.0, 5.0, 7.0)), "Tail3": box((-490.0, -12.0, -6.0), (-168.0, 0.0, 6.0)),
        "Thigh": box((-4.0, -95.0, 16.0), (4.0, 0.0, 25.0)), "Shank": box((-4.0, -220.0, 16.0), (4.0, -95.0, 24.0)), "MT": box((-3.0, -290.0, 16.0), (3.0, -220.0, 23.0)),
        "UpperArm": box((125.0, -100.0, 17.0), (133.0, -20.0, 25.0)), "Forearm": box((126.0, -172.0, 18.0), (132.0, -100.0, 25.0)), "Wrist": box((126.0, -200.0, 19.0), (132.0, -172.0, 24.0)),
    }  # fmt: skip
    joints = {name: np.array([0.0, -float(n), 20.0]) for n, name in enumerate((*draft.HIND, *draft.FORE))} | {"snout": np.array([260.0, 0.0, 0.0])}
    return draft.Fossil(parts, [box((120.0 + 5 * n, -250.0, 18.0), (124.0 + 5 * n, -198.0, 24.0)) for n in (2, 1, 0)], {name: box((-3.0, -330.0, 25.0 - 6 * n), (3.0, -288.0, 29.0 - 6 * n)) for n, name in enumerate(plan.toes)}, joints, dict.fromkeys(estimate.REGIONS, 100.0), plan)


class Rings(unittest.TestCase):
    def test_a_cut_goes_round_a_box(self) -> None:
        points, faces = solid(box((0.0, 0.0, 0.0), (10.0, 20.0, 30.0)))
        (ring,) = tool.rings(points, faces, np.array([5.0, 8.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        np.testing.assert_allclose(ring[:, 1], 8.0)
        np.testing.assert_allclose(np.ptp(ring, axis=0), [10.0, 0.0, 30.0])

    def test_two_shapes_give_two_rings(self) -> None:
        points, faces = solid(box((0.0, 0.0, 0.0), (10.0, 20.0, 30.0)), box((40.0, 5.0, 0.0), (45.0, 20.0, 30.0)))
        found = tool.rings(points, faces, np.array([0.0, 8.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        self.assertEqual(sorted(round(float(np.ptp(one[:, 0])), 6) for one in found), [5.0, 10.0])
        self.assertEqual(len(tool.rings(points, faces, np.array([0.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]))), 1)

    def test_a_cut_beside_it_finds_nothing(self) -> None:
        points, faces = solid(box((0.0, 0.0, 0.0), (10.0, 20.0, 30.0)))
        self.assertEqual(tool.rings(points, faces, np.array([0.0, 25.0, 0.0]), np.array([0.0, 1.0, 0.0])), [])

    def test_a_cut_through_corners(self) -> None:
        """A corner on the cut is taken to be over it, so that the ring stays whole."""
        points, faces = solid(box((0.0, 0.0, 0.0), (10.0, 20.0, 30.0)))
        (ring,) = tool.rings(points, faces, np.array([0.0, 20.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        np.testing.assert_allclose(np.ptp(ring, axis=0), [10.0, 0.0, 30.0])


class Fossils(unittest.TestCase):
    """A leg that leans, with the other beside it, and a tail over both."""

    def setUp(self) -> None:
        self.knee, self.ankle = np.array([60.0, -60.0, 20.0]), np.array([0.0, -140.0, 20.0])
        way = (self.ankle - self.knee) / 100.0
        ahead = np.array([-way[1], way[0], 0.0])
        # Forty wide at the knee and ten at the ankle from front to back, and five across.
        right = np.array([self.knee + t * 100.0 * way + side * wide * ahead + [0.0, 0.0, out] for t, wide in ((-0.2, 23.0), (1.2, 2.0)) for side in (-1.0, 1.0) for out in (-2.5, 2.5)])
        tail = box((-400.0, -10.0, -30.0), (-20.0, 14.0, 30.0))
        self.points, self.faces = solid(right, right * [1.0, 1.0, -1.0] * [1.0, 1.0, 1.0], tail)

    def test_the_shin(self) -> None:
        np.testing.assert_allclose(tool.shin(self.points, self.faces, self.knee, self.ankle, [0.0, 0.5, 1.0]), [0.40, 0.25, 0.10], atol=1e-9)

    def test_the_shin_is_the_nearest_ring(self) -> None:
        """The other leg is fatter here, and is not the one asked about."""
        points = self.points.copy()
        points[8:16, :2] = points[8:16, :2].mean(axis=0) + 1.5 * (points[8:16, :2] - points[8:16, :2].mean(axis=0))
        np.testing.assert_allclose(tool.shin(points, self.faces, self.knee, self.ankle, [0.5]), [0.25], atol=1e-9)

    def test_the_tail_is_the_highest_ring(self) -> None:
        low = box((-400.0, -90.0, -5.0), (-20.0, -50.0, 5.0))
        points, faces = solid(low, box((-400.0, -10.0, -30.0), (-20.0, 14.0, 30.0)))
        np.testing.assert_allclose(tool.tail(points, faces, np.array([10.0, 0.0, 20.0]), 100.0, [0.5, 2.0]), [0.24, 0.24])

    def test_the_tail_is_cut_behind_the_hip(self) -> None:
        """A tail that is thinner the further back shows where it was cut."""
        wedge = box((-400.0, -1.0, -5.0), (0.0, 1.0, 5.0))
        wedge[wedge[:, 0] == 0.0, 1] *= 20.0
        points, faces = solid(wedge)
        np.testing.assert_allclose(tool.tail(points, faces, np.array([0.0, 0.0, 20.0]), 100.0, [1.0, 3.0]), [0.305, 0.115])

    def test_each_place_keeps_the_fossil_beside_the_draft(self) -> None:
        joints = {"hip": np.array([0.0, 0.0, 20.0]), "knee": self.knee, "ankle": self.ankle}
        some = {"shin": {"anchiornis": [(0.5, 0.17)], "microraptor": [(0.0, 0.2), (1.0, 0.16)]}, "tail": {"anchiornis": [(1.0, 0.1)]}}
        with mock.patch.object(tool, "FOSSILS", some):
            found = tool.held(self.points, self.faces, joints, [box((-400.0, -5.0, -3.0), (-20.0, 10.0, 3.0))])
        self.assertEqual(list(found), ["long", "shin.anchiornis", "shin.microraptor", "tail.anchiornis", "outline"])
        np.testing.assert_allclose(found["outline"], [[1.0, 0.15]], atol=1e-9)
        self.assertAlmostEqual(found["long"], 100.0)
        np.testing.assert_allclose(found["shin.anchiornis"], [[0.5, 0.17, 0.25]], atol=1e-9)
        np.testing.assert_allclose(found["shin.microraptor"], [[0.0, 0.2, 0.4], [1.0, 0.16, 0.1]], atol=1e-9)
        np.testing.assert_allclose(found["tail.anchiornis"], [[1.0, 0.1, 0.24]], atol=1e-9)

    def test_the_outline_alone(self) -> None:
        """Two outlines that overlap between one and two hundred behind the hip."""
        some = [box((-200.0, -5.0, -3.0), (0.0, 5.0, 3.0)), box((-400.0, -12.0, -3.0), (-100.0, 3.0, 3.0))]
        np.testing.assert_allclose(tool.bare(some, np.array([0.0, 0.0, 20.0]), 100.0, [0.5, 1.5, 3.0]), [0.10, 0.15, 0.15])

    def test_what_was_read_off_the_figures(self) -> None:
        for what, some in tool.FOSSILS.items():
            for read in some.values():
                places = [place for place, _ in read]
                self.assertEqual(places, sorted(set(places)))
                self.assertTrue(all(0.03 < wide < 0.3 for _, wide in read))
                self.assertTrue(what == "tail" or places[-1] <= 1.0)


class Evened(unittest.TestCase):
    def setUp(self) -> None:
        self.before = fossil(tool.PLAN)
        self.after = draft.evened(self.before)

    def test_the_middle_has_both_sides_alike(self) -> None:
        for name in ("Torso", "Head", "Neck", "Tail1", "Tail2", "Tail3"):
            one = self.after.parts[name]
            np.testing.assert_allclose(one[:, 2].min(), -one[:, 2].max())
            self.assertEqual(len(one), 2 * len(self.before.parts[name]))
            np.testing.assert_allclose(np.ptp(one[:, :2], axis=0), np.ptp(self.before.parts[name][:, :2], axis=0))
        # The trunk was three to the right, and is as wide as it was. What leans from its line is made wider by that.
        self.assertAlmostEqual(float(self.after.parts["Torso"][:, 2].max()), 30.0)
        self.assertAlmostEqual(float(self.after.parts["Head"][:, 2].max()), 13.0)

    def test_the_limbs_go_with_the_trunk(self) -> None:
        for name in ("Thigh", "Wrist"):
            np.testing.assert_allclose(self.after.parts[name], self.before.parts[name] - [0.0, 0.0, 3.0])
        np.testing.assert_allclose(self.after.fingers[1], self.before.fingers[1] - [0.0, 0.0, 3.0])
        np.testing.assert_allclose(self.after.toes["II"], self.before.toes["II"] - [0.0, 0.0, 3.0])
        for name in ("hip", "finger_tip"):
            self.assertAlmostEqual(float(self.after.joints[name][2]), 17.0)
        np.testing.assert_array_equal(self.after.joints["snout"], self.before.joints["snout"])


class Neck(unittest.TestCase):
    """A neck ten thick and a hundred and twenty tall, bent by thirty at its middle."""

    def setUp(self) -> None:
        up = np.linspace(0.0, 120.0, 241)
        ring = [(5.0 * np.cos(a), 5.0 * np.sin(a)) for a in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)]
        self.straight = np.array([[x, y, z] for z in up for x, y in ring])
        self.bent = self.straight + np.column_stack([15.0 * (1.0 - np.cos(np.pi * self.straight[:, 2] / 60.0)), np.zeros((len(self.straight), 2))])

    def test_it_is_straightened(self) -> None:
        room, was, now = (float(ConvexHull(one).volume) for one in (self.straight, self.bent, draft.straightened(self.bent)))
        self.assertGreater(was, 2.5 * room)
        self.assertLess(abs(now / room - 1.0), 0.15)
        np.testing.assert_array_equal(draft.straightened(self.bent)[:, 2], self.bent[:, 2])

    def test_a_straight_one_stays_so(self) -> None:
        np.testing.assert_allclose(draft.straightened(self.straight), self.straight, atol=0.5)

    def test_the_other_neck_is_wider_for_it(self) -> None:
        # Fifty long and nine by fifteen, which is the room of a neck 13.1 thick.
        there = fossil(tool.PLAN)
        want = np.sqrt(9.0 * 15.0 / (float(ConvexHull(self.straight).volume) / 120.0))
        self.assertAlmostEqual(draft.girth(self.bent, there) / want, 1.0, delta=0.07)
        curved = draft.girth(self.bent, replace(there, plan=replace(tool.PLAN, straight=False)))
        self.assertLess(curved, 0.65 * want)
        self.assertEqual((tool.PLAN.straight, draft.VELOCIRAPTOR.straight), (True, False))


    def test_what_the_chickens_neck_holds(self) -> None:
        """A bent pipe of skin, eight by twelve, with a fatter one beside it that is not the neck."""
        up = np.linspace(0.0, 120.0, 25)
        line = cuts.line(np.column_stack([10.0 * np.sin(up / 60.0), up, 0.0 * up]), np.array([1.0, 0.0, 0.0]))
        corners = np.array([[a, b] for a, b in ((-4.0, -6.0), (4.0, -6.0), (4.0, 6.0), (-4.0, 6.0))])
        pipe = np.concatenate([at + corners @ ways[:, :2].T for at, ways in zip(line.at, line.ways, strict=True)])
        sides = [(4 * n + a, 4 * n + (a + 1) % 4) for n in range(len(line.at) - 1) for a in range(4)]
        faces = np.array([face for a, b in sides for face in ((a, b, b + 4), (a, b + 4, a + 4))] + [(0, 1, 2), (0, 2, 3)] + [(len(pipe) - 4 + a, len(pipe) - 4 + b, len(pipe) - 4 + c) for a, b, c in ((0, 1, 2), (0, 2, 3))])
        other = pipe * [3.0, 1.0, 3.0] + [90.0, 0.0, 0.0]
        room = tool.fleshed(np.concatenate([pipe, other]), np.concatenate([faces, faces + len(pipe)]), line)
        self.assertAlmostEqual(room / (96.0 * line.long), 1.0, delta=0.01)

    def test_what_straightening_changes(self) -> None:
        straight, bent = (float(ConvexHull(one).volume) for one in (draft.straightened(self.bent), self.bent))
        found = tool.necked(self.bent, 2.0 * straight, [2.5, 3.5, 4.5])
        self.assertAlmostEqual(found["straight"], 2.0)
        self.assertAlmostEqual(found["bent"], 2.0 * straight / bent)
        self.assertAlmostEqual(found["wider"], (bent / straight) ** 0.5)
        self.assertEqual(found["birds"], [2.5, 3.5, 4.5])


class Flattened(unittest.TestCase):
    def setUp(self) -> None:
        side = 21
        self.flat = np.array([[x, y, 0.1 * x] for x in range(side) for y in range(side)], dtype=float)
        self.faces = np.array([[side * a + b, side * (a + 1) + b, side * (a + 1) + b + 1, side * a + b + 1] for a in range(side - 1) for b in range(side - 1)])
        self.tip = side * 10 + 10
        self.thorned = self.flat.copy()
        self.thorned[self.tip, 2] += 3.0
        self.thorned[[self.tip - 1, self.tip + side], 2] += 1.0

    def test_a_thorn_is_drawn_flat(self) -> None:
        out = draft.flattened(self.thorned, self.faces, self.tip, 5.0)
        np.testing.assert_allclose(out, self.flat, atol=1e-9)
        np.testing.assert_array_equal(self.thorned[self.tip], self.flat[self.tip] + [0.0, 0.0, 3.0])

    def test_what_is_further_off_stays(self) -> None:
        rough = self.thorned.copy()
        rough[:, 2] += np.where(np.arange(len(rough)) % 2, 0.2, 0.0)
        out = draft.flattened(rough, self.faces, self.tip, 5.0)
        far = np.linalg.norm(rough - rough[self.tip], axis=1) >= 5.0
        np.testing.assert_array_equal(out[far], rough[far])
        self.assertLess(np.abs(out[~far, 2] - self.flat[~far, 2]).max(), 0.25)
        self.assertEqual((tool.PLAN.flat, draft.VELOCIRAPTOR.flat), (12.0, 0.0))


class Tail(unittest.TestCase):
    def test_it_is_its_outline_where_no_flesh_is_given(self) -> None:
        there = draft.evened(fossil(tool.PLAN))
        places = {part: np.eye(4) for part in (*draft.LEG, *draft.ARM, draft.TRUNK, draft.TOES)}
        line = cuts.line(np.array([[140.0, -8.0, 0.0], [150.0, 10.0, 0.0], [155.0, 30.0, 0.0]]), np.array([0.0, 1.0, 0.0]))
        made, _ = draft.pieces_of(there, places, there.joints, line, None)
        given, _ = draft.pieces_of(there, places, there.joints, line, 2.0)
        for name in ("tail1", "tail2", "tail3"):
            self.assertEqual((made[name][2], given[name][2]), ("outline", "guessed"))
            # An even skin of a millimetre all round, and far more where flesh is given.
            np.testing.assert_allclose(np.ptp(made[name][0], axis=0), np.ptp(there.parts[name.capitalize()], axis=0) + 2.0, atol=0.3)
            self.assertGreater(np.ptp(given[name][0][:, 1]), 1.2 * np.ptp(made[name][0][:, 1]))
        self.assertEqual(made["root"][2], "guessed")
        self.assertEqual(sorted(name for name in made if name.startswith("right.toe")), ["right.toeII", "right.toeIII", "right.toeIV"])

    def test_the_other_guesses(self) -> None:
        there = fossil(tool.PLAN)
        room = sum(float(ConvexHull(there.parts[name]).volume) for name in tool.PLAN.tail)
        found = draft.tails_of(there, {"Tail": [1.0, 3.0, 5.0]}, 1.5 * room)
        self.assertEqual(list(found), ["half", "whole"])
        self.assertAlmostEqual(found["half"], 1.0)
        self.assertAlmostEqual(found["whole"], 2.0)
        other = draft.tails_of(fossil(draft.VELOCIRAPTOR), {"Tail": [1.0, 4.0, 5.0]}, room)
        self.assertEqual(other, {"none": 0.5, "whole": 2.0})


class Told(unittest.TestCase):
    def test_the_outlines_have_to_be_as_planned(self) -> None:
        made = fossil(tool.PLAN)
        named = {name: mock.Mock(points=points / 1000.0) for name, points in made.parts.items()} | {name: mock.Mock(points=np.zeros((1, 3)), digits=[one / 1000.0 for one in some]) for name, some in (("MD", made.fingers), ("PD", list(made.toes.values())))}
        regions = dict.fromkeys(estimate.REGIONS, mock.Mock(each_piece=0.1))
        measured = {"joints": {name: at / 1000.0 for name, at in made.joints.items()}}

        def read(plan: draft.Plan) -> draft.Fossil:
            with mock.patch.object(draft.skeleton, "read_obj", return_value=named), mock.patch.object(draft.skeleton, "member", return_value=b"") as member, mock.patch.object(draft.skeleton, "regions", return_value=regions), mock.patch.object(draft.skeleton, "pieces", side_effect=lambda one: one.digits[::-1]), mock.patch.object(draft.lengths, "measured", return_value=measured):  # fmt: skip
                out = draft.fossil(Path("some.zip"), plan)
            self.assertEqual(member.call_args.args[1], "Microraptor.obj")
            return out

        plain = read(replace(tool.PLAN, evened=False))
        np.testing.assert_allclose(plain.parts["Torso"], made.parts["Torso"])
        # The first finger is the one furthest ahead, and the fourth toe the one furthest out.
        for n in range(3):
            np.testing.assert_allclose(plain.fingers[n], made.fingers[n])
        for name in tool.PLAN.toes:
            np.testing.assert_allclose(plain.toes[name], made.toes[name])
        self.assertAlmostEqual(float(read(tool.PLAN).joints["hip"][2]), 17.0)
        self.assertEqual(plain.plan.name, "Microraptor")
        for wrong in (replace(tool.PLAN, evened=False, toes=draft.VELOCIRAPTOR.toes), replace(tool.PLAN, spread=(1.0, 2.0))):
            with self.assertRaisesRegex(SystemExit, "microraptor: its outlines have 3 fingers and 3 toes"):
                read(wrong)

    def test_what_was_chosen_is_told(self) -> None:
        told = draft.chose(tool.PLAN)
        self.assertEqual((told["over"], told["tail"], told["leg"], told["nose"]), (1.0, None, -3.0, 8.0))
        self.assertEqual(told["fingers"], [15.0, 0.0, -10.0, 15.0])
        self.assertEqual(told["toes"], {"IV": [7.0, 0.0], "III": [0.0, 0.0], "II": [-4.0, 55.0]})
        self.assertEqual(told["filling"], [-12.0, -21.0, -55.0, -62.0])
        self.assertEqual(told["arm"], [50.0, 0.2, 0.45])

    def test_it_says_what_is_missing(self) -> None:
        given = ["--chicken", "a", "--theropods", "b", "--volumes", "c"]
        with TemporaryDirectory() as folder:
            pieces, skin = Path(folder) / "pieces.npz", Path(folder) / "skin.npz"
            paths = ["--pieces", str(pieces), "--skin", str(skin)]
            with self.assertRaisesRegex(SystemExit, "pieces.npz is missing. Make it with --lay"):
                tool.main([*given, *paths])
            pieces.write_bytes(b"")
            with self.assertRaisesRegex(SystemExit, "skin.npz is missing. Make it with tools/bones_microraptor_view.py --join"):
                tool.main([*given, *paths])

    def test_it_lays_its_own_plan(self) -> None:
        with mock.patch.object(tool.bird, "based", return_value="base"), mock.patch.object(draft, "lay") as lay, redirect_stdout(StringIO()):
            tool.main(["--chicken", "a", "--theropods", "b", "--volumes", "c", "--lay"])
        self.assertEqual(lay.call_args.args[1:], ("base", tool.PLAN))


if __name__ == "__main__":
    unittest.main()
