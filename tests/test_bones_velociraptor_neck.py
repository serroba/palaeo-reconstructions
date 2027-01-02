"""What the Velociraptor's wider neck and curved tail root needed, on made-up shapes whose answer is known."""

from __future__ import annotations

import sys
import unittest
from collections import Counter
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

import bones_microraptor as small
import bones_velociraptor as draft
import bones_velociraptor_neck as tool
from bodyvolume import estimate
from bones import coat, cuts


def box(low: Any, high: Any) -> Any:
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)


def solid(*boxes: Any) -> tuple[Any, Any]:
    """Some shapes of eight corners each, as one skin of triangles."""
    return np.concatenate(boxes), np.concatenate([ConvexHull(one).simplices + 8 * n for n, one in enumerate(boxes)])


def fossil(plan: draft.Plan = draft.VELOCIRAPTOR) -> draft.Fossil:
    """A made-up animal whose tail is a thousand long and begins eighty behind its hip."""
    parts = {
        "Torso": box((-100.0, -120.0, -45.0), (200.0, 30.0, 45.0)), "Head": box((420.0, -30.0, -25.0), (560.0, 30.0, 25.0)), "Neck3": box((215.0, -10.0, -12.0), (280.0, 10.0, 12.0)), "Neck2": box((275.0, -10.0, -12.0), (350.0, 10.0, 12.0)), "Neck1": box((345.0, -10.0, -12.0), (425.0, 10.0, 12.0)),
        "Tail1": box((-400.0, -20.0, -15.0), (-80.0, 20.0, 15.0)), "Tail2": box((-1080.0, -8.0, -8.0), (-398.0, 8.0, 8.0)),
        "Thigh": box((-15.0, -140.0, 40.0), (15.0, 0.0, 70.0)), "Shank": box((-12.0, -330.0, 43.0), (12.0, -140.0, 67.0)), "MT": box((-8.0, -430.0, 47.0), (8.0, -330.0, 63.0)),
        "UpperArm": box((190.0, -130.0, 30.0), (204.0, -10.0, 44.0)), "Forearn": box((192.0, -220.0, 32.0), (202.0, -130.0, 42.0)), "Wrist": box((190.0, -280.0, 33.0), (204.0, -220.0, 41.0)),
    }  # fmt: skip
    joints = {name: np.array([0.0, -float(n), 20.0]) for n, name in enumerate((*draft.HIND, *draft.FORE))} | {"snout": np.array([560.0, 0.0, 0.0])}
    return draft.Fossil(parts, [box((x - 2.5, -380.0, 30.0), (x + 2.5, -275.0, 44.0)) for x in (203.0, 197.0, 191.0)], {name: box((-5.0, -540.0, 62.0 - 10 * n), (5.0, -425.0, 70.0 - 10 * n)) for n, name in enumerate(plan.toes)}, joints, dict.fromkeys(estimate.REGIONS, 100.0), plan)


def ring(high: float, wide: float, x: float = 0.0, many: int = 36) -> Any:
    """A slice round the middle line, so high and so wide."""
    way = 2.0 * np.pi * np.arange(many) / many
    return np.column_stack([np.full(many, x), 0.5 * high * np.cos(way), 0.5 * wide * np.sin(way)])


class Root(unittest.TestCase):
    def test_a_slice_is_drawn_down_by_its_lower_half(self) -> None:
        before = ring(20.0, 10.0, -7.0) + [0.0, 3.0, 1.0]
        after = draft.deepened(before, 50.0, 16.0)
        # Its top is where it was, and so is the height at which it is widest.
        np.testing.assert_allclose([after[:, 1].max(), after[:, 1].min()], [13.0, -37.0])
        np.testing.assert_allclose([after[:, 2].max(), after[:, 2].min()], [9.0, -7.0])
        upper = before[:, 1] >= 3.0
        np.testing.assert_allclose(after[upper, 1], before[upper, 1])
        self.assertAlmostEqual(float(after[after[:, 2].argmax(), 1]), 3.0)
        np.testing.assert_allclose(after[:, 0], -7.0)

    def test_a_slice_as_deep_and_wide_as_asked_stays(self) -> None:
        before = ring(20.0, 10.0) + [0.0, 3.0, 1.0]
        np.testing.assert_allclose(draft.deepened(before, 20.0, 10.0), before, atol=1e-12)

    def test_slices_make_one_closed_surface(self) -> None:
        many = 72
        # A cone cut off, from twenty across to ten, and then a straight pipe.
        rings = [ring(20.0, 20.0, 0.0, many), ring(10.0, 10.0, -30.0, many), ring(10.0, 10.0, -50.0, many)]
        points, faces = draft.swept(rings)
        area = 0.5 * many * np.sin(2.0 * np.pi / many)
        self.assertAlmostEqual(coat.volume(points, faces) / (area * (30.0 * (100.0 + 50.0 + 25.0) / 3.0 + 20.0 * 25.0)), 1.0, delta=1e-3)
        sides = Counter(tuple(sorted(pair)) for face in faces.tolist() for pair in (face[:2], face[1:], face[::2]))
        self.assertEqual(set(sides.values()), {2})
        ways = Counter((a, b) for face in faces.tolist() for a, b in zip(face, [*face[1:], face[0]], strict=True))
        self.assertEqual(set(ways.values()), {1})

    def test_it_faces_outwards_either_way_along(self) -> None:
        rings = [ring(20.0, 20.0, 0.0), ring(10.0, 10.0, -30.0)]
        self.assertGreater(coat.volume(*draft.swept(rings)), 0.0)
        self.assertAlmostEqual(coat.volume(*draft.swept(rings)), coat.volume(*draft.swept(rings[::-1])))


class Planned(unittest.TestCase):
    def setUp(self) -> None:
        self.there = fossil()
        # Four and a half times as much, of which the tail is given half.
        self.plan = tool.planned(self.there, 4.5)

    def test_only_two_things_change(self) -> None:
        self.assertEqual(replace(self.plan, straight=False, hips=draft.VELOCIRAPTOR.hips, sweep=()), draft.VELOCIRAPTOR)
        self.assertTrue(self.plan.straight)
        self.assertEqual(self.plan.hips, tool.HIPS)
        self.assertEqual((draft.VELOCIRAPTOR.sweep, small.PLAN.sweep, draft.VELOCIRAPTOR.straight), ((), (), False))

    def test_the_root_follows_the_fossil(self) -> None:
        # The tail is forty deep, half as deep again with its flesh, and has the even skin above and below.
        whole = 1.5 * 40.0 + 5.0
        self.assertEqual(len(self.plan.sweep), 8)
        for (x, deep), (place, skin, _) in zip(self.plan.sweep, tool.FOSSIL, strict=False):
            self.assertAlmostEqual(x, -80.0 - 1000.0 * place, places=6)
            self.assertAlmostEqual(deep, whole * skin / 19.0, delta=0.1)
        self.assertAlmostEqual(self.plan.sweep[-1][1], whole, delta=0.1)
        self.assertAlmostEqual(self.plan.sweep[-1][0], -80.0 - 1000.0 * tool.ROOT_ENDS)

    def test_it_is_told_by_the_tail_a_fifth_of_the_way_along(self) -> None:
        # A tail that goes evenly from sixty deep at its front to twenty at four hundred is thirty-five deep there.
        front, back = box((-80.0, -30.0, -15.0), (-80.0, 30.0, 15.0))[:4], box((-400.0, -10.0, -5.0), (-400.0, 10.0, 5.0))[:4]
        there = replace(self.there, parts={**self.there.parts, "Tail1": np.concatenate([front, back])})
        self.assertAlmostEqual(tool.planned(there, 4.5).sweep[-1][1], 1.5 * 35.0 + 5.0, delta=0.5)

    def test_a_tail_without_flesh_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "has no flesh to follow"):
            tool.planned(replace(self.there, plan=small.PLAN), 4.5)

    def test_the_parts_it_makes(self) -> None:
        places = {part: np.eye(4) for part in (*draft.LEG, *draft.ARM, draft.TRUNK, draft.TOES)}
        line = cuts.line(np.array([[200.0, -8.0, 0.0], [260.0, 60.0, 0.0], [300.0, 150.0, 0.0]]), np.array([0.0, 1.0, 0.0]))
        before, _ = draft.pieces_of(self.there, places, self.there.joints, line, 2.25)
        made, bare = draft.pieces_of(replace(self.there, plan=self.plan), places, self.there.joints, line, 2.25)
        self.assertEqual(list(made), list(before))
        for name in made:
            if name != "root":
                np.testing.assert_array_equal(made[name][0], before[name][0])
        points, faces, kind = made["root"]
        self.assertEqual(kind, "guessed")
        self.assertGreater(coat.volume(points, faces), 0.0)
        self.assertAlmostEqual(float(points[:, 0].max()), max(tool.HIPS))
        self.assertAlmostEqual(float(points[:, 0].min()), self.plan.sweep[-1][0])
        # With the tail's own skin over it, it is as deep as planned at every place, and its top is under the tail's.
        top = 30.0
        for x, deep in self.plan.sweep:
            here = points[np.abs(points[:, 0] - x) < 1e-6]
            self.assertAlmostEqual(float(here[:, 1].max()), top, delta=0.1)
            self.assertAlmostEqual(top + self.plan.over - float(here[:, 1].min()), deep, delta=0.1)
        # Its width goes evenly from the trunk's ninety to the tail's forty-five.
        wides = [float(np.ptp(points[np.abs(points[:, 0] - x) < 1e-6][:, 2])) for x, _ in self.plan.sweep]
        ends = (tool.HIPS[1], self.plan.sweep[-1][0])
        for (x, _), wide in zip(self.plan.sweep, wides, strict=True):
            self.assertAlmostEqual(wide, 90.0 - 45.0 * (ends[0] - x) / (ends[0] - ends[1]), delta=0.2)
        self.assertEqual(set(bare), {"Torso", "Tail1", "Tail2", "Head", "Thigh", "Shank", "MT", "UpperArm", "Forearn", "Wrist", "finger1", "finger2", "finger3", "toeIV", "toeIII", "toeII", "toeI"})

    def test_what_was_chosen_is_told(self) -> None:
        told = draft.chose(self.plan)
        self.assertEqual(told["filling"], [*tool.HIPS])
        self.assertEqual(told["sweep"], [[*one] for one in self.plan.sweep])
        self.assertNotIn("sweep", draft.chose(draft.VELOCIRAPTOR))
        self.assertEqual(draft.chose(draft.VELOCIRAPTOR)["filling"], [-60.0, -90.0, -215.0, -240.0])


class Held(unittest.TestCase):
    def test_how_deep_the_tail_is(self) -> None:
        # Bones a hundred long and ten deep and then four, in skin that is thirty deep and then ten. What hangs lower is not the tail.
        bones = [box((-60.0, 0.0, -2.0), (-10.0, 10.0, 2.0)), box((-110.0, 3.0, -2.0), (-58.0, 7.0, 2.0))]
        skin = solid(box((-61.0, -10.0, -5.0), (0.0, 20.0, 5.0)), box((-120.0, 0.0, -5.0), (-61.0, 10.0, 5.0)), box((-120.0, -90.0, -5.0), (0.0, -30.0, 5.0)))
        # The second place is behind the step in the skin by less than the bones begin behind the hip.
        deep, its = tool.deep(*skin, bones, (0.25, 0.55, 0.75))
        np.testing.assert_allclose(deep, [0.3, 0.1, 0.1])
        np.testing.assert_allclose(its, [0.1, 0.04, 0.04])
        self.assertEqual(tool.reached(bones), (-10.0, 100.0))

    def test_the_outlines_are_the_tails(self) -> None:
        kept = {"bones.points": np.arange(12.0).reshape(4, 3), "bones.whose": np.array(["Tail2", "Torso", "Tail1", "Tail2"])}
        first, second = tool.boned(kept, draft.VELOCIRAPTOR)
        self.assertEqual((first.tolist(), second.tolist()), ([[6.0, 7.0, 8.0]], [[0.0, 1.0, 2.0], [9.0, 10.0, 11.0]]))

    def test_what_is_not_as_it_was(self) -> None:
        flat = np.array([[float(x), 0.0, 0.0] for x in range(10)])
        before = {"pieces": np.array(["carried", "head", "root"]), "carried.points": flat, "head.points": flat, "root.points": flat}
        same = {"parts": 2, "other": [], "went": 0.0, "back": None, "most": 0.0}
        self.assertEqual(tool.apart(before, dict(before)), same)
        went = flat.copy()
        went[7:, 1] = (0.05, 0.2, 3.0)
        found = tool.apart(before, {**before, "carried.points": went, "root.points": flat[:4]})
        self.assertEqual(found, {"parts": 2, "other": ["root"], "went": 0.2, "back": 8.0, "most": 3.0})
        self.assertEqual(tool.apart(before, {**before, "head.points": flat + 1e-3})["other"], ["head"])
        with self.assertRaisesRegex(SystemExit, "not of the same parts"):
            tool.apart(before, {**before, "pieces": np.array(["carried", "head"])})


class Neck(unittest.TestCase):
    """A neck along the first axis, of a chicken and of a draft."""

    def setUp(self) -> None:
        def along(start: float, long: float) -> cuts.Line:
            return cuts.line(np.column_stack([start + np.linspace(0.0, long, 12), np.zeros(12), np.zeros(12)]), np.array([0.0, 1.0, 0.0]))

        self.own, self.other = along(0.0, 100.0), along(215.0, 210.0)
        # The chicken's bones stand along the third axis, four by five.
        self.bones = np.array([[x, y, z] for z in np.linspace(0.0, 100.0, 51) for x in (-2.0, 2.0) for y in (-2.5, 2.5)])
        self.there = fossil()

    def held(self, chicken: Any, drafts: dict[str, tuple[Any, Any]], bones: Any = None) -> dict[str, Any]:
        points, faces = chicken
        with mock.patch.object(draft, "necks", return_value=(self.own, self.other, 2.1)), mock.patch.object(coat, "halved", side_effect=lambda some: some):
            return tool.necked(mock.Mock(points=points), faces, self.bones if bones is None else bones, self.there, drafts, [2.0, 3.0, 4.0])

    def test_how_much_flesh_it_has(self) -> None:
        # The chicken's skin is ten by six round bones of twenty, and the draft's thirty by forty round outlines of 20 by 24, which overlap a little.
        found = self.held(solid(box((-20.0, -5.0, -3.0), (120.0, 5.0, 3.0))), {"now": solid(box((190.0, -15.0, -20.0), (450.0, 15.0, 20.0)))})
        self.assertEqual(list(found), ["chicken", "now", "birds"])
        self.assertAlmostEqual(found["chicken"], 3.0, places=6)
        self.assertAlmostEqual(found["now"], 1200.0 * 210.0 / (480.0 * (65.0 + 75.0 + 80.0)), places=6)
        self.assertEqual(found["birds"], [2.0, 3.0, 4.0])

    def test_the_head_is_not_in_it(self) -> None:
        thin = box((190.0, -15.0, -20.0), (350.0, 15.0, 20.0))
        plain, headed = (self.held(solid(box((-20.0, -5.0, -3.0), (120.0, 5.0, 3.0))), {"now": solid(*some)})["now"] for some in ((box((190.0, -15.0, -20.0), (450.0, 15.0, 20.0)),), (thin, box((350.0, -90.0, -90.0), (450.0, 90.0, 90.0)))))
        self.assertAlmostEqual(plain, headed, places=6)

    def test_the_chickens_bones_are_straightened(self) -> None:
        skin = solid(box((-20.0, -5.0, -3.0), (120.0, 5.0, 3.0)))
        # Bones twelve by fifteen, in a skin of a third of that, so that the slices' thickness tells little.
        thick = self.bones * [3.0, 3.0, 1.0]
        bent = thick + np.column_stack([12.0 * np.sin(np.pi * self.bones[:, 2] / 100.0), np.zeros((len(self.bones), 2))])
        self.assertAlmostEqual(self.held(skin, {}, thick)["chicken"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(self.held(skin, {}, bent)["chicken"] * 3.0, 1.0, delta=0.15)
        self.assertLess(ConvexHull(thick).volume / ConvexHull(bent).volume, 0.7)

    def test_between_which_places_a_neck_is_measured(self) -> None:
        # A hundred long, twice as deep a little past its middle, where no slice is cut: on the step itself rounding would choose.
        skin = solid(box((-20.0, -5.0, -3.0), (55.0, 5.0, 3.0)), box((55.0, -10.0, -3.0), (120.0, 10.0, 3.0)))
        self.assertAlmostEqual(small.fleshed(*skin, self.own, ends=(0.1, 0.4)), 6000.0, places=6)
        self.assertAlmostEqual(small.fleshed(*skin, self.own, ends=(0.6, 0.9)), 12000.0, places=6)
        # From a fifth of the way to nine tenths where nothing is asked, in eight slices, four to either side.
        self.assertAlmostEqual(small.fleshed(*skin, self.own), 9000.0, places=6)


class Told(unittest.TestCase):
    def test_what_was_read_off_the_figures(self) -> None:
        places = [place for place, _, _ in tool.FOSSIL]
        self.assertEqual(places, sorted(set(places)))
        self.assertIn(tool.ROOT_ENDS, places)
        self.assertEqual((places[0], places[-1]), (0.04, 0.9))
        # The skin gets no deeper further back, and is everywhere deeper than the bones.
        skins = [skin for _, skin, _ in tool.FOSSIL]
        self.assertEqual(skins, sorted(skins, reverse=True))
        self.assertTrue(all(1.2 < skin / bones < 1.8 for _, skin, bones in tool.FOSSIL))
        self.assertTrue(all(1.6 < skin / bones < 1.85 for skin, bones in tool.SLAB))

    def test_it_says_what_is_missing(self) -> None:
        given = ["--chicken", "a", "--theropods", "b", "--volumes", "c"]
        with TemporaryDirectory() as name, mock.patch.object(tool.bird, "based", return_value="base"):
            folder = Path(name)
            paths = ["--pieces", str(folder / "pieces.npz"), "--skin", str(folder / "skin.npz"), "--before", str(folder / "before")]
            with self.assertRaisesRegex(SystemExit, "pieces.npz is missing. Make build/bones/v52 with --lay"):
                tool.main([*given, *paths])
            np.savez(folder / "pieces.npz", one=np.zeros(1))
            with self.assertRaisesRegex(SystemExit, "skin.npz is missing. Make build/bones/v52 with --lay"):
                tool.main([*given, *paths])
            np.savez(folder / "skin.npz", one=np.zeros(1))
            with self.assertRaisesRegex(SystemExit, "pieces.npz is missing. Make .*before with tools/bones_velociraptor.py"):
                tool.main([*given, *paths])

    def test_it_lays_the_plan_with_both_changes(self) -> None:
        there = fossil()
        with mock.patch.object(tool.bird, "based", return_value="base"), mock.patch.object(draft, "fossil", return_value=there), mock.patch.object(draft, "factors", return_value={"Tail": [1.0, 4.5, 9.0]}), mock.patch.object(draft, "lay") as lay, redirect_stdout(StringIO()):
            tool.main(["--chicken", "a", "--theropods", "b", "--volumes", "c", "--lay"])
        self.assertEqual(lay.call_args.args[1:], ("base", tool.planned(there, 4.5)))
        self.assertEqual(lay.call_args.args[0].pieces, tool.PIECES)
        self.assertEqual(tool.PIECES.parent.name, "v52")


if __name__ == "__main__":
    unittest.main()
