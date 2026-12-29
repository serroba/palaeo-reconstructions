"""A skin rounded, on nets small enough to work out by hand and on the made-up leg. No deposit and no study is read."""

from __future__ import annotations

import contextlib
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_round as tool
import bones_skin as worn
import test_bones_skin as made
from bones import clear, rounding, skin
from bones.simm import Array

# A pyramid of eight equal sides on its base and its top, all six corners one metre from the middle.
CORNERS = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
EIGHT = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]], dtype=np.int64)
ALL = np.ones(6, dtype=bool)


def cone(high: float) -> tuple[Array, skin.Faces]:
    """The same with its top drawn out."""
    corners = CORNERS.copy()
    corners[4, 2] = high
    return corners, EIGHT


def flat(across: int) -> tuple[Array, skin.Faces]:
    """A flat square cut into triangles, facing up."""
    points = np.array([[x, 0.0, -z] for x in range(across + 1) for z in range(across + 1)], dtype=np.float64)
    faces = []
    for x in range(across):
        for z in range(across):
            a, b = x * (across + 1) + z, (x + 1) * (across + 1) + z
            faces += [(a, b, b + 1), (a, b + 1, a + 1)]
    return points, np.array(faces, dtype=np.int64)


class Sides(unittest.TestCase):
    def test_each_side_is_there_once_with_its_triangles(self) -> None:
        ends, by, count = rounding.sides(EIGHT)
        self.assertEqual((len(ends), by.shape), (12, (8, 3)))
        self.assertEqual(set(count.tolist()), {2})
        for face, mine in zip(EIGHT, by, strict=True):
            for k in range(3):
                # Side k lies across from corner k.
                self.assertEqual(set(ends[mine[k]].tolist()), set(face.tolist()) - {int(face[k])})

    def test_the_angle_about_a_point(self) -> None:
        # Four corners of 60 degrees meet in each of the six.
        np.testing.assert_allclose(rounding.turn(CORNERS, EIGHT), 240.0, atol=1e-9)
        points, faces = flat(4)
        found = rounding.turn(points, faces)
        self.assertAlmostEqual(float(found[12]), 360.0)
        self.assertAlmostEqual(float(found[0]), 90.0)
        self.assertLess(float(rounding.turn(*cone(4.0))[4]), 90.0)

    def test_the_weights_of_an_old_points_neighbours(self) -> None:
        # Three neighbours: 40 - (2 cos 120 + 3) squared is 36, over 192. Six: 40 - 16 is 24, over 384.
        np.testing.assert_allclose(rounding.drawn_by(np.array([3, 6])), [3 / 16, 1 / 16], atol=1e-12)


class Rounded(unittest.TestCase):
    def test_one_round_by_hand(self) -> None:
        net = rounding.rounded(rounding.whole(CORNERS, EIGHT, np.eye(6), ALL, 0.0))
        self.assertEqual((len(net.points), len(net.faces)), (6 + 12, 32))
        # Each corner has four neighbours that lie evenly round it and come to nothing: it keeps 1 - 4 (40 - 9) / 256.
        np.testing.assert_allclose(net.points[:6], CORNERS * (1 - 31 / 64), atol=1e-12)
        # Between the first two corners: three eighths of each, and an eighth of the top and of the bottom, which cancel.
        new = np.flatnonzero((np.abs(net.points[6:] - [0.375, 0.375, 0.0]) < 1e-12).all(axis=1))
        self.assertEqual(len(new), 1)
        np.testing.assert_allclose(net.values[6 + new[0]], [0.375, 0.375, 0.0, 0.0, 0.125, 0.125], atol=1e-12)

    def test_it_is_the_known_scheme(self) -> None:
        import trimesh

        body = trimesh.creation.torus(1.0, 0.4, major_sections=9, minor_sections=6)
        points, faces = np.asarray(body.vertices), np.asarray(body.faces)
        net = rounding.after(rounding.whole(points, faces, points, np.ones(len(points), dtype=bool), 0.0), 2)
        theirs, theirs_faces = trimesh.remesh.subdivide_loop(points, faces, iterations=2)
        self.assertEqual((len(net.points), len(net.faces)), (len(theirs), len(theirs_faces)))
        # The two number their new points differently, so each of ours is looked for among theirs, and the other way.
        apart = np.linalg.norm(net.points[:, None] - np.asarray(theirs)[None], axis=2)
        self.assertLess(float(max(apart.min(axis=0).max(), apart.min(axis=1).max())), 1e-9)
        self.assertAlmostEqual(clear.volume(net.points, net.faces), clear.volume(np.asarray(theirs), np.asarray(theirs_faces)), places=9)

    def test_values_go_as_places_do_and_shares_stay_shares(self) -> None:
        points, faces = cone(2.0)
        net = rounding.after(rounding.whole(points, faces, np.hstack([points, np.eye(6)]), ALL, 0.0), 3)
        np.testing.assert_allclose(net.values[:, :3], net.points, atol=1e-12)
        np.testing.assert_allclose(net.values[:, 3:].sum(axis=1), 1.0, atol=1e-12)
        self.assertGreaterEqual(float(net.values[:, 3:].min()), 0.0)

    def test_a_flat_net_stays_flat_and_its_inside_stays(self) -> None:
        points, faces = flat(6)
        net = rounding.rounded(rounding.whole(points, faces, points, np.ones(len(points), dtype=bool), 0.0))
        np.testing.assert_allclose(net.points[:, 1], 0.0, atol=1e-12)
        # A point with its neighbours evenly round it is where they are drawn to, and the net's own edge is left alone.
        np.testing.assert_allclose(net.points[: len(points)], points, atol=1e-12)

    def test_a_tip_stays_and_what_is_not_one_does_not(self) -> None:
        points, faces = cone(4.0)
        sharp = rounding.whole(points, faces, points, ALL, 180.0)
        self.assertEqual(np.flatnonzero(sharp.tips).tolist(), [4])
        net = rounding.after(sharp, 2)
        np.testing.assert_allclose(net.points[4], points[4], atol=1e-12)
        self.assertGreater(float(np.linalg.norm(net.points[0] - points[0])), 0.1)
        self.assertEqual(int(net.tips.sum()), 1)
        # One that is held is no tip: it stays for being held.
        self.assertEqual(int(rounding.whole(points, faces, points, np.arange(6) != 4, 180.0).tips.sum()), 0)
        blunt = rounding.after(rounding.whole(points, faces, points, ALL, 0.0), 2)
        self.assertLess(float(blunt.points[4, 2]), 3.0)

    def test_a_side_met_by_more_than_two_triangles_is_cut_at_its_middle(self) -> None:
        points = np.vstack([CORNERS, [2.0, 2.0, 0.0]])
        faces = np.vstack([EIGHT, [0, 1, 6]])
        net = rounding.rounded(rounding.whole(points, faces, points, np.ones(7, dtype=bool), 0.0))
        self.assertTrue((np.abs(net.points[7:] - [0.5, 0.5, 0.0]) < 1e-12).all(axis=1).any())
        # Its two ends stay, and the corners that no such side meets in do not.
        np.testing.assert_allclose(net.points[:2], points[:2], atol=1e-12)
        self.assertGreater(float(np.linalg.norm(net.points[2] - points[2])), 0.1)


    def test_a_point_with_two_sides_stays(self) -> None:
        # Two triangles back to back: the scheme has no weight for a point with fewer than three neighbours.
        points = CORNERS[[0, 1, 4]]
        net = rounding.rounded(rounding.whole(points, np.array([[0, 1, 2], [0, 2, 1]]), points, np.ones(3, dtype=bool), 0.0))
        np.testing.assert_allclose(net.points[:3], points, atol=1e-12)
        self.assertEqual(len(net.faces), 8)


class Held(unittest.TestCase):
    def test_what_is_held_stays_and_no_gap_opens(self) -> None:
        for free in (np.array([1, 1, 0, 0, 1, 1]), np.array([1, 0, 0, 0, 1, 0]), np.array([1, 1, 1, 0, 1, 1]), np.zeros(6)):
            free = free.astype(bool)
            net = rounding.after(rounding.whole(CORNERS, EIGHT, CORNERS, free, 0.0), 2)
            self.assertEqual(skin.unmatched(net.faces), 0)
            np.testing.assert_allclose(net.points[:6][~free], CORNERS[~free], atol=1e-12)
            # Every triangle still faces out.
            corners = net.points[net.faces]
            out = (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) * corners.mean(axis=1)).sum(axis=1)
            self.assertGreater(float(out.min()), 0.0)

    def test_every_way_of_cutting_a_triangle_covers_it_once(self) -> None:
        for cut, many in (((False,) * 3, 1), ((True, False, False), 2), ((False, True, False), 2), ((False, False, True), 2), ((True,) * 3, 4)):
            found = rounding.pieces(cut)
            self.assertEqual(len(found), many)
            # How much of the triangle each piece is, with its sign: all face its way, and together they are all of it.
            shares = [float(np.linalg.det(rounding.PLACES[list(piece)])) for piece in found]
            self.assertGreater(min(shares), 0.0)
            self.assertAlmostEqual(sum(shares), 1.0)
            used = {k for piece in found for k in piece}
            self.assertEqual(used, {0, 1, 2} | {3 + k for k in range(3) if cut[k]})

    def test_each_triangle_knows_where_it_was_cut_from(self) -> None:
        net = rounding.after(rounding.whole(CORNERS, EIGHT, CORNERS, np.array([1, 1, 0, 0, 1, 1], dtype=bool), 0.0), 2)
        self.assertEqual(np.unique(net.parent).tolist(), list(range(8)))
        self.assertGreaterEqual(int(np.diff(net.parent).min()), 0)
        np.testing.assert_allclose(net.within.sum(axis=2), 1.0, atol=1e-12)
        # Each first triangle is covered once by what was cut from it.
        np.testing.assert_allclose(np.bincount(net.parent, weights=np.linalg.det(net.within)), 1.0, atol=1e-12)
        pictures = np.random.default_rng(0).random((8, 3, 2))
        laid = rounding.laid(net, pictures)
        self.assertEqual(laid.shape, (len(net.faces), 3, 2))
        whole = np.flatnonzero(np.abs(np.linalg.det(net.within) - 1.0) < 1e-12)
        self.assertGreater(len(whole), 0)
        np.testing.assert_allclose(np.sort(laid[whole], axis=1), np.sort(pictures[net.parent[whole]], axis=1), atol=1e-12)


class Bends(unittest.TestCase):
    def test_a_box_and_a_flat_net(self) -> None:
        corners, faces = made.box((0, 0, 0), (1, 1, 1))
        turned, length = rounding.bends(corners, faces)
        self.assertEqual(len(turned), 18)
        square = np.isclose(turned, 90.0)
        self.assertEqual(int(square.sum()), 12)
        np.testing.assert_allclose(length[square], 1.0, atol=1e-12)
        np.testing.assert_allclose(turned[~square], 0.0, atol=1e-9)
        self.assertAlmostEqual(tool.bent(corners, faces)[1], 12 / (12 + 6 * 2**0.5))
        self.assertLess(float(rounding.bends(*flat(3))[0].max()), 1e-9)

    def test_some_triangles_alone(self) -> None:
        corners, faces = made.box((0, 0, 0), (1, 1, 1))
        one = (corners[faces][:, :, 1] == 0).all(axis=1)
        turned, _ = rounding.bends(corners, faces[one])
        self.assertEqual((int(one.sum()), len(turned)), (2, 1))

    def test_a_fold_past_a_right_angle_and_a_side_of_three_triangles(self) -> None:
        # Folded back until 30 degrees are left between the two is a bend of 150.
        points = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 0], [np.cos(np.pi / 6), np.sin(np.pi / 6), 0]])
        turned, length = rounding.bends(points, np.array([[0, 1, 2], [1, 0, 3]]))
        np.testing.assert_allclose((turned[0], length[0]), (150.0, 1.0), atol=1e-9)
        # Which two of three triangles would bend at their side cannot be said, so it is left out.
        fin = np.vstack([CORNERS, [2.0, 2.0, 0.0]])
        self.assertEqual(len(rounding.bends(fin, np.vstack([EIGHT, [0, 1, 6]]))[0]), 11)

    def test_rounding_takes_the_bends_out(self) -> None:
        net = rounding.whole(CORNERS, EIGHT, CORNERS, ALL, 0.0)
        most = [float(rounding.bends(one.points, one.faces)[0].max()) for one in (net, rounding.after(net, 1), rounding.after(net, 2), rounding.after(net, 3))]
        self.assertEqual(most, sorted(most, reverse=True))
        self.assertLess(most[3], most[0] / 4)


class Lowest(unittest.TestCase):
    def test_the_line_under_a_box(self) -> None:
        corners, faces = made.box((0, 2, -1), (4, 3, 1))
        corners[:, 1] += 0.5 * corners[:, 0]
        found = tool.lowest(corners, faces, np.array([1.0, 3.0, 5.0]))
        np.testing.assert_allclose(found[:2], [2.5, 3.5], atol=1e-12)
        self.assertTrue(np.isnan(found[2]))


def adult() -> dict[str, Any]:
    """The made-up skin with a belly under its body, and with a neck, a head and a jaw, the last two each a box of its own."""
    out = made.adult()
    names, count = [str(name) for name in out["bones"]], len(out["points"])
    pieces = {
        names.index("DEF-spine"): made.box((0.2, 2.9, -0.3), (0.8, 3.3, 0.3)),
        len(names) + 1: made.box((1.6, 4.0, -0.2), (2.4, 4.4, 0.2)),
        len(names) + 2: made.box((1.6, 3.6, -0.2), (2.2, 3.9, 0.2)),
    }
    points, faces, shares = [out["points"]], [out["faces"]], np.pad(out["shares"], ((0, 24), (0, 3)))
    for bone, piece in pieces.items():
        faces.append(piece[1] + count)
        points.append(piece[0])
        shares[count : count + 8, bone] = 1.0
        count += 8
    clip = np.tile(np.eye(4), (2, len(names) + 3, 1, 1))
    clip[:, : len(names)] = out["clip.still"]
    ends = np.array([[0.9, 4.0, 0.0], [1.6, 4.2, 0.0], [1.6, 3.8, 0.0]])
    out.update(points=np.vstack(points), faces=np.vstack(faces), shares=shares, bones=np.array([*names, tool.NECK, *tool.HELD]))
    out.update({"heads": np.vstack([out["heads"], ends]), "tails": np.vstack([out["tails"], ends + [0.5, 0.0, 0.0]]), "clip.still": clip})
    return out


class Studied(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.adult, cls.film, cls.shapes = adult(), made.film(), made.shapes()
        cls.before = {"cases": {tool.CASE: {"as": "it was"}}}
        cls.found, cls.net = tool.study(cls.adult, cls.film, cls.shapes, cls.before)
        cls.was = worn.hung(cls.adult, cls.film, cls.shapes)

    def test_the_head_and_jaw_are_left_alone_and_nothing_else(self) -> None:
        free = tool.loose(self.adult)
        self.assertEqual(int((~free).sum()), 16)
        np.testing.assert_allclose(self.net.points[: len(free)][~free], self.was.points[~free], atol=1e-12)
        self.assertGreater(float(np.linalg.norm(self.net.points[: len(free)][free] - self.was.points[free], axis=1).min()), 0.0)
        self.assertEqual(self.found["made"]["triangles"], [len(self.was.faces), 24 + 16 * (len(self.was.faces) - 24)])
        self.assertEqual(self.found["made"]["cut_in_four"], len(self.was.faces) - 24)

    def test_the_belly_is_the_bodys_underside(self) -> None:
        # The two under the belly's box and the one of the body's two whose middle is ahead of the hips; and with the neck past the head, two under it and two under the jaw.
        neck = float(self.adult["heads"][-3][0])
        low = tool.belly(self.was, neck)
        corners = self.was.points[self.was.faces[low]]
        self.assertEqual(int(low.sum()), 3)
        self.assertTrue((np.ptp(corners[:, :, 1], axis=1) < 1e-12).all())
        self.assertEqual(self.found["belly"]["triangles"], [3, 48])
        self.assertEqual(int(tool.belly(self.was, 5.0).sum()), 7)
        self.assertEqual(int(tool.belly(self.was, -5.0).sum()), 0)
        # Skin that a leg holds is not the belly's, wherever it is.
        shares = self.was.shares.copy()
        shares[np.unique(self.was.faces[low])] = np.eye(len(worn.CARRIERS))[worn.CARRIERS.index("thigh.R")]
        self.assertEqual(int(tool.belly(replace(self.was, shares=shares), neck).sum()), 0)

    def test_a_skin_with_no_belly_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "no belly"):
            tool.study({**self.adult, "heads": self.adult["heads"] - [9.0, 0.0, 0.0]}, self.film, self.shapes, self.before)

    def test_a_box_drawn_in_holds_less_and_its_underside_rises(self) -> None:
        one, other = self.found["volume_m3"]
        self.assertLess(other, one)
        self.assertAlmostEqual(other, clear.volume(self.net.points, self.net.faces))
        line = self.found["line"]
        self.assertGreater(line["asked_at"], 10)
        self.assertGreater(line["up_middle_m"], 0.0)
        self.assertGreaterEqual(line["up_most_m"], line["up_middle_m"])

    def test_the_walk_is_the_skin_studys_and_the_same_code_on_the_rounded(self) -> None:
        walk = self.found["walk"]
        self.assertEqual(walk["before"], {"as": "it was"})
        self.assertEqual(walk["after"]["through"]["frames"], made.FRAMES)
        self.assertEqual(set(walk["after"]), {"set_out_m", "outside", "through", "sole", "volume_m3"})
        self.assertAlmostEqual(walk["after"]["set_out_m"], (self.was.hips[0] - self.was.hips[1]) / 2)
        volumes = [clear.volume(skin.skinned(self.net.points, self.net.values, self.was.carried(world, walk["after"]["set_out_m"])), self.net.faces) for world in self.film[f"{worn.WALK}.world"]]
        np.testing.assert_allclose(walk["after"]["volume_m3"], [min(volumes), max(volumes)], atol=1e-9)

    def test_the_farthest_moved_is_named(self) -> None:
        moved = np.linalg.norm(self.net.points[: len(self.was.points)] - self.was.points, axis=1)
        self.assertAlmostEqual(self.found["moved"]["most_m"], float(moved.max()))
        self.assertIn(self.found["moved"]["most_on"], [str(name) for name in self.adult["bones"]])
        self.assertLessEqual(self.found["moved"]["middle_m"], self.found["moved"]["nine_tenths_m"])


class Ran(unittest.TestCase):
    def ran(self, folder: Path, *more: str, adult: dict[str, Any], source: dict[str, Any]) -> str:
        film, shapes = made.film(), made.shapes()
        for name, held in (("adult", adult), ("film", film), ("shapes", shapes)):
            np.savez(folder / f"{name}.npz", **held)
        (folder / "skin.json").write_text(json.dumps({"version": "made", "source": source, "cases": {tool.CASE: {}}}), encoding="utf-8")
        said = io.StringIO()
        paths = [text for name, file in (("adult", "adult.npz"), ("film", "film.npz"), ("shapes", "shapes.npz"), ("skinned", "skin.json"), ("out", "out/round.json"), ("round", "out/round.npz")) for text in (f"--{name}", str(folder / file))]
        with contextlib.redirect_stdout(said):
            tool.main([*paths, "--jobs", "1", *more])
        return said.getvalue()

    def test_it_writes_what_it_finds_agrees_with_it_and_sees_a_change(self) -> None:
        source = {"poses": {"sha256_of_matrices": clear.marked(made.film(), [worn.WALK])}, "adult": {"sha256": "made up"}}
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            self.assertIn("% less", self.ran(folder, adult=adult(), source=source))
            table = json.loads((folder / "out" / "round.json").read_text(encoding="utf-8"))
            self.assertEqual((table["version"], table["source"]["tables"]), (tool.VERSION, {"skin": "made"}))
            with np.load(folder / "out" / "round.npz") as held:
                self.assertEqual((int(held["rounds"]), float(held["tip"]), len(held["faces"])), (tool.ROUNDS, tool.TIP, table["made"]["triangles"][1]))
                self.assertEqual((len(held["points"]), int((~held["free"]).sum())), (table["made"]["points"][1], 16))
            self.assertIn("agrees with", self.ran(folder, "--verify", adult=adult(), source=source))
            table["line"]["up_most_m"] += 0.01
            (folder / "out" / "round.json").write_text(json.dumps(table), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "up_most_m"):
                self.ran(folder, "--verify", adult=adult(), source=source)

    def test_another_walk_or_another_skin_is_refused(self) -> None:
        mark = clear.marked(made.film(), [worn.WALK])
        with tempfile.TemporaryDirectory() as name:
            for source in ({"poses": {"sha256_of_matrices": "other"}, "adult": {"sha256": "made up"}}, {"poses": {"sha256_of_matrices": mark}, "adult": {"sha256": "other"}}):
                with self.assertRaisesRegex(SystemExit, "are not the ones"):
                    self.ran(Path(name), adult=adult(), source=source)

    def test_a_skin_that_comes_out_open_is_refused(self) -> None:
        with mock.patch.object(skin, "unmatched", return_value=1), self.assertRaisesRegex(SystemExit, "closed"):
            tool.study(adult(), made.film(), made.shapes(), {"cases": {tool.CASE: {}}})


if __name__ == "__main__":
    unittest.main()
