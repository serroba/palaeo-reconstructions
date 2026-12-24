"""A belly carried with the femur keeps its volume and its gap from bone.

Every shape here is made up: a straight tube stands for the belly and points
on a cylinder for sampled bone. Nothing is read from the CT study or from
build/, so this runs in about a second. It needs NumPy, SciPy and trimesh
from tools/alligator/requirements.txt and skips without them.
"""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEEDS = ("numpy", "scipy", "trimesh")
READY = all(importlib.util.find_spec(n) for n in NEEDS)
# carry.py imports V6's motion.py, which runs V5's hip.py and V4's wrap.py.
# Those two read these files of the earlier studies, beside the working
# folder, as they load. The functions tested here use none of what the files
# hold, so empty stand-ins in a temporary folder take their place.
STAND_INS = {
    "alligator-v3/metrics.json": '{"joints": [], "angles": []}',
    "alligator-v3/attachments.json": "[]",
    "alligator-v4/anchors.json": "[]",
}


def load_carry():
    path, here = sys.path[:], Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in STAND_INS.items():
            file = Path(tmp, name)
            file.parent.mkdir(exist_ok=True)
            file.write_text(text)
        os.chdir(Path(tmp, "alligator-v4"))
        try:
            sys.path.insert(0, str(ROOT / "tools/alligator_v7"))
            import carry
        finally:
            os.chdir(here)
            # The older studies put their folders first on the path. Their
            # file names repeat, so leave the path as the other tests expect.
            sys.path[:] = path
    return carry


if READY:
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    carry = load_carry()
    N = carry.N
    volume = carry.v5.volume
    STILL = (np.eye(3), np.zeros(3))
    NO_BONE = cKDTree([[500.0, 500.0, 500.0]])

RADIUS = 6.0
START = -35.0
SPACING = 2.0
# Where the made-up bellies end. Both run well past where they stop following.
END = {True: 25.0, False: 85.0}


def belly(short):
    """A straight tube along X, stored as V4 stores a belly.

    Rings of N vertices in YZ planes, femur end first, closed by a fan of
    triangles at each end. Returns vertices, triangles and section positions.
    """
    x = np.arange(START, END[short] + 1, SPACING)
    a = np.arange(N) * (2 * np.pi / N)
    ring = RADIUS * np.c_[0 * a, np.cos(a), np.sin(a)]
    v = (np.c_[x, 0 * x, 0 * x][:, None] + ring).reshape(-1, 3)
    last = N * (len(x) - 1)
    i = np.arange(last)
    j = i + 1 - N * (i % N == N - 1)
    k = np.arange(1, N - 1)
    f = np.vstack(
        [
            np.c_[i, j, i + N],
            np.c_[i + N, j, j + N],
            np.c_[0 * k, k + 1, k],
            np.c_[last + k, last + k + 1, 0 * k + last],
        ]
    )
    return v, f, x


def bone(centre, axis, radius, half, step=0.4):
    """Points about `step` apart on the side of a cylinder `2 * half` long.

    `axis` is a unit vector along X or Z.
    """
    axis = np.asarray(axis, float)
    side = np.cross(axis, [0.0, 1, 0] if axis[0] else [1.0, 0, 0])
    up = np.cross(axis, side)
    a = np.linspace(0, 2 * np.pi, int(2 * np.pi * radius / step), endpoint=False)
    along = np.arange(-half, half + step / 2, step)
    circle = radius * (np.outer(np.cos(a), side) + np.outer(np.sin(a), up))
    return (centre + circle + along[:, None, None] * axis).reshape(-1, 3)


def centres(v):
    return v.reshape(-1, N, 3).mean(1)


def gap(v, points):
    """Least distance from any vertex of a belly to any sampled bone point."""
    return cKDTree(points).query(v)[0].min()


def hip_turn():
    """A femur turned about V5's right hip centre and seated a little off it."""
    turn = Rotation.from_euler("xyz", [10, -15, 20], degrees=True).as_matrix()
    centre = np.array([-44.0, -29.0, -2.0])
    return turn, centre - turn @ centre + [1.0, 0.5, -0.5]


def link(path, girths):
    """A link as V4 stores it: an end, a ring of twelve per girth, an end."""
    a = np.arange(12) * (2 * np.pi / 12)
    circle = np.c_[0 * a, np.cos(a), np.sin(a)]
    rings = [p + g * circle for p, g in zip(path[1:-1], girths, strict=True)]
    return np.vstack([path[0], *rings, path[-1]])


class Carried(unittest.TestCase):
    def assert_volume(self, v, f, target):
        self.assertLess(abs(volume(v, f) / target - 1), 1e-6)

    def assert_clear(self, out, points):
        """Each vertex keeps the margin, less what the last smoothing gives back.

        That pass may return 1.4 % of a section's wanted radius to a ray the
        bone had trimmed, as in V5.
        """
        ring = out.reshape(-1, N, 3)
        widest = np.linalg.norm(ring - ring.mean(1)[:, None], axis=2).max()
        self.assertGreaterEqual(gap(out, points), carry.MARGIN - 0.014 * widest)

    def refused(self, *args):
        with self.assertRaises(ValueError) as caught:
            carry.carried(*args)
        return caught.exception.args[0][0]


@unittest.skipUnless(READY, "needs " + ", ".join(NEEDS))
class CarriedFreeOfBone(Carried):
    def test_an_unmoved_femur_leaves_the_belly_as_it_was(self):
        for short in (True, False):
            with self.subTest(short=short):
                v, f, x = belly(short)
                prism = N / 2 * RADIUS**2 * np.sin(2 * np.pi / N) * (x[-1] - x[0])
                self.assertAlmostEqual(volume(v, f), prism, delta=1e-9 * prism)
                out, pushed = carry.carried(v, f, short, *STILL, NO_BONE, prism)
                np.testing.assert_allclose(out, v, atol=1e-12)
                self.assertEqual(pushed, 0)

    def test_volume_is_kept_when_the_femur_turns_and_shifts(self):
        for short in (True, False):
            with self.subTest(short=short):
                v, f, _ = belly(short)
                target = volume(v, f)
                out, _ = carry.carried(v, f, short, *hip_turn(), NO_BONE, target)
                self.assertGreater(abs(out - v).max(), 5)
                self.assert_volume(out, f, target)

    def test_the_target_is_met_from_a_belly_that_starts_off_it(self):
        for short in (True, False):
            with self.subTest(short=short):
                v, f, x = belly(short)
                target = 1.03 * volume(v, f)
                out, _ = carry.carried(v, f, short, *STILL, NO_BONE, target)
                self.assert_volume(out, f, target)
                # The growth is near the femur. The tail keeps V4's shape.
                tail = np.repeat(x >= carry.REACH[short] + 4, N)
                np.testing.assert_allclose(out[tail], v[tail], atol=1e-12)
                self.assertGreater(abs(out[~tail] - v[~tail]).max(), 0.05)

    def test_the_end_rides_rigidly_with_the_femur(self):
        turn, shift = hip_turn()
        for short in (True, False):
            with self.subTest(short=short):
                v, f, _ = belly(short)
                out, pushed = carry.carried(
                    v, f, short, turn, shift, NO_BONE, volume(v, f)
                )
                end = turn @ centres(v)[0] + shift
                np.testing.assert_allclose(centres(out)[0], end, atol=1e-9)
                self.assertEqual(pushed, 0)

    def test_sections_follow_less_toward_the_tail_and_none_past_the_reach(self):
        for short in (True, False):
            with self.subTest(short=short):
                v, f, x = belly(short)
                out, _ = carry.carried(v, f, short, *hip_turn(), NO_BONE, volume(v, f))
                moved = np.linalg.norm(centres(out) - centres(v), axis=1)
                reach = carry.REACH[short]
                self.assertTrue((moved[x < reach] > 0).all())
                self.assertTrue((np.diff(moved)[x[1:] < reach] < 0).all())
                np.testing.assert_allclose(moved[x >= reach], 0, atol=1e-12)
                # Further on, the outline is V4's too. Sections stay flat.
                tail = np.repeat(x > reach + 15, N)
                np.testing.assert_allclose(out[tail], v[tail], atol=1e-12)
                flat = np.ptp(out.reshape(-1, N, 3)[:, :, 0], axis=1)
                np.testing.assert_allclose(flat, 0, atol=1e-12)

    def test_the_short_belly_stops_following_nearer_the_femur_than_the_long(self):
        moved = {}
        for short in (True, False):
            v, f, x = belly(short)
            out, _ = carry.carried(v, f, short, *hip_turn(), NO_BONE, volume(v, f))
            # 11 mm along lies between where the two stop following.
            at = x == 11
            moved[short] = np.linalg.norm((centres(out) - centres(v))[at])
        self.assertAlmostEqual(moved[True], 0)
        self.assertGreater(moved[False], 0.5)

    def test_a_stretched_belly_thins_and_a_shortened_one_thickens(self):
        for short in (True, False):
            v, f, _ = belly(short)
            target = volume(v, f)
            follows = carry.REACH[short] - START
            for toward_tail in (-8.0, 8.0):
                with self.subTest(short=short, toward_tail=toward_tail):
                    shift = np.array([toward_tail, 0, 0])
                    out, _ = carry.carried(
                        v, f, short, np.eye(3), shift, NO_BONE, target
                    )
                    self.assert_volume(out, f, target)
                    # A tube made longer by some factor holds the same volume
                    # when its radius falls by that factor's square root.
                    longer = 1 - toward_tail / follows
                    girth = np.linalg.norm(out[:N] - out[:N].mean(0), axis=1)
                    np.testing.assert_allclose(
                        girth, RADIUS / np.sqrt(longer), rtol=0.002
                    )

    def test_a_femur_end_driven_too_far_toward_the_tail_is_refused(self):
        for short in (True, False):
            with self.subTest(short=short):
                v, f, _ = belly(short)
                follows = carry.REACH[short] - START
                near = np.array([0.5 * follows, 0, 0])
                carry.carried(v, f, short, np.eye(3), near, NO_BONE, volume(v, f))
                far = np.array([0.7 * follows, 0, 0])
                said = self.refused(v, f, short, np.eye(3), far, NO_BONE, volume(v, f))
                self.assertEqual(said, "sections crowd together")

    def test_a_volume_the_free_sections_cannot_hold_is_refused(self):
        for short in (True, False):
            with self.subTest(short=short):
                v, f, _ = belly(short)
                target = 100 * volume(v, f)
                said = self.refused(v, f, short, *STILL, NO_BONE, target)
                self.assertEqual(said, "volume not recovered")


@unittest.skipUnless(READY, "needs " + ", ".join(NEEDS))
class CarriedPastBone(Carried):
    def beside(self, y):
        """A bone 8 mm thick standing upright beside the belly, centred at `y`."""
        return bone([-21.0, y, 0], [0, 0, 1], 4.0, 15)

    def test_bone_grazing_the_belly_trims_it_to_the_margin(self):
        for short in (True, False):
            with self.subTest(short=short):
                v, f, _ = belly(short)
                target = volume(v, f)
                points = self.beside(8.5)
                self.assertLess(gap(v, points), 0.5)
                out, pushed = carry.carried(
                    v, f, short, *STILL, cKDTree(points), target
                )
                self.assert_clear(out, points)
                self.assert_volume(out, f, target)
                # More than half the outline is left, so the centre stays.
                self.assertEqual(pushed, 0)

    def test_bone_deep_in_the_belly_pushes_its_centre_aside(self):
        for short in (True, False):
            with self.subTest(short=short):
                v, f, _ = belly(short)
                target = volume(v, f)
                points = self.beside(6.0)
                out, pushed = carry.carried(
                    v, f, short, *STILL, cKDTree(points), target
                )
                self.assertGreater(pushed, 1)
                self.assert_clear(out, points)
                self.assert_volume(out, f, target)

    def test_a_belly_carried_onto_bone_clears_it_with_its_volume(self):
        turn, shift = hip_turn()
        for short in (True, False):
            with self.subTest(short=short):
                v, f, _ = belly(short)
                target = volume(v, f)
                free, _ = carry.carried(v, f, short, turn, shift, NO_BONE, target)
                # A bone standing where the carried belly's side would be.
                at = centres(free)[3] + [0, 7.0, 0]
                points = bone(at, [0, 0, 1], 4.0, 15)
                self.assertLess(gap(free, points), 0.5)
                out, _ = carry.carried(
                    v, f, short, turn, shift, cKDTree(points), target
                )
                self.assert_clear(out, points)
                self.assert_volume(out, f, target)

    def test_bone_across_the_centre_line_is_refused(self):
        for short in (True, False):
            with self.subTest(short=short):
                v, f, _ = belly(short)
                tree = cKDTree(self.beside(0.0))
                said = self.refused(v, f, short, *STILL, tree, volume(v, f))
                self.assertEqual(said, "centre within the margin of bone")

    def test_bone_hemming_in_every_free_section_is_refused(self):
        for short in (True, False):
            with self.subTest(short=short):
                v, f, _ = belly(short)
                # A sleeve round the belly, from before its end to past where
                # sections may grow. It leaves each over half its outline.
                stop = carry.REACH[short] + 10
                half = (stop - START) / 2 + 2
                sleeve = bone([stop - half, 0, 0], [1, 0, 0], 4.6, half)
                said = self.refused(v, f, short, *STILL, cKDTree(sleeve), volume(v, f))
                self.assertEqual(said, "volume not recovered")


@unittest.skipUnless(READY, "needs " + ", ".join(NEEDS))
class Links(unittest.TestCase):
    def setUp(self):
        # Rings a fifth, a half and nine tenths of the way along.
        path = np.array([[0.0, 0, 0], [2, 0, 0], [5, 0, 0], [9, 0, 0], [10, 0, 0]])
        self.girths = np.array([0.5, 0.4, 0.3])
        self.shares = np.array([0.2, 0.5, 0.9])
        self.old = link(path, self.girths)
        self.start = np.array([1.0, 2.0, 3.0])
        self.end = np.array([4.0, -6.0, 8.0])

    def rings(self, v):
        return v[1:-1].reshape(-1, 12, 3)

    def test_tendon_ends_on_the_two_points_given(self):
        new = carry.tendon(self.old, self.start, self.end)
        self.assertEqual(new.shape, self.old.shape)
        np.testing.assert_array_equal(new[0], self.start)
        np.testing.assert_array_equal(new[-1], self.end)

    def test_tendon_lays_its_rings_straight_at_the_same_shares(self):
        new = carry.tendon(self.old, self.start, self.end)
        run = self.end - self.start
        along = self.start + self.shares[:, None] * run
        np.testing.assert_allclose(self.rings(new).mean(1), along, atol=1e-12)

    def test_tendon_keeps_each_rings_girth_square_to_its_run(self):
        new = carry.tendon(self.old, self.start, self.end)
        spokes = self.rings(new) - self.rings(new).mean(1)[:, None]
        girth = np.linalg.norm(spokes, axis=2)
        same = np.broadcast_to(self.girths[:, None], girth.shape)
        np.testing.assert_allclose(girth, same, atol=1e-12)
        np.testing.assert_allclose(spokes @ (self.end - self.start), 0, atol=1e-12)

    def test_follow_puts_both_ends_on_their_hosts(self):
        for power in (1, 3):
            with self.subTest(power=power):
                new = carry.follow(self.old, self.start, self.end, power)
                self.assertEqual(new.shape, self.old.shape)
                np.testing.assert_allclose(new[0], self.start, atol=1e-12)
                np.testing.assert_allclose(new[-1], self.end, atol=1e-12)

    def test_follow_leaves_a_link_whose_hosts_have_not_moved(self):
        for power in (1, 3):
            with self.subTest(power=power):
                new = carry.follow(self.old, self.old[0], self.old[-1], power)
                np.testing.assert_allclose(new, self.old, atol=1e-12)

    def test_follow_carries_the_whole_link_when_both_hosts_move_alike(self):
        by = np.array([3.0, -1.0, 2.0])
        new = carry.follow(self.old, self.old[0] + by, self.old[-1] + by)
        np.testing.assert_allclose(new, self.old + by, atol=1e-12)

    def test_follow_moves_each_ring_whole_and_less_toward_the_far_host(self):
        for power in (1, 3):
            with self.subTest(power=power):
                new = carry.follow(self.old, self.start, self.old[-1], power)
                moved = self.rings(new) - self.rings(self.old)
                whole = np.broadcast_to(moved[:, :1], moved.shape)
                np.testing.assert_allclose(moved, whole, atol=1e-12)
                size = np.linalg.norm(moved[:, 0], axis=1)
                first = np.linalg.norm(self.start - self.old[0])
                self.assertTrue((np.diff(np.r_[first, size, 0]) < 0).all())

    def test_a_higher_power_keeps_the_movement_nearer_the_moved_end(self):
        size = {}
        for power in (1, 3):
            new = carry.follow(self.old, self.start, self.old[-1], power)
            size[power] = np.linalg.norm((new - self.old)[1:-1], axis=1)
        self.assertTrue((size[3] < size[1]).all())


@unittest.skipUnless(READY, "needs " + ", ".join(NEEDS))
class SurfaceNormal(unittest.TestCase):
    def test_normal_points_out_of_a_closed_surface(self):
        v, f, _ = belly(True)
        a = np.arange(N) * (2 * np.pi / N)
        out = np.c_[0 * a, np.cos(a), np.sin(a)]
        for ring in (1, 7, 29):
            for spoke in (0, 5, 31):
                normal = carry.normal_at(v, f, ring * N + spoke)
                np.testing.assert_allclose(normal, out[spoke], atol=1e-12)
        # A vertex of the first ring also meets the flat cap at the femur end,
        # so its normal leans toward the head as well as out.
        normal = carry.normal_at(v, f, 5)
        self.assertAlmostEqual(np.linalg.norm(normal), 1)
        self.assertLess(normal[0], -0.1)
        self.assertGreater(normal @ out[5], 0.1)


if __name__ == "__main__":
    unittest.main()
