"""The chicken's skin laid over a made-up animal's outlines, with no scan and no published outline."""

from __future__ import annotations

import hashlib
import io
import sys
import unittest
import zipfile
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_tinamou as bird
import bones_velociraptor as tool
from bodyvolume import estimate
from bones import coat, outlined, tailor


def box(low: Any, high: Any) -> Any:
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)


def grid(low: Any, high: Any) -> Any:
    """Places all over a box and some way outside it."""
    across = [np.linspace(a - 0.2 * (b - a), b + 0.2 * (b - a), 5) for a, b in zip(low, high, strict=True)]
    return np.array([[x, y, z] for x in across[0] for y in across[1] for z in across[2]])


# A made-up chicken as its authors would stand it: ahead is down the third axis, and the wing is held straight out.
CHICKEN = {
    "trunk": ((-15.0, -30.0, -60.0), (15.0, 10.0, 40.0)), "head": ((-5.0, 0.0, -150.0), (5.0, 12.0, -110.0)), "neck": ((-4.0, 0.0, -110.0), (4.0, 10.0, -60.0)),
    "thigh": ((8.0, -40.0, -4.0), (16.0, 0.0, 4.0)), "shank": ((9.0, -90.0, -3.0), (15.0, -40.0, 3.0)), "foot": ((10.0, -120.0, -2.0), (14.0, -90.0, 2.0)),
    "upper arm": ((15.0, 0.0, -50.0), (45.0, 6.0, -44.0)), "forearm": ((45.0, 1.0, -49.0), (75.0, 5.0, -45.0)), "hand": ((75.0, 1.0, -48.0), (95.0, 4.0, -46.0)),
}  # fmt: skip
# The other, as its outlines stand: ahead is up the first axis, and the arm hangs.
OTHER = {
    "Torso": ((-100.0, -120.0, -45.0), (200.0, 30.0, 45.0)), "Head": ((420.0, -30.0, -25.0), (560.0, 30.0, 25.0)), "Neck3": ((215.0, -10.0, -12.0), (280.0, 10.0, 12.0)), "Neck2": ((275.0, -10.0, -12.0), (350.0, 10.0, 12.0)), "Neck1": ((345.0, -10.0, -12.0), (425.0, 10.0, 12.0)),
    "Tail1": ((-300.0, -20.0, -20.0), (-80.0, 20.0, 20.0)), "Tail2": ((-800.0, -8.0, -8.0), (-298.0, 8.0, 8.0)),
    "Thigh": ((-15.0, -140.0, 40.0), (15.0, 0.0, 70.0)), "Shank": ((-12.0, -330.0, 43.0), (12.0, -140.0, 67.0)), "MT": ((-8.0, -430.0, 47.0), (8.0, -330.0, 63.0)),
    "UpperArm": ((190.0, -130.0, 30.0), (204.0, -10.0, 44.0)), "Forearn": ((192.0, -220.0, 32.0), (202.0, -130.0, 42.0)), "Wrist": ((190.0, -280.0, 33.0), (204.0, -220.0, 41.0)),
}  # fmt: skip
FINGERS = [((x - 2.5, -380.0, 30.0), (x + 2.5, -275.0, 44.0)) for x in (203.0, 197.0, 191.0)]
TOES = {"IV": ((-5.0, -540.0, 62.0), (5.0, -425.0, 70.0)), "III": ((-5.0, -560.0, 52.0), (5.0, -425.0, 60.0)), "II": ((-5.0, -500.0, 42.0), (5.0, -425.0, 50.0)), "I": ((-4.0, -440.0, 36.0), (4.0, -410.0, 41.0))}
JOINTS = {"hip": [0.0, 0.0, 55.0], "knee": [0.0, -140.0, 55.0], "ankle": [0.0, -330.0, 55.0], "toe_base": [0.0, -430.0, 55.0], "shoulder": [197.0, -10.0, 37.0], "elbow": [197.0, -130.0, 37.0], "wrist": [197.0, -220.0, 37.0], "finger_tip": [197.0, -380.0, 37.0]}


def fossil() -> tool.Fossil:
    parts = {name: box(*ends) for name, ends in OTHER.items()}
    return tool.Fossil(parts, [box(*one) for one in FINGERS], {name: box(*one) for name, one in TOES.items()}, {name: np.array(at) for name, at in JOINTS.items()}, dict.fromkeys(estimate.REGIONS, 100.0))


def chicken() -> dict[str, Any]:
    return {part: box(*ends) for part, ends in CHICKEN.items()}


def rested() -> dict[str, Any]:
    """Where each bone lay: as it stands, but with the forearm and the hand bent ahead at the elbow."""
    elbow = np.array([45.0, 3.0, -47.0])
    bent = tool.about(1, 90.0)
    lay = tailor.matrix(bent, elbow - bent @ elbow)
    return {part: lay if part in ("forearm", "hand") else np.eye(4) for part in tool.STOOD}


def flip(shift: float) -> Any:
    """What makes a right limb a left one."""
    out = np.diag([-1.0, 1.0, 1.0, 1.0])
    out[0, 3] = shift
    return out


def film(shift: float = 2.0) -> dict[str, Any]:
    """The made-up chicken at one moment, standing as it lay, in the axes of the walk: ahead, up and right. Its left leg is the right one in a mirror that is not quite the wings'."""
    rest = rested()
    ends = {"trunk": ((0.0, 0.0, 0.0), (0.0, 0.0, -50.0)), "neck.1": ((0.0, 5.0, -60.0), (0.0, 5.0, -85.0)), "neck.2": ((0.0, 5.0, -85.0), (0.0, 15.0, -107.0)), "head": ((0.0, 15.0, -107.0), (0.0, 15.0, -147.0))}
    limbs = {"thigh": ((12.0, 0.0, 0.0), (12.0, -40.0, 0.0)), "shank": ((12.0, -40.0, 0.0), (12.0, -90.0, 0.0)), "foot": ((12.0, -90.0, 0.0), (12.0, -120.0, 0.0)), "upper arm": ((15.0, 3.0, -47.0), (45.0, 3.0, -47.0)), "forearm": ((45.0, 3.0, -47.0), (75.0, 3.0, -47.0)), "hand": ((75.0, 3.0, -47.0), (95.0, 3.0, -47.0))}
    boxes = {"trunk": CHICKEN["trunk"], "neck.1": ((-4.0, 0.0, -85.0), (4.0, 10.0, -60.0)), "neck.2": ((-4.0, 5.0, -107.0), (4.0, 15.0, -85.0)), "head": CHICKEN["head"]}
    places = {name: grid(*one) for name, one in boxes.items()}
    for part, one in limbs.items():
        name = f"right.{tool.BONES[part]}"
        ends[name] = tuple(tailor.moved(np.array(one), rest[part]))
        places[name] = tailor.moved(grid(*CHICKEN[part]), rest[part])
    ends["right.RHDIIIa"] = ((12.0, -120.0, 0.0), (12.0, -120.0, -30.0))
    places["right.RHDIIIa"] = grid((10.0, -124.0, -30.0), (14.0, -118.0, 0.0))
    for name in [one for one in ends if one.startswith("right.")]:
        other = flip(0.0 if tool.part_of(name) in tool.ARM else shift)
        ends[name.replace("right.", "left.")] = tuple(tailor.moved(np.array(ends[name]), other))
        places[name.replace("right.", "left.")] = tailor.moved(places[name], other)
    names = list(ends)
    points = np.concatenate([places[name] for name in names])
    whose = np.repeat(np.arange(len(names)), [len(places[name]) for name in names])
    upright = tailor.matrix(tool.AHEAD, np.array([7.0, 130.0, 3.0]))
    return {
        "names": np.array(names), "points": points, "whose": whose, "faces": np.array([[0, 1, 2, 3]]), "shares": np.eye(len(names))[whose], "moves": np.tile(upright, (len(names), 1, 1, 1)),
        "heads": np.array([ends[name][0] for name in names]), "tails": np.array([ends[name][1] for name in names]),
    }  # fmt: skip


def based(made: dict[str, Any], shift: float = 2.0) -> bird.Base:
    names = [str(name) for name in made["names"]]
    return bird.Base(made["points"], made["faces"], made["shares"], names, {}, {name: (made["heads"][n], made["tails"][n]) for n, name in enumerate(names)}, {}, {"fore": flip(0.0), "hind": flip(shift)}, {})


class Words(unittest.TestCase):
    def test_which_part_a_bone_moves(self) -> None:
        said = {"trunk": "trunk", "head": "head", "neck.7": "neck", "left.RFemur": "thigh", "right.RTibiotarsus": "shank", "right.RTarsometatarsus": "foot", "left.RHDIIIa": "toes", "right.RHumerus.twist.3": "upper arm", "right.RForearm.fold": "forearm", "left.RHand": "hand"}
        self.assertEqual({name: tool.part_of(name) for name in said}, said)

    def test_turns(self) -> None:
        np.testing.assert_allclose(tool.about(2, 90.0) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(tool.about(0, 90.0) @ [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], atol=1e-12)
        ways = tool.square(np.array([0.0, 2.0, 0.0]), np.array([5.0, 3.0, 0.0]))
        np.testing.assert_allclose(ways, [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], atol=1e-12)
        np.testing.assert_allclose(tool.turned(np.array([[3.0, 0.0, 0.0]]), tool.about(2, 90.0), np.array([1.0, 0.0, 0.0])), [[1.0, 2.0, 0.0]], atol=1e-12)

    def test_what_is_written_of_every_number(self) -> None:
        self.assertEqual(set(tool.STOOD), set(tool.LIES))


class Reading(unittest.TestCase):
    def test_a_bird_as_it_was_stood(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "Bird.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("Bird/Bones/Femur.obj", "o a\nv 1 2 3\nvn 0 0 1\nv 4 5 6.5\nf 1 2 1\n")
                archive.writestr("Bird/Bones/Neck.obj", "v 7 8 9\n")
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            found = tool.standing(path, "Bird", sha, ("thigh", "neck"))
            self.assertEqual(found["thigh"].tolist(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.5]])
            self.assertEqual(found["neck"].tolist(), [[7.0, 8.0, 9.0]])
            with self.assertRaisesRegex(SystemExit, "not the scan"):
                tool.standing(path, "Bird", "0" * 64, ("thigh",))

    def test_the_outlines(self) -> None:
        text, count = [], 0
        boxes = [(name, [ends]) for name, ends in OTHER.items()] + [("MD", FINGERS[::-1]), ("PD", [TOES[name] for name in ("II", "IV", "I", "III")])]
        quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        for name, some in boxes:
            text.append(f"o {name}")
            for ends in some:
                text += [f"v {x / 1000} {y / 1000} {z / 1000}" for x, y, z in box(*ends)]
                text += ["f " + " ".join(str(count + n + 1) for n in quad) for quad in quads]
                count += 8
        with mock.patch.object(tool.skeleton, "member", return_value="\n".join(text)):
            found = tool.fossil(Path("none"))
        self.assertEqual([round(float(one[:, 0].mean())) for one in found.fingers], [203, 197, 191])
        self.assertEqual({name: round(float(one[:, 2].mean()), 1) for name, one in found.toes.items()}, {"IV": 66.0, "III": 56.0, "II": 46.0, "I": 38.5})
        np.testing.assert_allclose(found.joints["hip"], [0.0, 0.0, 55.0], atol=1e-6)
        np.testing.assert_allclose(np.ptp(found.parts["Torso"], axis=0), [300.0, 150.0, 90.0], atol=1e-6)
        self.assertAlmostEqual(found.hulls["Torso"], 300.0 * 150.0 * 90.0 / 1e6, places=6)
        whole = tool.skeleton.pieces
        with mock.patch.object(tool.skeleton, "member", return_value="\n".join(text)), mock.patch.object(tool.skeleton, "pieces", side_effect=lambda part: whole(part)[:1]), self.assertRaisesRegex(SystemExit, "1 fingers and 1 toes"):
            tool.fossil(Path("none"))

    def test_what_living_animals_say(self) -> None:
        birds = [estimate.Animal(f"b{n}", "bird", {"Head": 2.0, "Tail": 1.0}, {"Head": 2.0 * n, "Tail": 99.0}) for n in range(1, 6)]
        others = [estimate.Animal(f"c{n}", "crocodilian", {"Tail": 1.0}, {"Tail": float(n)}) for n in range(1, 4)] + [estimate.Animal("l", "lepidosaur", {"Tail": 1.0}, {"Tail": 50.0})]
        with mock.patch.object(tool.estimate, "REGIONS", ("Head", "Tail")), mock.patch.object(tool.source, "members", return_value={tool.source.BIRDS: "b", tool.source.OTHERS: "o"}), mock.patch.object(tool.source, "animals", side_effect=lambda text, group=None: birds if text == "b" else others):
            found = tool.factors(Path("none"))
        self.assertEqual(found, {"Head": [2.0, 3.0, 4.0], "Tail": [1.5, 2.0, 2.5]})

    def test_the_rule(self) -> None:
        there = replace(fossil(), hulls={"Head": 2.0, "Thigh": 3.0})
        self.assertEqual(tool.ruled(there, {"Head": [1.0, 2.0, 3.0], "Thigh": [1.0, 1.5, 2.0]}), {"Head": [2.0, 4.0, 6.0], "Thigh": [6.0, 9.0, 12.0], "all": [8.0, 13.0, 18.0]})


class Laying(unittest.TestCase):
    made: dict[str, Any]
    here: tool.Posed
    there: tool.Fossil
    places: dict[str, Any]
    joints: dict[str, Any]
    points: Any
    neck: Any
    told: dict[str, Any]
    whose: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.made, cls.there = film(), fossil()
        cls.here = tool.posed(cls.made, based(cls.made))
        cls.places, cls.joints = tool.put(cls.here, cls.there, rested())
        cls.points, cls.neck, cls.told = tool.dressed(cls.here, cls.there, cls.made, chicken(), rested(), cls.places, cls.joints)
        cls.whose = np.array([str(one) for one in cls.made["names"]])[cls.made["whose"]]

    def test_both_sides_are_alike(self) -> None:
        middle = self.here.hip
        np.testing.assert_allclose(middle, [7.0, 130.0, 4.0], atol=1e-9)
        for bone in ("RFemur", "RHumerus", "RHand", "RHDIIIa"):
            one, other = (self.here.points[self.whose == f"{side}.{bone}"] for side in ("right", "left"))
            np.testing.assert_allclose(other, one * [1.0, 1.0, -1.0] + [0.0, 0.0, 8.0], atol=1e-9)
            one, other = (self.points[self.whose == f"{side}.{bone}"] for side in ("right", "left"))
            np.testing.assert_allclose(other, one * [1.0, 1.0, -1.0], atol=1e-9)

    def test_the_arm_hangs_as_it_was_told_to(self) -> None:
        down, out = np.radians(tool.VELOCIRAPTOR.arm[0]), tool.VELOCIRAPTOR.arm[1]
        upper, lower = (self.joints[b] - self.joints[a] for a, b in (("shoulder", "elbow"), ("elbow", "wrist")))
        want = np.array([-np.cos(down), -np.sin(down), out])
        np.testing.assert_allclose(upper / np.linalg.norm(upper), want / np.linalg.norm(want), atol=1e-9)
        # The elbow was bent square, and stays so.
        self.assertAlmostEqual(float(upper @ lower), 0.0, places=6)
        self.assertGreater(lower[0], 0.0)
        self.assertGreater(lower[2], 0.0)

    def test_the_bones_hang_together_and_keep_their_lengths(self) -> None:
        for chain, names in (((*tool.LEG,), ("hip", "knee", "ankle", "toe_base")), ((*tool.ARM,), ("shoulder", "elbow", "wrist", "finger_tip"))):
            for part, first, last in zip(chain, names, names[1:], strict=False):
                np.testing.assert_allclose(tailor.moved(np.array([JOINTS[first], JOINTS[last]]), self.places[part]), [self.joints[first], self.joints[last]], atol=1e-9)
                self.assertAlmostEqual(float(np.linalg.det(self.places[part][:3, :3])), 1.0)
        np.testing.assert_array_equal(self.places["trunk"], np.eye(4))
        # The leg stands straight here, turned in by what was chosen.
        foot = self.joints["toe_base"] - self.joints["hip"]
        np.testing.assert_allclose(foot, 430.0 * np.array([0.0, -np.cos(np.radians(tool.VELOCIRAPTOR.inwards)), -np.sin(np.radians(tool.VELOCIRAPTOR.inwards))]), atol=1e-6)

    def test_what_is_on_a_bones_hull_comes_to_the_others(self) -> None:
        jobs = {"right.RFemur": ("thigh", "Thigh"), "right.RTibiotarsus": ("shank", "Shank"), "right.RTarsometatarsus": ("foot", "MT"), "right.RHumerus": ("upper arm", "UpperArm"), "right.RForearm": ("forearm", "Forearn"), "right.RHand": ("hand", "Wrist")}
        for bone, (part, name) in jobs.items():
            low, high = (np.array(one) for one in CHICKEN[part])
            share = (grid(low, high) - low) / (high - low)
            here = tailor.moved(self.points[self.whose == bone], np.linalg.inv(self.places[part]))
            low, high = (np.array(one) for one in OTHER[name])
            other = (here - low) / (high - low)
            # In the middle of the bone's length and of its width, where no corner of a box is rounded.
            along = {"thigh": 1, "shank": 1, "foot": 1}.get(part, 0)
            mid = [n for n in range(3) if n != along]
            some = np.isclose(share[:, along], 0.5) & (np.isclose(share[:, mid[0]], 0.5) | np.isclose(share[:, mid[1]], 0.5)) & (share[:, mid] >= 0.0).all(axis=1) & (share[:, mid] <= 1.0).all(axis=1)
            self.assertEqual(int(some.sum()), 5)
            inside = np.sort(np.abs(other[some] - 0.5).max(axis=1))
            np.testing.assert_allclose(inside, np.sort(np.abs(share[some] - 0.5).max(axis=1)), atol=0.02)

    def test_the_wing_keeps_its_leading_edge_ahead(self) -> None:
        # What was ahead of the bird's wing, held out, is ahead of the arm that hangs, before it is posed.
        by = tool.upright("upper arm", rested())
        np.testing.assert_allclose(by[:3, :3] @ [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(by[:3, :3] @ [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(tool.upright("thigh", rested())[:3, :3] @ [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], atol=1e-12)

    def test_the_trunk_goes_from_hull_to_hull(self) -> None:
        trunk = self.points[self.whose == "trunk"]
        # A place on the chicken's back, in its middle, comes to the middle of the other's back.
        share = (grid(*CHICKEN["trunk"]) - CHICKEN["trunk"][0]) / (np.array(CHICKEN["trunk"][1]) - CHICKEN["trunk"][0])
        top = np.flatnonzero(np.isclose(share, [0.5, 1.2, 0.5]).all(axis=1))
        self.assertEqual(len(top), 1)
        self.assertAlmostEqual(trunk[top[0], 0], 50.0, places=6)
        self.assertGreater(trunk[top[0], 1], 30.0)
        self.assertAlmostEqual(trunk[top[0], 2], 0.0, places=6)
        # What is a fifth of its length behind it is drawn in before it is carried.
        last = np.flatnonzero(np.isclose(share, [0.5, 0.5, 1.2]).all(axis=1))
        self.assertAlmostEqual(trunk[last[0], 0], -100.0 - 300.0 * 0.2 * tool.DRAWN[0], places=6)

    def test_the_tail_is_drawn_in(self) -> None:
        room = outlined.roomed(box((0.0, -10.0, -10.0), (100.0, 10.0, 10.0)), 0, (1, 2))
        along, across, over = tool.DRAWN
        there = tool.drawn_in(np.array([[5.0, 8.0, 8.0], [-over / 2, 8.0, 4.0], [-2 * over, 8.0, 4.0]]), room)
        half = 0.5 * (1.0 + across)
        np.testing.assert_allclose(there, [[5.0, 8.0, 8.0], [-along * over / 2, 8.0 * half, 4.0 * half], [-2 * along * over, 8.0 * across, 4.0 * across]])

    def test_the_neck(self) -> None:
        own, other, times = tool.necks(self.here, self.there)
        begins = 0.5 * (200.0 + 215.0)
        self.assertAlmostEqual(own.long, 25.0 + np.hypot(10.0, 22.0), delta=0.4)
        self.assertAlmostEqual(other.long, 420.0 - begins, delta=1.0)
        self.assertAlmostEqual(times, (420.0 - begins) / own.long)
        np.testing.assert_allclose(other.at[0], [begins, 0.0, 0.0], atol=1e-6)
        # By room along it: 20 by 24 against 10 by 8, with the pieces' overlaps counted in.
        self.assertAlmostEqual(tool.girth(chicken()["neck"], self.there), np.sqrt(480.0 * 220.0 / 210.0 / 80.0))
        self.assertEqual(self.told["neck"], [times, tool.girth(chicken()["neck"], self.there)])
        # It is made as wide as that and not as long, and the middle of each of its bones stays on its line.
        for n in (1, 2):
            skin = self.points[self.whose == f"neck.{n}"]
            self.assertAlmostEqual(float(np.ptp(skin[:, 2])), 1.4 * 8.0 * self.told["neck"][1], places=6)
            self.assertLess(np.linalg.norm(other.at - skin[62], axis=1).min(), 1.5)

    def test_how_much_longer_and_wider(self) -> None:
        self.assertEqual(list(self.told), [*tool.VELOCIRAPTOR.outlines, "neck"])
        np.testing.assert_allclose(self.told["thigh"], [3.5, 30.0 / 8.0], rtol=1e-6)
        np.testing.assert_allclose(self.told["trunk"][0], 3.0)

    def test_what_is_behind_the_hips_is_not_the_trunk(self) -> None:
        birds = chicken()
        birds["trunk"] = np.concatenate([birds["trunk"], box((-15.0, -30.0, 40.0), (15.0, 10.0, 50.0)), box((-3.0, 0.0, 60.0), (3.0, 5.0, 90.0))])
        mine, _ = tool.rooms_of(birds, self.there)["trunk"]
        self.assertAlmostEqual(mine.long, 110.0)
        self.assertAlmostEqual(mine.low, -50.0)


class Parts(unittest.TestCase):
    made: dict[str, Any]
    bare: dict[str, Any]
    there: tool.Fossil
    joints: dict[str, Any]
    places: dict[str, Any]
    neck: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.there, one = fossil(), film()
        here = tool.posed(one, based(one))
        cls.places, cls.joints = tool.put(here, cls.there, rested())
        cls.neck = tool.necks(here, cls.there)[1]
        cls.made, cls.bare = tool.pieces_of(cls.there, cls.places, cls.joints, cls.neck, 2.25)

    def test_what_is_made(self) -> None:
        limbs = ["palm", "finger1", "finger2", "finger3", "toeIV", "toeIII", "toeII", "toeI"]
        self.assertEqual(sorted(self.made), sorted(["hips", "tail1", "tail2", "root", "head", *(f"{side}.{name}" for side in ("left", "right") for name in limbs)]))
        self.assertEqual({name for name, (_, _, kind) in self.made.items() if kind == "guessed"}, {"tail1", "tail2", "root"})
        self.assertEqual({kind for _, _, kind in self.made.values()}, {"outline", "guessed"})
        for name, (points, faces, _) in self.made.items():
            self.assertGreater(coat.volume(points, faces), 0.0, name)
        for name in limbs:
            np.testing.assert_allclose(self.made[f"left.{name}"][0], self.made[f"right.{name}"][0] * [1.0, 1.0, -1.0])

    def test_every_outline_is_kept(self) -> None:
        self.assertEqual(set(self.bare), {"Torso", "Tail1", "Tail2", "Head", "Thigh", "Shank", "MT", "UpperArm", "Forearn", "Wrist", "finger1", "finger2", "finger3", "toeIV", "toeIII", "toeII", "toeI"})
        np.testing.assert_array_equal(self.bare["Torso"], self.there.parts["Torso"])
        np.testing.assert_allclose(self.bare["Shank"], tailor.moved(self.there.parts["Shank"], self.places["shank"]))

    def test_the_toes(self) -> None:
        for name in ("IV", "III"):
            toe = self.bare[f"toe{name}"]
            self.assertAlmostEqual(float(np.ptp(toe[:, 1])), 10.0, places=6)
            self.assertGreater(toe[:, 0].max(), self.joints["toe_base"][0] + 90.0)
        # The second is held up, and the fourth is turned out from the third.
        up = self.bare["toeII"]
        self.assertGreater(up[:, 1].max() - self.joints["toe_base"][1], 75.0 * np.sin(np.radians(tool.VELOCIRAPTOR.toes["II"][1])) - 10.0)
        fourth = self.bare["toeIV"]
        ahead, behind = (fourth[some, 2].mean() for some in (fourth[:, 0] > np.median(fourth[:, 0]), fourth[:, 0] < np.median(fourth[:, 0])))
        self.assertAlmostEqual(float(ahead - behind), 115.0 * np.sin(np.radians(tool.VELOCIRAPTOR.toes["IV"][0])), delta=1.5)

    def test_the_fingers_are_spread_and_bent(self) -> None:
        straight = [tailor.moved(self.bare[f"finger{n}"], np.linalg.inv(self.places["hand"])) for n in (1, 2, 3)]
        tips = [one[one[:, 1] < one[:, 1].min() + 8.0].mean(axis=0) for one in straight]
        # The first goes ahead and the third back, and all go in towards the body, which is where the palm is.
        self.assertGreater(tips[0][0] - 203.0, 20.0)
        self.assertAlmostEqual(tips[1][0], 197.0, delta=3.0)
        self.assertLess(tips[2][0] - 191.0, -12.0)
        for tip in tips:
            self.assertLess(tip[2], 37.0 - 15.0)

    def test_the_head_is_at_the_end_of_the_neck(self) -> None:
        head = self.bare["Head"]
        self.assertAlmostEqual(float(np.ptp(head[:, 2])), 50.0)
        self.assertLess(np.linalg.norm(head - self.neck.at[-1], axis=1).min(), 45.0)
        snout, back = (head[some, 1].mean() for some in (head[:, 0] > head[:, 0].mean(), head[:, 0] < head[:, 0].mean()))
        self.assertAlmostEqual(float(snout - back), -140.0 * np.sin(np.radians(tool.VELOCIRAPTOR.nose)), places=6)

    def test_the_tail_and_what_fills_the_corner(self) -> None:
        tail = self.made["tail1"][0]
        self.assertAlmostEqual(float(np.ptp(tail[:, 1])), 1.5 * 40.0 + 2.0 * tool.VELOCIRAPTOR.over, delta=0.1)
        root = self.made["root"][0]
        self.assertAlmostEqual(root[:, 0].max(), max(tool.VELOCIRAPTOR.hips), places=6)
        self.assertAlmostEqual(root[:, 0].min(), min(tool.VELOCIRAPTOR.roots), places=6)
        hips = self.made["hips"][0]
        self.assertAlmostEqual(hips[:, 0].max(), tool.VELOCIRAPTOR.rear[1] + tool.VELOCIRAPTOR.over, delta=0.1)
        self.assertAlmostEqual(hips[:, 0].min(), -100.0 - tool.VELOCIRAPTOR.over, delta=0.1)

    def test_how_much_flesh(self) -> None:
        factor = {name: [1.0, 1.5, 2.0] for name in estimate.REGIONS}
        found = tool.fleshed(tool.VELOCIRAPTOR, self.made, self.bare, factor)
        self.assertEqual(list(found), ["Head", "Tail", "Hand", "Pes"])
        self.assertEqual({one[1] for one in found.values()}, {1.5})
        want = coat.volume(*self.made["head"][:2]) / (140.0 * 60.0 * 50.0)
        self.assertAlmostEqual(found["Head"][0], want, places=6)
        both = [coat.volume(*self.made[name][:2]) for name in ("tail1", "tail2")]
        self.assertAlmostEqual(found["Tail"][0], sum(both) / (220.0 * 40.0 * 40.0 + 502.0 * 16.0 * 16.0), places=6)


class Trial(unittest.TestCase):
    """A bird that is the chicken again, and one twice as large, lying otherwise."""

    base: bird.Base
    rest: dict[str, Any]
    rooms: dict[str, Any]
    necks: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = based(film(0.0), 0.0)
        cls.rest = {part: cls.by(part) for part in tool.STOOD}
        cls.rooms = {part: outlined.roomed(one, *tool.LIES[part]) for part, one in chicken().items() if part in tool.STOOD}
        cls.necks = np.tile(np.eye(4), (len(cls.base.names), 1, 1))

    @staticmethod
    def by(part: str) -> Any:
        return rested()[part]

    def test_on_itself_nothing_moves(self) -> None:
        over = {part: (lambda points, room=room: outlined.carried(points, room, room)) for part, room in self.rooms.items()}
        # The one leg that was scanned is the left one, and the one wing the right.
        across = flip(0.0)
        lies = {part: across @ by if part in tool.LEG else by for part, by in self.rest.items()}
        np.testing.assert_allclose(tool.worn(self.base, self.rest, lies, self.necks, across, over), self.base.points, atol=1e-6)

    def test_on_a_larger_one_that_lies_otherwise(self) -> None:
        lies = {part: tailor.matrix(tool.about(1, 30.0 * n), np.array([10.0 * n, 0.0, 5.0])) for n, part in enumerate(tool.STOOD)}
        across, base, made = flip(40.0), based(film()), film()
        necks = self.necks.copy()
        necks[:, 1, 3] = 9.0
        twice = {part: (lambda points: 2.0 * points) for part in tool.STOOD}
        there = tool.worn(base, self.rest, lies, necks, across, twice)
        whose = np.array(base.names)[made["whose"]]
        stood = {part: grid(*CHICKEN[part]) for part in tool.STOOD}
        for name, part, mirrored in (("trunk", "trunk", False), ("head", "head", False), ("left.RFemur", "thigh", False), ("right.RFemur", "thigh", True), ("right.RForearm", "forearm", False), ("left.RForearm", "forearm", True)):
            want = tailor.moved(2.0 * stood[part], lies[part])
            np.testing.assert_allclose(there[whose == name], tailor.moved(want, across) if mirrored else want, atol=1e-6, err_msg=name)
        np.testing.assert_allclose(there[whose == "neck.1"], base.points[whose == "neck.1"] + [0.0, 9.0, 0.0])
        # The toes go with the foot.
        toes = tailor.moved(2.0 * tailor.moved(base.points[whose == "left.RHDIIIa"], flip(2.0)), lies["foot"])
        np.testing.assert_allclose(there[whose == "left.RHDIIIa"], toes, atol=1e-6)
        # A place that two bones have a share in goes between where they say.
        trunk, head = (base.names.index(one) for one in ("trunk", "head"))
        whole = [np.eye(len(base.names))[np.full(len(base.points), n)] for n in (trunk, head)]
        one, other, both = (tool.worn(replace(base, shares=shares), self.rest, lies, necks, across, twice) for shares in (*whole, 0.25 * whole[0] + 0.75 * whole[1]))
        np.testing.assert_allclose(both, 0.25 * one + 0.75 * other, atol=1e-6)

    def test_how_wide_the_neck_is(self) -> None:
        neck = chicken()["neck"]
        self.assertAlmostEqual(tool.narrower(neck, neck * [0.5, 0.5, 3.0]), 0.5)
        self.assertAlmostEqual(tool.narrower(neck, neck * [1.0, 4.0, 1.0]), 2.0)


class Measured(unittest.TestCase):
    def test_a_made_up_skin(self) -> None:
        points = box((0.0, -100.0, -50.0), (200.0, 100.0, 50.0))
        quads = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        toe = box((60.0, -95.0, -10.0), (160.0, -90.0, 10.0))
        bones = np.concatenate([toe, [[100.0, 110.0, 0.0], [100.0, 0.0, 0.0]]])
        joined = {"points": points, "faces": quads, "names": np.array(["carried", "head", "tail1"]), "of": np.array([1, 1, 1, 1, 0, 0, 0, 0]), "moved": np.array([0.5, 3.0]), "let": np.array([0.1, 2.0])}
        kept = {"pieces": np.array(["carried", "head", "tail1"]), "kinds": np.array(["carried", "outline", "guessed"]), "bones.points": bones, "bones.whose": np.array(["toeIII"] * 8 + ["Torso"] * 2), "joints.hip": np.array([100.0, 60.0, 40.0])}
        # Half a litre of tail, its middle 300 mm behind that of the whole.
        for name, room in (("tail1", box((-250.0, -25.0, -25.0), (-150.0, 25.0, 25.0))), ("tail2", box((-250.0, -25.0, -25.0), (-150.0, 25.0, 25.0)))):
            kept |= {f"{name}.points": room, f"{name}.faces": coat.halved(quads)}
        with mock.patch.object(bird, "off", side_effect=lambda some, *_: np.where(some[:, 1] > 100.0, -(some[:, 1] - 100.0), 5.0)):
            found = tool.measured(joined, kept, {"Head": [1.0, 2.0, 3.0], "Tail": [1.0, 4.0, 5.0]}, fossil())
        one = found["skin"]
        self.assertAlmostEqual(one["litres"], 4.0)
        np.testing.assert_allclose(one["centre"], [100.0, 0.0, 0.0], atol=1e-9)
        self.assertEqual((one["base"], one["tip"], one["ground"], one["long"], one["high"], one["hip"]), (60.0, 160.0, -100.0, 200.0, 200.0, 160.0))
        self.assertAlmostEqual(one["under"], 0.4)
        self.assertEqual((one["moved"], one["let"], one["corners"]), ([0.5, 3.0], [0.1, 2.0], 8))
        # The end at nought is all the head's, and of each side one triangle has two of its corners there.
        self.assertAlmostEqual(one["kinds"]["outline"] + one["kinds"]["carried"], 1.0)
        self.assertAlmostEqual(one["kinds"]["outline"], 0.5)
        self.assertEqual(one["kinds"]["guessed"], 0.0)
        np.testing.assert_allclose(found["out"], [10.0, 10.0])
        self.assertEqual(found["rule"]["all"], [200.0, 600.0, 800.0])
        # Half of four times is twice, so bare it holds half as much, and whole twice.
        for name, more in (("none", -0.25), ("whole", 0.5)):
            ahead = (4.0 * 100.0 - more * 200.0) / (4.0 + more)
            self.assertAlmostEqual(found["tails"][name], (ahead - 60.0) / 100.0)


class Back(unittest.TestCase):
    def test_a_bone_is_found_where_it_lay(self) -> None:
        # A bent bone with nothing alike about its two ends.
        draw = np.random.default_rng(3)
        along = np.sort(draw.uniform(0.0, 80.0, 4000))
        turn = draw.uniform(0.0, 2.0 * np.pi, 4000)
        wide = 4.0 + 5.0 * (along / 80.0) ** 4 + 2.0 * (along < 8.0)
        bone = np.column_stack([wide * np.cos(turn) + 0.004 * (along - 40.0) ** 2, -along, 1.4 * wide * np.sin(turn) + 0.06 * along])
        by = tailor.matrix(coat.about(np.array([0.6, 0.0, 0.8]), 50.0), np.array([30.0, -20.0, 9.0]))
        made = film()
        base = replace(based(made), bones={"right.RFemur": tailor.moved(bone, by)})
        found, off = tool.back(base, {"thigh": bone})
        np.testing.assert_allclose(tailor.moved(bone, found["thigh"]), tailor.moved(bone, by), atol=0.1)
        self.assertAlmostEqual(float(np.linalg.det(found["thigh"][:3, :3])), 1.0)
        self.assertLess(off["thigh"], 0.1)
        # One that lay a little larger is not stretched, and its middle stays the middle.
        middle = bone.mean(axis=0)
        found, _ = tool.back(replace(base, bones={"right.RFemur": tailor.moved(middle + 1.04 * (bone - middle), by)}), {"thigh": bone})
        np.testing.assert_allclose(tailor.moved(middle[None], found["thigh"]), tailor.moved(middle[None], by), atol=0.1)
        self.assertAlmostEqual(float(np.linalg.det(found["thigh"][:3, :3])), 1.0)


class Refusals(unittest.TestCase):
    def test_what_is_missing(self) -> None:
        given = ["--chicken", "c", "--theropods", "t", "--volumes", "v"]
        with TemporaryDirectory() as folder, mock.patch.object(bird, "based", return_value=None):
            pieces, skin = Path(folder) / "pieces.npz", Path(folder) / "skin.npz"
            more = [*given, "--pieces", str(pieces), "--skin", str(skin)]
            with self.assertRaisesRegex(SystemExit, "pieces.npz is missing. Make it with --lay"):
                tool.main(more)
            pieces.write_bytes(b"")
            with self.assertRaisesRegex(SystemExit, "skin.npz is missing"):
                tool.main(more)
            skin.write_bytes(b"")
            with self.assertRaisesRegex(SystemExit, "--tinamou is needed"):
                tool.main(more)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            tool.main(["--chicken", "c"])


if __name__ == "__main__":
    unittest.main()
