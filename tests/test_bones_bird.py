"""Tests for reading an older OpenSim file and asking the pose rule of a bird's two legs, on a made-up bird whose every number is known."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bones_bird as bird
from bones import legs, osim, recorded, simm
from bones.simm import Array
from scipy.spatial.transform import Rotation

SQUARE = "v 0 0 0\nv 0.01 0 0\nv 0.01 0.02 0\nv 0 0.02 0\nf 1 2 3 4\n"
# The left leg's bones begin a little farther on, and every bone is drawn three times as long as its file has it.
LEFT = SQUARE.replace("v 0 ", "v 0.003 ")
LONG = 3.0
SLIDES = ("Pelvis_tx", "Pelvis_ty", "Pelvis_tz")
BODY = ("Pelvis_yaw", "Pelvis_pitch", "Pelvis_roll")
KINDS = ("extension", "abduction", "rotation")
# The joint's name, the body before it, the body it moves, the frame in the first, and how far the joint's centre is from the second's own place.
LEG = (
    ("hip", "Body", "thigh", (0.001, 0.02, 0.002), (math.pi / 2, 0.0, math.pi / 2), 0.0),
    ("knee", "thigh", "crus", (-0.05, 0.0, 0.0), (math.pi, -0.25, 0.0), 0.005),
    ("ankle", "crus", "pes", (-0.07, 0.0, 0.0), (-math.pi, -0.03, 0.0), 0.004),
    ("MTP_joint", "pes", "digits", (-0.045, 0.0, 0.0), (0.0, 0.06, math.pi / 2), 0.0035),
)
RANGES = {"hip": ((-1.5, 0.1), (-0.1, 0.5), (-0.3, 0.5)), "knee": ((-2.4, 0.0), (-0.5, 0.5), (-0.5, 0.5)), "ankle": ((-2.3, 0.0), (-0.5, 0.5), (-0.5, 0.5)), "MTP_joint": ((0.0, 3.0),)}
FILES = {"thigh": ("Femur.obj",), "crus": ("TBT_fibula.obj",), "pes": ("TMT.obj",), "digits": tuple(f"Digit_{digit}.obj" for digit in bird.DIGITS)}
MASS = {"Body": 0.4, "thigh": 0.03, "crus": 0.02, "pes": 0.004, "digits": 0.002}


def words(numbers: Any) -> str:
    return " ".join(repr(float(one)) for one in numbers)


def names(own: str, joint: str) -> tuple[str, ...]:
    return (f"{own}_MTP_angle",) if joint == "MTP_joint" else tuple(f"{own}_{joint}_{kind}" for kind in KINDS)


def jointed(name: str, before: str, slide: Any, turn: Any, off: float, reads: Any, ranges: Any, turned: Any, slid: Any, slides: Any = ((1, 0, 0), (0, 1, 0), (0, 0, 1))) -> str:
    """A joint as an older file keeps it, inside the body it moves."""
    told = "".join(f"<Coordinate name='{one}'><default_value>{0.2 if one.endswith('hip_abduction') else 0}</default_value><range>{words(ends)}</range><locked>false</locked></Coordinate>" for one, ends in zip([*reads, *slid], ranges, strict=True))
    axes = ""
    for k, axis in enumerate(turned):
        inside = "<LinearFunction><coefficients>1 0</coefficients></LinearFunction>" if k < len(reads) else "<Constant><value>0</value></Constant>"
        axes += f"<TransformAxis name='rotation{k + 1}'><coordinates>{reads[k] if k < len(reads) else ''}</coordinates><axis>{words(axis)}</axis><function>{inside}</function></TransformAxis>"
    for k, axis in enumerate(slides):
        inside = "<LinearFunction><coefficients>1 0</coefficients></LinearFunction>" if slid else "<MultiplierFunction><function><Constant><value>0</value></Constant></function><scale>1</scale></MultiplierFunction>"
        axes += f"<TransformAxis name='translation{k + 1}'><coordinates>{slid[k] if slid else ''}</coordinates><axis>{words(axis)}</axis><function>{inside}</function></TransformAxis>"
    return (
        f"<Joint><CustomJoint name='{name}'><parent_body>{before}</parent_body><location_in_parent>{words(slide)}</location_in_parent><orientation_in_parent>{words(turn)}</orientation_in_parent>"
        f"<location>{off} 0 0</location><orientation>0 0 0</orientation><CoordinateSet><objects>{told}</objects></CoordinateSet><reverse>false</reverse><SpatialTransform>{axes}</SpatialTransform></CustomJoint></Joint>"
    )


def bodied(name: str, mass: float, files: Any, joint: str) -> str:
    drawn = "".join(f"<DisplayGeometry><geometry_file>{file}</geometry_file><transform>0 0 0 0 0 0</transform><scale_factors>1 2 1</scale_factors></DisplayGeometry>" for file in files)
    return f"<Body name='{name}'><mass>{mass}</mass><mass_center>0 0 0</mass_center>{joint}<VisibleObject><GeometrySet><objects>{drawn}</objects></GeometrySet><scale_factors>{LONG} 0.5 1</scale_factors><transform>-0 0 -0 0 0 0</transform></VisibleObject></Body>"


def written() -> str:
    """The made-up bird as an OpenSim file of the older layout."""
    turns = ((0, 0, 1), (0, 1, 0), (1, 0, 0))
    wide = [(-9.0, 9.0)] * 6
    bodies = "<Body name='ground'><mass>0</mass><mass_center>0 0 0</mass_center><Joint/><VisibleObject><GeometrySet><objects><DisplayGeometry><geometry_file>plate.obj</geometry_file><transform>1 0 0 0 0 0</transform><scale_factors>1 1 1</scale_factors></DisplayGeometry></objects></GeometrySet><scale_factors>1 1 1</scale_factors><transform>0 0 0 0 0 0</transform></VisibleObject></Body>"
    bodies += bodied("Body", MASS["Body"], ("Pelvis.obj", "Head_neck.obj", "Trunk_wings.obj"), jointed("Body_to_ground", "ground", (0, 0, 0), (-math.pi / 2, 0, 0), 0.0, BODY, wide, turns, SLIDES, ((1, 0, 0), (0, 0, 1), (0, -1, 0))))
    for word, way in (("Left", -1), ("Right", 1)):
        own = word[0]
        for joint, before, behind, slide, turn, off in LEG:
            reads = names(own, joint)
            axes = ((0, 0, 1), (0, -way, 0), (-way, 0, 0)) if len(reads) == 3 else turns
            at = (slide[0], way * slide[1], slide[2]) if joint == "hip" else slide
            bodies += bodied(f"{word}_{behind}", MASS[behind], [f"{own}_{file}" for file in FILES[behind]], jointed(f"{word}_{joint}", before if before == "Body" else f"{word}_{before}", at, (turn[0], way * turn[1], turn[2]), off, reads, RANGES[joint], axes, ()))
    return f"<?xml version='1.0'?><OpenSimDocument Version='30000'><Model name='made up'><BodySet><objects>{bodies}</objects></BodySet><ForceSet><HuntCrossleyForce::ContactParametersSet name='x'><objects/></HuntCrossleyForce::ContactParametersSet></ForceSet></Model></OpenSimDocument>"


def by_hand(values: dict[str, float]) -> dict[str, Array]:
    """Where each body lies, by SciPy's own turns and none of the reader's."""

    def frame(turn: Array, slide: Any = (0.0, 0.0, 0.0)) -> Array:
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = turn, slide
        return out

    x, y, z = (values[one] for one in SLIDES)
    # The slides run along the ground's own axes, whichever way the file tells them.
    world = {"Body": frame(np.eye(3), (x, y, z)) @ frame(Rotation.from_euler("X", -math.pi / 2).as_matrix()) @ frame(Rotation.from_euler("ZYX", [values[one] for one in BODY], degrees=True).as_matrix())}
    for word, way in (("Left", -1), ("Right", 1)):
        for joint, before, behind, slide, turn, off in LEG:
            told = [values[one] for one in names(word[0], joint)]
            turns = Rotation.from_euler("ZYX", [told[0], -way * told[1], -way * told[2]] if len(told) == 3 else [told[0], 0.0, 0.0], degrees=True).as_matrix()
            at = (slide[0], way * slide[1], slide[2]) if joint == "hip" else slide
            place = world[before if before == "Body" else f"{word}_{before}"] @ frame(Rotation.from_euler("XYZ", (turn[0], way * turn[1], turn[2])).as_matrix(), at) @ frame(turns)
            world[f"{word}_{joint}"] = place
            world[f"{word}_{behind}"] = place @ frame(np.eye(3), (-off, 0.0, 0.0))
    return world


COLUMNS = (*BODY, *SLIDES, *(one for own in "LR" for joint, *_ in LEG for one in names(own, joint)))


def stepped(count: int, off: float, late: float = 0.0) -> Array:
    """A made-up stride: the body carried ahead, which is along its own backward axis, and each leg swung, the left one later than the right."""
    along = np.linspace(0.0, 1.0, count)
    out = {"Pelvis_yaw": 4.0 * along - 2.0, "Pelvis_pitch": 12.0 + 3.0 * along, "Pelvis_roll": 2.0 * along, "Pelvis_tx": -0.2 * along, "Pelvis_ty": 0.135 + 0.0 * along, "Pelvis_tz": 0.01 * along}
    for own, behind in (("L", late), ("R", 0.0)):
        t = along + behind
        out.update({f"{own}_hip_extension": -45.0 + 14.0 * np.cos(6 * t) + off, f"{own}_hip_abduction": 9.0 + 4.0 * np.sin(5 * t), f"{own}_hip_rotation": 8.0 + 4.0 * np.cos(4 * t + off)})
        out.update({f"{own}_knee_extension": -80.0 + 25.0 * np.sin(6 * t) - off, f"{own}_knee_abduction": -5.0 + 3.0 * np.sin(3 * t), f"{own}_knee_rotation": 6.0 * np.cos(5 * t)})
        out.update({f"{own}_ankle_extension": -60.0 + 25.0 * np.cos(5 * t) + off, f"{own}_ankle_abduction": 4.0 * np.sin(4 * t), f"{own}_ankle_rotation": 5.0 * np.cos(3 * t)})
        out[f"{own}_MTP_angle"] = 70.0 + 20.0 * np.sin(5 * t)
    return np.stack([np.broadcast_to(out[name], along.shape) for name in COLUMNS], axis=1)


def motion(rows: Array) -> str:
    lines = ["name made\\up.mot", f"datacolumns {len(COLUMNS) + 1}", f"datarows {len(rows)}", "range 0.0 1.0", "endheader", "\t".join(["time", *COLUMNS])]
    return "\r\n".join(lines + ["\t ".join(repr(float(one)) for one in (0.05 * k, *row)) for k, row in enumerate(rows)]) + "\r\n"


# When each foot carries weight, as rows from and to.
DOWN = {"walk": {"R": (0, 8), "L": (4, 12)}, "run": {"R": (3, 9), "L": (0, 5)}}


def forced(gait: str, rows: Array, off: float = 0.0) -> str:
    """The forces: each foot pressing at the first corner of its first toe, or so far beside it."""
    told = [f"{own}_ground_force_{what}" for own in "LR" for what in ("vy", "px", "py", "pz")]
    lines = ["Forces\t\t", "version=1\t\t", "inDegrees=yes\t\t", "endheader\t\t", "\t".join(["time", *told])]
    for k, row in enumerate(rows):
        world, out = by_hand(dict(zip(COLUMNS, row, strict=True))), [0.05 * k]
        for own, word in (("L", "Left"), ("R", "Right")):
            first, last = DOWN[gait][own]
            at = (world[f"{word}_digits"] @ [0.003 * LONG if own == "L" else 0.0, 0.0, 0.0, 1.0])[:3]
            # A foot in the air may still brush the ground, with less than a twentieth of the bird's weight.
            out += [4.0 if first <= k < last else 0.2, at[0] + off, 0.0, at[2]]
        lines.append("\t".join(repr(float(one)) for one in out))
    return "\n".join(lines) + "\n"


STRIDES = {"walk": stepped(14, 0.0, 0.3), "run": stepped(12, 6.0, 0.2)}


def archived(path: Path, off: float = 0.0) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(bird.MODEL, written())
        for gait, told in bird.GAITS.items():
            archive.writestr(told.motion, motion(STRIDES[gait]))
            archive.writestr(told.forces, forced(gait, STRIDES[gait], off))
        for file in ("Pelvis.obj", "Head_neck.obj", "Trunk_wings.obj", *(f"{own}_{file}" for own in "LR" for files in FILES.values() for file in files)):
            archive.writestr(f"geometry/{file}", LEFT if file.startswith("L_") else SQUARE)


def values(gait: str, k: int) -> dict[str, float]:
    return dict(zip(COLUMNS, (float(v) for v in STRIDES[gait][k]), strict=True))


class Layout(unittest.TestCase):
    def test_every_body_lies_where_it_does_by_hand(self) -> None:
        read = osim.read(written())
        told = values("walk", 5)
        world, hand = simm.placed(legs.wide(read.model), told), by_hand(told)
        for word in ("Left", "Right"):
            for joint, _, behind, *_, off in LEG:
                np.testing.assert_allclose(world[f"{word}_{behind}"], hand[f"{word}_{behind}"], atol=1e-12)
                self.assertEqual(f"{word}_{joint}{osim.IN}" in world, off > 0)
                if off:
                    np.testing.assert_allclose(world[f"{word}_{joint}{osim.IN}"], hand[f"{word}_{joint}"], atol=1e-12)
        np.testing.assert_allclose(world["Body"], hand["Body"], atol=1e-12)

    def test_what_else_the_older_layout_tells(self) -> None:
        read = osim.read(written().encode())
        self.assertNotIn("ground", read.drawn)
        self.assertEqual(read.model.segments["ground"].mass, 0.0)
        self.assertEqual(read.model.segments["Right_crus"].mass, 0.02)
        self.assertEqual(read.drawn["Left_pes"], (osim.Drawn("L_TMT.obj", (LONG, 1.0, 1.0)),))
        self.assertAlmostEqual(read.model.coordinates["R_knee_extension"].low, math.degrees(-2.4))
        self.assertAlmostEqual(read.model.coordinates["R_hip_abduction"].default, math.degrees(0.2))
        self.assertEqual(read.markers, {})

    def test_what_is_not_read_is_refused(self) -> None:
        text = written()
        for was, now, says in (
            ("<reverse>false<", "<reverse>true<", "in reverse"),
            ("<transform>0 0 0 0 0 0</transform><scale_factors>1 2 1<", "<transform>0 0 0 0 0.1 0</transform><scale_factors>1 2 1<", "set off from Body"),
            ("<transform>-0 0 -0 0 0 0</transform>", "<transform>0 0 1 0 0 0</transform>", "set off from Body"),
            ("<Joint>", "<Hinge>", "no joint is found"),
            ("CustomJoint", "WeldJoint", "a WeldJoint"),
            ("<axis>0.0 -1.0 0.0</axis><function><LinearFunction>", "<axis>0.0 -0.8 0.6</axis><function><LinearFunction>", "not X, Y or Z"),
            ("<TransformAxis name='translation3'>", "<TransformAxis name='rotation3'>", "twice along one axis"),
        ):
            changed = text.replace(was, now).replace("</Joint>", "</Hinge>") if now == "<Hinge>" else text.replace(was, now)
            self.assertNotEqual(changed, text, was)
            with self.subTest(says), self.assertRaisesRegex(ValueError, says):
                osim.read(changed)
        short = text.replace("<TransformAxis name='translation3'><coordinates></coordinates><axis>0.0 0.0 1.0</axis><function><MultiplierFunction><function><Constant><value>0</value></Constant></function><scale>1</scale></MultiplierFunction></function></TransformAxis>", "")
        self.assertNotEqual(short, text)
        with self.assertRaisesRegex(ValueError, "has 5 axes"):
            osim.read(short)

    def test_a_motion_of_simms_own_is_degrees_and_counted(self) -> None:
        found = osim.motion(motion(STRIDES["walk"]))
        np.testing.assert_allclose(found.column("R_knee_extension"), STRIDES["walk"][:, COLUMNS.index("R_knee_extension")])
        for was, now, says in (("datarows 14", "datarows 15", "says 15 rows"), ("datacolumns 27", "datacolumns 26", "rows of 26"), ("datacolumns 27", "columns 27", "degrees")):
            with self.subTest(now), self.assertRaisesRegex(ValueError, says):
                osim.motion(motion(STRIDES["walk"]).replace(was, now))


def cases() -> list[bird.Case]:
    read = osim.read(written())
    return [bird.case(read, osim.motion(motion(STRIDES[gait])), osim.motion(forced(gait, STRIDES[gait])), gait, side) for gait in bird.GAITS for side in bird.SIDES]


def set_apart(turn: Array) -> Array:
    """The same turn seen in a mirror that swaps right and left."""
    glass = np.diag([1.0, 1.0, -1.0])
    return np.asarray(glass @ turn @ glass)


class Told(unittest.TestCase):
    cases: ClassVar[list[bird.Case]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = cases()

    def test_the_angles_told_anew_put_the_leg_where_it_was(self) -> None:
        for one in self.cases:
            word = one.side.capitalize()
            for k in (0, 5, 11):
                hand = by_hand(values(one.gait, k))
                toe = hand[f"{word}_MTP_joint"][:3, 3]
                centres = [hand[f"{word}_{joint}"][:3, 3] for joint in ("hip", "knee", "ankle")]
                np.testing.assert_allclose(one.joints[k], [*centres, toe], atol=1e-12)
                job = recorded.Asked(one.leg, legs.wide(one.model), one.body[k], one.ground[k])
                again = recorded.lies(job, dict(zip(one.leg.joints, map(float, one.angles[k]), strict=True)))
                np.testing.assert_allclose(again[:12].reshape(4, 3), one.joints[k], atol=1e-9)
                np.testing.assert_allclose(one.ground[k, :3, 3], toe, atol=1e-12)
                # And the ground under the foot, turned back from the foot by its three turns, lies level and faces the way walked.
                world = simm.placed(legs.wide(one.model), dict(zip(one.leg.joints, map(float, one.angles[k]), strict=True)), one.leg.body)
                np.testing.assert_allclose(one.body[k] @ world[one.leg.ground], one.ground[k], atol=1e-9)

    def test_the_hip_is_told_as_every_hip_is(self) -> None:
        """At nought hanging, and each angle the way it says: back, outward and outward, on either leg."""
        for one in self.cases[:2]:
            way = one.leg.side
            still = dict.fromkeys(one.leg.joints, 0.0)
            for name, axis, wanted in (("hip_extension", 0, -1.0), ("hip_abduction", 2, float(way))):
                world = simm.placed(legs.wide(one.model), {**still, name: 20.0}, one.leg.socket)
                knee = world[one.leg.bones[1]][:3, 3]
                self.assertAlmostEqual(knee[axis], wanted * 0.05 * math.sin(math.radians(20.0)), places=9)
                self.assertLess(knee[1], 0.0)
            # Turned outward, a bent knee's shank goes back and inward.
            bent = simm.placed(legs.wide(one.model), {**still, one.leg.knee: -90.0, "hip_rotation": 30.0}, one.leg.socket)
            along = bent[one.leg.bones[2]][:3, 3] - bent[one.leg.bones[1]][:3, 3]
            self.assertLess(along[0], -0.03)
            self.assertLess(way * along[2], -0.01)

    def test_the_file_and_the_shared_way_agree_on_a_leg_swung_in_its_plane(self) -> None:
        read = osim.read(written())
        rows = STRIDES["walk"].copy()
        for name in ("Pelvis_yaw", "Pelvis_pitch", "Pelvis_roll", "Pelvis_tz", *(f"{own}_{part}" for own in "LR" for part in ("hip_abduction", "hip_rotation"))):
            rows[:, COLUMNS.index(name)] = 0.0
        for side in bird.SIDES:
            one = bird.case(read, osim.motion(motion(rows)), osim.motion(forced("walk", rows)), "walk", side)
            np.testing.assert_allclose(one.angles[:, 0], rows[:, COLUMNS.index(f"{side[0].upper()}_hip_extension")], atol=1e-9)
            np.testing.assert_allclose(one.angles[:, 4:6], 0.0, atol=1e-9)

    def test_a_left_leg_is_a_right_one_in_a_mirror(self) -> None:
        read = osim.read(written())
        rows = STRIDES["walk"].copy()
        for name in ("Pelvis_yaw", "Pelvis_roll", "Pelvis_tz"):
            rows[:, COLUMNS.index(name)] = 0.0
        for joint, *_ in LEG:
            for right, left in zip(names("R", joint), names("L", joint), strict=True):
                rows[:, COLUMNS.index(left)] = rows[:, COLUMNS.index(right)]
        right, left = (bird.case(read, osim.motion(motion(rows)), osim.motion(forced("walk", rows)), "walk", side) for side in ("right", "left"))
        np.testing.assert_allclose(left.angles, right.angles, atol=1e-8)
        self.assertGreater(np.abs(right.angles[:, [4, 5, 10, 11]]).max(axis=0).min(), 1.0)

    def test_a_raised_heel_is_a_lift_below_nought(self) -> None:
        for one in self.cases:
            ankle, toe = one.joints[:, 2], one.joints[:, 3]
            steep = -np.degrees(np.arcsin((ankle[:, 1] - toe[:, 1]) / np.linalg.norm(ankle - toe, axis=1)))
            lift, roll = one.angles[:, 3], one.angles[:, 11]
            # Rolled out by some angle, a foot of the same lift stands that much less high.
            np.testing.assert_allclose(np.sin(np.radians(lift)) * np.cos(np.radians(roll)), np.sin(np.radians(steep)), atol=1e-9)

    def test_a_foots_turns_come_back(self) -> None:
        for side in (1, -1):
            for told in ((20.0, -95.0, 10.0), (-15.0, -30.0, -25.0), (0.0, 0.0, 0.0)):
                swivel, lift, roll = told
                turn = Rotation.from_euler("YXZ", [side * swivel, side * roll, lift], degrees=True).as_matrix()
                np.testing.assert_allclose(osim.foot_turns(turn, side), told, atol=1e-9)
                np.testing.assert_allclose(osim.foot_turns(set_apart(turn), -side), told, atol=1e-9)

    def test_a_foot_lies_flat_with_its_upper_side_up(self) -> None:
        for one in self.cases[:2]:
            foot = f"{one.side.capitalize()}_pes"
            # A foot whose base of the toes is not square to the line the ankle turns about.
            toe = np.array([-0.045, 0.004, 0.012])
            ankle = simm.placed(legs.wide(one.model), {}, foot)[one.leg.bones[2]][:3, 3]
            flat = bird.lying(one.model, one.leg, foot, toe)
            np.testing.assert_allclose(flat.T @ flat, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(flat)), 1.0)
            np.testing.assert_allclose(flat[:, 0], (toe - ankle) / np.linalg.norm(toe - ankle), atol=1e-12)
            hang = legs.hanging(one.leg, one.model)
            front = simm.placed(legs.wide(one.model), {}, one.leg.bones[0])[foot][:3, :3].T @ hang[:, 0]
            self.assertGreater(front @ flat[:, 1], 0.5)
            # Were the leg to hang facing the other way, the foot's upper side would be its other one.
            with mock.patch.object(legs, "hanging", return_value=hang @ np.diag([-1.0, 1.0, -1.0])):
                np.testing.assert_allclose(bird.lying(one.model, one.leg, foot, toe), flat @ np.diag([1.0, -1.0, -1.0]), atol=1e-12)
        for one in self.cases:
            # And in the made-up stride no foot is told as swivelled or rolled right over.
            self.assertLess(np.abs(one.angles[:, [10, 11]]).max(), 60.0)

    def test_the_hip_of_every_leg_is_asked_about(self) -> None:
        with mock.patch.object(legs, "hangs", side_effect=ValueError("asked")), self.assertRaisesRegex(ValueError, "asked"):
            cases()

    def test_a_knee_told_to_fold_the_way_it_cannot_is_refused(self) -> None:
        """Told so, the leg would face behind it, and every angle of the hip would be another."""
        one = self.cases[0]
        wrong = replace(one.leg, bend=40.0)
        for ask in (legs.hangs, legs.hanging):
            with self.assertRaisesRegex(ValueError, "does not let it go"):
                ask(wrong, one.model)
        legs.hangs(one.leg, one.model)

    def test_a_shank_told_away_from_its_knee_is_refused(self) -> None:
        one = self.cases[0]
        for bones, says in ((("Right_thigh", "Right_crus", "Right_ankle in"), "Right_crus"), (("Right_thigh", "Right_knee in", "Right_pes"), "Right_pes")):
            with self.assertRaisesRegex(ValueError, f"{says} .* does not begin at the centre"):
                legs.hangs(replace(one.leg, bones=bones), one.model)

    def test_a_right_leg_taken_for_a_left_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "not told as every hip"):
            legs.hangs(replace(self.cases[0].leg, side=-1), self.cases[0].model)

    def test_a_foot_is_down_while_it_carries_a_twentieth(self) -> None:
        for one in self.cases:
            first, last = DOWN[one.gait][one.side[0].upper()]
            self.assertEqual(np.flatnonzero(one.down).tolist(), list(range(first, last)))
        with mock.patch.multiple(bird, DOWN=3, UP=2):
            self.assertEqual(bird.moments(self.cases[1]), {"ground": [4, 8, 11], "air": [0, 13]})

    def test_forces_told_at_other_moments_are_refused(self) -> None:
        late = replace(osim.motion(forced("walk", STRIDES["walk"])), times=0.05 * np.arange(14) + 0.01)
        with self.assertRaisesRegex(SystemExit, "same moments"):
            bird.case(osim.read(written()), osim.motion(motion(STRIDES["walk"])), late, "walk", "right")


class Ranges(unittest.TestCase):
    cases: ClassVar[list[bird.Case]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = cases()

    def test_a_gait_is_told_the_other_birds(self) -> None:
        found = bird.others(self.cases, "walk")
        run = np.vstack([one.angles for one in self.cases[2:]])
        for j, name in enumerate(bird.JOINTS):
            self.assertEqual(found[name], (float(run[:, j].min()), float(run[:, j].max())))
        self.assertNotEqual(found, bird.others(self.cases, "run"))

    def test_the_files_ranges_are_its_own_and_the_hips_told_anew(self) -> None:
        read = osim.read(written())
        found = bird.filed(read, self.cases, "walk")
        self.assertEqual(tuple(found), bird.JOINTS)
        for name, ends in (("knee_extension", (-2.4, 0.0)), ("ankle_rotation", (-0.5, 0.5)), ("foot_lift", (-3.0, 0.0))):
            np.testing.assert_allclose(found[name], np.degrees(ends), atol=1e-9)
        for name in ("foot_swivel", "foot_roll"):
            self.assertEqual(found[name], bird.others(self.cases, "walk")[name])
        # With the hip's two sideways turns shut, the shared way's extension is the file's and the others are nought.
        shut = replace(read, model=osim.ranged(read.model, {"R_hip_abduction": (0.0, 0.0), "R_hip_rotation": (0.0, 0.0)}))
        plain = bird.filed(shut, self.cases, "walk")
        np.testing.assert_allclose(plain["hip_extension"], np.degrees((-1.5, 0.1)), atol=1e-9)
        np.testing.assert_allclose((*plain["hip_abduction"], *plain["hip_rotation"]), 0.0, atol=1e-9)
        # And with them open, every corner of the file's ranges is inside what is told.
        for corner in ((-1.5, -0.1, -0.3), (-1.5, 0.5, 0.5), (0.1, 0.5, -0.3), (0.1, -0.1, 0.5)):
            world = by_hand({**dict.fromkeys(COLUMNS, 0.0), **{f"R_hip_{kind}": math.degrees(at) for kind, at in zip(KINDS, corner, strict=True)}})
            # Hanging, the thigh's own axes are up, back and to the right or the other way, by how the made-up file sets it.
            thigh = legs.hanging(self.cases[0].leg, read.model)
            for name, at in zip(bird.HIP_TURNS, osim.hip_turns(bird.BODY_AXES.T @ world["Body"][:3, :3].T @ world["Right_thigh"][:3, :3] @ thigh), strict=True):
                self.assertTrue(found[name][0] - 1e-9 <= at <= found[name][1] + 1e-9, name)

    def test_either_leg_is_given_its_own_names(self) -> None:
        told = bird.filed(osim.read(written()), self.cases, "walk")
        for one, own in zip(self.cases[:2], "RL", strict=True):
            model = bird.ranged(one, told)
            self.assertEqual((model.coordinates[f"{own}_knee_extension"].low, model.coordinates[f"{own}_knee_extension"].high), told["knee_extension"])
            self.assertEqual((model.coordinates["foot_lift"].low, model.coordinates["foot_lift"].high), told["foot_lift"])


def off_by(one: bird.Case, k: int, knee: float, turn: Any = 0.0) -> Array:
    """The filmed pose with its knee so many thighs ahead and every joint turned so far."""
    row = recorded.recorded(one, k).copy()
    row[3] += knee * float(np.linalg.norm(one.joints[k, 1] - one.joints[k, 0]))
    row[12:] += turn
    return row


class Sums(unittest.TestCase):
    cases: ClassVar[list[bird.Case]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = cases()

    def test_each_leg_in_each_gait_counts_once(self) -> None:
        at = [[0, 1, 2], [4, 5, 6], [3, 4, 5], [0, 1, 2]]
        # The middle moment of each is what counts, so the last of each may lie anywhere.
        by = {"upright": (0.1, 0.2, 0.3, 0.6), "hips": (0.05, 0.1, 0.1, 0.2), "middle": (0.2, 0.5, 0.4, 0.4)}
        turned = np.arange(1.0, 13.0)
        found = []
        for n, (one, asked) in enumerate(zip(self.cases, at, strict=True)):
            for m, k in enumerate(asked):
                more = (0.0, 0.01, 0.9)[m]
                answer = {name: off_by(one, k, share[n] + more, turn=turned) for name, share in by.items()}
                answer["none"] = np.array([off_by(one, k, share) for share in (0.25, 0.35, 0.9)])
                found.append(answer)
        found[0]["hips"] = np.full_like(found[0]["hips"], np.nan)
        said = bird.summed(self.cases, at, found)
        self.assertEqual((said["moments"], said["not_found"], said["moments_of"]), (12, 1, {"walk": 6, "run": 6}))
        self.assertAlmostEqual(said["upright"]["knee"], (0.11 + 0.21 + 0.31 + 0.61) / 4)
        self.assertAlmostEqual(said["upright"]["gaits"]["walk"], 0.16)
        self.assertAlmostEqual(said["upright"]["gaits"]["run"], 0.46)
        self.assertAlmostEqual(said["upright"]["cases"]["run left"], 0.61)
        self.assertAlmostEqual(said["upright"]["worst_moment_knee"], 1.5)
        self.assertAlmostEqual(said["hips"]["cases"]["walk right"], (0.06 + 0.95) / 2)
        self.assertAlmostEqual(said["none"]["knee"], 0.35)
        # Nearer than the middle one of the three poses drawn, 0.35 off: two moments of each leg but the last.
        self.assertEqual(said["upright"]["nearer"], {"walk": 4, "run": 2})
        self.assertEqual(said["hips"]["nearer"], {"walk": 3, "run": 4})
        self.assertAlmostEqual(said["middle"]["worst_moment_knee"], 1.4)
        np.testing.assert_allclose(list(said["upright"]["joints"].values()), turned)
        self.assertEqual(tuple(said["upright"]["joints"]), bird.JOINTS)
        # Only the knee was put astray, and level with where it was.
        self.assertAlmostEqual(said["upright"]["ankle"], 0.0)
        self.assertAlmostEqual(said["upright"]["thigh_from_down_deg"], said["filmed_thigh_from_down_deg"])
        down = [np.median([math.degrees(math.acos((one.joints[k, 0, 1] - one.joints[k, 1, 1]) / np.linalg.norm(one.joints[k, 1] - one.joints[k, 0]))) for k in asked]) for one, asked in zip(self.cases, at, strict=True)]
        self.assertAlmostEqual(said["filmed_thigh_from_down_deg"], float(np.mean(down)))

    def test_moments_no_pose_reaches_are_left_out_of_the_count(self) -> None:
        at = [[0, 1], [4, 5], [3, 4], [0, 1]]
        found = [{**{name: off_by(one, k, 0.1) for name in bird.LEANS}, "none": off_by(one, k, 0.3)[None]} for one, asked in zip(self.cases, at, strict=True) for k in asked]
        found[1] = {**{name: np.full(24, np.nan) for name in bird.LEANS}, "none": np.empty((0, 24))}
        said = bird.summed(self.cases, at, found)
        self.assertEqual((said["not_found"], said["moments_of"], said["hips"]["nearer"]), (3, {"walk": 3, "run": 4}, {"walk": 3, "run": 4}))
        self.assertAlmostEqual(said["hips"]["knee"], 0.1)

    def test_a_leg_that_reaches_none_of_its_moments_is_refused(self) -> None:
        """Its middle would be no number, and the table no table."""
        at = [[0], [4], [3], [0]]
        found = [{**{name: off_by(one, k, 0.1) for name in bird.LEANS}, "none": off_by(one, k, 0.3)[None]} for one, asked in zip(self.cases, at, strict=True) for k in asked]
        bird.summed(self.cases, at, found)
        found[3] = {**{name: np.full(24, np.nan) for name in bird.LEANS}, "none": np.empty((0, 24))}
        with self.assertRaisesRegex(SystemExit, "no pose of the run's left leg"):
            bird.summed(self.cases, at, found)

    def test_no_two_moments_draw_the_same_poses(self) -> None:
        jobs = bird.jobs_for(self.cases, {gait: bird.others(self.cases, gait) for gait in bird.GAITS}, [[0, 1], [0, 1], [2], [3]], 5)
        self.assertEqual((len({job.seed for job in jobs}), {job.picks for job in jobs}), (6, {5}))

    def test_the_force_is_held_to_the_nearest_toe(self) -> None:
        read = osim.read(written())
        toes = osim.read_mesh(SQUARE).points
        firsts = []
        for off, wanted in ((0.0, 0.0), (-0.5, None), (0.5, None)):
            forces = osim.motion(forced("walk", STRIDES["walk"], off))
            said = bird.pressed(read, osim.motion(motion(STRIDES["walk"])), forces, self.cases[0], toes)
            if wanted is None:
                gaps = []
                for k in bird.moments(self.cases[0])["ground"]:
                    foot = by_hand(values("walk", k))["Right_digits"]
                    spots = toes @ foot[:3, :3].T + foot[:3, 3]
                    gaps.append(1000 * min(math.hypot(x - foot[0, 3] - off, z - foot[2, 3]) for x, _, z in spots))
                self.assertAlmostEqual(said["middle_mm"], float(np.median(gaps)), places=6)
                self.assertAlmostEqual(said["farthest_mm"], max(gaps), places=6)
                firsts.append(max(gaps) - gaps[0])
                self.assertGreater(said["farthest_mm"], said["middle_mm"] + 0.1)
            else:
                self.assertAlmostEqual(said["farthest_mm"], wanted, places=9)
        self.assertGreater(max(firsts), 0.1)

    def test_one_middle_is_moved_at_a_time_down_and_up(self) -> None:
        told = {gait: bird.filed(osim.read(written()), self.cases, gait) for gait in bird.GAITS}
        seen: list[recorded.Asked] = []

        def answers(do: Any, jobs: Any, at_once: int) -> list[Any]:
            seen.extend(jobs)
            out = []
            for job in jobs:
                one, k = next((one, k) for one in self.cases for k in range(len(one.times)) if one.leg == job.leg and np.array_equal(one.body[k], job.body) and np.array_equal(one.ground[k], job.ground))
                by = dict(job.moved)
                share = 0.2 + sum((0.01 if move > 0 else -0.01) * (1 + one.leg.joints.index(name)) for name, move in by.items())
                out.append({"upright": off_by(one, k, share)})
            return out

        with mock.patch.multiple(bird, each=answers, MOVED_AT=2):
            said = bird.moves(self.cases, told, 1)
        self.assertEqual((said["moments"], said["moved_deg"]), (8, 20.0))
        self.assertAlmostEqual(said["as_it_is"], 0.2)
        self.assertEqual(tuple(said["joints"]), ("hip_extension", "knee_extension", "ankle_extension", "foot_lift", "hip_abduction", "hip_rotation"))
        for j, (low, high) in enumerate(said["joints"].values()):
            self.assertAlmostEqual(low, 0.2 - 0.01 * (j + 1))
            self.assertAlmostEqual(high, 0.2 + 0.01 * (j + 1))
        self.assertEqual({job.leans for job in seen}, {("upright",)})
        self.assertTrue(all(one.down[k] for one in self.cases for k in range(len(one.times)) for job in seen if job.leg == one.leg and np.array_equal(job.ground, one.ground[k]) and np.array_equal(job.body, one.body[k])))


class Study(unittest.TestCase):
    folder: ClassVar[tempfile.TemporaryDirectory[str]]
    path: ClassVar[Path]

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.path = Path(cls.folder.name) / "made.zip"
        archived(cls.path)

    def source(self) -> Any:
        data = self.path.read_bytes()
        return mock.patch.dict(bird.SOURCE, {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})

    def test_another_file_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "is not the file this study read"):
            bird.opened(self.path)
        with mock.patch.dict(bird.SOURCE, {"bytes": len(self.path.read_bytes())}), self.assertRaisesRegex(SystemExit, "is not the file"):
            bird.opened(self.path)
        with self.source(), mock.patch.dict(bird.SOURCE, {"bytes": 1}), self.assertRaisesRegex(SystemExit, "is not the file"):
            bird.opened(self.path)

    def test_every_moment_is_asked_with_its_own_ranges_and_answered_to_it(self) -> None:
        with self.source():
            deposit = bird.opened(self.path)
        made = cases()
        told = {"file": {gait: bird.filed(deposit.read, made, gait) for gait in bird.GAITS}, "other": {gait: bird.others(made, gait) for gait in bird.GAITS}}
        asked: list[tuple[str, int, str, int]] = []

        def answers(do: Any, jobs: Any, at_once: int) -> list[Any]:
            out = []
            for job in jobs:
                one, k = next((one, k) for one in made for k in range(len(one.times)) if one.leg == job.leg and np.allclose(one.body[k], job.body, atol=1e-12) and np.allclose(one.ground[k], job.ground, atol=1e-12))
                ends = tuple((job.model.coordinates[name].low, job.model.coordinates[name].high) for name in one.leg.joints)
                whose = next(name for name, of in told.items() if np.allclose(ends, list(of[one.gait].values()), atol=1e-9))
                asked.append((f"{one.gait} {one.side}", k, whose, job.picks))
                share = 0.1 if whose == "file" else 0.3
                share += 0.0 if one.down[k] else 0.05
                row = off_by(one, k, share)
                out.append({**dict.fromkeys(bird.LEANS, row), "none": row[None]})
            return out

        with mock.patch.multiple(bird, each=answers, DOWN=3, UP=2, PICKS=2, MOVED_AT=1):
            table, shown, film = bird.study(deposit)
        self.assertAlmostEqual(table["ground"]["hips"]["knee"], 0.1)
        self.assertAlmostEqual(table["air"]["hips"]["knee"], 0.15)
        self.assertAlmostEqual(table["other_bird"]["hips"]["knee"], 0.3)
        self.assertEqual((table["ground"]["moments"], table["air"]["moments"], table["other_bird"]["moments"]), (12, 8, 12))
        self.assertEqual((table["asked"]["birds"], table["asked"]["cases"]), (2, 4))
        self.assertEqual((shown.gait, shown.side, len(film)), ("walk", "right", 5))
        self.assertEqual([(k, whose) for _, k, whose, _ in asked[32:37]], [(k, "file") for k in (0, 3, 6, 9, 12)])
        self.assertEqual({picks for *_, picks in asked[:32]}, {2})
        for name, of in (("file", told["file"]), ("other_bird", told["other"])):
            outside = [
                any(not low <= angle <= high for angle, (low, high) in zip(one.angles[k], of[one.gait].values(), strict=True)) for one in made for k in (np.flatnonzero(one.down)[n] for n in recorded.chosen(int(one.down.sum()), 3))
            ]
            self.assertAlmostEqual(table["asked"]["outside"][name], float(np.mean(outside)))
            self.assertEqual(table["ranges"][name]["run"]["foot_roll"], list(of["run"]["foot_roll"]))
        self.assertGreater(table["asked"]["outside"]["other_bird"], table["asked"]["outside"]["file"])
        self.assertAlmostEqual(table["read"]["thigh_m"], 0.05)
        self.assertAlmostEqual(table["read"]["weight_kg"], 0.4 + 2 * 0.056)
        self.assertAlmostEqual(table["read"]["pressed"]["run left"]["farthest_mm"], 0.0, places=6)
        self.assertAlmostEqual(table["adjusted"]["walk left"], math.radians(math.hypot(1.123, 1.156)))
        self.assertAlmostEqual(table["adjusted"]["run right"], math.radians(math.hypot(0.976, 0.418)))
        held = bird.seen(deposit, shown, film)
        hand = by_hand(values("walk", 6))
        np.testing.assert_allclose(held["recorded.world"][2, 2], hand["Right_knee"], atol=1e-9)
        # A bone's mesh is told from its joint, and lies where its own body has it.
        corner = held["recorded.world"][2, 2] @ np.append(held["bone.Shank.R_TBT_fibula.obj.points"][2], 1.0)
        np.testing.assert_allclose(corner, hand["Right_crus"] @ [LONG * 0.01, 0.02, 0.0, 1.0], atol=1e-9)
        self.assertEqual(held["bone.Shank.R_TBT_fibula.obj.faces"].tolist(), [[0, 1, 2], [0, 2, 3]])
        np.testing.assert_allclose(held["recorded.world"][2, 4], hand["Right_digits"], atol=1e-9)
        # The answers gave the filmed joints' own turns, so the rule's bones lie on the filmed ones, up to the base of the toes.
        np.testing.assert_allclose(held["hips.world"], held["recorded.world"][:, :4], atol=1e-9)
        self.assertEqual(held["down"].tolist(), [True, True, True, False, False])
        self.assertEqual(held["hips.joints"].shape, (5, 4, 3))
        self.assertIn("skin.Body.Trunk_wings.obj.faces", held)

    def test_the_study_is_written_and_found_again(self) -> None:
        folder = Path(self.folder.name)
        out, poses = folder / "bird.json", folder / "poses.npz"
        flags = ["--bird", str(self.path), "--out", str(out), "--poses", str(poses), "--jobs", "1"]
        said = io.StringIO()
        few = {"DOWN": 2, "UP": 1, "PICKS": 1, "FILMED": slice(None, None, 13)}
        # What hangs on the middles is asked elsewhere, and is fifty poses more.
        with self.source(), mock.patch.multiple(bird, moves=lambda *_: {"moments": 0}, **few), contextlib.redirect_stdout(said):
            kept: list[Any] = []
            real = bird.study
            with mock.patch.object(bird, "study", side_effect=lambda *told: kept.append(real(*told)) or kept[0]):
                bird.main(flags)
            table = json.loads(out.read_text())
            # The table is spoiled below and not the answers, so they are not asked for again.
            with mock.patch.object(bird, "study", return_value=kept[0]):
                bird.main([*flags, "--verify"])
                table["ground"]["hips"]["knee"] += 0.01
                out.write_text(json.dumps(table))
                with self.assertRaisesRegex(SystemExit, "is not what was found"):
                    bird.main([*flags, "--verify"])
        self.assertIn("agrees with", said.getvalue())
        self.assertIn("4 legs in motion of 2 birds", said.getvalue())
        self.assertEqual(table["version"], "bones-v20")
        self.assertEqual(table["ground"]["not_found"], 0)
        with np.load(poses) as held:
            self.assertEqual(len(held["times"]), 2)
            # The rule's hip and its foot are where it was told they were.
            np.testing.assert_allclose(held["upright.joints"][:, [0, 3]], held["recorded.joints"][:, [0, 3]], atol=1e-5)

    def test_no_pose_is_drawn_where_the_foot_cannot_be_reached(self) -> None:
        one = cases()[0]
        far = one.ground[2].copy()
        far[0, 3] += 5.0
        with mock.patch.object(legs, "any_pose", side_effect=AssertionError("drawn")):
            found = recorded.answered(recorded.Asked(one.leg, bird.ranged(one, bird.filed(osim.read(written()), cases(), "walk")), one.body[2], far, picks=3, leans=("hips",)))
        self.assertEqual(found["none"].shape, (0, 24))
        self.assertTrue(np.isnan(found["hips"]).all())


if __name__ == "__main__":
    unittest.main()
