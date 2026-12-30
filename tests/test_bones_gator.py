"""Tests for reading an OpenSim leg and asking the pose rule of it, on a made-up animal whose every number is known."""

from __future__ import annotations

import contextlib
import copy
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

import bones_gator as gator
from bones import legs, osim, recorded, simm, stand
from bones.legs import ALLIGATOR, TYRANNOSAURUS
from bones.simm import Array
from scipy.spatial.transform import Rotation

# Where each joint of the made-up leg sits in the body before it, and how the frame there is turned, in radians.
FRAMES = {
    "GroundtoBody": ("/ground", "/bodyset/Body", (0.0, 0.0, 0.0), (-math.pi / 2, 0.0, 0.0)),
    "Hip": ("/bodyset/Body", "/bodyset/Thigh_proximal", (0.01, 0.03, -0.02), (-3.1, -0.02, -1.6)),
    "Femur_midshaft": ("/bodyset/Thigh_proximal", "/bodyset/Thigh_distal", (0.05, 0.001, -0.002), (1.58, -0.06, -0.24)),
    "Knee": ("/bodyset/Thigh_distal", "/bodyset/Crus", (0.05, 0.01, -0.001), (0.005, -0.14, 0.24)),
    "Ankle": ("/bodyset/Crus", "/bodyset/Pes_digit", (0.09, -0.004, -0.009), (-3.0, -0.11, 0.003)),
}
TURNS = {
    "GroundtoBody": ("Pelvis_Yaw", "Pelvis_Pitch", "Pelvis_Roll"),
    "Hip": ("Hip_Retraction", "Hip_Abduction", "Hip_ExtRotation"),
    "Femur_midshaft": ("Femur_midshaft_Flexion", "Femur_midshaft_Abduction", "Femur_midshaft_ExtRotation"),
    "Knee": ("Knee_Flexion", "Knee_Abduction", "Knee_ExtRotation"),
    "Ankle": ("Ankle_Dflexion", "Ankle_Adduction", "Ankle_ExtRotation"),
}
SLIDES = ("Pelvis_Tx", "Pelvis_Ty", "Pelvis_Tz")
LOCKED = {"Pelvis_Roll", *TURNS["Femur_midshaft"], *TURNS["Knee"][1:], *TURNS["Ankle"][1:]}
MARKERS = {
    "mt": ("Pes_digit", (0.05, 0.005, 0.001)),
    "ankle": ("Crus", (0.08, -0.012, -0.018)),
    "knee": ("Thigh_proximal", (0.09, 0.005, -0.007)),
    "hip": ("Body", (-0.006, 0.038, 0.006)),
    "pel": ("Body", (-0.006, 0.001, 0.022)),
    "lumber": ("Body", (-0.077, 0.003, 0.02)),
}
MESHES = {"Body": ("pelvis.obj", "trunk.obj", "head.obj", "tail.obj"), "Thigh_proximal": ("Femur_proximal.obj",), "Thigh_distal": ("femur_distal.obj",), "Crus": ("ast.obj", "tibia_fibula.obj"), "Pes_digit": ("cal.obj", "digit.obj", "mt.obj")}
SQUARE = "v 0 0 0\nv 1 0 0\nv 1 2 0\nv 0 2 0\nvn 0 0 1\nf 1//1 2//1 3//1 4//1\n"


def words(numbers: Any) -> str:
    return " ".join(repr(float(one)) for one in numbers)


def turned(name: str, number: int, axis: tuple[float, float, float], coordinate: str | None) -> str:
    inside = (
        f"<coordinates>{coordinate}</coordinates><axis>{words(axis)}</axis><LinearFunction name='function'><coefficients> 1 0</coefficients></LinearFunction>"
        if coordinate
        else f"<coordinates></coordinates><axis>{words(axis)}</axis><Constant name='function'><value>0</value></Constant>"
    )
    return f"<TransformAxis name='{name}{number}'>{inside}</TransformAxis>"


def written(size: float = 1.0, weight: float = 5.0) -> str:
    """The made-up leg as an OpenSim file."""
    bodies = "".join(
        f"<Body name='{name}'><mass>{weight if name == 'Body' else 0.1}</mass><mass_center>0.01 0.02 0.03</mass_center><attached_geometry>"
        + "".join(f"<Mesh name='{file}'><mesh_file>{file}</mesh_file><scale_factors>{size} {2 * size} {size}</scale_factors></Mesh>" for file in files)
        + "</attached_geometry></Body>"
        for name, files in MESHES.items()
    )
    joints = ""
    for name, (before, behind, slide, turn) in FRAMES.items():
        slides = SLIDES if name == "GroundtoBody" else (None, None, None)
        reads = [*(word for word in slides if word), *TURNS[name]]
        joints += (
            f"<CustomJoint name='{name}'><socket_parent_frame>before</socket_parent_frame><socket_child_frame>behind</socket_child_frame><coordinates>"
            + "".join(f"<Coordinate name='{one}'><default_value>0</default_value><range>-3.1416 3.1416</range><locked>{'true' if one in LOCKED else 'false'}</locked></Coordinate>" for one in reads)
            + f"</coordinates><frames><PhysicalOffsetFrame name='before'><socket_parent>{before}</socket_parent><translation>{words(size * part for part in slide)}</translation><orientation>{words(turn)}</orientation></PhysicalOffsetFrame>"
            + f"<PhysicalOffsetFrame name='behind'><socket_parent>{behind}</socket_parent><translation>0 0 0</translation><orientation>0 0 0</orientation></PhysicalOffsetFrame></frames><SpatialTransform>"
            + "".join(turned("rotation", k + 1, axis, TURNS[name][k]) for k, axis in enumerate(((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))))
            + "".join(turned("translation", k + 1, axis, slides[k]) for k, axis in enumerate(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))))
            + "</SpatialTransform></CustomJoint>"
        )
    markers = "".join(f"<Marker name='{name}'><socket_parent_frame>/bodyset/{body}</socket_parent_frame><location>{words(size * part for part in at)}</location></Marker>" for name, (body, at) in MARKERS.items())
    return f"<?xml version='1.0'?><OpenSimDocument Version='40000'><Model name='made up'><BodySet><objects>{bodies}</objects></BodySet><JointSet><objects>{joints}</objects></JointSet><MarkerSet><objects>{markers}</objects></MarkerSet></Model></OpenSimDocument>"


def by_hand(values: dict[str, float], size: float = 1.0) -> dict[str, Array]:
    """Where each body of the made-up leg lies, by SciPy's own turns and none of the reader's."""
    world = {"ground": np.eye(4)}
    for name, (before, behind, slide, turn) in FRAMES.items():
        frame, moved = np.eye(4), np.eye(4)
        frame[:3, :3] = Rotation.from_euler("XYZ", turn).as_matrix()
        frame[:3, 3] = size * np.array(slide)
        moved[:3, :3] = Rotation.from_euler("ZYX", [values.get(one, 0.0) for one in TURNS[name]], degrees=True).as_matrix()
        if name == "GroundtoBody":
            moved[:3, 3] = [values.get(one, 0.0) for one in SLIDES]
        world[behind.rsplit("/", 1)[-1]] = world[before.rsplit("/", 1)[-1]] @ frame @ moved
    return world


FREE = [one for names in (SLIDES, *TURNS.values()) for one in names if one not in LOCKED]


def stepped(moments: int, off: float, size: float = 1.0) -> Array:
    """A made-up step: every free joint turned a little further at each moment, and the body carried along."""
    along = np.linspace(0.0, 1.0, moments)
    ends = {"Pelvis_Tx": (0.2, -0.1), "Pelvis_Ty": (-0.17, -0.17), "Pelvis_Tz": (0.14, 0.14), "Pelvis_Yaw": (-4.0, 4.0), "Pelvis_Pitch": (15.0, 17.0)}
    ends.update({"Hip_Retraction": (-40.0, 40.0), "Hip_Abduction": (-45.0, -65.0), "Hip_ExtRotation": (-80.0, -40.0), "Knee_Flexion": (90.0, 60.0), "Ankle_Dflexion": (80.0, 120.0)})
    return np.stack([(size if name in SLIDES else 1.0) * (ends[name][0] + (ends[name][1] - ends[name][0]) * along) + (0.0 if name in SLIDES else off * np.cos(3 * along + k)) for k, name in enumerate(FREE)], axis=1)


def motion(rows: Array, locked: float = 0.0) -> str:
    names = [*FREE, *sorted(LOCKED)]
    lines = ["Coordinates", "version=1", f"nRows={len(rows)}", "inDegrees=yes", "", "endheader", "\t".join(["time", *names])]
    return "\n".join(lines + ["\t".join(repr(float(one)) for one in (0.05 * k, *row, *[locked] * len(LOCKED))) for k, row in enumerate(rows)]) + "\n"


def filmed(rows: Array, size: float = 1.0, shake: float = 0.0) -> str:
    """The marker file of a step, in millimetres, each marker off its place by a little."""
    random = np.random.default_rng(5)
    out = ["PathFileType\t4", "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits", f"20\t20\t{len(rows)}\t6\tmm", "Frame#\tTime\t" + "\t\t\t".join(MARKERS), "\t\tX1\tY1\tZ1", ""]
    for k, row in enumerate(rows):
        world = by_hand(dict(zip(FREE, row, strict=True)), size)
        spots = [world[body][:3, :3] @ (size * np.array(at)) + world[body][:3, 3] + random.normal(0.0, 1.0, 3) * shake for body, at in MARKERS.values()]
        out.append("\t".join([str(k + 1), repr(0.05 * k), *(repr(float(1000 * one)) for spot in spots for one in spot)]))
    return "\n".join(out) + "\n"


STEPS = {"al05f90": ("al05", 5.0, 1.0, 2.0), "al05f07": ("al05", 5.0, 1.0, 5.0), "al07f01": ("al07", 1.5, 0.6, 8.0), "al10f04": ("al10", 0.2, 0.4, -6.0)}
AIR = 3


def deposit(path: Path) -> dict[str, Any]:
    """The made-up deposit: three animals, four steps, one of them also with its swing, and one step that is no living animal's."""
    top = gator.FOLDER
    with zipfile.ZipFile(path, "w") as archive:
        table = ["animal,trial,weight_kg", *(f"{animal},{trial},{weight}" for trial, (animal, weight, _, _) in STEPS.items()), "Deinosuchus_X,Deinosuchus_1,3000"]
        archive.writestr(f"{top}/stride_gait.csv", "\ufeff" + "\n".join(table) + "\n")
        for animal, weight, size, _ in STEPS.values():
            if f"{top}/osim/Alligator_hind_{animal}_scaled.osim" not in archive.namelist():
                archive.writestr(f"{top}/osim/Alligator_hind_{animal}_scaled.osim", written(size, weight))
        for trial, (_, _, size, off) in STEPS.items():
            rows = stepped(9, off, size)
            whole = rows[AIR:] if trial == gator.WHOLE else rows
            archive.writestr(f"{top}/osim/{trial}_IK.mot", motion(whole))
            archive.writestr(f"{top}/osim/{trial}.trc", filmed(whole, size, 0.002 * size))
        rows = stepped(9, STEPS[gator.WHOLE][3])
        archive.writestr(f"{top}/{gator.WHOLE_IN}/Alligator_hind_al05_scaled.osim", written())
        archive.writestr(f"{top}/{gator.WHOLE_IN}/{gator.WHOLE}_IK.mot", motion(rows))
        archive.writestr(f"{top}/{gator.WHOLE_IN}/{gator.WHOLE}.trc", filmed(rows, 1.0, 0.002))
        for files in MESHES.values():
            for file in files:
                # The deposit's own file names differ from its models' in their capitals.
                archive.writestr(f"{top}/{gator.WHOLE_IN}/geometry/{file.lower()}", SQUARE)
    data = path.read_bytes()
    return {**gator.SOURCE, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class Read(unittest.TestCase):
    def test_every_body_lies_where_opensims_joints_put_it(self) -> None:
        read = osim.read(written(0.7))
        values = {name: float(one) for name, one in zip(FREE, stepped(5, 11.0)[3], strict=True)}
        mine, theirs = simm.placed(read.model, values), by_hand(values, 0.7)
        for name, at in theirs.items():
            np.testing.assert_allclose(mine[name], at, atol=1e-12)
        self.assertGreater(np.linalg.norm(theirs["Pes_digit"][:3, 3] - theirs["Body"][:3, 3]), 0.05)

    def test_what_a_file_locks_is_no_coordinate_and_ranges_are_degrees(self) -> None:
        model = osim.read(written()).model
        self.assertEqual(set(model.coordinates), set(FREE))
        self.assertAlmostEqual(model.coordinates["Knee_Flexion"].high, math.degrees(3.1416))
        self.assertAlmostEqual(model.coordinates["Pelvis_Tx"].high, 3.1416)

    def test_bodies_markers_and_meshes(self) -> None:
        read = osim.read(written(0.5, 7.0))
        self.assertEqual(read.model.segments["Body"].mass, 7.0)
        self.assertEqual(read.model.segments["Body"].centre, (0.01, 0.02, 0.03))
        self.assertEqual(read.markers["knee"][0], "Thigh_proximal")
        np.testing.assert_allclose(read.markers["knee"][1], [0.045, 0.0025, -0.0035])
        self.assertEqual(read.drawn["Crus"][1], osim.Drawn("tibia_fibula.obj", (0.5, 1.0, 0.5)))

    def test_a_slope_a_start_and_a_locked_rest_are_read(self) -> None:
        text = written()
        steep = text.replace("<coordinates>Knee_Flexion</coordinates><axis>0.0 0.0 1.0</axis><LinearFunction name='function'><coefficients> 1 0</coefficients></LinearFunction>",
                             "<coordinates>Knee_Flexion</coordinates><axis>0.0 0.0 1.0</axis><MultiplierFunction><function><LinearFunction><coefficients>2 0.1</coefficients></LinearFunction></function><scale>1.5</scale></MultiplierFunction>")  # fmt: skip
        self.assertNotEqual(text, steep)
        joint = next(one for one in osim.read(steep).model.joints if one.name == "Knee")
        self.assertAlmostEqual(simm.value(osim.read(steep).model, joint.moves["r1"], {"Knee_Flexion": 10.0}), 30.0 + math.degrees(0.15))
        rests = text.replace("<Coordinate name='Knee_Abduction'><default_value>0<", "<Coordinate name='Knee_Abduction'><default_value>0.2<")
        joint = next(one for one in osim.read(rests).model.joints if one.name == "Knee")
        self.assertAlmostEqual(joint.moves["r2"].constant, math.degrees(0.2))
        self.assertIsNone(joint.moves["r2"].coordinate)

    def test_a_turn_the_file_holds_still_keeps_its_amount(self) -> None:
        text = written()
        still = text.replace(turned("rotation", 1, (0.0, 0.0, 1.0), "Knee_Flexion"), turned("rotation", 1, (0.0, 0.0, 1.0), None).replace("<value>0<", "<value>0.3<"))
        self.assertNotEqual(text, still)
        joint = next(one for one in osim.read(still).model.joints if one.name == "Knee")
        self.assertAlmostEqual(joint.moves["r1"].constant, math.degrees(0.3))

    def test_what_is_not_read_is_refused(self) -> None:
        text = written()
        for was, now, says in (
            ("<CustomJoint name='Knee'>", "<PinJoint name='Knee'>", "PinJoint"),
            ("<Constant name='function'><value>0</value></Constant>", "<SimmSpline/>", "SimmSpline"),
            ("<TransformAxis name='translation1'><coordinates></coordinates><axis>1.0 0.0 0.0<", "<TransformAxis name='translation1'><coordinates></coordinates><axis>0.0 1.0 0.0<", "slides twice along one"),
            ("<TransformAxis name='translation1'><coordinates></coordinates><axis>1.0 0.0 0.0<", "<TransformAxis name='translation1'><coordinates></coordinates><axis>0.6 0.8 0.0<", "not X, Y or Z"),
            ("<socket_parent>/bodyset/Crus</socket_parent>", "<socket_parent>/bodyset/Shin</socket_parent>", "Shin"),
            ("<?xml version='1.0'?>", "<?xml version='1.0'?><!DOCTYPE x>", "document type"),
            ("OpenSimDocument", "SomeDocument", "not an OpenSim"),
            ("<mass>0.1</mass>", "", "no mass"),
        ):
            changed = text.replace(was, now)
            if "PinJoint" in now:
                changed = changed.replace("</CustomJoint><CustomJoint name='Ankle'>", "</PinJoint><CustomJoint name='Ankle'>")
            self.assertNotEqual(changed, text, was)
            with self.subTest(says), self.assertRaisesRegex(ValueError, says):
                osim.read(changed)

    def test_a_motion_and_its_refusals(self) -> None:
        rows = stepped(4, 1.0)
        found = osim.motion(motion(rows).replace("\n", "\r\n"))
        np.testing.assert_allclose(found.column("Knee_Flexion"), rows[:, FREE.index("Knee_Flexion")])
        np.testing.assert_allclose(found.times, [0.0, 0.05, 0.1, 0.15])
        for was, now, says in (("endheader", "end", "header"), ("inDegrees=yes", "inDegrees=no", "degrees"), ("time\t", "when\t", "wide"), ("Pelvis_Tx\t", "", "wide")):
            with self.subTest(now), self.assertRaisesRegex(ValueError, says):
                osim.motion(motion(rows).replace(was, now))

    def test_markers_are_metres_and_counted(self) -> None:
        rows = stepped(4, 1.0)
        names, spots = osim.filmed(filmed(rows))
        self.assertEqual(names, tuple(MARKERS))
        world = by_hand(dict(zip(FREE, rows[2], strict=True)))
        np.testing.assert_allclose(spots[2, 1], world["Crus"][:3, :3] @ np.array(MARKERS["ankle"][1]) + world["Crus"][:3, 3], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "says 5"):
            osim.filmed(filmed(rows).replace("\t4\t6\tmm", "\t5\t6\tmm"))

    def test_a_mesh_is_stretched_and_its_faces_checked(self) -> None:
        mesh = osim.read_mesh(SQUARE, (1.0, 2.0, 3.0))
        np.testing.assert_allclose(mesh.points[2], [1.0, 4.0, 0.0])
        self.assertEqual(mesh.faces, ((0, 1, 2, 3),))
        for bad in (SQUARE.replace("4//1", "5//1"), SQUARE.replace("1//1 2", "0//1 2"), "v 0 0 0\n"):
            with self.assertRaisesRegex(ValueError, "corners it does not hold"):
                osim.read_mesh(bad)


def leg(size: float = 1.0) -> simm.Model:
    read = osim.read(written(size))
    thigh = legs.hanging(ALLIGATOR, read.model)
    return osim.standing(osim.hung(read.model, gator.HIP, gator.BODY_AXES, thigh, gator.HIP_TURNS), "Pes_digit", read.markers["mt"][1], ALLIGATOR.ground, gator.TURNS)


class Described(unittest.TestCase):
    def test_the_ground_is_under_the_marker_and_turns_as_told(self) -> None:
        model, values = leg(), {"foot_swivel": 20.0, "foot_lift": -35.0, "foot_roll": 12.0}
        world = simm.placed(model, values, ALLIGATOR.ground)
        np.testing.assert_allclose(simm.moved(np.array([MARKERS["mt"][1]]), world["Pes_digit"])[0], 0.0, atol=1e-12)
        np.testing.assert_allclose(world["Pes_digit"][:3, :3], Rotation.from_euler("YZX", list(values.values()), degrees=True).as_matrix(), atol=1e-12)
        np.testing.assert_allclose(gator.swivel_lift_roll(world["Pes_digit"][:3, :3]), list(values.values()))

    def test_a_heel_past_upright_is_told_as_that(self) -> None:
        for told in ((10.0, -120.0, 25.0), (-15.0, -100.0, -30.0), (5.0, 110.0, 0.0), (60.0, 20.0, -20.0)):
            turn = Rotation.from_euler("YZX", told, degrees=True).as_matrix()
            found = gator.swivel_lift_roll(turn)
            np.testing.assert_allclose([(a - b + 180.0) % 360.0 - 180.0 for a, b in zip(found, told, strict=True)], 0.0, atol=1e-9)

    def test_a_leg_is_described_whole_or_refused(self) -> None:
        legs.fits(ALLIGATOR, leg())
        for rest in (("foot_swivel",), (*ALLIGATOR.rest, "hip_abduction"), (*ALLIGATOR.rest, "Pelvis_Yaw")):
            with self.assertRaisesRegex(ValueError, "not described"):
                legs.fits(replace(ALLIGATOR, rest=rest), leg())

    def test_at_nought_the_leg_hangs_straight_down_and_folds_straight_back(self) -> None:
        model = leg()
        for bend, swing, tilt, yaw in ((0.0, 0.0, 0.0, 0.0), (50.0, 0.0, 0.0, 0.0), (50.0, 0.0, 0.0, 30.0), (0.0, 30.0, 0.0, 0.0), (0.0, 0.0, 30.0, 0.0)):
            world = simm.placed(model, {"Knee_Flexion": bend, "hip_extension": swing, "hip_abduction": tilt, "hip_rotation": yaw}, ALLIGATOR.socket)
            thigh = world["Crus"][:3, 3] - world["Thigh_proximal"][:3, 3]
            s, c = math.sin(math.radians(30.0)), math.cos(math.radians(30.0))
            # Swung back it points behind, tilted it points to the animal's right, and turned it stays where it is.
            wanted = (-s, -c, 0.0) if swing else (0.0, -c, s) if tilt else (0.0, -1.0, 0.0)
            np.testing.assert_allclose(thigh / np.linalg.norm(thigh), wanted, atol=1e-9)
            if bend:
                straight = simm.placed(model, {"hip_rotation": yaw}, ALLIGATOR.socket)["Pes_digit"][:3, 3]
                went = world["Pes_digit"][:3, 3] - straight
                # The foot goes back, and with the leg turned outward it goes back and inward, along the plane the leg folds in.
                self.assertLess(went[0], -0.01)
                self.assertAlmostEqual(went[2] / went[0], math.tan(math.radians(yaw)), delta=0.35)
                self.assertGreater(went[2] / went[0] * (1 if yaw else 0), 0.2 if yaw else -1.0)

    def test_the_hips_turns_come_back_from_how_the_thigh_lies(self) -> None:
        for told in ((0.0, 0.0, 0.0), (40.0, 20.0, -15.0), (-70.0, 65.0, 70.0), (10.0, -30.0, 120.0)):
            lies = Rotation.from_euler("YXZ", (-told[2], -told[1], -told[0]), degrees=True).as_matrix()
            np.testing.assert_allclose(osim.hip_turns(lies), told, atol=1e-9)

    def test_a_turn_that_never_changes_is_told_in_three(self) -> None:
        for seed in range(4):
            turn = Rotation.random(random_state=seed).as_matrix()
            told = osim.fixed_turn(turn)
            np.testing.assert_allclose(Rotation.from_euler("XYZ", [told[word].constant for word in ("r1", "r2", "r3")], degrees=True).as_matrix(), turn, atol=1e-12)

    def test_a_hip_with_another_nought_is_refused(self) -> None:
        # The file's own hip, whose nought is a leg splayed to the side: leaning it toward nought leans it the wrong way.
        read = osim.read(written())
        splayed = osim.standing(read.model, "Pes_digit", read.markers["mt"][1], ALLIGATOR.ground, gator.TURNS)
        own = replace(ALLIGATOR, fold=("Hip_Retraction", *ALLIGATOR.fold[1:]), hip=("Hip_Abduction", "Hip_ExtRotation"), socket="Body")
        legs.fits(own, splayed)
        with self.assertRaisesRegex(ValueError, "not told as every hip here is"):
            legs.hangs(own, splayed)
        legs.hangs(ALLIGATOR, leg())
        thigh = legs.hanging(ALLIGATOR, read.model)
        # A thigh told the wrong way round, and a hip whose two sideways turns are swapped.
        for bone, names in ((thigh @ np.diag([-1.0, 1.0, -1.0]), gator.HIP_TURNS), (thigh, (gator.HIP_TURNS[0], gator.HIP_TURNS[2], gator.HIP_TURNS[1]))):
            with self.subTest(names), self.assertRaisesRegex(ValueError, "not told as every hip here is"):
                legs.hangs(ALLIGATOR, osim.hung(read.model, gator.HIP, gator.BODY_AXES, bone, names))

    def test_the_three_leans_differ_only_where_they_should(self) -> None:
        span = {name: (10.0 * k, 10.0 * k + 30.0) for k, name in enumerate(ALLIGATOR.joints)}
        found = legs.leaning(ALLIGATOR, osim.ranged(leg(), span))
        middles = {name: low + 15.0 for name, (low, _) in span.items()}
        for lean, centred in (("upright", ALLIGATOR.fold), ("hips", (*ALLIGATOR.fold, *ALLIGATOR.hip)), ("middle", ALLIGATOR.joints)):
            self.assertEqual(found[lean], {name: middles[name] if name in centred else 0.0 for name in ALLIGATOR.joints})

    def test_both_lines_are_told_apart(self) -> None:
        self.assertEqual((ALLIGATOR.line, TYRANNOSAURUS.line), (legs.CROCODILES, legs.BIRDS))
        self.assertEqual(len(ALLIGATOR.hip), len(TYRANNOSAURUS.hip))

    def test_ranges_are_set_and_unknown_ones_refused(self) -> None:
        model = osim.ranged(leg(), {"Knee_Flexion": (10.0, 20.0)})
        self.assertEqual((model.coordinates["Knee_Flexion"].low, model.coordinates["Knee_Flexion"].high), (10.0, 20.0))
        self.assertLess(model.coordinates["Ankle_Dflexion"].low, -179.0)
        with self.assertRaisesRegex(ValueError, "Kneecap"):
            osim.ranged(leg(), {"Kneecap": (0.0, 1.0)})


class Asked(unittest.TestCase):
    folder: ClassVar[tempfile.TemporaryDirectory[str]]
    source: ClassVar[dict[str, Any]]
    steps: ClassVar[list[gator.Step]]
    whole: ClassVar[gator.Step]
    shapes: ClassVar[dict[str, Array]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        path = Path(cls.folder.name) / "steps.zip"
        cls.source = deposit(path)
        with mock.patch.object(gator, "SOURCE", cls.source):
            cls.steps, cls.whole, cls.shapes = gator.opened(path)

    def test_only_living_animals_steps_are_read(self) -> None:
        self.assertEqual([one.trial for one in self.steps], list(STEPS))
        self.assertEqual([one.weight for one in self.steps], [5.0, 5.0, 1.5, 0.2])

    def test_a_step_is_where_the_file_says(self) -> None:
        one = self.steps[2]
        rows = stepped(9, 8.0, 0.6)
        for k in (0, 5):
            world = by_hand(dict(zip(FREE, rows[k], strict=True)), 0.6)
            np.testing.assert_allclose(one.body[k], world["Body"], atol=1e-12)
            np.testing.assert_allclose(one.joints[k, :3], [world[name][:3, 3] for name in ("Thigh_proximal", "Crus", "Pes_digit")], atol=1e-12)
            np.testing.assert_allclose(one.joints[k, 3], one.ground[k, :3, 3])
            self.assertEqual(set(one.asked), set(FREE))
            # The angles told, foot and all, put the leg back where it was recorded.
            again = recorded.lies(gator.Asked(ALLIGATOR, one.model, one.body[k], one.ground[k]), dict(zip(gator.JOINTS, one.angles[k], strict=True)))
            np.testing.assert_allclose(again[:12].reshape(4, 3), one.joints[k], atol=1e-9)
            world = simm.placed(one.model, dict(zip(gator.JOINTS, one.angles[k], strict=True)), ALLIGATOR.body)
            np.testing.assert_allclose(one.body[k] @ world["print"], one.ground[k], atol=1e-9)

    def test_the_body_faces_the_way_it_walks_with_its_right_to_the_right(self) -> None:
        for one in self.steps:
            for body, ground in zip(one.body, one.ground, strict=True):
                self.assertGreater(float(np.diag(ground[:3, :3].T @ body[:3, :3] @ gator.BODY_AXES).min()), 0.8)

    def test_the_ground_faces_the_way_walked(self) -> None:
        path = np.array([[0.0, 0.1, 0.0], [5.0, 0.0, 9.0], [0.0, 0.4, -2.0]])
        np.testing.assert_allclose(gator.ahead(path), [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(gator.ahead(path))), 1.0)
        for one in self.steps:
            self.assertLess(one.ground[0, 0, 0], -0.9)

    def test_an_animal_is_left_out_of_its_own_ranges(self) -> None:
        found = gator.ranges(self.steps, "al05")
        rows = np.vstack([one.angles for one in self.steps[2:]])
        for j, name in enumerate(gator.JOINTS):
            self.assertEqual(found[name], (rows[:, j].min(), rows[:, j].max()))
        self.assertNotEqual(found, gator.ranges(self.steps, "al10"))

    def test_moments_run_from_the_first_to_the_last(self) -> None:
        self.assertEqual(gator.chosen(9, 3), [0, 4, 8])
        self.assertEqual(gator.chosen(3, 8), [0, 1, 2])

    def job(self, trial: str = "al05f07", k: int = 4, **more: Any) -> tuple[gator.Step, gator.Asked]:
        one = next(step for step in self.steps if step.trial == trial)
        wide = {name: (float(one.angles[:, j].min()) - 25.0, float(one.angles[:, j].max()) + 25.0) for j, name in enumerate(gator.JOINTS)}
        return one, gator.Asked(ALLIGATOR, osim.ranged(one.model, wide), one.body[k], one.ground[k], **more)

    def test_every_answer_keeps_the_foot_and_the_hip_and_stays_in_the_ranges(self) -> None:
        one, job = self.job(seed=3, picks=5)
        found = gator.answered(job)
        self.assertEqual(set(found), {*gator.LEANS, "none"})
        self.assertEqual(found["none"].shape, (5, 12 + len(gator.JOINTS)))
        again = gator.answered(job)
        for name, rows in found.items():
            np.testing.assert_allclose(again[name], rows, atol=1e-9)
        for row in (*(found[name] for name in gator.LEANS), *found["none"]):
            np.testing.assert_allclose(row[:3], one.joints[4, 0], atol=1e-9)
            np.testing.assert_allclose(row[9:12], one.joints[4, 3], atol=1e-6)
            for name, at in zip(gator.JOINTS, row[12:], strict=True):
                self.assertTrue(job.model.coordinates[name].low - 1e-9 <= at <= job.model.coordinates[name].high + 1e-9)
        self.assertGreater(np.ptp(found["none"][:, 13]), 1.0)

    def test_the_rule_departs_less_than_any_other_pose(self) -> None:
        one, job = self.job(seed=4, picks=6)
        found = gator.answered(job)
        spans = np.array([job.model.coordinates[name].high - job.model.coordinates[name].low for name in gator.JOINTS])
        for lean, toward in legs.leaning(ALLIGATOR, job.model).items():
            to = np.array([toward[name] for name in gator.JOINTS])
            cost = [float((((row[12:] - to) / spans) ** 2).sum()) for row in (found[lean], *found["none"], gator.recorded(one, 4))]
            self.assertLess(cost[0], min(cost[1:]))

    def test_leant_toward_the_recording_it_is_the_recording(self) -> None:
        one, job = self.job(leans=("hips",))
        toward = legs.leaning(ALLIGATOR, job.model)["hips"]
        moved = tuple((name, float(one.angles[4, j]) - toward[name]) for j, name in enumerate(gator.JOINTS))
        found = gator.answered(gator.Asked(ALLIGATOR, job.model, job.body, job.ground, leans=("hips",), moved=moved))
        self.assertEqual(set(found), {"hips", "none"})
        np.testing.assert_allclose(gator.measures(found["hips"], one, 4)[0, [0, 1, 3, 4, 5]], 0.0, atol=1e-3)

    def test_a_foot_out_of_reach_is_not_a_number(self) -> None:
        _, job = self.job(picks=1)
        far = np.array(job.ground)
        far[0, 3] += 5.0
        found = gator.answered(gator.Asked(ALLIGATOR, job.model, job.body, far, picks=1))
        self.assertTrue(all(np.isnan(found[name]).all() for name in gator.LEANS))
        self.assertEqual(len(found["none"]), 0)

    def test_the_measures_by_hand(self) -> None:
        one = self.steps[1]
        row = gator.recorded(one, 2)
        thigh = float(np.linalg.norm(one.joints[2, 1] - one.joints[2, 0]))
        moved = np.array(row)
        moved[3:6] = moved[:3] + [0.0, -thigh, 0.0]
        moved[6] += thigh / 2
        moved[13] += 7.0
        same, other = gator.measures(np.array([row, moved]), one, 2)
        np.testing.assert_allclose(same[[0, 1, *range(3, 11)]], 0.0, atol=1e-12)
        self.assertAlmostEqual(other[0], float(np.linalg.norm(moved[3:6] - one.joints[2, 1])) / thigh)
        self.assertAlmostEqual(other[1], 0.5)
        self.assertAlmostEqual(other[2], 0.0, places=5)
        np.testing.assert_allclose(other[3:], [0.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-9)
        way = one.joints[2, 1] - one.joints[2, 0]
        self.assertAlmostEqual(same[2], math.degrees(math.atan2(math.hypot(way[0], way[2]), -way[1])))

    def test_a_marker_off_its_place_is_loose_by_that(self) -> None:
        one = self.steps[0]
        spots = np.array(one.markers)
        world = [simm.placed(one.theirs, {name: float(column[k]) for name, column in one.asked.items()}) for k in range(len(spots))]
        for k, at in enumerate(world):
            for name in ("knee", "ankle"):
                spots[k, one.names.index(name)] = simm.moved(one.held_at[name][1][None], at[one.held_at[name][0]])[0]
        spots[:, one.names.index("knee"), 1] += 0.01
        found = gator.looseness(replace(one, markers=spots))
        self.assertAlmostEqual(found[0], 0.01 / float(np.linalg.norm(one.joints[0, 1] - one.joints[0, 0])))
        self.assertAlmostEqual(found[1], 0.0)

    def test_the_markers_fitted_afresh_come_back_to_the_angles_that_made_them(self) -> None:
        one = self.steps[1]
        world = [simm.placed(one.theirs, {name: float(column[k]) for name, column in one.asked.items()}) for k in range(len(one.times))]
        spots = np.array([[simm.moved(one.held_at[name][1][None], at[one.held_at[name][0]])[0] for name in one.names] for at in world])
        off, before, after = gator.fitted_at((replace(one, markers=spots), 3))
        self.assertLess(off, 1e-4)
        self.assertLess(max(before, after), 1e-7)
        off, before, after = gator.fitted_at((one, 3))
        self.assertGreater(off, 0.1)
        self.assertLess(after, before)

    def test_each_step_counts_once(self) -> None:
        steps = self.steps[:3]
        at = [[0, 1, 2], [0], [0]]

        def off(one: gator.Step, k: int, by: float) -> Array:
            row = gator.recorded(one, k)
            row[3] += by * float(np.linalg.norm(one.joints[k, 1] - one.joints[k, 0]))
            row[13] -= 10 * by
            return row

        by = {"upright": (0.8, 0.4, 0.7), "hips": (0.1, 0.5, 0.3), "middle": (0.2, 0.2, 0.2), "none": (0.45, 0.45, 0.45)}
        found = [{name: (off(one, k, by[name][n])[None] if name == "none" else off(one, k, by[name][n])) for name in by} for n, (one, moments) in enumerate(zip(steps, at, strict=True)) for k in moments]
        found[1]["upright"] = np.full(20, np.nan)
        said = gator.summed(steps, at, found)
        self.assertEqual((said["moments"], said["not_found"]), (5, 1))
        self.assertAlmostEqual(said["upright"]["knee"], 0.7)
        self.assertAlmostEqual(said["animals"]["al05"]["upright"], 0.6)
        self.assertAlmostEqual(said["animals"]["al07"]["upright"], 0.7)
        loose = [gator.looseness(one)[0] for one in steps]
        self.assertAlmostEqual(said["animals"]["al05"]["loose"], (loose[0] + loose[1]) / 2)
        self.assertAlmostEqual(said["animals"]["al07"]["loose"], loose[2])
        self.assertAlmostEqual(said["loose"]["knee"], sorted(loose)[1])
        self.assertAlmostEqual(said["upright"]["worst_step_knee"], 0.8)
        self.assertEqual([said[name]["steps_nearer_than_none"] for name in gator.LEANS], [1, 2, 3])
        self.assertAlmostEqual(said["none"]["knee"], 0.45)
        np.testing.assert_allclose(said["joints"]["Knee_Flexion"]["hips"], [3.0, -3.0])
        self.assertEqual(list(said["animals"]), ["al07", "al05"])
        self.assertEqual((said["animals"]["al05"]["steps"], said["animals"]["al07"]["weight_kg"]), (2, 1.5))
        self.assertAlmostEqual(said["animals"]["al05"]["hips"], 0.3)

    def test_the_swing_is_what_comes_before_the_step(self) -> None:
        self.assertEqual(gator.in_the_air(self.whole, self.steps), AIR)
        other = replace(self.whole, angles=self.whole.angles + 2.0)
        with self.assertRaisesRegex(SystemExit, "does not end"):
            gator.in_the_air(other, self.steps)
        with self.assertRaisesRegex(SystemExit, "does not end"):
            gator.in_the_air(self.steps[0], self.steps)

    def test_the_swing_is_told_apart(self) -> None:
        thigh = float(np.linalg.norm(self.whole.joints[0, 1] - self.whole.joints[0, 0]))
        found = []
        for k in range(len(self.whole.times)):
            row = gator.recorded(self.whole, k)
            row[3:6] = self.whole.joints[k, 1] + [0.0, (0.25 if k < AIR else 0.6 + 0.05 * (k - AIR)) * thigh, 0.0]
            found.append({**dict.fromkeys(gator.LEANS, row), "none": np.array([row, row])})
        said = gator.swung(self.whole, AIR, found)
        self.assertEqual(said["moments"], {"air": AIR, "ground": 9 - AIR})
        self.assertAlmostEqual(said["air"]["hips"], 0.25)
        self.assertAlmostEqual(said["ground"]["none"], 0.6 + 0.05 * 2.5)
        self.assertAlmostEqual(said["ground"]["hips"], 0.6 + 0.05 * 2.5)
        self.assertGreater(said["jumps"]["hips"], said["jumps"]["recorded"])

    def test_a_locked_joint_that_turns_and_another_deposit_are_refused(self) -> None:
        path = Path(self.folder.name) / "steps.zip"
        with self.assertRaisesRegex(SystemExit, "is not the deposit"):
            gator.opened(path)
        inside = {f"{gator.FOLDER}/osim/Alligator_hind_a_scaled.osim": written(), f"{gator.FOLDER}/osim/t_IK.mot": motion(stepped(4, 1.0), 3.0), f"{gator.FOLDER}/osim/t.trc": filmed(stepped(4, 1.0))}
        bent, short = Path(self.folder.name) / "bent.zip", Path(self.folder.name) / "short.zip"
        for file, changed in ((bent, {}), (short, {f"{gator.FOLDER}/osim/t_IK.mot": motion(stepped(5, 1.0))})):
            with zipfile.ZipFile(file, "w") as archive:
                for name, text in {**inside, **changed}.items():
                    archive.writestr(name, text)
        shin = Path(self.folder.name) / "shin.zip"
        with zipfile.ZipFile(shin, "w") as archive:
            for name, text in inside.items():
                straight = motion(stepped(4, 1.0)) if name.endswith("_IK.mot") else text
                archive.writestr(name, straight.replace("<Marker name='mt'><socket_parent_frame>/bodyset/Pes_digit<", "<Marker name='mt'><socket_parent_frame>/bodyset/Crus<"))
        for file, says in ((bent, "which its model locks"), (short, "5 moments of angles and 4 of markers"), (shin, "toe marker is on Crus")):
            with zipfile.ZipFile(file) as archive, self.assertRaisesRegex(SystemExit, says):
                gator.step(archive, "osim", "a", "t", 1.0)

    def test_the_bones_are_stretched_and_cut_in_triangles(self) -> None:
        np.testing.assert_allclose(self.shapes["bone.Crus.tibia_fibula.obj.points"][2], [1.0, 4.0, 0.0])
        self.assertEqual(self.shapes["bone.Thigh_proximal.Femur_proximal.obj.faces"].tolist(), [[0, 1, 2], [0, 2, 3]])
        self.assertEqual(sum(name.startswith("skin.") for name in self.shapes), 6)

    def test_the_whole_study_and_its_verify(self) -> None:
        where = Path(self.folder.name)
        rex = {"knee_from_upright_m": {"hips": 0.1, "middle": 0.2}}
        # The study is run once. That its answers come out the same again is asked of one moment, above.
        study, answers = gator.study, []

        def once(*told: Any) -> Any:
            if not answers:
                answers.append(study(*told))
            return copy.deepcopy(answers[0])

        with mock.patch.multiple(gator, SOURCE=self.source, MOMENTS=2, PICKS=2, FITTED=1, MOVED_AT=1, stood=lambda leg: rex, study=once):
            args = ["--steps", str(where / "steps.zip"), "--leg", "none", "--out", str(where / "gator.json"), "--poses", str(where / "poses.npz"), "--jobs", "1"]
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                gator.main(args)
                gator.main([*args, "--verify"])
            self.assertIn("4 steps of 3 alligators", said.getvalue())
            self.assertIn("agrees with", said.getvalue())
            table = json.loads((where / "gator.json").read_text())
            self.assertEqual(table["asked"]["steps"], 4)
            self.assertEqual(table["steps"]["moments"], 8)
            self.assertEqual(table["tyrannosaurus"], rex)
            self.assertEqual(set(table["moved"]["joints"]), {*ALLIGATOR.fold, *ALLIGATOR.hip})
            self.assertEqual(table["moved"]["moments"], 3)
            self.assertEqual(table["read"]["fits"], 4)
            # The markers were shaken, so the angles they were made from fit them worse than a fresh fit does.
            self.assertGreater(min(one["least_left_over"] for one in table["read"]["animals"].values()), 0.0)
            for name, (low, high) in table["ranges"].items():
                angles = np.concatenate([one.angles[:, gator.JOINTS.index(name)] for one in self.steps])
                np.testing.assert_allclose([low, high], [angles.min(), angles.max()], rtol=1e-3)
            table["steps"]["hips"]["knee"] += 0.05
            (where / "gator.json").write_text(json.dumps(table))
            with self.assertRaisesRegex(SystemExit, "steps.hips.knee"):
                gator.main([*args, "--verify"])
        with np.load(where / "poses.npz", allow_pickle=False) as drawn:
            self.assertEqual(int(drawn["air"]), AIR)
            for name in ("recorded", *gator.LEANS):
                self.assertEqual(drawn[f"{name}.world"].shape, (9, 5, 4, 4))
                # The knee of the picture is the knee of the table.
                np.testing.assert_allclose(drawn[f"{name}.world"][:, list(drawn["bodies"]).index("Crus"), :3, 3], drawn[f"{name}.joints"][:, 1], atol=1e-9)
                np.testing.assert_allclose(drawn[f"{name}.joints"][:, 0], self.whole.joints[:, 0], atol=1e-9)
            row = by_hand(dict(zip(FREE, stepped(9, 2.0)[4], strict=True)))
            np.testing.assert_allclose(drawn["recorded.world"][4, 1], row["Thigh_proximal"], atol=1e-9)

    def test_the_middle_one_is_taken_and_not_the_mean(self) -> None:
        self.assertEqual(gator.median(np.array([[1.0], [2.0], [9.0], [np.nan]])), [2.0])

    def test_every_moment_is_asked_of_its_own_animal_and_answered_to_it(self) -> None:
        """Answered with the recorded leg itself, every knee is in its place, but only if each answer is held to the moment it was asked of."""
        asked: list[gator.Asked] = []

        def answers(do: Any, jobs: Any, at_once: int) -> list[Any]:
            if do is not gator.answered:
                return [(0.0, 1.0, 1.0) for _ in jobs]
            out = []
            for job in jobs:
                one, k = next((step, k) for step in (*steps, self.whole) for k, at in enumerate(step.ground) if np.array_equal(job.ground, at) and np.array_equal(job.body, step.body[k]))
                asked.append(job)
                limits = gator.ranges(steps, one.animal)
                for name, (low, high) in limits.items():
                    self.assertEqual((job.model.coordinates[name].low, job.model.coordinates[name].high), (low, high))
                row = gator.recorded(one, k)
                out.append({**dict.fromkeys(gator.LEANS, row), "none": row[None]})
            return out

        # The last animal keeps to the middle of what the others did, but for its hip at one moment, which goes less far than any of theirs.
        others = np.vstack([one.angles for one in self.steps[:3]])
        angles = np.tile((others.min(axis=0) + others.max(axis=0)) / 2, (9, 1))
        angles[4, 0] = others[:, 0].min() - 5.0
        steps = [*self.steps[:3], replace(self.steps[3], angles=angles)]
        with mock.patch.multiple(gator, each=answers, MOMENTS=3, PICKS=1, stood=lambda leg: {}):
            table, moments = gator.study(steps, self.whole, Path("none"))
        self.assertEqual(len(moments), len(self.whole.times))
        for name in (*gator.LEANS, "none"):
            self.assertAlmostEqual(table["steps"][name]["worst_step_knee"], 0.0)
            self.assertAlmostEqual(table["swing"]["ground"][name], 0.0)
        out_of_range = []
        for one in steps:
            others = np.vstack([other.angles for other in steps if other.animal != one.animal])
            out_of_range += [bool(((one.angles[k] < others.min(axis=0)) | (one.angles[k] > others.max(axis=0))).any()) for k in gator.chosen(len(one.times), 3)]
        self.assertEqual(out_of_range[-3:], [False, True, False])
        self.assertAlmostEqual(table["asked"]["outside"], sum(out_of_range) / len(out_of_range))

    def test_a_middle_moved_the_right_way_is_told_first_down_then_up(self) -> None:
        among = {animal: gator.ranges(self.steps, animal) for animal in ("al05", "al07", "al10")}
        asked: list[gator.Asked] = []

        def answers(do: Any, jobs: Any, at_once: int) -> list[dict[str, Array]]:
            asked.extend(jobs)
            out = []
            for job in jobs:
                one = next(step for step in self.steps if any(np.array_equal(job.ground, at) for at in step.ground))
                k = next(k for k, at in enumerate(one.ground) if np.array_equal(job.ground, at))
                row = gator.recorded(one, k)
                row[3] += (0.5 + sum(by for _, by in job.moved) / 100) * float(np.linalg.norm(one.joints[k, 1] - one.joints[k, 0]))
                out.append({"hips": row})
            return out

        with mock.patch.object(gator, "each", answers):
            said = gator.moves(self.steps, among, 1)
        self.assertEqual(len(asked), 3 * gator.MOVED_AT * 13)
        self.assertAlmostEqual(said["as_it_is"], 0.5)
        for pair in said["joints"].values():
            np.testing.assert_allclose(pair, [0.3, 0.7])
        self.assertTrue(all(one.leans == ("hips",) and one.picks == 0 for one in asked))


class Stood(unittest.TestCase):
    def test_a_pose_that_is_not_the_standing_studys_is_refused(self) -> None:
        from bones.made_up import PAIR

        model = simm.read_joints(PAIR)
        st = gator.bones_stand.stance(model, "hips", ("floor", "floor_L"), "floor", ("ankle_angle",), ("roll",))
        pair = legs.Leg("made up", legs.BIRDS, "hips", "floor", ("hip_extension", "knee_angle", "ankle_angle"), ("hip_abduction", "hip_rotation"), ("knee_varus", "roll"), "hips", ("thigh", "shin", "foot"), "knee_angle")
        with tempfile.TemporaryDirectory() as folder:
            found, out = Path(folder) / "bones.json", Path(folder) / "stand.json"
            found.write_text(json.dumps({"sources": {"leg": {}}}))
            held = legs.posed(pair, model, stand.moved(st.rest, (0.0, -0.02, 0.0), 0.0, 0.0, 0.0, st.pivot), st.plants["floor"], legs.leaning(pair, model)["upright"])
            self.assertTrue(held.least)
            for off in (0.0, 0.5):
                values = {**held.values, pair.fold[0]: held.values[pair.fold[0]] + off}
                out.write_text(json.dumps({"poses": {"folded": {"by": [0.0, -0.02, 0.0], "turn": [0.0, 0.0, 0.0], "values": values}}}))
                with (
                    mock.patch.multiple(gator.bones_stand, FOUND=found, OUT=out, joints=lambda path, source: model, stance=lambda model: st),
                    mock.patch.multiple(gator, TYRANNOSAURUS=pair, REX=("thigh", "shin")),
                ):
                    if off:
                        with self.assertRaisesRegex(SystemExit, "does not come to the pose"):
                            gator.stood(Path("none"))
                    else:
                        said = gator.stood(Path("none"))
                        self.assertAlmostEqual(said["hips_down_m"], 0.02)
                        self.assertEqual(set(said["knee_from_upright_m"]), {"hips", "middle"})
                        knees = {name: simm.placed(model, said["poses"][name], "hips")["shin"][:3, 3] for name in gator.LEANS}
                        for name, off_m in said["knee_from_upright_m"].items():
                            self.assertGreater(off_m, 1e-4)
                            self.assertAlmostEqual(off_m, float(np.linalg.norm(knees[name] - knees["upright"])))
                        with mock.patch.object(gator.legs, "posed", lambda *told: replace(held, least=False)), self.assertRaisesRegex(SystemExit, "was not posed"):
                            gator.stood(Path("none"))


if __name__ == "__main__":
    unittest.main()
