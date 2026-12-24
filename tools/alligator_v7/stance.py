"""Measured stance-phase femur angles as hip poses of this model (mm, degrees).

Angles: Iijima, Munteanu, Elsey & Blob 2021, doi:10.1242/jeb.242990, data
doi:10.6084/m9.figshare.16669747, CC BY 4.0. Skin markers on the right
hindlimb, stance only, 21 points from touchdown to toe-off.

How the paper's angles are read here. Its Methods give a zero pose with the
limb straight out to the side: x along the femur and pointing sideways, y
pointing backward, z pointing down and lying in the plane of the hip, knee
and ankle markers. The order is z, y, x with right-hand signs. From that:

- z turns sideways toward backward, so positive is retraction.
- y turns sideways toward upward, so positive is abduction and negative is
  the femur below horizontal.
- x turns backward toward downward. At zero the lower leg folds straight
  down. Negative values swing it backward.

The paper does not state these signs, says nothing on whether the angles
are taken against the trunk or the ground, and does not say whether the
order is about moving axes. This file assumes moving axes, the usual
meaning of a joint coordinate system, and takes the paper's backward and
downward for this model's sacral axis and the perpendicular to it. The
paper's femur axis joins skin markers. Here it joins the fitted head centre
and knee centre. The plane of hip, knee and ankle is taken as the plane the
knee folds in, square to the fitted condylar axis.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "alligator_v6")]
import measured

# The study's X runs to the tail. Flip it for the animal as it is: X to the
# head, Y left, Z up. The left femur's rest vertices are a Y-mirrored copy.
UNMIRROR = np.diag([-1.0, 1, 1, 1])
MIRROR_Y = np.diag([1.0, -1, 1, 1])
# The paper's axes (sideways, backward, down) in the standard's pelvis axes
# (toward the head, down, to the left), for a right limb.
TO_PELVIS = np.array([[0.0, -1, 0], [0, 0, 1], [-1, 0, 0]])
# The standard's femur axes (to the knee, toward the fold of the knee, the
# third) in the paper's femur axes (along the femur, y, in the limb's plane).
TO_FEMUR = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
KEYS = ("retraction", "abduction", "long_axis_rotation")


def curves(path, size):
    """Mean retraction, abduction and rotation at 21 points of stance."""
    book = measured.workbook(path)
    out = []
    for name in measured.SHEETS:
        rows = [t[3] for t in measured.trials(book[name]) if t[0] == size]
        out.append(
            [np.mean([r[j] for r in rows if r[j] is not None]) for j in range(21)]
        )
    return np.array(out).T


def standard_rotation(retraction, abduction, rotation):
    """The femur's axes in the pelvis's, both as the standard defines them."""
    paper = Rotation.from_euler(
        "ZYX", [retraction, abduction, rotation], degrees=True
    ).as_matrix()
    return TO_PELVIS @ paper @ TO_FEMUR


def paper_angles(rotation):
    """Inverse of `standard_rotation`."""
    paper = TO_PELVIS.T @ rotation @ TO_FEMUR.T
    return Rotation.from_matrix(paper).as_euler("ZYX", degrees=True)


def femur_transform(frames_, rotation, shift=(0.0, 0, 0)):
    """Study-frame matrix that poses the resting right femur.

    The femoral head's fitted centre goes to the socket's fitted centre plus
    `shift` along the pelvis's axes. The measured angles carry no shift.
    """
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = shift
    target = frames_["pelvis"] @ pose
    return UNMIRROR @ target @ np.linalg.inv(frames_["femur"]) @ UNMIRROR


def hip_from(frames_, table, plane):
    """`hip(sign, t)` for the deformation, from 21 rows of paper angles.

    The left femur is the right one half a loop later, mirrored in the
    pelvis's plane. Its rest vertices are the old Y-mirrored copy.
    """
    spline = PchipInterpolator(np.linspace(0, 1, len(table)), table)
    s = plane["reflection"]

    def right(t):
        return femur_transform(frames_, standard_rotation(*spline(t)))

    def hip(sign, t):
        m = right(t) if sign < 0 else s @ right(1 - t) @ MIRROR_Y
        return m[:3, :3], m[:3, 3]

    hip.angles = spline
    return hip
