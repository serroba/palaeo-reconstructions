"""V5's invented hip swing, and V6's seating of the left hip (mm, degrees).

`hip(sign, t)` is V5's motion, from its `hip.py`: a rotation and a shift for
the femur of one side at a point `t` of the loop. `seated` is V6's change,
from its `motion.py`: the left femur moves as the right one mirrored in the
pelvis's own plane. Nothing here is measured. The measured angles are in
`stance`.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from . import frames

STEPS = 41
U = np.linspace(0, 1, STEPS)
T = U**2 * (3 - 2 * U)
SWEEP = 22

MIRROR_Y = np.diag([1.0, -1, 1, 1])
# V5's estimate of the right hip centre. The femoral head is not spherical and
# its cartilage is absent from the CT surface, so this stays an estimate.
HIP_R = np.array([-44.0, -29.0, -2.0])
PELVIS_FROM_X = -75.0
# V1's `world()`, in its `compare.py`: file (x, y, z) to study
# (-z, x, y). One flipped axis makes the study a mirror image of the file.
FILE_TO_STUDY = np.array([[0, 0, -1], [1, 0, 0], [0, 1, 0]])
assert np.linalg.det(FILE_TO_STUDY) == -1
# Flip the study's X to get the animal as it is: X to the head, Y left, Z up.
UNMIRROR = np.diag([-1.0, 1, 1, 1])


def hip(sign, t):
    # X increases toward the tail. Negative Y is the anatomical right.
    sweep = SWEEP * (1 - 2 * t) * sign
    adduction = 5 + 3 * sweep / SWEEP
    center = np.array([-44.0, sign * 29.0, -2.0])
    offset = np.array([1.0 * sweep / SWEEP, 3.6 if sign > 0 else 0, 0])
    rot = Rotation.from_euler(
        "xz", [-sign * adduction, -sign * sweep], degrees=True
    ).as_matrix()
    return rot, center + offset - rot @ center


def matrix(r, d):
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = d
    return m


def pelvic_plane(torso):
    return frames.sagittal_plane(torso[torso[:, 0] > PELVIS_FROM_X])


def seated(plane, right=hip):
    """Hip transform with the left femur mirrored across the pelvic plane.

    `right(-1, t)` moves the real right femur. The left femur is that same
    motion half a cycle later, reflected across the fitted plane. Its rest
    vertices are the old Y-mirrored copy, so undo that mirror first.
    """
    s = plane["reflection"]

    def hip(sign, t):
        if sign < 0:
            return right(-1, t)
        m = s @ matrix(*right(-1, 1 - t)) @ MIRROR_Y
        return m[:3, :3], m[:3, 3]

    return hip
