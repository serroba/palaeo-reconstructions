"""Hip frames, landmarks and joint angles from V6's stand-in landmarks (mm, degrees).

From V6's `motion.py`, unchanged. V7 fits spheres and cylinders instead, in
`landmarks`, and keeps these for comparison.
"""

import numpy as np

from . import frames, swing
from .swing import HIP_R, MIRROR_Y, PELVIS_FROM_X, UNMIRROR, matrix


def hip_frames(plane, landmarks):
    """Right hip frames after Gatesy et al. 2022, in unmirrored millimetres.

    doi:10.1111/joa.13635. Pelvis side: Z from the right hip centre to the
    left, Y = Z × the cranial axis, so ventral, X cranial. Femur side: X from
    the head to the knee, Y = X × the condylar axis with lateral positive,
    Z = X × Y. The paper fits spheres to both sockets and the femoral head
    and cylinders to the sacral centra and the condyles. Here the hip centre
    is V5's estimate, the cranial axis is the long axis of the study laid in
    the pelvic plane, and the knee comes from the distal femur's own shape.
    """
    s = plane["reflection"]
    hip_l = s[:3, :3] @ HIP_R + s[:3, 3]
    u = UNMIRROR[:3, :3]
    fixed = frames.frame(u @ HIP_R, u @ (hip_l - HIP_R), [1.0, 0, 0], "zxy")
    shaft = u @ (landmarks["knee"] - HIP_R)
    moving = frames.frame(
        u @ HIP_R, shaft, np.cross(shaft, u @ landmarks["condyles"]), "xyz"
    )
    return {"pelvis": fixed, "femur": moving, "hip_l": hip_l}


def display(plane, hip_l):
    """Study coordinates to an upright, unmirrored view of the animal.

    The study frame came from V1's `world()`, which permutes the file's axes
    and flips one of them. That is a reflection, so every study since V1 shows
    a mirror image. This matrix undoes it and stands the pelvis upright:
    X toward the tail, Y toward the animal's right, Z up, origin between the hips.
    """
    n = plane["normal"]
    x = np.array([1.0, 0, 0])
    x -= (x @ n) * n
    x /= np.linalg.norm(x)
    rows = np.array([x, -n, np.cross(x, n)])
    assert np.isclose(np.linalg.det(rows), -1)
    m = np.eye(4)
    m[:3, :3] = rows
    m[:3, 3] = -rows @ ((HIP_R + hip_l) / 2)
    return m


def roll_along_body(torso, tail):
    """Roll of the fitted symmetry plane about the long axis, region by region."""
    out = {}
    for name, pts in [
        ("chest, x < -200", torso[torso[:, 0] < -200]),
        ("lumbar, -140 < x < -75", torso[(torso[:, 0] > -140) & (torso[:, 0] < -75)]),
        ("pelvis, x > -75", torso[torso[:, 0] > PELVIS_FROM_X]),
        ("tail base, x < 60", tail[tail[:, 0] < 60]),
    ]:
        n = frames.sagittal_plane(pts)["normal"]
        out[name] = {
            "roll_deg": float(np.degrees(np.arctan2(n[2], n[1]))),
            "yaw_deg": float(np.degrees(np.arcsin(n[0]))),
        }
    return out


def head_sphere(f0):
    """Least-squares sphere on the proximal right femur, to show it is a poor fit."""
    right = f0[f0[:, 1] < 0]
    head = right[(np.linalg.norm(right - HIP_R, axis=1) < 9) & (right[:, 1] > -31)]
    a = np.c_[2 * head, np.ones(len(head))]
    x = np.linalg.lstsq(a, (head**2).sum(1), rcond=None)[0]
    radius = float(np.sqrt(x[3] + x[:3] @ x[:3]))
    miss = np.linalg.norm(head - x[:3], axis=1) - radius
    return {
        "centre_mm": x[:3].tolist(),
        "radius_mm": radius,
        "rms_mm": float(np.sqrt((miss**2).mean())),
        "points": len(head),
    }


def right_landmarks(f0):
    """Knee centre and condylar axis of the right femur from its own shape."""
    r = f0[f0[:, 1] < 0]
    c = r.mean(0)
    axis = np.linalg.svd(r - c)[2][0]
    axis *= -np.sign(axis[1])
    t = (r - c) @ axis
    distal = r[t > t.max() - 9]
    spread = distal - distal.mean(0)
    spread -= np.outer(spread @ axis, axis)
    values, vectors = np.linalg.eigh(np.cov(spread.T))
    wide = vectors[:, -1] * np.sign(vectors[2, -1])
    return {
        "knee": distal.mean(0),
        "condyles": wide,
        "condyle_ratio": float(np.sqrt(values[-1] / values[-2])),
        "length": float(t.max() - t.min()),
    }


def scan_pose(fr, marks, plane):
    """The right femur as scanned, in the upright frame: X tail, Y right, Z up."""
    up = display(plane, fr["hip_l"])[:3, :3]
    shaft = up @ (marks["knee"] - HIP_R)
    shaft /= np.linalg.norm(shaft)
    wide = up @ marks["condyles"]
    return {
        "shaft": shaft.tolist(),
        "condylar_axis": wide.tolist(),
        "shaft_above_horizontal_deg": float(np.degrees(np.arcsin(shaft[2]))),
        "shaft_behind_sideways_deg": float(np.degrees(np.arctan2(shaft[0], shaft[1]))),
        "condylar_axis_from_vertical_deg": float(np.degrees(np.arccos(abs(wide[2])))),
    }


def trajectory(hip, sign, frames_, plane):
    """Extension, abduction, external rotation and the head's shift, per frame.

    The left side is mirrored back across its plane first. Equal movements
    then give equal numbers on both sides, as the standard intends.
    """
    rows = []
    for t in swing.T:
        m = matrix(*hip(sign, t))
        if sign > 0:
            m = plane @ m @ MIRROR_Y
        angles, shift = frames.joint_coordinates(
            frames_["pelvis"], UNMIRROR @ m @ UNMIRROR @ frames_["femur"]
        )
        rows.append([*angles, *shift])
    return np.array(rows)


def posture(hip, marks, plane, hip_l):
    """Where the right femur points through the loop, in everyday terms.

    Degrees below horizontal follow Reilly et al. 2005: 0 is straight out to
    the side, 90 is straight down. Degrees behind sideways are positive
    toward the tail. Both stay well conditioned in a sprawl, where the
    standard's first and third angles do not.
    """
    up = display(plane, hip_l)[:3, :3]
    rows = []
    for t in swing.T:
        r, _ = hip(-1, t)
        shaft = up @ r @ (marks["knee"] - HIP_R)
        shaft /= np.linalg.norm(shaft)
        rows.append(
            [
                -np.degrees(np.arcsin(shaft[2])),
                np.degrees(np.arctan2(shaft[0], shaft[1])),
            ]
        )
    return np.array(rows)
