"""Hip frames from fitted spheres and cylinders, after Gatesy et al. 2022 (mm).

Replaces V6's three stand-in landmarks. `tools/alligator_v7/landmarks_v7.py`
writes the report. Every selection below is a choice. The paper's
authors pick articular surfaces by hand. Here each surface is picked by a
stated rule, and the fit is repeated with looser and tighter rules to show
how far the result moves.
"""

import numpy as np
import trimesh

from . import frames, joints, shapes, swing

UNMIRROR = swing.UNMIRROR[:3, :3]
# Both sacral vertebrae, by where their ribs meet the ilia.
SACRUM = {"along": (-62.0, -30.0), "beside": 7.0, "above": (0.0, 13.0)}
SOCKET = {"reach": 11.0, "facing": 0.3}
HEAD_MM = 7.0
KNEE_MM = 8.0


def pelvic_axes(plane):
    """Tailward, leftward and upward unit vectors with the pelvis upright."""
    n = plane["normal"]
    x = np.array([1.0, 0, 0])
    x -= (x @ n) * n
    x /= np.linalg.norm(x)
    up = np.cross(x, n)
    return x, n, up * np.sign(up[2])


def sacrum(torso, plane, rule=None):
    rule = rule or SACRUM
    x, n, up = pelvic_axes(plane)
    a, u, w = torso @ x, torso @ n - plane["offset"], torso @ up
    mask = (
        (a > rule["along"][0])
        & (a < rule["along"][1])
        & (abs(u) < rule["beside"])
        & (w > rule["above"][0])
        & (w < rule["above"][1])
    )
    # Positive toward the head, as the paper has it. The study's X runs tailward.
    return shapes.fit_cylinder(torso[mask], -x)


def femur_ends(f0, head_mm=HEAD_MM, knee_mm=KNEE_MM):
    right = f0[f0[:, 1] < 0]
    marks = joints.right_landmarks(f0)
    shaft = marks["knee"] - swing.HIP_R
    shaft /= np.linalg.norm(shaft)
    t = (right - swing.HIP_R) @ shaft
    head = shapes.fit_sphere(right[t < t.min() + head_mm])
    knee = shapes.fit_cylinder(right[t > t.max() - knee_mm], marks["condyles"])
    return head, knee


def sockets(torso, normals, plane, start, rule=None):
    rule = rule or SOCKET
    s = plane["reflection"]
    right = shapes.fit_socket(torso, normals, start, rule["reach"], rule["facing"])
    left = shapes.fit_socket(
        torso, normals, s[:3, :3] @ start + s[:3, 3], rule["reach"], rule["facing"]
    )
    return right, left


def hip_frames(right, left, sacral, head, knee):
    """Right hip frames in unmirrored millimetres: X to the head, Y left, Z up.

    Pelvis side at the socket centre: Z to the left socket, Y = Z x the
    sacral axis, so ventral, X cranial. Femur side at the head centre: X to
    the knee, Y = X x the condylar axis with lateral positive, Z = X x Y.
    """
    u = UNMIRROR
    fixed = frames.frame(
        u @ right["centre"],
        u @ (left["centre"] - right["centre"]),
        u @ sacral["axis"],
        "zxy",
    )
    shaft = u @ (knee["centre"] - head["centre"])
    moving = frames.frame(
        u @ head["centre"], shaft, np.cross(shaft, u @ knee["axis"]), "xyz"
    )
    return {"pelvis": fixed, "femur": moving}


def fitted(torso, faces, f0):
    plane = swing.pelvic_plane(torso)
    normals = trimesh.Trimesh(torso, faces, process=False).vertex_normals
    head, knee = femur_ends(f0)
    right, left = sockets(torso, normals, plane, head["centre"])
    sacral = sacrum(torso, plane)
    return {
        "plane": plane,
        "normals": normals,
        "head": head,
        "knee": knee,
        "socket_r": right,
        "socket_l": left,
        "sacrum": sacral,
        "frames": hip_frames(right, left, sacral, head, knee),
    }


def spread(torso, normals, f0, fit):
    """How far each landmark moves when its selection rule is loosened or tightened."""
    plane = fit["plane"]
    out = {}
    centres = []
    for reach in (10.0, 11.0, 12.0):
        for facing in (0.2, 0.3, 0.4):
            r, _ = sockets(
                torso,
                normals,
                plane,
                fit["head"]["centre"],
                {"reach": reach, "facing": facing},
            )
            centres.append(r["centre"])
    out["socket_centre_mm"] = float(
        np.linalg.norm(np.array(centres) - fit["socket_r"]["centre"], axis=1).max()
    )
    heads = [femur_ends(f0, head_mm=cut)[0]["centre"] for cut in (5.0, 7.0, 9.0, 11.0)]
    knees, tilts = [], []
    for cut in (6.0, 8.0, 10.0, 12.0):
        k = femur_ends(f0, knee_mm=cut)[1]
        knees.append(k["centre"])
        tilts.append(
            np.degrees(np.arccos(min(1, abs(k["axis"] @ fit["knee"]["axis"]))))
        )
    out["head_centre_mm"] = float(
        np.linalg.norm(np.array(heads) - fit["head"]["centre"], axis=1).max()
    )
    out["knee_centre_mm"] = float(
        np.linalg.norm(np.array(knees) - fit["knee"]["centre"], axis=1).max()
    )
    out["knee_axis_deg"] = float(max(tilts))
    whole, single = [], []
    tilt = lambda s: np.degrees(
        np.arccos(min(1, abs(s["axis"] @ fit["sacrum"]["axis"])))
    )
    for beside, above in ((7.0, (0.0, 13.0)), (6.0, (1.0, 12.0)), (8.0, (-1.0, 14.0))):
        box = {"beside": beside, "above": above}
        whole.extend(
            tilt(sacrum(torso, plane, {"along": along, **box}))
            for along in ((-62.0, -30.0), (-60.0, -32.0))
        )
        single.extend(
            tilt(sacrum(torso, plane, {"along": along, **box}))
            for along in ((-62.0, -46.0), (-46.0, -30.0))
        )
    out["sacral_axis_deg"] = float(max(whole))
    out["sacral_axis_one_vertebra_alone_deg"] = float(max(single))
    return out


def plain(fit):
    return {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in fit.items()
        if k != "mask"
    }
