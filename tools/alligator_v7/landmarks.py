"""Hip frames from fitted spheres and cylinders, after Gatesy et al. 2022 (mm).

Run from build/alligator-v7 with the earlier builds beside it. Replaces V6's
three stand-in landmarks. Every selection below is a choice. The paper's
authors pick articular surfaces by hand. Here each surface is picked by a
stated rule, and the fit is repeated with looser and tighter rules to show
how far the result moves.
"""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "alligator_v6")]
import frames
import motion
import shapes

v5 = motion.v5
UNMIRROR = motion.UNMIRROR[:3, :3]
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
    marks = motion.right_landmarks(f0)
    shaft = marks["knee"] - motion.HIP_R
    shaft /= np.linalg.norm(shaft)
    t = (right - motion.HIP_R) @ shaft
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
    plane = motion.pelvic_plane(torso)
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
    heads, knees, tilts = [], [], []
    for cut in (5.0, 7.0, 9.0, 11.0):
        heads.append(femur_ends(f0, head_mm=cut)[0]["centre"])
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
        for along in ((-62.0, -30.0), (-60.0, -32.0)):
            whole.append(
                tilt(
                    sacrum(
                        torso, plane, {"along": along, "beside": beside, "above": above}
                    )
                )
            )
        for along in ((-62.0, -46.0), (-46.0, -30.0)):
            single.append(
                tilt(
                    sacrum(
                        torso, plane, {"along": along, "beside": beside, "above": above}
                    )
                )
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


def main():
    t = v5.load("bone", "Torso")
    torso = v5.frame(t, 0)
    f0 = v5.frame(v5.load("bone", "RFemur"), 0)
    fit = fitted(torso, t["f"], f0)
    plane = fit["plane"]
    s = plane["reflection"]
    x, n, up = pelvic_axes(plane)
    marks = motion.right_landmarks(f0)
    old = motion.hip_frames(plane, marks)
    new = fit["frames"]
    v6_left = s[:3, :3] @ motion.HIP_R + s[:3, 3]
    mirrored = s[:3, :3] @ fit["socket_r"]["centre"] + s[:3, 3]
    rows = {"v6_stand_ins": [], "fitted": []}
    for name, fr in (("v6_stand_ins", old), ("fitted", new)):
        for time in v5.T:
            m = motion.matrix(*v5.hip(-1, time))
            angles, shift = frames.joint_coordinates(
                fr["pelvis"], motion.UNMIRROR @ m @ motion.UNMIRROR @ fr["femur"]
            )
            rows[name].append([*angles, *shift])
    a, b = (np.array(rows[k]) for k in ("v6_stand_ins", "fitted"))
    pitch = np.degrees(np.arcsin(fit["sacrum"]["axis"] @ up))
    report = {
        "units": "study millimetres unless a key says otherwise",
        "convention": "Gatesy et al. 2022, doi:10.1111/joa.13635",
        "rules": {
            "sacrum": SACRUM,
            "socket": SOCKET,
            "head_mm": HEAD_MM,
            "knee_mm": KNEE_MM,
        },
        "socket_right": plain(fit["socket_r"]),
        "socket_left": plain(fit["socket_l"]),
        "femoral_head": plain(fit["head"]),
        "sacral_cylinder": plain(fit["sacrum"]),
        "condylar_cylinder": plain(fit["knee"]),
        "spread_when_rules_change": spread(torso, fit["normals"], f0, fit),
        "moved_from_v6_stand_ins": {
            "socket_centre_from_v5_hip_centre_mm": float(
                np.linalg.norm(fit["socket_r"]["centre"] - motion.HIP_R)
            ),
            "head_centre_from_v5_hip_centre_mm": float(
                np.linalg.norm(fit["head"]["centre"] - motion.HIP_R)
            ),
            "head_centre_from_socket_centre_mm": float(
                np.linalg.norm(fit["head"]["centre"] - fit["socket_r"]["centre"])
            ),
            "knee_centre_mm": float(
                np.linalg.norm(fit["knee"]["centre"] - marks["knee"])
            ),
            "knee_axis_deg": float(
                np.degrees(
                    np.arccos(min(1, abs(fit["knee"]["axis"] @ marks["condyles"])))
                )
            ),
            "sacral_axis_from_body_axis_deg": float(
                np.degrees(np.arccos(min(1, abs(fit["sacrum"]["axis"] @ x))))
            ),
            "sacral_axis_pitch_deg_nose_up_positive": float(pitch),
            "sacral_axis_out_of_pelvic_plane_deg": float(
                np.degrees(np.arcsin(abs(fit["sacrum"]["axis"] @ n)))
            ),
        },
        "left_socket_check": {
            "fitted_left_from_mirrored_right_mm": float(
                np.linalg.norm(fit["socket_l"]["centre"] - mirrored)
            ),
            "fitted_left_from_v6_left_hip_centre_mm": float(
                np.linalg.norm(fit["socket_l"]["centre"] - v6_left)
            ),
            "fitted_left_from_v5_left_hip_centre_mm": float(
                np.linalg.norm(fit["socket_l"]["centre"] - [-44.0, 32.6, -2.0])
            ),
        },
        "frames": {k: v.tolist() for k, v in new.items()},
        "columns": [
            "extension_deg",
            "abduction_deg",
            "external_rotation_deg",
            "cranial_mm",
            "ventral_mm",
            "medial_mm",
        ],
        "v5_swing_right_hip": rows,
        "abduction_change_deg": [
            float(abs(a[:, 1] - b[:, 1]).min()),
            float(abs(a[:, 1] - b[:, 1]).max()),
        ],
    }
    Path("landmarks.json").write_text(json.dumps(report, indent=2) + "\n")
    for k in (
        "socket_right",
        "socket_left",
        "femoral_head",
        "sacral_cylinder",
        "condylar_cylinder",
    ):
        f = report[k]
        print(
            f"{k:18s} centre {np.round(f['centre'], 2)} r {f['radius']:.2f} rms {f['rms']:.2f} n {f['count']}"
        )
    for k in (
        "spread_when_rules_change",
        "moved_from_v6_stand_ins",
        "left_socket_check",
    ):
        print(k, {a: round(b, 2) for a, b in report[k].items()})
    for i in (0, 20, 40):
        print("frame", i + 1, "stand-ins", a[i].round(1), "fitted", b[i].round(1))


if __name__ == "__main__":
    main()
