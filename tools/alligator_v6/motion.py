"""V5 as control and V6 with the left hip seated by the pelvis's own symmetry (mm).

Run from build/alligator-v6 with ../alligator-v4 and ../alligator-v5 present.
The deformation is V5's. This file only changes where the femurs are.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frames

spec = importlib.util.spec_from_file_location("v5", HERE.parent / "alligator_v5/hip.py")
v5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v5)

CONTROL = Path("../alligator-v5")
OUT = Path("assets")
MIRROR_Y = np.diag([1.0, -1, 1, 1])
# V5's estimate of the right hip centre. The femoral head is not spherical and
# its cartilage is absent from the CT surface, so this stays an estimate.
HIP_R = np.array([-44.0, -29.0, -2.0])
PELVIS_FROM_X = -75.0
# V1's `world()` in tools/alligator/compare.py: file (x, y, z) to study
# (-z, x, y). One flipped axis makes the study a mirror image of the file.
FILE_TO_STUDY = np.array([[0, 0, -1], [1, 0, 0], [0, 1, 0]])
assert np.linalg.det(FILE_TO_STUDY) == -1
# Flip the study's X to get the animal as it is: X to the head, Y left, Z up.
UNMIRROR = np.diag([-1.0, 1, 1, 1])


def matrix(r, d):
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = d
    return m


def pelvic_plane(torso):
    return frames.sagittal_plane(torso[torso[:, 0] > PELVIS_FROM_X])


def seated(plane, right=v5.hip):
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


def deform(hip, sides=(-1, 1), steps=None):
    """V5's deformation for any hip transform. Returns surfaces and measures."""
    v4 = v5.BASE
    bones, previous = {}, {}
    for k, n in json.loads((v4 / "manifest.json").read_text()):
        if k == "v3":
            continue
        (bones if k == "bone" else previous)[n] = v5.load(k, n)
    fem = bones["RFemur"]
    f0 = v5.frame(fem, 0)
    side = np.where(f0[:, 1] < 0, -1, 1)

    def move(v, sign, t):
        r, d = hip(sign, t)
        return v @ r.T + d

    def femora(v, t, which=side):
        return np.where((which < 0)[:, None], move(v, -1, t), move(v, 1, t))

    fixed = []
    for n in ["Torso", "Caudal"]:
        d = bones[n]
        v = v5.frame(d, 0)
        fixed.append(v5.samples(v, d["f"][v[d["f"], 0].min(1) < 40]))
    probes = v5.samples(f0, fem["f"])
    probe_side = np.where(probes[:, 1] < 0, -1, 1)
    insert = {a["muscle"]: a for a in v5.ANCHORS if a["role"] == "Insertion"}
    results = {n: [] for n in previous}
    metrics = {}
    poses = []
    times = v5.T if steps is None else v5.T[list(steps)]
    for t in times:
        pose = femora(f0, t)
        poses.append(pose)
        rigid = np.vstack([*fixed, femora(probes, t, probe_side)])
        for sign in sides:
            letter = "R" if sign < 0 else "L"
            points = rigid
            for group in ("brevis", "longus"):
                n = f"{letter} Caudofemoralis {group}"
                d = previous[n]
                v = v5.frame(d, t)
                f = d["f"]
                anchor = insert[n]["bone_vertex"]
                target = v5.volume(v5.frame(d, 0), f)
                m = v5.reshape(
                    v,
                    f,
                    sign,
                    group == "brevis",
                    pose[anchor] - f0[anchor],
                    cKDTree(points),
                    target,
                )
                results[n].append(m)
                if group == "brevis":
                    points = np.vstack([rigid, v5.samples(m, f)])
                _, area0 = v5.measure(v5.frame(d, 0))
                idx = 12 if group == "brevis" else 11
                length, area = v5.measure(m)
                metrics.setdefault(n, []).append(
                    {
                        "length_mm": length,
                        "area_mm2": area[idx],
                        "area_change_pct": 100 * (area[idx] / area0[idx] - 1),
                        "drift_pct": 100 * (v5.volume(m, f) / target - 1),
                    }
                )
        for a in v5.ANCHORS:
            host = a["muscle"]
            if not results[host] or len(results[host]) != len(poses):
                continue
            p = results[host][-1][a["v4_vertex"]]
            old = v5.frame(previous[a["id"]], t)
            if a["bone"] == "RFemur":
                old = move(old, -1 if host.startswith("R") else 1, t)
            w = np.r_[
                1, np.repeat(np.linspace(1, 0, (len(old) - 2) // 12 + 2)[1:-1], 12), 0
            ]
            results[a["id"]].append(old + w[:, None] * (p - old[0]))
    return {
        "femur": poses,
        "surfaces": {n: r for n, r in results.items() if r},
        "faces": {n: previous[n]["f"] for n in previous} | {"RFemur": fem["f"]},
        "measures": metrics,
    }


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
    for t in v5.T:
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
    for t in v5.T:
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


def main():
    OUT.mkdir(exist_ok=True)
    manifest = []

    def emit(k, n, v, f):
        np.savez(
            OUT / f"{k}-{n}.npz", frames=np.asarray(v, "<f4"), f=np.asarray(f, "<i4")
        )
        manifest.append([k, n])

    control = {}
    for k, n in json.loads((CONTROL / "manifest.json").read_text()):
        if k == "v4":
            continue
        d = dict(np.load(CONTROL / "assets" / f"{k}-{n}.npz"))
        if k == "v5":
            control[n] = d
        emit(k, n, d["frames"], d["f"])

    rest = v5.load("bone", "RFemur")
    np.savez(OUT / "rest-RFemur.npz", frames=rest["frames"], f=rest["f"])
    torso = v5.frame(v5.load("bone", "Torso"), 0)
    plane = pelvic_plane(torso)
    hip6 = seated(plane)
    new = deform(hip6)
    emit("v6", "RFemur", new["femur"], new["faces"]["RFemur"])
    for n, rows in new["surfaces"].items():
        emit("v6", n, rows, new["faces"][n])

    # The right side has the real CT femur and must not change.
    worst = 0.0
    for n, d in control.items():
        got = np.load(OUT / f"v6-{n}.npz")["frames"]
        if n == "RFemur":
            right = d["frames"][0][:, 1] < 0
            worst = max(worst, float(abs(got[:, right] - d["frames"][:, right]).max()))
        elif n.startswith("R ") or n[:2] in ("01", "02", "03", "04", "09", "10", "11"):
            worst = max(worst, float(abs(got - d["frames"]).max()))
    assert worst == 0, worst

    tree = cKDTree(torso)
    f0 = v5.frame(v5.load("bone", "RFemur"), 0)
    left = f0[:, 1] > 0
    clearance = {}
    for name, fn in [("v5", v5.hip), ("v6", hip6)]:
        rows = {"R": [], "L": []}
        for t in v5.T:
            for letter, sign, mask in [("R", -1, ~left), ("L", 1, left)]:
                r, d = fn(sign, t)
                rows[letter].append(float(tree.query(f0[mask] @ r.T + d)[0].min()))
        clearance[name] = rows

    marks = right_landmarks(f0)
    fr = hip_frames(plane, marks)
    coords = {
        "v5": {
            "R": trajectory(v5.hip, -1, fr, None),
            # Mirrored back across the pelvis's plane, V5's left femur shows
            # how far it sat from where the right one sits in its socket.
            "L": trajectory(v5.hip, 1, fr, plane["reflection"]),
        },
        "v6": {
            "R": trajectory(hip6, -1, fr, None),
            "L": trajectory(hip6, 1, fr, plane["reflection"]),
        },
    }
    posed = frames.joint_coordinates(fr["pelvis"], fr["femur"])
    shift = [
        float(
            np.linalg.norm(
                (matrix(*hip6(1, t)) @ [*p, 1] - matrix(*v5.hip(1, t)) @ [*p, 1])[:3]
            )
        )
        for t in v5.T
        for p in [HIP_R * [1, -1, 1]]
    ]
    report = {
        "units": "mm and degrees",
        "pelvic_plane": {
            "normal": plane["normal"].tolist(),
            "offset_mm": plane["offset"],
            "tilt_from_file_y_deg": plane["tilt_deg"],
            "rms_mirror_distance_before_mm": plane["rms_before"],
            "rms_mirror_distance_after_mm": plane["rms_after"],
            "slip": plane["slip"],
            "points": plane["points"],
            "region": f"torso vertices with x > {PELVIS_FROM_X} mm",
        },
        "hip_centre_right_mm": HIP_R.tolist(),
        "hip_centre_left_mm": {
            "v5_rest_plus_3.6": (HIP_R * [1, -1, 1] + [0, 3.6, 0]).tolist(),
            "v6": fr["hip_l"].tolist(),
        },
        "left_hip_centre_moved_mm": [min(shift), max(shift)],
        "femur": {
            "length_mm": marks["length"],
            "knee_centre_mm": marks["knee"].tolist(),
            "condylar_axis": marks["condyles"].tolist(),
            "condyle_width_ratio": marks["condyle_ratio"],
        },
        "roll_along_body": roll_along_body(
            torso, v5.frame(v5.load("bone", "Caudal"), 0)
        ),
        "scan_pose": scan_pose(fr, marks, plane),
        "femoral_head_sphere": head_sphere(f0),
        "study_is_mirror_image_of_file": True,
        "frames": {k: fr[k].tolist() for k in ("pelvis", "femur")},
        "display": display(plane, fr["hip_l"]).tolist(),
        "convention": "Gatesy et al. 2022, doi:10.1111/joa.13635, with estimated "
        "landmarks in place of fitted spheres and cylinders",
        "sequence": "ZYX: extension about the pelvis's Z, abduction about a "
        "floating Y, external rotation about the femur's X. Near 90 degrees "
        "of abduction the first and third angles trade off freely.",
        "rest_pose": {
            "angles_deg": posed[0].tolist(),
            "translation_mm": posed[1].tolist(),
        },
        "columns": [
            "extension_deg",
            "abduction_deg",
            "external_rotation_deg",
            "cranial_mm",
            "ventral_mm",
            "medial_mm",
        ],
        "right_femur_direction": {
            "columns": ["below_horizontal_deg", "behind_sideways_deg"],
            "rows": posture(v5.hip, marks, plane, fr["hip_l"]).tolist(),
            "walking_reference": "Reilly et al. 2005, doi:10.1242/jeb.01473: "
            "51 to 60 degrees below horizontal at mid-stance in a high walk, "
            "five alligators of 247 to 333 g on a treadmill",
        },
        "trajectory": {
            k: {s: a.tolist() for s, a in v.items()} for k, v in coords.items()
        },
        "femur_to_torso_clearance_mm": clearance,
        "right_side_max_difference_from_v5_mm": worst,
    }
    hips = {
        str(sign): [
            {"rotation": r.tolist(), "translation": d.tolist()}
            for r, d in (hip6(sign, t) for t in v5.T)
        ]
        for sign in (-1, 1)
    }
    old = json.loads((CONTROL / "deformation.json").read_text())
    measures = {n: {"v5": old[n]["v5"], "v6": new["measures"][n]} for n in old}
    for name, obj in [
        ("manifest", manifest),
        ("anchors", v5.ANCHORS),
        ("frames", report),
        ("hip", hips),
        ("deformation", measures),
    ]:
        Path(name + ".json").write_text(json.dumps(obj, indent=2) + "\n")
    for n, m in measures.items():
        print(
            n,
            *(
                [
                    (round(m[k][i]["length_mm"], 1), round(m[k][i]["area_mm2"], 1))
                    for i in (0, 20, 40)
                ]
                for k in ("v5", "v6")
            ),
        )
    print(
        "plane tilt",
        round(plane["tilt_deg"], 2),
        "left hip moved",
        [round(x, 2) for x in report["left_hip_centre_moved_mm"]],
    )
    print(
        "clearance",
        {
            k: {s: [round(min(r), 2), round(max(r), 2)] for s, r in v.items()}
            for k, v in clearance.items()
        },
    )


if __name__ == "__main__":
    main()
