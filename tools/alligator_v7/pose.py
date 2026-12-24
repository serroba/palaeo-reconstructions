"""Alligator V7: measured stance angles on both hips, muscles carried along.

Run from `build/alligator-v7` with the path of Iijima et al.'s angle table.
V6 stays beside it as the control and is copied, never rebuilt.

What is measured: the three hip angles through stance, as the mean of one
size class (Iijima et al. 2021). What is not: the return stroke, which
replays stance backward, the left limb, which is the right one half a loop
later, the tail's bend, which is V4's, and every muscle shape.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "alligator_v6")]
import carry
import frames
import landmarks
import measured
import motion
import stance
import wrap

v5 = motion.v5
N = v5.N
CONTROL = Path("../alligator-v6")
OUT = Path("assets")
SIZE = "Large"
STEPS = 41
# Left sections ahead of this X are the right ones mirrored in the pelvis's
# plane. Behind it they fade into V4's own left solution by each muscle's
# reach. The torso mesh ends at X = -21.
SEAT_TO_X = -20.0
# Half-width of the stretch of tail used to fit a midline plane near an origin.
TAIL_WINDOW = 25.0
PAIRS = {"02": "06", "03": "07", "04": "08", "10": "13", "11": "14"}
# A mirrored origin may settle on any vertex this much further from the
# mirrored point than the nearest one, if that vertex faces the right way.
SETTLE = 0.75


def apply(m, p):
    return p @ m[:3, :3].T + m[:3, 3]


def reseated(left, right, mirror, short):
    """Left belly taken from the right one across the pelvis's plane."""
    copy = apply(mirror, right).reshape(-1, N, 3)
    copy[:, :, 0] = copy[:, :, 0].mean(1, keepdims=True)
    own = left.reshape(-1, N, 3)
    reach = carry.REACH[short]
    w = np.clip((reach - own[:, :, 0].mean(1)) / (reach - SEAT_TO_X), 0, 1)
    w = (w * w * (3 - 2 * w))[:, None, None]
    return (w * copy + (1 - w) * own).reshape(-1, 3)


def reseed(plane, bones, faces):
    """Left origins as the right ones mirrored in the local midline plane.

    Each mirrored point then settles on a vertex of the real left bone: of
    those within `SETTLE` of the nearest, the one whose surface faces most
    nearly the way the right origin's does in the mirror. A thin bone such
    as a haemal arch has two faces a millimetre apart, and the nearest
    vertex alone can lie on the wrong one. Returns details by left link.
    """
    old = {a["id"][:2]: a for a in v5.ANCHORS}
    out = {}
    for r, left in PAIRS.items():
        a, b = old[r], old[left]
        bone = {"WholeTail": "Caudal"}.get(b["bone"], b["bone"])
        v, f = bones[bone], faces[bone]
        if bone == "Torso":
            local = plane
            region = "pelvis"
        else:
            near = v[abs(v[:, 0] - a["anchor_mm"][0]) < TAIL_WINDOW]
            local = frames.sagittal_plane(near)
            region = f"tail within {TAIL_WINDOW:g} mm"
        mirror = local["reflection"]
        seed = apply(mirror, np.array(a["anchor_mm"]))
        facing = mirror[:3, :3] @ carry.normal_at(v, f, a["bone_vertex"])
        tree = cKDTree(v)
        gap = tree.query(seed)[0]
        near = tree.query_ball_point(seed, gap + SETTLE)
        agree = [carry.normal_at(v, f, i) @ facing for i in near]
        vertex = near[int(np.argmax(agree))]
        out[left] = {
            "bone": bone,
            "plane_from": region,
            "plane_tilt_from_file_y_deg": local["tilt_deg"],
            "plane_rms_mm": local["rms_after"],
            "plane_slip": local["slip"],
            "vertex": int(vertex),
            "anchor_mm": v[vertex].tolist(),
            "mirrored_point_to_bone_mm": float(gap),
            "mirrored_point_to_anchor_mm": float(np.linalg.norm(v[vertex] - seed)),
            "facing_off_mirror_deg": float(
                np.degrees(np.arccos(np.clip(max(agree), -1, 1)))
            ),
            "moved_from_v6_mm": float(np.linalg.norm(v[vertex] - b["anchor_mm"])),
        }
    return out


def relay(anchors, origins, belly, bones):
    """New links for the moved origins: vertices and faces by link number."""
    obstacles = cKDTree(
        np.vstack(
            [v5.samples(v5.frame(bones[n], 0), bones[n]["f"]) for n in ("Torso", "Caudal")]
        )
    )
    out = {}
    for a in anchors:
        if a["id"][:2] in origins:
            start = belly(a["muscle"][0], a["muscle"].split()[-1], 0)[a["v4_vertex"]]
            path = wrap.plan(start, np.array(a["anchor_mm"]), obstacles)
            out[a["id"][:2]] = wrap.tube(path)
    return out


def around_shaft(fr, f0, vertex):
    """Where a right-femur vertex sits: share of length, angle round the shaft."""
    u = motion.UNMIRROR[:3, :3]
    f = fr["femur"]
    o, x, y, z = u @ f[:3, 3], u @ f[:3, 0], u @ f[:3, 1], u @ f[:3, 2]
    q = f0[f0[:, 1] < 0] - o
    along = float((f0[vertex] - o) @ x)
    mid = q[abs(q @ x - along) < 3].mean(0)
    out = f0[vertex] - o - mid
    out -= (out @ x) * x
    knee = np.linalg.inv(fr["femur"]) @ np.r_[fr["knee"], 1]
    return {
        "share_of_length": along / float(knee[0]),
        "deg_from_flexor_side_toward_medial": float(np.degrees(np.arctan2(out @ z, out @ y))),
        "outward": (out / np.linalg.norm(out)).tolist(),
    }


def main():
    table = sys.argv[1]
    OUT.mkdir(exist_ok=True)
    manifest = []

    def emit(k, n, v, f):
        np.savez(
            OUT / f"{k}-{n}.npz", frames=np.asarray(v, "<f4"), f=np.asarray(f, "<i4")
        )
        manifest.append([k, n])

    for k, n in json.loads((CONTROL / "manifest.json").read_text()):
        if k == "v5":
            continue
        d = np.load(CONTROL / "assets" / f"{k}-{n}.npz")
        emit(k, n, d["frames"], d["f"])
    rest = v5.load("bone", "RFemur")
    np.savez(OUT / "rest-RFemur.npz", frames=rest["frames"], f=rest["f"])

    bones = {n: v5.load("bone", n) for n in ("Torso", "Caudal", "RFemur")}
    torso = v5.frame(bones["Torso"], 0)
    f0 = v5.frame(bones["RFemur"], 0)
    fit = landmarks.fitted(torso, bones["Torso"]["f"], f0)
    fr, plane = fit["frames"], fit["plane"]
    fr["knee"] = motion.UNMIRROR[:3, :3] @ fit["knee"]["centre"]
    mirror = plane["reflection"]
    curves = {s: stance.curves(table, s) for s in ("Small", "Medium", "Large")}
    hip = stance.hip_from(fr, curves[SIZE], plane)
    previous = {
        n: v5.load(k, n)
        for k, n in json.loads((v5.BASE / "manifest.json").read_text())
        if k == "v4"
    }
    side = np.where(f0[:, 1] < 0, -1, 1)
    fixed = []
    for n in ("Torso", "Caudal"):
        v = v5.frame(bones[n], 0)
        fixed.append(v5.samples(v, bones[n]["f"][v[bones[n]["f"], 0].min(1) < 40]))
    probes = v5.samples(f0, bones["RFemur"]["f"])
    probe_side = np.where(probes[:, 1] < 0, -1, 1)

    def femora(v, u, which):
        a, b = (apply(motion.matrix(*hip(s, u)), v) for s in (-1, 1))
        return np.where((which < 0)[:, None], a, b)

    def seat(sign, u):
        """Motion of things seated beside that side's femur."""
        if sign < 0:
            return motion.matrix(*hip(-1, u))
        return mirror @ motion.matrix(*hip(-1, 1 - u)) @ mirror

    def belly(letter, group, t):
        v = v5.frame(previous[f"{letter} Caudofemoralis {group}"], t)
        if letter == "R":
            return v
        right = v5.frame(previous[f"R Caudofemoralis {group}"], t)
        return reseated(v, right, mirror, group == "brevis")

    # Insertions: the femur's surface nearest each belly's end at rest.
    anchors = json.loads(json.dumps(v5.ANCHORS))
    by_id = {a["id"][:2]: a for a in anchors}
    seated_left = apply(mirror @ motion.MIRROR_Y, f0)
    where = {}
    for a in anchors:
        if a["role"] != "Insertion":
            continue
        letter, group = a["muscle"][0], a["muscle"].split()[-1]
        tip = belly(letter, group, 0).reshape(-1, N, 3)[0]
        bone = f0 if letter == "R" else seated_left
        mask = np.flatnonzero(side < 0 if letter == "R" else side > 0)
        vertex = int(mask[cKDTree(bone[mask]).query(tip.mean(0))[1]])
        start = int(np.linalg.norm(tip - bone[vertex], axis=1).argmin())
        if letter == "R":
            where[a["id"][:2]] = {
                "v6": around_shaft(fr, f0, a["bone_vertex"]),
                "v7": around_shaft(fr, f0, vertex),
                "moved_mm": float(np.linalg.norm(f0[vertex] - f0[a["bone_vertex"]])),
                "tendon_mm": {
                    "v6": float(np.linalg.norm(tip.mean(0) - f0[a["bone_vertex"]])),
                    "v7": float(np.linalg.norm(tip[start] - f0[vertex])),
                },
            }
        a.update(bone_vertex=vertex, v4_vertex=start, anchor_mm=bone[vertex].tolist())
        a["landmark"] = "femur surface nearest the belly's end, caudomedial"
    origins = reseed(
        plane,
        {n: v5.frame(bones[n], 0) for n in ("Torso", "Caudal")},
        {n: bones[n]["f"] for n in ("Torso", "Caudal")},
    )
    for k, o in origins.items():
        by_id[k].update(bone_vertex=o["vertex"], anchor_mm=o["anchor_mm"])

    # A moved origin gets a new link, laid clear of bone by V4's planner.
    relaid = relay(anchors, origins, belly, bones)
    results = {n: [] for n in previous}
    measures, poses, pushed, facing = {}, [], {}, {}
    tail_end = np.array(by_id["02"]["anchor_mm"])
    for i in range(STEPS):
        u, t = i / (STEPS - 1), v5.T[i]
        pose = femora(f0, u, side)
        poses.append(pose)
        rigid = np.vstack([*fixed, femora(probes, u, probe_side)])
        for sign, letter in ((-1, "R"), (1, "L")):
            points = rigid
            for group in ("brevis", "longus"):
                n = f"{letter} Caudofemoralis {group}"
                f = previous[n]["f"]
                target = v5.volume(v5.frame(previous[n], 0), f)
                m = seat(sign, u)
                shape, moved = carry.carried(
                    belly(letter, group, t),
                    f,
                    group == "brevis",
                    m[:3, :3],
                    m[:3, 3],
                    cKDTree(points),
                    target,
                )
                results[n].append(shape)
                pushed[n] = max(pushed.get(n, 0), moved)
                if group == "brevis":
                    points = np.vstack([rigid, v5.samples(shape, f)])
                rest_shape = belly(letter, group, 0)
                length0, area0 = v5.measure(rest_shape)
                length, area = v5.measure(shape)
                ring = 12 if group == "brevis" else 11
                measures.setdefault(n, []).append(
                    {
                        "length_mm": length,
                        "area_mm2": float(area[ring]),
                        "area_change_pct": 100 * (area[ring] / area0[ring] - 1),
                        "length_change_pct": 100 * (length / length0 - 1),
                        "largest_area_mm2": float(area.max()),
                        "largest_area_change_pct": 100 * (area.max() / area0.max() - 1),
                        "drift_pct": 100 * (v5.volume(shape, f) / target - 1),
                    }
                )
        caudal = v5.frame(bones["Caudal"], t)
        for a in anchors:
            k = a["id"][:2]
            p = results[a["muscle"]][-1][a["v4_vertex"]]
            old = v5.frame(previous[a["id"]], t)
            if a["role"] == "Insertion":
                results[a["id"]].append(carry.tendon(old, p, pose[a["bone_vertex"]]))
                continue
            if k in origins:
                bone = torso if a["bone"] == "Torso" else caudal
                new = carry.follow(relaid[k][0], p, bone[a["bone_vertex"]], 3)
            else:
                new = carry.follow(old, p, old[-1])
            results[a["id"]].append(new)
        # Which way each right insertion faces against the pull toward the tail.
        for k in ("01", "09"):
            m = motion.matrix(*hip(-1, u))
            for v in ("v6", "v7"):
                spot = apply(m, np.array(by_id[k]["anchor_mm"])) if v == "v7" else None
                if spot is None:
                    old_vertex = {a["id"][:2]: a for a in v5.ANCHORS}[k]["bone_vertex"]
                    spot = apply(m, f0[old_vertex])
                out = m[:3, :3] @ np.array(where[k][v]["outward"])
                pull = (tail_end - spot) / np.linalg.norm(tail_end - spot)
                facing.setdefault(k, {}).setdefault(v, []).append(
                    float(np.degrees(np.arccos(np.clip(out @ pull, -1, 1))))
                )
    emit("v7", "RFemur", poses, bones["RFemur"]["f"])
    for n, rows in results.items():
        emit("v7", n, rows, relaid.get(n[:2], (0, previous[n]["f"]))[1])

    tree = cKDTree(torso)
    clearance = {}
    for s, c in curves.items():
        h = stance.hip_from(fr, c, plane)
        rows = {"R": [], "L": []}
        for u in np.linspace(0, 1, STEPS):
            for letter, sign in (("R", -1), ("L", 1)):
                moved = apply(motion.matrix(*h(sign, u)), f0[side == sign])
                rows[letter].append(float(tree.query(moved)[0].min()))
        clearance[s] = {k: [min(r), max(r)] for k, r in rows.items()}
        if s == SIZE:
            gaps = rows
    # How far the right femur points below the pelvis's horizontal, for both
    # versions, from the fitted head and knee centres.
    u_ = motion.UNMIRROR[:3, :3]
    shaft = fit["knee"]["centre"] - fit["head"]["centre"]
    shaft /= np.linalg.norm(shaft)
    ventral = u_ @ fr["pelvis"][:3, 1]
    hip6 = motion.seated(plane)
    below = {
        "v6": [
            float(np.degrees(np.arcsin(hip6(-1, t)[0] @ shaft @ ventral)))
            for t in v5.T
        ],
        "v7": [
            float(np.degrees(np.arcsin(hip(-1, i / (STEPS - 1))[0] @ shaft @ ventral)))
            for i in range(STEPS)
        ],
    }
    standard = [
        frames.joint_coordinates(
            fr["pelvis"],
            motion.UNMIRROR @ motion.matrix(*hip(-1, u)) @ motion.UNMIRROR @ fr["femur"],
        )[0].tolist()
        for u in np.linspace(0, 1, 21)
    ]
    scan = np.linalg.inv(fr["pelvis"])[:3, :3] @ fr["femur"][:3, :3]
    book = measured.workbook(table)
    report = {
        "units": "mm and degrees",
        "size_class_played": SIZE,
        "trials": {
            s: len([t for t in measured.trials(book[next(iter(measured.SHEETS))]) if t[0] == s])
            for s in curves
        },
        "columns": list(stance.KEYS),
        "mean_curves": {s: c.tolist() for s, c in curves.items()},
        "played_in_standard_convention": {
            "columns": ["extension_deg", "abduction_deg", "external_rotation_deg"],
            "rows": standard,
        },
        "scan_pose_in_paper_angles": stance.paper_angles(scan).tolist(),
        "femur_to_torso_clearance_mm": clearance,
        "source": "Iijima, Munteanu, Elsey & Blob 2021, doi:10.1242/jeb.242990; "
        "data doi:10.6084/m9.figshare.16669747, CC BY 4.0",
    }
    v6 = json.loads((CONTROL / "frames.json").read_text())
    old = json.loads((CONTROL / "deformation.json").read_text())
    hips = {
        str(sign): [
            {"rotation": r.tolist(), "translation": d.tolist()}
            for r, d in (hip(sign, i / (STEPS - 1)) for i in range(STEPS))
        ]
        for sign in (-1, 1)
    }
    state = {
        "units": "mm and degrees",
        "display": v6["display"],
        "femur_to_torso_clearance_mm": {
            "v6": v6["femur_to_torso_clearance_mm"]["v6"],
            "v7": gaps,
        },
        "right_femur_below_horizontal_deg": below,
        "insertions_right": where,
        "insertion_facing_vs_pull_deg": {
            k: {v: [min(r), max(r)] for v, r in d.items()} for k, d in facing.items()
        },
        "left_origins": origins,
        "left_belly_seating": {
            "mirrored_in_pelvic_plane_ahead_of_x_mm": SEAT_TO_X,
            "fades_into_v4_left_by_x_mm": {"brevis": carry.REACH[True], "longus": carry.REACH[False]},
        },
        "largest_sideways_push_mm": pushed,
        "margin_mm": carry.MARGIN,
    }
    for name, obj in [
        ("manifest", manifest),
        ("anchors", {"v6": v5.ANCHORS, "v7": anchors}),
        ("stance", report),
        ("hip", hips),
        ("frames", state),
        ("deformation", {n: {"v6": old[n]["v6"], "v7": m} for n, m in measures.items()}),
    ]:
        Path(name + ".json").write_text(
            json.dumps(obj, indent=2) + "\n"
        )
    for n, rows in measures.items():
        print(
            n,
            "length change %",
            [round(rows[i]["length_change_pct"], 1) for i in (0, 20, 40)],
            "largest section change %",
            [round(rows[i]["largest_area_change_pct"], 1) for i in (0, 20, 40)],
            "pushed mm",
            round(pushed[n], 2),
        )
    print("insertions", json.dumps(where, indent=1))
    print("facing", state["insertion_facing_vs_pull_deg"])
    print("left origins", {k: round(o["moved_from_v6_mm"], 2) for k, o in origins.items()})
    print("clearance", clearance)
    print("below", [round(below[k][i]) for k in below for i in (0, 20, 40)])


if __name__ == "__main__":
    main()
