"""Paired anatomical hypotheses. Coordinates on the right, mirrored seeds on the left."""

import json
from pathlib import Path

import numpy as np
import trimesh as tm
from pose import OUT, V2, apply, matrices, original, read, save, skin_weights

# Landmark search seeds in mm. Broad attachment areas are sampled sparsely.
# Which end of each V2 belly (negative = first ring, positive = last), or
# the X station for a slip along the caudofemoral origin.
PATHS = {
    "Caudofemoralis longus": [
        ("Insertion", "RFemur", (-42, -46, -1), -1, "fourth trochanter region"),
        ("Origin", "WholeTail", (173, -2, -12), 173, "haemal arch A"),
        ("Origin", "WholeTail", (205, -2, -12), 205, "haemal arch B"),
        ("Origin", "WholeTail", (221, -2, -10), 221, "haemal arch C"),
    ],
    "Caudofemoralis brevis": [
        ("Insertion", "RFemur", (-43, -43, -2), -1, "fourth trochanter region"),
        ("Origin", "Torso", (-29, -23, 6), -25, "posterior ilium"),
        ("Origin", "WholeTail", (28, -8, -2), 1, "proximal caudal"),
    ],
    "Iliotibialis": [
        ("Origin", "Torso", (-46, -24, 10), -1, "lateral ilium"),
        ("Insertion", "RTibFib", (-23, -94, 13), 1, "anterior proximal tibia"),
    ],
    "Femorotibialis": [
        ("Origin", "RFemur", (-42, -40, 6), -1, "dorsal femur"),
        ("Insertion", "RTibFib", (-22, -92, 13), 1, "cnemial region"),
    ],
    "Adductores": [
        ("Origin", "Torso", (-37, -16, -20), -1, "ischium"),
        ("Insertion", "RFemur", (-36, -79, 2), 1, "ventral femur"),
    ],
}


def spindle(p, q):
    d = q - p
    length = np.linalg.norm(d)
    axis = d / length
    side = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    side /= np.linalg.norm(side)
    up = np.cross(axis, side)
    n = 12
    a = np.arange(n) * 2 * np.pi / n
    ring = np.outer(np.cos(a), side) + np.outer(np.sin(a), up)
    radius = min(0.93, length * 0.24)
    v = np.vstack(
        [p, p + 0.18 * d + ring * radius, p + 0.82 * d + ring * radius * 0.65, q]
    )
    i = np.arange(n) + 1
    j = i % n + 1
    f = np.vstack(
        [
            np.c_[0 * i, j, i],
            np.c_[i, j, i + n],
            np.c_[i + n, j, j + n],
            np.c_[i + n, j + n, 0 * i + len(v) - 1],
        ]
    )
    return tm.Trimesh(v, f, process=False)


def main():
    stats = json.loads(Path("metrics.json").read_text())
    joints = np.array(stats["joints"])
    angles = np.array(stats["angles"])
    mats = matrices(joints, angles)
    tail = np.load(OUT / "bones-WholeTail.npz")
    bones = {k: read("bones", k).vertices for k in ("Torso", "RFemur", "RTibFib")}
    bones["WholeTail"] = tail["v"]
    paths = [["v2", "Envelope"], ["v3", "Envelope"]]
    attachments = []
    for k, n in json.loads((V2 / "objects.json").read_text()):
        if k in ("new", "shell"):
            continue
        paths.append([k, n])
        if k in ("ct", "bones"):
            continue
        m = original(k, n)
        w = (
            skin_weights(m.vertices, joints)
            if n[2:]
            not in (
                "Iliotibialis",
                "Adductores",
                "Femorotibialis",
                "Flexor tibialis externus",
                "Puboischiofemoralis internus",
            )
            else (np.zeros(len(m.vertices), int), np.zeros(len(m.vertices)))
        )
        save(k, n, m, w, mats)
        for role, b, seed, station, landmark in PATHS.get(n[2:], []):
            target = np.array(seed) * [1, 1 if n.startswith("R") else -1, 1]
            # Use the actual same-side surface. For midline caudals both sides
            # can share an attachment in a narrow or asymmetrical fragment.
            bi = np.argmin(np.linalg.norm(bones[b] - target, axis=1))
            q = bones[b][bi]
            assert np.linalg.norm(q - target) < 9, (n, landmark, q)
            bone_i = int(tail["index"][bi]) if b == "WholeTail" else 0
            candidates = np.arange(len(m.vertices))
            if station == -1:
                candidates = candidates[:32]
            elif station == 1:
                candidates = candidates[-32:]
            else:
                candidates = candidates[abs(m.vertices[:, 0] - station) < 2.1]
            mi = candidates[
                np.argmin(np.linalg.norm(m.vertices[candidates] - q, axis=1))
            ]
            p = m.vertices[mi]
            link = spindle(p, q)
            assert link.is_volume
            t = np.clip(((link.vertices - p) @ (q - p)) / np.dot(q - p, q - p), 0, 1)
            f = (w[0][mi] + w[1][mi]) * (1 - t) + bone_i * t
            wt = np.floor(f).astype(int), f % 1
            tag = f"{len(attachments) + 1:02} {n}"
            save("link", tag, link, wt, mats)
            paths.append(["link", tag])
            lengths = []
            for a in np.linspace(0, 1, 21):
                mat = matrices(joints, angles, a)
                v = apply(link.vertices, wt, mat)
                pa = apply(p[None], tuple(r[[mi]] for r in w), mat)[0]
                qa = mat[bone_i, :3, :3] @ q + mat[bone_i, :3, 3]
                assert max(np.linalg.norm(v[0] - pa), np.linalg.norm(v[-1] - qa)) < 1e-5
                lengths.append(np.linalg.norm(pa - qa))
            print(
                tag, landmark, q.round(1), round(lengths[0], 2), round(lengths[-1], 2)
            )
            attachments.append(
                {
                    "id": tag,
                    "muscle": n,
                    "role": role,
                    "landmark": landmark,
                    "bone": b,
                    "bone_vertex": int(bi),
                    "muscle_vertex": int(mi),
                    "bone_group": bone_i,
                    "seed_mm": target.tolist(),
                    "anchor_mm": q.tolist(),
                    "posed_mm": qa.tolist(),
                    "rest_span_mm": lengths[0],
                    "posed_span_mm": lengths[-1],
                }
            )
    Path("objects.json").write_text(json.dumps(paths, indent=2))
    Path("attachments.json").write_text(json.dumps(attachments, indent=2) + "\n")


if __name__ == "__main__":
    main()
