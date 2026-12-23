"""Build bilateral muscle proxies in scan space, without loading any CT skin."""

import json
from pathlib import Path

import numpy as np
import trimesh as tm
from grid import BASE, LO, OUT, read, union
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
)
from skimage.measure import marching_cubes

# Control points: x, positive lateral distance on right, z, transverse and
# vertical radii in mm. Along the limb, transverse is fore-aft. For tail
# bundles the transverse direction is mediolateral. Caps are approximate.
TAIL = {
    "Caudofemoralis longus": (
        "wine",
        [
            (-42, 44, 0, 1, 1),
            (-31, 34, -7, 5, 5),
            (-14, 21, -11, 10, 12),
            (22, 15, -14, 13, 15),
            (73, 13, -16, 11, 13),
            (130, 10, -15, 8, 10),
            (190, 6, -12, 4, 6),
            (227, 3, -9, 0.5, 1),
        ],
    ),
    "Caudofemoralis brevis": (
        "rose",
        [
            (-43, 41, 1, 1, 1),
            (-35, 33, -1, 5, 5),
            (-25, 26, 0, 7, 7),
            (-14, 19, 0, 5, 6),
            (1, 12, 0, 1, 1),
        ],
    ),
    "Longissimus": (
        "red",
        [
            (-60, 15, 14, 2, 4),
            (-32, 21, 12, 12, 16),
            (0, 23, 10, 15, 20),
            (58, 20, 9, 14, 18),
            (125, 16, 9, 12, 17),
            (200, 12, 8, 10, 16),
            (267, 9, 4, 8, 14),
            (337, 6, 2, 6, 11),
            (415, 4, 3, 4, 7),
            (480, 2, 2, 2, 3),
            (524, 1, 1, 0.5, 0.7),
        ],
    ),
    "Transversospinalis": (
        "peach",
        [
            (-62, 6, 25, 2, 3),
            (-25, 8, 22, 8, 13),
            (17, 9, 21, 9, 16),
            (95, 8, 20, 8, 16),
            (180, 7, 19, 7, 14),
            (253, 5, 14, 5, 13),
            (310, 4, 10, 4, 10),
            (390, 3, 8, 3, 8),
            (463, 2, 5, 2, 4),
            (524, 1, 2, 0.6, 0.7),
        ],
    ),
    "Ilioischiocaudalis": (
        "rose",
        [
            (-49, 22, -12, 2, 2),
            (-30, 29, -12, 8, 12),
            (0, 31, -11, 10, 18),
            (48, 28, -12, 10, 18),
            (110, 22, -14, 9, 17),
            (182, 16, -13, 9, 16),
            (245, 11, -12, 8, 15),
            (307, 8, -11, 7, 12),
            (380, 6, -7, 5, 11),
            (452, 4, -3, 3, 6),
            (523, 1, 0, 0.5, 1),
        ],
    ),
}
THIGH = {
    "Iliotibialis": (
        "peach",
        [
            (-47, 22, 9, 11, 2),
            (-42, 36, 13, 20, 7),
            (-39, 57, 17, 21, 8),
            (-35, 74, 18, 16, 7),
            (-28, 88, 16, 9, 4),
            (-21, 94, 12, 2, 1),
        ],
    ),
    "Femorotibialis": (
        "rose",
        [
            (-48, 31, 0, 3, 3),
            (-50, 43, 4, 11, 11),
            (-52, 59, 7, 12, 13),
            (-47, 74, 10, 11, 11),
            (-37, 89, 11, 7, 7),
            (-23, 95, 11, 2, 2),
        ],
    ),
    "Adductores": (
        "wine",
        [
            (-37, 16, -20, 6, 3),
            (-39, 31, -15, 16, 9),
            (-42, 48, -12, 16, 10),
            (-42, 65, -7, 12, 8),
            (-36, 79, 1, 4, 3),
        ],
    ),
    "Flexor tibialis externus": (
        "red",
        [
            (-28, 23, 3, 3, 2),
            (-25, 37, 1, 9, 10),
            (-23, 56, 1, 11, 13),
            (-21, 72, 4, 9, 11),
            (-20, 87, 7, 5, 6),
            (-19, 94, 8, 2, 2),
        ],
    ),
    "Puboischiofemoralis internus": (
        "red",
        [
            (-74, 19, -7, 5, 5),
            (-64, 29, -6, 11, 12),
            (-59, 39, -4, 10, 11),
            (-50, 49, 0, 7, 7),
            (-41, 57, 5, 2, 2),
        ],
    ),
}


def sweep(points, axis, name):
    rows = np.array(points, float)
    t = rows[:, axis]
    x, y, z, r, h = PchipInterpolator(t, rows)(
        np.linspace(t[0], t[-1], max(30, round(np.ptp(t) / 2)))
    ).T
    if axis == 0:
        # Reduce lateral displacement and width posterior to CFL taper.
        lateral = np.interp(
            x, [-55, 0, 90, 225, 330, 440, 518], [1, 0.97, 0.95, 0.79, 0.78, 0.82, 0.85]
        )
        y *= lateral
        r *= lateral
        z *= 0.93
        h *= 0.91
    else:
        r *= 0.88
        h *= 0.88
    n = 32
    v = np.repeat(np.column_stack((x, -y, z)), n, axis=0)
    a = np.tile(np.arange(n) * 2 * np.pi / n, len(x))
    v[:, 1 - axis] += np.repeat(r, n) * np.cos(a)
    v[:, 2] += np.repeat(h, n) * np.sin(a)
    # The superficial hypaxial band wraps ventromedially underneath
    # the caudofemoralis, rather than hanging outside the tail.
    if name == "Ilioischiocaudalis":
        v[:, 1] *= 1 - 0.33 * np.maximum(0, -np.sin(a)) ** 1.55
    i = np.arange(len(v) - n)
    j = i + 1 - n * ((i + 1) % n == 0)
    f = np.vstack([np.c_[i, j, i + n], np.c_[i + n, j, j + n]])
    k = np.arange(1, n - 1)
    cap = np.c_[k * 0, k + 1, k]
    m = tm.Trimesh(v, np.vstack([f, cap, cap[:, ::-1] + len(v) - n]), process=False)
    if m.volume < 0:
        m.invert()
    assert m.is_volume
    return m


def save(kind, name, m):
    np.savez(
        OUT / f"{kind}-{name}.npz", v=m.vertices.astype("<f4"), f=m.faces.astype("<i4")
    )
    return [kind, name]


def build():
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((BASE / "objects.json").read_text())
    manifest = [o for o in manifest if o[0] != "raw"]
    muscles = []
    for axis, group in enumerate((TAIL, THIGH)):
        for name, (color, points) in group.items():
            m = sweep(points, axis, name)
            for side in ("R", "L"):
                if side == "L":
                    m = m.copy().apply_scale([1, -1, 1])
                muscles.append(m)
                manifest.append(save(color, side + " " + name, m))
    body = union([read("shell", "Envelope")])
    tissue = union(muscles)
    # V1 already estimates soft tissue. Retain that allowance around the
    # trunk and limbs, but replace the tail after the sacral transition.
    X = np.arange(body.shape[0]) + LO[0]
    Y = np.arange(body.shape[1]) + LO[1]
    Z = np.arange(body.shape[2]) + LO[2]
    # Preserve separation between the tail and the folded ankles.
    ankle_box = (slice(539, 591), slice(18, 262), slice(25, 135))
    ankle = body[ankle_box] & (abs(Y[None, ankle_box[1], None]) > 36)
    # Tail skin around paired muscle bundles. Join the two halves across
    # the spinal column and taper superficial tissue toward the tip.
    tail = union(muscles[: 2 * len(TAIL)])
    a = np.flatnonzero(X >= -25)
    axes = []
    for i in a:
        iy, iz = np.where(tail[i])
        if len(iz):
            axes.append([X[i], np.max(abs(Y[iy])), Z[iz].min(), Z[iz].max()])

    ax = np.array(axes)
    xx, ry, low, high = ax.T
    ry, low, high = gaussian_filter1d(
        np.array([ry, low, high]), 6, axis=1, mode="nearest"
    )
    pad = np.interp(xx, [0, 180, 350, 510], [2, 1.8, 1.4, 0.8])
    ry += pad
    rz = (high - low) / 2 + pad
    zc = (high + low) / 2
    for i, w, h, zc_i in zip(a, ry, rz, zc):
        weight = np.clip((X[i] + 25) / 30, 0, 1)
        old = body[i]
        # Blend the existing tail at its base. Keep the folded shank and foot.
        width = abs(Y) < (37 if X[i] < 80 else 60)
        core = (abs(Y[:, None]) / w) ** 2.15 + (abs(Z - zc_i) / h) ** 2.15 < 1
        if weight < 1:
            for k in np.flatnonzero(width):
                if old[k].any():
                    center = (Z[old[k]].max() + Z[old[k]].min()) / 2
                    half = np.ptp(Z[old[k]]) / 2 + 0.5
                    core[k] = (1 - weight) * (abs(Z - center) - half) + weight * (
                        abs(Z - zc_i)
                        - h * max(0, 1 - (abs(Y[k]) / w) ** 2.15) ** (1 / 2.15)
                    ) < 0
        old[width] = core[width]
        if X[i] < 80:
            old |= core
    body[a[len(xx)] :] = False
    body |= tissue
    # Skin on the limb. Envelope overlapping tissue once, never sum it.
    sl = (slice(435, 547), slice(25, -25), slice(25, -25))
    padded = distance_transform_edt(~tissue[sl]) <= 2.1
    body[sl] |= padded
    field = gaussian_filter(body.astype("f"), 0.68)
    sl = (slice(442, None), slice(20, -20), slice(20, -20))
    smooth = gaussian_filter(body[sl].astype("f"), (4.1, 2.8, 2.8))
    strength = np.interp(X[sl[0]], [-98, -73, 375, 490, 513], [0, 0.92, 0.92, 0.55, 0])[
        :, None, None
    ]
    strength = (
        strength
        * np.interp(abs(Y[sl[1]]), [0, 41, 48, 71, 89, 99], [1, 1, 0.95, 0.9, 0.1, 0])[
            None, :, None
        ]
    )
    strength *= np.where(
        (X[sl[0], None, None] > 5) & (abs(Y[None, sl[1], None]) > 44), 0.03, 1.0
    )
    field[sl] += strength * (1.11 * smooth - field[sl])
    # Limit smoothing near the medial ankle where the surfaces approach.
    gap = distance_transform_edt(~ankle)
    fade = np.clip((gap - 3.5) / 2, 0, 1)
    field[ankle_box] = np.maximum(
        field[ankle_box] * fade, gaussian_filter(ankle.astype("f"), 0.8)
    )
    # Keep the terminal skeletal tip and the medial seam inside the shell.
    tip = read("bones", "WholeTail").vertices
    tip = tip[tip[:, 0] > 480]

    guard = np.zeros_like(body)
    guard[tuple(np.rint(tip - LO).astype(int).T)] = True
    field[-70:] = np.maximum(
        field[-70:],
        gaussian_filter(binary_dilation(guard[-70:], iterations=2).astype("f"), 0.7),
    )
    v, f, _, _ = marching_cubes(field, 0.50, allow_degenerate=False)
    m = tm.Trimesh(v + LO, f, process=False)
    if m.volume < 0:
        m.invert()
    m = m.simplify_quadric_decimation(face_count=135000)
    tm.smoothing.filter_taubin(m, iterations=14)
    if m.body_count > 1:
        parts = sorted(
            m.split(only_watertight=False), key=lambda o: o.area, reverse=True
        )
        print("Extra shells", [(p.volume, p.bounds) for p in parts[1:4]])
        assert sum(abs(p.volume) for p in parts[1:]) < 20
        m = parts[0]
    print("Envelope", m.volume, m.is_volume, m.body_count)
    assert m.is_volume and m.body_count == 1
    manifest.append(save("new", "Envelope", m))
    Path("objects.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    build()
