"""REX-03. Build an editable pair of scaly margins in head-local coordinates."""

from bisect import bisect_right
from math import cos, exp, pi, sin

# Station, upper root radius, root height, seam radius and height, lower root
# radius and height. Measurements are in thousandths of a model unit.
# The tip of each rail fans around the premaxilla from station 120.
RAIL = [
    (-10, 46, 43, 45, 40, 44, 30),
    (0, 52, 47, 55, 40, 53, 22),
    (10, 57, 49, 56.5, 39, 55, 13),
    (20, 57, 50, 56.8, 37, 54, 6),
    (32, 56, 50, 56.2, 35, 50, 2),
    (44, 56, 48, 54.5, 33, 43, 0),
    (52, 56, 47, 50, 32, 37, -1),
    (62, 50, 48, 44, 32, 31, -2),
    (73, 40, 49, 36, 33, 27, -3),
    (84, 36, 48, 33, 32, 25, -4),
    (99, 37, 49, 34, 28.5, 24, -5),
    (111, 37, 50, 36, 26.5, 23, -7),
    (120, 37, 51, 36.5, 26.2, 22, -8),
    (133, 37, 52, 36.8, 27, 21, -9),
    (146, 37, 53, 36.9, 29, 20, -9),
    (160, 37, 54, 37, 31, 20, -10),
    (175, 40, 55, 37.5, 33.5, 21, -10),
    (190, 42, 55, 38, 35, 22, -10),
    (200, 43, 55, 38.5, 35, 23, -10),
    (210, 43, 55, 38.5, 35, 23, -10),
]
CLOSURE = 11.2


def curve(u, knots):
    i = min(len(knots) - 2, max(0, bisect_right([v[0] for v in knots], u) - 1))
    a, b, c, d = (
        knots[k] for k in (max(i - 1, 0), i, i + 1, min(i + 2, len(knots) - 1))
    )
    span = c[0] - b[0]
    f = max(0, min(1, (u - b[0]) / span))
    return [
        v
        + (w - v) * f * f * (3 - 2 * f)
        + f
        * (1 - f)
        * span
        * ((1 - f) * (w - p) / (c[0] - a[0]) - f * (q - v) / (d[0] - b[0]))
        for p, v, w, q in list(zip(a, b, c, d))[1:]
    ]


def triwave(u):
    return 1 - abs((u % 2) - 1)


def margin(upper, opened=0):
    """Return points, UVs, linear tint and indexed triangles in a single U-shaped strip."""
    points, uv, tint, triangles = [], [], [], []
    spans = 184
    rows = 28
    for i in range(2 * spans + 1):
        s = (i - spans) / spans
        side = 1 if s >= 0 else -1
        u = 210 - 220 * abs(s)
        top, zt, r, z, bot, zb = curve(u, RAIL)
        t = max(u - 120, 0) * pi / 180
        centre = max(0, min(4, (u - 60) / 15))
        edge = sin(0.40 * u + 0.5) + 0.32 * sin(1.16 * u)
        z += 0.30 * edge
        r += 0.35 * sin(0.34 * u) + 0.17 * sin(0.87 * u)
        asym = cos(t) * side
        shoulder = max(0, min(1, (u - 70) / 20))
        top -= asym * shoulder * 1.0
        bot -= asym * shoulder * 2.7
        r -= asym * shoulder * 0.85
        front = max(0, min(1, (u - 155) / 42))
        r += (
            front * 3.8
            + 2.4 * exp(-(((u - 150) / 22) ** 2))
            + 1.6 * exp(-(((u - 117) / 14) ** 2))
        )
        bot -= 2 * front + max(0, min(1, (u - 98) / 16)) * 1.5
        z -= 2.6 + front * 2.1
        z += 3.35 * exp(-(((u - 9) / 25) ** 2))
        r += 1.1 * exp(-(((u - 21) / 14) ** 2))
        bot += 2.0 * exp(-(((u - 24) / 15) ** 2)) + 1.4 * exp(-(((u - 110) / 9) ** 2))
        r -= 1.55 * exp(-(((u - 78) / 13) ** 2))
        z += 0.44 * sin(0.197 * u + asym)
        top += 0.8 * exp(-(((u - 56) / 8) ** 2))
        if upper:
            profile = [
                (0, top - 4, zt + 6, 0.67),
                (0.15, top + 0.25, zt - 1, 0.78),
                (0.33, top + 2.0, zt * 0.66 + z * 0.34, 0.89),
                (0.59, top * 0.45 + r * 0.55 + 2.25, zt * 0.35 + z * 0.65, 0.85),
                (0.78, r + 2.4, z + 3, 0.78),
                (0.88, r + 2, z + 0.95, 0.51),
                (0.94, r + 0.7, z + 0.10, 0.23),
                (0.97, r - 0.5, z - 0.55, 0.045),
                (1, r - 4, z - 0.8, 0.055),
            ]
        else:
            profile = [
                (0, bot - 9, zb - 6, 0.74),
                (0.14, bot - 1, zb + 1, 0.85),
                (0.30, bot * 0.62 + r * 0.38, zb * 0.70 + z * 0.30, 1.18),
                (0.55, bot * 0.32 + r * 0.68 + 0.9, zb * 0.50 + z * 0.50, 1.03),
                (0.72, r - 3.1, z - 9, 0.96),
                (0.82, r - 2.45, z - 4, 0.8),
                (0.9, r - 2.42, z - 1.5, 0.29),
                (0.96, r - 2.7, z - 0.6, 0.04),
                (1, r - 5, z + 2.0, 0.045),
            ]
        length = abs(s) * 178
        for k in range(rows + 1):
            f = k / rows
            radius, height, shade = curve(f, profile)
            radius += (
                0.17
                * (sin(length * 1.45 + 9 * f) + 0.43 * cos(2.61 * length - 16 * f))
                * sin(pi * f)
            )
            if u < 28:
                blend = min(1, (28 - u) / 24) ** 2
                rad = curve(u, [(-10, 44), (0, 53), (7, 56.6), (17, 58.5), (28, 58.8)])[
                    0
                ]
                radius += blend * (rad - radius - 1.0 * (1 - f) ** 2)
            if not upper:
                height += 5.5 * front * (1 - f)
                radius -= front * 1.3 * (1 - f)
            if u < 68:
                fade = max(0, 1 - u / 66)
                radius -= fade * (4.7 if upper else 4.8) * sin(pi * f) ** 2
                height += (
                    (zt - height if upper else zb - height) * fade * (1 - f) * 0.60
                )
                if not upper:
                    radius += exp(-(((u - 21) / 13) ** 2)) * 5.1 * sin(pi * f)
            if upper:
                radius += front * 1.6 * (1 - f)
            else:
                radius += front * (0.95 * sin(pi * f) - 0.85)
            if upper:
                radius += 0.66 * exp(-(((u - 42) / 27) ** 2))
            else:
                radius += 0.85 * exp(-(((u - 80) / 28) ** 2)) * sin(pi * f)
            # Follow the outside of the jaw hinge, then disappear inside the cheek.
            corner = exp(-(((u - 31) / 11) ** 2))
            if upper:
                radius += 1.9 * exp(-(((u - 43) / 9) ** 2)) * sin(pi * f)
                radius += 1.3 * exp(-(((u - 11) / 9) ** 2))
                radius -= 1.0 * front * f * f
            else:
                radius += 2.6 * corner * sin(pi * f)
                radius += 2.6 * exp(-(((u - 12) / 8) ** 2)) * sin(pi * f)
                height -= 2.6 * front * (1 - f) ** 2
                radius -= 1.7 * front * (1 - f)
                shade *= 1.04 + 0.29 * exp(-(((f - 0.32) / 0.22) ** 2))
                radius += 0.8 * exp(-(((u - 33) / 13) ** 2)) * sin(pi * f)
                radius -= (
                    1.35
                    * exp(-(((u - 82) / 36) ** 2))
                    * exp(-(((f - 0.59) / 0.17) ** 2))
                )
                height += 1.3 * exp(-(((u - 117) / 27) ** 2)) * (1 - f)
                height += 0.3 * sin(0.32 * u) * sin(pi * f)
            # Darken the rim and let a row of small scutes break up the margin.
            ridge = 0.5 + 0.5 * cos(
                0.92 * length + 0.54 * sin(0.56 * length) + 0.4 * cos(9 * f)
            )
            roll = exp(-(((f - 0.814) / 0.108) ** 2))
            radius += roll * (ridge - 0.35) * 0.72
            shade *= 1 + 0.20 * roll * (ridge - 0.62)
            if upper:
                radius += (
                    2.5
                    * exp(-(((u - 48) / 9) ** 2))
                    * sin(pi * f) ** 2
                    * (1 + asym)
                    * 0.5
                )
            else:
                radius += (
                    2.3 * exp(-(((u - 13) / 9) ** 2)) * sin(pi * f) * (1 + asym) * 0.5
                )
            if opened:
                retract = min(1, max(0, (u - 30) / 45)) * opened
                if upper:
                    height += retract * f * (9.5 + 1.5 * front)
                    radius += retract * f * ((top - r) * 0.37 - 0.5)
                else:
                    height -= retract * f * (9.8 + 3 * front)
                    radius += retract * f * ((bot - r) * 0.60)
                if u < 80:
                    tuck = min(1, max(0, (80 - u) / 25)) * opened
                    height += tuck * ((50 if upper else 8) - height)
                    radius -= tuck * (14 if upper else 13)
                if not upper:
                    radius -= 5 * retract * f
                    height -= 1.1 * retract * f
            points.append(
                [centre + side * cos(t) * radius, min(u, 120) + sin(t) * radius, height]
            )
            # Sample the existing scale island on the head material.
            tu = 228 + 88 * triwave(
                f * (1.61 if upper else 2.85)
                + 0.063 * sin(0.38 * length)
                + 0.08 * sin(0.18 * length + f * 2)
                + 0.19
            )
            tv = 1620 + 145 * triwave(
                (
                    s * (180 if upper else 201)
                    + 2.1 * sin(f * 3.3)
                    + 1.2 * cos(f * 5 + s * 20)
                    + (29 if upper else 73)
                )
                / 26
            )
            uv.append([tu / 2048, 1 - tv / 2048])
            tint.append([shade * 1.08, shade * 1.103, shade * 1.14, 1])
            if i and k:
                n = len(points) - 1
                a, b, c, d = n - rows - 2, n - 1, n, n - rows - 1
                faces = [[a, b, c], [a, c, d]]
                triangles.extend(faces if upper else [face[::-1] for face in faces])
    return {"points": points, "uv": uv, "tint": tint, "triangles": triangles}


if __name__ == "__main__":
    import json

    print(
        json.dumps(
            [dict(margin(k), wide=margin(k, 1)["points"]) for k in (True, False)]
        )
    )
