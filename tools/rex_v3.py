"""Fit the lip roots to measured skin sections while retaining the v2 jaw rig."""

import math

if __package__:
    from .rex_lips import curve, triwave
    from .rex_v2 import margin as previous
    from .rex_v2 import smooth
else:
    from rex_lips import curve, triwave
    from rex_v2 import margin as previous
    from rex_v2 import smooth

# Station, negative-X and positive-X jaw radii at z=-4, then both at z=5.
# Section axes and units follow the v1 rail. See the v3 review for sampling.
CHIN = [
    (58, 32, 31.4, 33.2, 32.6),
    (75, 28.9, 26.5, 29.3, 27),
    (90, 27.1, 23.2, 28.8, 24.8),
    (105, 27.1, 21.4, 29, 24),
    (120, 26.1, 18.7, 26.8, 19.8),
    (135, 24, 17.7, 25.7, 18.4),
    (150, 22.5, 17, 24.3, 18.1),
    (165, 21, 16.5, 23.2, 17.4),
    (180, 19.3, 16.2, 23.1, 18.2),
    (195, 18.6, 16.9, 22.4, 19.4),
    (210, 17.8, 17.8, 21.4, 21.4),
]


def margin(upper, shape="rest"):
    data = previous(upper, shape)
    for col in range(369):
        s = (col - 184) / 184
        u = 210 - 220 * abs(s)
        angle = math.radians(max(0, u - 120))
        dx = math.copysign(math.cos(angle), s)
        dy = math.sin(angle)
        x0 = min(4, max(0, (u - 60) / 15))
        y0 = min(u, 120)

        def radius(p, dx=dx, dy=dy, x0=x0, y0=y0):
            return dx * (p[0] - x0) + dy * (p[1] - y0)

        first = col * 29
        edge = data["points"][first + 24]
        root, side = curve(u, CHIN)[int(s > 0) :: 2]
        weight = smooth((u - 62) / 34)
        front = smooth((u - 124) / 60)
        distance = s * 178
        for j in range(29):
            f = j / 28
            i = first + j
            p = data["points"][i]
            r = radius(p)
            if not upper:
                # Ease out of the native jaw at a shallow angle, with no ledge
                # at the strip base. Keep the free edge and the cheek rig.
                t = min(1, f / 0.84)
                z = -11 + (edge[2] + 11) * t
                finish = radius(edge)
                start = root - 7 * (side - root) / 9 - 1.3
                slope = (side - root) / 9 + 0.12
                k = min(0.45, 7 / max(1, edge[2] + 11))
                if t < k:
                    r0 = start + (root - start) * t / k
                else:
                    a = (t - k) / (1 - k)
                    r0 = (
                        root
                        + (finish - root) * a * a * (3 - 2 * a)
                        + slope * (edge[2] + 4) * a * (1 - a) ** 2
                    )
                fac = weight * (1 - smooth((f - 0.61) / 0.24))
                r += (r0 - r) * fac
                p[2] += (z - p[2]) * fac
                r += 1.1 * math.exp(-(((u - 39) / 13) ** 2)) * math.sin(math.pi * f)
                if shape == "wide":
                    r += 3.6 * math.exp(-(((u - 39) / 14) ** 2)) * math.sin(math.pi * f)
                    r += (
                        2.9
                        * math.exp(-(((u - 98) / 20) ** 2))
                        * smooth((f - 0.27) / 0.25)
                    )
                    r -= front * 3.8 * smooth((f - 0.29) / 0.56)
                    p[2] -= front * 3 * smooth((f - 0.32) / 0.53)
            else:
                # Reduce the shelf at the snout while preserving the tooth cover.
                r -= front * (0.45 + 0.12 * (shape == "wide")) * math.sin(math.pi * f)
                r += (
                    1.18
                    * math.exp(-(((u - 184) / 24) ** 2))
                    * smooth((f - 0.33) / 0.37)
                )
                if shape == "wide":
                    p[2] += front * 1.3 * f
            p[0] = x0 + r * dx
            p[1] = y0 + r * dy
            if not upper:
                tu = 108 + 37 * triwave(f * 2.25 + 0.05 * math.sin(distance / 5) + 0.09)
                tv = 739 + 88 * triwave(
                    (distance + 5 + 1.1 * math.sin(f * 7 + distance / 13)) / 45
                )
                data["uv"][i] = [tu / 1024, 1 - tv / 1024]
                scale = (
                    1.02
                    + 0.06 * math.cos(distance / 9)
                    - 0.18 * math.exp(-(((f - 0.32) / 0.22) ** 2))
                )
                color = (1.08, 1.05, 1.03)
            else:
                tu = 123 + 48 * triwave(f * 1.20 + 0.04 * math.sin(distance / 6))
                tv = 862 + 57 * triwave(
                    (distance + 10 + 0.5 * math.sin(f * 7 + distance / 9)) / 24
                )
                data["uv"][i] = [tu / 1024, 1 - tv / 1024]
                scale = 1.7 + 0.45 * math.exp(-(((u - 67) / 24) ** 2))
                color = (1.02, 0.98, 1.02)
            if upper:
                blend = smooth((f - 0.19 + front * 0.11) / (0.35 - front * 0.10))
            else:
                blend = smooth((f - 0.14) / 0.32)
                scale *= 1 + 0.20 * math.exp(-(((u - 48) / 27) ** 2))
            data["tint"][i][3] = 0.25 + 0.75 * blend
            for n in range(3):
                data["tint"][i][n] *= 1 + (scale * color[n] - 1) * smooth(
                    (u - 10) / 63
                ) * (1 - smooth((f - 0.76) / 0.2))
    return data


if __name__ == "__main__":
    import json

    print(
        json.dumps(
            [
                dict(
                    margin(k),
                    wide=margin(k, "wide")["points"],
                    flex=margin(k, "flex")["points"],
                )
                for k in (True, False)
            ]
        )
    )
