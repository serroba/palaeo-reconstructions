"""Second scaly margin study. Keep the v1 reference generator reproducible."""

from math import cos, exp, pi, radians, sin

if __package__:
    from .rex_lips import curve, triwave
    from .rex_lips import margin as original
else:
    from rex_lips import curve, triwave
    from rex_lips import margin as original


def smooth(f):
    t = min(1, max(0, f))
    return t * t * (3 - 2 * t)


def margin(upper, shape="rest"):
    if shape not in ("rest", "flex", "wide"):
        raise ValueError("Unknown lip shape")
    data = original(upper, int(shape == "wide"))
    if len(data["points"]) != 369 * 29:
        raise ValueError("Unexpected v1 margin grid")
    for i, (x, y, z) in enumerate(data["points"]):
        column, row = divmod(i, 29)
        s = (column - 184) / 184
        length = 178 * s
        f = row / 28
        u = 210 - 220 * abs(s)
        t = max(u - 120, 0) * pi / 180
        dx = (1 if s >= 0 else -1) * cos(t)
        dy = sin(t)
        front = smooth((u - 120) / 69)
        side = smooth((u - 42) / 45)
        edge = smooth((f - 0.35) / 0.6)

        # Relax the rounded upper roll and follow the line of the maxilla.
        lift = curve(
            u,
            [
                (-10, 0),
                (20, 0),
                (55, 1),
                (79, 2),
                (98, 2.1),
                (117, 3.3),
                (140, 3.9),
                (162, 3.4),
                (190, 3),
                (210, 3),
            ],
        )[0]
        if shape == "wide":
            lift *= 0.26
        if upper:
            z += lift * smooth((f - 0.1) / 0.82)
            dr = -side * (0.15 + 0.26 * sin(pi * f) + front * 0.12)
            dr += 1.25 * front * exp(-(((f - 0.42) / 0.27) ** 2))
            dr += 0.83 * exp(-(((u - 48) / 10) ** 2)) * sin(pi * f)
            dr -= side * 0.82 * exp(-(((f - 0.79) / 0.13) ** 2))
        else:
            z += lift * smooth((f - 0.24) / 0.72)
            # Draw the chin back to the bony outline in a smooth taper.
            dr = -(1 - smooth((f - 0.2) / 0.78)) * (front * 6.5 + side * 0.1)
            dr -= side * (0.15 + 0.2 * front)
            z -= (2.0 * front + 0.9 * side) * sin(pi * f) ** 2
            dr += (0.6 + 3.1 * front) * exp(-(((f - 0.20) / 0.19) ** 2))
            z -= front * (1 - f) ** 2 * 4.6
            dr -= 1.20 * exp(-(((u - 52) / 13) ** 2)) * exp(-(((f - 0.5) / 0.16) ** 2))
            dr += 1.1 * exp(-(((u - 123) / 17) ** 2)) * sin(pi * f)
            dr += 1.75 * exp(-(((u - 163) / 15) ** 2)) * smooth((f - 0.24) / 0.42)
            dr += 0.9 * exp(-(((u - 80) / 38) ** 2)) * smooth((f - 0.22) / 0.53)
            dr += 1.55 * exp(-(((u - 148) / 12) ** 2)) * edge
            dr += 1.5 * exp(-(((u - 42) / 22) ** 2)) * sin(pi * f)
            dr += 1.1 * side * exp(-(((f - 0.68) / 0.19) ** 2))
        # Narrow the corner and sink the rear attachment into the cheek.
        dr += 1.6 * exp(-(((u - 17) / 11) ** 2)) * sin(pi * f)
        if not upper:
            dr += 2.8 * exp(-(((u - 2) / 9) ** 2)) * sin(pi * f)
        if shape == "wide":
            dr *= 0.52
            if not upper:
                dr -= 7.0 * exp(-(((u - 26) / 19) ** 2))
                dr += 1.3 * exp(-(((u - 96) / 18) ** 2)) * sin(pi * f)
        if shape == "flex":
            arc = y * radians(3.36) * smooth((u - 15) / 46)
            z += arc * (-0.30 if upper else 0.70) * smooth((f - 0.10) / 0.84)
            dr += 0.32 * side * edge
        if not upper and f > 0.91:
            z -= smooth((f - 0.91) / 0.09) * (0.2 if shape != "wide" else 2)
        data["points"][i] = [x + dx * dr, y + dy * dr, z]

        # Vary the UV phase between jaws, reusing two islands of the head atlas.
        a = length + 1.2 * sin(4 * f + length / 27) + 1.1 * sin(length / 7)
        if upper:
            tu = 198 + 90 * triwave((a + 22 + 0.9 * sin(5 * f + a / 16)) / 38)
            tv = 549 + 38 * triwave(f * 1.67 + 0.06 * sin(a / 6 + 4 * f) + 0.16)
        else:
            tu = 112 + 41 * triwave(
                (f - 0.18) * (2.8 + 1.27 * front)
                + 0.09 * sin(a / 10 + f * 2)
                + 0.04 * sin(a / 3)
            )
            tv = 706 + 132 * triwave((a + 38 + 1.5 * sin(6 * f + length / 22)) / 52)
        # Fade into the scaly cheek without a hard change in scale direction.
        if upper:
            cheek = 1 - smooth((u - 42) / 36)
            tv += cheek * 2.4 * sin(14 * f + a / 7)
            tu += cheek * 3.4 * sin(4 * f + a / 4)
        data["uv"][i] = [tu / 1024, 1 - tv / 1024]
        scale = (0.71 if upper else 0.90) * (1 + 0.08 * sin(length / 10 + f * 2))
        scale *= 1 - 0.19 * exp(-(((f - 0.80) / 0.12) ** 2))
        hue = (1.04, 1.00, 0.93) if upper else (1.07, 0.95, 0.90)
        # Warm the mucosal edge as it turns into shadow.
        inner = smooth((f - 0.87) / 0.12)
        inside = (0.154, 0.075, 0.059)
        data["tint"][i] = [
            v * scale * factor * (1 - inner) + inner * c
            for v, factor, c in zip(data["tint"][i], hue, inside)
        ] + [1]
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
