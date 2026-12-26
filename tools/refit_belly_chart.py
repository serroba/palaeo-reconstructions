"""Say how the ninth refit's numbers are drawn, as two small SVGs.

`IN_MOTION` is what `refit_motion_chart.figure` is told so that it draws
this study's three animals from the numbers `tools/rex_belly.py` saves as
`refit.json`: the artist's, the eighth refit's and the ninth's. An animal
keeps the colour it has in the eighth refit's chart, and the ninth takes
the one the seventh had there.

`trunk` draws the trunk from its side out of the same numbers: the hull
of its bones, the eighth refit's skin, the ninth's, and where the rule
puts a skin. A test draws the saved numbers again and compares, so
neither picture can drift from them.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import refit_motion_chart as motion
import refit_weight_chart as before

Numbers = Mapping[str, Any]

COLOURS = before.COLOURS
IN_MOTION: dict[str, Any] = {
    "series": (
        ("original", "As the artist made it", "artist's", COLOURS[0]),
        ("knees", "Eighth refit: knees turned out", "eighth", COLOURS[1]),
        ("belly", "Ninth refit: belly over its bones", "ninth", COLOURS[2]),
    ),
    "title": "Where a limb passes through the body, before and after the belly is brought down",
    "heading": "A limb through the body, before and after the belly is brought down",
    "described": (
        "For each of the four clips, frame by frame: how many pairs of the skin's triangles pass through each"
        " other between a limb and a part of the body that lies apart from it at rest, how many between a limb"
        " and skin of the body that lies beside it at rest, and how many in all, for the artist's animal, the"
        " eighth refit and the ninth. The numbers are in refit.json beside this file and summed up in the"
        " review's tables."
    ),
    "rows": (
        ("apart_at_rest", "Pairs between a limb and a part of the body apart from it at rest", 1.0),
        ("side_by_side", "Pairs between a limb and skin of the body beside it at rest", 1.0),
        ("pairs", "Every pair of triangles that pass through each other", 1.0),
    ),
}

SURFACE, INK, QUIET, GRID, AXIS = motion.SURFACE, motion.INK, motion.QUIET, motion.GRID, motion.AXIS
HULL, HULL_EDGE = "#dcdcdc", "#8a8a8a"
EIGHTH, NINTH = COLOURS[1], COLOURS[2]
WIDTH, LEFT, RIGHT = 860, 56, 150
TOP, FOOT = 132, 58
TITLE = "The trunk from its side: the hull of its bones, the skin before and after, and where the rule puts a skin"
DESCRIBED = (
    "The Tyrannosaurus trunk seen from its side, the hips' end to the left, slab by slab: the top and the bottom of"
    " the hull of its bones, of the eighth refit's skin, of the ninth refit's skin and of the skin that three factors"
    " learned from living animals predict. The ninth refit's back is the eighth's. Every number is in refit.json"
    " beside this file, under trunk."
)


def path(xs: Sequence[float], ys: Sequence[float]) -> str:
    """A line through some points, as an SVG path."""
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys, strict=True))


def trunk(numbers: Numbers) -> str:
    """The trunk from its side, drawn from the numbers under `trunk`."""
    found = numbers["trunk"]
    along = list(found["along_m"])
    step = along[1] - along[0]
    long = along[-1] + step / 2
    tops = [*found["hull_top_m"], *found["predicted_top_m"], *found["skin_top_m"]["knees"]]
    bottoms = [*found["hull_bottom_m"], *found["predicted_bottom_m"], *found["skin_bottom_m"]["knees"], *found["skin_bottom_m"]["belly"]]
    high, low = max(tops) + 0.1, min(bottoms) - 0.1
    scale = (WIDTH - LEFT - RIGHT) / long
    height = TOP + (high - low) * scale + FOOT

    def x(metres: float) -> float:
        return LEFT + metres * scale

    def y(metres: float) -> float:
        return TOP + (high - metres) * scale

    xs = [x(one) for one in along]
    font = "system-ui, -apple-system, 'Segoe UI', sans-serif"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:.0f}" width="{WIDTH}" height="{height:.0f}" role="img" font-family="{font}" font-size="12">',
        f"<title>{TITLE}</title>",
        f"<desc>{DESCRIBED}</desc>",
        f'<rect width="{WIDTH}" height="{height:.0f}" fill="{SURFACE}"/>',
        f'<text x="{LEFT}" y="28" font-size="16" font-weight="600" fill="{INK}">The trunk from its side, before and after its belly is brought down</text>',
        f'<text x="{LEFT}" y="48" fill="{QUIET}">Hips to the left, shoulders to the right. Heights in metres about the middle of the hull of the bones, slab by slab.</text>',
    ]
    # The legend, in the order the lines lie from the bottom.
    legend = (
        ("hull", "Hull of the trunk's bones"),
        ("rule", "Skin the rule predicts"),
        ("knees", "Eighth refit's skin"),
        ("belly", "Ninth refit's belly"),
    )
    at = float(LEFT)
    for kind, label in legend:
        if kind == "hull":
            out.append(f'<rect x="{at:.0f}" y="66" width="22" height="12" fill="{HULL}" stroke="{HULL_EDGE}"/>')
        elif kind == "rule":
            out.append(f'<line x1="{at:.0f}" x2="{at + 22:.0f}" y1="72" y2="72" stroke="{INK}" stroke-width="1.5" stroke-dasharray="5 4"/>')
        else:
            out.append(f'<line x1="{at:.0f}" x2="{at + 22:.0f}" y1="72" y2="72" stroke="{EIGHTH if kind == "knees" else NINTH}" stroke-width="2.5"/>')
        out.append(f'<text x="{at + 28:.0f}" y="76" fill="{INK}">{label}</text>')
        at += 28 + motion.LETTER * len(label) + 26
    # Heights every half metre.
    mark = math.floor(low * 2) / 2
    while mark <= high:
        if mark >= low:
            out.append(f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y(mark):.1f}" y2="{y(mark):.1f}" stroke="{GRID}"/>')
            out.append(f'<text x="{LEFT - 8}" y="{y(mark) + 4:.1f}" text-anchor="end" fill="{QUIET}">{mark:+.1f}</text>')
        mark = round(mark + 0.5, 6)
    hull = path(xs, [y(one) for one in found["hull_top_m"]]) + " L" + " L".join(f"{a:.1f} {y(b):.1f}" for a, b in zip(reversed(xs), reversed(found["hull_bottom_m"]), strict=True)) + " Z"
    out.append(f'<path d="{hull}" fill="{HULL}" stroke="{HULL_EDGE}"/>')
    out.extend(
        f'<path d="{path(xs, [y(one) for one in found[which]])}" fill="none" stroke="{INK}" stroke-width="1.5" stroke-dasharray="5 4"/>'
        for which in ("predicted_top_m", "predicted_bottom_m")
    )
    out.extend(
        f'<path d="{path(xs, [y(one) for one in found[which]["knees"]])}" fill="none" stroke="{EIGHTH}" stroke-width="2.5" stroke-linejoin="round"/>'
        for which in ("skin_top_m", "skin_bottom_m")
    )
    out.append(f'<path d="{path(xs, [y(one) for one in found["skin_bottom_m"]["belly"]])}" fill="none" stroke="{NINTH}" stroke-width="2.5" stroke-linejoin="round"/>')
    # The lowest point of the hull, and what the skin does there.
    low_at = numbers["lowest_bone"]["knees"]["slab"]
    was, now = numbers["lowest_bone"]["knees"]["bone_outside"], numbers["lowest_bone"]["belly"]["bone_outside"]
    cx, cy = xs[low_at], y(found["hull_bottom_m"][low_at])
    out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="none" stroke="{INK}" stroke-width="1.5"/>')
    out.append(f'<text x="{cx:.1f}" y="{cy + 24:.1f}" text-anchor="middle" fill="{INK}">Lowest bone: {was * 100:.1f} cm below the eighth\'s skin, {-now * 100:.1f} cm inside the ninth\'s</text>')
    # Each line named at its end.
    ends = (
        ("back, both refits", found["skin_top_m"]["knees"][-1]),
        ("belly, eighth", found["skin_bottom_m"]["knees"][-1]),
        ("belly, ninth", found["skin_bottom_m"]["belly"][-1]),
    )
    placed = motion.spread([y(value) for _, value in ends], motion.APART, TOP, height - FOOT)
    for (label, _), where in zip(ends, placed, strict=True):
        out.append(f'<text x="{xs[-1] + 10:.1f}" y="{where + 4:.1f}" fill="{INK}">{label}</text>')
    out.append(f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{height - FOOT + 8:.1f}" y2="{height - FOOT + 8:.1f}" stroke="{AXIS}"/>')
    out.extend(
        f'<text x="{x(metres):.1f}" y="{height - FOOT + 26:.1f}" text-anchor="middle" fill="{QUIET}">{metres} m</text>' for metres in range(int(long) + 1)
    )
    out.append(f'<text x="{LEFT}" y="{height - 12:.1f}" fill="{QUIET}">From the hips\' end of the hull. The rule: the hull\'s reach times {numbers["source"]["factors"]["above"]:.2f} above its middle and {numbers["source"]["factors"]["below"]:.2f} below.</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
