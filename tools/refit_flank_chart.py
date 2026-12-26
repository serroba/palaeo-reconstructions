"""Say how the eleventh refit's numbers are drawn, as two small SVGs.

`IN_MOTION` is what `refit_motion_chart.figure` is told so that it draws
this study's three animals from the numbers `tools/rex_flank.py` saves as
`refit.json`: the artist's, the tenth refit's and the eleventh's. An
animal keeps the colour its place has in the ninth refit's chart.

`plan` draws the trunk from above out of the same numbers: the hull of
its bones, the tenth refit's skin, the eleventh's, and where the rule
puts a skin. A test draws the saved numbers again and compares, so
neither picture can drift from them.
"""

import math
from collections.abc import Mapping
from typing import Any

import refit_belly_chart as ninth
import refit_motion_chart as motion

Numbers = Mapping[str, Any]

COLOURS = ninth.COLOURS
IN_MOTION: dict[str, Any] = {
    "series": (
        ("original", "As the artist made it", "artist's", COLOURS[0]),
        ("again", "Tenth refit: knees turned again", "tenth", COLOURS[1]),
        ("flank", "Eleventh refit: flank over its bones", "eleventh", COLOURS[2]),
    ),
    "title": "Where a limb passes through the body, before and after the flank is brought out",
    "heading": "A limb through the body, before and after the flank is brought out",
    "described": (
        "For each of the four clips, frame by frame: how many pairs of the skin's triangles pass through each"
        " other between a limb and a part of the body that lies apart from it at rest, how many between a limb"
        " and skin of the body that lies beside it at rest, and how many in all, for the artist's animal, the"
        " tenth refit and the eleventh. The numbers are in refit.json beside this file and summed up in the"
        " review's tables."
    ),
    "rows": (
        ("apart_at_rest", "Pairs between a limb and a part of the body apart from it at rest", 1.0),
        ("side_by_side", "Pairs between a limb and skin of the body beside it at rest", 1.0),
        ("pairs", "Every pair of triangles that pass through each other", 1.0),
    ),
}

SURFACE, INK, QUIET, GRID, AXIS = motion.SURFACE, motion.INK, motion.QUIET, motion.GRID, motion.AXIS
HULL, HULL_EDGE = ninth.HULL, ninth.HULL_EDGE
TENTH, ELEVENTH = COLOURS[1], COLOURS[2]
WIDTH, LEFT, RIGHT = 860, 56, 150
TOP, FOOT = 132, 58
TITLE = "The trunk from above: the hull of its bones, the skin before and after, and where the rule puts a skin"
DESCRIBED = (
    "The Tyrannosaurus trunk seen from above, the hips' end to the left and the animal's own left at the top, slab by"
    " slab: how far the hull of its bones reaches to each side, how far the tenth refit's skin, the eleventh refit's"
    " skin and the skin that three factors learned from living animals predict. Every number is in refit.json beside"
    " this file, under trunk."
)


def plan(numbers: Numbers) -> str:
    """The trunk from above, drawn from the numbers under `trunk`."""
    found = numbers["trunk"]
    along = list(found["along_m"])
    step = along[1] - along[0]
    long = along[-1] + step / 2
    sides = ("left", "right")
    every = [value for side in sides for value in (*found[f"hull_{side}_m"], *found[f"predicted_{side}_m"], *found[f"skin_{side}_m"]["again"], *found[f"skin_{side}_m"]["flank"])]
    low, high = min(every) - 0.1, max(every) + 0.1
    scale = (WIDTH - LEFT - RIGHT) / long
    height = TOP + (high - low) * scale + FOOT

    def x(metres: float) -> float:
        return LEFT + metres * scale

    def y(metres: float) -> float:
        # Seen from above with the head to the right, the animal's left is at the top, and its left is the lesser number.
        return TOP + (metres - low) * scale

    xs = [x(one) for one in along]
    font = "system-ui, -apple-system, 'Segoe UI', sans-serif"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:.0f}" width="{WIDTH}" height="{height:.0f}" role="img" font-family="{font}" font-size="12">',
        f"<title>{TITLE}</title>",
        f"<desc>{DESCRIBED}</desc>",
        f'<rect width="{WIDTH}" height="{height:.0f}" fill="{SURFACE}"/>',
        f'<text x="{LEFT}" y="28" font-size="16" font-weight="600" fill="{INK}">The trunk from above, before and after its flank is brought out</text>',
        f'<text x="{LEFT}" y="48" fill="{QUIET}">Hips to the left, shoulders to the right, the animal\'s left at the top. Distances to each side of the middle of the hull\'s points.</text>',
    ]
    legend = (
        ("hull", "Hull of the trunk's bones"),
        ("rule", "Skin the rule predicts"),
        ("again", "Tenth refit's skin"),
        ("flank", "Eleventh refit's flank"),
    )
    at = float(LEFT)
    for kind, label in legend:
        if kind == "hull":
            out.append(f'<rect x="{at:.0f}" y="66" width="22" height="12" fill="{HULL}" stroke="{HULL_EDGE}"/>')
        elif kind == "rule":
            out.append(f'<line x1="{at:.0f}" x2="{at + 22:.0f}" y1="72" y2="72" stroke="{INK}" stroke-width="1.5" stroke-dasharray="5 4"/>')
        else:
            out.append(f'<line x1="{at:.0f}" x2="{at + 22:.0f}" y1="72" y2="72" stroke="{TENTH if kind == "again" else ELEVENTH}" stroke-width="2.5"/>')
        out.append(f'<text x="{at + 28:.0f}" y="76" fill="{INK}">{label}</text>')
        at += 28 + motion.LETTER * len(label) + 26
    # Distances across every half metre.
    mark = math.floor(low * 2) / 2
    while mark <= high:
        if mark >= low:
            out.append(f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y(mark):.1f}" y2="{y(mark):.1f}" stroke="{GRID}"/>')
            out.append(f'<text x="{LEFT - 8}" y="{y(mark) + 4:.1f}" text-anchor="end" fill="{QUIET}">{f"{abs(mark):.1f} m" if mark else "0"}</text>')
        mark = round(mark + 0.5, 6)
    hull = ninth.path(xs, [y(one) for one in found["hull_left_m"]]) + " L" + " L".join(f"{a:.1f} {y(b):.1f}" for a, b in zip(reversed(xs), reversed(found["hull_right_m"]), strict=True)) + " Z"
    out.append(f'<path d="{hull}" fill="{HULL}" stroke="{HULL_EDGE}"/>')
    out.extend(
        f'<path d="{ninth.path(xs, [y(one) for one in found[f"predicted_{side}_m"]])}" fill="none" stroke="{INK}" stroke-width="1.5" stroke-dasharray="5 4"/>' for side in sides
    )
    for key, colour in (("again", TENTH), ("flank", ELEVENTH)):
        out.extend(
            f'<path d="{ninth.path(xs, [y(one) for one in found[f"skin_{side}_m"][key]])}" fill="none" stroke="{colour}" stroke-width="2.5" stroke-linejoin="round"/>'
            for side in sides
        )
    # The corner of the hull that stood farthest outside the skin, and what the skin does there now.
    was, now = numbers["at_rest"]["again"]["trunk_farthest_bone"], numbers["at_rest"]["flank"]["trunk_farthest_bone"]
    if was["outside_m"] > 0:
        side = "left" if was["across_m"] < 0 else "right"
        cx, cy = xs[was["slab"]], y(found[f"hull_{side}_m"][was["slab"]])
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="none" stroke="{INK}" stroke-width="1.5"/>')
        # The words go inside the hull, towards its middle, where no line runs.
        inward = 1 if side == "left" else -1
        words = (f"Bone {was['outside_m'] * 100:.1f} cm outside the tenth's skin here.", f"Nowhere more than {now['outside_m'] * 100:.1f} cm outside the eleventh's.")
        for row, label in enumerate(words if inward > 0 else reversed(words)):
            out.append(f'<text x="{cx - 14:.1f}" y="{cy + inward * (30 + 16 * row) + 4:.1f}" text-anchor="end" fill="{INK}">{label}</text>')
    ends = [(f"{side}, {name}", found[f"skin_{side}_m"][key][-1]) for side in sides for key, name in (("again", "tenth"), ("flank", "eleventh"))]
    placed = motion.spread([y(value) for _, value in ends], motion.APART, TOP, height - FOOT)
    for (label, _), where in zip(ends, placed, strict=True):
        out.append(f'<text x="{xs[-1] + 10:.1f}" y="{where + 4:.1f}" fill="{INK}">{label}</text>')
    out.append(f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{height - FOOT + 8:.1f}" y2="{height - FOOT + 8:.1f}" stroke="{AXIS}"/>')
    out.extend(
        f'<text x="{x(metres):.1f}" y="{height - FOOT + 26:.1f}" text-anchor="middle" fill="{QUIET}">{metres} m</text>' for metres in range(int(long) + 1)
    )
    out.append(f'<text x="{LEFT}" y="{height - 12:.1f}" fill="{QUIET}">From the hips\' end of the hull. The rule: the hull\'s reach straight to a side times {numbers["source"]["factors"]["sides"]:.2f}.</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
