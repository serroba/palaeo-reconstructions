"""Draw the held-out result as one small SVG.

It reads the dictionary that `holdout.build` returns, so the picture cannot
drift from `results.json`. The numbers behind every mark are in the review's
tables, which `report` prints from the same dictionary.
"""

import math
from collections.abc import Mapping
from typing import Any

from bodyvolume.estimate import BODY, BODY_NO_TAIL, MEDIAN, PLAIN_HULL, REGIONS

Results = Mapping[str, Any]

NAMES = {
    BODY: "Whole body",
    BODY_NO_TAIL: "Whole body, no tail",
    "Head": "Head",
    "Neck": "Neck",
    "Torso": "Torso",
    "Tail": "Tail",
    "Humeral": "Upper arm",
    "Forearm": "Forearm",
    "Hand": "Hand",
    "Thigh": "Thigh",
    "Shank": "Shank",
    "MT": "Metatarsus",
    "Pes": "Foot",
}
GROUPS = {"bird": "Birds", "crocodilian": "Crocodilians", "lepidosaur": "Lepidosaurs"}
POOLS = {
    "bird": "birds",
    "crocodilian": "crocodilians",
    "lepidosaur": "lepidosaurs",
    "non_avian": "crocodilians and lepidosaurs",
}

# Chart colours: the first three categorical slots of a palette checked to
# stay apart for colour-blind readers in any pairing. Each series has its own
# marker shape as well, and text is never in a series colour.
SURFACE, INK, QUIET, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = (
    ("own", "Median ratio of its own group, itself left out", "#257de0"),
    ("other", "Median ratio of the other group", "#f47230"),
    ("hull", "Plain hull, no factor", "#00b894"),
)
# Test group, its leave-one-out design, and the design that uses the other group.
PANELS = (
    ("crocodilian", "crocodilian_from_crocodilian", "crocodilian_from_bird"),
    ("bird", "bird_from_bird", "bird_from_crocodilian"),
)
ROWS = (BODY_NO_TAIL, *REGIONS)
TICKS = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
WIDTH, LABELS, PANEL, GAP, TOP = 860, 138, 336, 30, 104
# The whole-body row is taller, so that its three medians can be printed.
FIRST_ROW, ROW = 48, 33
LETTER = 5.7  # mean width of a 12 px letter, for laying out the legend


def _marker(kind: str, x: float, y: float, colour: str) -> str:
    """An 8 px marker with a ring of the surface colour around it."""
    ring = f'fill="{colour}" stroke="{SURFACE}" stroke-width="2"'
    if kind == "own":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" {ring}/>'
    if kind == "other":
        corners = ((x, y - 5.5), (x + 5.5, y), (x, y + 5.5), (x - 5.5, y))
        points = " ".join(f"{a:.1f},{b:.1f}" for a, b in corners)
        return f'<polygon points="{points}" {ring}/>'
    return f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" {ring}/>'


def _count(cells: Mapping[str, Any]) -> str:
    seen = sorted({cells[row][MEDIAN]["n"] for row in ROWS if row in cells})
    return str(seen[0]) if len(seen) == 1 else f"{seen[0]} to {seen[-1]}"


def figure(results: Results) -> str:
    """Estimate ÷ measured volume by region for two test groups, on a log axis.

    Each row has three series: the group's own median ratio with the test
    animal left out, the other group's median ratio, and the plain hull.
    A marker is the median animal and its line runs from the least to the
    greatest.
    """
    designs = results["holdouts"]
    kinds = [kind for kind, *_ in SERIES]
    colour = {kind: c for kind, _, c in SERIES}
    drawn: list[tuple[int, int, str, list[float]]] = []
    for p, (_, own, other) in enumerate(PANELS):
        for r, row in enumerate(ROWS):
            for kind, design, rule in (
                ("own", own, MEDIAN),
                ("other", other, MEDIAN),
                ("hull", own, PLAIN_HULL),
            ):
                cell = designs[design]["cells"].get(row, {}).get(rule, {"n": 0})
                if cell["n"]:
                    drawn.append((p, r, kind, [1 + e / 100 for e in cell["signed"]]))
    low = min(0.07, 0.9 * min(min(v) for *_, v in drawn))
    high = max(15.0, 1.1 * max(max(v) for *_, v in drawn))
    span = math.log10(high / low)
    tops = [TOP] + [TOP + FIRST_ROW + ROW * r for r in range(len(ROWS))]
    bottom = tops[-1]
    height = bottom + 50

    def x(panel: int, value: float) -> float:
        return LABELS + panel * (PANEL + GAP) + PANEL * math.log10(value / low) / span

    def y(row: int, kind: str | None = None) -> float:
        middle = (tops[row] + tops[row + 1]) / 2
        step = (tops[row + 1] - tops[row]) / 3.7
        return middle if kind is None else middle + step * (kinds.index(kind) - 1)

    font = "system-ui, -apple-system, 'Segoe UI', sans-serif"
    described = (
        "For crocodilians and birds, estimated volume divided by measured volume"
        " for each body region, using the median ratio of the animal's own group,"
        " the median ratio of the other group, and the plain hull. The numbers are"
        " in the tables of the review beside this file."
    )
    reading = (
        "Marker: the median animal. Line: least to greatest."
        " Every animal is estimated from others, never from itself."
    )
    opening = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}"'
        f' width="{WIDTH}" height="{height}" role="img" font-family="{font}"'
        ' font-size="12">'
    )
    out = [opening]
    out.append("<title>Error of hull-based volume estimates by body region</title>")
    out.append(f"<desc>{described}</desc>")
    out.append(f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>')
    out.append(
        f'<text x="16" y="26" font-size="15" font-weight="600" fill="{INK}">'
        "Estimated volume as a multiple of the measured volume</text>"
    )
    out.append(f'<text x="16" y="46" fill="{QUIET}">{reading}</text>')
    at = 16.0
    for kind, label, c in SERIES:
        out.append(_marker(kind, at + 6, 64, c))
        out.append(f'<text x="{at + 17:.1f}" y="68" fill="{INK}">{label}</text>')
        at += 17 + LETTER * len(label) + 26
    for p, (group, own, other) in enumerate(PANELS):
        left = x(p, low)
        cells = designs[own]["cells"]
        donors = POOLS[designs[other]["donors"][0]]
        out.append(
            f'<text x="{left:.1f}" y="{TOP - 10}" fill="{QUIET}">'
            f'<tspan font-weight="600" fill="{INK}">{GROUPS[group]}</tspan>'
            f"  ·  other group: {donors}</text>"
        )
        out.append(
            f'<text x="{left + PANEL:.1f}" y="{TOP - 10}" text-anchor="end"'
            f' fill="{QUIET}">n = {_count(cells)}</text>'
        )
        for tick in TICKS:
            tx = x(p, tick)
            exact = tick == 1.0
            look = (
                f'stroke="{QUIET}" stroke-width="1.5" stroke-dasharray="6 4"'
                if exact
                else f'stroke="{GRID}"'
            )
            out.append(
                f'<line x1="{tx:.1f}" y1="{TOP}" x2="{tx:.1f}" y2="{bottom}" {look}/>'
            )
            out.append(
                f'<text x="{tx:.1f}" y="{bottom + 17}" text-anchor="middle"'
                f' font-size="11" fill="{QUIET}">'
                f"{'exact' if exact else f'{tick:g}×'}</text>"
            )
        out.append(
            f'<line x1="{left:.1f}" y1="{bottom}" x2="{left + PANEL:.1f}"'
            f' y2="{bottom}" stroke="{AXIS}"/>'
        )
        out.append(
            f'<text x="{left + PANEL / 2:.1f}" y="{bottom + 37}" text-anchor="middle"'
            f' fill="{QUIET}">estimate ÷ measured, log scale</text>'
        )
        if "Tail" not in cells:
            out.append(
                f'<text x="{x(p, 1.0) + 8:.1f}" y="{y(ROWS.index("Tail")) + 4:.1f}"'
                f' font-size="11" fill="{QUIET}">no tail region in the bird table</text>'
            )
    for r, row in enumerate(ROWS):
        weight = ' font-weight="600"' if row == BODY_NO_TAIL else ""
        out.append(
            f'<text x="{LABELS - 12}" y="{y(r) + 4:.1f}" text-anchor="end"{weight}'
            f' fill="{INK}">{NAMES[row]}</text>'
        )
        if r:
            out.append(
                f'<line x1="{LABELS}" y1="{tops[r]}" x2="{WIDTH - 20}"'
                f' y2="{tops[r]}" stroke="{GRID}"/>'
            )
    for p, r, kind, (median, least, greatest) in drawn:
        cy = y(r, kind)
        out.append(
            f'<line x1="{x(p, least):.1f}" y1="{cy:.1f}" x2="{x(p, greatest):.1f}"'
            f' y2="{cy:.1f}" stroke="{colour[kind]}" stroke-width="2"'
            ' stroke-linecap="round"/>'
        )
        out.append(_marker(kind, x(p, median), cy, colour[kind]))
        if r == 0:
            # Only the whole-body medians are printed. The rest are in the tables.
            # The surface-coloured outline keeps a label clear of the grid.
            out.append(
                f'<text x="{x(p, greatest) + 8:.1f}" y="{cy + 4:.1f}" font-size="11"'
                f' fill="{INK}" stroke="{SURFACE}" stroke-width="3"'
                f' paint-order="stroke">{median:.2f}×</text>'
            )
    out.append("</svg>")
    return "\n".join(out) + "\n"
