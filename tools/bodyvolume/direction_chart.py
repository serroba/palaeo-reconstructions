"""Draw what `direction.build` measured, as two small SVGs.

Both read the dictionary that `direction.build` returns, so neither can
drift from `results.json`. A test draws the saved numbers again and
compares. The numbers behind every mark are in the review's tables.

`by-direction.svg` has a row for each ratio in each region. A marker is
the middle slab of a region's twenty and its line runs over the middle
half of them, on a log axis where 1 is the skin reaching as far as the
hull of its bones.

`cross-sections.svg` draws the outlines themselves: the hull's and the
skin's in one slab of each third of a region, with the hull's
half-height as the unit, so that a small animal and a large one are
drawn alike.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from bodyvolume.chart import AXIS, GRID, INK, QUIET, SURFACE

Results = Mapping[str, Any]

# The first three slots of the palette `chart.py` uses, in its order. An
# animal keeps its colour and its marker in both pictures, and text is never
# in a series colour.
SERIES = (
    ("alligator", "American alligator, CT scan", "#257de0", "circle"),
    ("original", "T. rex as the artist made it", "#f47230", "square"),
    ("knees", "T. rex, eighth refit", "#00b894", "diamond"),
)
# The second study: three living animals and the refit. A fourth series is
# past what the first three colours were checked for, so these four were
# checked together, every pair, for readers with and without colour vision
# deficiency. The alligator and the refit keep the colours they had.
SCAN_SERIES = (
    ("alligator", "American alligator, CT scan", "#257de0", "circle"),
    ("caiman", "Spectacled caiman, CT scan", "#ec4647", "triangle"),
    ("chicken", "Chicken, CT scan", "#f2a600", "square"),
    ("knees", "T. rex, eighth refit", "#00b894", "diamond"),
)
REGIONS = (("Neck", "Neck"), ("Torso", "Trunk"), ("Tail", "Tail"))
# What each picture says of itself: its title, the line under it, and what a
# reader who cannot see it is told.
FIRST = {
    "direction_title": "How far skin stands off the hull of its bones, by direction",
    "direction_described": (
        "For the neck, the trunk and the tail of a CT-scanned American alligator and of the licensed Tyrannosaurus"
        " model before and after eight refits: the skin's width and height over those of the hull of the bones,"
        " and how far the skin reaches above and below the middle of the hull over how far the hull does."
        " The numbers are in results.json beside this file and in the review's tables."
    ),
    "sections_described": (
        "For each of three regions and each of three animals, the outline of the hull of the bones and the outline"
        " of the skin in one slab of each third of the region, seen from behind with the animal's right to the"
        " right, and drawn with the hull's half-height in that slab as the unit. The alligator's tail is published"
        " with its bones straightened, so there each outline is drawn about its own middle."
    ),
}
SECOND = {
    "direction_title": "How far skin stands off the hull of its bones, by direction, in three living animals",
    "direction_described": (
        "For the neck, the trunk and the tail of a CT-scanned American alligator and spectacled caiman, for the trunk"
        " of a CT-scanned chicken, and for the licensed Tyrannosaurus model after eight refits: the skin's width and"
        " height over those of the hull of the bones, and how far the skin reaches above and below the middle of the"
        " hull over how far the hull does. The numbers are in results.json beside this file and in the review's tables."
    ),
    "sections_described": (
        "For each of three regions, the outline of the hull of the bones and the outline of the skin in one slab of"
        " each third of the region, for an American alligator, a spectacled caiman, a chicken's trunk and the"
        " refitted Tyrannosaurus model, seen from behind with the animal's right to the right, and drawn with the"
        " hull's half-height in that slab as the unit. The alligator's tail is published with its bones"
        " straightened, so there each outline is drawn about its own middle. A chicken's trunk is published with"
        " its tail."
    ),
}
KINDS = (
    ("wide", "Width"),
    ("tall", "Height"),
    ("above", "Above the hull's middle"),
    ("below", "Below the hull's middle"),
)
THIRDS = (("tail_end", "Towards the tail"), ("middle", "Middle"), ("head_end", "Towards the head"))
TICKS = (0.7, 1.0, 1.5, 2.0, 3.0, 5.0)
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
WIDTH = 860
LETTER = 5.7  # mean width of a 12 px letter, for laying out the legend


def measured(results: Results, series: str) -> Mapping[str, Any] | None:
    """One animal's regions, or nothing if the results do not hold it."""
    if series == "alligator" and "alligator" in results:
        found: Mapping[str, Any] = results["alligator"]["regions"]
        return found
    animal = results.get("scans", {}).get(series) or results.get("animals", {}).get(series)
    return None if animal is None else animal["regions"]


def marker(shape: str, x: float, y: float, colour: str, size: float = 4.5) -> str:
    """One series marker with a ring of the surface round it, so that two that meet stay apart."""
    ring = f'fill="{colour}" stroke="{SURFACE}" stroke-width="1.5"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size:.1f}" {ring}/>'
    if shape == "square":
        return f'<rect x="{x - size:.1f}" y="{y - size:.1f}" width="{2 * size:.1f}" height="{2 * size:.1f}" {ring}/>'
    if shape == "triangle":
        rise = size * 1.3
        corners = f"{x:.1f},{y - rise:.1f} {x + rise:.1f},{y + 0.8 * rise:.1f} {x - rise:.1f},{y + 0.8 * rise:.1f}"
        return f'<polygon points="{corners}" {ring}/>'
    reach = size * 1.25
    corners = f"{x:.1f},{y - reach:.1f} {x + reach:.1f},{y:.1f} {x:.1f},{y + reach:.1f} {x - reach:.1f},{y:.1f}"
    return f'<polygon points="{corners}" {ring}/>'


def opening(height: int, title: str, described: str) -> list[str]:
    start = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}"'
        f' role="img" font-family="{FONT}" font-size="12">'
    )
    return [
        start,
        f"<title>{title}</title>",
        f"<desc>{described}</desc>",
        f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
    ]


def legend(present: Sequence[tuple[str, str, str, str]], y: float, extra: Sequence[tuple[str, str]] = ()) -> list[str]:
    """A row that names each animal by its marker, then anything else by a drawn sample."""
    out = []
    x = 24.0
    for sample, label in extra:
        out.append(sample.format(x=x, y=y))
        out.append(f'<text x="{x + 30:.1f}" y="{y + 4:.1f}" fill="{INK}">{label}</text>')
        x += 30 + LETTER * len(label) + 26
    for _, label, colour, shape in present:
        out.append(marker(shape, x + 6, y, colour))
        out.append(f'<text x="{x + 18:.1f}" y="{y + 4:.1f}" fill="{INK}">{label}</text>')
        x += 18 + LETTER * len(label) + 26
    return out


def by_direction(results: Results, series: Sequence[tuple[str, str, str, str]] = SERIES, words: Mapping[str, str] = FIRST) -> str:
    """Each ratio in each region for each animal: the middle slab and the middle half, on a log axis."""
    present = [entry for entry in series if measured(results, entry[0]) is not None]
    rows: list[tuple[str, str, str]] = []
    for region, _ in REGIONS:
        for kind, _ in KINDS:
            if any(kind in (measured(results, key) or {}).get(region, {}) for key, *_ in present):
                rows.append((region, kind, dict(KINDS)[kind]))
    cells = {
        (region, kind, key): (measured(results, key) or {})[region][kind]
        for region, kind, _ in rows
        for key, *_ in present
        if kind in (measured(results, key) or {}).get(region, {})
    }
    low = min(TICKS[0], 0.95 * min(cell["lower_quartile"] for cell in cells.values()))
    high = max(TICKS[-1], 1.05 * max(cell["upper_quartile"] for cell in cells.values()))
    # A fourth animal takes a column of numbers from the plot and a line from each row.
    more = max(0, len(present) - 3)
    left, plot, top, head, row = 178, 500 - 44 * more, 118, 30, 44 + 14 * more
    span = math.log(high / low)

    def x(value: float) -> float:
        return left + plot * math.log(value / low) / span

    tops: list[float] = []
    headers: list[tuple[float, str]] = []
    at = float(top)
    seen = ""
    for region, _, _ in rows:
        if region != seen:
            headers.append((at, dict(REGIONS)[region]))
            at += head
            seen = region
        tops.append(at)
        at += row
    bottom = at
    height = int(bottom + 54)
    out = opening(height, words["direction_title"], words["direction_described"])
    out.append(f'<text x="24" y="32" font-size="16" font-weight="600" fill="{INK}">Skin over the hull of its bones, by direction</text>')
    out.append(
        f'<text x="24" y="54" fill="{QUIET}">Each region is cut into twenty slabs. Marker: the middle slab.'
        " Line: the middle half of them. 1 = the skin reaches as far as the hull.</text>"
    )
    out.extend(legend(present, 80))
    values = left + plot + 22
    for index, (_, _, colour, shape) in enumerate(present):
        out.append(marker(shape, values + 14 + 44 * index, top - 12, colour, 3.6))
    for tick in TICKS:
        strong = tick == 1.0
        out.append(
            f'<line x1="{x(tick):.1f}" y1="{top}" x2="{x(tick):.1f}" y2="{bottom:.1f}"'
            f' stroke="{AXIS if strong else GRID}" stroke-width="{1.5 if strong else 1}"/>'
        )
        out.append(f'<text x="{x(tick):.1f}" y="{bottom + 18:.1f}" text-anchor="middle" fill="{QUIET}">{tick:g}</text>')
    out.append(
        f'<text x="{left + plot / 2:.1f}" y="{bottom + 40:.1f}" text-anchor="middle" fill="{QUIET}">'
        "Skin ÷ hull of the bones, log scale</text>"
    )
    for y, name in headers:
        out.append(f'<text x="24" y="{y + 20:.1f}" font-weight="600" fill="{INK}">{name}</text>')
        out.append(f'<line x1="24" y1="{y + 0.5:.1f}" x2="{WIDTH - 24}" y2="{y + 0.5:.1f}" stroke="{GRID}"/>')
    offsets = [(index - (len(present) - 1) / 2) * 12 for index in range(len(present))]
    for (region, kind, label), y in zip(rows, tops, strict=True):
        middle = y + row / 2
        out.append(f'<text x="{left - 14}" y="{middle + 4:.1f}" text-anchor="end" fill="{INK}">{label}</text>')
        for index, (key, _, colour, shape) in enumerate(present):
            cell = cells.get((region, kind, key))
            where = values + 14 + 44 * index
            if cell is None:
                out.append(f'<text x="{where:.1f}" y="{middle + 4:.1f}" text-anchor="middle" fill="{QUIET}">–</text>')
                continue
            line = middle + offsets[index]
            out.append(
                f'<line x1="{x(cell["lower_quartile"]):.1f}" y1="{line:.1f}" x2="{x(cell["upper_quartile"]):.1f}"'
                f' y2="{line:.1f}" stroke="{colour}" stroke-width="2" stroke-linecap="round"/>'
            )
            out.append(marker(shape, x(cell["median"]), line, colour))
            out.append(f'<text x="{where:.1f}" y="{middle + 4:.1f}" text-anchor="middle" fill="{INK}">{cell["median"]:.2f}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def cross_sections(results: Results, series: Sequence[tuple[str, str, str, str]] = SERIES, words: Mapping[str, str] = FIRST) -> str:
    """The hull's outline and the skin's in one slab of each third, for each region and each animal that has it."""
    present = [entry for entry in series if measured(results, entry[0]) is not None]
    left, panel, gap, top, tall, title = 176, 210, 12, 122, 150, 34
    drawn: list[tuple[float, str, list[tuple[float, tuple[str, str, str, str], Mapping[str, Any], float]]]] = []
    at = float(top)
    for region, name in REGIONS:
        shown = [(entry, (measured(results, entry[0]) or {})[region]) for entry in present if region in (measured(results, entry[0]) or {})]
        if not shown:
            continue
        every = [
            point
            for _, found in shown
            for third, _ in THIRDS
            if found["outlines"].get(third)
            for which in ("hull", "skin")
            for point in found["outlines"][third][which]
        ]
        across = max(abs(point[0]) for point in every)
        upward = max(abs(point[1]) for point in every)
        scale = min((panel - 16) / (2 * across), (tall - 16) / (2 * upward))
        rows = []
        start = at
        at += title
        for entry, found in shown:
            rows.append((at, entry, found, scale))
            at += tall + gap
        drawn.append((start, name, rows))
        at += 8
    height = int(at + 16)
    out = opening(
        height,
        "The hull of the bones and the skin round it, in slabs across the neck, the trunk and the tail",
        words["sections_described"],
    )
    out.append(f'<text x="24" y="32" font-size="16" font-weight="600" fill="{INK}">The hull of the bones and the skin round it</text>')
    out.append(
        f'<text x="24" y="54" fill="{QUIET}">One slab from each third of a region, seen from behind.'
        " Every panel is drawn with its hull's half-height as the unit.</text>"
    )
    sample = (
        f'<rect x="{{x:.1f}}" y="{{y:.1f}}" width="22" height="12" transform="translate(0 -6)" fill="{GRID}" stroke="{QUIET}"/>'
    )
    out.extend(legend(present, 80, [(sample, "Hull of the bones")]))
    for index, (_, label) in enumerate(THIRDS):
        centre = left + index * (panel + gap) + panel / 2
        out.append(f'<text x="{centre:.1f}" y="{top - 8}" text-anchor="middle" fill="{QUIET}">{label}</text>')
    for start, name, rows in drawn:
        out.append(f'<line x1="24" y1="{start + 0.5:.1f}" x2="{WIDTH - 24}" y2="{start + 0.5:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="24" y="{start + 22:.1f}" font-weight="600" fill="{INK}">{name}</text>')
        for y, (_, label, colour, _), found, scale in rows:
            named = label.split(", ") if ", " in label else label.split(" as ")
            lines = [named[0]] + ([("as " if " as " in label else "") + named[1]] if len(named) > 1 else [])
            if not found["bones_placed_in_skin"]:
                lines.append("each about its own middle")
            for step, line in enumerate(lines):
                out.append(
                    f'<text x="24" y="{y + tall / 2 - 6 * (len(lines) - 1) + 14 * step + 4:.1f}"'
                    f' fill="{INK if step == 0 else QUIET}">{line}</text>'
                )
            for index, (third, _) in enumerate(THIRDS):
                x0 = left + index * (panel + gap)
                out.append(f'<rect x="{x0}" y="{y:.1f}" width="{panel}" height="{tall}" fill="none" stroke="{GRID}"/>')
                held = found["outlines"].get(third)
                if not held:
                    out.append(
                        f'<text x="{x0 + panel / 2:.1f}" y="{y + tall / 2 + 4:.1f}" text-anchor="middle" fill="{QUIET}">'
                        "no skin beside the hull here</text>"
                    )
                    continue
                cx, cy = x0 + panel / 2, y + tall / 2

                def path(points: Sequence[Sequence[float]], cx: float = cx, cy: float = cy, scale: float = scale) -> str:
                    return " ".join(f"{cx + scale * px:.1f},{cy - scale * py:.1f}" for px, py in points)

                out.append(f'<polygon points="{path(held["hull"])}" fill="{GRID}" stroke="{QUIET}" stroke-width="1"/>')
                out.append(
                    f'<polygon points="{path(held["skin"])}" fill="none" stroke="{colour}" stroke-width="2"'
                    ' stroke-linejoin="round"/>'
                )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def figures(results: Results) -> dict[str, str]:
    """Both pictures of the first study by the names they are saved under."""
    return {"by-direction.svg": by_direction(results), "cross-sections.svg": cross_sections(results)}


def figures_of_scans(results: Results) -> dict[str, str]:
    """Both pictures of the second study, which sets several scanned animals beside the refit."""
    return {
        "by-direction.svg": by_direction(results, SCAN_SERIES, SECOND),
        "cross-sections.svg": cross_sections(results, SCAN_SERIES, SECOND),
    }
