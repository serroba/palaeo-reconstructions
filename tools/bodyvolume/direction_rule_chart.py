"""Draw what `direction_rule.build` found, as three small SVGs.

All read the dictionary that `direction_rule.build` returns, so none can
drift from `results.json`. A test draws the saved numbers again and
compares.

`held-out.svg` has a row for each rule. A marker is one animal held out:
the middle error of the reach the other animals predict for its skin.
Its line runs to the error that nine in ten of its reaches are under.

`held-out-sections.svg` draws what that error looks like: each animal's
hull, its skin as scanned, and its skin as the other animals predict it,
in one slab of each third of the trunk.

`trunk-beside-rule.svg` sets the Tyrannosaurus beside the chosen rule,
in metres: from the side, from above, and from behind in three slabs.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from bodyvolume.chart import AXIS, GRID, INK, QUIET
from bodyvolume.direction_chart import (
    LETTER,
    SCAN_SERIES,
    SERIES,
    THIRDS,
    WIDTH,
    marker,
    opening,
)

Results = Mapping[str, Any]

LIVING = tuple(entry for entry in SCAN_SERIES if entry[0] != "knees")
ARTIST = next(entry for entry in SERIES if entry[0] == "original")
REFIT = next(entry for entry in SERIES if entry[0] == "knees")
RULES = (
    ("none", "No flesh", "skin on the hull"),
    ("even", "One factor", "all round, all along"),
    ("three", "Three factors", "above, below, sides"),
    ("round", "48 factors", "one a direction"),
    ("place", "960 factors", "one a slab and direction"),
)
NAMES = {key: name for key, name, _ in RULES}
PERCENT_TICKS = (0, 5, 10, 15, 20, 25, 30, 35)
BAND = "#b9b9b9"
DASH = 'stroke-dasharray="6 4"'
# The two counts of which skin is the trunk's own, as `direction_rule.FOSSIL` names them.
STUDY = "knees at 0.5"
STRICT = "knees at 0.98"
FIRST = "original at 0.5"


def sample_line(colour: str, dashed: bool = False, width: float = 2) -> str:
    """A short drawn line for a legend, to be placed by `row_of`."""
    dash = f" {DASH}" if dashed else ""
    return f'<line x1="{{x:.1f}}" y1="{{y:.1f}}" x2="{{x2:.1f}}" y2="{{y:.1f}}" stroke="{colour}" stroke-width="{width}"{dash}/>'


def sample_box(fill: str, stroke: str) -> str:
    """A small drawn box for a legend, to be placed by `row_of`."""
    return f'<rect x="{{x:.1f}}" y="{{top:.1f}}" width="22" height="12" fill="{fill}" stroke="{stroke}"/>'


def row_of(samples: Sequence[tuple[str, str]], y: float, x: float = 24.0) -> list[str]:
    """A legend row: each drawn sample and the words beside it."""
    out = []
    for sample, label in samples:
        out.append(sample.format(x=x, y=y, x2=x + 22, top=y - 6))
        out.append(f'<text x="{x + 30:.1f}" y="{y + 4:.1f}" fill="{INK}">{label}</text>')
        x += 30 + LETTER * len(label) + 26
    return out


def held_out(results: Results) -> str:
    """Each rule's error on each animal held out, on one axis from nothing."""
    held = results["held_out"]
    present = [entry for entry in LIVING if entry[0] in held]
    left, plot, top, row = 232, 470, 122, 52
    bottom = top + row * len(RULES)
    height = bottom + 58
    most = PERCENT_TICKS[-1] / 100

    def x(value: float) -> float:
        return left + plot * min(value, most) / most

    out = opening(
        height,
        "How well the hull of a trunk's bones predicts its skin, with each living animal held out in turn",
        "For five rules of growing detail and for an American alligator, a spectacled caiman and a chicken:"
        " the middle error of the reach of the skin that a rule learned from the other two animals predicts from"
        " the held-out animal's hull, and the error that nine in ten of its reaches are under. The mean of the three"
        " middle errors is written beside each rule. The numbers are in results.json beside this file.",
    )
    out.append(f'<text x="24" y="32" font-size="16" font-weight="600" fill="{INK}">A trunk\'s skin predicted from the hull of its bones</text>')
    out.append(
        f'<text x="24" y="54" fill="{QUIET}">Each animal is held out and predicted from the other two. Marker: its middle error of reach.'
        " Line: to the error nine in ten reaches are under.</text>"
    )
    x_at = 24.0
    for _, label, colour, shape in present:
        name = label.split(", ")[0] + " held out"
        out.append(marker(shape, x_at + 6, 80, colour))
        out.append(f'<text x="{x_at + 18:.1f}" y="84" fill="{INK}">{name}</text>')
        x_at += 18 + LETTER * len(name) + 26
    for tick in PERCENT_TICKS:
        strong = tick == 0
        out.append(
            f'<line x1="{x(tick / 100):.1f}" y1="{top}" x2="{x(tick / 100):.1f}" y2="{bottom}"'
            f' stroke="{AXIS if strong else GRID}" stroke-width="{1.5 if strong else 1}"/>'
        )
        out.append(f'<text x="{x(tick / 100):.1f}" y="{bottom + 18}" text-anchor="middle" fill="{QUIET}">{tick}%</text>')
    out.append(
        f'<text x="{left + plot / 2:.1f}" y="{bottom + 40}" text-anchor="middle" fill="{QUIET}">'
        "Error of the predicted reach of the skin, over every slab and direction</text>"
    )
    mean_at = left + plot + 76
    out.append(f'<text x="{mean_at}" y="{top - 10}" text-anchor="middle" fill="{QUIET}">mean of the three</text>')
    offsets = [(index - (len(present) - 1) / 2) * 12 for index in range(len(present))]
    for index, (rule, name, detail) in enumerate(RULES):
        y = top + row * index
        middle = y + row / 2
        chosen = rule == results["chosen_rule"]
        out.append(f'<line x1="24" y1="{y + 0.5:.1f}" x2="{WIDTH - 24}" y2="{y + 0.5:.1f}" stroke="{GRID}"/>')
        weight = ' font-weight="600"' if chosen else ""
        out.append(f'<text x="24" y="{middle - 3:.1f}"{weight} fill="{INK}">{name}</text>')
        out.append(f'<text x="24" y="{middle + 13:.1f}" fill="{QUIET}">{detail}</text>')
        for (key, _, colour, shape), offset in zip(present, offsets, strict=True):
            found = held[key][rule]
            line = middle + offset
            out.append(
                f'<line x1="{x(found["reach"]):.1f}" y1="{line:.1f}" x2="{x(found["reach_far"]):.1f}" y2="{line:.1f}"'
                f' stroke="{colour}" stroke-width="2" stroke-linecap="round"/>'
            )
            out.append(marker(shape, x(found["reach"]), line, colour))
        mean = results["mean_error_of_reach"][rule]
        out.append(f'<text x="{mean_at}" y="{middle + 4:.1f}" text-anchor="middle"{weight} fill="{INK}">{mean:.1%}</text>')
        if chosen:
            out.append(f'<text x="{mean_at + 34}" y="{middle + 4:.1f}" fill="{QUIET}">least</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def held_out_sections(results: Results) -> str:
    """Each held-out animal's hull, its skin, and its skin as the others predict it, in a slab of each third."""
    held = results["held_out_sections"]
    present = [entry for entry in LIVING if entry[0] in held]
    left, panel, gap, top, tall = 176, 210, 12, 144, 170
    every = [point for found in held.values() for third in found.values() for outline in third.values() for point in outline]
    across = max(abs(point[0]) for point in every)
    upward = max(abs(point[1]) for point in every)
    scale = min((panel - 16) / (2 * across), (tall - 16) / (2 * upward))
    height = top + (tall + gap) * len(present) + 16
    out = opening(
        height,
        "Three living trunks from behind: the hull of the bones, the skin as scanned, and the skin as the other two animals predict it",
        "For an American alligator, a spectacled caiman and a chicken, in one slab of each third of the trunk seen from"
        " behind: the outline of the hull of the bones, the outline of the skin as scanned, and the outline that the"
        f" rule of {NAMES[results['chosen_rule']].lower()} learned from the other two"
        " animals predicts from the hull alone. Every panel is drawn with its hull's half-height as the unit.",
    )
    out.append(f'<text x="24" y="32" font-size="16" font-weight="600" fill="{INK}">What the held-out error looks like</text>')
    out.append(
        f'<text x="24" y="54" fill="{QUIET}">One slab from each third of the trunk, seen from behind.'
        " Every panel is drawn with its hull's half-height as the unit.</text>"
    )
    x_at = 24.0
    for sample, label in ((sample_box(GRID, QUIET), "Hull of the bones"), (sample_line(INK, True, 1.5), "Skin predicted from the other two")):
        out.extend(row_of([(sample, label)], 80, x_at))
        x_at += 30 + LETTER * len(label) + 26
    x_at = 24.0
    for _, label, colour, shape in present:
        name = label.split(", ")[0] + ", skin as scanned"
        out.append(marker(shape, x_at + 6, 102, colour))
        out.append(f'<text x="{x_at + 18:.1f}" y="106" fill="{INK}">{name}</text>')
        x_at += 18 + LETTER * len(name) + 26
    for index, (_, label) in enumerate(THIRDS):
        centre = left + index * (panel + gap) + panel / 2
        out.append(f'<text x="{centre:.1f}" y="{top - 8}" text-anchor="middle" fill="{QUIET}">{label}</text>')
    for at, (key, label, colour, _) in enumerate(present):
        y = top + at * (tall + gap)
        out.append(f'<text x="24" y="{y + tall / 2 + 4:.1f}" fill="{INK}">{label.split(", ")[0]}</text>')
        for index, (third, _) in enumerate(THIRDS):
            x0 = left + index * (panel + gap)
            out.append(f'<rect x="{x0}" y="{y}" width="{panel}" height="{tall}" fill="none" stroke="{GRID}"/>')
            cx, cy = x0 + panel / 2, y + tall / 2

            def path(points: Sequence[Sequence[float]], cx: float = cx, cy: float = cy) -> str:
                return " ".join(f"{cx + scale * px:.1f},{cy - scale * py:.1f}" for px, py in points)

            found = held[key][third]
            out.append(f'<polygon points="{path(found["hull"])}" fill="{GRID}" stroke="{QUIET}" stroke-width="1"/>')
            out.append(f'<polygon points="{path(found["skin"])}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>')
            out.append(f'<polygon points="{path(found["predicted"])}" fill="none" stroke="{INK}" stroke-width="1.5" {DASH}/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def trunk_beside_rule(results: Results) -> str:
    """The Tyrannosaurus trunk beside the chosen rule, in metres: from the side, from above and from behind."""
    fossil = results["fossil"]
    study, strict, first = fossil[STUDY], fossil[STRICT], fossil[FIRST]
    along = study["along_m"]
    step = along[1] - along[0]
    long = along[-1] + step / 2
    left, scale = 150, 150.0
    plot = scale * long

    def spans(keys: Sequence[tuple[Mapping[str, Any], str, Sequence[str]]]) -> tuple[float, float]:
        values = [value for found, view, names in keys for name in names for value in found[view][name]]
        return min(values), max(values)

    low, high = spans([(study, "side", list(study["side"])), (first, "side", ("skin_top", "skin_bottom"))])
    low, high = 0.5 * int(low / 0.5 - 1), 0.5 * int(high / 0.5 + 1)
    half = max(max(found["top"][name]) for found in (study, first) for name in found["top"]) / 2
    half = 0.5 * int(half / 0.5 + 1)
    side_top = 172.0
    side_bottom = side_top + scale * (high - low)
    above_top = side_bottom + 96
    above_bottom = above_top + scale * 2 * half
    behind_top = above_bottom + 100
    panel, gap, tall = 210, 12, 236
    height = int(behind_top + tall + 30)
    short = study["hind_two_thirds"]
    rule = NAMES[results["chosen_rule"]].lower()
    out = opening(
        height,
        "The Tyrannosaurus trunk beside the skin that three living animals predict from the hull of its bones",
        "The trunk of the licensed Tyrannosaurus model from the side, from above and from behind in three slabs, in"
        " metres: the hull of its bones as the first refit placed it, the skin of the eighth refit and of the artist's"
        f" original, and the skin that the rule of {rule} learned from an American alligator, a spectacled caiman and a"
        " chicken predicts from the hull, with a band between the least and the most that any one of the three animals"
        f" predicts. In the hind two thirds of the trunk the refit's belly lies {100 * short['belly_short_m']:.0f} cm above the"
        f" predicted one and its back {100 * short['back_over_m']:.0f} cm above the predicted back. The numbers are in"
        " results.json beside this file and in the review's tables.",
    )
    out.append(
        f'<text x="24" y="32" font-size="16" font-weight="600" fill="{INK}">The Tyrannosaurus trunk beside what three living animals predict</text>'
    )
    out.append(
        f'<text x="24" y="54" fill="{QUIET}">In metres, hips to the left. The prediction is the hull of the bones grown by the rule of'
        f" {rule}.</text>"
    )
    out.extend(
        row_of(
            [
                (sample_box(GRID, QUIET), "Hull of the bones"),
                (sample_line(INK, True, 1.5), "Skin predicted"),
                (sample_box(BAND, "none"), "least to most of the three animals"),
            ],
            80,
        )
    )
    x_at = 24.0
    for _, words, colour, shape in (REFIT, ARTIST):
        out.append(marker(shape, x_at + 6, 102, colour))
        out.append(f'<text x="{x_at + 18:.1f}" y="106" fill="{INK}">{words}</text>')
        x_at += 18 + LETTER * len(words) + 26
    out.extend(row_of([(sample_line(REFIT[2], True), "the refit by the strictest count of which skin is the trunk's")], 102, x_at))

    def x(metres: float) -> float:
        return left + scale * metres

    def frame(top: float, bottom: float, lowest: float, highest: float, name: str, note: str, unit: str) -> None:
        out.append(f'<text x="24" y="{top - 22:.1f}" font-weight="600" fill="{INK}">{name}</text>')
        out.append(f'<text x="{24 + LETTER * len(name) + 22:.1f}" y="{top - 22:.1f}" fill="{QUIET}">{note}</text>')
        value = lowest
        while value <= highest + 1e-9:
            y = bottom - scale * (value - lowest)
            strong = abs(value) < 1e-9
            out.append(
                f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot:.1f}" y2="{y:.1f}" stroke="{AXIS if strong else GRID}"'
                f' stroke-width="{1.5 if strong else 1}"/>'
            )
            out.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" fill="{QUIET}">{value:g}</text>')
            value += 0.5
        out.append(f'<text x="24" y="{(top + bottom) / 2 + 4:.1f}" fill="{QUIET}">{unit}</text>')
        for metres in range(int(long) + 1):
            out.append(f'<text x="{x(metres):.1f}" y="{bottom + 18:.1f}" text-anchor="middle" fill="{QUIET}">{metres}</text>')
        out.append(f'<text x="{x(long) + 14:.1f}" y="{bottom + 18:.1f}" fill="{QUIET}">m from the hips\' end</text>')

    def line(values: Sequence[float], y_of: Any, colour: str, width: float = 2, dashed: bool = False) -> str:
        points = " ".join(f"{x(a):.1f},{y_of(v):.1f}" for a, v in zip(along, values, strict=True))
        dash = f" {DASH}" if dashed else ""
        return f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round"{dash}/>'

    def band(one: Sequence[float], other: Sequence[float], y_of: Any, fill: str, stroke: str = "none") -> str:
        there = [f"{x(a):.1f},{y_of(v):.1f}" for a, v in zip(along, one, strict=True)]
        back = [f"{x(a):.1f},{y_of(v):.1f}" for a, v in zip(reversed(along), reversed(other), strict=True)]
        return f'<polygon points="{" ".join(there + back)}" fill="{fill}" stroke="{stroke}"/>'

    def side_y(value: float) -> float:
        return side_bottom - scale * (value - low)

    frame(
        side_top,
        side_bottom,
        low,
        high,
        "From the side",
        f"Hind two thirds: the refit's belly is {100 * short['belly_short_m']:.0f} cm above the predicted one,"
        f" its back {100 * short['back_over_m']:.0f} cm above the predicted back.",
        "height, m",
    )
    side = study["side"]
    out.append(band(side["hull_top"], side["hull_bottom"], side_y, GRID, QUIET))
    out.append(band(side["least_top"], side["most_top"], side_y, BAND))
    out.append(band(side["least_bottom"], side["most_bottom"], side_y, BAND))
    for name in ("skin_top", "skin_bottom"):
        out.append(line(first["side"][name], side_y, ARTIST[2]))
    for name in ("predicted_top", "predicted_bottom"):
        out.append(line(side[name], side_y, INK, 1.5, True))
    for name in ("skin_top", "skin_bottom"):
        out.append(line(side[name], side_y, REFIT[2]))
    out.append(f'<text x="{x(long) + 14:.1f}" y="{side_y(side["skin_top"][-1]) + 4:.1f}" fill="{INK}">back</text>')
    out.append(f'<text x="{x(long) + 14:.1f}" y="{side_y(side["skin_bottom"][-1]) + 4:.1f}" fill="{INK}">belly</text>')

    def above_y(value: float) -> float:
        return above_bottom - scale * (value + half)

    def both(values: Sequence[float], colour: str, width: float = 2, dashed: bool = False) -> list[str]:
        return [line([sign * value / 2 for value in values], above_y, colour, width, dashed) for sign in (1, -1)]

    frame(
        above_top,
        above_bottom,
        -half,
        half,
        "From above",
        "Each width is drawn evenly about the middle. Where a thigh's skin begins decides the refit's width at the hips.",
        "across, m",
    )
    top = study["top"]
    out.append(band([value / 2 for value in top["hull"]], [-value / 2 for value in top["hull"]], above_y, GRID, QUIET))
    for sign in (1, -1):
        out.append(band([sign * value / 2 for value in top["least"]], [sign * value / 2 for value in top["most"]], above_y, BAND))
    out.extend(both(first["top"]["skin"], ARTIST[2]))
    out.extend(both(top["predicted"], INK, 1.5, True))
    out.extend(both(strict["top"]["skin"], REFIT[2], 2, True))
    out.extend(both(top["skin"], REFIT[2]))

    out.append(f'<text x="24" y="{behind_top - 22:.1f}" font-weight="600" fill="{INK}">From behind</text>')
    out.append(
        f'<text x="{24 + LETTER * 11 + 22:.1f}" y="{behind_top - 22:.1f}" fill="{QUIET}">'
        "One slab from each third of the trunk, at one scale. The eighth refit by both counts, and its prediction.</text>"
    )
    sections = study["sections"]
    every = [point for third in sections.values() for outline in third.values() for point in outline]
    reach = max(max(abs(point[0]) for point in every) / (panel - 16), max(abs(point[1]) for point in every) / (tall - 16))
    grain = 0.5 / reach
    for index, (third, label) in enumerate(THIRDS):
        x0 = 176 + index * (panel + gap)
        out.append(f'<rect x="{x0}" y="{behind_top:.1f}" width="{panel}" height="{tall}" fill="none" stroke="{GRID}"/>')
        out.append(f'<text x="{x0 + 8}" y="{behind_top + 16:.1f}" fill="{QUIET}">{label}</text>')
        cx, cy = x0 + panel / 2, behind_top + tall / 2

        def path(points: Sequence[Sequence[float]], cx: float = cx, cy: float = cy) -> str:
            return " ".join(f"{cx + grain * px:.1f},{cy - grain * py:.1f}" for px, py in points)

        found = sections[third]
        out.append(f'<polygon points="{path(found["hull"])}" fill="{GRID}" stroke="{QUIET}" stroke-width="1"/>')
        out.append(
            f'<polygon points="{path(strict["sections"][third]["skin"])}" fill="none" stroke="{REFIT[2]}" stroke-width="2"'
            f' stroke-linejoin="round" {DASH}/>'
        )
        out.append(f'<polygon points="{path(found["skin"])}" fill="none" stroke="{REFIT[2]}" stroke-width="2" stroke-linejoin="round"/>')
        out.append(f'<polygon points="{path(found["predicted"])}" fill="none" stroke="{INK}" stroke-width="1.5" {DASH}/>')
    bar = 176 - 30
    out.append(f'<line x1="{bar}" y1="{behind_top + tall:.1f}" x2="{bar}" y2="{behind_top + tall - grain:.1f}" stroke="{INK}" stroke-width="1.5"/>')
    out.append(f'<text x="{bar - 8}" y="{behind_top + tall - grain / 2 + 4:.1f}" text-anchor="end" fill="{QUIET}">1 m</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def figures(results: Results) -> dict[str, str]:
    """The study's pictures by the names they are saved under. The fossil's is drawn only where it was measured."""
    out = {"held-out.svg": held_out(results), "held-out-sections.svg": held_out_sections(results)}
    if all(key in results.get("fossil", {}) for key in (STUDY, STRICT, FIRST)):
        out["trunk-beside-rule.svg"] = trunk_beside_rule(results)
    return out
