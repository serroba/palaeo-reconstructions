"""Draw the sixth refit's pictures that are made of numbers, as small SVGs.

`IN_MOTION` is what `refit_motion_chart.figure` is told so that it draws
this study's three animals from the numbers `tools/rex_folds.py` saves as
`refit.json`: the artist's, the fifth refit's and the sixth's. A test
draws the saved numbers again and compares, so the picture cannot drift
from them. An animal keeps the colour it has in the motion check's chart,
and the sixth refit takes the one the second had there.

`sections` draws a cut straight across the body in several skins side by
side at one scale: each skin as the lines where the cut meets it, coloured
by the part of the body that holds each piece. Where a line of one colour
runs inside the outline of another, the skin passes through itself.
"""

from collections.abc import Sequence

Line = tuple[float, float, float, float, str]

SURFACE, INK, QUIET, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"
# Chart colours: the first three categorical slots of a palette checked to
# stay apart for colour-blind readers in any pairing. Text is never in one.
COLOURS = ("#257de0", "#f47230", "#00b894")
OTHER = "#b0b0b0"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
IN_MOTION = {
    "series": (
        ("original", "As the artist made it", "artist's", COLOURS[0]),
        ("seat", "Fifth refit: thighs seated", "fifth", COLOURS[2]),
        ("folds", "Sixth refit: folds parted", "sixth", COLOURS[1]),
    ),
    "title": "Where the skin passes through itself, before and after its folds are parted",
    "heading": "The skin passing through itself, before and after its folds are parted",
    "described": (
        "For each of the four clips, frame by frame: how many pairs of the skin's triangles pass through"
        " each other, and how many litres of space the skin holds twice, for the artist's animal, the fifth"
        " refit and the sixth. The numbers are in refit.json beside this file and summed up in the review's tables."
    ),
}
WIDTH, EDGE, GAP, TOP, FOOT = 860, 16, 14, 104, 40
LETTER = 5.7  # mean width of a 12 px letter, for laying out the legend
# Metres of the bar that gives the scale.
BAR = 0.2


def sections(heading: str, note: str, panels: Sequence[tuple[str, Sequence[Line]]], window: tuple[float, float, float, float], parts: Sequence[tuple[str, str]]) -> str:
    """Several skins cut by one plane, side by side at one scale.

    A panel is its name and its lines: the two ends of each, across and up
    in metres, and the key of the part it is of. `window` is what is shown
    of every panel: left, right, low and high. `parts` is the parts that
    have a colour, in order, as a key and a name. A line of any other part
    is drawn grey and named as other skin.
    """
    if not panels or len(parts) > len(COLOURS):
        raise ValueError(f"a picture of cuts has at least one panel and at most {len(COLOURS)} named parts")
    left, right, low, high = window
    if right <= left or high <= low:
        raise ValueError("a window must have some width and some height")
    wide = (WIDTH - 2 * EDGE - GAP * (len(panels) - 1)) / len(panels)
    scale = wide / (right - left)
    tall = (high - low) * scale
    height = round(TOP + tall + FOOT)
    colour = {key: COLOURS[at] for at, (key, _) in enumerate(parts)}
    described = f"{heading}. {note} " + " ".join(f"Panel {at}: {name}." for at, (name, _) in enumerate(panels, start=1))
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" font-family="{FONT}" font-size="12">',
        f"<title>{heading}</title>",
        f"<desc>{described}</desc>",
        f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="{EDGE}" y="26" font-size="15" font-weight="600" fill="{INK}">{heading}</text>',
        f'<text x="{EDGE}" y="46" fill="{QUIET}">{note}</text>',
    ]
    at = float(EDGE)
    named = [*((name, colour[key]) for key, name in parts)]
    if any(key not in colour for _, lines in panels for *_, key in lines):
        named.append(("Other skin", OTHER))
    for name, ink in named:
        out.append(f'<line x1="{at:.1f}" y1="64" x2="{at + 18:.1f}" y2="64" stroke="{ink}" stroke-width="2" stroke-linecap="round"/>')
        out.append(f'<text x="{at + 25:.1f}" y="68" fill="{INK}">{name}</text>')
        at += 25 + LETTER * len(name) + 26
    for number, (name, lines) in enumerate(panels):
        x0 = EDGE + number * (wide + GAP)
        out.append(f'<text x="{x0:.1f}" y="{TOP - 8}" font-weight="600" fill="{INK}">{name}</text>')
        out.append(f'<clipPath id="panel-{number}"><rect x="{x0:.1f}" y="{TOP}" width="{wide:.1f}" height="{tall:.1f}"/></clipPath>')
        out.append(f'<rect x="{x0:.1f}" y="{TOP}" width="{wide:.1f}" height="{tall:.1f}" fill="none" stroke="{GRID}"/>')
        # Other skin first, then the named parts in order, so a named line is never under a grey one.
        for key, ink in (("", OTHER), *((key, colour[key]) for key, _ in parts)):
            mine = [line for line in lines if (line[4] if line[4] in colour else "") == key]
            if not mine:
                continue
            path = "".join(
                f"M{x0 + (x1 - left) * scale:.1f},{TOP + (high - y1) * scale:.1f}L{x0 + (x2 - left) * scale:.1f},{TOP + (high - y2) * scale:.1f}" for x1, y1, x2, y2, _ in mine
            )
            out.append(f'<path d="{path}" fill="none" stroke="{ink}" stroke-width="2" stroke-linecap="round" clip-path="url(#panel-{number})"/>')
    foot = TOP + tall + 18
    out.append(f'<line x1="{EDGE}" y1="{foot:.1f}" x2="{EDGE + BAR * scale:.1f}" y2="{foot:.1f}" stroke="{INK}" stroke-width="2"/>')
    out.append(f'<text x="{EDGE + BAR * scale + 8:.1f}" y="{foot + 4:.1f}" fill="{QUIET}">{round(BAR * 100)} cm · every panel at this scale</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
