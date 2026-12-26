"""Draw what the motion check measured, frame by frame, as one small SVG.

    python tools/refit_motion_chart.py

It reads the dictionary `tools/rex_motion.py` saves as `motion.json`, so
the picture cannot drift from the numbers: a test draws the saved numbers
again and compares. Every number behind a line is in that file, and the
review's tables give each clip's least, most and mean.

Two rows of four small charts, one for each clip. The upper row is how
many pairs of the skin's triangles pass through each other in each frame.
The lower is how much space the skin holds twice, in litres. A row shares
one scale, so a clip can be read against another. Three animals are drawn:
the artist's, the second refit's and the fifth's. The fourth's lines lie
almost on the fifth's and are left to the tables.
"""

import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

Numbers = Mapping[str, Any]

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "species" / "tyrannosaurus-rex" / "reviews" / "refit-motion-v1"
SAVED, DRAWN = REVIEW / "motion.json", REVIEW / "motion.svg"

# Chart colours: the first three categorical slots of a palette checked to
# stay apart for colour-blind readers in any pairing. Each line is named at
# its end as well, and text is never in a series colour.
SURFACE, INK, QUIET, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Animal, its name in the legend, its name at the end of a line, its colour.
SERIES = (
    ("original", "As the artist made it", "artist's", "#257de0"),
    ("body", "Second refit: lengths and widths", "second", "#f47230"),
    ("seat", "Fifth refit: thighs seated", "fifth", "#00b894"),
)
# What is drawn in each row: the series' name in the numbers, its heading, and what one of it is multiplied by.
ROWS = (
    ("pairs", "Pairs of triangles that pass through each other", 1.0),
    ("twice_m3", "Space held twice, litres", 1000.0),
)
CLIPS = {"01_Idle": "Idle", "02_Walk": "Walk", "03_Run": "Run", "04_Attack": "Attack"}
TITLE = "Where the refitted skin passes through itself, frame by frame"
HEADING = "The skin passing through itself, in every frame of every clip"
DESCRIBED = (
    "For each of the four clips, frame by frame: how many pairs of the skin's triangles pass through"
    " each other, and how many litres of space the skin holds twice, for the artist's animal, the second"
    " refit and the fifth. The numbers are in motion.json beside this file and summed up in the review's tables."
)
WIDTH, LEFT, RIGHT, GAP = 860, 52, 76, 22
TOP, PLOT, BETWEEN, FOOT = 116, 150, 78, 44
LETTER = 5.7  # mean width of a 12 px letter, for laying out the legend
APART = 14  # the least height between two names at the ends of lines


def marks(most: float) -> list[float]:
    """Round numbers from nothing to the first that is not less than the most, at most six of them."""
    if most <= 0:
        return [0.0, 1.0]
    power = 10.0 ** math.floor(math.log10(most))
    step = next(power * by for by in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0) if most / (power * by) <= 5)
    return [round(step * count, 9) for count in range(math.ceil(most / step - 1e-9) + 1)]


def spread(wanted: Sequence[float], apart: float, low: float, high: float) -> list[float]:
    """Heights as near the wanted ones as may be with none nearer another than `apart`, kept between two bounds."""
    order = sorted(range(len(wanted)), key=lambda at: wanted[at])
    placed = [0.0] * len(wanted)
    floor = low
    for at in order:
        placed[at] = max(wanted[at], floor)
        floor = placed[at] + apart
    ceiling = high
    for at in reversed(order):
        placed[at] = min(placed[at], ceiling)
        ceiling = placed[at] - apart
    return placed


def figure(
    numbers: Numbers,
    series: Sequence[tuple[str, str, str, str]] = SERIES,
    title: str = TITLE,
    heading: str = HEADING,
    described: str = DESCRIBED,
    rows: Sequence[tuple[str, str, float]] = ROWS,
) -> str:
    """Crossing pairs and space held twice in every frame of every clip, for three animals.

    Another study with the same numbers by frame says which of its animals
    are drawn, in `series`, what the picture is called, and in `rows`
    which of its numbers are drawn, one row of small charts for each.
    """
    frames = numbers["by_frame"]
    clips = [name for name in CLIPS if name in frames]
    panel = (WIDTH - LEFT - RIGHT - GAP * (len(clips) - 1)) / len(clips)
    tops = [TOP + row * (PLOT + BETWEEN) for row in range(len(rows))]
    height = tops[-1] + PLOT + FOOT
    font = "system-ui, -apple-system, 'Segoe UI', sans-serif"
    opening = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}"'
        f' role="img" font-family="{font}" font-size="12">'
    )
    out = [
        opening,
        f"<title>{title}</title>",
        f"<desc>{described}</desc>",
        f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="16" y="26" font-size="15" font-weight="600" fill="{INK}">{heading}</text>',
        f'<text x="16" y="46" fill="{QUIET}">Each small chart is one clip from its first frame to its last. A row shares one scale.</text>',
    ]
    at = 16.0
    for _, label, _, colour in series:
        out.append(f'<line x1="{at:.1f}" y1="64" x2="{at + 18:.1f}" y2="64" stroke="{colour}" stroke-width="2" stroke-linecap="round"/>')
        out.append(f'<text x="{at + 25:.1f}" y="68" fill="{INK}">{label}</text>')
        at += 25 + LETTER * len(label) + 26
    for row, (what, measure, times) in enumerate(rows):
        top, bottom = tops[row], tops[row] + PLOT
        most = max(times * value for name in clips for key, *_ in series for value in frames[name][key][what])
        ticks = marks(most)

        def y(value: float, bottom: float = bottom, full: float = ticks[-1]) -> float:
            return bottom - PLOT * value / full

        out.append(f'<text x="16" y="{top - 26}" font-weight="600" fill="{INK}">{measure}</text>')
        out.extend(f'<text x="{LEFT - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" font-size="11" fill="{QUIET}">{tick:g}</text>' for tick in ticks)
        for column, name in enumerate(clips):
            left = LEFT + column * (panel + GAP)
            steps = frames[name]["frames"]
            first, last = steps[0], steps[-1]

            def x(frame: float, left: float = left, first: float = first, last: float = last) -> float:
                return left + panel * (frame - first) / max(last - first, 1)

            out.append(
                f'<text x="{left:.1f}" y="{top - 8}" fill="{QUIET}"><tspan font-weight="600" fill="{INK}">{CLIPS[name]}</tspan>'
                f"  ·  {len(steps)} frames</text>"
            )
            out.extend(f'<line x1="{left:.1f}" y1="{y(tick):.1f}" x2="{left + panel:.1f}" y2="{y(tick):.1f}" stroke="{GRID}"/>' for tick in ticks[1:])
            out.append(f'<line x1="{left:.1f}" y1="{bottom}" x2="{left + panel:.1f}" y2="{bottom}" stroke="{AXIS}"/>')
            out.append(f'<text x="{left:.1f}" y="{bottom + 16}" font-size="11" fill="{QUIET}">frame {first}</text>')
            out.append(f'<text x="{left + panel:.1f}" y="{bottom + 16}" text-anchor="end" font-size="11" fill="{QUIET}">{last}</text>')
            for key, _, _, colour in series:
                line = " ".join(f"{x(frame):.1f},{y(times * value):.1f}" for frame, value in zip(steps, frames[name][key][what], strict=True))
                out.append(f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
            if column == len(clips) - 1:
                # Each line is named where it ends, the names kept apart and tied back to their lines.
                ends = [y(times * frames[name][key][what][-1]) for key, *_ in series]
                edge = left + panel
                for (_, _, short, colour), end, placed in zip(series, ends, spread(ends, APART, top + 4, bottom - 2), strict=True):
                    out.append(f'<line x1="{edge + 3:.1f}" y1="{end:.1f}" x2="{edge + 11:.1f}" y2="{placed:.1f}" stroke="{colour}" stroke-width="1"/>')
                    out.append(f'<text x="{edge + 15:.1f}" y="{placed + 4:.1f}" fill="{INK}">{short}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(arguments: Sequence[str]) -> None:
    saved = Path(arguments[0]) if arguments else SAVED
    drawn = Path(arguments[1]) if len(arguments) > 1 else saved.with_suffix(".svg")
    drawn.write_text(figure(json.loads(saved.read_text(encoding="utf-8"))), encoding="utf-8")
    print(f"chart: {drawn}")


if __name__ == "__main__":
    main(sys.argv[1:])
