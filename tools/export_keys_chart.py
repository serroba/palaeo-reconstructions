"""Draw what a file's keys cost against how far the file strays, as one small SVG.

`tools/export_keys.py` writes the tenth refit's animal with keys at four
rates and thins the keys of one of those files two ways, each at six
tolerances, and saves what it finds as `keys.json`. `figure` draws every
one of those files as a point: across, the bytes its keys take, and up,
the farthest its skin is from the study at any moment compared. Both
scales are logarithmic, since both run over more than a thousandfold.

A test draws the saved numbers again and compares, so the picture cannot
drift from them.
"""

import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import refit_motion_chart as motion

Numbers = Mapping[str, Any]

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "species" / "tyrannosaurus-rex" / "reviews" / "export-keys-v1"
SAVED = REVIEW / "keys.json"
SURFACE, INK, QUIET, GRID, AXIS = motion.SURFACE, motion.INK, motion.QUIET, motion.GRID, motion.AXIS
# The three kinds of file, in the order the house charts give their colours.
SERIES = (
    ("rates", "Written with so many keys a second", motion.SERIES[0][3]),
    ("farthest", "120 keys a second, thinned farthest first", motion.SERIES[1][3]),
    ("pass", "120 keys a second, thinned in one pass", motion.SERIES[2][3]),
)
WIDTH, LEFT, RIGHT = 860, 64, 40
TOP, PLOT, FOOT = 112, 340, 62
# The ends of each scale and the marks on it: kilobytes of keys across, millimetres up.
ACROSS, ACROSS_MARKS = (50.0, 5000.0), (100.0, 300.0, 1000.0, 3000.0)
UP, UP_MARKS = (0.03, 1000.0), (0.1, 1.0, 10.0, 100.0, 1000.0)
TITLE = "What a file's keys cost, and how far the file strays from the study"
DESCRIBED = (
    "Sixteen glTF files of one animal, each a point. Across: the bytes the file's keys take, on a logarithmic scale."
    " Up: the farthest any point of its skin is from the study's own animal at any moment compared, in millimetres,"
    " on a logarithmic scale. Four files were written with 30, 60, 120 and 240 keys a second. Twelve are the file"
    " of 120 keys a second with its keys thinned, six farthest first and six in one pass, each at tolerances from"
    " 0.003 mm to 1 mm. Every number is in keys.json beside this file."
)


def place(value: float, ends: tuple[float, float], low: float, high: float) -> float:
    """Where a value falls between two places on a logarithmic scale that runs from one end to the other."""
    if value <= 0 or ends[0] <= 0 or ends[1] <= ends[0]:
        raise ValueError("a logarithmic scale has no place for nothing or less")
    return low + (high - low) * (math.log10(value) - math.log10(ends[0])) / (math.log10(ends[1]) - math.log10(ends[0]))


def points(numbers: Numbers, key: str) -> list[tuple[str, float, float]]:
    """One kind of file: for each, what tells it from the others of its kind, the kilobytes its keys take and the farthest it strays in millimetres."""
    rows = numbers["rates"] if key == "rates" else numbers["thinned"][key]
    return [(name, row["bytes_by_use"]["animation"] / 1000, row["farthest_mm_at_any_moment"]) for name, row in rows.items()]


def figure(numbers: Numbers) -> str:
    """Every file as a point: the bytes of its keys across, the farthest it strays up."""
    right, bottom = WIDTH - RIGHT, TOP + PLOT
    height = bottom + FOOT
    font = "system-ui, -apple-system, 'Segoe UI', sans-serif"

    def x(kilobytes: float) -> float:
        return place(kilobytes, ACROSS, LEFT, right)

    def y(millimetres: float) -> float:
        return place(min(max(millimetres, UP[0]), UP[1]), UP, bottom, TOP)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" font-family="{font}" font-size="12">',
        f"<title>{TITLE}</title>",
        f"<desc>{DESCRIBED}</desc>",
        f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="16" y="26" font-size="15" font-weight="600" fill="{INK}">{TITLE}</text>',
        f'<text x="16" y="46" fill="{QUIET}">Each point is one file of the same animal. Lower is nearer the study, and left is fewer bytes. Both scales are logarithmic.</text>',
    ]
    at = 16.0
    for _, label, colour in SERIES:
        out.append(f'<line x1="{at:.1f}" y1="68" x2="{at + 18:.1f}" y2="68" stroke="{colour}" stroke-width="2" stroke-linecap="round"/>')
        out.append(f'<circle cx="{at + 9:.1f}" cy="68" r="4.5" fill="{colour}" stroke="{SURFACE}" stroke-width="2"/>')
        out.append(f'<text x="{at + 25:.1f}" y="72" fill="{INK}">{label}</text>')
        at += 25 + motion.LETTER * len(label) + 26
    for mark in UP_MARKS:
        out.append(f'<line x1="{LEFT}" y1="{y(mark):.1f}" x2="{right}" y2="{y(mark):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{LEFT - 8}" y="{y(mark) + 4:.1f}" text-anchor="end" font-size="11" fill="{QUIET}">{mark:g}</text>')
    for mark in ACROSS_MARKS:
        out.append(f'<line x1="{x(mark):.1f}" y1="{bottom}" x2="{x(mark):.1f}" y2="{bottom + 5}" stroke="{AXIS}"/>')
        words = f"{mark:g} kB" if mark < 1000 else f"{mark / 1000:g} MB"
        out.append(f'<text x="{x(mark):.1f}" y="{bottom + 19}" text-anchor="middle" font-size="11" fill="{QUIET}">{words}</text>')
    out.append(f'<line x1="{LEFT}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{AXIS}"/>')
    out.append(f'<text x="16" y="{TOP - 14}" font-weight="600" fill="{INK}">Farthest the skin is from the study at any moment compared, mm</text>')
    out.append(f'<text x="{right}" y="{bottom + 42}" text-anchor="end" font-weight="600" fill="{INK}">Bytes the file\'s keys take</text>')
    kept = (str(numbers["kept"]["way"]), f"{numbers['kept']['tolerance_mm_at_one_metre']:g}")
    for key, _, colour in SERIES:
        rows = points(numbers, key)
        line = " ".join(f"{x(across):.1f},{y(up):.1f}" for _, across, up in rows)
        out.append(f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for name, across, up in rows:
            said = f"{name} keys a second" if key == "rates" else f"thinned to {name} mm"
            out.append(
                f'<circle cx="{x(across):.1f}" cy="{y(up):.1f}" r="4.5" fill="{colour}" stroke="{SURFACE}" stroke-width="2">'
                f"<title>{said}: {across:,.0f} kB of keys, {up:.3g} mm from the study at most</title></circle>"
            )
            if (key, name) == kept:
                # The kept file is ringed and named on the side its line does not leave by.
                out.append(f'<circle cx="{x(across):.1f}" cy="{y(up):.1f}" r="9" fill="none" stroke="{INK}" stroke-width="1.5"/>')
                out.append(f'<text x="{x(across) - 15:.1f}" y="{y(up) + 4:.1f}" text-anchor="end" fill="{INK}">kept: {name} mm</text>')
        if key == "rates":
            # A file written at a rate is named by its rate, above and to the right of its point, where its line does not go.
            out.extend(f'<text x="{x(across) + 7:.1f}" y="{y(up) - 9:.1f}" fill="{INK}">{name} a second</text>' for name, across, up in rows)
        else:
            # A thinned line is named at its two ends by the tolerance there.
            (first, first_across, first_up), (last, last_across, last_up) = rows[0], rows[-1]
            out.append(f'<text x="{x(first_across) + 10:.1f}" y="{y(first_up) + 4:.1f}" fill="{INK}">{first} mm</text>')
            out.append(f'<text x="{x(last_across) - 10:.1f}" y="{y(last_up) + 4:.1f}" text-anchor="end" fill="{INK}">{last} mm</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(arguments: Sequence[str]) -> None:
    saved = Path(arguments[0]) if arguments else SAVED
    drawn = Path(arguments[1]) if len(arguments) > 1 else saved.with_suffix(".svg")
    drawn.write_text(figure(json.loads(saved.read_text(encoding="utf-8"))), encoding="utf-8")
    print(f"chart: {drawn}")


if __name__ == "__main__":
    main(sys.argv[1:])
