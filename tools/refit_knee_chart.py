"""Say how the eighth refit's numbers are drawn, as a small SVG.

`IN_MOTION` is what `refit_motion_chart.figure` is told so that it draws
this study's three animals from the numbers `tools/rex_knees.py` saves as
`refit.json`: the artist's, the seventh refit's and the eighth's. A test
draws the saved numbers again and compares, so the picture cannot drift
from them. An animal keeps the colour it has in the seventh refit's
chart, and the eighth takes the one the sixth had there.

The rows are this study's own. The upper is what the study set out to
bring down: pairs of triangles between a limb and a part of the body
that lies apart from it at rest, a knee drawn up against the flank. The
middle is what the seventh refit brought down, and the lower is every
pair, so that nothing gained in one row is lost unseen in another.
"""

from typing import Any

import refit_weight_chart as before

COLOURS = before.COLOURS
IN_MOTION: dict[str, Any] = {
    "series": (
        ("original", "As the artist made it", "artist's", COLOURS[0]),
        ("shared", "Seventh refit: weights shared", "seventh", COLOURS[2]),
        ("knees", "Eighth refit: knees turned out", "eighth", COLOURS[1]),
    ),
    "title": "Where a limb passes through the body, before and after the knees are turned out",
    "heading": "A limb through the body, before and after the knees are turned out",
    "described": (
        "For each of the four clips, frame by frame: how many pairs of the skin's triangles pass through each"
        " other between a limb and a part of the body that lies apart from it at rest, how many between a limb"
        " and skin of the body that lies beside it at rest, and how many in all, for the artist's animal, the"
        " seventh refit and the eighth. The numbers are in refit.json beside this file and summed up in the"
        " review's tables."
    ),
    "rows": (
        ("apart_at_rest", "Pairs between a limb and a part of the body apart from it at rest", 1.0),
        ("side_by_side", "Pairs between a limb and skin of the body beside it at rest", 1.0),
        ("pairs", "Every pair of triangles that pass through each other", 1.0),
    ),
}
