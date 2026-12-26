"""Say how the tenth refit's numbers are drawn, as a small SVG.

`IN_MOTION` is what `refit_motion_chart.figure` is told so that it draws
three of this study's animals from the numbers `tools/rex_knees_again.py`
saves as `refit.json`: the artist's, the ninth refit's and the tenth's. A
test draws the saved numbers again and compares, so the picture cannot
drift from them. An animal keeps the colour it has in the ninth refit's
chart, and the tenth takes the one the eighth had there.

The fourth animal the numbers hold, the ninth refit's skin with no knee
turned, is what the search starts from. It is in the review's tables and
not in the picture: three lines can be told apart at a glance and four of
these could not.
"""

from typing import Any

import refit_weight_chart as before

COLOURS = before.COLOURS
IN_MOTION: dict[str, Any] = {
    "series": (
        ("original", "As the artist made it", "artist's", COLOURS[0]),
        ("belly", "Ninth refit: the eighth's knees", "ninth", COLOURS[2]),
        ("again", "Tenth refit: knees turned again", "tenth", COLOURS[1]),
    ),
    "title": "Where a limb passes through the body, before and after the knees are turned again for the deeper belly",
    "heading": "A limb through the body, before and after the knees are turned again",
    "described": (
        "For each of the four clips, frame by frame: how many pairs of the skin's triangles pass through each"
        " other between a limb and a part of the body that lies apart from it at rest, how many between a limb"
        " and skin of the body that lies beside it at rest, and how many in all, for the artist's animal, the"
        " ninth refit and the tenth. The numbers are in refit.json beside this file and summed up in the"
        " review's tables."
    ),
    "rows": (
        ("apart_at_rest", "Pairs between a limb and a part of the body apart from it at rest", 1.0),
        ("side_by_side", "Pairs between a limb and skin of the body beside it at rest", 1.0),
        ("pairs", "Every pair of triangles that pass through each other", 1.0),
    ),
}
