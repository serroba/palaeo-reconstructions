"""Say how the seventh refit's numbers are drawn, as a small SVG.

`IN_MOTION` is what `refit_motion_chart.figure` is told so that it draws
this study's three animals from the numbers `tools/rex_weights.py` saves
as `refit.json`: the artist's, the sixth refit's and the seventh's. A test
draws the saved numbers again and compares, so the picture cannot drift
from them. An animal keeps the colour it has in the sixth refit's chart,
and the seventh takes the one the fifth had there.

The rows are this study's own. The upper is what the study set out to
bring down: pairs of triangles between a limb and skin of the body that
lies beside it at rest. The middle is what it leaves alone on purpose:
pairs between a limb and a part of the body that lies apart from it at
rest. The lower is every pair, so that nothing gained in one row is lost
unseen in another.
"""

from typing import Any

COLOURS = ("#257de0", "#f47230", "#00b894")
IN_MOTION: dict[str, Any] = {
    "series": (
        ("original", "As the artist made it", "artist's", COLOURS[0]),
        ("folds", "Sixth refit: folds parted", "sixth", COLOURS[1]),
        ("shared", "Seventh refit: weights shared", "seventh", COLOURS[2]),
    ),
    "title": "Where a limb passes through the body, before and after the skin's weights are shared",
    "heading": "A limb through the body, before and after the skin's weights are shared",
    "described": (
        "For each of the four clips, frame by frame: how many pairs of the skin's triangles pass through each"
        " other between a limb and skin of the body that lies beside it at rest, how many between a limb and a"
        " part of the body that lies apart from it at rest, and how many in all, for the artist's animal, the"
        " sixth refit and the seventh. The numbers are in refit.json beside this file and summed up in the"
        " review's tables."
    ),
    "rows": (
        ("side_by_side", "Pairs between a limb and skin of the body beside it at rest", 1.0),
        ("apart_at_rest", "Pairs between a limb and a part of the body apart from it at rest", 1.0),
        ("pairs", "Every pair of triangles that pass through each other", 1.0),
    ),
}
