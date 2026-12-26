"""Say how the recount's numbers are drawn, as a small SVG.

`DRAWN` is what `refit_motion_chart.figure` is told so that it draws
three of the animals `tools/crossing_recount.py` counts again, from the
numbers it saves as `recount.json`: the artist's, the eleventh refit's
and the twelfth's. They are the three the twelfth refit's own chart
draws, in the colours they have there. A test draws the saved numbers
again and compares, so the picture cannot drift from them.

The first row is the count the refits made, by Blender's search. The
second is the same meetings counted by the length each pair shares, with
every pair left out that a move of a tenth of a millimetre could undo.
The third is every pair counted that way.
"""

from typing import Any

import refit_knees_flank_chart as twelfth

COLOURS = twelfth.COLOURS
DRAWN: dict[str, Any] = {
    "series": twelfth.IN_MOTION["series"],
    "title": "A leg through the body in the twelfth refit, counted by Blender's search and by the length each pair shares",
    "heading": "A limb through the body, by Blender's search and by the length each pair shares",
    "described": (
        "For each of the four clips, frame by frame, for the artist's animal, the eleventh refit and the twelfth:"
        " how many pairs of the skin's triangles pass through each other between a limb and a part of the body"
        " that lies apart from it at rest, first as Blender's search counts them and then counted by the length"
        " each pair shares with pairs left out that a tenth of a millimetre could undo, and last every pair"
        " counted that second way. The numbers are in recount.json beside this file and summed up in the"
        " review's tables."
    ),
    "rows": (
        ("apart_at_rest", "Pairs between a limb and a part of the body apart from it at rest, by Blender's search", 1.0),
        ("apart_at_rest_with_a_floor", "The same pairs counted by the length each shares, with a floor of 0.1 mm", 1.0),
        ("pairs_with_a_floor", "Every pair of triangles that pass through each other, counted by the lengths with that floor", 1.0),
    ),
}
