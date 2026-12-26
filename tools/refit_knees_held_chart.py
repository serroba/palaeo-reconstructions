"""Say how the thirteenth refit's numbers are drawn, as two small SVGs.

`IN_MOTION` is what `refit_motion_chart.figure` is told so that it draws
three of this study's animals from the numbers `tools/rex_knees_held.py`
saves as `refit.json`: the artist's, the twelfth refit's and the
thirteenth's. `HELD` is what it is told for a second picture, of the leg
every search turned: how far its thigh stands out sideways from the
body, and how often it meets a part of the body that lies apart from it
at rest. `shaped` gives the figure the saved numbers as it takes them
for that picture. A test draws the saved numbers again and compares, so
neither picture can drift from them.

The artist's animal and the twelfth refit's keep the colours they have
in the twelfth refit's chart, and the thirteenth takes the one the
eleventh had there.

The fourth animal the numbers hold, the copy with no knee turned, is
what the search starts from. It is in the review's tables and not in the
pictures: three lines can be told apart at a glance and four of these
could not.
"""

from typing import Any

import refit_knees_flank_chart as before

COLOURS = before.COLOURS
# The leg the second picture draws: the one every search turned.
SIDE = "R"
OUT, MEETS = "thigh_out_deg", "leg_apart_at_rest"
SERIES = (
    ("original", "As the artist made it", "artist's", COLOURS[0]),
    ("third", "Twelfth refit: knees turned a third time", "twelfth", COLOURS[1]),
    ("held", "Thirteenth refit: the same search, thighs held", "thirteenth", COLOURS[2]),
)
IN_MOTION: dict[str, Any] = {
    "series": SERIES,
    "title": "Where a limb passes through the body, with the knees turned freely and with the thighs held to the artist's reach",
    "heading": "A limb through the body, with the thighs free and with the thighs held",
    "described": (
        "For each of the four clips, frame by frame: how many pairs of the skin's triangles pass through each"
        " other between a limb and a part of the body that lies apart from it at rest, how many between a limb"
        " and skin of the body that lies beside it at rest, and how many in all, for the artist's animal, the"
        " twelfth refit and the thirteenth. The numbers are in refit.json beside this file and summed up in the"
        " review's tables."
    ),
    "rows": before.IN_MOTION["rows"],
}
HELD: dict[str, Any] = {
    "series": SERIES,
    "title": "How far the right thigh stands out from the body and how often the right leg meets it, with the thighs free and with the thighs held",
    "heading": "The right thigh's reach and what it costs, with the thighs free and with the thighs held",
    "described": (
        "For each of the four clips, frame by frame, for the artist's animal, the twelfth refit and the thirteenth:"
        " how far the right thigh stands out sideways from the body, in degrees, and how many pairs of the skin's"
        " triangles pass through each other between the right leg and a part of the body that lies apart from it"
        " at rest. The numbers are in refit.json beside this file and summed up in the review's tables."
    ),
    "rows": (
        (OUT, "How far the right thigh stands out sideways from the body, in degrees", 1.0),
        (MEETS, "Pairs between the right leg and a part of the body apart from it at rest", 1.0),
    ),
}


def shaped(numbers: dict[str, Any]) -> dict[str, Any]:
    """The saved numbers as the figure takes them for the second picture: for each animal drawn, the right leg's series, none less than nothing."""
    out: dict[str, Any] = {"by_frame": {}}
    for clip, one in numbers["by_frame"].items():
        out["by_frame"][clip] = {"frames": one["frames"]}
        for key, *_ in HELD["series"]:
            series = {what: list(one[key][what][SIDE]) for what, *_ in HELD["rows"]}
            if any(value < 0 for values in series.values() for value in values):
                raise ValueError(f"a number drawn for '{key}' in {clip} is less than nothing, and the figure has no room below its floor")
            out["by_frame"][clip][key] = series
    return out
