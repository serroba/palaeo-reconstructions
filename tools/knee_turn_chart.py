"""Say how the knee-turn study's numbers are drawn, as a small SVG.

`DRAWN` is what `refit_motion_chart.figure` is told so that it draws
three of the animals `tools/knee_turn.py` measures, from the numbers it
saves as `turn.json`: the artist's, a refit's with no knee turned and the
twelfth refit's. `shaped` gives the figure those numbers as it takes
them: the right leg's, which is the leg every search turned. A test
draws the saved numbers again and compares, so the picture cannot drift
from them.

The first row is how far the right thigh stands out sideways from the
body. The second is how far that thigh is rotated outward about its own
length. The numbers have it from the rig's stance at rest, where it is
less than nothing when the thigh is rotated inward, and the figure draws
nothing below its floor. So the row is drawn from the most inward the
thigh stands in any frame with no knee turned: the artist's own frames
for the artist's animal, and the refit's with no knee turned for both
refits. The third row is how far the line a hinge at the right ankle
would turn about lies from its mean place on the shank, which is nothing
for an ankle keyed as a hinge.

The artist's animal keeps the colour it has in every refit's chart, the
animal with no knee turned takes the one the animal before has there,
and the twelfth refit keeps its own.

`HELD` is the same figure for `tools/knee_turn_held.py`, which measures
the thirteenth refit's animal beside those three. The three keep their
colours and the thirteenth takes a fourth, the red the by-direction
charts draw a caiman in. The four were checked together, every pair, for
readers with and without colour vision deficiency.
"""

from typing import Any

import refit_knees_flank_chart as twelfth

COLOURS = twelfth.COLOURS
# The leg drawn: the one every search turned.
SIDE = "R"
ROTATION = "thigh_rotation_deg"
# The animal with no knee turned that each animal drawn is set beside: itself, but for an animal whose knee is turned.
FROM = {"original": "original", "shared": "shared", "third": "shared"}
DRAWN: dict[str, Any] = {
    "series": (
        ("original", "As the artist made it", "artist's", COLOURS[0]),
        ("shared", "A refit with no knee turned", "no turn", COLOURS[2]),
        ("third", "Twelfth refit: knees turned a third time", "twelfth", COLOURS[1]),
    ),
    "title": "How far the right thigh stands out and is rotated, and how far the right ankle is from a hinge, before and after the knees are turned",
    "heading": "The right leg's hip and ankle, before and after the knees are turned",
    "described": (
        "For each of the four clips, frame by frame, for the artist's animal, a refit with no knee turned and the twelfth refit:"
        " how far the right thigh stands out sideways from the body, how far that thigh is rotated outward about its own length"
        " from the most inward it stands with no knee turned, and how far the line a hinge at the right ankle would turn about"
        " lies from its mean place on the shank, each in degrees. The numbers are in turn.json beside this file and summed up"
        " in the review's tables."
    ),
    "rows": (
        ("abduction_deg", "How far the right thigh stands out sideways from the body, in degrees", 1.0),
        (ROTATION, "How far the right thigh is rotated outward about its own length, from the most inward it stands with no knee turned, in degrees", 1.0),
        ("ankle_hinge_off_deg", "How far the right ankle's hinge line lies from its mean place on the shank, in degrees", 1.0),
    ),
}


# The second study's figure: the same three animals and rows, and the thirteenth refit's animal beside them.
FOURTH = "#ec4647"
HELD_FROM = {**FROM, "held": "shared"}
HELD: dict[str, Any] = {
    # The same three animals under shorter names, so that four fit on one line of a phone-width figure.
    "series": (
        ("original", "As the artist made it", "artist's", COLOURS[0]),
        ("shared", "No knee turned", "no turn", COLOURS[2]),
        ("third", "Twelfth refit: knees free", "twelfth", COLOURS[1]),
        ("held", "Thirteenth refit: thighs held", "thirteenth", FOURTH),
    ),
    "title": "How far the right thigh stands out and is rotated, and how far the right ankle is from a hinge, with the knees turned freely and with the thighs held",
    "heading": "The right leg's hip and ankle, with the knees turned freely and with the thighs held",
    "described": (
        "For each of the four clips, frame by frame, for the artist's animal, a refit with no knee turned, the twelfth refit and the"
        " thirteenth: how far the right thigh stands out sideways from the body, how far that thigh is rotated outward about its own"
        " length from the most inward it stands with no knee turned, and how far the line a hinge at the right ankle would turn about"
        " lies from its mean place on the shank, each in degrees. The numbers are in turn.json beside this file and summed up in the"
        " review's tables."
    ),
    "rows": DRAWN["rows"],
}


def shaped(numbers: dict[str, Any], figure: dict[str, Any] | None = None, beside: dict[str, str] | None = None) -> dict[str, Any]:
    """The saved numbers as a figure takes them: for each animal drawn, the right leg's series, none of them less than nothing.

    `figure` is `DRAWN` unless given, and `beside` says, for each animal
    drawn, which animal with no knee turned its rotation is drawn from:
    `FROM` unless given.
    """
    frames = numbers["by_frame"]
    figure, beside = figure or DRAWN, beside or FROM
    drawn = [key for key, *_ in figure["series"]]
    whats = [what for what, *_ in figure["rows"]]
    # The most inward the thigh stands with no knee turned, which the second row is drawn from.
    inward = {key: min(value for one in frames.values() for value in one[beside[key]][ROTATION][SIDE]) for key in drawn}
    out: dict[str, Any] = {"by_frame": {}}
    for clip, one in frames.items():
        out["by_frame"][clip] = {"frames": one["frames"]}
        for key in drawn:
            series = {what: [value - (inward[key] if what == ROTATION else 0.0) for value in one[key][what][SIDE]] for what in whats}
            if any(value < 0 for values in series.values() for value in values):
                raise ValueError(f"a number drawn for '{key}' in {clip} is less than nothing, and the figure has no room below its floor")
            out["by_frame"][clip][key] = series
    return out
