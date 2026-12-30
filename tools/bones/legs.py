"""One way to describe a leg, for every animal: which joints fold it, which take it out of its plane, and the rule that poses it.

A leg is described by the part each coordinate plays and not by what its
file calls it. So one rule and one set of measures can be asked of the leg
of an animal of either line of archosaurs that is alive today, the one that
leads to crocodiles and the one that leads to birds and has Tyrannosaurus
on it, and a new animal brings its own bones, joints, ranges and names.

The rule is the one `tools/bones_stand.py` wrote to pose the published
Tyrannosaurus leg: of the poses that keep the foot where it is, take the one
nearest a pose leant toward. Nearness is the sum of the squares of each
coordinate's distance as a share of its range. What is leant toward is
where the two lines may part, and `leaning` tells the choices.

A rule that leans toward nought says nothing until nought is the same pose
in both animals, and files do not agree on it. The Tyrannosaurus file's is a
leg hanging straight down that folds straight ahead. The alligator file's is
a leg splayed out sideways. So every hip here is told the first way, and
`hangs` refuses a leg whose hip is not. Told that way the hip's three angles
are the leg's own: `extension` swings it back in the plane it folds in,
`abduction` tilts that plane outward from upright, and `rotation` turns that
plane, and the toes with it, outward from straight ahead.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from . import simm, stand
from .simm import Array

CROCODILES, BIRDS = "crocodile line", "bird line"


@dataclass(frozen=True)
class Leg:
    """What the coordinates of one leg do, by the names its file gives them."""

    animal: str
    line: str
    # The segment that is put somewhere, and the piece of ground the foot stands on.
    body: str
    ground: str
    # The joints that fold the leg in the plane it walks in, from the hip down; the hip's turns out of that plane; and every other coordinate of the leg.
    fold: tuple[str, ...]
    hip: tuple[str, ...]
    rest: tuple[str, ...]
    # The frame the hip is told in, whose axes are ahead, up and to the right; the thigh, the shank and the foot, or frames fixed in them, whose origins are the
    # centres of the hip, the knee and the ankle; and the coordinate that bends the knee.
    socket: str
    bones: tuple[str, str, str]
    knee: str
    # 1 for a right leg and -1 for a left one, whose turns are a right one's in a mirror.
    side: int = 1
    # A turn of the knee's coordinate, in degrees, that folds the leg. Some files count a fold up from nought and some down.
    bend: float = 40.0

    @property
    def joints(self) -> tuple[str, ...]:
        return (*self.fold, *self.hip, *self.rest)


TYRANNOSAURUS = Leg(
    "Tyrannosaurus rex",
    BIRDS,
    "pelvis",
    "ground",
    ("hip_extension", "knee_angle", "ankle_angle", "mtp_angle"),
    ("hip_abduction", "hip_rotation"),
    ("knee_varus", "toe_roll", "phalanx_angle"),
    "pelvis",
    ("femur", "tibiotarsus", "meta"),
    "knee_angle",
)
# The alligator's foot is one piece, so what lifts its heel is the foot on the ground and not a joint at the base of the toes.
ALLIGATOR = Leg(
    "Alligator mississippiensis",
    CROCODILES,
    "Body",
    "print",
    ("hip_extension", "Knee_Flexion", "Ankle_Dflexion", "foot_lift"),
    ("hip_abduction", "hip_rotation"),
    ("foot_swivel", "foot_roll"),
    "Hip socket",
    ("Thigh_proximal", "Crus", "Pes_digit"),
    "Knee_Flexion",
)


def tinamou(side: int) -> Leg:
    """The right leg, or for -1 the left one, of the elegant crested tinamou, a small ground bird.

    Its knee and its ankle turn three ways each, and what is not their bend
    is left to rest as the Tyrannosaurus's sideways turns are. The foot is
    the one long bone down to the base of the toes, so what lifts its heel is
    the foot on the ground, as it is for the alligator.
    """
    word = {1: "Right", -1: "Left"}[side]
    own = word[0]
    return Leg(
        "Eudromia elegans",
        BIRDS,
        "Body",
        "print",
        ("hip_extension", f"{own}_knee_extension", f"{own}_ankle_extension", "foot_lift"),
        ("hip_abduction", "hip_rotation"),
        (f"{own}_knee_abduction", f"{own}_knee_rotation", f"{own}_ankle_abduction", f"{own}_ankle_rotation", "foot_swivel", "foot_roll"),
        f"{word}_hip socket",
        (f"{word}_thigh", f"{word}_knee in", f"{word}_ankle in"),
        f"{own}_knee_extension",
        side,
        -40.0,
    )


def fits(leg: Leg, model: simm.Model) -> None:
    """Refuse a description that leaves out a coordinate between the body and the ground, or names one that is not there."""
    has = set(stand.turned_by(model, stand.chain(model, leg.body, leg.ground)))
    says = set(leg.joints)
    if has != says or len(says) != len(leg.joints):
        raise ValueError(f"the leg of {leg.animal} is not described as its file has it: {sorted(has ^ says)}")


def hanging(leg: Leg, model: simm.Model) -> Array:
    """The ways ahead, up and to the right of a thigh as it hangs, as the columns of a turn in its own frame.

    Up is along the bone, from the knee to the hip. To the right is the line
    the knee turns about, as near as it can be with the bone upright, taken
    the way round that has the knee fold the shank back and not ahead. So a
    knee told to fold the way it cannot would turn the whole leg to face
    behind it, and one whose file does not let it bend that way is refused.
    """
    (thigh, shank, foot), knee, bend = leg.bones, leg.knee, leg.bend
    if not model.coordinates[knee].low <= bend <= model.coordinates[knee].high:
        raise ValueError(f"{knee} of {leg.animal} is told to fold the leg at {bend} degrees, where its file does not let it go")
    at = {turn: simm.placed(wide(model), {knee: turn}, thigh) for turn in (0.0, bend)}
    up = -at[0.0][shank][:3, 3] / np.linalg.norm(at[0.0][shank][:3, 3])
    turned = at[bend][shank][:3, :3] @ at[0.0][shank][:3, :3].T
    line = np.array([turned[2, 1] - turned[1, 2], turned[0, 2] - turned[2, 0], turned[1, 0] - turned[0, 1]])
    right = line - (line @ up) * up
    right = right / np.linalg.norm(right)
    back = np.cross(up, right)
    folds = (at[bend][foot][:3, 3] - at[bend][shank][:3, 3]) - (at[0.0][foot][:3, 3] - at[0.0][shank][:3, 3])
    if folds @ back > 0:
        right, back = -right, -back
    return np.stack([back, up, right], axis=1)


def wide(model: simm.Model) -> simm.Model:
    """The same model free to turn any way."""
    return replace(model, coordinates={name: replace(one, low=-np.inf, high=np.inf) for name, one in model.coordinates.items()})


def hangs(leg: Leg, model: simm.Model, within: float = 1e-6) -> None:
    """Refuse a leg whose hip is not told as every hip here is: hanging straight down and folding straight ahead at nought, and turned the same ways.

    And one whose shank or foot is told in a frame that does not begin at the
    knee's or the ankle's centre, for the knee and the ankle are measured there.
    """
    free, thigh = wide(model), leg.bones[0]
    for before, behind, bends in zip(leg.bones, leg.bones[1:], leg.fold[1:], strict=False):
        still, bent = (simm.placed(free, {bends: turn}, before)[behind][:3, 3] for turn in (0.0, leg.bend))
        if np.abs(still - bent).max() > within:
            raise ValueError(f"the frame {behind} of {leg.animal} does not begin at the centre {bends} turns about")
    own = hanging(leg, model)
    for extension, abduction, rotation in ((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (0.0, 20.0, 0.0), (0.0, 0.0, 20.0), (25.0, 15.0, -35.0)):
        turns = dict(zip((leg.fold[0], *leg.hip), (extension, abduction, rotation), strict=True))
        lies = simm.placed(free, turns, leg.socket)[thigh][:3, :3] @ own
        wanted = simm.turn((0.0, 1.0, 0.0), -leg.side * rotation) @ simm.turn((1.0, 0.0, 0.0), -leg.side * abduction) @ simm.turn((0.0, 0.0, 1.0), -extension)
        if np.abs(lies - wanted[:3, :3]).max() > within:
            raise ValueError(f"the hip of {leg.animal} is not told as every hip here is: at {turns} the thigh does not lie where it should")


def middle(model: simm.Model, name: str) -> float:
    return 0.5 * (model.coordinates[name].low + model.coordinates[name].high)


def leaning(leg: Leg, model: simm.Model) -> dict[str, dict[str, float]]:
    """The poses a leg may be leant toward.

    upright: the rule as it was written, with the joints that fold the leg
    at the middle of their ranges and the others where the file rests them,
    which is with the plane the leg folds in upright and straight ahead.
    hips: the same with that plane tilted and turned as far as the middle of
    the hip's ranges.
    middle: every coordinate at the middle of its range.
    """
    centred = {name: middle(model, name) for name in leg.joints}
    still = {name: model.coordinates[name].default for name in leg.joints}
    return {
        "upright": {**still, **{name: centred[name] for name in leg.fold}},
        "hips": {**still, **{name: centred[name] for name in (*leg.fold, *leg.hip)}},
        "middle": centred,
    }


def posed(leg: Leg, model: simm.Model, body: Array, ground: Array, toward: Mapping[str, float], start: Mapping[str, float] | None = None) -> stand.Held:
    """The pose the rule picks with the body and the piece of ground where they are told, looked for from every start."""
    return stand.plant(model, leg.body, body, leg.ground, ground, lean=toward, start=start, wide=True)


def any_pose(leg: Leg, model: simm.Model, body: Array, ground: Array, random: np.random.Generator, tries: int = 40) -> dict[str, float] | None:
    """A pose picked by no rule: one drawn anywhere in the ranges, and moved until the foot is where it is told."""
    for _ in range(tries):
        drawn = {name: float(random.uniform(model.coordinates[name].low, model.coordinates[name].high)) for name in leg.joints}
        found = stand.plant(model, leg.body, body, leg.ground, ground, lean=drawn, start=drawn, choose=False, tries=0)
        if found.held:
            return found.values
    return None
