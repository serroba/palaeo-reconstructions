"""About which point a foot turns while it stands, and a leg stood on another point of its foot.

`osim.standing` puts a piece of ground under one point of a foot, and the
rule of `legs.py` lets the foot swivel, lift and roll about it. For the foot
of a bird that point is the joint at the base of the toes, which stay flat.
A crocodile's foot is one piece in the models, toes and all, and a living one
rolls on to them: the base of the toes rises and goes ahead as the heel does.

Here the point of a foot that moves least is found from a recorded step, so
far ahead along the foot from the point it was stood on, and a model is stood
on another point. Nothing here knows of any animal.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import legs, osim, simm
from .legs import Leg
from .simm import Array

# How often the moments are weighed anew, and the least miss one is weighed by, as a share of the length the places are told in.
ROUNDS, LEAST = 60, 1e-4
# What the turns of a foot on its ground are called.
TURNS = "foot_"


def foot_of(model: simm.Model, leg: Leg) -> str:
    """The segment of the foot that the ground is under. A foot that was told how it lies flat has a frame of its own between the two."""
    under = next(one.child for one in model.joints if one.name == leg.ground)
    return under.removesuffix(osim.FLAT)


def stood(model: simm.Model, leg: Leg) -> tuple[Array, Array]:
    """The point of the foot that the ground is under, and the foot's ways ahead, up and to the right as it lies flat, as columns: both in the foot's own frame."""
    # A recorded foot may never have lain quite flat, so its ranges are let go.
    at = simm.placed(legs.wide(model), {name: 0.0 for name in model.coordinates if name.startswith(TURNS)}, foot_of(model, leg))[leg.ground]
    return at[:3, 3], at[:3, :3]


def about(model: simm.Model, leg: Leg, by: Array) -> simm.Model:
    """The model with its foot stood on the point so far ahead, up and to the right of the one it was stood on, in metres and along the foot as it lies flat."""
    foot, (point, ways) = foot_of(model, leg), stood(model, leg)
    there = point + ways @ np.asarray(by, dtype=np.float64)
    # The frame of a foot that was told how it lies flat is at the point. Without one the ground is slid back from it.
    name, sign = (foot + osim.FLAT, 1.0) if foot + osim.FLAT in model.segments else (leg.ground, -1.0)
    slid = {word: simm.Move(sign * float(part)) for word, part in zip(osim.SLIDES, there, strict=True)}
    out = replace(model, joints=tuple(replace(one, moves={**one.moves, **slid}) if one.name == name else one for one in model.joints))
    if np.abs(stood(out, leg)[0] - there).max() > 1e-9:
        raise ValueError(f"{leg.animal}: the foot is not stood on the point asked for")
    return out


def middle(at: Array) -> tuple[Array, Array]:
    """The place nearest to all of them by how far each is, not by the square of it, and how far each is from it. A few places far off do not draw it away."""
    spot = at.mean(axis=0)
    for _ in range(ROUNDS):
        weights = 1.0 / np.maximum(np.linalg.norm(at - spot, axis=1), LEAST)
        spot = weights @ at / weights.sum()
    return spot, np.linalg.norm(at - spot, axis=1)


def stillest(ahead: Array, places: Array, low: float, high: float, count: int = 201) -> tuple[float, float]:
    """How far ahead along the foot its stillest point is, and how far that point is from its own middle place on the average.

    `ahead` is the foot's way ahead at each moment and `places` where the
    point it was stood on was, both along the ground's axes. The points from
    `low` to `high` are looked through, in the unit the places are told in.
    """
    every = np.linspace(low, high, count)
    misses = [float(middle(places + by * ahead)[1].mean()) for by in every]
    best = int(np.argmin(misses))
    return float(every[best]), misses[best]
