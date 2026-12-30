"""Which walk of the adult Tyrannosaurus a study builds on: the one in use, and the one it took over from.

A study that hangs a skin or a tail on the walking legs names its walk here, so
that when the walk is moved again there is one line to change. A study that was
made on an earlier walk goes on naming that one, and its saved table stays what
it was. So a study names a walk by its own name, and not as the one in use.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import clear

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Walk:
    """One walk: what it is called, the study it comes from, and where that study put its poses and its bones' shapes."""

    said: str
    study: str
    # The start of the names its arrays have in the file of poses.
    name: str
    poses: Path
    shapes: Path
    table: Path


# Bones V11: of the poses that keep the foot where it is, the one nearest a leg that folds straight ahead.
UPRIGHT = Walk("upright", "bones-v11", "wide_midline.0", ROOT / "build" / "bones" / "v11" / "film.npz", ROOT / "build" / "bones" / "v12" / "clear.npz", ROOT / "docs" / "bones" / "v11" / "walk.json")
# Bones V21: the one nearest a leg let out at the hip to the middle of what the leg model's own file allows it. The feet are where they were.
LET_OUT = Walk("let_out", "bones-v21", "own.under", ROOT / "build" / "bones" / "v21" / "let_out.npz", ROOT / "build" / "bones" / "v21" / "let_out.npz", ROOT / "docs" / "bones" / "v21" / "let_out.json")

# Bones V24: the same hips, with a body that keeps going over each foot and the longer step others read from a trackway. Its frames are not a film's: `times` says when each is.
KEEPS_GOING = Walk("keeps_going", "bones-v24", "strides", ROOT / "build" / "bones" / "v24" / "fall.npz", ROOT / "build" / "bones" / "v24" / "fall.npz", ROOT / "docs" / "bones" / "v24" / "fall.json")

BEFORE, NOW = LET_OUT, KEEPS_GOING
# How many frames a second a walk has whose file does not say when each frame is.
FPS = 24


def held(path: Path) -> dict[str, Any]:
    """Every array of a file."""
    with np.load(path, allow_pickle=False) as opened:
        return {name: opened[name] for name in opened.files}


def times(film: Mapping[str, Any], name: str) -> np.ndarray:
    """When each frame of a walk is, in seconds from its first."""
    if f"{name}.times" in film:
        return np.asarray(film[f"{name}.times"], dtype=np.float64)
    return np.arange(len(film[f"{name}.world"])) / FPS


def unlike(film: Mapping[str, Any], shapes: Mapping[str, Any]) -> str | None:
    """What is wrong if a file's poses are not the ones the bones' shapes were handed over with, or None."""
    mark = clear.marked(film, [str(name) for name in film["walks"]])
    return None if mark == str(shapes["marked"]) else "the poses are not the ones the bones' shapes were handed over with"


def apart(one: Mapping[str, Any], other: Mapping[str, Any], names: Sequence[str]) -> str | None:
    """What two files of poses do not share that two walks of one animal have to: their segments, where those are at rest, how many frames they have and when each foot is down."""
    if [str(name) for name in one["segments"]] != [str(name) for name in other["segments"]]:
        return "their segments"
    if not np.array_equal(one["rest"], other["rest"]):
        return "where the bones are at rest"
    if one[f"{names[0]}.world"].shape != other[f"{names[1]}.world"].shape:
        return "how many frames they have"
    if not np.array_equal(one[f"{names[0]}.down"], other[f"{names[1]}.down"]):
        return "when each foot is down"
    return None
