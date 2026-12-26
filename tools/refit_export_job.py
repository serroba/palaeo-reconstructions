"""What an export of a refitted animal starts from, and what it calls what it makes.

`export_refit.py` wrote the eighth refit's animal as a glTF file and
named that refit's study, its numbers and its own outputs in its code. A
later refit's animal is written the same way, so those names are a job
here, and the eighth refit's is the default.

A job is sound if a run can use it without writing over what another job
made, and a refit's saved numbers serve it if they hold what a run reads
from them. Both are asked here, in plain Python, so they are asked of
made-up jobs and numbers in the tests and of the real ones before
Blender opens a study. So is how many threads Blender was started with,
since an export writes the same file twice only on one.

A job may also say how its file is keyed. Without a tolerance the file
has thirty keys a second, as the reference has. With one, the file is
written with a key on every frame and then thinned: a key is left out
if a viewer's blend of the keys kept on either side of it puts a point
one metre from the joint within that length of where the key had it.
"""

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# What every file written here says of itself, whatever else was changed.
SAYS = "A measured study, not a corrected Tyrannosaurus."


@dataclass(frozen=True)
class Job:
    """One export: the refit it writes and the names of what it makes."""

    version: str  # the export's own name: its review folder, its folder under build/ and the candidate the file says it is
    review: Path  # the numbers and the pictures
    build: Path  # the model and the film
    study: Path  # the study the refit saved
    numbers: Path  # that refit's saved numbers
    group: str  # the collection that study put the animal in
    key: str  # the name that refit measured it under
    of: str  # that refit in words, as a message names it
    built_by: str  # the recipe that builds the study
    changes: str  # what the file says was changed
    movie: str  # the film's file name
    tolerance_mm: float | None = None  # how far a key left out may move a point a metre from its joint, or nothing for thirty keys a second


def unsound(job: Job, others: Iterable[Job] = ()) -> str:
    """Why a run could not use a job, or nothing. A reason follows "the job for …"."""
    for name in ("version", "group", "key", "of", "built_by", "changes", "movie"):
        if not str(getattr(job, name)).strip():
            return f"{job.version or 'an export'} gives no {name.replace('_', ' ')}"
    if job.review.name != job.version or job.build.name != job.version:
        return f"{job.version} keeps its numbers or its model in a folder of another name"
    if job.study.suffix != ".blend" or job.numbers.suffix != ".json" or not job.movie.endswith(".mp4"):
        return f"{job.version} names a study, numbers or a film of the wrong kind"
    if SAYS not in job.changes:
        return f"{job.version} would write a file that does not say it is a study"
    if not job.built_by.startswith("just "):
        return f"{job.version} names no recipe that builds its study"
    if job.tolerance_mm is not None and not 0 < job.tolerance_mm <= 1:
        return f"{job.version} gives its keys a tolerance that is no length, or more than a millimetre"
    for other in others:
        if other.version == job.version or other.review == job.review or other.build == job.build:
            return f"{job.version} would write over what the job for {other.version} made"
        if (other.study, other.key) == (job.study, job.key):
            return f"{job.version} would write the animal the job for {other.version} writes"
    return ""


def lacking(saved: Mapping[str, Any], key: str, clips: Sequence[str]) -> str:
    """What a refit's saved numbers lack of what an export reads from them, or nothing.

    An export reads the animal's scale, the clip each of the four plays
    as, the frames that refit measured, and how many pairs of triangles
    it counted crossing in each, which must add up to the total it gives.
    """
    if not isinstance(saved.get("metres_for_one_file_unit"), (int, float)):
        return "how many metres one of the file's units is"
    total = 0
    for clip in clips:
        plays = saved.get("turned", {}).get(clip, {}).get("plays")
        if not isinstance(plays, str) or not plays:
            return f"the clip {clip} is played as"
        told = saved.get("by_frame", {}).get(clip, {})
        frames, pairs = told.get("frames"), told.get(key, {}).get("pairs")
        if not isinstance(frames, list) or not frames:
            return f"the frames of {clip} it measured"
        if not isinstance(pairs, list) or len(pairs) != len(frames):
            return f"the crossing pairs of '{key}' in each frame of {clip}"
        total += sum(int(count) for count in pairs)
    if saved.get("totals", {}).get(key, {}).get("pairs") != total:
        return f"a total for '{key}' that its frames add up to"
    return ""


def threads(line: Sequence[str]) -> int:
    """How many threads a Blender command line asks for, or 0 if it leaves Blender to choose.

    The number follows -t or --threads. What comes after a bare -- is
    for the script and is not read.
    """
    own = list(line[: line.index("--")] if "--" in line else line)
    for word, value in itertools.pairwise(own):
        if word in ("-t", "--threads") and value.isdigit():
            return int(value)
    return 0
