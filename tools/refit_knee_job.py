"""Say what a run of `tools/rex_knees.py` starts from and what it calls what it makes.

The search that turns a knee out beside a body is the same whatever
animal it is given: one whose skin, weights and shape keys are kept, and
whose knees are turned from where the second refit's clips have them.
What differs from one refit to the next is which study is opened, which
animal in it is copied, what that animal already plays, and the names of
what is made. A job may also say whose thighs its own are held to. A
`Job` holds those and nothing else, so that a later
refit which changes the body can have the knees found again for the body
it made, by the same code and the same settings, and its angles can be
set beside the earlier ones.

`unsound` reads a job with no study open and says what a run would trip
over: two animals under one name, a note that leaves out its animal, a
study that would be written over another's. A job with nothing wrong
gets an empty answer.
"""

import dataclasses
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

# What every job calls the artist's own animal, and its leg and this run's in the pairs of a leg.
ARTISTS = "original"
TAKEN = ("artists", "after")


@dataclasses.dataclass(frozen=True)
class Job:
    """What a run starts from and what it calls what it makes."""

    version: str
    review: Path
    build: Path
    study: Path
    numbers: Path
    # The animal copied, as the numbers of the refit that made it call it, and the new one.
    before: str
    after: str
    titles: dict[str, str]
    bones: dict[str, str]
    # What the clips keyed anew are called after, and the files this run writes.
    ending: str
    saved_as: str
    chart: str
    drawn: dict[str, Any]
    movie: str
    # What the study's own note says, line by line, with {title}, {most} and {plays} to be filled in.
    note: tuple[str, ...]
    # The refit that made the animal copied: in words, its version, and the recipe that builds its study.
    earlier: str
    built_on: str
    built_by: str
    # Where that refit's numbers say which clip its animal plays. Nothing, if it plays the second refit's own.
    plays: str = ""
    # What the copy is called while no knee of it is turned, if the animal copied plays clips with knees turned
    # already, and what the animal copied is called beside it in the pairs of a leg.
    start: str = ""
    had: str = ""
    # What the animal the search starts from is called in the pairs of a leg, and how far this skin lies from it.
    was: str = "seventh"
    apart: str = "from_the_seventh_m"
    # The animal on whose stand that refit measured its own, by its title. Nothing, if on its own.
    measured_on: str = ""
    # The animal in whose skin at rest the artist's animal's pairs are told apart from those side by side, by its
    # title. Nothing, if in the skin of the animal copied. The artist's animal is one yardstick for every refit, so a
    # job whose animal has another skin at rest than the refits before it names the animal they told it in.
    yardstick: str = ""
    # What the numbers say of themselves, by every heading the first job's have, where they are not the first job's.
    about: dict[str, str] = dataclasses.field(default_factory=dict)
    # The animal whose thighs this run's are held to: no thigh may stand farther out sideways from the body than that
    # animal ever holds one. Nothing, if a knee may be turned as far as the cap lets it. Only the artist's animal is
    # one yardstick for every refit, so it is the only one a job may name.
    hold: str = ""


def unsound(job: Job, headings: Collection[str], cap: int, others: Sequence[Job] = ()) -> str:
    """What a run of this job would trip over, in words that follow "the job for …", or nothing.

    `headings` are the headings every job's numbers carry, `cap` is any
    cap a note may be asked to name, and `others` are the jobs whose
    files this one must leave alone.
    """
    keys = {job.before, job.after, ARTISTS}
    if len(keys) != 3 or job.start in keys:
        return "does not name its animals apart"
    if not keys <= set(job.titles) or not {job.before, job.after} <= set(job.bones):
        return "has no title for one of its animals, or no hulls for one of the two it draws"
    if len({job.titles[key] for key in keys}) != 3 or job.bones[job.before] == job.bones[job.after]:
        return "gives two animals one title or one set of hulls"
    if job.measured_on and job.measured_on not in job.titles.values():
        return "measures on the stand of an animal it has no title for"
    if job.yardstick and (job.yardstick not in job.titles.values() or job.yardstick in (job.titles[job.before], job.titles[job.after])):
        return "tells the artist's pairs apart in the skin of an animal it has no title for, or of one it need not name"
    if len({bool(job.plays), bool(job.start), bool(job.had)}) != 1:
        return "says only in part what the animal copied plays and what it and the copy are called"
    legs = [job.was, *TAKEN, *((job.had,) if job.had else ())]
    if not job.was or not job.apart or len(set(legs)) != len(legs):
        return "calls two legs by one name in the pairs of a leg, or one by none"
    if job.hold and job.hold != ARTISTS:
        return "holds its thighs to an animal other than the artist's"
    try:
        note = "\n".join(job.note).format(title=job.titles[job.after], most=cap, plays="'a clip'")
    except (KeyError, IndexError, ValueError):
        return "has a note that asks for more than its animal, its cap and its clips"
    if job.titles[job.after] not in note or f"{cap}°" not in note or "'a clip'" not in note:
        return "has a note that leaves out its animal, its cap or its clips"
    if job.about and set(job.about) != set(headings):
        return f"says of its numbers {sorted(set(job.about) ^ set(headings))} more or less than the first job"
    if not job.ending or not job.chart.endswith(".svg") or not job.movie.endswith(".mp4") or not job.saved_as.endswith(".blend"):
        return "names no clip, or a chart, a film or a study of the wrong kind"
    for other in others:
        if job.review == other.review or job.build / job.saved_as == other.build / other.saved_as or job.ending == other.ending or job.titles[job.after] == other.titles[other.after]:
            return f"would write over what the job for {other.version} made"
    return ""
