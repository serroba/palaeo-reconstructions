"""Pass another published skeleton down the refit chain, with every tool as it is, and record how far it gets.

    python -I tools/second_skeleton.py Theropods.zip scripts.zip --animal Gorgosaurus --blender blender

Thirteen refits fitted a copy of the licensed adult to one published
skeleton, the Tyrannosaurus of Dempsey (2025). Each was written for that
animal and checked on it alone. The same archive holds the hulls of
sixteen other theropods. This asks what the chain is worth as a method:
given another animal's hulls and nothing else changed, which steps run,
and where does one stop?

Every step is one of the project's own tools, run as its own process
with the same flags its `just` recipe gives it. The only difference is
where it reads and writes: each step takes the study and the numbers the
step before it left for this animal, under `build/`, where the recipes
take the Tyrannosaurus's. No tool is edited, no setting is changed and no
saved review of the Tyrannosaurus is read in place of this animal's,
except where a tool has no flag for a file, or the chain makes no such
file to give it, and the tool reads the Tyrannosaurus's own. `PLAN` says
which, step by step.

The chain stops at the first step that fails, since each step builds on
the study before it. What a step printed and how it ended are kept, with
a few numbers from what it saved. The model that comes out is the
licensed Tyrannosaurus with another animal's lengths and widths. It is a
test of the tools and not a reconstruction of that animal.

The Tyrannosaurus is the control. Passed down the chain by this tool it
must come out as its thirteen reviews saved it: after each step the
numbers the step left are compared with the ones saved beside that
step's review page, and the record says whether they are the same. If
they are, the plan hands each step the files its recipe hands it.

The plan is a step short of the whole chain, as the control found. The
ninth refit reads its rule from the third by-direction study's numbers,
and with it that study's measurement of the eighth refit's study, and it
takes no study but the file that was measured. That measuring study is
run with the scans of three living animals and is not a step here. So a
study of the eighth refit built again is refused, the control's too, and
the last five steps do not run.

`--animal` names an animal of the archive and may be given more than
once. `--every-animal` takes all of them. Each animal has a folder of its
own under `build/` and a table of its own beside the review page.

`--plan` prints the steps and runs nothing. `--until wrap` stops after a
step. `--from seat` starts at a step, from what an earlier run left.
`--views` has each step draw its pictures, which the chain does not need.
`--verify` reads what an earlier run left under `build/` and compares it
with the saved table, and runs no step. `--recount` runs no step either:
it reads again what each step of an earlier run printed and saved, and
writes the tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VERSION = "second-skeleton-v1"
REVIEW = ROOT / "docs" / "second-skeleton" / "v1"
BUILDS = ROOT / "build" / "second-skeleton"
# The animal every tool of the chain was written for and checked on.
CONTROL = "Tyrannosaurus"
REX = "species/tyrannosaurus-rex/reviews"
# What a refit's table says, under `source`, of the tables and studies of
# earlier steps it was made from: where each lay, and its checksum. A
# control run reads them from other folders than the recipes do, and a
# table that names its folder has another checksum. Everything else under
# `source` is compared: the model, its checksum, the skeleton and the rule.
PLACES = tuple(
    f"source.{name}"
    for name in (
        "estimate",
        "numbers_of_that",
        "numbers_sha256",
        "estimates_from",
        "estimates_sha256",
        "motion_check",
        "motion_check_sha256",
        "study_of_that_sha256",
        "ninth",
        "ninth_sha256",
    )
)
HEADLESS = ("-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python")
# Seconds a step may take before it is stopped and counted as failed.
PATIENCE = 4 * 60 * 60
# How much of what a step printed is kept: its own last lines.
KEPT_LINES = 12
# What is kept of what a step saved, where it saved it: the scale every refit names, and the lengths their reader read.
SHARED = ("metres_for_one_file_unit", "lengths")
# How many of the places a control step differs in are written down.
KEPT_GAPS = 8


@dataclass(frozen=True)
class Step:
    """One tool of the chain: what it is called, how it is run, and what it reads and leaves."""

    key: str
    title: str
    tool: str
    # "python" for a tool run by Python alone, "blender" for one run inside Blender.
    runs: str
    # The file it leaves that later steps read: a study, or a table of numbers.
    leaves: str
    # Flags that name a file an earlier step left, each as (flag, the step that left it, which of its files).
    reads: tuple[tuple[str, str, str], ...] = ()
    # Flags given as they stand.
    flags: tuple[str, ...] = ()
    # What the tool reads of the Tyrannosaurus for want of a flag, said in words.
    borrows: str = ""
    # Where the Tyrannosaurus's own run of this step saved the same file, for the control.
    saved: str = ""
    # What that saved file holds that the chain's run of the step does not make, by its place in the table.
    not_made: tuple[str, ...] = ()


NUMBERS_OF = "refit.json"


def refit(key: str, title: str, tool: str, leaves: str, after: str, version: str, also: tuple[tuple[str, str, str], ...] = (), borrows: str = "") -> Step:
    """A refit that opens the study the step `after` it in the chain left, and that step's numbers."""
    reads = (("--study", after, LEFT[after]), ("--numbers", after, NUMBERS_OF), *also)
    LEFT[key] = leaves
    return Step(key, title, tool, "blender", leaves, reads=reads, borrows=borrows, saved=f"{REX}/{version}/{NUMBERS_OF}")


# The study each Blender step leaves, by step, as the plan is written down.
LEFT: dict[str, str] = {"refit": "adult-refit.blend", "body": "adult-body.blend"}
LIVING = "which belongs to no one fossil"
# The third by-direction study's numbers hold two things, and the ninth refit reads both.
MEASURED = (
    f"the third by-direction study's numbers: the rule learned from three living animals, {LIVING},"
    f" and that study's measurement of the trunk in one saved study of the {CONTROL}, the eighth refit's, which this tool checks by checksum is the study it is given"
)
PLAN: tuple[Step, ...] = (
    # The saved estimate was run with the licensed model beside it, to compare. The chain has no use for that.
    Step("estimate", "The body estimated from the hulls", "tools/bodyvolume/fossil.py", "python", "results.json", saved="docs/body-volume/tyrannosaurus/results.json", not_made=("model",)),
    Step("lengths", "The skeleton's lengths read from the hulls", "tools/bodyvolume/lengths.py", "python", "skeleton.json", saved=f"{REX}/refit-v1/skeleton.json"),
    Step(
        "refit",
        "First refit: lengths",
        "tools/rex_refit.py",
        "blender",
        LEFT["refit"],
        reads=(("--skeleton", "lengths", "skeleton.json"), ("--hulls", "lengths", "hulls.npz")),
        saved=f"{REX}/refit-v1/{NUMBERS_OF}",
    ),
    Step(
        "body",
        "Second refit: widths and feet",
        "tools/rex_body.py",
        "blender",
        LEFT["body"],
        reads=(("--skeleton", "lengths", "skeleton.json"), ("--lengths", "refit", NUMBERS_OF), ("--estimate", "estimate", "results.json"), ("--hulls", "lengths", "hulls.npz")),
        borrows=f"the published factors of living animals, {LIVING}",
        saved=f"{REX}/refit-v2/{NUMBERS_OF}",
    ),
    refit("wrap", "Third refit: skin towards the bones", "tools/rex_wrap.py", "adult-wrap.blend", "body", "refit-v3"),
    refit("parts", "Fourth refit: neck, tail and hips one by one", "tools/rex_parts.py", "adult-parts.blend", "wrap", "refit-v4", also=(("--estimates", "body", NUMBERS_OF),)),
    refit("seat", "Fifth refit: thighs seated on the hips", "tools/rex_seat.py", "adult-seat.blend", "parts", "refit-v5", also=(("--estimates", "body", NUMBERS_OF),)),
    Step(
        "motion",
        "The motion check",
        "tools/rex_motion.py",
        "blender",
        "motion.json",
        reads=(("--study", "seat", "adult-seat.blend"), ("--numbers", "seat", NUMBERS_OF)),
        saved=f"{REX}/refit-motion-v1/motion.json",
    ),
    refit("folds", "Sixth refit: folds parted", "tools/rex_folds.py", "adult-folds.blend", "seat", "refit-v6", also=(("--estimates", "body", NUMBERS_OF), ("--motion", "motion", "motion.json"))),
    refit("weights", "Seventh refit: weights shared across folds", "tools/rex_weights.py", "adult-weights.blend", "folds", "refit-v7"),
    refit("knees", "Eighth refit: knees turned out", "tools/rex_knees.py", "adult-knees.blend", "weights", "refit-v8"),
    refit("belly", "Ninth refit: belly brought down to the rule", "tools/rex_belly.py", "adult-belly.blend", "knees", "refit-v9", borrows=MEASURED),
    refit("knees_again", "Tenth refit: knees found again", "tools/rex_knees_again.py", "adult-knees-again.blend", "belly", "refit-v10"),
    refit(
        "flank",
        "Eleventh refit: flanks brought out to the rule",
        "tools/rex_flank.py",
        "adult-flank.blend",
        "knees_again",
        "refit-v11",
        also=(("--ninth", "belly", NUMBERS_OF),),
        borrows=f"the rule learned from three living animals, {LIVING}",
    ),
    refit("knees_flank", "Twelfth refit: knees found a third time", "tools/rex_knees_flank.py", "adult-knees-flank.blend", "flank", "refit-v12"),
    refit("knees_held", "Thirteenth refit: knees turned with the thighs held", "tools/rex_knees_held.py", "adult-knees-held.blend", "knees_flank", "refit-v13"),
)
KEYS = tuple(step.key for step in PLAN)


def checked(plan: tuple[Step, ...] = PLAN) -> tuple[Step, ...]:
    """The plan, once every file a step reads is known to be one an earlier step leaves."""
    left: dict[str, set[str]] = {}
    for step in plan:
        if step.key in left:
            raise ValueError(f"two steps are called {step.key}")
        if step.runs not in ("python", "blender"):
            raise ValueError(f"{step.key} is run by {step.runs}, which is neither Python nor Blender")
        for flag, by, name in step.reads:
            if by not in left:
                raise ValueError(f"{step.key} reads {flag} from {by}, which does not come before it")
            if name not in left[by]:
                raise ValueError(f"{step.key} reads {name} from {by}, which leaves no such file")
        left[step.key] = {step.leaves, NUMBERS_OF} if step.runs == "blender" else {step.leaves}
        if step.key == "lengths":
            left[step.key].add("hulls.npz")
    return plan


def folder(build: Path, step: Step) -> Path:
    """Where a step reads and writes for one animal."""
    return build / step.key


def command(step: Step, animal: str, hulls: Path, archive: Path, build: Path, python: str, blender: str, views: bool = False) -> list[str]:
    """The whole command for one step: the tool, where it reads, where it writes, and nothing else."""
    by_key = {one.key: one for one in PLAN}
    mine = folder(build, step)
    if step.key == "estimate":
        return [python, "-I", step.tool, str(hulls), str(archive), "--animal", animal, "--out", str(mine)]
    if step.key == "lengths":
        return [python, "-I", step.tool, str(hulls), "--animal", animal, "--build", str(mine), "--out", str(mine / "skeleton.json")]
    reads = [part for flag, by, name in step.reads for part in (flag, str(folder(build, by_key[by]) / name))]
    drawn = [] if views else ["--no-views"]
    return [blender, *HEADLESS, step.tool, "--", *reads, "--out", str(mine), "--build", str(mine), *step.flags, *drawn]


def said(output: str, kept: int = KEPT_LINES) -> list[str]:
    """What a tool said of its own work: its last lines that are not Blender's own chatter, with this machine's folders taken out."""
    lines = []
    for line in output.splitlines():
        text = line.strip()
        if not text or text.startswith(("Blender ", "Read blend", "Info:", "Saved ", "Fra:", "Time:", "Error: Python script failed", "Error: script failed")):
            continue
        # The marks Python draws under a line of a traceback.
        if not text.strip("~^ "):
            continue
        # Blender stamps a time on its own lines, and such a line is its chatter.
        if re.match(r"^\d\d:\d\d\.\d\d\d\s", text):
            continue
        lines.append(text.replace(str(ROOT) + "/", ""))
    return lines[-kept:]


def run(step: Step, argv: list[str], log: Path, patience: int = PATIENCE) -> dict[str, Any]:
    """Run one step and say how it ended. Everything it printed goes to a file beside what it wrote."""
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        done = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=patience, check=False)
        code, output = done.returncode, done.stdout + done.stderr
    except subprocess.TimeoutExpired as late:
        heard = "".join(part.decode("utf-8", "replace") if isinstance(part, bytes) else part or "" for part in (late.stdout, late.stderr))
        code, output = -1, f"{heard}\n{step.key}: stopped after {patience} seconds"
    log.write_text(output, encoding="utf-8")
    return {"ran": True, "passed": code == 0, "exit": code, "seconds": round(time.monotonic() - start), "said": said(output)}


def slug(animal: str) -> str:
    """An animal's name as a folder's and a file's: small letters and hyphens."""
    return re.sub(r"[^a-z0-9]+", "-", animal.lower()).strip("-")


def left_by(step: Step, build: Path) -> Path:
    """The table of numbers a step leaves for one animal."""
    return folder(build, step) / (step.leaves if step.leaves.endswith(".json") else NUMBERS_OF)


def numbers_of(step: Step, build: Path) -> dict[str, Any]:
    """A few numbers from what a step saved, by the names every refit uses. Nothing where a step saved none."""
    path = left_by(step, build)
    if not path.is_file():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8"))
    return {name: saved[name] for name in SHARED if name in saved}


def differing(mine: Any, theirs: Any, where: str = "", apart: tuple[str, ...] = ("seconds",)) -> list[str]:
    """Where two records differ, leaving out what `apart` names: a key wherever it is, or a place in the table as `source.estimate`."""
    at_ = where.rstrip(".")
    if isinstance(mine, dict) and isinstance(theirs, dict):
        kept = [key for key in sorted(set(mine) | set(theirs)) if key not in apart and f"{where}{key}" not in apart]
        gaps = [f"{where}{key}: in one and not the other" for key in kept if (key in mine) != (key in theirs)]
        for key in kept:
            if key in mine and key in theirs:
                gaps += differing(mine[key], theirs[key], f"{where}{key}.", apart)
        return gaps
    if isinstance(mine, list) and isinstance(theirs, list):
        if len(mine) != len(theirs):
            return [f"{at_}: {len(mine)} for {len(theirs)}"]
        return [gap for at, (one, other) in enumerate(zip(mine, theirs, strict=True)) for gap in differing(one, other, f"{where}{at}.", apart)]
    if isinstance(mine, bool) or isinstance(theirs, bool):
        return [] if mine is theirs else [f"{at_}: {mine!r} for {theirs!r}"]
    # A number is the same only if it is the number: both tables were written by the same code, and no figure is let off.
    return [] if mine == theirs else [f"{at_}: {mine!r} for {theirs!r}"]


def entries(held: Any, where: str = "", apart: tuple[str, ...] = ("seconds",)) -> int:
    """How many numbers, words and truths a table holds, leaving out what `apart` names as `differing` does."""
    if isinstance(held, dict):
        return sum(entries(value, f"{where}{key}.", apart) for key, value in held.items() if key not in apart and f"{where}{key}" not in apart)
    if isinstance(held, list):
        return sum(entries(value, f"{where}{at}.", apart) for at, value in enumerate(held))
    return 1


def as_saved(step: Step, build: Path, root: Path = ROOT) -> dict[str, Any]:
    """The control: whether what a step left for the Tyrannosaurus is what that step's review saved."""
    left, kept = left_by(step, build), root / step.saved
    if not left.is_file() or not kept.is_file():
        return {"compared_with": step.saved, "same": False, "differs_in": ["one of the two tables is missing"]}
    mine, apart = json.loads(left.read_text(encoding="utf-8")), (*PLACES, *step.not_made)
    gaps = differing(mine, json.loads(kept.read_text(encoding="utf-8")), apart=apart)
    return {"compared_with": step.saved, "same": not gaps, "entries_compared": entries(mine, apart=apart), "left_out": list(apart), "differs_in": gaps[:KEPT_GAPS], "places_that_differ": len(gaps)}


def source_of(hulls: Path) -> dict[str, str]:
    """The archive the animal's hulls were read from: its name and what it holds, so a record says which file it stands on."""
    return {"hulls": hulls.name, "hulls_sha256": hashlib.sha256(hulls.read_bytes()).hexdigest()}


def recounted(step: Step, one: dict[str, Any], animal: str, build: Path) -> dict[str, Any]:
    """A step's record read again from what its run left: what it said, its numbers and, for the control, whether they are as saved."""
    # What the plan says of a step is the plan's as it stands, whether or not the step ran.
    again = {**one, "title": step.title, "tool": step.tool, "borrows": step.borrows}
    if not one.get("ran"):
        return again
    log = folder(build, step) / "run.log"
    if log.is_file():
        again["said"] = said(log.read_text(encoding="utf-8"))
    again["numbers"] = numbers_of(step, build) if one["passed"] else {}
    if animal == CONTROL and one["passed"]:
        again["as_saved"] = as_saved(step, build)
    return again


def table(animal: str, steps: list[dict[str, Any]], until: str | None = None, source: dict[str, str] | None = None) -> dict[str, Any]:
    """The whole record of one animal's chain."""
    ran = [one for one in steps if one["ran"]]
    passed = [one for one in ran if one["passed"]]
    stopped = next((one["step"] for one in ran if not one["passed"]), None)
    whole = {
        "about": {
            "steps": "The refit chain in order. Each is one of the project's own tools, run as its own process with no setting changed, reading what the step before left for this animal.",
            "passed": "The tool ran to its end and every check it makes of its own work held. It says nothing of whether the animal is right.",
            "said": "The tool's own last lines, with Blender's chatter and this machine's folders taken out.",
            "seconds": "How long the step took on the machine that ran it. It is not compared by --verify.",
            "borrows": "What the tool reads that the chain did not make for this animal. No flag is given for it, so the tool falls back on the saved file.",
            "as_saved": (
                f"For the {CONTROL} alone, the control: whether the table the step left is the one saved beside that step's review page. left_out is what is not compared:"
                " where the tables and studies of earlier steps lay and their checksums, since a control run reads them from other folders, and what the saved run made that the chain has no use for."
                " entries_compared is how many numbers, words and truths of the table were compared, and each must be the same as written: no number is let off for being close."
            ),
            "stopped_at": "The first step that failed. Nothing after it was run, since each step builds on the one before.",
            "asked_to_stop_after": "The step the run was told to end with, where it was told. Steps after it were not tried.",
        },
        "version": VERSION,
        "animal": animal,
        "control": animal == CONTROL,
        "source": source or {},
        "steps_in_the_chain": len(PLAN),
        "steps_run": len(ran),
        "steps_passed": len(passed),
        "stopped_at": stopped,
        "asked_to_stop_after": until,
        "steps": steps,
    }
    if animal == CONTROL:
        whole["steps_as_saved"] = sum(bool(one.get("as_saved", {}).get("same")) for one in ran)
    return whole


def animals_in(hulls: Path) -> list[str]:
    """Every animal the archive holds hulls for, by the name of its file."""
    with zipfile.ZipFile(hulls) as archive:
        return sorted(Path(name).stem for name in archive.namelist() if name.lower().endswith(".obj"))


def named(asked: list[str], hulls: Path) -> list[str]:
    """Each animal by the archive's own name for it, where it was asked for by its file's name here: acrocanthosaurus-humpbacked."""
    if not hulls.is_file():
        return asked
    held = animals_in(hulls)
    by_file = {slug(animal): animal for animal in held}
    return [animal if animal in held else by_file.get(animal, animal) for animal in asked]


def recorded(animal: str, build: Path) -> str:
    """An animal's own name from the record its chain left, where it was asked for by its file's name."""
    record = build / slug(animal) / "record.json"
    if not record.is_file():
        return animal
    name = json.loads(record.read_text(encoding="utf-8")).get("animal", animal)
    return name if slug(name) == slug(animal) else animal


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("hulls", type=Path, help="Theropods.zip of Dempsey et al.")
    parser.add_argument("archive", type=Path, help="Macaulay et al. code ZIP")
    parser.add_argument("--animal", action="append", help="an animal of the archive, by its name there or by its file's name here; give it again for another. Gorgosaurus if none is named")
    parser.add_argument("--every-animal", action="store_true", help="every animal the archive holds")
    parser.add_argument("--out", type=Path, default=REVIEW, help="the folder of the tables, beside the review page")
    parser.add_argument("--build", type=Path, default=BUILDS, help="everything the steps write, a folder an animal")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--from", dest="start", choices=KEYS, help="start at this step, from what an earlier run left")
    parser.add_argument("--until", choices=KEYS, help="stop after this step")
    parser.add_argument("--views", action="store_true", help="have each step draw its pictures")
    parser.add_argument("--plan", action="store_true", help="print the steps and run nothing")
    parser.add_argument("--verify", action="store_true", help="compare what an earlier run left with the saved table")
    parser.add_argument("--recount", action="store_true", help="run no step: read again what an earlier run left and write the tables")
    return parser.parse_args(argv)


def written(whole: dict[str, Any], animal: str, args: argparse.Namespace) -> dict[str, Any]:
    """Write one animal's record under `build/` and beside the review page."""
    text = json.dumps(whole, indent=2, ensure_ascii=False) + "\n"
    build = args.build.resolve() / slug(animal)
    build.mkdir(parents=True, exist_ok=True)
    (build / "record.json").write_text(text, encoding="utf-8")
    saved = args.out.resolve() / f"{slug(animal)}.json"
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(text, encoding="utf-8")
    stop = f" · stopped at {whole['stopped_at']}" if whole["stopped_at"] else ""
    same = f" · {whole['steps_as_saved']} as saved" if "steps_as_saved" in whole else ""
    print(f"second skeleton: {animal} · {whole['steps_passed']} of {whole['steps_in_the_chain']} steps passed{same}{stop} · wrote {saved.name}", flush=True)
    return whole


def read_again(animal: str, args: argparse.Namespace) -> dict[str, Any]:
    """One animal's record made again from what an earlier run left, with no step run."""
    build = args.build.resolve() / slug(animal)
    record = build / "record.json"
    if not record.is_file():
        raise SystemExit(f"second skeleton: no earlier run of {animal} to read again: {record} is missing")
    earlier = json.loads(record.read_text(encoding="utf-8"))
    by_key = {one["step"]: one for one in earlier["steps"]}
    steps = [recounted(step, by_key[step.key], animal, build) for step in PLAN]
    return written(table(animal, steps, earlier.get("asked_to_stop_after"), source_of(args.hulls)), animal, args)


def passed_down(animal: str, args: argparse.Namespace) -> dict[str, Any]:
    """Pass one animal down the chain and write its record under `build/` and beside the review page."""
    build = args.build.resolve() / slug(animal)
    record = build / "record.json"
    earlier = {one["step"]: one for one in json.loads(record.read_text(encoding="utf-8"))["steps"]} if args.start and record.is_file() else {}
    steps: list[dict[str, Any]] = []
    going, reached = True, args.start is None
    for step in PLAN:
        reached = reached or step.key == args.start
        one: dict[str, Any] = {"step": step.key, "title": step.title, "tool": step.tool, "borrows": step.borrows}
        if not reached:
            if step.key not in earlier or not earlier[step.key]["passed"]:
                raise SystemExit(f"second skeleton: cannot start {animal} at {args.start}: no earlier run passed {step.key}")
            steps.append(earlier[step.key])
            continue
        if not going:
            steps.append({**one, "ran": False, "passed": False})
            continue
        argv_of = command(step, animal, args.hulls, args.archive, build, args.python, args.blender, args.views)
        print(f"second skeleton: {animal} · {step.key} · {step.title}", flush=True)
        one.update(run(step, argv_of, folder(build, step) / "run.log"))
        one["numbers"] = numbers_of(step, build) if one["passed"] else {}
        if animal == CONTROL and one["passed"]:
            one["as_saved"] = as_saved(step, build)
        steps.append(one)
        for line in one["said"][-3:]:
            print(f"    {line}", flush=True)
        ending = "passed" if one["passed"] else "FAILED"
        if "as_saved" in one:
            ending += " and is as saved" if one["as_saved"]["same"] else f" but differs from {step.saved} in {one['as_saved']['places_that_differ']} places"
        print(f"second skeleton: {animal} · {step.key} {ending} in {one['seconds']} s", flush=True)
        going = one["passed"] and step.key != args.until
    return written(table(animal, steps, args.until, source_of(args.hulls)), animal, args)


def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    checked()
    animals = animals_in(args.hulls) if args.every_animal else named(args.animal or ["Gorgosaurus"], args.hulls)
    if args.plan:
        for animal in animals:
            for step in PLAN:
                print(" ".join(command(step, animal, args.hulls, args.archive, args.build.resolve() / slug(animal), args.python, args.blender, args.views)))
        return 0
    if args.verify:
        for animal in animals:
            record, saved = args.build.resolve() / slug(animal) / "record.json", args.out.resolve() / f"{slug(animal)}.json"
            if not record.is_file() or not saved.is_file():
                raise SystemExit(f"second skeleton: no earlier run of {animal} to compare: {record} or {saved} is missing")
            gaps = differing(json.loads(record.read_text(encoding="utf-8")), json.loads(saved.read_text(encoding="utf-8")))
            if gaps:
                raise SystemExit(f"second skeleton: the run of {animal} differs from the saved table: " + "; ".join(gaps[:6]))
            print(f"second skeleton: what the run of {animal} left agrees with {saved.name}")
        return 0
    for animal in animals:
        if args.recount:
            read_again(animal, args)
        else:
            passed_down(animal, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
