"""Find how long a step an animal can take by how far its leg reaches, on living animals and then on Deinosuchus.

    build/env/.venv/bin/python -I tools/bones_far.py --bird pcbi.1008843.s006.zip --steps osim_analysis.zip

Bones V32 guessed an alligator's walk from the other alligators'. The guess
sometimes asks for a longer stride than the leg can take. Here
`tools/bones/far.py` finds the longest it can, and it is asked how that
compares with the stride each living animal took, and whether a leg told a
stride cut to it comes out worse.

Then the base model of the crocodile line is put on an animal nobody
recorded. The alligator deposit has the hind leg of an alligator enlarged by
its authors to the size of Deinosuchus. It is walked at the height at which
the middle alligator stands and at the height of the largest, each with a
stride its leg reaches. No bone of it is a Deinosuchus's own.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_few as told
import bones_gator as gator
import bones_kin as related
import numpy as np
from bones import far, few, kin, legs, osim, simm
from bones.far import Bones
from bones.few import Few, Moment
from bones.kin import Relative
from bones.legs import ALLIGATOR
from bones.recorded import Asked, answered, each
from bones.simm import Array
from bones.sway import GRAVITY
from bones.table import differing, dump, named, tidy
from bones_few import Walk
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v33"
OUT = ROOT / "docs" / "bones" / "v33" / "far.json"
FILM = ROOT / "build" / "bones" / "v33" / "deinosuchus.npz"
# What a living alligator is told: the others' numbers with its size, the same with the stride cut to what its leg reaches, and with the longest it reaches whatever the others' is.
SIZED, CUT, FAR = "sized", "cut", "far"
WAYS = (SIZED, CUT, FAR)
# How high the enlarged animal's hip is: as the middle alligator's, as the largest one's, and where a line through them all puts one of its size.
LOW, HIGH, LINE = "low", "high", "line"
DRAWN = (LOW, HIGH)
ANIMAL, SCALED = "Deinosuchus", "Deinosuchus_TMM43632"
# Its stride is cut into so many moments, an even number so that the left foot can be half a stride behind the right.
MOMENTS = 68
# The heights at which the longest stride is found, as shares of the leg.
HEIGHTS = tuple(round(0.3 + 0.05 * n, 2) for n in range(14))
# A joint is at an end of its range within so many degrees.
END = 0.1
JOBS = 8
AGREES, WRITTEN = 6e-3, 4
# The other side of an animal, in the ground's axes and in a bone's own frame.
MIRROR = np.diag([1.0, 1.0, -1.0, 1.0])

ABOUT = {
    "units": "strides and heights as shares of the leg, from the hip by way of the knee and the ankle to the base of the toes; knees in the animal's own thighs; metres, kilograms and degrees where named",
    "living": "stride: the one the animal took, its middle step's. relatives: the middle one of the other alligators'. longest: the longest the leg reaches told only the other alligators' numbers and its size. longest_own: the same told its own other numbers. The bird is told its own only, both legs, and the middle one is given",
    "miss": "how far the stride by each way is from the one taken, as the size of the natural logarithm of one over the other: the middle one of the eight alligators, and for how many of them longest is nearer than relatives",
    "knee": "how far off the knee is with the foot on the ground, each of the eight alligators counted once. sized: as in docs/bones/v32. cut: the same but the stride no longer than longest. far: the stride longest. not_found: moments at which the leg does not reach",
    "curve": "the longest stride of the enlarged leg with its hip at each height, told the eight alligators' other numbers. No number: none of 0.3 legs or more",
    "deinosuchus": "hip: low, as the middle alligator's; high, as the largest one's; line, on a straight line through all eight over the length of the leg. longest: the longest stride it reaches. stride: that or the alligators' middle one, whichever is shorter."
    " whole: moments of 68 at which the leg reaches, in the air as well. uncut: the same with the alligators' stride. thigh: how far from plumb the thigh is halfway through the foot's time down, and how far that is outward. knee: how far it is bent then."
    " at_an_end: the largest share of the foot's time down any joint is at an end of its range. quickest: the most the knee moves about the hip from one moment to the next, in thighs. under: how far the lowest point of the foot goes below the ground while it is down",
    "recorded_thigh": "how far from plumb each living alligator's thigh is halfway through the foot's time down: the least and the most of 50 steps",
    "recorded_quickest": "the most the knee of the one alligator recorded with its swing moves about the hip in as long a part of its stride",
    "scales": "how many times the authors enlarged each part of the alligator",
    "stride_seconds": "how long the largest alligator's stride took, over the square root of its leg's length over gravity, and what that makes for the enlarged leg. Only the film's pace. How fast a Deinosuchus walked is not known",
    "not_measured": "a bone of Deinosuchus; how high it stood; how it walked",
}  # fmt: skip


@dataclass(frozen=True)
class Enlarged:
    """An animal the deposit has only as an alligator's leg enlarged."""

    bones: Bones
    reach: float
    weight: float
    scales: Mapping[str, float]
    shapes: Mapping[str, Array]


def fail(message: str) -> None:
    raise SystemExit(f"bones far: {message}")


def bones_of(walk: Walk) -> Bones:
    """A recorded animal's leg without its walk."""
    body = walk.body[0]
    return Bones(walk.leg, walk.model, body[:3, :3].T @ (walk.joints[0, 0] - body[:3, 3]), bird.BODY_AXES, walk.outward)


def enlarged(path: Path, ranges: Mapping[str, tuple[float, float]]) -> Enlarged:
    """The enlarged leg of the deposit, with the living alligators' ranges, and its bones and skin."""
    with zipfile.ZipFile(path) as archive:
        read = osim.read(archive.read(f"{gator.FOLDER}/osim/{SCALED}_hind_scaled.osim"))
        rows = csv.DictReader(io.StringIO(archive.read(f"{gator.FOLDER}/stride_gait.csv").decode("utf-8-sig")))
        weight = next(float(row["weight_kg"]) for row in rows if row["animal"] == SCALED)
        files = {name.rsplit("/", 1)[-1].lower(): name for name in archive.namelist() if name.startswith(f"{gator.FOLDER}/{gator.WHOLE_IN}/geometry/")}
        shapes: dict[str, Array] = {}
        scales: dict[str, float] = {}
        for kind, table in (("bone", gator.BONES), ("skin", gator.SKIN)):
            for body, wanted in table.items():
                sizes = {one.file.lower(): one.scale for one in read.drawn[body]}
                for file in wanted:
                    mesh = osim.read_mesh(archive.read(files[file.lower()]).decode("utf-8"), sizes[file.lower()])
                    shapes[f"{kind}.{body}.{file}.points"] = mesh.points
                    shapes[f"{kind}.{body}.{file}.faces"] = np.array([(face[0], face[n], face[n + 1]) for face in mesh.faces for n in range(1, len(face) - 1)], dtype=np.int64)
                    scales[body] = float(sizes[file.lower()][0])
    foot, toe = read.markers[gator.TOE]
    if foot != gator.FOOT:
        fail(f"the toe marker is on {foot}")
    thigh = legs.hanging(ALLIGATOR, read.model)
    model = osim.standing(osim.hung(read.model, gator.HIP, gator.BODY_AXES, thigh, gator.HIP_TURNS), gator.FOOT, toe, ALLIGATOR.ground, gator.TURNS)
    legs.fits(ALLIGATOR, model)
    legs.hangs(ALLIGATOR, model)
    world = simm.placed(read.model, dict.fromkeys(read.model.coordinates, 0.0))
    joints, stood = gator.places(world, toe), world[ALLIGATOR.body]
    socket = stood[:3, :3].T @ (joints[0] - stood[:3, 3])
    return Enlarged(Bones(ALLIGATOR, osim.ranged(model, ranges), socket, gator.BODY_AXES, 1.0), kin.reach(joints[None]), weight, scales, shapes)


def longest(job: tuple[Bones, Few, float]) -> float:
    return far.farthest(*job)


def missed(took: float, by: float) -> float:
    """How far one stride is from another, however long both are."""
    return abs(math.log(took / by))


def moment(numbers: Few, k: int, count: int) -> Moment:
    """How far through its time down or in the air a foot is that came down at the first of so many moments of a stride."""
    gone = k / count
    return Moment(True, gone / numbers.down) if gone < numbers.down else Moment(False, (gone - numbers.down) / (1.0 - numbers.down))


def heights(relatives: Sequence[Relative], long: float) -> dict[str, float]:
    """How high an animal's hip may be, as shares of its leg: as the middle relative's, as the largest one's and by its size."""
    largest = max(relatives, key=lambda one: one.reach)
    return {LOW: kin.guessed(relatives, long, sized=False).hip / long, HIGH: kin.middle(largest.walks).hip, LINE: kin.guessed(relatives, long).hip / long}


def strided(bones: Bones, numbers: Few, count: int, jobs: int) -> Array:
    """The rule's pose at every moment of a stride, as `recorded.lies` tells it. Not numbers where the leg does not reach."""
    asked = [Asked(bones.leg, bones.model, *far.stands(bones, numbers, moment(numbers, k, count)), leans=(told.LEAN,)) for k in range(count)]
    return np.array([one[told.LEAN] for one in each(answered, asked, jobs)])


def carried(animal: Enlarged, numbers: Few, rows: Array) -> dict[str, Array]:
    """Every bone of both legs and the body at every moment of a stride, with the hips kept over one place. The left leg is the right one's mirror half a stride later, and its bones are told for a mesh mirrored in its own frame."""
    bones, count, free = animal.bones, len(rows), legs.wide(animal.bones.model)
    level = np.eye(4)
    level[:3, :3] = few.level(numbers.tilt) @ bones.ways.T
    hip = np.array([0.0, numbers.hip, bones.outward * float(bones.ways[:, 2] @ bones.socket)])
    level[:3, 3] = hip - level[:3, :3] @ bones.socket
    names = [name for name in gator.BONES if name != ALLIGATOR.body]
    right = np.array([[level @ world[name] for name in names] for world in (simm.placed(free, dict(zip(ALLIGATOR.joints, (float(v) for v in row[12:]), strict=True)), ALLIGATOR.body) for row in rows)])
    left = MIRROR @ np.roll(right, -(count // 2), axis=0) @ MIRROR
    return {"body": level, "right": right, "left": left, "gone": numbers.stride * np.arange(count) / count}


def under(animal: Enlarged, right: Array, down: NDArray[np.bool_]) -> float:
    """How far the lowest point of the foot's bones goes below the ground at a moment it stands on it."""
    names = [name for name in gator.BONES if name != ALLIGATOR.body]
    points = np.concatenate([animal.shapes[f"bone.{gator.FOOT}.{file}.points"] for file in gator.BONES[gator.FOOT]])
    lowest = [float(simm.moved(points, world[names.index(gator.FOOT)])[:, 1].min()) for world in right[down]]
    return -min(lowest)


def quickest(joints: Array, goes_round: bool) -> float:
    """The most the knee moves about the hip between neighbouring moments, in thighs."""
    thigh = joints[:, 1] - joints[:, 0]
    steps = np.linalg.norm((np.roll(thigh, -1, axis=0) - thigh)[: None if goes_round else -1], axis=1)
    return float(np.nanmax(steps) / np.linalg.norm(thigh[0]))


def plumb(thigh: Array) -> tuple[float, float]:
    """How many degrees a thigh told along the ground's axes is from straight down, and how many of them outward."""
    return math.degrees(math.acos(min(max(-float(thigh[1]) / float(np.linalg.norm(thigh)), -1.0), 1.0))), math.degrees(math.atan2(float(thigh[2]), -float(thigh[1])))


def walked(animal: Enlarged, numbers: Few, count: int, jobs: int) -> tuple[dict[str, Any], dict[str, Array]]:
    """A whole stride of the enlarged leg: what it comes to, and where every bone is."""
    rows = strided(animal.bones, numbers, count, jobs)
    if not np.isfinite(rows).all():
        fail(f"the leg does not reach at every moment of a stride of {numbers.stride:.2f} m")
    down = np.array([moment(numbers, k, count).down for k in range(count)])
    joints, middle = rows[:, :12].reshape(count, 4, 3), int(down.sum()) // 2
    ranges = [animal.bones.model.coordinates[name] for name in ALLIGATOR.joints]
    ends = np.array([[min(at - one.low, one.high - at) < END for at, one in zip(row[12:], ranges, strict=True)] for row in rows[down]])
    from_plumb, outward = plumb(joints[middle, 1] - joints[middle, 0])
    placed = carried(animal, numbers, rows)
    return {
        "thigh": from_plumb, "thigh_out": outward, "knee": float(rows[middle, 12 + ALLIGATOR.joints.index(ALLIGATOR.knee)]),
        "at_an_end": float(ends.mean(axis=0).max()), "quickest": quickest(joints, True), "under_m": under(animal, placed["right"], down),
    }, {**placed, "down": np.stack([down, np.roll(down, -(count // 2))], axis=1)}  # fmt: skip


def living(relatives: Sequence[Relative], by_kin: Mapping[str, float], own: Mapping[str, float]) -> dict[str, Any]:
    """Every alligator's stride beside the others' and the longest its leg reaches."""
    out = {}
    for one in sorted(relatives, key=lambda one: one.reach):
        others = [other for other in relatives if other is not one]
        shares = kin.middle(one.walks)
        out[one.name] = {"leg_m": one.reach, "hip": shares.hip, "stride": shares.stride, "relatives": kin.guessed(others, 1.0, sized=False).stride, "longest": by_kin[one.name], "longest_own": own[one.name]}
    return out


def misses(animals: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """How far the relatives' stride and the longest are from the one taken, and for how many the longest is the nearer."""
    by = {way: [missed(one["stride"], one[way]) for one in animals.values()] for way in ("relatives", "longest", "longest_own")}
    return {**{way: float(np.median(row)) for way, row in by.items()}, "nearer": sum(a < b for a, b in zip(by["longest"], by["relatives"], strict=True))}


def sayings(walkers: Sequence[Walk], relatives: Sequence[Relative], by_kin: Mapping[str, float]) -> list[dict[str, Few]]:
    """What each step's leg is told by each way."""
    out = []
    for walk in walkers:
        long = kin.reach(walk.joints)
        sized, most = kin.guessed([one for one in relatives if one.name != walk.animal], long), by_kin[walk.animal] * long
        out.append({SIZED: sized, CUT: replace(sized, stride=min(sized.stride, most)), FAR: replace(sized, stride=most)})
    return out


def kneed(walkers: Sequence[Walk], relatives: Sequence[Relative], of: Sequence[tuple[int, str, int]], found: Sequence[Mapping[str, Array]]) -> dict[str, Any]:
    """How far off the knee is by each way, every animal counted once by its middle step."""
    rule, _, lost = related.knees(walkers, of, found)
    out = {}
    for way in WAYS:
        each_of = {one.name: float(np.median([rule[n, way] for n, walk in enumerate(walkers) if walk.animal == one.name])) for one in relatives}
        out[way] = {"knee": float(np.median(list(each_of.values()))), "animals": each_of, "not_found": sum(lost[n, way] for n in range(len(walkers)))}
    return out


def sought(relatives: Sequence[Relative], first: Mapping[str, Bones], birds: Sequence[Walk], animal: Enlarged, high: Mapping[str, float]) -> dict[tuple[str, str], tuple[Bones, Few, float]]:
    """Every longest stride that is looked for: of each living animal told its relatives' numbers and told its own, and of the enlarged leg with its hip at every height."""
    jobs: dict[tuple[str, str], tuple[Bones, Few, float]] = {}
    for one in relatives:
        jobs["kin", one.name] = (first[one.name], kin.guessed([other for other in relatives if other is not one], one.reach), one.reach)
        jobs["own", one.name] = (first[one.name], kin.middle(one.walks).times(one.reach), one.reach)
    for walk in birds:
        jobs["own", walk.name] = (bones_of(walk), walk.numbers, kin.reach(walk.joints))
    guess = kin.guessed(relatives, animal.reach)
    for kind, shares in (("curve", {f"{share:.2f}": share for share in HEIGHTS}), ("at", high)):
        for name, share in shares.items():
            jobs[kind, name] = (animal.bones, replace(guess, hip=share * animal.reach), animal.reach)
    return jobs


def told_birds(birds: Sequence[Walk], got: Mapping[tuple[str, str], float]) -> dict[str, dict[str, float]]:
    """Each of the bird's gaits, by the middle one of its two legs: how high its hip is, the stride it took and the longest its leg reaches."""
    out = {}
    for gait in bird.GAITS:
        mine = [walk for walk in birds if walk.kind == f"tinamou.{gait}"]
        longs = [kin.reach(walk.joints) for walk in mine]
        rows = {
            "leg_m": longs, "hip": [walk.numbers.hip / long for walk, long in zip(mine, longs, strict=True)], "stride": [walk.numbers.stride / long for walk, long in zip(mine, longs, strict=True)],
            "longest_own": [got["own", walk.name] for walk in mine],
        }  # fmt: skip
        out[f"tinamou.{gait}"] = {name: float(np.median(row)) for name, row in rows.items()}
    return out


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bird", type=Path, required=True, help="the tinamou article's S1 Model File")
    parser.add_argument("--steps", type=Path, required=True, help="osim_analysis.zip of the alligator deposit")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the enlarged animal's poses are written for the picture tool")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many moments are asked at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    birds = told.birds(bird.opened(args.bird))
    steps, whole, _ = gator.opened(args.steps)
    gaits = told.gaited(args.steps)
    every = told.alligators(steps, whole, gaits)
    walkers, swung = [one for one in every if one.kind == "alligator"], next(one for one in every if one.kind != "alligator")
    relatives = related.related(walkers)
    first = {one.name: bones_of(next(walk for walk in walkers if walk.animal == one.name)) for one in relatives}
    animal = enlarged(args.steps, gator.ranges(steps, ANIMAL))
    long = animal.reach
    guess = kin.guessed(relatives, long)
    high = heights(relatives, long)

    jobs = sought(relatives, first, birds, animal, high)
    got = dict(zip(jobs, each(longest, list(jobs.values()), args.jobs), strict=True))

    by_kin = {one.name: got["kin", one.name] for one in relatives}
    asked, of = related.asked(walkers, sayings(walkers, relatives, by_kin))
    knees = kneed(walkers, relatives, of, each(answered, asked, args.jobs))
    animals = living(relatives, by_kin, {one.name: got["own", one.name] for one in relatives})

    lifted = swung.numbers.times(1.0 / kin.reach(swung.joints))
    stands: dict[str, Any] = {}
    film: dict[str, Array] = {**animal.shapes, "bodies": np.array(list(gator.BONES))}
    for way, share in high.items():
        numbers = replace(guess, hip=share * long, stride=min(guess.stride, got["at", way] * long), lift=lifted.lift * long, out=lifted.out * long)
        uncut = strided(animal.bones, replace(numbers, stride=guess.stride), MOMENTS, args.jobs)
        stands[way] = {"hip": share, "hip_m": share * long, "longest": got["at", way], "stride": numbers.stride / long, "stride_m": numbers.stride, "uncut": int(np.isfinite(uncut).all(axis=1).sum())}
        if way in DRAWN:
            said, placed = walked(animal, numbers, MOMENTS, args.jobs)
            stands[way] |= said
            film |= {f"{way}.{name}": item for name, item in placed.items()}
    largest = max(relatives, key=lambda one: one.reach)
    paced = float(np.median([gaits[walk.name.rsplit(".", 1)[1]][0] for walk in walkers if walk.animal == largest.name])) / math.sqrt(largest.reach / GRAVITY)
    thighs = [plumb((walk.joints[len(walk.joints) // 2, 1] - walk.joints[len(walk.joints) // 2, 0]) @ walk.axes)[0] for walk in walkers]
    miss = misses(animals)
    result: dict[str, Any] = {
        "living": {
            **animals,
            **told_birds(birds, got),
        },
        "miss": miss,
        "knee": knees,
        "curve": {f"{share:.2f}": related.reached(got["curve", f"{share:.2f}"]) for share in HEIGHTS},
        "deinosuchus": {"leg_m": long, "weight_kg": animal.weight, "scales": dict(animal.scales), "relatives_stride": guess.stride / long, "moments": MOMENTS, **stands},
        "recorded_thigh": {"least": min(thighs), "most": max(thighs)},
        "recorded_quickest": quickest(swung.joints @ swung.axes, False) * swung.stride / MOMENTS,
        "stride_seconds": {"largest": paced, "made": paced * math.sqrt(long / GRAVITY)},
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": {"bird": bird.SOURCE, "alligator": gator.SOURCE}, **tidy(result, WRITTEN)}
    line = (
        f"bones far: told the others' and cut to what its leg reaches, an alligator's knee is {knees[CUT]['knee']:.2f} thighs off, {knees[SIZED]['knee']:.2f} uncut; the longest stride is {miss['longest']:.2f} from the one taken, the others' {miss['relatives']:.2f}"
        f"; {ANIMAL} walks with its hip at {high[LOW]:.2f} and {high[HIGH]:.2f} of its leg, strides {stands[LOW]['stride_m']:.2f} and {stands[HIGH]['stride_m']:.2f} m, and at {high[LINE]:.2f} no more than {stands[LINE]['stride_m']:.2f}"
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.film, **film)  # type: ignore[arg-type]
    print(line)


if __name__ == "__main__":
    main()
