"""Carry the lifted foot of the walking Tyrannosaurus past the one it stands on, and say how living animals carry theirs.

    python tools/bones_pass.py --leg "Hutchinson Trex SIMM 2005-2013.zip" --bird pcbi.1008843.s006.zip --steps osim_analysis.zip
    python tools/bones_pass.py --leg ... --bird ... --steps ... --verify

On the walk of Bones V24 a foot is lifted 15 cm and goes straight ahead, and
with each leg 12 cm farther out than the scanned hips have it the skins of the
two feet pass through each other in 33 frames of a stride's 157.

First the feet of three living animals are followed: a tinamou walking and one
running, and an alligator walking. For each time a foot was in the air it is
told how high it went and how far out of its straight way.

Then the Tyrannosaurus is walked with its foot lifted by one of several heights
and carried out by one of several distances, and the frames in which its feet's
skins meet are counted. Out of those that never do, the way that is least
longer than the one it goes now is taken, with one step of the search to spare,
and the walk is made whole with it: the footprints, the pace, where the weight
is carried and the height of the pelvis stay as they were. Another is made with
the highest lift that was asked and the little it then has to go out, which is
nearer to how the living animals lift theirs.

Both are held against the one they come from: whether the feet and the legs'
skins meet, whether a knee is in the belly, how far the bones come out, whether
bones cross, how fast the joints turn, and where the ground has to press.

It reads what `tools/bones_fall.py`, `tools/bones_room.py`,
`tools/bones_round.py` and `tools/bones_skin_read.py` wrote under `build/`, and
changes none of it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_balance
import bones_bird as bird
import bones_clear
import bones_fall as fell
import bones_fall_skin as last
import bones_gator as gator
import bones_go_over as go
import bones_hip_walk
import bones_let_out as let_out
import bones_new_walk as before
import bones_room as room
import bones_round as shaped
import bones_skin as worn
import bones_step
import bones_sway
import numpy as np
from bones import clear, skin, swing, walks
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from bones_balance import Scales
from bones_fall import Feet
from bones_hip_walk import each
from bones_stand import joints

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v28"
DOCS = ROOT / "docs" / "bones"
OUT = DOCS / "v28" / "pass.json"
FILM = ROOT / "build" / "bones" / "v28" / "pass.npz"
FELL, SKINNED = DOCS / "v24" / "fall.json", DOCS / "v25" / "fall_skin.json"
WAS, NOW, HIGH = "straight", "passes", "higher"
# The walk the foot is carried otherwise on, by the name Bones V24 gives it.
IN_USE = walks.KEEPS_GOING
PACE = fell.WALKS[IN_USE.name]
# How high and how far out of its straight way the foot is carried, in metres, each height with each distance.
LIFTS, OUTS = (bones_step.CLEAR, 0.3, 0.45, 0.6), (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
# How finely the least distance is then looked for, and every which frame is asked how far each bone is out of the skin. All else is asked of all of them.
FINE, EVERY = 0.02, 3
CASES = last.CASES
JOBS = 8
AGREES = 1e-4
# Which of the counts of one frame is of the feet: the first is of the whole leg.
FEET = 1 + list(worn.GROUPS).index("feet")
WRITTEN = 6

ABOUT = {
    "units": "metres, seconds, degrees a second, and shares between nothing and one. lift and out are how high and how far out of its straight way a foot goes, in metres for the Tyrannosaurus and in hip heights where it says so",
    "living": "each time a foot was in the air, by animal, gait and side. hip_height_m is how high the hip is over where the foot is while it is down, on the average. lift and out are in hip heights: the highest, and the farthest from"
    " the line from where the foot left the ground to where it came down, less than nothing being inward, toward the other foot. at is what share of the way it had made there. whole says whether the foot was seen both to leave the ground and to"
    " come down. The place followed is the base of the bird's toes and the marker on the alligator's foot",
    "searched": "in how many frames of the stride with a foot up the two legs' skins pass through each other for each lift and each distance out, with each leg as far out as the skin's own hips. Null is a way the leg does"
    " not reach. least_m is the least distance from which on they never do, to within fine_m",
    "chosen": f"of the ways that clear, the one least longer than the way the foot goes now, with fine_m to spare. in_hip_heights is that of every walk, beside the living animals'. {HIGH} is the highest lift that clears at all, with as much to spare",
    "walks": f"{WAS}: the walk of Bones V24 with the longer step, which was solved again and is where that study saved it to within off_m. {NOW}: the same with its feet carried the chosen way. {HIGH}: the same with them lifted as high as was asked. quickest, joints and felt are as Bones V24's table tells"
    " them. crossing: in how many of the stride's frames a bone passes through a bone of the other leg or of the pelvis",
    "skin": "the adult's skin with the belly drawn in, of Bones V27, on every walk over one stride. meets: in how many frames one leg's skin passes through the other's, with the hips as scanned and with each leg set out as far as the skin's own hips."
    " sunk: in how many a leg's skin below the thigh is in the body's, how much of it and how deep, as Bones V26 told it. bones: how much of each bone is outside the skin and how far out of it at the most, every third frame being asked, with the legs set out",
    "not": "how a Tyrannosaurus lifted its feet. No track shows it, and none of the three living animals is large. Its toes are not folded while they are lifted: the model has one toe of three, and the skin's toes are one piece",
}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--leg", type=Path, required=True, help="the archive of the leg model")
    parser.add_argument("--bird", type=Path, required=True, help="the tinamou's S1 Model File")
    parser.add_argument("--steps", type=Path, required=True, help="osim_analysis.zip of the alligator deposit")
    parser.add_argument("--shapes", type=Path, default=let_out.SHAPES, help="bones.npz from tools/bones_inventory.py --build")
    parser.add_argument("--adult", type=Path, default=worn.ADULT, help="the adult's skin and rig, from tools/bones_skin_read.py")
    parser.add_argument("--round", type=Path, default=shaped.ROUND, help="the rounded skin, from tools/bones_round.py")
    parser.add_argument("--mended", type=Path, default=room.MENDED, help="the skin with its belly drawn in, from tools/bones_room.py")
    parser.add_argument("--poses", type=Path, default=IN_USE.poses, help="the walks and the bones' shapes, from tools/bones_fall.py")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the new walks' poses and the skin's matrices are written")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many walks are solved at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def fail(message: str) -> None:
    raise SystemExit(f"bones pass: {message}")


def followed(hip: Array, foot: Array, down: np.ndarray, axes: Array, outward: float) -> list[dict[str, Any]]:
    """What is told of each swing of one living foot, from where its hip and its foot were in the ground's frame and which ways are ahead, up and to the right."""
    hip, foot = hip @ axes, foot @ axes
    height = float(hip[:, swing.UP].mean() - np.median(foot[down, swing.UP]))
    return [
        {"hip_height_m": height, "whole": one.whole, "lift": one.lift, "out": one.aside, "at": float(one.ahead[np.abs(one.out).argmax()])}
        for one in swing.swings(foot, down, height, outward)
    ]


def living(deposit: bird.Deposit, steps: Sequence[gator.Step], whole: gator.Step) -> dict[str, list[dict[str, Any]]]:
    """Every swing of the three living animals' feet."""
    out: dict[str, list[dict[str, Any]]] = {}
    for gait in bird.GAITS:
        for side, way in bird.SIDES.items():
            one = bird.case(deposit.read, *deposit.motions[gait], gait, side)
            out[f"tinamou.{gait}.{side}"] = followed(one.joints[:, 0], one.joints[:, 3], one.down, one.ground[0, :3, :3], way)
    down = np.arange(len(whole.times)) >= gator.in_the_air(whole, steps)
    out["alligator.walk.right"] = followed(whole.joints[:, 0], whole.joints[:, 3], down, whole.ground[0, :3, :3], 1.0)
    return out


def swung(w: Scales, drop: float, length: float, alone: float, height: float, order: Sequence[str], way: tuple[float, float]) -> Array | None:
    """Where every bone is in the frames of one stride with a foot in the air, with the foot lifted and carried out so far. None if the leg does not reach."""
    pace = replace(PACE, lift_m=way[0], out_m=way[1])
    asked, moves, kept = fell.planned(w, pace.step_m or length, pace, alone)
    asked = fell.carried(w, asked, fell.apart_s(pace), height)
    # Each pose is looked for from the one before, and the first from the animal standing still, as the walk itself begins.
    some = [asked[0], *(asked[k] for k in range(kept.start, kept.stop) if len(asked[k][1].down) == 1)]
    told, frames = bones_hip_walk.taken(w, some, moves, drop, {})
    return None if told["gave_out"] is not None else bones_hip_walk.posed(w, frames, order)["world"][1:]


def meets(asked: worn.Asked, out: float, walk: partial[Array | None], way: tuple[float, float]) -> int | None:
    """In how many of those frames one leg's skin passes through the other's with each leg set so far out."""
    worlds = walk(way)
    return None if worlds is None else sum(worn.through(asked, (world, out))[0] > 0 for world in worlds)


def chosen(least: Mapping[float, float | None], now: float, spare: float) -> dict[str, tuple[float, float]]:
    """Of the ways that clear, the one that is least longer than the way the foot goes now and the highest, each so much farther out to spare."""
    ways = [(lift, far) for lift, far in least.items() if far is not None]
    if not ways:
        fail("no way that was asked takes one foot past the other")
    kept = {NOW: min(ways, key=lambda way: math.hypot(way[0] - now, way[1])), HIGH: max(ways)}
    return {name: (lift, far + spare) for name, (lift, far) in kept.items()}


def skinned(asked: worn.Asked, parts: go.Parts, some: Sequence[tuple[Array, Array, bool]], out: float, jobs: int) -> tuple[dict[str, Any], list[int]]:
    """What the skin does on one stride, and frame by frame in how many places the feet's skins cross with the legs set out: some of its frames are the bones' matrices, those of the skin by case, and whether how far the bones come out is asked."""
    rows = worn.each(partial(dressed, asked, parts, out), some, jobs)
    whole = [row for row in rows if "far" in row]
    found = {
        "meets": {case: worn.counted([row["through"][case] for row in rows]) for case in CASES},
        "sunk": {case: go.told(np.array([row["sunk"][case] for row in rows])) for case in CASES},
        "bones": {bone: {"outside": float(max(row["outside"][bone] for row in whole)), "far_m": float(max(row["far"][bone] for row in whole))} for bone in asked.bones},
    }
    return found, [int(row["through"][CASES[1]][FEET]) for row in rows]


def dressed(asked: worn.Asked, parts: go.Parts, out: float, job: tuple[Array, Array, bool]) -> dict[str, Any]:
    """The same of one frame."""
    world, matrices, whole = job
    one = asked.hung
    found: dict[str, Any] = {
        "through": {case: worn.through(asked, (world, by)) for case, by in zip(CASES, (0.0, out), strict=True)},
        "sunk": {case: go.sunk(parts, skin.skinned(one.points, one.shares, moves)) for case, moves in zip(CASES, matrices, strict=True)},
    }
    return found | ({what: item for what, item in worn.measured(asked, (world, out)).items() if what in ("outside", "far")} if whole else {})


def crossed(shapes: Mapping[str, Any], film: Mapping[str, Any], worlds: Array, order: Sequence[str], jobs: int, who: let_out.Subject = let_out.REX) -> dict[str, int]:
    """In how many frames a bone of one leg passes through one of the other, and a bone of a leg through one of the pelvis."""
    parts, hips, _ = bones_clear.shaped(shapes, film, who.parts, who.pelvis)
    asked, hanging = bones_clear.pairs(who.parts), bones_clear.hung(list(hips), who.parts)
    done = each(bones_clear.measured, [(parts, hips, order, some, asked, hanging, who.pelvis) for some in np.array_split(worlds, min(len(worlds), jobs))], jobs)
    return {name: sum(int((np.asarray(some[key]).reshape(len(some[key]), -1) > 0).any(axis=1).sum()) for some in done) for name, key in (("legs", "crossing"), ("pelvis", f"{who.pelvis}.crossing"))}


def filmed(film: Mapping[str, Any], poses: Mapping[str, Any]) -> dict[str, Any]:
    """The new walks' poses, and the one's they come from, with all that a study reads beside them from the file of the walk in use."""
    names = [WAS, NOW, HIGH]
    held = {key: film[key] for key in film if key in ("segments", "pelvis", "rest", "bones", "bone_segment", "parts", "hips") or key.startswith("shape.")}
    out = {**held, "walks": np.array(names), **poses}
    return out | {"marked": np.array(clear.marked(out, names))}


def study(w: Scales, tables: Mapping[str, Any], film: Mapping[str, Any], one: worn.Hung, parts: go.Parts, shapes: Mapping[str, Any], jobs: int = 1, who: let_out.Subject = let_out.REX, feet: Feet = bones_sway.FEET) -> tuple[dict[str, Any], dict[str, Any]]:
    """The search, the walks it comes to and what they cost, and what the file of poses holds. `film` has the walk it comes from."""
    drop, length = float(tables["stood"]["own_height"]["drop_m"]), float(tables["walked"]["track"]["step_m"])
    alone, height = float(tables["fell"]["one_foot"]), float(tables["fell"]["height_m"])
    order = [str(name) for name in film["segments"]]
    asked, out = worn.ready(one, shapes), (one.hips[0] - one.hips[1]) / 2
    walk = partial(swung, w, drop, length, alone, height, order)
    met, least = swing.least_out(lambda ways: each(partial(meets, asked, out, walk), ways, jobs), LIFTS, OUTS, FINE)
    ways = {WAS: (PACE.lift_m, PACE.out_m), **chosen(least, PACE.lift_m, FINE)}
    hip = float(tables["stood"]["own_height"]["hip_height_m"])
    found: dict[str, Any] = {
        "searched": {"fine_m": FINE, "rows": [{"lift_m": at, "least_m": least[at], "meets": [[by, met[at][by]] for by in sorted(met[at])]} for at in met]},
        "chosen": {"lift_m": ways[NOW][0], "out_m": ways[NOW][1], "hip_height_m": hip, "in_hip_heights": {name: {"lift": lift / hip, "out": far / hip} for name, (lift, far) in ways.items()}},
        "walks": {},
        "skin": {},
    }

    paces = {name: replace(PACE, lift_m=lift, out_m=far) for name, (lift, far) in ways.items()}
    solved = dict(zip(paces, each(fell.walked, [(w, drop, length, pace, alone, height, order) for pace in paces.values()], jobs), strict=True))
    if any(told["gave_out"] is not None for told, _ in solved.values()):
        fail("the leg does not reach in the whole walk")
    poses = filmed(film, {f"{name}.{key}": item for name, (_, pose) in solved.items() for key, item in pose.items()})
    off = float(np.abs(poses[f"{WAS}.world"] - film[f"{IN_USE.name}.world"]).max())
    if off > fell.SAME:
        fail(f"the walk it comes from is not walked as it was saved: a bone is {off:.2g} m away")
    shown: dict[str, Any] = {"out": np.array(out)}
    for name, pace in paces.items():
        span = slice(*(int(k) for k in poses[f"{name}.stride"]))
        worlds = poses[f"{name}.world"][span]
        told = fell.summed(solved[name][0], poses, name, pace, feet)
        found["walks"][name] = {key: told[key] for key in ("asked", "found", "off_target_m", "quickest", "joints", "felt")} | {"lift_m": pace.lift_m, "out_m": pace.out_m, "crossing": crossed(shapes, film, worlds, order, jobs, who)}
        moves = [np.array([one.carried(world, by) for by in (0.0, out)]) for world in worlds]
        found["skin"][name], shown[f"{name}.feet"] = skinned(asked, parts, [(world, both, k % EVERY == 0) for k, (world, both) in enumerate(zip(worlds, moves, strict=True))], out, jobs)
        shown[f"{name}.carried"] = np.array([one.carried(world, out) for world in poses[f"{name}.world"]])
    found["walks"][WAS]["off_m"] = off
    return found, poses | shown


def steady(told: Any) -> Any:
    """A table without what is not the same from one run or one machine to the next."""
    walked = {name: {key: item for key, item in one.items() if key != "off_m"} for name, one in told["walks"].items()}
    return bones_hip_walk.quiet({**told, "walks": walked, "source": {key: item for key, item in told["source"].items() if key != "poses_sha256"}})


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    source = json.loads(let_out.FOUND.read_text(encoding="utf-8"))["sources"]["leg"]
    paths = {"stood": let_out.STOOD, "walked": let_out.WALKED, "joined": let_out.JOINED, "fell": FELL, "room": room.OUT}
    tables = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    adult, done, film, mended, shapes = (walks.held(path) for path in (args.adult, args.round, args.poses, args.mended, args.shapes))
    mark = clear.marked(film, [str(name) for name in film["walks"]])
    if mark != str(film["marked"]) or any(mark != str(other) for other in (tables["fell"]["source"]["poses_sha256"], tables["room"]["source"]["poses_sha256"], mended["marked"])):
        fail("the poses are not the ones the saved tables and the mended skin were made from")
    if any(str(held["study_sha256"]) != tables["room"]["source"]["adult"]["sha256"] for held in (adult, done, mended)):
        fail("the skin is not the one Bones V27 mended")
    model = bones_hip_walk.shaped(joints(args.leg, source), float(tables["joined"]["both"]["hip_centres_apart"]["carried"]), True)
    w = let_out.readied(bones_balance.scales(model), let_out.leaned(model, {}, let_out.REX.leg)[let_out.OWN])
    one = replace(before.rounded(worn.hung(adult, film, film, go.NAMES[go.WAS]), done), points=mended["points"])
    begins = float(adult["heads"][[str(name) for name in adult["bones"]].index(go.TAIL), go.AHEAD])
    steps, whole, _ = gator.opened(args.steps)
    found, poses = study(w, tables, film, one, go.parted(one, begins), {**film, **shapes}, args.jobs)
    marks = {"leg": {key: source[key] for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")}, "bird": bird.SOURCE, "alligator": gator.SOURCE, "adult": tables["room"]["source"]["adult"]}
    table = {"about": ABOUT, "version": VERSION, "source": {**marks, "tables": {name: told["version"] for name, told in tables.items()}, "poses_sha256": str(poses["marked"])}, **tidy({"living": living(bird.opened(args.bird), steps, whole), **found}, WRITTEN)}
    was, now = (found["skin"][name]["meets"]["set_out"] for name in (WAS, NOW))
    said = "bones pass: the feet met in {} of {} frames and now meet in {}, with the foot lifted {:.0f} cm and carried {:.0f} cm out".format(was["feet"], len(poses[f"{WAS}.world"][slice(*poses[f"{WAS}.stride"])]), now["feet"], 100 * found["chosen"]["lift_m"], 100 * found["chosen"]["out_m"])
    if args.verify:
        gap = differing(steady(json.loads(args.out.read_text(encoding="utf-8"))), steady(json.loads(dump(table))), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{said} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.film, **poses)
    print(said)


if __name__ == "__main__":
    main()
