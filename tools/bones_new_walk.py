"""Take the adult's skin and tail over to the walk with the leg let out at the hip, and say what that changes.

    python tools/bones_new_walk.py            # write the table and the arrays for the picture tool
    python tools/bones_new_walk.py --verify   # fail unless the saved table is what is found

`tools/bones_let_out.py` found that the published leg bones walk with far
fewer of their frames through the pubis if the leg is let out at the hip.
That was asked of the bones alone. The skin, its rounding and the weight of
the tail were all asked on the walk as it was, so here they are asked again
on the new one, by the same code and beside the old one:

- how much of each bone lies outside the rounded skin, how far, and in how
  many frames one leg's skin passes through the other's, with the legs as the
  scanned hip sets them and set out as far as the skin's own hips are;
- how far each leg has to be set out before the skins no longer meet;
- how wide the animal is across the knees;
- how far a swing of the tail takes the animal's weight, and what stops it.

The old walk's answers for the rounded skin and for the tail are saved
already. The first are found again here and have to come out the same.

It reads the walks of Bones V11 and V21, the adult that
`tools/bones_skin_read.py` read, the skin `tools/bones_round.py` rounded and
the tail's bones, all under `build/`, and changes none of them.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_round as shaped
import bones_skin as worn
import bones_tail_weight as tailed
import numpy as np
from bones import clear, rounding, skin, walks
from bones.simm import Array
from bones.table import differing, dump, named, tidy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v22"
ROUNDED = ROOT / "docs" / "bones" / "v18" / "round.json"
WEIGHED = ROOT / "docs" / "bones" / "v15" / "weight.json"
OUT = ROOT / "docs" / "bones" / "v22" / "new_walk.json"
CARRIED = ROOT / "build" / "bones" / "v22" / "carried.npz"

# The walks this study was made on. The one it moved the animal over to has been left since: `tools/bones/walks.py` says for which.
WALKS = {"before": walks.UPRIGHT, "now": walks.LET_OUT}
RIGHT = worn.RIGHT
# How far each leg is set out when it is asked from where on the two skins no longer meet, in metres.
SET_OUT = (*(round(0.02 * k, 2) for k in range(11)), 0.25, 0.3, 0.35, 0.4)
# The skin these carriers hold most of is the knee's.
KNEE = ("knee", "shin")
# Two ways to the rounded skin may differ by no more than this, in metres.
SAME = 1e-9
# What of a swing of the tail is told.
TOLD = ("right", "left", "up", "down")

ABOUT = {
    "units": "metres, cubic metres, degrees, and shares between nothing and one",
    "walks": "the walk the studies were made on until now, and the one they go over to: the study each comes from, the name it has there, and how far the pelvis is"
    " carried from side to side. The feet, the step, the width of the hips and the frames are the same in both",
    "skin": "the adult's, rounded as Bones V18 rounded it, laid once on the published bones hanging straight; both walks move the one skin",
    "cases": "as_scanned has the legs where the walk has them. set_out has each as far out as the rig's own hips are, with the thigh bones out of their sockets, which"
    " is a test of the skin and not a pose. outside, through, sole and volume are as Bones V16's table tells them",
    "apart": "as the legs are set farther out, that much for each leg, in how many of every sixth frame one leg's skin passes through the other's: any part of it, and like"
    " with like; clear is the first setting with none, asked of every frame",
    "knees": "how wide the animal is across the skin of its two knees and shanks, the least, the middle one and the most over the walk, with the legs as scanned; wider is by how much the second walk has them wider at one frame, the same three",
    "farther": "how far any point of the skin is from where the walk as it was has it, by the carrier that holds the point most: the middle one of each frame's farthest, and the most",
    "tail": "of a tail of middling weight swung as far as Bones V15 swings it, each joint by the same share of its mean limit: how far round it goes and what stops it, and how"
    " far the animal's weight has gone where it goes farthest, forward, up and to the right; what one foot would need; and how far ahead of the feet the weight falls with no tail",
    "not_measured": "the skin of a leg against the belly or the tail; the tail against the legs in any frame but the first; whether the animal walked so, which nothing here can say",
}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--adult", type=Path, default=worn.ADULT, help="the adult's skin and rig, from tools/bones_skin_read.py")
    parser.add_argument("--round", type=Path, default=shaped.ROUND, help="the rounded skin, from tools/bones_round.py")
    parser.add_argument("--rounded", type=Path, default=ROUNDED, help="the rounding study's table, whose walk the old one here has to agree with")
    parser.add_argument("--weighed", type=Path, default=WEIGHED, help="the tail weight study's table, which this one's tail is set beside")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--carried", type=Path, default=CARRIED, help="where the skin's matrices are written for the picture tool")
    parser.add_argument("--jobs", type=int, default=worn.JOBS, help="how many frames are measured at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def rounded(one: worn.Hung, done: Mapping[str, Any]) -> worn.Hung:
    """The hung skin with its corners rounded as the rounding study rounded them, each new point held as the old ones round it are."""
    net = rounding.after(rounding.whole(one.points, one.faces, one.shares, done["free"], float(done["tip"])), int(done["rounds"]))
    if len(net.points) != len(done["points"]) or not np.array_equal(net.faces, done["faces"]) or float(np.abs(net.points - done["points"]).max()) > SAME:
        raise SystemExit("bones new walk: rounded again, the skin is not the one the rounding study measured")
    return replace(one, points=net.points, shares=net.values, faces=net.faces)


def one_skin(adult: Mapping[str, Any], films: Mapping[str, Mapping[str, Any]], shapes: Mapping[str, Any], names: Mapping[str, str]) -> worn.Hung:
    """The adult's skin laid on the published bones, which has to come to the same whichever walk's file is asked."""
    first, second = (worn.hung(adult, films[key], shapes, names[key]) for key in WALKS)
    if first.order != second.order or any(not np.array_equal(first.onto[name], second.onto[name]) for name in first.onto):
        raise SystemExit("bones new walk: the skin lies otherwise on the bones of the one walk than on those of the other")
    return first


def across(one: worn.Hung, worlds: Array, out: float) -> Array:
    """How wide the animal is across the skin of its knees and shanks, frame by frame, with each leg set so far out."""
    most = one.shares.argmax(axis=1)
    knees = {side: np.isin(most, [worn.CARRIERS.index(f"{part}.{side}") for part in KNEE]) for side in worn.SIDES}
    held = {side: (one.points[which], one.shares[which]) for side, which in knees.items()}
    wide = []
    for world in worlds:
        carried = one.carried(world, out)
        wide.append(float(skin.skinned(*held["R"], carried)[:, RIGHT].max() - skin.skinned(*held["L"], carried)[:, RIGHT].min()))
    return np.array(wide)


def farther(one: worn.Hung, before: Array, now: Array) -> dict[str, list[float]]:
    """How far the skin is from where it was, by the carrier that holds each point most: the middle one of the frames' farthest, and the most."""
    most = one.shares.argmax(axis=1)
    rows = []
    for was, being in zip(before, now, strict=True):
        away = np.linalg.norm(skin.skinned(one.points, one.shares, one.carried(being)) - skin.skinned(one.points, one.shares, one.carried(was)), axis=1)
        rows.append([float(away[most == k].max(initial=0.0)) for k in range(len(worn.CARRIERS))])
    return {name: [float(np.median(row)), float(np.max(row))] for name, row in zip(worn.CARRIERS, np.array(rows).T, strict=True)}


def parted(asked: worn.Asked, worlds: Array, jobs: int) -> dict[str, Any]:
    """In how many frames the legs' skins meet as the legs are set farther out, and the first setting at which they do in none."""
    some = list(range(0, len(worlds), worn.EVERY))
    counts = worn.each(partial(worn.through, asked), [(worlds[k], by) for by in SET_OUT for k in some], jobs)
    rows = [[by, *worn.counted(counts[k * len(some) : (k + 1) * len(some)]).values()] for k, by in enumerate(SET_OUT)]
    clean = next((row[0] for row in rows if row[1] == 0), None)
    if clean is None:
        raise SystemExit("bones new walk: the legs' skin passes through itself however far the legs are set out")
    every = worn.counted(worn.each(partial(worn.through, asked), [(world, clean) for world in worlds], jobs))
    return {"of_frames": len(some), "rows": rows, "clear": {"each_leg_out_m": clean, "frames": len(worlds), **every}}


def study(one: worn.Hung, films: Mapping[str, Mapping[str, Any]], shapes: Mapping[str, Any], names: Mapping[str, str], jobs: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the skin comes to on both walks, and the arrays the picture tool draws from."""
    asked = worn.ready(one, shapes)
    out = (one.hips[0] - one.hips[1]) / 2
    worlds = {key: np.asarray(films[key][f"{names[key]}.world"], dtype=np.float64) for key in WALKS}
    cases: dict[str, Any] = {}
    series: dict[str, Any] = {}
    knees: dict[str, list[float]] = {}
    for case, by in (("as_scanned", 0.0), ("set_out", out)):
        cases[case] = {}
        for key, there in worlds.items():
            found = worn.each(partial(worn.measured, asked), [(world, by) for world in there], jobs)
            down = np.asarray(films[key][f"{names[key]}.down"], dtype=bool)
            cases[case][key] = worn.summed(asked, worn.straight(films[key], names[key]), found, down, by)
            series[f"{key}.{case}.carried"] = np.array([one.carried(world, by) for world in there])
            series[f"{key}.{case}.through"] = np.array([row["through"] for row in found])
            wide = series[f"{key}.{case}.knees"] = across(one, there, by)
            if case == "as_scanned":
                knees[key] = spread(wide)
    table = {
        "skin": {"points": len(one.points), "triangles": len(one.faces)},
        "hips": {"rig_m": one.hips[0], "bones_m": one.hips[1], "each_leg_out_m": out},
        "cases": cases,
        "apart": {"columns": ["each_leg_out_m", "any", *worn.GROUPS], **{key: parted(asked, there, jobs) for key, there in worlds.items()}},
        "knees": {**knees, "wider": spread(series["now.as_scanned.knees"] - series["before.as_scanned.knees"])},
        "farther": {"columns": ["middle_m", "most_m"], **farther(one, worlds["before"], worlds["now"])},
    }
    return table, series | {"out": np.array(out), **{f"faces.leg.{side}": asked.faces[f"leg.{side}"] for side in worn.SIDES}}


def spread(row: np.ndarray) -> list[float]:
    """The least, the middle one and the most."""
    return [float(np.min(row)), float(np.median(row)), float(np.max(row))]


def swung(found: Mapping[str, Any]) -> dict[str, Any]:
    """What is told here of the tail weight study's answer."""
    ways = {}
    for name in TOLD:
        row = found["ways"][name][tailed.MAIN]
        ways[name] = {"stopped_by": row["stopped"]["by"], "turned_deg": row["stopped"]["turned_deg"], "weight_moved_m": row["farthest"]["weight_moved_m"][tailed.TAIL], "meets_a_leg": row["leg"] is not None}
    return {
        "weight": found["animal"]["weight"],
        "inside_m": found["animal"]["inside_m"],
        "ways": ways,
        "one_foot": {"needs_m": found["one_foot"][0]["needs_m"], **{side: found["one_foot"][0][side][tailed.TAIL] for side in ("right", "left")}},
        "no_tail_ahead_of_feet_m": found["no_tail"][tailed.TAIL]["ahead_of_feet_m"],
    }


def tail_on(now: walks.Walk, told: Mapping[str, Any]) -> dict[str, Any]:
    """The tail weight study asked again of an animal that stands as the first frame of a walk has it."""
    tables, tail, own = tailed.handed(tailed.arguments([]))
    # Where the scan of the hips and tail lies in the pelvis is the old walk's file's to say. It is one pelvis, whichever way the legs under it go.
    film = walks.held(now.poses) | {"scan_to_pelvis": walks.held(WALKS["before"].poses)["scan_to_pelvis"]}
    animal = tailed.standing(film, walks.held(now.shapes), tables["weighed"], tables["walked"], now.name)
    # Of the old walk's table only how far the pelvis is carried is another's here: the feet are where they were.
    case = tables["walked"]["cases"][tailed.CASE] | {"carried_m": told["carried_m"]}
    walked = tables["walked"] | {"cases": {tailed.CASE: case}}
    return swung(tailed.study(animal, tail, own, tables["swung"], walked))


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    before, weighed = (json.loads(path.read_text(encoding="utf-8")) for path in (args.rounded, args.weighed))
    walked, let_out = (json.loads(walk.table.read_text(encoding="utf-8")) for walk in WALKS.values())
    adult, done = walks.held(args.adult), walks.held(args.round)
    films = {key: walks.held(walk.poses) for key, walk in WALKS.items()}
    shapes = walks.held(WALKS["now"].shapes)
    names = {key: walk.name for key, walk in WALKS.items()}
    marks = {key: clear.marked(film, [str(name) for name in film["walks"]]) for key, film in films.items()}
    why = walks.unlike(films["now"], shapes) or walks.unlike(films["before"], walks.held(WALKS["before"].shapes))
    if why:
        raise SystemExit(f"bones new walk: {why}")
    differs = walks.apart(films["before"], films["now"], list(names.values()))
    if differs:
        raise SystemExit(f"bones new walk: the two walks do not share {differs}")
    if marks["now"] != let_out["source"]["poses_sha256"] or marks["before"] != before["source"]["poses"]["sha256_of_matrices"] or marks["before"] != str(done["marked"]):
        raise SystemExit("bones new walk: the poses are not the ones the saved tables were made from")
    if str(adult["study_sha256"]) != before["source"]["adult"]["sha256"] or str(done["study_sha256"]) != str(adult["study_sha256"]):
        raise SystemExit("bones new walk: the skin is not the one the rounding study rounded")
    carried = {"before": walked["cases"][worn.CASE]["carried_m"], "now": let_out["walks"][WALKS["now"].name]["carried_m"]}
    with ProcessPoolExecutor(max_workers=1) as beside:
        tail = beside.submit(tail_on, WALKS["now"], let_out["walks"][WALKS["now"].name])
        one = rounded(one_skin(adult, films, shapes, names), done)
        found, series = study(one, films, shapes, names, args.jobs)
        found["tail"] = {"before": swung(weighed), "now": tail.result()}
    gap = differing(before["walk"]["after"], json.loads(dump(tidy(found["cases"]["set_out"]["before"], worn.WRITTEN))), within=worn.AGREES)
    if gap:
        raise SystemExit(f"bones new walk: on the walk as it was the skin is not found as the rounding study found it: {gap}")
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {
            **{key: before["source"][key] for key in ("leg", "adult")},
            "tables": {"walked": walked["version"], "let_out": let_out["version"], "rounded": before["version"], "weighed": weighed["version"]},
        },
        "walks": {
            key: {"said": walk.said, "study": walk.study, "name": walk.name, "from": named(walk.poses, ROOT), "sha256_of_matrices": marks[key], "carried_m": carried[key]} for key, walk in WALKS.items()
        },
        **tidy(found, worn.WRITTEN),
    }
    scanned = found["cases"]["as_scanned"]
    said = (
        "bones new walk: with the hips as scanned the legs' skins meet at the thighs in {before[thighs]} frames and now in {now[thighs]}, at the shanks in {before[shanks]}"
        " and now in {now[shanks]}, and at the feet in {before[feet]} and now in {now[feet]}, of {before[frames]}"
    ).format(**{key: scanned[key]["through"] for key in WALKS})
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=worn.AGREES)
        if gap:
            raise SystemExit(f"bones new walk: the saved table is not what was found: {gap}")
        print(said + f" · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.carried.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.carried, **series, marked=np.array([marks[key] for key in WALKS]), study_sha256=adult["study_sha256"])
    print(said)


if __name__ == "__main__":
    main()
