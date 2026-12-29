"""Round the walking adult's skin on a copy, and say what that takes from its shape and whether the bones still fit.

    python tools/bones_round.py            # write the table and the rounded skin for the picture tool
    python tools/bones_round.py --verify   # fail unless the saved table is what is found

The adult's skin is made of large triangles on the body, tail and legs, and
up close its outline shows them, most of all along the belly. Here the skin
that `tools/bones_skin.py` hung on the published leg bones is rounded by two
rounds of Loop's subdivision, everywhere but on the head and jaw, whose
triangles are small already. Sharp tips, which that scheme would shorten,
stay where they are.

Rounding draws a skin in. So it is asked how far the belly's lowest line has
moved, how far any point has, and how much less the skin holds; and then, at
every frame of the walk that was filmed, how much of each bone lies outside
the skin and whether one leg's skin passes through the other's, by the same
code that asked it of the skin as it was.

It reads what `tools/bones_skin_read.py` wrote of the adult, the walk's poses
and the bones' shapes, all under `build/`, and the skin study's table. It
changes none of them.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_skin as worn
import numpy as np
from bones import clear, rounding, skin
from bones.simm import Array
from bones.table import differing, dump, named, tidy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v18"
SKINNED = ROOT / "docs" / "bones" / "v16" / "skin.json"
OUT = ROOT / "docs" / "bones" / "v18" / "round.json"
ROUND = ROOT / "build" / "bones" / "v18" / "round.npz"

ROUNDS = 2
# A point that these bones of the rig hold by half or more is not rounded.
HELD = ("DEF-head", "DEF-jaw")
# A point with less than this about it, in degrees, is a tip. Any number from 175 to 200 finds the same ones.
TIP = 180.0
# The belly is the skin the body holds that faces down, as near the animal's middle as this and between the hips and the neck, in metres.
MIDDLE, DOWN, NECK = 0.45, -0.5, "DEF-neck.01"
SLAB = 0.05
BENT = (15.0, 30.0)
FORWARD, UP, RIGHT = 0, 1, 2
CASE = "set_out"

ABOUT = {
    "units": "metres, cubic metres, degrees, and shares between nothing and one",
    "made": "how the skin was rounded: how many rounds, which bones' skin was left alone, below what angle about it a point is a tip and which bones the tips"
    " are on; then its points and triangles before and after, and how many of the first triangles were cut in four",
    "belly": "the triangles held by the body that face down, within 0.45 m of the middle and between the hips and the neck: how long the middle one of their sides is,"
    " and the share of all their sides' length at which the skin bends by more than 15 and more than 30 degrees, standing at rest and at its most over every sixth frame of the walk",
    "skin": "the same shares for the whole skin at rest",
    "line": "the belly's lowest line at rest, asked every 5 cm along the animal: how far it went up, the middle one and the most, and the most it went down",
    "moved": "how far the points that were there before the rounding moved, of those that may move: the middle one, nine tenths of them, the most, and the bone that holds that one most",
    "volume": "what the closed skin holds at rest, before and after",
    "walk": "the walk that was filmed, with the legs set out as far as the rig's hips are: before, as the skin study found it, and after, by the same code at every frame."
    " outside, through, sole and volume are as that study's table tells them",
    "not_measured": "whether an animal's belly was round, which nothing here can say; the skin of a leg against the belly or the tail",
}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--adult", type=Path, default=worn.ADULT, help="the adult's skin and rig, from tools/bones_skin_read.py")
    parser.add_argument("--film", type=Path, default=worn.FILM, help="the walks' poses, from tools/bones_hip_walk.py")
    parser.add_argument("--shapes", type=Path, default=worn.SHAPES, help="the bones' shapes in their own frames, from tools/bones_clear.py")
    parser.add_argument("--skinned", type=Path, default=SKINNED, help="the skin study's table, which this one is set beside")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--round", type=Path, default=ROUND, help="where the rounded skin is written for the picture tool")
    parser.add_argument("--jobs", type=int, default=worn.JOBS, help="how many frames are measured at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def loose(adult: Mapping[str, Any]) -> rounding.Flags:
    """Which points of the skin, once its split points are taken as one, may be rounded."""
    bones = [str(name) for name in adult["bones"]]
    first, _ = skin.welded(adult["points"], adult["faces"])
    held = np.asarray(adult["shares"], dtype=np.float64)[first][:, [bones.index(name) for name in HELD]].sum(axis=1)
    return np.asarray(held < 0.5)


def belly(one: worn.Hung, neck: float) -> rounding.Flags:
    """Which triangles of the skin are the belly's."""
    corners = one.points[one.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(normal, axis=1)
    middle = corners.mean(axis=1)
    hips = float((one.own["R"][0, FORWARD] + one.own["L"][0, FORWARD]) / 2)
    of_body = (one.shares.argmax(axis=1) == worn.CARRIERS.index("body"))[one.faces].all(axis=1)
    ahead = (middle[:, FORWARD] > hips) & (middle[:, FORWARD] < neck)
    return np.asarray(of_body & ahead & (np.abs(middle[:, RIGHT]) < MIDDLE) & (normal[:, UP] < DOWN * size))


def lowest(points: Array, faces: skin.Faces, at: Array) -> Array:
    """How high the lowest place of some triangles is where a wall across the animal cuts them, for each such wall; not a number where it cuts none."""
    ends, _, _ = rounding.sides(faces)
    one, two = points[ends[:, 0]], points[ends[:, 1]]
    out = np.full(len(at), np.nan)
    for k, wall in enumerate(at):
        cut = (one[:, FORWARD] <= wall) != (two[:, FORWARD] <= wall)
        if cut.any():
            share = (wall - one[cut, FORWARD]) / (two[cut, FORWARD] - one[cut, FORWARD])
            out[k] = float((one[cut, UP] + share * (two[cut, UP] - one[cut, UP])).min())
    return out


def bent(points: Array, faces: skin.Faces) -> list[float]:
    """The share of the sides' length at which some triangles bend by more than each of the angles asked."""
    turned, length = rounding.bends(points, faces)
    return [float(length[turned > angle].sum() / length.sum()) for angle in BENT]


def bent_at(one: worn.Hung, among: rounding.Flags, job: tuple[Array, float]) -> list[float]:
    return bent(skin.skinned(one.points, one.shares, one.carried(*job)), one.faces[among])


def study(adult: Mapping[str, Any], film: Mapping[str, Any], shapes: Mapping[str, Any], before: Mapping[str, Any], jobs: int = 1) -> tuple[dict[str, Any], rounding.Net]:
    """What the table holds, and the rounded skin."""
    was = worn.hung(adult, film, shapes)
    bones = [str(name) for name in adult["bones"]]
    first, _ = skin.welded(adult["points"], adult["faces"])
    held_by = [bones[k] for k in np.asarray(adult["shares"])[first].argmax(axis=1)]
    net = rounding.whole(was.points, was.faces, was.shares, loose(adult), TIP)
    done = rounding.after(net, ROUNDS)
    if skin.unmatched(done.faces):
        raise SystemExit("bones round: the rounded skin is not closed")
    now = replace(was, points=done.points, shares=done.values, faces=done.faces)
    low = belly(was, float(adult["heads"][bones.index(NECK)][FORWARD]))
    if low.sum() < 2:
        raise SystemExit("bones round: the skin has no belly between the hips and the neck")
    lower = low[done.parent]
    pairs = ((was, low), (now, lower))

    worlds, down = np.asarray(film[f"{worn.WALK}.world"], dtype=np.float64), np.asarray(film[f"{worn.WALK}.down"], dtype=bool)
    out = float(was.hips[0] - was.hips[1]) / 2
    some = [(world, out) for world in worlds[:: worn.EVERY]]
    walking = [np.max(worn.each(partial(bent_at, one, among), some, jobs), axis=0).tolist() for one, among in pairs]
    sides = [float(np.median(rounding.bends(one.points, one.faces[among])[1])) for one, among in pairs]

    span = was.points[np.unique(was.faces[low]), FORWARD]
    at = np.arange(float(span.min()) + SLAB, float(span.max()), SLAB)
    rose = lowest(now.points, now.faces[lower], at) - lowest(was.points, was.faces[low], at)
    rose = rose[np.isfinite(rose)]
    moved = np.linalg.norm(done.points[: len(net.points)] - net.points, axis=1)
    farthest = int(moved.argmax())

    asked = worn.ready(now, shapes)
    found = worn.each(partial(worn.measured, asked), [(world, out) for world in worlds], jobs)
    names = ("before", "after")
    table = {
        "made": {
            "rounds": ROUNDS,
            "left_alone": list(HELD),
            "tip_deg": TIP,
            "tips": sorted(held_by[k] for k in np.flatnonzero(net.tips)),
            "points": [len(was.points), len(now.points)],
            "triangles": [len(was.faces), len(now.faces)],
            "cut_in_four": int(net.free[was.faces].all(axis=1).sum()),
        },
        "belly": {
            "triangles": [int(low.sum()), int(lower.sum())],
            "side_m": sides,
            "bent_over_deg": list(BENT),
            "at_rest": {name: bent(one.points, one.faces[among]) for name, (one, among) in zip(names, pairs, strict=True)},
            "walking": dict(zip(names, walking, strict=True)),
        },
        "skin": {name: bent(one.points, one.faces) for name, (one, _) in zip(names, pairs, strict=True)},
        "line": {"asked_at": len(rose), "up_middle_m": float(np.median(rose)), "up_most_m": float(rose.max()), "down_most_m": float(-rose.min())},
        "moved": {"middle_m": float(np.median(moved[net.free])), "nine_tenths_m": float(np.percentile(moved[net.free], 90)), "most_m": float(moved[farthest]), "most_on": held_by[farthest]},
        "volume_m3": [clear.volume(one.points, one.faces) for one, _ in pairs],
        "walk": {"before": before["cases"][CASE], "after": worn.summed(asked, worn.straight(film), found, down, out)},
    }
    return table, done


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    before = json.loads(args.skinned.read_text(encoding="utf-8"))
    held = []
    for path in (args.adult, args.film, args.shapes):
        with np.load(path, allow_pickle=False) as opened:
            held.append({name: opened[name] for name in opened.files})
    adult, film, shapes = held
    mark = clear.marked(film, [str(name) for name in film["walks"]])
    if mark != before["source"]["poses"]["sha256_of_matrices"] or mark != str(shapes["marked"]) or str(adult["study_sha256"]) != before["source"]["adult"]["sha256"]:
        raise SystemExit("bones round: the skin or the walk's poses are not the ones the skin study measured")
    found, done = study(adult, film, shapes, before, args.jobs)
    table = {"about": ABOUT, "version": VERSION, "source": {**before["source"], "tables": {"skin": before["version"]}}, **tidy(found, worn.WRITTEN)}
    sharp = [found["belly"]["walking"][name][1] for name in ("before", "after")]
    lost = 1 - found["volume_m3"][1] / found["volume_m3"][0]
    said = (
        f"bones round: walking, {100 * sharp[0]:.1f}% of the belly's sides bent by more than 30° and now {100 * sharp[1]:.1f}% · the belly's line went up"
        f" {1000 * found['line']['up_middle_m']:.1f} mm in the middle and {1000 * found['line']['up_most_m']:.0f} mm at most · the skin holds {100 * lost:.2f}% less"
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=worn.AGREES)
        if gap:
            raise SystemExit(f"bones round: the saved table is not what was found: {gap}")
        print(said + f" · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.round.parent.mkdir(parents=True, exist_ok=True)
    # Enough for the picture tool to round the skin again with its colours, and to see that it comes to the same.
    np.savez_compressed(args.round, points=done.points, faces=done.faces, free=loose(adult), rounds=np.array(ROUNDS), tip=np.array(TIP), marked=np.array(mark), study_sha256=adult["study_sha256"])
    print(said)


if __name__ == "__main__":
    main()
