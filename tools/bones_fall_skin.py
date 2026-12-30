"""Hang the adult's skin on the walk that keeps going over each foot, and say whether it fits the bones as it does on the walk in use.

    python tools/bones_fall_skin.py            # write the table and the arrays for the picture tool
    python tools/bones_fall_skin.py --verify   # fail unless the saved table is what is found

`tools/bones_fall.py` found a walk whose body keeps going over each foot, as a
living bird's does, and asked it of the bones alone. Here the adult's rounded
skin is hung on one stride of that walk, once with the project's own step and
once with the longer one, beside one stride of the walk in use:

- how much of each bone lies outside the skin and how far;
- in how many frames one leg's skin passes through the other's, with the hips
  as the scan has them and with each leg as far out as the skin's own hips;
- how far the skin is pulled and squeezed, with the artist's own walk moved by
  the artist's own rig as the yard-stick;
- whether a lifted foot's skin goes under the ground the other stands on.

A stride is 157 frames in all three and each foot is in the middle of its
swing at the same one, so frame for frame the three can be set side by side.
The walk in use has to come out as Bones V22 saved it, or nothing is written.

It reads what `tools/bones_fall.py`, `tools/bones_new_walk.py`,
`tools/bones_skin_read.py` and `tools/bones_round.py` wrote under `build/`, and
changes none of it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_new_walk as before
import bones_round as shaped
import bones_skin as worn
import numpy as np
from bones import clear, rounding, skin, stretch, walks
from bones.simm import Array
from bones.table import differing, dump, named, tidy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v25"
POSES = ROOT / "build" / "bones" / "v24" / "fall.npz"
FELL = ROOT / "docs" / "bones" / "v24" / "fall.json"
OUT = ROOT / "docs" / "bones" / "v25" / "fall_skin.json"
CARRIED = ROOT / "build" / "bones" / "v25" / "carried.npz"

IN_USE = "stands"
# The walks by the names Bones V24 gives them: the one in use, the one that keeps going with the same step, and that one with the longer step.
WALKS = {IN_USE: "the walk in use", "likeliest": "keeps going, with the project's own step", "strides": "keeps going, with the longer step"}
CASES = ("as_scanned", "set_out")
# The skin of both legs that the pulling is told of.
PARTS = ("leg", *worn.GROUPS)
# Pulled to more than this many times its length, or squeezed to less than one over it.
FAR = 1.5
# How far each leg is set out when it is asked from where on the skins no longer meet, in metres. With nothing and with the rig's own hips it is asked of every frame.
SET_OUT = (0.02, 0.04, 0.06, 0.08, 0.1)
# How near the walk in use has to be to what Bones V22 saved, in metres.
SAME = 1e-9

ABOUT = {
    "units": "metres, cubic metres, and shares between nothing and one",
    "walks": "one stride of each. Frame 1 is the middle of the time both feet are down, and each foot is in the middle of its swing at the same frame in all three; both_down is in how many"
    " frames both are down. The feet of the first two land in the same places",
    "skin": "the adult's, rounded as Bones V18 rounded it and laid once on the published bones hanging straight; all three walks move the one skin",
    "as_scanned": "the legs where the walk has them; outside, through, sole and volume are as Bones V16's table tells them, over the stride",
    "set_out": "each leg as far out as the rig's own hips are, with the thigh bones out of their sockets, which is a test of the skin and not a pose: the frames in which one leg's skin passes through the other's",
    "when": "with the hips as scanned, from which frame to which the skins of each part pass through each other",
    "apart": "as the legs are set farther out, that much for each leg, in how many of every sixth frame the skins pass through each other",
    "knees": "how wide the animal is across the skin of its two knees and shanks: the least, the middle one and the most",
    "pulled": "of the skin of both legs and of each part of it, by its size in the artist's own resting shape, the share that is pulled to more than one and a half times its length in"
    " some direction, and the share squeezed to less than two thirds: the middle frame and the worst one. The artist's clips are the same skin moved by the artist's own rig, and straight is the published leg hanging straight",
    "lifted": "how far the lowest point of a lifted foot's skin goes under the lowest that foot's skin is while it is down, and in how many frames it is under it",
    "not_measured": "the skin of a leg against the belly or the tail; how far a real hide would stretch, for which the artist's walk is no evidence; whether the animal walked so",
}


@dataclass(frozen=True)
class Stride:
    """One stride of a walk: where the segments are, which feet are down, where they are with the legs hanging straight, and where they are over the whole walk."""

    worlds: Array
    down: np.ndarray
    rest: Array
    whole: Array


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--adult", type=Path, default=worn.ADULT, help="the adult's skin and rig, from tools/bones_skin_read.py")
    parser.add_argument("--round", type=Path, default=shaped.ROUND, help="the rounded skin, from tools/bones_round.py")
    parser.add_argument("--poses", type=Path, default=POSES, help="the walks and the bones' shapes, from tools/bones_fall.py")
    parser.add_argument("--fell", type=Path, default=FELL, help="the table those walks were written with")
    parser.add_argument("--told", type=Path, default=before.OUT, help="the table of the skin on the walk in use, which has to be found again")
    parser.add_argument("--kept", type=Path, default=before.CARRIED, help="that study's arrays")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--carried", type=Path, default=CARRIED, help="where the skin's matrices are written for the picture tool")
    parser.add_argument("--jobs", type=int, default=worn.JOBS, help="how many frames are measured at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def fail(message: str) -> None:
    raise SystemExit(f"bones fall skin: {message}")


def strides(film: Mapping[str, Any]) -> dict[str, Stride]:
    """One stride of each walk, which have to be as many frames long, with each foot in the middle of its swing at the same one."""
    found = {}
    for name in WALKS:
        kept = slice(*(int(k) for k in film[f"{name}.stride"]))
        whole = np.asarray(film[f"{name}.world"], dtype=np.float64)
        found[name] = Stride(whole[kept], np.asarray(film[f"{name}.down"], dtype=bool)[kept], worn.straight(film, name), whole)
    for name, one in found.items():
        if len(one.down) != len(found[IN_USE].down) or not np.array_equal(swings(one.down), swings(found[IN_USE].down)):
            fail(f"the walk {name} does not swing its feet about the frames the walk in use does")
    return found


def swings(down: np.ndarray) -> Array:
    """The middle frame of each foot's swing."""
    return np.array([np.flatnonzero(~foot).mean() for foot in down.T])


def one_skin(adult: Mapping[str, Any], film: Mapping[str, Any]) -> worn.Hung:
    """The adult's skin laid on the published bones, whose hips have to be as far apart on every walk."""
    laid = {name: worn.hung(adult, film, film, name) for name in WALKS}
    for name, one in laid.items():
        if abs(one.hips[1] - laid[IN_USE].hips[1]) > SAME:
            fail(f"the hips are not as far apart on the walk {name} as on the walk in use")
    return laid[IN_USE]


def pulls(faces: Mapping[str, skin.Faces], rest: Array, now: Array) -> list[tuple[float, float]]:
    """The shares of the skin pulled and squeezed far, of both legs and of each part of them."""
    return [stretch.shares(rest, now, np.vstack([faces[f"{part}.{side}"] for side in worn.SIDES]), FAR) for part in PARTS]


def measured(asked: worn.Asked, world: Array) -> dict[str, Any]:
    """One frame with the hips as scanned, as the skin study asks it, and how far the skin is pulled."""
    one = asked.hung
    return worn.measured(asked, (world, 0.0)) | {"pulls": pulls(asked.faces, one.points, skin.skinned(one.points, one.shares, one.carried(world)))}


def clipped(points: Array, shares: Array, faces: Mapping[str, skin.Faces], matrices: Array) -> list[tuple[float, float]]:
    """How far the skin is pulled with it moved by its own rig."""
    return pulls(faces, points, skin.skinned(points, shares, matrices))


def pulled(rows: Sequence[Sequence[tuple[float, float]]]) -> dict[str, dict[str, list[float]]]:
    """The middle frame and the worst one of those shares, by part."""
    of = np.array(rows, dtype=np.float64)
    return {part: {way: [float(np.median(of[:, k, j])), float(of[:, k, j].max())] for j, way in enumerate(("pulled", "squeezed"))} for k, part in enumerate(PARTS)}


def lifted(sole: Array, down: np.ndarray) -> dict[str, Any]:
    """How far a lifted foot goes under the lowest it is while it is down, and in how many frames."""
    out = {}
    for k, side in enumerate(worn.SIDES):
        under = sole[down[:, k], k].min() - sole[~down[:, k], k]
        out[side] = {"under_m": max(0.0, float(under.max())), "frames": int((under > 0).sum())}
    return out


def when(through: np.ndarray) -> dict[str, list[list[int]]]:
    """From which frame to which each part's skins pass through each other, counted from one."""
    out = {}
    for k, part in enumerate(worn.GROUPS, start=1):
        edge = np.flatnonzero(np.diff(np.concatenate([[0], (through[:, k] > 0).astype(np.int64), [0]])))
        out[part] = [[int(first) + 1, int(last)] for first, last in edge.reshape(-1, 2)]
    return out


def study(one: worn.Hung, own: tuple[Array, Array], clips: Mapping[str, Array], walked: Mapping[str, Stride], shapes: Mapping[str, Any], jobs: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the skin comes to on each walk, and the arrays the picture tool draws from. `own` is the skin at rest and the shares the artist's rig holds of it."""
    asked = worn.ready(one, shapes)
    out = (one.hips[0] - one.hips[1]) / 2
    table: dict[str, Any] = {"as_scanned": {}, "set_out": {"each_leg_out_m": out}, "when": {}, "apart": {"columns": ["each_leg_out_m", "any", *worn.GROUPS]}, "knees": {}, "pulled": {}, "lifted": {}}
    series: dict[str, Any] = {}
    for name, stride in walked.items():
        found = worn.each(partial(measured, asked), list(stride.worlds), jobs)
        table["as_scanned"][name] = worn.summed(asked, stride.rest, found, stride.down, 0.0)
        aside = worn.each(partial(worn.through, asked), [(world, out) for world in stride.worlds], jobs)
        table["set_out"][name] = {"frames": len(aside), **worn.counted(aside)}
        some = stride.worlds[:: worn.EVERY]
        less = worn.each(partial(worn.through, asked), [(world, by) for by in SET_OUT for world in some], jobs)
        table["apart"][name] = {"of_frames": len(some), "rows": [[by, *worn.counted(less[k * len(some) : (k + 1) * len(some)]).values()] for k, by in enumerate(SET_OUT)]}
        for case, rows in zip(CASES, ([row["through"] for row in found], aside), strict=True):
            series[f"{name}.{case}.through"] = np.array(rows)
        # The film shows the whole walk, with the legs set out.
        for case, worlds, by in (("as_scanned", stride.worlds, 0.0), ("set_out", stride.worlds, out), ("film", stride.whole, out)):
            series[f"{name}.{case}.carried"] = np.array([one.carried(world, by) for world in worlds])
            series[f"{name}.{case}.knees"] = before.across(one, worlds, by)
        table["when"][name] = when(series[f"{name}.as_scanned.through"])
        table["knees"][name] = before.spread(series[f"{name}.as_scanned.knees"])
        table["pulled"][name] = pulled([row["pulls"] for row in found])
        table["lifted"][name] = lifted(np.array([row["sole"] for row in found]), stride.down)
    table["pulled"]["straight"] = pulled([pulls(asked.faces, one.points, skin.skinned(one.points, one.shares, one.carried(walked[IN_USE].rest)))])
    table["pulled"]["artist"] = {name: pulled(worn.each(partial(clipped, *own, asked.faces), list(clip), jobs)) for name, clip in clips.items()}
    return table, series | {"out": np.array(out)} | {f"faces.leg.{side}": asked.faces[f"leg.{side}"] for side in worn.SIDES}


def otherwise(series: Mapping[str, Any], found: Mapping[str, Any], kept: Mapping[str, Any], told: Mapping[str, Any], stride: Sequence[int]) -> str | None:
    """What of the walk in use is not as Bones V22 saved it, or None."""
    frames = slice(*(int(k) for k in stride))
    for case in CASES:
        for what in ("carried", "through", "knees"):
            mine, theirs = series[f"{IN_USE}.{case}.{what}"], kept[f"now.{case}.{what}"][frames]
            if mine.shape != theirs.shape or float(np.abs(mine - theirs).max()) > SAME:
                return f"{what} with the legs {case}"
    for name, row in found["as_scanned"][IN_USE]["outside"].items():
        if row["farthest_m"] > told["cases"]["as_scanned"]["now"]["outside"][name]["farthest_m"] + worn.AGREES:
            return f"how far {name} comes out of the skin"
    return None


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    fell, told = (json.loads(path.read_text(encoding="utf-8")) for path in (args.fell, args.told))
    adult, done, film, kept = (walks.held(path) for path in (args.adult, args.round, args.poses, args.kept))
    mark = clear.marked(film, [str(name) for name in film["walks"]])
    if mark != str(film["marked"]) or mark != fell["source"]["poses_sha256"]:
        fail("the poses are not the ones the saved table was written with")
    if str(kept["marked"][list(before.WALKS).index("now")]) != told["walks"]["now"]["sha256_of_matrices"]:
        fail("the arrays of the skin on the walk in use are not the ones its table was made from")
    if any(str(one["study_sha256"]) != told["source"]["adult"]["sha256"] for one in (adult, done, kept)):
        fail("the skin is not the one Bones V22 hung")
    raw = one_skin(adult, film)
    one, walked = before.rounded(raw, done), strides(film)
    first, _ = skin.welded(adult["points"], adult["faces"])
    net = rounding.after(rounding.whole(raw.points, raw.faces, np.asarray(adult["shares"], dtype=np.float64)[first], done["free"], float(done["tip"])), int(done["rounds"]))
    clips = {name[len("clip.") :]: np.asarray(adult[name], dtype=np.float64) for name in sorted(adult) if name.startswith("clip.")}
    found, series = study(one, (net.points, net.values), clips, walked, film, args.jobs)
    gap = otherwise(series, found, kept, told, film[f"{IN_USE}.stride"])
    if gap:
        fail(f"on the walk in use the skin is not found as Bones V22 found it: {gap}")
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {**{key: told["source"][key] for key in ("leg", "adult")}, "poses_sha256": mark, "tables": {"fell": fell["version"], "told": told["version"], **told["source"]["tables"]}},
        "walks": {name: {"said": said, "step_m": fell["walks"][name]["step_m"], "steps_a_second": fell["walks"][name]["steps_a_second"], "frames": len(walked[name].worlds), "both_down": int(walked[name].down.all(axis=1).sum())} for name, said in WALKS.items()},
        "skin": {"points": len(one.points), "triangles": len(one.faces)},
        **tidy(found, worn.WRITTEN),
    }
    said = "bones fall skin: of {} frames the skins of the shanks meet in {} on the walk in use, in {} on the one that keeps going and in {} with the longer step".format(
        len(walked[IN_USE].worlds), *(found["as_scanned"][name]["through"]["shanks"] for name in WALKS)
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=worn.AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(said + f" · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.carried.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.carried, **series, marked=mark, study_sha256=adult["study_sha256"])
    print(said)


if __name__ == "__main__":
    main()
