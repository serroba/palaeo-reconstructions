"""Move the Tyrannosaurus over to the walk that keeps going, and ask what the skin's own study of that walk left open.

    python tools/bones_go_over.py            # write the table and the arrays for the picture tool
    python tools/bones_go_over.py --verify   # fail unless the saved table is what is found

Bones V25 hung the adult's skin on the walk of Bones V24 and found that it fits
the legs. It did not ask whether a leg's skin runs into the belly or the tail,
which a longer step swings it farther toward. That is asked here, of one stride
of the walk the animal had and of the one it goes over to:

- in how many frames the skin of a knee, a shank or a foot is inside the
  body's, how much of it and how deep, and whether that is belly or tail;
- how much of the thighs' skin is folded into the animal;
- the same of the adult moved by the artist's own rig, as a yard-stick;
- where the knees and the underside of the belly are on the artist's rig and on
  the published bones, which is what the answer hangs on.

And of the tail, what swinging it can do from where the new walk starts.

The body's skin is made a closed surface with a lid over each hip, so that a
point is inside it or not. `tools/bones/walks.py` says which walk is in use.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_fall_skin as last
import bones_new_walk as before
import bones_round as shaped
import bones_skin as worn
import numpy as np
from bones import clear, rounding, skin, walks
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v26"
DOCS = ROOT / "docs" / "bones"
OUT = DOCS / "v26" / "go_over.json"
SHOWN = ROOT / "build" / "bones" / "v26" / "shown.npz"

WAS, NOW = WALKS = ("was", "now")
# The walk the animal had and the one it goes over to. In the file of Bones V24 the first is the control.
FROM, TO = walks.LET_OUT, walks.KEEPS_GOING
NAMES = {WAS: last.IN_USE, NOW: TO.name}
CASES = ("as_scanned", "set_out")
AHEAD, UP, RIGHT = 0, worn.UP, worn.RIGHT
# What of a leg's skin is not joined to the body's, and what is.
LOW, HIGH = ("shin", "knee", "metatarsus", "toes"), ("thigh", "hip")
# How far a triangle of the thighs' skin is pushed out before it is asked whether it is inside the animal, in metres.
PUSH = 1e-3
# Of how many of the triangles that look deepest the depth is worked out to the triangle.
DEEPEST = 40
# How near the first poses of the two walks have to be for the tail to be asked of one standing animal, in metres.
STARTS = 5e-3
# The rig's bone at whose start the body becomes the tail.
TAIL = "DEF-tail.01"
# How finely a slice through the animal is drawn, and how far behind and ahead of the middle of the hips it goes and to either side, in metres.
FINE = 0.004
SPAN = ((-1.2, 1.5), (-0.95, 0.95))

ABOUT = {
    "units": "metres, square metres, and shares between nothing and one",
    "walks": "the walk the animal had until now and the one it goes over to: the study each comes from, the name it has there, how long a step is and how many it takes a second. One stride of each is asked, as in Bones V25",
    "sunk": "of the skin of both knees, shanks and feet, what is inside the body's skin closed with a lid over each hip: in how many frames any is, and in how many in the belly's and in the tail's, which begins at the rig's first"
    " tail bone; how much, and how deep, the middle frame and the worst; which frame has the deepest; and from how far behind the hips to how far ahead of them, on the skin at rest. as_scanned has the legs where the walk has them. set_out has each as far out as the rig's own hips are. straight is the leg hanging straight, and artist"
    " the adult's own clips by its own rig",
    "folded": "the share of the thighs' skin that is inside the animal once pushed out by a millimetre, the middle frame and the worst, with the legs set out, as with the hips as scanned the thighs are in each other",
    "stand": "with the leg hanging straight: how far each knee joint is from the animal's middle and how high, how far its hip is, and how high the lowest of the belly is, on the published bones and on the artist's rig at rest",
    "slice": "how far above the lowest of the belly the picture's level slices are cut, with the legs set out: the middle height of the legs' skin that is in it on the new walk's deepest frame",
    "tail": "what Bones V22 told of the tail, from its saved table, and the same asked from where the new walk starts. starts_m is how far apart the two walks' first poses are at the most",
    "not_measured": "what of the belly would give way; whether the thighs' skin pushes the belly's; the tail against the legs while the animal walks; whether the animal walked so",
}


@dataclass(frozen=True)
class Parts:
    """The skin's triangles that are asked: below the thighs, the thighs, the body and its lids, and for each of the body's how far ahead of the hips it is at rest, and how far ahead of them the tail begins."""

    low: skin.Faces
    thighs: skin.Faces
    body: skin.Faces
    lids: skin.Faces
    rims: list[np.ndarray]
    ahead: Array
    tail: float
    whole: skin.Faces


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--adult", type=Path, default=worn.ADULT, help="the adult's skin and rig, from tools/bones_skin_read.py")
    parser.add_argument("--round", type=Path, default=shaped.ROUND, help="the rounded skin, from tools/bones_round.py")
    parser.add_argument("--poses", type=Path, default=TO.poses, help="the walks and the bones' shapes, from tools/bones_fall.py")
    parser.add_argument("--fell", type=Path, default=TO.table, help="the table those walks were written with")
    parser.add_argument("--told", type=Path, default=last.OUT, help="the table of the skin on those walks")
    parser.add_argument("--kept", type=Path, default=last.CARRIED, help="that study's arrays, with the skin's matrices")
    parser.add_argument("--moved", type=Path, default=before.OUT, help="the table of the last move, for what it told of the tail")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--shown", type=Path, default=SHOWN, help="where the arrays for the picture tool are written")
    parser.add_argument("--jobs", type=int, default=worn.JOBS, help="how many frames are measured at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def fail(message: str) -> None:
    raise SystemExit(f"bones go over: {message}")


def parted(one: worn.Hung, tail: float) -> Parts:
    """The skin's triangles by what holds their three corners most, and the lids that close the body's. `tail` is where the rig's tail begins, along the animal."""
    most = one.shares.argmax(axis=1)[one.faces]

    def held(parts: Sequence[str]) -> skin.Faces:
        mine = [worn.CARRIERS.index(f"{part}.{side}") for part in parts for side in worn.SIDES]
        found: skin.Faces = one.faces[np.isin(most, mine).all(axis=1)]
        return found

    body = one.faces[(most == worn.CARRIERS.index("body")).all(axis=1)]
    lids, rims = skin.lids(body, len(one.points))
    if skin.unmatched(np.vstack([body, lids])):
        fail("the body's skin is not closed by its lids")
    hips = float(np.mean([one.own[side][0, AHEAD] for side in worn.SIDES]))
    return Parts(held(LOW), held(HIGH), body, lids, rims, one.points[body].mean(axis=1)[:, AHEAD] - hips, tail - hips, one.faces)


def sizes(triangles: Array) -> tuple[Array, Array]:
    """How large each triangle is, and which way it faces."""
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    long = np.linalg.norm(normal, axis=1)
    return long / 2, normal / np.maximum(long, 1e-18)[:, None]


def sunk(parts: Parts, now: Array) -> tuple[float, float, float, float, float]:
    """How much of the skin below the thighs is inside the belly's and the tail's, how deep the deepest of it is, and from where to where along the body."""
    closed = np.vstack([now, *(now[rim].mean(axis=0) for rim in parts.rims)])
    triangles, body = now[parts.low], now[parts.body]
    middle = triangles.mean(axis=1)
    near = np.all((middle >= body.min(axis=(0, 1))) & (middle <= body.max(axis=(0, 1))), axis=1)
    near[near] = skin.around(middle[near], closed, np.vstack([parts.body, parts.lids])) > 0
    if not near.any():
        return 0.0, 0.0, 0.0, np.nan, np.nan
    size, _ = sizes(triangles[near])
    far, which = cKDTree(body.mean(axis=1)).query(middle[near])
    along = parts.ahead[which]
    belly = along > parts.tail
    # The nearest middle of a triangle says about how deep a point is, and the triangles themselves how deep exactly.
    some = worn.surface(now, parts.body)
    deep = skin.off(middle[near][np.argsort(-far, kind="stable")[:DEEPEST]], some.corners, some.faces)
    return float(size[belly].sum()), float(size[~belly].sum()), float(deep.max()), float(along.min()), float(along.max())


def folded(parts: Parts, now: Array) -> float:
    """The share of the thighs' skin that is inside the animal."""
    triangles = now[parts.thighs]
    size, way = sizes(triangles)
    inside = skin.around(triangles.mean(axis=1) + PUSH * way, now, parts.whole) > 0
    return float(size[inside].sum() / size.sum())


def asked(parts: Parts, points: Array, shares: Array, matrices: Array) -> tuple[float, ...]:
    """One frame of the skin: what of it is sunk in the body, and how much of the thighs' is folded in."""
    now = skin.skinned(points, shares, matrices)
    return (*sunk(parts, now), folded(parts, now))


def told(rows: Array) -> dict[str, Any]:
    """What a walk's frames come to: in how many any skin is sunk, how much, how deep, and where that is at its worst."""
    belly, tail, deep = rows[:, 0], rows[:, 1], rows[:, 2]
    size = belly + tail
    some = size > 0
    return {
        "frames": len(rows),
        "sunk": int(some.sum()),
        "belly": int((belly > 0).sum()),
        "tail": int((tail > 0).sum()),
        "area_m2": [float(np.median(size)), float(size.max())],
        "deep_m": [float(np.median(deep)), float(deep.max())],
        "deepest_frame": int(deep.argmax()) + 1 if some.any() else None,
        "from_to_m": [float(rows[some, 3].min()), float(rows[some, 4].max())] if some.any() else None,
    }


def stand(one: worn.Hung, parts: Parts, straight: Array) -> dict[str, Any]:
    """Where the hips, the knees and the underside of the belly are, on the bones with the leg hanging straight and on the rig at rest."""
    hung = skin.skinned(one.points, one.shares, one.carried(straight))
    out = {}
    for name, joints, points in (("bones", one.there, hung), ("rig", one.own, one.points)):
        middle = (joints["R"][0, RIGHT] + joints["L"][0, RIGHT]) / 2
        ground = float(points[np.unique(parts.low), UP].min())
        out[name] = {
            "hip_out_m": {side: abs(float(joints[side][0, RIGHT] - middle)) for side in worn.SIDES},
            "knee_out_m": {side: abs(float(joints[side][1, RIGHT] - middle)) for side in worn.SIDES},
            "knee_up_m": {side: float(joints[side][1, UP]) - ground for side in worn.SIDES},
            "belly_up_m": float(points[np.unique(parts.body), UP].min()) - ground,
        }
    return out


def slice_of(parts: Parts, now: Array, middle: Array, level: float, fine: float | None = None) -> dict[str, Any]:
    """The animal cut level so far above the lowest of its belly: how often its skin goes round each point of a grid about the middle of its hips, and which points are in its body."""
    closed = np.vstack([now, *(now[rim].mean(axis=0) for rim in parts.rims)])
    along, across = (np.arange(low, high, fine or FINE) + middle[axis] for (low, high), axis in zip(SPAN, (AHEAD, RIGHT), strict=True))
    height = float(now[np.unique(parts.body), UP].min()) + level
    grid = np.column_stack([np.repeat(along, len(across)), np.full(len(along) * len(across), height), np.tile(across, len(along))])
    shape = (len(along), len(across))
    trunk = skin.around(grid, closed, np.vstack([parts.body, parts.lids])) > 0
    return {"whole": skin.around(grid, now, parts.whole).reshape(shape).astype(np.int8), "body": trunk.reshape(shape)}


def slices(one: worn.Hung, parts: Parts, deepest: Mapping[str, Array]) -> tuple[float | None, dict[str, Any]]:
    """Each walk's deepest frame and the artist's own resting pose, cut at one level above the belly's lowest: where most of the new walk's legs is in it. Nothing is cut if none is."""
    middle = (one.own["R"][0] + one.own["L"][0]) / 2
    posed = {name: (skin.skinned(one.points, one.shares, matrices), (matrices[worn.CARRIERS.index("body")] @ [*middle, 1.0])[:3]) for name, matrices in deepest.items()}
    now = posed[NOW][0]
    closed = np.vstack([now, *(now[rim].mean(axis=0) for rim in parts.rims)])
    inside = parts.low[skin.around(now[parts.low].mean(axis=1), closed, np.vstack([parts.body, parts.lids])) > 0]
    if not len(inside):
        return None, {}
    size, _ = sizes(now[inside])
    level = float(np.average(now[inside].mean(axis=1)[:, UP], weights=size) - now[np.unique(parts.body), UP].min())
    out: dict[str, Any] = {}
    for name, (points, at) in {**posed, "artist": (one.points, middle)}.items():
        out |= {f"{name}.slice.{what}": item for what, item in slice_of(parts, points, at, level).items()}
    return level, out


def study(one: worn.Hung, own: tuple[Array, Array], clips: Mapping[str, Array], carried: Mapping[str, Array], straight: Array, tail: float, jobs: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the legs' skin does to the body's on both walks, and the arrays the picture tool draws from. `carried` has the skin's matrices by walk and case, and `tail` is where the rig's tail begins."""
    parts = parted(one, tail)
    out = (one.hips[0] - one.hips[1]) / 2
    ask = partial(asked, parts, one.points, one.shares)
    table: dict[str, Any] = {"sunk": {case: {} for case in CASES}, "folded": {}, "stand": stand(one, parts, straight)}
    shown: dict[str, Any] = {}
    for name in WALKS:
        for case in CASES:
            rows = np.array(worn.each(ask, list(carried[f"{name}.{case}"]), jobs))
            table["sunk"][case][name] = told(rows)
            shown[f"{name}.{case}.deep"] = rows[:, 2]
            if case == "set_out":
                table["folded"][name] = [float(np.median(rows[:, -1])), float(rows[:, -1].max())]
    level, cut = slices(one, parts, {name: carried[f"{name}.set_out"][(table["sunk"]["set_out"][name]["deepest_frame"] or 1) - 1] for name in WALKS})
    table["slice"], shown = {"above_the_belly_m": level}, shown | cut
    still = {case: np.array([ask(one.carried(straight, by))]) for case, by in zip(CASES, (0.0, out), strict=True)}
    for case, rows in still.items():
        table["sunk"][case]["straight"] = told(rows)
    table["folded"]["straight"] = [float(still["set_out"][0, -1])] * 2
    table["sunk"]["artist"], table["folded"]["artist"] = {}, {}
    for name, clip in clips.items():
        rows = np.array(worn.each(partial(asked, parts, *own), list(clip), jobs))
        table["sunk"]["artist"][name] = told(rows)
        table["folded"]["artist"][name] = [float(np.median(rows[:, -1])), float(rows[:, -1].max())]
    return table, shown


def own_shares(adult: Mapping[str, Any], raw: worn.Hung, done: Mapping[str, Any]) -> Array:
    """The share each bone of the artist's own rig holds of every point of the rounded skin."""
    first, _ = skin.welded(adult["points"], adult["faces"])
    out: Array = rounding.after(rounding.whole(raw.points, raw.faces, np.asarray(adult["shares"], dtype=np.float64)[first], done["free"], float(done["tip"])), int(done["rounds"])).values
    return out


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    fell, skinned, moved = (json.loads(path.read_text(encoding="utf-8")) for path in (args.fell, args.told, args.moved))
    adult, done, film, kept = (walks.held(path) for path in (args.adult, args.round, args.poses, args.kept))
    mark = clear.marked(film, [str(name) for name in film["walks"]])
    if mark != str(film["marked"]) or mark != fell["source"]["poses_sha256"] or mark != skinned["source"]["poses_sha256"] or mark != str(kept["marked"]):
        fail("the poses are not the ones the saved tables and the skin's matrices were made from")
    if any(str(held["study_sha256"]) != skinned["source"]["adult"]["sha256"] for held in (adult, done, kept)):
        fail("the skin is not the one Bones V25 hung")
    starts = float(np.linalg.norm(film[f"{NAMES[NOW]}.world"][0, :, :3, 3] - film[f"{NAMES[WAS]}.world"][0, :, :3, 3], axis=1).max())
    if starts > STARTS:
        fail(f"the two walks do not start from one pose: a bone is {starts:.3f} m away")
    raw = worn.hung(adult, film, film, NAMES[WAS])
    one = before.rounded(raw, done)
    clips = {name[len("clip.") :]: np.asarray(adult[name], dtype=np.float64) for name in sorted(adult) if name.startswith("clip.")}
    carried = {f"{name}.{case}": kept[f"{NAMES[name]}.{case}.carried"] for name in WALKS for case in CASES}
    with ProcessPoolExecutor(max_workers=1) as beside:
        tail = beside.submit(before.tail_on, TO, {"carried_m": float(np.ptp(film[f"{NAMES[NOW]}.by"][:, RIGHT]))})
        begins = float(adult["heads"][[str(name) for name in adult["bones"]].index(TAIL), AHEAD])
        found, shown = study(one, (one.points, own_shares(adult, raw, done)), clips, carried, worn.straight(film, NAMES[WAS]), begins, args.jobs)
        found["tail"] = {"starts_m": starts, WAS: moved["tail"]["now"], NOW: tail.result()}
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {**{key: skinned["source"][key] for key in ("leg", "adult")}, "poses_sha256": mark, "tables": {"fell": fell["version"], "told": skinned["version"], "moved": moved["version"]}},
        "walks": {key: {"said": walk.said, "study": walk.study, "name": walk.name, **{what: fell["walks"][NAMES[key]][what] for what in ("step_m", "steps_a_second")}} for key, walk in zip(WALKS, (FROM, TO), strict=True)},
        **tidy(found, worn.WRITTEN),
    }
    scanned = found["sunk"]["as_scanned"]
    said = "bones go over: with the hips as scanned a leg's skin is inside the body's in {} of {} frames as it walked and in {} now, {:.1f} cm deep at the most and now {:.1f}".format(
        scanned[WAS]["sunk"], scanned[WAS]["frames"], scanned[NOW]["sunk"], 100 * scanned[WAS]["deep_m"][1], 100 * scanned[NOW]["deep_m"][1]
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=worn.AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(said + f" · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.shown.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.shown, **shown, marked=mark, study_sha256=adult["study_sha256"])
    print(said)


if __name__ == "__main__":
    main()
