"""Make room for the Tyrannosaurus's knees beside its belly, without moving a bone.

    python tools/bones_room.py            # write the table, the mended skin and the arrays for the picture tool
    python tools/bones_room.py --verify   # fail unless the saved table is what is found

Bones V26 found the skin of the adult's knees inside its belly on both of its
walks. The bones are published ones and the skin is an artist's, so it is the
skin that gives way here. Two things are done to a copy of it, in this order:

- the two legs are made alike. The artist drew them in two poses, and laid on
  the same bones the one is thicker on its inner side than the other. Round the
  knee each is drawn in to the thinner of the two;
- the belly is drawn in where a knee, a shank or a foot still passes, by as
  little as clears them at every frame asked, alike on both sides, and running
  out smoothly. `tools/bones/hollow.py` says how.

Then the mended skin is asked what Bones V26 asked of the skin as it was, with
the same functions, at every frame of both walks. It is also asked what the
mend costs: how far each bone comes out of the skin, how much the animal loses
and how far its skin is pulled. No share, no matrix and no bone is changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_fall_skin as last
import bones_go_over as go
import bones_new_walk as before
import bones_round as shaped
import bones_skin as worn
import numpy as np
from bones import clear, hollow, skin, stretch, walks
from bones.simm import Array, moved
from bones.table import differing, dump, named, tidy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v27"
OUT = ROOT / "docs" / "bones" / "v27" / "room.json"
MENDED = ROOT / "build" / "bones" / "v27" / "mended.npz"

UP, RIGHT = worn.UP, worn.RIGHT
SIGNS = {"R": 1.0, "L": -1.0}
BODY, KNEE = worn.CARRIERS.index("body"), worn.JOINTS.index("knee")
# The two walks the skin is asked on, by the names Bones V26 gave them, and the one whose bones and legs are asked as well.
WALKS, NAMES, CASES, NOW = go.WALKS, go.NAMES, go.CASES, go.NOW

# How far below the knee the two legs are held against each other, in metres, how finely, and from how far round each level the skin is taken.
LEVELS, AROUND = np.round(np.arange(-1.3, 1.6, 0.02), 2), 0.03
# How much of the difference between the two legs is taken away, by how far below the knee: all of it about the joint, and nothing half a metre up the thigh or down the shank.
FADE = ((-0.55, 0.0), (-0.15, 1.0), (0.35, 1.0), (0.45, 0.0))
# How many levels the amounts are evened over, as the breadth of a bell.
EVEN = 2.0

# The belly from the side: how far ahead of the hips and above them it is asked, in metres, and how finely.
SIDE, FINE = ((-1.6, 1.8), (-1.9, 0.4)), 0.01
# How far from the skin that needs room the belly still gives, and how much more room than none is left, in metres.
REACH, SPARE = 0.45, 0.01
# A point gives nothing as long as no more of it is the body's than the first, as the knee's own skin has some that is, and as much as the body does from the second on.
HELD = (0.25, 0.5)
# Every how many frames the belly is drawn in for and the bones are asked, and how often the belly is asked again after it has given.
EVERY, TURNS = 3, 8
# How far a triangle has to be pulled or squeezed to be told of.
PULLED = 1.1
# How finely the slices of the film are cut, in metres.
FILM_FINE = 0.008

T = TypeVar("T", bound=Hashable)

ABOUT = {
    "units": "metres, square metres, cubic metres, and shares between nothing and one",
    "was": "the skin as Bones V25 hung it and Bones V26 asked it; legs is that with the two legs made alike, and now is that with the belly drawn in as well",
    "legs": "with both legs hanging straight on the published bones: how far the skin reaches inward of the knee joint at some levels below it, for the right leg and the left, as they were and made alike; and how far the farthest point of each was moved",
    "belly": "how far the belly's side is past the inner side of a leg where that is most, over the frames asked, for each side: with the legs as they were, and with them made alike. Then how far it was drawn in at the most, where that is ahead of the hips and above them, how wide the belly is there from side to side,"
    " how far the hollow runs out, how many frames it was asked at, how many turns it took and how much room was left at the least",
    "sunk": "what Bones V26 asked, of every frame: of the skin of both knees, shanks and feet, what is inside the body's. legs has only the case the animal is drawn in",
    "folded": "the share of the thighs' skin that is inside the animal, the middle frame and the worst, with the legs set out",
    "hip_bones": "in how many of the new walk's frames a point of the pubis, the ischia or the ilia is inside the skin of a knee, a shank or a foot, by leg, with the legs set out",
    "bones": "of each bone's points the share outside the skin, and how far the farthest is from it, the most over every third frame of the new walk, with the legs set out",
    "through": "in how many of the new walk's frames the skin of one leg passes through the other's, with the legs set out",
    "whole": "what the closed skin holds at rest; how much of it was moved by more than a millimetre; and the share of it pulled or squeezed by more than a tenth, and the most any triangle is",
    "not_measured": "whether an animal's belly was so narrow; what is inside it; whether the thighs' skin pushes the belly's; the hips as scanned, for which no room was made and which are only asked",
}


@dataclass(frozen=True)
class Asked:
    """What every frame is asked of: the skin's triangles, those of each leg below the thigh and the lid that closes them, and where the middle between the hips is at rest."""

    parts: go.Parts
    legs: dict[str, skin.Faces]
    closed: dict[str, tuple[skin.Faces, list[np.ndarray]]]
    middle: Array
    grid: hollow.Grid


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--adult", type=Path, default=worn.ADULT, help="the adult's skin and rig, from tools/bones_skin_read.py")
    parser.add_argument("--round", type=Path, default=shaped.ROUND, help="the rounded skin, from tools/bones_round.py")
    parser.add_argument("--poses", type=Path, default=go.TO.poses, help="the walks and the bones' shapes, from tools/bones_fall.py")
    parser.add_argument("--kept", type=Path, default=last.CARRIED, help="the skin's matrices on those walks, from tools/bones_fall_skin.py")
    parser.add_argument("--told", type=Path, default=go.OUT, help="the table of what was in the belly before, from tools/bones_go_over.py")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--mended", type=Path, default=MENDED, help="where the mended skin and the picture tool's arrays are written")
    parser.add_argument("--jobs", type=int, default=worn.JOBS, help="how many frames are measured at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def fail(message: str) -> None:
    raise SystemExit(f"bones room: {message}")


def ready(one: worn.Hung, parts: go.Parts) -> Asked:
    most = one.shares.argmax(axis=1)[parts.low[:, 0]]
    legs, closed = {}, {}
    for side in worn.SIDES:
        legs[side] = parts.low[np.isin(most, [worn.CARRIERS.index(f"{part}.{side}") for part in go.LOW])]
        lids, rims = skin.lids(legs[side], len(one.points))
        closed[side] = (np.vstack([legs[side], lids]), rims)
        if skin.unmatched(closed[side][0]):
            fail(f"the skin of leg {side} is not closed by its lids")
    (behind, ahead), (low, high) = SIDE
    grid = hollow.Grid(behind, low, FINE, (round((ahead - behind) / FINE), round((high - low) / FINE)))
    return Asked(parts, legs, closed, (one.own["R"][0] + one.own["L"][0]) / 2, grid)


def inner(one: worn.Hung, now: Array, side: str) -> tuple[Array, Array, Array]:
    """How much of each point of the skin is one leg's, where the points are from its knee joint with the way out as the third axis, and how far inward the leg's own reach at each level."""
    carriers = [worn.CARRIERS.index(f"{part}.{side}") for part in (*go.LOW, "thigh")]
    at = (now - one.there[side][KNEE]) * [1.0, 1.0, SIGNS[side]]
    mine = at[np.isin(one.shares.argmax(axis=1), carriers)]
    reach = np.array([-mine[near, RIGHT].min() if (near := np.abs(-mine[:, UP] - level) < AROUND).any() else np.nan for level in LEVELS])
    return one.shares[:, carriers].sum(axis=1), at, reach


def smooth(share: Array) -> Array:
    """A share between nothing and one with its two ends made level, so that what goes by it starts and stops without a step."""
    out: Array = share**2 * (3 - 2 * share)
    return out


def evened(values: Array) -> Array:
    """Amounts by level with every step between two levels taken out."""
    wide = np.arange(-int(4 * EVEN), int(4 * EVEN) + 1)
    bell = np.exp(-((wide / EVEN) ** 2) / 2)
    return np.convolve(np.pad(values, len(wide) // 2, mode="edge"), bell / bell.sum(), mode="valid")


def alike(one: worn.Hung, straight: Array) -> tuple[worn.Hung, dict[str, Any]]:
    """The skin with the inner side of each leg drawn in to the thinner of the two about the knee, as they are with both legs hanging straight."""
    carried = one.carried(straight)
    now = skin.skinned(one.points, one.shares, carried)
    legs = {side: inner(one, now, side) for side in worn.SIDES}
    thinner = np.fmin(*(reach for _, _, reach in legs.values()))
    points, moves = one.points.copy(), {}
    for side, (share, at, reach) in legs.items():
        amount = evened(np.nan_to_num(reach - thinner) * np.interp(LEVELS, *np.array(FADE).T))
        below = -at[:, UP]
        half = np.maximum(np.interp(below, LEVELS, np.nan_to_num(reach, nan=1.0)), hollow.THIN)
        far = np.interp(below, LEVELS, amount) * np.clip(-at[:, RIGHT] / half, 0.0, 1.0) * smooth(np.clip(share, 0.0, 1.0))
        some = np.flatnonzero(far)
        by = np.zeros((len(some), 3))
        by[:, RIGHT] = SIGNS[side] * far[some]
        # What a point has to be moved at rest to be moved so where the bones carry it.
        turned = np.einsum("nk,kij->nij", one.shares[some], carried)[:, :3, :3]
        points[some] += np.linalg.solve(turned, by[:, :, None])[:, :, 0]
        moves[side] = float(far.max())
    made = replace(one, points=points)
    after = skin.skinned(points, one.shares, carried)
    told = {
        "below_the_knee_m": [float(level) for level in LEVELS[::10]],
        "inward_m": {name: {side: [None if np.isnan(reach) else float(reach) for reach in inner(some, there, side)[2][::10]] for side in worn.SIDES} for name, some, there in (("was", one, now), ("now", made, after))},
        "moved_m": moves,
    }
    return made, told


def needs(asked: Asked, points: Array, shares: Array, frames: Array) -> tuple[Array, Array]:
    """How far out each point of the belly is past the right leg's inner side and past the left's, the most over some frames, and the sum of where every point was, all in the body's own frame."""
    body = np.unique(asked.parts.body)
    out, total = np.full((len(SIGNS), len(body)), -np.inf), np.zeros_like(points)
    for matrices in frames:
        there = moved(skin.skinned(points, shares, matrices), np.linalg.inv(matrices[BODY])) - asked.middle
        total += there
        for k, (side, sign) in enumerate(SIGNS.items()):
            seen = there * [1.0, 1.0, sign]
            np.maximum(out[k], hollow.past(asked.grid, seen[body], seen[asked.legs[side]]), out=out[k])
    return out, total


def most_needed(asked: Asked, one: worn.Hung, frames: Array, jobs: int) -> tuple[Array, Array]:
    """The same over all of the frames, several shares of them at once, and where each point is on the average."""
    found = worn.each(partial(needs, asked, one.points, one.shares), np.array_split(frames, min(len(frames), 2 * jobs)), jobs)
    return np.stack([some for some, _ in found]).max(axis=0), np.stack([total for _, total in found]).sum(axis=0) / len(frames)


def by_side(past: Array) -> dict[str, float]:
    return {side: float(most) for side, most in zip(SIGNS, past.max(axis=1), strict=True)}


def wide(asked: Asked, points: Array, where: Array) -> float:
    """How wide the body is from side to side, as far ahead and as high as a place."""
    body = (points - asked.middle)[asked.parts.body]
    row, column = (int(np.round(place[0])) for place in asked.grid.places(where[None]))
    return float(sum(hollow.over(asked.grid, body * [1.0, 1.0, sign])[row, column] for sign in SIGNS.values()))


def hollowed(asked: Asked, one: worn.Hung, frames: Array, jobs: int) -> tuple[worn.Hung, dict[str, Any]]:
    """The skin with its belly drawn in, alike on both sides, until no leg is past it at any of the frames.

    The artist's own pose has one leg ahead of the other, and the walk takes the
    skin of the flanks with the legs. So how far a point gives goes by where the
    walk has it on the average, and not by where it is at rest.

    Only the skin's own points are asked, which on the adult are about two
    centimetres apart. Whether a leg is in the belly between them is what the
    table's count says, which asks the whole surface at every frame.
    """
    held = smooth(np.interp(one.shares[:, BODY], HELD, (0.0, 1.0)))
    points, body = one.points.copy(), np.unique(asked.parts.body)
    first: dict[str, float] = {}
    worst: dict[str, float] = {}
    for turn in range(TURNS + 1):
        past, usual = most_needed(asked, replace(one, points=points), frames, jobs)
        worst = by_side(past)
        first = first or worst
        if max(worst.values()) <= -SPARE / 2:
            break
        if turn == TURNS:
            fail(f"after {TURNS} turns the belly is still {max(worst.values()):.4f} m past a leg")
        deep = hollow.spread(asked.grid, hollow.highest(asked.grid, usual[body], past.max(axis=0) + SPARE), REACH)
        for sign in SIGNS.values():
            seen, rest = usual * [1.0, 1.0, sign], sign * (points - asked.middle)[:, RIGHT]
            mine = np.flatnonzero((seen[:, RIGHT] > 0) & (rest > 0))
            by = hollow.drawn_in(asked.grid, seen[mine], hollow.over(asked.grid, seen[asked.parts.body]), deep, held[mine])
            points[mine, RIGHT] -= sign * np.minimum(by, rest[mine])
    given = np.abs(points - one.points)[:, RIGHT]
    where = one.points[given.argmax()] - asked.middle
    table = {"past_m": first, "drawn_in_m": float(given.max()), "ahead_m": float(where[0]), "above_m": float(where[UP]), "wide_m": {name: wide(asked, some, where) for name, some in (("was", one.points), ("now", points))}}
    return replace(one, points=points), table | {"reach_m": REACH, "frames": len(frames), "turns": turn, "left_m": -max(worst.values())}


def rows_of(parts: go.Parts, skins: Mapping[str, tuple[Array, Array]], job: tuple[str, bool, Array]) -> tuple[float, ...]:
    """One frame of one of the skins, as Bones V26 asked it. What of the thighs is folded in takes longest, and is asked only where it is told."""
    name, folds, matrices = job
    now = skin.skinned(*skins[name], matrices)
    return (*go.sunk(parts, now), go.folded(parts, now) if folds else np.nan)


def every(parts: go.Parts, skins: Mapping[str, tuple[Array, Array]], wanted: Mapping[T, tuple[str, bool, Array]], jobs: int) -> dict[T, Array]:
    """The same of every frame of each thing wanted, all of them at once."""
    found = worn.each(partial(rows_of, parts, skins), [(name, folds, matrices) for name, folds, frames in wanted.values() for matrices in frames], jobs)
    ends = np.cumsum([len(frames) for _, _, frames in wanted.values()])
    return dict(zip(wanted, np.split(np.array(found), ends[:-1]), strict=True))


def pierced(asked: Asked, now: Array, bones: Array) -> list[bool]:
    """Whether any of the hip bones' points is inside each leg's skin below the thigh, wherever both are."""
    out = []
    for side in worn.SIDES:
        faces, rims = asked.closed[side]
        out.append(bool((skin.around(bones, np.vstack([now, *(now[rim].mean(axis=0) for rim in rims)]), faces) > 0).any()))
    return out


def cost(asked: Asked, some: Mapping[str, worn.Asked], out: float, job: tuple[str, bool, Array, Array]) -> dict[str, Any]:
    """What a skin leaves of the bones uncovered and of the legs in each other in one frame, with each leg set so far out. How far each bone is out takes longest, and is asked only of a whole frame."""
    name, whole, matrices, world = job
    mine = some[name]
    pelvis, bones = mine.bones["hips"]
    found = {"hips": pierced(asked, skin.skinned(mine.hung.points, mine.hung.shares, matrices), moved(bones, world[pelvis])), "through": worn.through(mine, (world, out))}
    return found | ({what: item for what, item in worn.measured(mine, (world, out)).items() if what in ("outside", "far")} if whole else {})


def costs(asked: Asked, skins: Mapping[str, worn.Hung], carried: Array, worlds: Array, shapes: Mapping[str, Any], out: float, jobs: int) -> dict[str, Any]:
    """What each skin leaves of the bones uncovered and of the legs in each other, over one walk."""
    some = {name: worn.ready(one, shapes) for name, one in skins.items()}
    frames = [(k % EVERY == 0, matrices, world) for k, (matrices, world) in enumerate(zip(carried, worlds, strict=True))]
    found = worn.each(partial(cost, asked, some, out), [(name, *frame) for name in some for frame in frames], jobs)
    table: dict[str, Any] = {"hip_bones": {}, "bones": {}, "through": {}}
    for k, (name, mine) in enumerate(some.items()):
        rows = found[k * len(frames) : (k + 1) * len(frames)]
        whole = [row for row in rows if "far" in row]
        table["hip_bones"][name] = {side: sum(row["hips"][j] for row in rows) for j, side in enumerate(worn.SIDES)}
        table["bones"][name] = {bone: {"outside": float(max(row["outside"][bone] for row in whole)), "far_m": float(max(row["far"][bone] for row in whole))} for bone in mine.bones}
        table["through"][name] = worn.counted([row["through"] for row in rows])
    return table


def kinds(cut: Mapping[str, Any]) -> np.ndarray:
    """What each point of a slice is in: nothing, a leg, the body, or both, as nothing to three."""
    whole, body = cut["whole"], cut["body"]
    out: np.ndarray = np.where(whole < 1, 0, np.where(~body, 1, np.where(whole > 1, 3, 2))).astype(np.uint8)
    return out


def sliced(parts: go.Parts, skins: Mapping[str, tuple[Array, Array]], middle: Array, level: float, fine: float, job: tuple[str, Array]) -> np.ndarray:
    """One skin in one frame, cut level so far above the lowest of its belly."""
    name, matrices = job
    return kinds(go.slice_of(parts, skin.skinned(*skins[name], matrices), moved(middle[None], matrices[BODY])[0], level, fine))


def study(one: worn.Hung, parts: go.Parts, carried: Mapping[str, Array], worlds: Array, straight: Array, own: tuple[Array, Mapping[str, Array]], shapes: Mapping[str, Any], cut: tuple[float, int], jobs: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    """The mended skin and what it does. `carried` has the skin's matrices by walk and case, `worlds` the bones of the new walk, `own` the skin's shares of the artist's rig and its clips, and `cut` how high the slices are cut and in which frame."""
    asked, out = ready(one, parts), (one.hips[0] - one.hips[1]) / 2
    even, legs = alike(one, straight)
    frames = np.concatenate([*(carried[f"{name}.set_out"][::EVERY] for name in WALKS), one.carried(straight, out)[None]])
    past = by_side(most_needed(asked, one, frames, jobs)[0])
    made, belly = hollowed(asked, even, frames, jobs)
    belly["past_m"] = {"was": past, "legs": belly["past_m"]}

    shares, clips = own
    skins = {"legs": (even.points, one.shares), "now": (made.points, one.shares), "artist": (made.points, shares)}
    wanted: dict[tuple[str, ...], tuple[str, bool, Array]] = {("legs", name): ("legs", False, carried[f"{name}.set_out"]) for name in WALKS}
    wanted |= {("now", case, name): ("now", case == "set_out", carried[f"{name}.{case}"]) for case in CASES for name in WALKS}
    wanted |= {("now", "artist", name): ("artist", False, clip) for name, clip in clips.items()}
    rows = every(parts, skins, wanted, jobs)
    table: dict[str, Any] = {
        "legs": legs,
        "belly": belly,
        "sunk": {"legs": {name: go.told(rows["legs", name]) for name in WALKS}, "now": {case: {name: go.told(rows["now", case, name]) for name in some} for case, some in (*((case, WALKS) for case in CASES), ("artist", clips))}},
        "folded": {name: [float(np.median(rows["now", "set_out", name][:, -1])), float(rows["now", "set_out", name][:, -1].max())] for name in WALKS},
        **costs(asked, {"was": one, "now": made}, carried[f"{NOW}.set_out"], worlds, shapes, out, jobs),
    }
    least, most, _ = stretch.pulled(one.points, made.points, one.faces)
    size, _ = go.sizes(one.points[one.faces])
    far = np.linalg.norm(made.points - one.points, axis=1) > 1e-3
    pulled, squeezed = stretch.shares(one.points, made.points, one.faces, PULLED)
    table["whole"] = {
        "holds_m3": {name: clear.volume(some.points, one.faces) for name, some in (("was", one), ("legs", even), ("now", made))},
        "moved_m2": float(size[far[one.faces].any(axis=1)].sum()),
        "of_m2": float(size.sum()),
        "pulled": pulled,
        "squeezed": squeezed,
        "longest": float(most.max()),
        "shortest": float(least.min()),
    }

    level, frame = cut
    skins, walk = {"was": (one.points, one.shares), **skins}, carried[f"{NOW}.set_out"]
    cutter = partial(sliced, parts, skins, asked.middle, level)
    shown: dict[str, Any] = {"points": made.points, "legs": even.points}
    shown |= {f"{name}.slice": cutter(go.FINE, (name, walk[frame - 1])) for name in ("was", "legs", "now")}
    film = np.array(worn.each(partial(cutter, FILM_FINE), [(name, matrices) for name in ("was", "now") for matrices in walk], jobs))
    shown |= {"was.film": film[: len(walk)], "now.film": film[len(walk) :]}
    return table, shown


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    told = json.loads(args.told.read_text(encoding="utf-8"))
    adult, done, film, kept = (walks.held(path) for path in (args.adult, args.round, args.poses, args.kept))
    mark = clear.marked(film, [str(name) for name in film["walks"]])
    if mark != str(film["marked"]) or mark != told["source"]["poses_sha256"] or mark != str(kept["marked"]):
        fail("the poses are not the ones the saved table and the skin's matrices were made from")
    if any(str(held["study_sha256"]) != told["source"]["adult"]["sha256"] for held in (adult, done, kept)):
        fail("the skin is not the one Bones V26 asked")
    raw = worn.hung(adult, film, film, NAMES[go.WAS])
    one = before.rounded(raw, done)
    begins = float(adult["heads"][[str(name) for name in adult["bones"]].index(go.TAIL), go.AHEAD])
    carried = {f"{name}.{case}": kept[f"{NAMES[name]}.{case}.carried"] for name in WALKS for case in CASES}
    clips = {name[len("clip.") :]: np.asarray(adult[name], dtype=np.float64) for name in sorted(adult) if name.startswith("clip.")}
    worlds = last.strides(film)[NAMES[NOW]].worlds
    cut = (told["slice"]["above_the_belly_m"], told["sunk"]["set_out"][NOW]["deepest_frame"])
    found, shown = study(one, go.parted(one, begins), carried, worlds, worn.straight(film, NAMES[go.WAS]), (go.own_shares(adult, raw, done), clips), film, cut, args.jobs)
    found["sunk"] = {"was": told["sunk"], **found["sunk"]}
    found["folded"] = {"was": {name: told["folded"][name] for name in WALKS}, "now": found["folded"]}
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {**{key: told["source"][key] for key in ("leg", "adult")}, "poses_sha256": mark, "tables": {"told": told["version"]}},
        "walks": told["walks"],
        **tidy(found, worn.WRITTEN),
    }
    was, now = (found["sunk"][name]["set_out"][NOW] for name in ("was", "now"))
    said = "bones room: a knee was in the belly in {} of {} frames, {:.1f} cm deep at the most, and is now in {}, {:.1f} cm deep; the belly was drawn in by {:.1f} cm at the most".format(
        was["sunk"], was["frames"], 100 * was["deep_m"][1], now["sunk"], 100 * now["deep_m"][1], 100 * found["belly"]["drawn_in_m"]
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=worn.AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(said + f" · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.mended.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.mended, **shown, marked=mark, study_sha256=adult["study_sha256"])
    print(said)


if __name__ == "__main__":
    main()
