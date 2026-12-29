"""Let the published leg bones move the adult's own skin, and say where the two do not fit.

    python tools/bones_skin.py            # write the table and the arrays for the picture tool
    python tools/bones_skin.py --verify   # fail unless the saved table is what is found

Until now the adult's skin has only been moved by the artist's rig. Its
lengths were fitted to a published skeleton, but no bone was ever inside
it while it moved. Here the skin of the thirteenth refit, with every share
as the rig holds it, is hung on the leg bones of the published model and
taken through the walk that the hip walk study made for them with the hips
as wide as the scanned hip sets them.

Each bone of the rig's leg is laid once on the bone that answers it: joint
on joint, stretched along itself to the same length, no thicker, and
rolled so that both legs fold about the same axis. Which place on a
published bone answers a joint of the rig is told by the rule the refits
used to put that joint there. From then on the skin goes where the
published bones go. The body, tail, head and arms go with the published
pelvis and do not bend.

Then it is asked, at every frame, how much of each bone lies outside the
skin and how far, whether the skin of one leg passes through that of the
other, and how far the sole lies under the ground the bones walk on. The
last two are asked again with the legs set as far out as the skin's own
hips are, which takes the thigh bones out of their sockets and is a test
of the skin and not a pose. Last, it is asked how far the skin would slide
off the bones if it turned about the joints where the refits' rule puts
them, and not where the published model has them.

It reads what `tools/bones_skin_read.py` wrote of the adult, the walk's
poses and the bones' shapes, all under `build/`. It changes none of them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from bodyvolume.skeleton import centre_of_volume
from bones import clear, skin
from bones.simm import Array, moved
from bones.table import differing, dump, named, tidy
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v16"
ADULT = ROOT / "build" / "bones" / "v16" / "adult.npz"
FILM = ROOT / "build" / "bones" / "v11" / "film.npz"
SHAPES = ROOT / "build" / "bones" / "v12" / "clear.npz"
WALKED = ROOT / "docs" / "bones" / "v11" / "walk.json"
CLEARED = ROOT / "docs" / "bones" / "v12" / "clear.json"
OUT = ROOT / "docs" / "bones" / "v16" / "skin.json"
WORN = ROOT / "build" / "bones" / "v16" / "worn.npz"

# The walk with the hips at the scanned width and the mass centre midway between them, and the case of the hip walk study it is of.
WALK, CASE = "wide_midline.0", "wide_midline"
UP, RIGHT = 1, 2
SIDES = ("R", "L")
# For each side the published model's thigh, shank, metatarsus and toes, and the segment whose own nought is the joint the toes turn about.
LEGS: dict[str, dict[str, str]] = {
    "R": {"thigh": "femur", "shin": "tibiotarsus", "metatarsus": "meta", "toes": "pes", "toe_base": "phalanx1"},
    "L": {"thigh": "femur_L", "shin": "tibiotarsus_L", "metatarsus": "meta_L", "toes": "pes_L", "toe_base": "phalanx1_L"},
}
PELVIS = "pelvis"
HIPS = ("ilium_R3", "ilium_L3", "pubis3", "ischium_R3", "ischium_L3")
PARTS = ("thigh", "shin", "metatarsus", "toes")
# The helpers that take half of a joint's fold: the bones each lies between.
HELPERS = {"hip": ("body", "thigh"), "knee": ("thigh", "shin")}
# The joints down the rig's leg, by the bone whose head each is, and the bone whose tail ends it.
HEADS = ("DEF-thigh.{}", "DEF-shin.{}", "DEF-metatarsus.{}", "DEF-toe.III.01.{}")
TIP = "DEF-toe.III.04.{}"
JOINTS = ("hip", "knee", "ankle", "toe_base")
# What of the skin is asked whether it passes through the same of the other leg.
GROUPS = {"thighs": ("thigh", "hip"), "shanks": ("shin", "knee"), "feet": ("metatarsus", "toes")}
# How finely a bone's own points are thinned before they are asked for, in metres.
THIN = 0.02
# How far out each leg is set, in metres, when it is asked how far apart the legs would need to be, and which frames are asked.
SET_OUT = tuple(round(0.05 * k, 2) for k in range(11))
EVERY = 6
WRITTEN = 6
AGREES = 1e-6
# How near the hips' width found here must be to the one the walking study wrote down.
STANDS = 1e-6
JOBS = max(1, min(8, (os.cpu_count() or 2) - 1))

T = TypeVar("T")
R = TypeVar("R")

ABOUT = {
    "units": "metres, cubic metres, degrees, and shares between nothing and one",
    "axes": "the joint file's: X forward, Y up, Z to the animal's right, with the ground the published feet walk on at nothing up",
    "skin": "the adult's of the thirteenth refit, its rig at rest and every shape key as the study holds it; each point's shares are the rig's own",
    "laid": "each bone of the rig's leg laid on the published bone that answers it, joint on joint and stretched along itself alone: how long it is in the rig,"
    " how long there, and the one over the other. The toes are one bone here, from their base to the tip of the third toe",
    "joints": "where the refits' rule puts each joint on the published bones hanging straight, and how far that is from the joint centre the published model"
    " turns them about; the rule was not used for the toes' base, whose joint centre is the model's",
    "body": "everything that is not a leg goes with the published pelvis, shifted so that the middles between the hips agree, and neither turned, bent nor sized",
    "hips": "how far apart the rig's hips are, how far apart the same rule puts them on the published bones, and how far out each leg would have to be set to"
    " bring the second to the first",
    "cases": "as_scanned has the legs where the walk has them, and set_out has each as far out as hips says, with the thigh bones out of their sockets",
    "outside": "of each bone's points, no two in one cube 2 cm wide, the share that lies outside the closed skin, the least and the most over the walk; how far"
    " the farthest lies from the skin, in which frame, and where that point is with the leg hanging straight",
    "through": "the frames in which a triangle of one leg's skin shares a line with one of the other's: of any part, and of like with like",
    "apart": "as the legs are set farther out, 5 cm at a time for each leg, the same count over every sixth frame; clear is the first of them with none, asked of every frame",
    "sole": "while a foot is down, how high the lowest point of its skin is, how high that of its bones is, and how far the one is under the other, the least"
    " and the most over the walk. Nothing up is the ground of the joint file, which is a frame under the toe and not the underside of a bone",
    "feet_wide": "how far each foot reaches to the left and to the right of the base of its third toe with the leg hanging straight; the published foot has the"
    " bones of the third toe alone",
    "volume": "what the closed skin holds, with every skin that passes through itself counted twice there",
    "slide": "how far each bone's skin would be from where it is here if the leg turned by the same angles about the joints where the refits' rule puts them;"
    " nothing with the leg hanging straight",
    "artist": "the same skin moved by its own rig in the two clips no refit turned a knee in",
    "not_measured": "the skin of a leg against the belly or the tail, and any one part's folds against itself; the tail, which hangs in the adult and lies"
    " straight in the scan; whether the skin is as thick over the bones as an animal's was, which nothing here can say",
}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--adult", type=Path, default=ADULT, help="the adult's skin and rig, from tools/bones_skin_read.py")
    parser.add_argument("--film", type=Path, default=FILM, help="the walks' poses, from tools/bones_hip_walk.py")
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones' shapes in their own frames, from tools/bones_clear.py")
    parser.add_argument("--walked", type=Path, default=WALKED, help="the hip walk study's table, which the poses have to be those of")
    parser.add_argument("--cleared", type=Path, default=CLEARED, help="the clearance study's table, which names the poses by their mark")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--worn", type=Path, default=WORN, help="where the skin's matrices are written for the picture tool")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many frames are measured at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def holds(bones: Sequence[str]) -> dict[str, str]:
    """The carrier each bone of the rig goes with: a part of one leg, a helper at one of its joints, or the body."""
    out = {}
    for name in bones:
        stem, _, side = name.rpartition(".")
        part = "body"
        if side in SIDES:
            if stem in ("DEF-thigh", "DEF-shin", "DEF-metatarsus"):
                part = stem[len("DEF-") :]
            elif stem in ("DEF-hip_helper", "DEF-knee_helper"):
                part = stem[len("DEF-") : -len("_helper")]
            elif stem.startswith("DEF-toe."):
                # The first toe hangs on the metatarsus and does not reach the ground.
                part = "metatarsus" if stem.startswith("DEF-toe.I.") else "toes"
        out[name] = "body" if part == "body" else f"{part}.{side}"
    return out


CARRIERS = ("body", *(f"{part}.{side}" for side in SIDES for part in (*PARTS, *HELPERS)))


def ruled(shapes: Mapping[str, Array]) -> Array:
    """The hip, knee and ankle of a leg that hangs straight, by the refits' rule: level half way between the end of one bone and the start of the next, over the middle of the lower one."""
    thigh, shin, metatarsus = (shapes[name] for name in PARTS[:3])
    levels = (thigh[:, UP].max(), (thigh[:, UP].min() + shin[:, UP].max()) / 2, (shin[:, UP].min() + metatarsus[:, UP].max()) / 2)
    out = np.array([centre_of_volume(points) for points in (thigh, shin, metatarsus)])
    out[:, UP] = levels
    return out


@dataclass(frozen=True)
class Hung:
    """The adult's skin hung on the published bones."""

    points: Array
    faces: skin.Faces
    # For each point, the share each carrier holds of it.
    shares: Array
    # What takes the skin at rest into each published segment's own frame, by carrier; the helpers have none of their own.
    onto: dict[str, Array]
    segments: dict[str, str]
    order: tuple[str, ...]
    # The rig's own joints, down each leg to the tip of the third toe.
    own: dict[str, Array]
    # Where those lie on the published bones hanging straight, and the published joint centres.
    there: dict[str, Array]
    centres: dict[str, Array]
    laid: dict[str, dict[str, float]]

    @property
    def hips(self) -> tuple[float, float]:
        """How far apart the rig's hips are, and how far apart the same rule puts them on the published bones."""
        mine, theirs = (float(joints["R"][0, RIGHT] - joints["L"][0, RIGHT]) for joints in (self.own, self.there))
        return mine, theirs

    def carried(self, world: Array, out: float = 0.0) -> Array:
        """The matrix of every carrier with the published segments at `world`, each leg set `out` to its own side."""
        at = {name: world[k] for k, name in enumerate(self.order)}
        found = {"body": at[PELVIS] @ self.onto["body"]}
        for side, sign in zip(SIDES, (1.0, -1.0), strict=True):
            away = skin.shifted(np.array([0.0, 0.0, sign * out]))
            for part in PARTS:
                name = f"{part}.{side}"
                found[name] = away @ at[self.segments[name]] @ self.onto[name]
            for joint, (before, behind) in HELPERS.items():
                first = found["body" if before == "body" else f"{before}.{side}"]
                found[f"{joint}.{side}"] = skin.between(first, found[f"{behind}.{side}"], self.own[side][JOINTS.index(joint)])
        return np.array([found[name] for name in CARRIERS])


def straight(film: Mapping[str, Any]) -> Array:
    """Where the published segments are with the legs hanging straight and as far apart as the walk has them, which is farther than the file has them."""
    order = [str(name) for name in film["segments"]]
    out = np.array(film["rest"], dtype=np.float64)
    right, left = order.index(LEGS["R"]["thigh"]), order.index(LEGS["L"]["thigh"])
    world = np.asarray(film[f"{WALK}.world"], dtype=np.float64)[0]
    more = float(np.linalg.norm(world[right, :3, 3] - world[left, :3, 3])) - float(out[right, RIGHT, 3] - out[left, RIGHT, 3])
    for side, sign in zip(SIDES, (0.5, -0.5), strict=True):
        for name in LEGS[side].values():
            out[order.index(name), RIGHT, 3] += sign * more
    return out


def hung(adult: Mapping[str, Any], film: Mapping[str, Any], shapes: Mapping[str, Any]) -> Hung:
    """Lay the adult's rig on the published bones as they hang straight."""
    order = tuple(str(name) for name in film["segments"])
    rest = dict(zip(order, straight(film), strict=True))
    bones = [str(name) for name in adult["bones"]]
    at = {name: k for k, name in enumerate(bones)}
    first, faces = skin.welded(adult["points"], adult["faces"])
    if skin.unmatched(faces):
        raise SystemExit("bones skin: the adult's skin is not closed once its split points are taken as one")
    own, there, centres, onto, laid, segments = {}, {}, {}, {}, {}, {}
    for side, leg in LEGS.items():
        hanging = {part: moved(np.asarray(shapes[f"shape.{leg[part]}.corners"], dtype=np.float64), rest[leg[part]]) for part in PARTS}
        toes = hanging["toes"]
        base = rest[leg["toe_base"]][:3, 3]
        there[side] = np.vstack([ruled(hanging), base, toes[np.argmax(toes[:, 0])]])
        centres[side] = np.array([rest[leg[name]][:3, 3] for name in ("thigh", "shin", "metatarsus", "toe_base")])
        own[side] = np.array([*(adult["heads"][at[name.format(side)]] for name in HEADS), adult["tails"][at[TIP.format(side)]]], dtype=np.float64)
        # The thigh and shank fold about the knee, and the metatarsus and toes about the toes' base. The published hinges turn about the file's own third axis.
        knee, toe = skin.folding(*own[side][0:3]), skin.folding(*own[side][2:5])
        for k, part in enumerate(PARTS):
            mine = skin.Line(own[side][k], own[side][k + 1], knee if k < 2 else toe)
            theirs = skin.Line(there[side][k], there[side][k + 1], np.array([0.0, 0.0, 1.0]))
            name = f"{part}.{side}"
            segments[name] = leg[part]
            onto[name] = np.linalg.inv(rest[leg[part]]) @ skin.laid(mine, theirs)
            laid[name] = {"rig_m": mine.length, "bones_m": theirs.length, "stretch": theirs.length / mine.length}
    middle = [(joints["R"][0] + joints["L"][0]) / 2 for joints in (own, there)]
    onto["body"] = np.linalg.inv(rest[PELVIS]) @ skin.shifted(middle[1] - middle[0])
    held = skin.gathered(np.asarray(adult["shares"], dtype=np.float64), bones, holds(bones), CARRIERS)
    return Hung(np.asarray(adult["points"], dtype=np.float64)[first], faces, held[first], onto, segments, order, own, there, centres, laid)


def sorted_out(one: Hung) -> dict[str, skin.Faces]:
    """The triangles of each part of each leg's skin, and of the whole leg: those whose three corners are all held most by its carriers."""
    most = one.shares.argmax(axis=1)[one.faces]
    out = {}
    for side in SIDES:
        whole = [k for k, name in enumerate(CARRIERS) if name.endswith(f".{side}")]
        out[f"leg.{side}"] = one.faces[np.isin(most, whole).all(axis=1)]
        for group, parts in GROUPS.items():
            mine = [CARRIERS.index(f"{part}.{side}") for part in parts]
            out[f"{group}.{side}"] = one.faces[np.isin(most, mine).all(axis=1)]
    return out


def surface(points: Array, faces: skin.Faces) -> clear.Shape:
    """Some triangles of a skin as a surface of their own, with no more points than they use."""
    used, by = np.unique(faces, return_inverse=True)
    return clear.Shape(points[used], by.reshape(-1, 3).astype(np.int64), np.empty((0, 3)))


def crossings(points: Array, faces: Mapping[str, skin.Faces]) -> list[int]:
    """How many pairs of triangles, one of each leg's skin, pass through each other: of the whole leg, and of each part with the like part."""
    return [clear.crossed(surface(points, faces[f"{group}.R"]), surface(points, faces[f"{group}.L"]))[0] for group in ("leg", *GROUPS)]


@dataclass(frozen=True)
class Asked:
    """What every frame is asked of: the skin, its triangles by part, and the bones' thinned points in their own segments' frames."""

    hung: Hung
    faces: dict[str, skin.Faces]
    bones: dict[str, tuple[int, Array]]
    lowest: dict[str, tuple[int, Array]]


def ready(one: Hung, shapes: Mapping[str, Any]) -> Asked:
    bones, lowest = {}, {}
    for side, leg in LEGS.items():
        for part in PARTS:
            corners = np.asarray(shapes[f"shape.{leg[part]}.corners"], dtype=np.float64)
            bones[f"{part}.{side}"] = (one.order.index(leg[part]), corners[skin.thinned(corners, THIN)])
            if part == "toes":
                lowest[side] = (one.order.index(leg[part]), corners)
    corners = np.vstack([np.asarray(shapes[f"shape.{name}.corners"], dtype=np.float64) for name in HIPS])
    bones["hips"] = (one.order.index(PELVIS), corners[skin.thinned(corners, THIN)])
    return Asked(one, sorted_out(one), bones, lowest)


def measured(asked: Asked, job: tuple[Array, float]) -> dict[str, Any]:
    """One frame: how much of each bone is outside the skin and how far, what of the legs passes through what, how low each sole is, and what the skin holds."""
    world, out = job
    one = asked.hung
    now = skin.skinned(one.points, one.shares, one.carried(world, out))
    share, far, where = {}, {}, {}
    for name, (k, points) in asked.bones.items():
        sign = {"R": 1.0, "L": -1.0}.get(name.rpartition(".")[2], 0.0)
        there = moved(points, skin.shifted(np.array([0.0, 0.0, sign * out])) @ world[k])
        outside = skin.around(there, now, one.faces) < 1
        share[name] = float(outside.mean())
        away = skin.off(there[outside], now, one.faces)
        far[name] = float(away.max()) if len(away) else 0.0
        where[name] = int(np.flatnonzero(outside)[away.argmax()]) if len(away) else None
    return {
        "outside": share,
        "far": far,
        "where": where,
        "through": crossings(now, asked.faces),
        "sole": [float(now[np.unique(asked.faces[f"feet.{side}"]), UP].min()) for side in SIDES],
        "bone": [float(moved(asked.lowest[side][1], world[asked.lowest[side][0]])[:, UP].min()) for side in SIDES],
        "volume": clear.volume(now, one.faces),
    }


def through(asked: Asked, job: tuple[Array, float]) -> list[int]:
    """What of the legs passes through what in one frame, and nothing else."""
    one = asked.hung
    return crossings(skin.skinned(one.points, one.shares, one.carried(*job)), asked.faces)


def clipped(points: Array, shares: Array, faces: Mapping[str, skin.Faces], matrices: Array) -> list[int]:
    """The same with the skin moved by its own rig."""
    return crossings(skin.skinned(points, shares, matrices), faces)


def each(job: Callable[[T], R], asked: Sequence[T], jobs: int) -> list[R]:
    """One answer for each thing asked, in the order asked, several at once if more than one job is allowed."""
    if jobs <= 1 or len(asked) <= 1:
        return [job(one) for one in asked]
    with ProcessPoolExecutor(max_workers=min(jobs, len(asked))) as pool:
        return list(pool.map(job, asked, chunksize=max(1, len(asked) // (4 * jobs))))


def counted(rows: Sequence[Sequence[int]]) -> dict[str, int]:
    """In how many frames something passes through something: of the whole leg, and of each part."""
    return {name: sum(row[k] > 0 for row in rows) for k, name in enumerate(("any", *GROUPS))}


def spread(values: Sequence[float] | Array) -> list[float]:
    """The least and the most of some numbers."""
    return [float(np.min(values)), float(np.max(values))]


def summed(asked: Asked, rest: Array, found: Sequence[Mapping[str, Any]], down: NDArray[np.bool_], out: float) -> dict[str, Any]:
    """What a walk's frames come to."""
    bones = {}
    for name, (k, points) in asked.bones.items():
        far = [one["far"][name] for one in found]
        bones[name] = {"share": spread([one["outside"][name] for one in found]), "farthest_m": max(far), "frame": None, "at": None}
        if max(far) > 0:
            frame = int(np.argmax(far))
            bones[name] |= {"frame": frame + 1, "at": moved(points[found[frame]["where"][name]][None], rest[k])[0].tolist()}
    skins, toes = (np.array([one[name] for one in found]) for name in ("sole", "bone"))
    return {
        "set_out_m": out,
        "outside": bones,
        "through": {"frames": len(found), **counted([one["through"] for one in found])},
        "sole": {
            side: {"skin_m": spread(skins[down[:, k], k]), "bones_m": spread(toes[down[:, k], k]), "thick_m": spread((toes - skins)[down[:, k], k])}
            for k, side in enumerate(SIDES)
        },
        "volume_m3": spread([one["volume"] for one in found]),
    }


def slides(one: Hung, worlds: Array, rest: Array) -> dict[str, dict[str, Any]]:
    """How far each bone's skin would be from where it is here with the leg's turns made about the joints where the refits' rule puts them."""
    at = {name: k for k, name in enumerate(one.order)}
    away: dict[str, list[float]] = {f"{part}.{side}": [] for side in SIDES for part in PARTS}
    for world in worlds:
        carry = {name: world[k] @ np.linalg.inv(rest[k]) for name, k in at.items()}
        for side, leg in LEGS.items():
            about = skin.turned_about(list(one.there[side][:4]), [carry[leg[part]] for part in PARTS], carry[PELVIS])
            for part, mine in zip(PARTS, about, strict=True):
                away[f"{part}.{side}"].append(float(np.linalg.norm(mine[:3, 3] - carry[leg[part]][:3, 3])))
    return {name: {"slides_m": spread(values)} for name, values in away.items()}


def wide(points: Array, middle: float) -> list[float]:
    """How far some points reach to the left and to the right of a line."""
    return [float(points[:, RIGHT].min() - middle), float(points[:, RIGHT].max() - middle)]


def feet(one: Hung, faces: Mapping[str, skin.Faces], shapes: Mapping[str, Any], rest: Array) -> dict[str, Any]:
    """How wide each foot is with the leg hanging straight, in the skin and in the bones, to either side of the toes' base."""
    now = skin.skinned(one.points, one.shares, one.carried(rest))
    out = {}
    for side, leg in LEGS.items():
        middle = float(one.there[side][3, RIGHT])
        bones = moved(np.asarray(shapes[f"shape.{leg['toes']}.corners"], dtype=np.float64), rest[one.order.index(leg["toes"])])
        out[side] = {"skin_m": wide(now[np.unique(faces[f"feet.{side}"])], middle), "bones_m": wide(bones, middle)}
    return out


def study(adult: Mapping[str, Any], film: Mapping[str, Any], shapes: Mapping[str, Any], jobs: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the table holds, and the arrays the picture tool draws from."""
    one = hung(adult, film, shapes)
    asked = ready(one, shapes)
    worlds, down = np.asarray(film[f"{WALK}.world"], dtype=np.float64), np.asarray(film[f"{WALK}.down"], dtype=bool)
    rest = straight(film)
    mine, theirs = one.hips
    out = (mine - theirs) / 2
    cases, series = {}, {}
    for name, by in (("as_scanned", 0.0), ("set_out", out)):
        found = each(partial(measured, asked), [(world, by) for world in worlds], jobs)
        cases[name] = summed(asked, rest, found, down, by)
        series[f"{name}.carried"] = np.array([one.carried(world, by) for world in worlds])
        series[f"{name}.through"] = np.array([row["through"] for row in found])
        series[f"{name}.sole"] = np.array([row["sole"] for row in found])
    some = list(range(0, len(worlds), EVERY))
    counts = each(partial(through, asked), [(worlds[k], by) for by in SET_OUT for k in some], jobs)
    apart = [[by, *counted(counts[k * len(some) : (k + 1) * len(some)]).values()] for k, by in enumerate(SET_OUT)]
    # The least the legs were set out by with nothing passing through in any frame asked, and then in every frame.
    clean = next((by for by, row in zip(SET_OUT, apart, strict=True) if row[1] == 0), None)
    if clean is None:
        raise SystemExit("bones skin: the legs' skin passes through itself however far the legs are set out")
    parted = counted(each(partial(through, asked), [(world, clean) for world in worlds], jobs))
    # The artist's own clips, with the rig's own bones and shares.
    bones = [str(name) for name in adult["bones"]]
    first, _ = skin.welded(adult["points"], adult["faces"])
    shares = np.asarray(adult["shares"], dtype=np.float64)[first]
    clips = {}
    for key in sorted(name for name in adult if name.startswith("clip.")):
        frames = np.asarray(adult[key], dtype=np.float64)
        rows = each(partial(clipped, one.points, shares, asked.faces), list(frames), jobs)
        bases = [np.array([moved(one.own[side][3:4], matrix)[0, RIGHT] for matrix in frames[:, bones.index(HEADS[3].format(side))]]) for side in SIDES]
        clips[key[len("clip.") :]] = {"through": {"frames": len(frames), **counted(rows)}, "toe_bases_apart_m": spread(bases[0] - bases[1])}
    slid = slides(one, worlds, rest)
    table = {
        "adult": {"points": len(one.points), "triangles": len(one.faces), "volume_m3": clear.volume(one.points, one.faces)},
        "laid": one.laid,
        "joints": {
            side: {name: {"rule": one.there[side][k].tolist(), "centre": one.centres[side][k].tolist(), "apart_m": float(np.linalg.norm(one.there[side][k] - one.centres[side][k]))} for k, name in enumerate(JOINTS)}
            for side in SIDES
        },
        "hips": {"rig_m": mine, "bones_m": theirs, "each_leg_out_m": out, "joint_centres_m": float(one.centres["R"][0, RIGHT] - one.centres["L"][0, RIGHT])},
        "feet_wide": feet(one, asked.faces, shapes, rest),
        "cases": cases,
        "apart": {"columns": ["each_leg_out_m", "any", *GROUPS], "of_frames": len(some), "rows": apart, "clear": {"each_leg_out_m": clean, "frames": len(worlds), **parted}},
        "artist": clips,
        "slide": slid,
    }
    series["parted.carried"] = np.array([one.carried(world, clean) for world in worlds])
    series |= worn(one) | {"out": np.array([0.0, out, clean]), "cases": np.array(["as_scanned", "set_out", "parted"])}
    series |= {f"faces.{name}": faces for name, faces in asked.faces.items()}
    return table, series


def worn(one: Hung) -> dict[str, Any]:
    """The hung skin as arrays: the skin, what each carrier goes with, and the line of the rig it is drawn along."""
    follows, before, behind, onto, lines = [], [], [], [], []
    middle = (one.own["R"][0] + one.own["L"][0]) / 2
    for name in CARRIERS:
        part, _, side = name.partition(".")
        follows.append(PELVIS if name == "body" else one.segments.get(name, ""))
        before.append("")
        behind.append("")
        onto.append(one.onto.get(name, np.eye(4)))
        if part in HELPERS:
            first, second = HELPERS[part]
            before[-1], behind[-1] = "body" if first == "body" else f"{first}.{side}", f"{second}.{side}"
            k = JOINTS.index(part)
            lines.append([one.own[side][k], one.own[side][k] + (one.own[side][k + 1] - one.own[side][k]) / 4])
        elif part == "body":
            lines.append([middle, middle + np.array([1.0, 0.0, 0.0])])
        else:
            k = PARTS.index(part)
            lines.append([one.own[side][k], one.own[side][k + 1]])
    return {
        "points": one.points,
        "faces": one.faces,
        "shares": one.shares,
        "carriers": np.array(CARRIERS),
        "follows": np.array(follows),
        "before": np.array(before),
        "behind": np.array(behind),
        "onto": np.array(onto),
        "lines": np.array(lines),
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    walked, cleared = (json.loads(path.read_text(encoding="utf-8")) for path in (args.walked, args.cleared))
    with np.load(args.adult, allow_pickle=False) as held:
        adult = {name: held[name] for name in held.files}
    with np.load(args.film, allow_pickle=False) as held:
        film = {name: held[name] for name in held.files}
    with np.load(args.shapes, allow_pickle=False) as held:
        shapes = {name: held[name] for name in held.files}
    mark = clear.marked(film, [str(name) for name in film["walks"]])
    if mark != cleared["source"]["poses"]["sha256_of_matrices"] or mark != str(shapes["marked"]):
        raise SystemExit("bones skin: the walk's poses are not the ones the clearance study measured")
    found, series = study(adult, film, shapes, args.jobs)
    if abs(found["hips"]["joint_centres_m"] - walked["cases"][CASE]["hips_m"]) > STANDS:
        raise SystemExit("bones skin: the hips are not as wide as the walking study set them")
    kept = ("what", "doi", "paper", "file", "bytes", "sha256", "licence")
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {
            "leg": {key: cleared["source"]["leg"][key] for key in kept},
            "adult": {"study": "refit-v13", "sha256": str(adult["study_sha256"]), "from": named(args.adult, ROOT)},
            "tables": {"walked": walked["version"], "cleared": cleared["version"]},
            "poses": {"from": named(args.film, ROOT), "walk": WALK, "sha256_of_matrices": mark},
        },
        **tidy(found, WRITTEN),
    }
    scanned, aside = found["cases"]["as_scanned"], found["cases"]["set_out"]
    most = max((row["farthest_m"], name) for name, row in scanned["outside"].items())
    said = (
        f"bones skin: the farthest a bone comes out of the skin is {most[0]:.3f} m, at the {most[1]} · the legs' skin passes through itself in"
        f" {scanned['through']['any']} of {scanned['through']['frames']} frames with the hips as scanned and in {aside['through']['any']} with each leg"
        f" {aside['set_out_m']:.3f} m farther out"
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            raise SystemExit(f"bones skin: the saved table is not what was found: {gap}")
        print(said + f" · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.worn.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.worn, **series, marked=np.array(mark))
    print(said)


if __name__ == "__main__":
    main()
