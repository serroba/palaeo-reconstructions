"""Stand a Microraptor up in the chicken's skin, and hold its shin and its tail to fossils that kept theirs.

    python tools/bones_microraptor.py --chicken Chicken.zip --theropods Theropods.zip --volumes scripts.zip --lay
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_microraptor_view.py -- --join
    python tools/bones_microraptor.py --chicken Chicken.zip --theropods Theropods.zip --volumes scripts.zip

It is made the way `tools/bones_velociraptor.py` made the Velociraptor, from the
outlines Dempsey published of each of its bones, and only what is particular to
it is here. That way was tried on a tinamou there, and is not tried again.

Two things are otherwise. The tail is not given flesh by a guess: a fossil of
Anchiornis, a near relative, has the line of its skin kept, and there it lies
close to the bones of the tail. So this tail is its outline under an even skin.

And there is something to hold the draft to. Two fossils kept the edge of their
flesh along the shin, one of Anchiornis and one of Microraptor itself, and the
first kept it along the tail. How wide they are was read off the figures of the
two papers, as so much of the length of the shin. The same is measured here on
the joined skin. Nothing was fitted to them.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_mend as mended
import bones_tinamou as bird
import bones_velociraptor as draft
import bones_wing as folded
import numpy as np
from bodyvolume import skeleton
from bones import coat, cuts
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

# The three corners of every triangle of a skin, by their numbers.
Corners = NDArray[np.int64]

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v51"
OUT = ROOT / "docs" / "bones" / "v51" / "microraptor.json"
BUILD = ROOT / "build" / "bones" / "v51"
PIECES, SKIN = BUILD / "pieces.npz", BUILD / "skin.npz"
ANIMAL = "Microraptor"

PLAN = draft.Plan(
    name=ANIMAL,
    outlines={**draft.VELOCIRAPTOR.outlines, "forearm": ("Forearm",)},
    tail=("Tail1", "Tail2", "Tail3"),
    necks=("Neck",),
    over=1.0,
    arm=draft.VELOCIRAPTOR.arm,
    # Turned out a little, so that the feet stand clear of each other. In the outlines they are nearer together than the hips.
    inwards=-3.0,
    nose=8.0,
    spread=(15.0, 0.0, -10.0),
    bent=15.0,
    # The outlines have no first toe.
    toes={"IV": (7.0, 0.0), "III": (0.0, 0.0), "II": (-4.0, 55.0)},
    flesh=None,
    hips=(-12.0, -21.0),
    roots=(-55.0, -62.0),
    rear=(-23.0, 4.0),
    knuckles=(2.5, 3.5),
    nape=1.2,
    evened=True,
    straight=True,
    flat=12.0,
)

SOURCES: dict[str, Any] = {
    "base": mended.SOURCES["scan"],
    "outlines": {"doi": "10.6084/m9.figshare.27283401", "file": "Theropods.zip", "sha256": skeleton.THEROPODS_SHA256, "animal": ANIMAL},
    "volumes": bird.SOURCES["volumes"],
    "anchiornis": {"doi": "10.1038/ncomms14576", "figure": 1, "specimens": "the shin of STM-0-118 and STM-0-114, and the tail of STM-0-114 and STM-0-144"},
    "microraptor": {"doi": "10.1186/s12862-025-02372-0", "figure": 4, "specimens": "both shins of STM 6-86"},
}
# How wide the flesh is from front to back at so much of the way down the shin, and how deep the tail is so many shins behind the hip, all as so much of the length of the shin. Read off the figures by their colours, to about a hundredth.
FOSSILS: dict[str, dict[str, list[tuple[float, float]]]] = {
    "shin": {
        "anchiornis": [(0.25, 0.256), (0.4, 0.207), (0.5, 0.173), (0.6, 0.135), (0.7, 0.100), (0.8, 0.082), (0.9, 0.076)],
        "microraptor": [(0.35, 0.184), (0.45, 0.174), (0.5, 0.177), (0.55, 0.172), (0.65, 0.175), (0.75, 0.174), (0.85, 0.160)],
    },
    "tail": {"anchiornis": [(0.49, 0.140), (0.73, 0.110), (0.97, 0.104), (1.21, 0.098), (1.45, 0.092), (1.68, 0.092), (1.92, 0.080), (2.16, 0.074), (2.64, 0.062), (2.87, 0.051), (3.11, 0.039)]},
}

ABOUT = {
    **{name: draft.ABOUT[name] for name in ("units", "stood", "joints", "skin", "rule", "out", "chosen")},
    "laid": "how many times as long and as wide as the chicken's each of the Microraptor's bones is, by its hull",
    "flesh": draft.ABOUT["flesh"],
    "tails": "how far along the longest toe the middle would be over if the tail had half of a crocodilian's flesh, as the Velociraptor of Bones V50 was given, and if it had all of it",
    "fossils": "how wide the flesh is from front to back so far down the shin, and how deep the tail is so many shins behind the hip, each as so much of the length of the shin. First the place, then the fossil, then this draft at the same place. Read off the figures of the papers under source. Then how deep the outline of the tail's bones is by itself at the same places",
    "neck": "how many times the room of its bones' hull the chicken's neck holds, with the hull taken of the neck as it is bent and of the same neck straightened, then the lower quarter, the middle and the upper quarter of the authors' birds, and how many times as wide the Microraptor's neck is for the straightening",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones microraptor: {message}")


# Holding it to the fossils.


def rings(points: Array, triangles: Corners, at: Array, way: Array) -> list[Array]:
    """Where a flat cut through a place, square to a way, meets a closed skin: the corners of each ring by itself."""
    high = (points - at) @ way
    # A corner that lies on the cut is taken to be just over it.
    over = high >= 0.0
    sides = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    cut = over[sides[:, 0]] != over[sides[:, 1]]
    found, which = np.unique(sides[cut], axis=0, return_inverse=True)
    if not len(found):
        return []
    share = high[found[:, 0]] / (high[found[:, 0]] - high[found[:, 1]])
    places = points[found[:, 0]] + share[:, None] * (points[found[:, 1]] - points[found[:, 0]])
    # Every triangle that is cut has two of its sides cut, and joins them.
    of = np.tile(np.arange(len(triangles)), 3)[cut]
    pair = which.ravel()[np.argsort(of, kind="stable")].reshape(-1, 2)
    many, ring = connected_components(coo_matrix((np.ones(len(pair)), (pair[:, 0], pair[:, 1])), shape=(len(found), len(found))), directed=False)
    return [places[ring == n] for n in range(many)]


def shin(points: Array, triangles: Corners, knee: Array, ankle: Array, at: Sequence[float]) -> list[float]:
    """How wide the skin is from front to back so far down the shin, as so much of its length."""
    long = float(np.linalg.norm(ankle - knee))
    way = (ankle - knee) / long
    ahead = np.cross(way, [0.0, 0.0, 1.0])
    ahead = ahead / np.linalg.norm(ahead)
    out = []
    for share in at:
        place = knee + share * (ankle - knee)
        ring = min(rings(points, triangles, place, way), key=lambda one: float(np.linalg.norm(one.mean(axis=0) - place)))
        out.append(float(np.ptp(ring @ ahead)) / long)
    return out


def tail(points: Array, triangles: Corners, hip: Array, long: float, at: Sequence[float]) -> list[float]:
    """How deep the skin is so many shins behind the hip, as so much of the length of the shin. Of what is there, the tail is the highest."""
    out = []
    for share in at:
        ring = max(rings(points, triangles, hip - [share * long, 0.0, 0.0], np.array([1.0, 0.0, 0.0])), key=lambda one: float(one[:, 1].mean()))
        out.append(float(np.ptp(ring[:, 1])) / long)
    return out


def bare(outlines: Sequence[Array], hip: Array, long: float, at: Sequence[float]) -> list[float]:
    """How deep the outlines of the tail's bones are by themselves so many shins behind the hip. Where two of them overlap, the deeper counts."""
    out = []
    for share in at:
        cuts_ = [rings(one, ConvexHull(one).simplices, hip - [share * long, 0.0, 0.0], np.array([1.0, 0.0, 0.0])) for one in outlines]
        out.append(max(float(np.ptp(ring[:, 1])) for some in cuts_ for ring in some) / long)
    return out


def held(points: Array, triangles: Corners, joints: Mapping[str, Array], outlines: Sequence[Array]) -> dict[str, Any]:
    """Each place read off a fossil, with what this draft has there."""
    knee, ankle = joints["knee"], joints["ankle"]
    long = float(np.linalg.norm(ankle - knee))
    found: dict[str, Any] = {"long": long}
    for what, some in FOSSILS.items():
        for whose, read in some.items():
            at = [place for place, _ in read]
            own = shin(points, triangles, knee, ankle, at) if what == "shin" else tail(points, triangles, joints["hip"], long, at)
            found[f"{what}.{whose}"] = [[place, wide, mine] for (place, wide), mine in zip(read, own, strict=True)]
    at = [place for place, _ in FOSSILS["tail"]["anchiornis"]]
    found["outline"] = [[*one] for one in zip(at, bare(outlines, joints["hip"], long, at), strict=True)]
    return found


# The chicken's neck.


def fleshed(points: Array, triangles: Corners, along: cuts.Line, slices: int = 8, ends: tuple[float, float] = (0.2, 0.9)) -> float:
    """How much the skin round a neck holds, by slices square to its line that leave out its ends, each taken as its own hull."""
    areas = []
    for n in np.linspace(*ends, slices) * (len(along.at) - 1):
        at, ways = along.at[round(n)], along.ways[round(n)]
        ring = min(rings(points, triangles, at, ways[:, 2]), key=lambda one: float(np.linalg.norm(one.mean(axis=0) - at)))
        areas.append(float(ConvexHull((ring - at) @ ways[:, :2]).volume))
    return float(np.mean(areas)) * along.long


def necked(bones: Array, flesh: float, birds: Sequence[float]) -> dict[str, Any]:
    """What straightening the neck changes."""
    bent, straight = (float(ConvexHull(one).volume) for one in (bones, draft.straightened(bones)))
    return {"bent": flesh / bent, "straight": flesh / straight, "birds": [*birds], "wider": float(np.sqrt(bent / straight))}


def neck(args: argparse.Namespace, base: bird.Base) -> dict[str, Any]:
    """The same of the chicken."""
    with np.load(args.walk) as opened:
        film = {name: opened[name] for name in ("names", "points", "faces", "shares", "moves", "heads", "tails")}
    bones = draft.standing(args.chicken, "Chicken", mended.SOURCES["scan"]["sha256"], (draft.NECK,))[draft.NECK]
    here = draft.posed(film, base, PLAN)
    return necked(bones, fleshed(here.points, coat.halved(film["faces"]), cuts.line(here.neck, np.array([0.0, 1.0, 0.0]))), draft.factors(args.volumes)["Neck"])


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--chicken", type=Path, required=True, help="Chicken.zip of Macaulay and others (2023)")
    parser.add_argument("--theropods", type=Path, required=True, help="Theropods.zip of Dempsey and others (2025)")
    parser.add_argument("--volumes", type=Path, required=True, help="scripts.zip of Macaulay and others, which lists how much skin and hulls hold")
    parser.add_argument("--walk", type=Path, default=folded.FILM, help="the chicken tools/bones_wing.py made")
    parser.add_argument("--mended", type=Path, default=mended.FILM, help="what tools/bones_mend.py made")
    parser.add_argument("--pieces", type=Path, default=PIECES, help="where the parts are written before they are joined")
    parser.add_argument("--skin", type=Path, default=SKIN, help="the joined skin tools/bones_microraptor_view.py made")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--lay", action="store_true", help="lay the skin over the outlines, write the parts, and stop")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    if args.lay:
        draft.lay(args, bird.based(args.walk, args.mended), PLAN)
        return
    for path, how in ((args.pieces, "--lay"), (args.skin, "tools/bones_microraptor_view.py --join")):
        if not path.is_file():
            fail(f"{named(path, ROOT)} is missing. Make it with {how}")
    with np.load(args.pieces) as one, np.load(args.skin) as other:
        kept, joined = ({name: some[name] for name in some.files} for some in (one, other))
    joints = {name: kept[f"joints.{name}"] for name in (*draft.HIND, *draft.FORE)}
    there = draft.fossil(args.theropods, PLAN)
    result = {
        **json.loads(str(kept["told"])),
        **draft.measured(joined, kept, draft.factors(args.volumes), there),
        "fossils": held(joined["points"].astype(float), coat.halved(joined["faces"]), joints, [kept["bones.points"][kept["bones.whose"] == name] for name in PLAN.tail]),
        "neck": neck(args, bird.based(args.walk, args.mended)),
        "chosen": {**draft.chose(PLAN), "breast": "left as the chicken's"},
    }
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, draft.WRITTEN)}
    half = next(own for place, _, own in result["fossils"]["shin.anchiornis"] if place == 0.5)
    line = f"bones microraptor: it holds {result['skin']['litres']:.2f} litres, {100 * result['skin']['under']:.0f}% of the way along the longest toe · halfway down its shin is {100 * half:.0f}% as wide as it is long"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=draft.AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    print(line)


if __name__ == "__main__":
    main()
