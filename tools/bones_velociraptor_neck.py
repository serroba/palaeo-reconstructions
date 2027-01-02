"""Give the Velociraptor a wider neck and a shorter root to its tail, and hold both to what is known.

    python tools/bones_velociraptor_neck.py --chicken Chicken.zip --theropods Theropods.zip --volumes scripts.zip --lay
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_velociraptor_view.py -- --join --pieces build/bones/v52/pieces.npz --skin build/bones/v52/skin.npz
    python tools/bones_velociraptor_neck.py --chicken Chicken.zip --theropods Theropods.zip --volumes scripts.zip

It is the animal of `tools/bones_velociraptor.py` with two of its settings
changed, and nothing else. The chicken's neck is straightened before the two
necks are compared, as `tools/bones_microraptor.py` does. And the corner between
the hips and the tail is not filled in a straight line: the underside of the tail
comes down to the hips in the curve it has in a fossil of Anchiornis that kept its
skin, drawn as much larger as this tail is deeper a fifth of the way along.

Two things hold it. How much flesh the neck has over its bones is measured the
same way on the chicken, on the old draft and on this one. And how many times as
deep as its bones the tail is, past its root, was read off the same fossil, to
which nothing was fitted there. It is measured here on both drafts and on the
Microraptor of Bones V51. That is another measure than the one used there, which
held the tail to the length of the shin.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_mend as mended
import bones_microraptor as small
import bones_tinamou as bird
import bones_velociraptor as draft
import bones_wing as folded
import numpy as np
from bones import coat, cuts, outlined
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v52"
OUT = ROOT / "docs" / "bones" / "v52" / "velociraptor.json"
BUILD = ROOT / "build" / "bones" / "v52"
PIECES, SKIN = BUILD / "pieces.npz", BUILD / "skin.npz"
# The drafts it is held beside, which are only read.
BEFORE, OTHER = ROOT / "build" / "bones" / "v50", ROOT / "build" / "bones" / "v51"

# How far along the tail its root ends, and is as deep as it is by itself.
ROOT_ENDS = 0.2
# Where the filling behind the hips begins, in the outline of the trunk. Any further back it is cut by the trunk closing to its end.
HIPS = (-50.0, -60.0)

SOURCES: dict[str, Any] = {
    "base": mended.SOURCES["scan"],
    "outlines": draft.SOURCES["outlines"],
    "volumes": bird.SOURCES["volumes"],
    "anchiornis": {"doi": "10.1038/ncomms14576", "figures": "1, the skeleton drawn in the line of its skin, and 4a, the middle of the tail of STM-0-114"},
}
# How deep the skin of the tail of Anchiornis is so much of the way along it, and how deep its bones are there with their spines above and below. Counted in dots of figure 1, in which the tail is 514 long.
FOSSIL = (
    (0.04, 38.8, 23.0), (0.055, 33.6, 22.0), (0.07, 29.2, 21.0), (0.09, 25.4, 19.0), (0.11, 23.0, 18.1), (0.13, 21.2, 16.1), (0.15, 20.6, 15.8), (0.2, 19.0, 12.0),
    (0.25, 17.4, 10.4), (0.3, 17.0, 10.7), (0.35, 16.6, 10.3), (0.4, 16.2, 11.1), (0.45, 16.0, 10.0), (0.5, 16.0, 9.9), (0.55, 15.0, 9.9), (0.6, 14.0, 9.1),
    (0.65, 12.8, 9.0), (0.7, 12.0, 8.6), (0.75, 11.6, 7.6), (0.8, 10.8, 7.0), (0.85, 10.0, 6.6), (0.9, 9.2, 5.9),
)  # fmt: skip
# The same two at three places of the slab itself, in figure 4a.
SLAB = ((32.0, 19.0), (27.0, 15.0), (46.5, 28.0))
# The neck is measured between these shares of its line. Further on, the head is in the cut.
ENDS = (0.2, 0.6)

ABOUT = {
    **{name: draft.ABOUT[name] for name in ("units", "stood", "joints", "skin", "rule", "out", "chosen", "laid", "flesh", "tails")},
    "before": "the same of Bones V50, measured again from its files",
    "neck": "how many times the room of its bones' hulls the skin of the neck holds, from a fifth to three fifths of the way up, as the head is in the cut further on: of the chicken with its bones' hull straightened, of Bones V50 and of this draft, then the lower quarter, the middle and the upper quarter of the authors' birds for the whole neck",
    "root": "how deep the tail is so much of the way along its bones, as so many times as deep as it is a fifth of the way along: first the place, then Anchiornis as its authors drew it, which this draft's root is shaped after, then Bones V50 and this draft",
    "tail": "how many times as deep as its bones the tail is so much of the way along them: first the place, then Anchiornis, then Bones V50, this draft, and the Microraptor of Bones V51. The outlines of the Velociraptor's first tail bones are not as deep as the fossil's, so this is not the measure for the root",
    "slab": "the same of Anchiornis at three places of the fossil itself",
    "apart": "how many parts were made beside the chicken's skin and which of them are not as in Bones V50, how much of the chicken's skin lies more than a tenth of a millimetre from where it lay, how far back the hindmost such place is, and how far the furthest went",
}


def fail(message: str) -> NoReturn:
    raise SystemExit(f"bones velociraptor neck: {message}")


def reached(outlines: Sequence[Array]) -> tuple[float, float]:
    """Where the bones of a tail begin, and how long it is."""
    front = max(float(one[:, 0].max()) for one in outlines)
    return front, front - min(float(one[:, 0].min()) for one in outlines)


def planned(there: draft.Fossil, croc: float) -> draft.Plan:
    """The Velociraptor's settings with the two that change. The root of the tail is as many times as deep as the tail a fifth of the way along as the fossil's is."""
    plan = there.plan
    if plan.flesh is None:
        fail("the tail of this animal has no flesh to follow")
    front, long = reached([there.parts[name] for name in plan.tail])
    first = draft.corners(there.parts[plan.tail[0]])
    room = outlined.roomed(draft.corners(outlined.widened(first, outlined.roomed(first, 0, (1, 2), 1.0, 0.03), plan.flesh * croc)), 0, (1, 2), 1.0, 0.01)
    deep = float(np.ptp(room.ring((front - ROOT_ENDS * long - room.low) / room.long)[:, 1])) + 2.0 * plan.over
    its = {place: skin for place, skin, _ in FOSSIL}
    return replace(plan, straight=True, hips=HIPS, sweep=tuple((front - place * long, deep * skin / its[ROOT_ENDS]) for place, skin in its.items() if place <= ROOT_ENDS))


def deep(points: Array, triangles: small.Corners, outlines: Sequence[Array], at: Sequence[float]) -> tuple[list[float], list[float]]:
    """How deep the skin of a tail is so much of the way along its bones, and how deep they are, both as so much of its length."""
    front, long = reached(outlines)
    begins = np.array([front, 0.0, 0.0])
    return small.tail(points, triangles, begins, long, at), small.bare(outlines, begins, long, at)


def boned(kept: Mapping[str, Any], plan: draft.Plan) -> list[Array]:
    """The outlines of a draft's tail, as they are posed."""
    return [kept["bones.points"][kept["bones.whose"] == name] for name in plan.tail]


def apart(before: Mapping[str, Any], now: Mapping[str, Any]) -> dict[str, Any]:
    """What of the parts is not as it was."""
    names = [str(name) for name in now["pieces"]]
    if names != [str(name) for name in before["pieces"]]:
        fail("the two drafts are not of the same parts")
    made = [name for name in names if name != "carried"]
    one, other = before["carried.points"], now["carried.points"]
    far = np.linalg.norm(other - one, axis=1)
    went = far > 0.1
    return {
        "parts": len(made),
        "other": [name for name in made if before[f"{name}.points"].shape != now[f"{name}.points"].shape or np.abs(before[f"{name}.points"] - now[f"{name}.points"]).max() > 1e-6],
        "went": float(went.mean()),
        "back": float(one[went][:, 0].min()) if went.any() else None,
        "most": float(far.max()),
    }


def necked(chicken: draft.Posed, faces: Any, bones: Array, there: draft.Fossil, drafts: Mapping[str, tuple[Array, small.Corners]], birds: Sequence[float]) -> dict[str, Any]:
    """How much flesh the chicken's neck has over its bones, and each draft's."""
    own, other, _ = draft.necks(chicken, there)
    some = [there.parts[name] for name in there.plan.necks]
    hull = float(ConvexHull(draft.straightened(bones)).volume) / float(np.ptp(bones[:, 2]))
    hulls = sum(float(ConvexHull(one).volume) for one in some) / (max(float(one[:, 0].max()) for one in some) - min(float(one[:, 0].min()) for one in some))

    def over(points: Array, triangles: small.Corners, along: cuts.Line, room: float) -> float:
        return small.fleshed(points, triangles, along, ends=ENDS) / along.long / room

    return {"chicken": over(chicken.points, coat.halved(faces), own, hull), **{name: over(*one, other, hulls) for name, one in drafts.items()}, "birds": [*birds]}


def read(folder: Path, pieces: Path, skin: Path, how: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """A draft's parts and its joined skin."""
    for path in (pieces, skin):
        if not path.is_file():
            fail(f"{named(path, ROOT)} is missing. Make {named(folder, ROOT)} with {how}")
    with np.load(pieces) as one, np.load(skin) as other:
        return {name: one[name] for name in one.files}, {name: other[name] for name in other.files}


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--chicken", type=Path, required=True, help="Chicken.zip of Macaulay and others (2023)")
    parser.add_argument("--theropods", type=Path, required=True, help="Theropods.zip of Dempsey and others (2025)")
    parser.add_argument("--volumes", type=Path, required=True, help="scripts.zip of Macaulay and others, which lists how much skin and hulls hold")
    parser.add_argument("--walk", type=Path, default=folded.FILM, help="the chicken tools/bones_wing.py made")
    parser.add_argument("--mended", type=Path, default=mended.FILM, help="what tools/bones_mend.py made")
    parser.add_argument("--pieces", type=Path, default=PIECES, help="where the parts are written before they are joined")
    parser.add_argument("--skin", type=Path, default=SKIN, help="the joined skin")
    parser.add_argument("--before", type=Path, default=BEFORE, help="the folder Bones V50 was written to")
    parser.add_argument("--other", type=Path, default=OTHER, help="the folder Bones V51 was written to")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--lay", action="store_true", help="lay the skin over the outlines, write the parts, and stop")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    base = bird.based(args.walk, args.mended)
    if args.lay:
        draft.lay(args, base, planned(draft.fossil(args.theropods), draft.factors(args.volumes)["Tail"][1]))
        return
    kept, joined = read(BUILD, args.pieces, args.skin, "--lay, and tools/bones_velociraptor_view.py --join")
    was, had = read(args.before, args.before / "pieces.npz", args.before / "skin.npz", "tools/bones_velociraptor.py")
    other, its = read(args.other, args.other / "pieces.npz", args.other / "skin.npz", "tools/bones_microraptor.py")
    factor = draft.factors(args.volumes)
    plan = planned(draft.fossil(args.theropods), factor["Tail"][1])
    there = draft.fossil(args.theropods, plan)
    skins = {name: (one["points"].astype(float), coat.halved(one["faces"])) for name, one in (("before", had), ("now", joined), ("other", its))}
    at = [place for place, _, _ in FOSSIL]
    fifth = at.index(ROOT_ENDS)
    tails = [([skin for _, skin, _ in FOSSIL], [bones for _, _, bones in FOSSIL]), *(deep(*skins[name], boned(parts, one), at) for name, parts, one in (("before", was, draft.VELOCIRAPTOR), ("now", kept, plan), ("other", other, small.PLAN)))]
    with np.load(args.walk) as opened:
        film = {name: opened[name] for name in ("names", "points", "faces", "shares", "moves", "heads", "tails")}
    bones = draft.standing(args.chicken, "Chicken", mended.SOURCES["scan"]["sha256"], (draft.NECK,))[draft.NECK]
    result = {
        **json.loads(str(kept["told"])),
        **draft.measured(joined, kept, factor, there),
        "before": {**{name: one for name, one in draft.measured(had, was, factor, draft.fossil(args.theropods)).items() if name in ("skin", "tails")}, "neck": json.loads(str(was["told"]))["laid"]["neck"]},
        "neck": necked(draft.posed(film, base, plan), film["faces"], bones, there, {name: skins[name] for name in ("before", "now")}, factor["Neck"]),
        "root": [[place, *(skin[n] / skin[fifth] for skin, _ in tails[:3])] for n, place in enumerate(at[: fifth + 1])],
        "tail": [[place, *(skin[n] / bones[n] for skin, bones in tails)] for n, place in enumerate(at)],
        "slab": [skin / bones for skin, bones in SLAB],
        "apart": apart(was, kept),
        "chosen": draft.chose(plan),
    }
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, draft.WRITTEN)}
    line = f"bones velociraptor neck: the neck holds {result['neck']['now']:.1f} times its bones' hulls, where it held {result['neck']['before']:.1f} · the animal holds {result['skin']['litres']:.1f} litres, {100 * result['skin']['under']:.0f}% of the way along the longest toe"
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
