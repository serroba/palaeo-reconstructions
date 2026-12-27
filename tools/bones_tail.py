"""Say where each bone of a scanned Tyrannosaurus tail turns on the one in front of it.

    python -I tools/bones_tail.py --tail rsos201441_si_008.zip --build build/bones/v6

The scan of van Bijlert et al. (2021) holds the hip and tail of RGM.792000
with every bone a surface of its own, laid out as its authors articulated
them. It has no joints: nothing in it says where one vertebra turns on
the next. This measures that from the bones.

The two ends of each centrum are found as the largest patch of the bone's
surface that faces along the tail, one towards the hip and one towards the
tip. A joint is put midway between the two ends that face each other
across a gap, with one axis along the tail there, one up and one across.
That is the midpoint of the space between the centra, where bone-only
studies put the centre of a joint between flat or hollow ends (Jones et
al. 2021, 2024; Díez Díaz et al. 2025). The first joint is between the hip
part and the first vertebra behind it.

The table says where each end and each joint is, how wide each gap is, how
far the two ends across it are from parallel and from in line, how far the
tail is already bent at each joint as it lies, which joint each chevron
hangs under, and how far the answer moves when the one setting the ends
are found with is changed. The joints are also put in the form of the
published leg's joint file, so that the reader and the armature builder
that move the leg move the tail.

Nothing is fitted and no bone is moved from where its authors put it. With
`--build` the bones and joints are written under `build/`, which is not
tracked, for the armature and the pictures. `--verify` reads everything
again and fails unless the table is the saved one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_inventory
from bones import chain, tail
from bones import parts as scan
from bones.table import differing, dump, tidy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v6"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
OUT = ROOT / "docs" / "bones" / "v6" / "tail.json"
# The settings either side of the one used, to see how far the answer moves with it.
BESIDE = (40.0, 50.0)
# Two settings well outside those, which show why the one used lies where it does: with a narrow one a hollow
# end loses its steep parts, and with a wide one a patch runs on to what is beside the end.
OUTSIDE = (30.0, 60.0)
# An end counts as narrower or wider with another setting when its radius differs by more than this share.
CHANGED = 0.2
# How far each turn of each joint may be tried either way, in degrees. It is not how far a joint could turn.
ALLOW = 10.0
HIP, BONE, CHEVRON = "hip", "vertebra_{}", "chevron_{}"

ABOUT = {
    "units": "metres and degrees, in the axes the first bones study turned the scan to: X forward, Y up, Z to the animal's right, with the scan's own origin",
    "end": "one end of a centrum: the largest patch of the bone's surface that faces along the tail, its triangles joined through shared corners."
    " A triangle faces a way when its normal lies within `facing_deg` of it",
    "end_centre": "the middle of the patch, each triangle counted by its area. In a hollow end it lies inside the hollow",
    "end_radius": "the radius of the disc that covers as much as the patch does, seen along the way it faces",
    "vertebra_row": "the front end's centre and radius, the back end's centre and radius, and the length between the two centres",
    "joint": "midway between the middles of the two ends that face each other: the midpoint of the space between the centra, as Jones et al. (2021, 2024)"
    " and Díez Díaz et al. (2025) place a centre of rotation between flat or hollow ends. Those studies first set the centra parallel."
    " Here no bone is moved. The first joint is between the hip part and the first vertebra",
    "axes": "along the tail towards the hip, as the lines through the two centra either side run, taken together; up, the frame's up made square to that; across, square to both",
    "joint_row": "the joint's centre, the gap between the two ends' middles, the least distance between a corner of one end and a corner of the other,"
    " the degrees between the two ends, how far the end behind lies to the side of the end in front seen along the tail, and how far the tail is"
    " already bent there as it lies: degrees down, and degrees to the animal's right",
    "bend": "the turn from the line of the centrum in front of a joint to the line of the centrum behind it, about the joint's own axes."
    " The first joint has the hip part in front of it, which gives no line, and so has no bend",
    "gap": "between the middles of two ends. The middle of a hollow end lies inside the hollow, so a gap is wider than the space between the bones' rims"
    " and is not a thickness of cartilage",
    "axes_row": "the joint's axis along the tail towards the hip, and its axis up",
    "chevrons": "each chevron hangs under the joint whose centre its highest corner is nearest to, and is drawn with the vertebra behind that joint,"
    " which is the vertebra Díez Díaz et al. (2025) fix a haemal arch to",
    "steady": "how far the answer moves when the ends are found with another setting: the joints' centres, in metres and as a share of the radius"
    " of the smaller end at the joint; the joints' axes along the tail, in degrees; and the bends, in degrees. Each is given at its worst, with the joint"
    " it is worst at, and in the middle of the joints",
    "widths": "how wide the ends come out with each other setting tried, beside and well outside the one used: how many of the ends are narrower or"
    " wider by more than `changed_share` of their radius with the one used, and the narrowest and the widest as a share of that radius, with its"
    " vertebra and which of its ends",
    "model": "the joints in the form of a joint file: a segment to a bone, and three turns at each joint about its own axes."
    " `allow_deg` is how far each turn may be tried either way. It is not how far a joint could turn, which nothing here measures",
}


def named(count: int, word: str) -> list[str]:
    return [word.format(k + 1) for k in range(count)]


def hung(chevrons: tuple[scan.Part, ...], centres: np.ndarray, up: int) -> tuple[list[int], list[float]]:
    """The joint each chevron hangs under, counted from one, and how far its highest corner is from that joint's centre."""
    under, far = [], []
    for part in chevrons:
        top = part.points[int(np.argmax(part.points[:, up]))]
        away = np.linalg.norm(centres - top, axis=1)
        under.append(int(np.argmin(away)) + 1)
        far.append(float(away.min()))
    if len(set(under)) != len(under) or under != sorted(under):
        raise ValueError("the chevrons do not hang one to a joint, in order")
    return under, far


def measured(sorted_: scan.Tail, within: float) -> tuple[tail.End, list[tuple[tail.End, tail.End]], list[chain.Joint]]:
    """The hip's end, every vertebra's two ends and the joints between them, found with one setting."""
    back, up = np.zeros(3), np.zeros(3)
    back[sorted_.along], up[sorted_.up] = sorted_.back, 1.0
    found = tail.ends(sorted_.vertebrae, within)
    hip = tail.facing(sorted_.hip, back, within)
    return hip, found, chain.joints(hip, found, up)


def widths(found: list[tuple[tail.End, tail.End]], other: list[tuple[tail.End, tail.End]]) -> dict[str, Any]:
    """How wide the ends come out with another setting, each as a share of its radius with the one used."""
    shares = [(two.radius / one.radius, k + 1, side) for k, (here, there) in enumerate(zip(found, other, strict=True)) for side, one, two in zip(("front", "back"), here, there, strict=True)]
    return {
        "ends": len(shares),
        "narrower": sum(share < 1 - CHANGED for share, _, _ in shares),
        "wider": sum(share > 1 + CHANGED for share, _, _ in shares),
        "narrowest": list(min(shares)),
        "widest": list(max(shares)),
    }


def study(sorted_: scan.Tail) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the table says of a sorted tail, and its bones and joints for the armature and the pictures."""
    hip, found, turning = measured(sorted_, tail.FACING)
    centres = np.array([one.centre for one in turning])
    axes = np.array([one.axes for one in turning])
    bones = named(len(found), BONE)
    under, far = hung(sorted_.chevrons, centres, sorted_.up)
    holds = [[HIP], *([name] for name in bones)]
    for k, joint in enumerate(under):
        # A chevron is drawn with the vertebra behind its joint, as Díez Díaz et al. (2025) fix a haemal arch.
        holds[joint].append(CHEVRON.format(k + 1))
    model = chain.model("the scanned tail, jointed", HIP, bones, centres, axes, holds, ALLOW)

    lengths = [float(np.linalg.norm(back.centre - front.centre)) for front, back in found]
    between = [one.gap for one in turning[1:]]
    spans = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    as_it_lies = chain.bends(found, turning)
    bent: list[tuple[float, float] | tuple[None, None]] = [(None, None), *as_it_lies]
    before = [(sorted_.hip, hip), *((part, back) for part, (_, back) in zip(sorted_.vertebrae, found, strict=True))]
    near = [tail.nearest(part, end, behind, front) for (part, end), behind, (front, _) in zip(before, sorted_.vertebrae, found, strict=False)]
    steady, wide = {}, {}
    for other in sorted({*BESIDE, *OUTSIDE}):
        _, found_beside, moved = measured(sorted_, other)
        wide[f"{other:g}"] = widths(found, found_beside)
        if other not in BESIDE:
            continue
        leaning = np.array([np.degrees(np.arccos(min(1.0, float(one.axes[:, 0] @ two.axes[:, 0])))) for one, two in zip(turning, moved, strict=True)])
        rebent = np.abs(np.array(chain.bends(found_beside, moved)) - np.array(as_it_lies)).max(axis=1)
        step = np.array([float(np.linalg.norm(one.centre - two.centre)) for one, two in zip(turning, moved, strict=True)])
        small = np.array([min(front.radius, before) for (front, _), before in zip(found, [hip.radius, *(back.radius for _, back in found)], strict=False)])
        worst = int(np.argmax(step / small))
        steady[f"{other:g}"] = {
            "farthest_m": float(step.max()),
            "farthest_share_of_radius": float((step / small).max()),
            "at_joint": worst + 1,
            "middle_share_of_radius": float(np.median(step / small)),
            "axis_turns_most_deg": [float(leaning.max()), int(np.argmax(leaning)) + 1],
            "axis_turns_middle_deg": float(np.median(leaning)),
            "bend_changes_most_deg": [float(rebent.max()), int(np.argmax(rebent)) + 2],
            "bend_changes_middle_deg": float(np.median(rebent)),
        }
    table = {
        "rule": {
            "facing_deg": tail.FACING,
            "tried_beside_deg": list(BESIDE),
            "tried_outside_deg": list(OUTSIDE),
            "changed_share": CHANGED,
            "up": [float(part) for part in np.eye(3)[sorted_.up]],
        },
        "hip_end": {"centre": hip.centre.tolist(), "radius": hip.radius, "share": hip.share},
        "vertebrae": [[*front.centre.tolist(), front.radius, *back.centre.tolist(), back.radius, long] for (front, back), long in zip(found, lengths, strict=True)],
        "joints": [[*one.centre.tolist(), one.gap, close, one.wedge, one.aside, *bend] for one, close, bend in zip(turning, near, bent, strict=True)],
        "axes": [[*one.axes[:, 0].tolist(), *one.axes[:, 1].tolist()] for one in turning],
        "chevrons": {"hang_under": under, "top_from_centre": far},
        "series": {
            "vertebrae": len(found),
            "joints": len(turning),
            "chevrons": len(under),
            "along_the_joints": float(spans.sum()),
            "last_joint_to_tip": float(np.linalg.norm(found[-1][1].centre - centres[-1])),
            "centra": float(sum(lengths)),
            "gaps_between_vertebrae": float(sum(between)),
            "gap_share": float(sum(between) / (sum(lengths) + sum(between))),
            "gap_to_hip": turning[0].gap,
            "widest_gap": [float(max(between)), int(np.argmax(between)) + 2],
            "narrowest_gap": [float(min(between)), int(np.argmin(between)) + 2],
            "closest_ends": [float(min(near)), int(np.argmin(near)) + 1],
            "most_wedged": [float(max(one.wedge for one in turning)), int(np.argmax([one.wedge for one in turning])) + 1],
            "most_bent_down": [float(max(abs(down) for down, _ in bent[1:] if down is not None)), int(np.argmax([abs(down) for down, _ in bent[1:] if down is not None])) + 2],
            "most_bent_aside": [float(max(abs(aside) for _, aside in bent[1:] if aside is not None)), int(np.argmax([abs(aside) for _, aside in bent[1:] if aside is not None])) + 2],
            "least_share": float(min(min(front.share, back.share) for front, back in found)),
        },
        "steady": steady,
        "widths": wide,
        "model": {
            "segments": len(model.segments),
            "joints": len(model.joints),
            "coordinates": len(model.coordinates),
            "allow_deg": ALLOW,
            "turns": [[turn, ("along", "up", "across")[column], says] for turn, column, says in chain.TURNS],
        },
    }
    shapes: dict[str, Any] = {"centres": centres, "axes": axes, "holds": np.array(json.dumps(holds)), "allow": np.array(ALLOW)}
    for name, part in ((HIP, sorted_.hip), *zip(bones, sorted_.vertebrae, strict=True), *zip(named(len(under), CHEVRON), sorted_.chevrons, strict=True)):
        shapes[f"{name}.points"], shapes[f"{name}.faces"] = part.points, part.faces
    shapes[f"{HIP}.back"] = hip.faces
    for name, (front, back) in zip(bones, found, strict=True):
        shapes[f"{name}.front"], shapes[f"{name}.back"] = front.faces, back.faces
    return table, shapes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--tail", type=Path, required=True, help=f"the archive {bones_inventory.TAIL['file']}")
    parser.add_argument("--found", type=Path, default=FOUND, help="the inventory's table, which names the archive")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--build", type=Path, help="also write the bones and joints here, for the armature and the pictures")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the table is the saved one")
    args = parser.parse_args(argv)
    source = json.loads(args.found.read_text(encoding="utf-8"))["sources"]["tail"]
    with bones_inventory.checked(args.tail, source) as archive:
        triangles = scan.read_stl(archive.read(str(source["mesh"])))
    found = [scan.Part(bones_inventory.turned(part.points), part.faces) for part in scan.split(triangles)]
    try:
        table, shapes = study(scan.tail(found, up=bones_inventory.UP))
    except ValueError as error:
        raise SystemExit(f"bones tail: {error}") from error
    whole = tidy({"about": ABOUT, "version": VERSION, "source": {"tail": source, "found_by": "docs/bones/v1/bones.json"}, **table})
    series = whole["series"]
    said = (
        f"bones tail: {series['joints']} joints · {series['along_the_joints']} m along them ·"
        f" gaps {100 * series['gap_share']:.0f}% of the length behind the first vertebra · {series['chevrons']} chevrons, one to a joint"
    )
    if args.verify:
        gap = differing(whole, json.loads(args.out.read_text(encoding="utf-8")))
        if gap:
            raise SystemExit(f"bones tail: differs from the saved table at {gap}")
        print(f"{said} · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(whole) + "\n", encoding="utf-8")
    if args.build:
        args.build.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.build / "tail.npz", **shapes)
    print(f"{said} · wrote {args.out.name}")


if __name__ == "__main__":
    main()
