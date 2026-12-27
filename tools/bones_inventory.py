"""Say what two open deposits of Tyrannosaurus bones hold, and where the published leg puts its joints.

    python -I tools/bones_inventory.py --leg "Hutchinson Trex SIMM 2005-2013.zip" --tail rsos201441_si_008.zip

The adult moves on an artist's animation rig, and the published skeleton
the refits use is one convex hull to a body segment. Neither says where a
joint is. Two open deposits hold bones:

- the SIMM model of Hutchinson et al. (2005), the pelvis and hind legs of
  one specimen, MOR 555, as separate bone meshes with a joint file;
- the scan of van Bijlert et al. (2021), the hip and tail of another,
  RGM.792000, as one mesh in which each bone is a surface of its own.

This reads both from their archives as downloaded, checks each archive is
the one the numbers were taken from, and writes one table. For the leg it
places the bones as the joint file says, with every coordinate at zero,
and reads each joint's centre. It then applies to the same bones the rule
the first refit used on the hulls, a joint half way between one hull and
the next and the hip at the top of the thigh, and sets the three answers
side by side. For the tail it counts the separate bones and puts them in
order.

Nothing is fitted and no bone is moved from where its authors put it. With
`--build` the placed bones are also written under `build/`, which is not
tracked, for `tools/bones_view.py` to draw. `--verify` reads everything
again and fails unless the table is the saved one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from bodyvolume.holdout import dump, tidy
from bones import parts as scan
from bones import simm
from bones.simm import Array

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v1"
OUT = ROOT / "docs" / "bones" / "v1" / "bones.json"
BUILD = ROOT / "build" / "bones" / "v1"
HULLS = ROOT / "species" / "tyrannosaurus-rex" / "reviews" / "refit-v1" / "skeleton.json"

LEG = {
    "what": "SIMM musculoskeletal model of the pelvis and hind legs of MOR 555, deposited by Hutchinson, Delp, Anderson & Blemker (2017)"
    " for the paper of Hutchinson, Anderson, Blemker & Delp (2005)",
    "doi": "10.6084/m9.figshare.4982492.v1",
    "paper": "10.1666/04044.1",
    "file": "Hutchinson Trex SIMM 2005-2013.zip",
    "bytes": 1372417,
    "sha256": "19709d3dd4ca18173a60ae39c5fd751d278da7e1088971c34cddfb92a06f69d3",
    "licence": {
        "datacite": "CC-BY-4.0",
        "figshare": "none stated",
        "readme": "none stated",
        "read_on": "2026-12-27",
    },
    "folder": "Hutchinson Trex SIMM 2005-2013",
    "joints": "trex J42.jnt",
    "units": "metres, judged from the sizes of its bones; no file read states a unit",
}
TAIL = {
    "what": "articulated scans of the iliosacrum and caudal skeleton of RGM.792000, deposited by van Bijlert, van Soest & Schulp (2021)",
    "doi": "10.6084/m9.figshare.14387081.v1",
    "paper": "10.1098/rsos.201441",
    "file": "rsos201441_si_008.zip",
    "bytes": 7402316,
    "sha256": "42c24966ad713bacccb65a9da64bd9ef5496c3654ecdaeada331725ba61fc645",
    "licence": {
        "datacite": "CC-BY-4.0",
        "figshare": "CC BY 4.0",
        "readme": "none stated",
        "read_on": "2026-12-27",
    },
    "mesh": "3D model/RGM.792000 caudal skeleton + iliosacrum.stl",
    "units": "millimetres, as its readme says",
    "other_specimen": "its readme says missing elements were supplemented with scans of BHI 3033; the mesh does not mark which",
}

# The model's axes, read from its bones: X forward, Y up, Z to the animal's right.
FORE, UP, ACROSS = 0, 1, 2
# The scan's axes, read from its bones: Y forward, Z up, X to the animal's right.
SCAN_AXES = (1, 2, 0)
# Two bones have the same corners when none differs by more than this, in metres.
MIRROR = 2e-6
# The segments of the right leg from the hip down, and the joint at the top of each.
RIGHT = (("femur", "hip"), ("tibiotarsus", "knee"), ("meta", "ankle"), ("pes", "phalanx_1"))

ABOUT = {
    "units": "metres. The leg is in its model's own axes, X forward, Y up, Z to the right, with the ground at Y = 0."
    " The tail is in the same axes, turned from the scan's without mirroring, with its own origin",
    "reference_pose": "every coordinate of the joint file at zero, which stands the leg straight",
    "centre": "the point of a joint that keeps its place in both segments at every angle",
    "joint_to_joint": "the drop from one joint's centre to the next at the reference pose",
    "rule_on_bones": "the first refit's rule applied to these bones: the hip at the top of the femur,"
    " each other joint half way between the bottom of one segment's bones and the top of the next's."
    " The rule wants a limb hanging straight, and the model's toe lies flat, so it is applied as far as the ankle",
    "hulls": "the same rule on the hulls of Dempsey (2025), as the first refit saved it",
    "kind": "bone: a mesh of a bone. stand-in: a plain box or plane drawn in its place",
    "mirror_of": "the bone file whose corners, mirrored left to right, are this one's, in whatever order the file lists them",
    "surfaces": "how many separate connected surfaces the mesh holds",
    "closed": "whether every edge of a surface is shared by exactly two triangles",
    "rule_joints": "how far the rule's joints lie from the published centres on the same bones",
    "thigh_over_shank": "the thigh's length over the shank's, each way",
    "rows": "the scan does not name its bones. The largest surface is taken as the hip; the rest are sorted into"
    " an upper row, vertebrae, and a lower row, chevrons: the eight nearest the hip by the widest gap in their"
    " heights, and each one after into the row whose last two bones point nearer to it",
    "bone_row": "place behind the front of the hip part, height, then the bone's length, width and height, and its corners",
}


def checked(path: Path, source: dict[str, Any]) -> zipfile.ZipFile:
    """An archive, opened only if it is the one the table names."""
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != source["sha256"] or len(data) != source["bytes"]:
        raise SystemExit(f"bones: {path.name} is not the archive this study read: {len(data)} bytes, sha256 {found}")
    return zipfile.ZipFile(path)


def same_corners(one: Array, other: Array) -> bool:
    """Whether two bones have the same corners, in whatever order each lists them."""
    if one.shape != other.shape:
        return False

    def ordered(points: Array) -> Array:
        out: Array = points[np.lexsort(points.round(6).T[::-1])]
        return out

    return float(np.abs(ordered(one) - ordered(other)).max()) < MIRROR


def surfaces(mesh: simm.Mesh) -> int:
    """How many separate surfaces a bone file holds."""
    triangles = [(face[0], face[k], face[k + 1]) for face in mesh.faces for k in range(1, len(face) - 1)]
    return len(scan.split(mesh.points[np.array(triangles)], decimals=6))


def kind(mesh: simm.Mesh) -> str:
    """A bone, or a plain box or plane standing in for one."""
    return "bone" if all(len(face) == 3 for face in mesh.faces) else "stand-in"


def leg(archive: zipfile.ZipFile) -> tuple[dict[str, Any], dict[str, Array]]:
    """The leg model's bones, joints and lengths, and its bones placed at the reference pose."""
    folder = LEG["folder"]
    model = simm.read_joints(archive.read(f"{folder}/{LEG['joints']}").decode("latin-1"))
    names = sorted(Path(name).name for name in archive.namelist() if name.endswith(".asc"))
    meshes = {name: simm.read_bone(archive.read(f"{folder}/bones/{name}").decode("latin-1")) for name in names}
    world = simm.placed(model)
    missing = sorted(set(model.segments) - set(world))
    if missing:
        raise SystemExit(f"bones: no joint reaches {', '.join(missing)}")
    used = {bone: segment.name for segment in model.segments.values() for bone in segment.bones}
    files: dict[str, Any] = {}
    for name, mesh in meshes.items():
        mirror = next(
            (
                other
                for other, theirs in meshes.items()
                if other != name
                and name.endswith("_L.asc")
                and same_corners(theirs.points * (1, 1, -1), mesh.points)
            ),
            None,
        )
        files[name] = {
            "kind": kind(mesh),
            "segment": used.get(name),
            "corners": len(mesh.points),
            "faces": len(mesh.faces),
            "surfaces": surfaces(mesh),
            "size": [float(side) for side in np.ptp(mesh.points, axis=0)],
            "mirror_of": mirror,
        }
    set_down = {
        name: simm.moved(meshes[name].points, world[segment])
        for name, segment in used.items()
        if files[name]["kind"] == "bone"
    }
    joints = {joint.name: joint for joint in model.joints}
    centres = {name: simm.centre(model, joint, world) for name, joint in joints.items()}

    def of(segment: str) -> Array:
        return np.concatenate([set_down[bone] for bone in model.segments[segment].bones])

    femur, shank, meta, toe = (of(segment) for segment, _ in RIGHT)
    hip, knee, ankle, toe_base = (centres[joint] for joint in ("hip", "knee", "ankle", "mtp"))
    top = float(femur[:, UP].max())
    # The rule wants each segment hanging straight. The model's toe lies flat, so the rule stops at the ankle.
    levels = [top, *((float(above[:, UP].min()) + float(below[:, UP].max())) / 2 for above, below in ((femur, shank), (shank, meta)))]
    del toe
    mid = float((centres["hip"][ACROSS] + centres["hip_L"][ACROSS]) / 2)
    report = {
        "name": model.name,
        "bone_files": files,
        "segments": {name: list(segment.bones) for name, segment in model.segments.items()},
        "joints": {
            joint.name: {
                "from": joint.parent,
                "to": joint.child,
                "order": " ".join(joint.order),
                "translation": [joint.moves[word].constant for word in ("tx", "ty", "tz")],
                "turns_by": [one.coordinate for word in ("r1", "r2", "r3") if (one := joint.moves[word]).coordinate],
                "centre": [float(part) for part in centres[joint.name]],
            }
            for joint in model.joints
        },
        "coordinates": {name: [one.low, one.high] for name, one in model.coordinates.items()},
        "joint_to_joint": {
            "thigh": float(hip[UP] - knee[UP]),
            "shank": float(knee[UP] - ankle[UP]),
            "metatarsus": float(ankle[UP] - toe_base[UP]),
            "metatarsus_straight": float(np.linalg.norm(ankle - toe_base)),
            "hip_above_ground": float(hip[UP]),
        },
        "rule_on_bones": {"thigh": levels[0] - levels[1], "shank": levels[1] - levels[2]},
        "rule_joints": {
            "hip_above_centre": levels[0] - float(hip[UP]),
            "knee_below_centre": float(knee[UP]) - levels[1],
            "ankle_below_centre": float(ankle[UP]) - levels[2],
        },
        "bone_ends": {
            "femur_top_above_hip": top - float(hip[UP]),
            "femur_bottom_below_knee": float(knee[UP]) - float(femur[:, UP].min()),
            "shank_top_below_knee": float(knee[UP]) - float(shank[:, UP].max()),
            "shank_bottom_above_ankle": float(shank[:, UP].min()) - float(ankle[UP]),
            "metatarsus_top_below_ankle": float(ankle[UP]) - float(meta[:, UP].max()),
            "metatarsus_bottom_below_toe_base": float(toe_base[UP]) - float(meta[:, UP].min()),
        },
        "across": {
            "hips_apart": float(abs(centres["hip"][ACROSS] - centres["hip_L"][ACROSS])),
            "right_femur_past_the_middle": mid - float(set_down["femur.asc"][:, ACROSS].min()),
            "pelvis_width": float(np.ptp(of("pelvis")[:, ACROSS])),
        },
    }
    return report, set_down


def turned(points: Array) -> Array:
    """Points of the scan in the leg model's axes, in metres."""
    out: Array = points[:, SCAN_AXES] / 1000.0
    return out


def row(part: scan.Part, front: float) -> list[float]:
    """One bone of the tail: where it lies behind the front of the hip part, and how big it is."""
    centre, size = part.centre, part.size
    return [front - float(centre[FORE]), float(centre[UP]), float(size[FORE]), float(size[ACROSS]), float(size[UP]), len(part.points)]


def tail(archive: zipfile.ZipFile) -> tuple[dict[str, Any], dict[str, Array]]:
    """The scan's separate bones in order, and each as corners and triangles."""
    triangles = scan.read_stl(archive.read(str(TAIL["mesh"])))
    found = [scan.Part(turned(part.points), part.faces) for part in scan.split(triangles)]
    sorted_ = scan.tail(found, up=UP)
    if sorted_.along != FORE or sorted_.back > 0:
        raise SystemExit("bones: the scan's tail does not run back along the axis taken as fore and aft")
    front = float(sorted_.hip.points[:, FORE].max())
    spine = sorted_.vertebrae
    report = {
        "triangles": len(triangles),
        "surfaces": len(found),
        "closed_surfaces": sum(scan.closed(part) for part in found),
        "not_closed": [
            f"{name} {count}"
            for name, group in (("hip part", [sorted_.hip]), ("vertebra", list(spine)), ("chevron", list(sorted_.chevrons)))
            for count, part in enumerate(group, start=1)
            if not scan.closed(part)
        ],
        "hip_part": {
            "corners": len(sorted_.hip.points),
            "length": float(sorted_.hip.size[FORE]),
            "width": float(sorted_.hip.size[ACROSS]),
            "height": float(sorted_.hip.size[UP]),
        },
        "vertebrae": len(spine),
        "chevrons": len(sorted_.chevrons),
        "series": {
            "fore_and_aft": float(max(part.points[:, FORE].max() for part in spine) - min(part.points[:, FORE].min() for part in spine)),
            "through_the_centres": scan.strung(spine),
            "tip_behind_front_of_hip_part": front - float(min(part.points[:, FORE].min() for part in spine)),
            "first_centre_behind_front_of_hip_part": front - float(spine[0].centre[FORE]),
            "drop_from_first_centre_to_last": float(spine[0].centre[UP] - spine[-1].centre[UP]),
        },
        "vertebra_rows": [row(part, front) for part in spine],
        "chevron_rows": [row(part, front) for part in sorted_.chevrons],
    }
    shapes: dict[str, Array] = {}
    named = [("hip", [sorted_.hip]), ("vertebra", list(spine)), ("chevron", list(sorted_.chevrons))]
    for name, group in named:
        for count, part in enumerate(group, start=1):
            shapes[f"tail.{name}.{count}.points"] = part.points
            shapes[f"tail.{name}.{count}.faces"] = part.faces.astype(np.float64)
    return report, shapes


def beside(found: dict[str, Any], hulls: dict[str, Any]) -> dict[str, Any]:
    """The leg's lengths three ways, and what the rule does to each on the same bones."""
    joints, rule, hull = found["joint_to_joint"], found["rule_on_bones"], hulls["lengths"]
    out: dict[str, Any] = {}
    for name in ("thigh", "shank"):
        out[name] = {
            "joint_to_joint": joints[name],
            "rule_on_bones": rule[name],
            "hulls": hull[name],
            "rule_over_joints": rule[name] / joints[name],
            "hulls_over_joints": hull[name] / joints[name],
            "hulls_over_rule": hull[name] / rule[name],
        }
    ways = ("joint_to_joint", "rule_on_bones", "hulls")
    whole = {key: out["thigh"][key] + out["shank"][key] for key in ways}
    out["thigh_over_shank"] = {key: out["thigh"][key] / out["shank"][key] for key in ways}
    out["hip_to_ankle"] = {**whole, "rule_over_joints": whole["rule_on_bones"] / whole["joint_to_joint"], "hulls_over_joints": whole["hulls"] / whole["joint_to_joint"]}
    out["metatarsus"] = {"joint_to_joint": joints["metatarsus"], "hulls": hull["metatarsus"], "hulls_over_joints": hull["metatarsus"] / joints["metatarsus"]}
    out["knee_below_hip"] = {"joint_to_joint": joints["thigh"], "hulls": hull["thigh"], "hulls_lower_by": hull["thigh"] - joints["thigh"]}
    out["hips_apart"] = {"model": found["across"]["hips_apart"], "hulls": hulls["widths"]["hip_apart"]}
    return out


def differing(mine: Any, theirs: Any, at: str = "") -> str | None:
    """Where two tables first differ, or None."""
    if isinstance(mine, dict) and isinstance(theirs, dict):
        for key in sorted(set(mine) | set(theirs)):
            if key not in mine or key not in theirs:
                return f"{at}{key}: only in one"
            gap = differing(mine[key], theirs[key], f"{at}{key}.")
            if gap:
                return gap
        return None
    if isinstance(mine, list) and isinstance(theirs, list) and len(mine) == len(theirs):
        return next((gap for k, pair in enumerate(zip(mine, theirs, strict=True)) if (gap := differing(*pair, f"{at}{k}."))), None)
    return None if mine == theirs else f"{at[:-1]}: {mine!r} for {theirs!r}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--leg", type=Path, required=True, help=f"the archive {LEG['file']}")
    parser.add_argument("--tail", type=Path, required=True, help=f"the archive {TAIL['file']}")
    parser.add_argument("--hulls", type=Path, default=HULLS, help="the lengths the first refit read from the hulls")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--build", type=Path, help="also write the placed bones here, for the pictures")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the table is the saved one")
    args = parser.parse_args(argv)
    hulls = json.loads(args.hulls.read_text(encoding="utf-8"))
    with checked(args.leg, LEG) as archive:
        of_leg, bones = leg(archive)
    with checked(args.tail, TAIL) as archive:
        of_tail, shapes = tail(archive)
    whole = tidy(
        {
            "about": ABOUT,
            "version": VERSION,
            "sources": {"leg": LEG, "tail": TAIL, "hulls": hulls["source"]},
            "leg": of_leg,
            "tail": of_tail,
            "beside": beside(of_leg, hulls),
        }
    )
    said = (
        f"bones: leg {sum(one['kind'] == 'bone' for one in whole['leg']['bone_files'].values())} bone meshes,"
        f" {len(whole['leg']['joints'])} joints · thigh {whole['beside']['thigh']['joint_to_joint']} m between joints,"
        f" {whole['beside']['thigh']['hulls']} m by the hulls · tail {whole['tail']['vertebrae']} vertebrae"
        f" and {whole['tail']['chevrons']} chevrons"
    )
    if args.verify:
        gap = differing(whole, json.loads(args.out.read_text(encoding="utf-8")))
        if gap:
            raise SystemExit(f"bones: differs from the saved table at {gap}")
        print(f"{said} · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(whole) + "\n", encoding="utf-8")
    if args.build:
        args.build.mkdir(parents=True, exist_ok=True)
        placed: dict[str, Any] = {f"leg.{name}.points": points for name, points in bones.items()}
        with checked(args.leg, LEG) as archive:
            for name in bones:
                mesh = simm.read_bone(archive.read(f"{LEG['folder']}/bones/{name}").decode("latin-1"))
                placed[f"leg.{name}.faces"] = np.array(mesh.faces, dtype=np.float64)
        placed.update(shapes)
        placed.update({f"centre.{name}": np.array(one["centre"]) for name, one in of_leg["joints"].items()})
        np.savez_compressed(args.build / "bones.npz", **placed)
    print(f"{said} · wrote {args.out.name}")


if __name__ == "__main__":
    main()
