"""Draw the walking adult's skin before and after its corners were rounded, in the leathery hide and in one colour.

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_round_view.py -- --publish docs/bones/v18 --film

It takes the rounded skin that `tools/bones_round.py` wrote and hangs it
beside the skin as it was, on one armature that follows the published leg
bones, as `tools/bones_hide_view.py` hung the four hides. The rounding is
done again here with the skin's colours among what its points know, and has
to come to the same points.

The scene holds one animal with two skins, `before` and `after`, in the same
leathery hide. The saved file is opened again and every corner held against
the arrays before anything is drawn. `--self-test` rounds a made-up animal
and spoils it, with no study.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_hide_view as dress
import bones_skin_read as read
import bones_skin_view as worn_view
import bones_view as view
import bpy
import numpy as np
from bones import rounding
from bones_hide_view import CASE, camera, covered, drawn
from bones_hip_walk_view import mesh_of, shift
from bones_skin_view import PELVIS, UNDER, Worn
from bones_view import FPS, INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
ROUND = ROOT / "build" / "bones" / "v18" / "round.npz"
BLEND = ROOT / "build" / "bones" / "v18" / "round.blend"
OUT = ROOT / "build" / "bones" / "v18" / "views"
LOOKS = ("before", "after")
SAYS = {"before": "as it was", "after": "rounded"}
# Two ways to the same points may differ by no more than this, in metres.
SAME = 1e-9
# How the made-up tube's colour runs along it, for the self-test.
SLOPES = np.array([0.2, 0.5, 0.8])
# The frame the pictures are of, counted from nought, and the views: what each looks at and from where, ahead of the hips, to the left and up, in metres.
STILL = 159
VIEWS = {"Belly": ((0.9, 0.0, 2.0), (0.9, -5.5, 1.9), 45.0), "Under": ((0.9, 0.0, 2.0), (2.6, -3.9, 0.4), 45.0), "Follow": ((0.75, 0.0, 1.85), (0.75, -7.4, 1.9), 45.0)}
ROWS = (("Belly", "The belly from the side", False), ("Under", "From lower down, in one colour to show the shape", True), ("Foot", "The right foot", False))
CELL, FILM, WALK = (760, 480), (1080, 600), (1080, 486)
CREDITS = (dress.CREDITS[0], "The rounding is by Loop's subdivision · the colours are an artist's guess · not reviewed by a specialist")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=dress.TABLE)
    parser.add_argument("--worn", type=Path, default=dress.WORN, help="the hung skin, from tools/bones_skin.py")
    parser.add_argument("--round", type=Path, default=ROUND, help="the rounded skin, from tools/bones_round.py")
    parser.add_argument("--adult", type=Path, default=dress.ADULT, help="the adult's skin, from tools/bones_skin_read.py")
    parser.add_argument("--poses", type=Path, default=dress.POSES, help="the walks' poses, from tools/bones_hip_walk.py")
    parser.add_argument("--study", type=Path, default=read.STUDY, help="the study the pictures, the eyes and the tongue are taken from")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the scene is saved before it is drawn")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--frames-of", choices=LOOKS, help="only draw one skin's frames from the saved scene, which --film asks of two Blenders at once")
    parser.add_argument("--self-test", action="store_true", help="round a made-up animal and spoil it, with no study")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def fail(message: str) -> None:
    raise SystemExit(f"bones round view: {message}")


def two(worn: Worn, net: rounding.Net) -> tuple[Worn, dict[str, np.ndarray]]:
    """One hanging of both skins, the rounded one's points after the other's, and which of the points are whose."""
    there = len(worn.points)
    shares = net.values[:, : worn.shares.shape[1]]
    both = replace(worn, points=np.vstack([worn.points, net.points]), shares=np.vstack([worn.shares, shares]))
    return both, {"before": np.arange(there), "after": there + np.arange(len(net.points))}


def skins(worn: Worn, faces: np.ndarray, laid: np.ndarray, which: np.ndarray, soft: np.ndarray, bare: np.ndarray, net: rounding.Net, hides: list[Any]) -> dict[str, tuple[Any, np.ndarray, np.ndarray, np.ndarray]]:
    """Both skins as meshes in one hide, and for each its triangles, where they lie on the pictures and which material each has."""
    held = worn.shares.shape[1]
    # What the first net's points know is mixed as its places are, behind the shares: the colour round each and how far it is bared.
    after = {"rest": view.blender(net.points), "soft": net.values[:, held : held + 3], "bare": net.values[:, held + 3]}
    before = {"rest": view.blender(worn.points), "soft": soft, "bare": bare}
    out = {}
    for look, points, tris, on, of, known in (("before", worn.points, faces, laid, which, before), ("after", net.points, net.faces, rounding.laid(net, laid), which[net.parent], after)):
        out[look] = (covered(mesh_of(f"skin.{look}", points, tris), on, of, hides, **known), tris, on, of)
    return out


def misfit(wanted: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]], whose: str = "animal") -> str | None:
    """What is wrong with an animal's skins that should be one in the same hide, before and after."""
    coats = []
    for look, (faces, laid, which) in wanted.items():
        mesh = bpy.data.objects[f"{whose}.skin.{look}"].data
        if len(mesh.polygons) != len(faces):
            return f"the skin {look} has {len(mesh.polygons)} triangles and not {len(faces)}"
        points, of, smooth = np.empty(3 * len(faces), dtype=np.int32), np.empty(len(faces), dtype=np.int32), np.empty(len(faces), dtype=bool)
        mesh.loops.foreach_get("vertex_index", points)
        mesh.polygons.foreach_get("material_index", of)
        mesh.polygons.foreach_get("use_smooth", smooth)
        if (points.reshape(-1, 3) != faces).any():
            return f"the triangles of the skin {look} join other points"
        if (of != which).any():
            return f"some of the skin {look} has the other's material"
        if not smooth.all():
            return f"the skin {look} is shaded flat"
        if len(mesh.uv_layers) != 1:
            return f"the skin {look} has no place on the pictures"
        at = np.empty(6 * len(faces))
        mesh.uv_layers[0].data.foreach_get("uv", at)
        if np.abs(at - np.asarray(laid).ravel()).max() > 1e-6:
            return f"the pictures lie elsewhere on the skin {look}"
        for what in ("rest", "bare", "soft"):
            if what not in mesh.attributes:
                return f"the points of the skin {look} have no {what}"
        coats.append([material.name for material in mesh.materials])
    if not coats[0] or any(coat != coats[0] for coat in coats):
        return "the two skins are not in one hide"
    for name in coats[0]:
        why = dress.unwired(bpy.data.materials[name], True)
        if why:
            return f"of the hide, {why}"
    return None


def in_one_colour(on: bool) -> None:
    """Paint both skins plain, or give them back their hide. It is never saved."""
    for look in LOOKS:
        mesh = bpy.data.objects[f"animal.skin.{look}"].data
        if on:
            mesh["hide"] = [material.name for material in mesh.materials]
            plain = bpy.data.materials.get("plain") or dress.flat("plain", dress.PLAIN, 0.5)
        for k in range(len(mesh.materials)):
            mesh.materials[k] = plain if on else bpy.data.materials[mesh["hide"][k]]


def astray(net: rounding.Net, both: Worn, mine: np.ndarray, laid: np.ndarray, which: np.ndarray) -> str | None:
    """What came wrong to the rounded skin of the made-up tube, by ways that do not go through how it was built.

    Whatever is an even slope along the tube before the rounding is the same
    slope after it, since the weights add up to one. And what was cut from a
    triangle has its material and, weighed by size, its middle on the picture.
    """
    mesh = bpy.data.objects["animal.skin.after"].data
    along = net.points[:, 1] / 2
    if np.abs(both.points[mine] - net.points).max() > SAME or np.abs(both.shares[mine] - np.column_stack([along, 1 - along])).max() > SAME:
        return "the points or their shares are not the rounded ones"
    soft, bare = np.empty(4 * len(along)), np.empty(len(along))
    mesh.attributes["soft"].data.foreach_get("color", soft)
    mesh.attributes["bare"].data.foreach_get("value", bare)
    if np.abs(soft.reshape(-1, 4)[:, :3] - along[:, None] * SLOPES).max() > 1e-6 or np.abs(bare - (1 - along)).max() > 1e-6:
        return "the colour round each point or its baring did not come along"
    size = np.linalg.det(net.within)
    at, of = np.empty(6 * len(net.faces)), np.empty(len(net.faces), dtype=np.int32)
    mesh.uv_layers[0].data.foreach_get("uv", at)
    mesh.polygons.foreach_get("material_index", of)
    middle = at.reshape(-1, 3, 2).mean(axis=1)
    if max(float(np.abs(np.bincount(net.parent, weights=size * middle[:, k]) - laid.mean(axis=1)[:, k]).max()) for k in (0, 1)) > 1e-6:
        return "the triangles lie elsewhere on the pictures"
    if np.abs(np.bincount(of, weights=size, minlength=2) - np.bincount(which, minlength=2)).max() > 1e-6:
        return "the triangles have other materials"
    return None


def self_test() -> None:
    """Round a made-up tube, save both, and see the opened scene held up and nine spoiled ones noticed, each for what is wrong with it."""
    points, faces, laid, made, worn, world = dress.made_up()
    soft, bare, which = points[:, 1:2] / 2 * SLOPES, 1 - points[:, 1] / 2, np.arange(len(faces)) % 3 // 2
    # The upper half is held, as the head is, so both ways of cutting a triangle are in it.
    net = rounding.after(rounding.whole(points, faces, np.column_stack([worn.shares, soft, bare]), points[:, 1] < 1.1, 180.0), 1)
    meshes = skins(worn, faces, laid, which, soft, bare, net, [dress.leather(made, "leather"), dress.leather(made, "other")])
    both, whose = two(worn, net)
    wanted = {look: rest for look, (_, *rest) in meshes.items()}
    eye = points[:8] * 0.1
    bones = {"Eye": (mesh_of("Eye", eye, faces[:8]), eye, "pelvis")}
    staged = worn_view.stage(
        "animal", both, world, world, ["pelvis", "femur"], lambda _: shift(0.0, 0.0, 0.1), {look: (meshes[look][0], whose[look]) for look in LOOKS}, dict.fromkeys(LOOKS, INK), bones, {"Eye": INK}, view.group("Animal"), [0, 1, 2, 3], True
    )

    why = astray(net, both, whose["after"], laid, which)
    if why:
        fail(why)

    def wrong() -> str | None:
        return misfit(wanted) or worn_view.failing(worn_view.held_up([staged], [0, 1, 3]))

    def mesh(look: str) -> Any:
        return bpy.data.objects[f"animal.skin.{look}"].data

    def spoil_point() -> None:
        mesh("after").vertices[len(points)].co.x += 0.01

    def spoil_share() -> None:
        # Of a point that both bones hold: Blender makes the shares of a point add up to one, so one bone's alone can be any number.
        shared = int(np.abs(net.values[:, 0] - 0.5).argmin())
        bpy.data.objects["animal.skin.after"].vertex_groups[1].add([shared], 0.1, "REPLACE")

    def spoil_laid() -> None:
        mesh("after").uv_layers[0].data[7].uv.x += 0.1

    def spoil_material() -> None:
        mesh("after").polygons[3].material_index = 1 - mesh("after").polygons[3].material_index

    def spoil_smooth() -> None:
        mesh("after").polygons[5].use_smooth = False

    def spoil_known() -> None:
        mesh("after").attributes.remove(mesh("after").attributes["soft"])

    def spoil_hide() -> None:
        mesh("before").materials[0] = bpy.data.materials["made"]

    def spoil_faces() -> None:
        mesh("after").flip_normals()

    def spoil_net() -> None:
        thing = bpy.data.objects["animal.skin.after"]
        thing.data = mesh("before")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        made.use_fake_user = True
        worn_view.saved_and_opened(path)
        why = wrong()
        if why:
            fail(f"a sound scene was refused: {why}")
        spoiled = {}
        spoils = {
            spoil_point: "a corner of the skin",
            spoil_share: "a corner of the skin",
            spoil_laid: "the pictures lie elsewhere",
            spoil_material: "the other's material",
            spoil_smooth: "shaded flat",
            spoil_known: "have no soft",
            spoil_hide: "not in one hide",
            spoil_faces: "join other points",
            spoil_net: "triangles and not",
        }
        for spoil, says in spoils.items():
            bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
            spoil()
            why = wrong()
            if why is None or says not in why:
                fail(f"of {spoil.__name__} was said: {why}")
            spoiled[spoil.__name__] = why
    print(json.dumps({"self_test": "ok", "triangles": [len(faces), len(net.faces)], "spoiled": spoiled}))


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    if args.frames_of:
        dress.frames_of(args.frames_of, args.blend, args.out, "Follow", FILM, LOOKS)
        return
    got = dress.taken(args.table, args.worn, args.adult, args.poses, args.study)
    count = len(got.world)
    with np.load(args.round, allow_pickle=False) as saved:
        done = {name: saved[name] for name in saved.files}
    if str(done["marked"]) != str(got.held["marked"]) or str(done["study_sha256"]) != str(got.adult["study_sha256"]):
        fail("the rounded skin is not this skin's, or was asked of another walk")
    known = np.column_stack([got.worn.shares, got.soft, got.bare])
    net = rounding.after(rounding.whole(got.worn.points, got.faces.astype(np.int64), known, done["free"], float(done["tip"])), int(done["rounds"]))
    if len(net.points) != len(done["points"]) or (net.faces != done["faces"]).any() or np.abs(net.points - done["points"]).max() > SAME:
        fail("rounded again, the skin is not the one the table was made from")

    scene = bpy.context.scene
    scene.name = "Walk"
    scene.frame_start, scene.frame_end, scene.render.fps = 1, count, FPS
    dress.outside(scene)
    dress.cleared(got.coats)
    hides = [dress.leather(one, f"leather {one.name}") for one in got.artists]
    meshes = skins(got.worn, got.faces, got.laid, got.which, got.soft, got.bare, net, hides)
    both, whose = two(got.worn, net)
    wanted = {look: rest for look, (_, *rest) in meshes.items()}
    beside = {name: (covered(mesh_of(name, there, tris), *got.coats[name]), there, PELVIS) for name, (there, tris) in got.hung.items()}
    place = shift(0.0, 0.0, -UNDER)
    staged = worn_view.stage(
        "animal",
        both,
        got.held[f"{CASE}.carried"],
        worn_view.set_out(got.world, got.order, got.out_by),
        got.order,
        lambda _: place,
        {look: (meshes[look][0], whose[look]) for look in LOOKS},
        dict.fromkeys(LOOKS, INK),
        beside,
        dict.fromkeys(beside, INK),
        view.group("Animal"),
        list(range(count)),
        True,
    )

    hips = float(got.world[STILL, got.order.index("femur"), 0, 3])
    still = staged.wanted(STILL)[whose["before"]]
    foot = still[np.asarray(got.keep > 0.5) & (still[:, 1] < 0) & (still[:, 2] < 0.6)].mean(axis=0)
    for name, (target, at, lens) in VIEWS.items():
        camera(name, (hips + target[0], *target[1:]), (hips + at[0], *at[1:]), lens)
    camera("Foot", (foot[0] + 0.05, foot[1], 0.4), (foot[0] + 1.0, foot[1] - 2.6, 0.9), 50.0)
    top = float(still[:, 2].max())
    camera("Beside", (hips - 0.6, 0.0, top / 2 - 0.05), (hips + dress.AHEAD, -17.0, top / 2 + 0.8), 48.0)
    follow = bpy.data.objects["Follow"]
    start = float(follow.location.x)
    for frame in range(count):
        follow.location.x = start + float(got.by[frame][0] - got.by[STILL][0])
        follow.keyframe_insert(data_path="location", frame=frame + 1)

    dress.unburdened()
    worn_view.saved_and_opened(args.blend)
    scene = bpy.context.scene
    found = worn_view.held_up([staged], sorted({0, 9, STILL, count - 1}))
    why = worn_view.failing(found) or misfit(wanted)
    if why or scene.frame_end != count:
        fail(f"opened again, {why or 'the scene has not the walk\'s frames'}")

    args.out.mkdir(parents=True, exist_ok=True)
    scene.frame_set(STILL + 1)
    wide, tall = CELL
    size = (2 * wide + 80, 190 + len(ROWS) * (tall + 64) + 70)
    said = [("The skin's corners, before and after", 30, 66, 48, INK, "LEFT"), (f"The same frame of the walk, {STILL + 1} of {count}, in the same light. On the left {SAYS['before']}, on the right {SAYS['after']}.", 30, 112, 25, SOFT, "LEFT")]
    said += [(says, 30, 172 + (tall + 64) * k, 30, INK, "LEFT") for k, (_, says, _) in enumerate(ROWS)]
    said += [(credit, 30, size[1] - 40 + 25 * k, 19, SOFT, "LEFT") for k, credit in enumerate(CREDITS)]
    cells = []
    for k, (name, _, plain) in enumerate(ROWS):
        if plain:
            in_one_colour(True)
        cells += [(("-i", drawn(args.out / f"{name.lower()}-{look}.png", look, name, CELL, LOOKS)), 30 + j * (wide + 20), 186 + (tall + 64) * k) for j, look in enumerate(LOOKS)]
        if plain:
            in_one_colour(False)
    walks = [(("-i", drawn(args.out / f"walk-{look}.png", look, "Beside", WALK, LOOKS)), 0, 170 + 540 * k) for k, look in enumerate(LOOKS)]
    head = [("The walking adult, its skin rounded", 30, 62, 42, INK, "LEFT"), ("The same animal, bones and walk. Only the skin's corners differ.", 30, 104, 22, SOFT, "LEFT")]
    walk_said = head + [(SAYS[look], 30, 154 + 540 * k, 27, INK, "LEFT") for k, look in enumerate(LOOKS)] + [(credit, 30, 1240 + 22 * k, 14.5, SOFT, "LEFT") for k, credit in enumerate(CREDITS)]
    pictures = {"corners": (dress.sheet(args.out / "paper-corners.png", size, said), cells), "walk": (dress.sheet(args.out / "paper-walk.png", (1080, 1280), walk_said), walks)}
    for name, (under, placed) in pictures.items():
        dress.laid_out(under, placed, args.out / f"{name}.png", "-frames:v", "1")
        if args.publish:
            dress.as_webp(args.out / f"{name}.png", args.publish / f"{name}.webp")
    if args.film:
        tall = FILM[1]
        film_said = head + [(SAYS[look], 30, 154 + (tall + 54) * k, 27, INK, "LEFT") for k, look in enumerate(LOOKS)] + [(credit, 30, 170 + 2 * (tall + 54) - 24 + 22 * k, 14.5, SOFT, "LEFT") for k, credit in enumerate(CREDITS)]
        paper = dress.sheet(args.out / "paper-film.png", (FILM[0], 170 + 2 * (tall + 54) + 14), film_said)
        asked = [bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--blend", str(args.blend), "--out", str(args.out)]
        working = [subprocess.Popen([*asked, "--frames-of", look], stdout=subprocess.DEVNULL) for look in LOOKS]
        if sum(abs(one.wait()) for one in working):
            fail("a Blender stopped before its frames were drawn")
        films = [(("-framerate", FPS, "-start_number", 1, "-i", args.out / "frames" / look / "%04d.png"), 0, 170 + (tall + 54) * k) for k, look in enumerate(LOOKS)]
        dress.laid_out(paper, films, args.out / "round.mp4", "-frames:v", count, "-r", FPS, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "21")
    print(json.dumps({"reopened": {**found, "skin_m": float(f"{found['skin_m']:.2g}"), "bones_m": float(f"{found['bones_m']:.2g}")}, "triangles": [len(got.faces), len(net.faces)]}))


if __name__ == "__main__":
    main()
