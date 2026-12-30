"""Draw the adult walking as it did and with its legs let out at the hip, in one hide and on one ground.

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_new_walk_view.py -- --publish docs/bones/v22 --film

It takes the skin that `tools/bones_round.py` rounded and hangs it twice, as
`tools/bones_hide_view.py` hung the hides: once on the published leg bones as
they walked until now, and once as `tools/bones/walks.py` has them walk from
here on. Both animals stand in the same place and only one is ever drawn.

Beside them stand the two legs' skins alone, green and sand, at one frame of
each walk, for the picture of where they meet.

The saved file is opened again and every corner of every skin held against
the arrays, and the width across each animal's knees against what the table
tool found, before anything is drawn. `--self-test` hangs a made-up animal
twice and spoils it, with no study.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_hide_view as dress
import bones_round_view as shaped
import bones_skin_view as worn_view
import bones_view as view
import bpy
import numpy as np
from bones import rounding, walks
from bones_hip_walk_view import mesh_of, shift
from bones_skin_view import PELVIS, UNDER, Staged, Worn
from bones_view import FPS, INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v22" / "new_walk.json"
CARRIED = ROOT / "build" / "bones" / "v22" / "carried.npz"
BLEND = ROOT / "build" / "bones" / "v22" / "walk.blend"
OUT = ROOT / "build" / "bones" / "v22" / "views"
WALKS = {"before": walks.BEFORE, "now": walks.NOW}
SAYS = {"before": "as it walked until now", "now": "let out at the hip"}
CASES = {"as_scanned": "hips as scanned", "set_out": "each leg {:.0f} cm farther out"}
# The rounded skin, by the name the rounding study's picture tool gives it.
SKIN = "after"
# The legs' skins: the animal's right and its left.
PAIR = {"R": (0.30, 0.45, 0.33, 1.0), "L": (0.72, 0.56, 0.28, 1.0)}
# How near the width across the opened scene's knees has to be to what the table tool found, in metres.
WIDE = 1e-4
KNEE = ("knee", "shin")
# What is filmed: which animal, from where, and how large, in pixels.
FILMED = {"front-before": ("before", "Front", (520, 760)), "front-now": ("now", "Front", (520, 760)), "side-now": ("now", "Quarter", (1080, 640))}
FILM_PX = (1080, 1760)
# The views: what each looks at and from where, ahead of the hips, to the left and up, in metres.
VIEWS = {"Front": ((0.0, 0.0, 2.2), (24.0, 0.0, 1.5), 145.0), "Quarter": ((-0.55, 0.0, 1.9), (9.6, -13.0, 2.5), 52.0), "Legs": ((0.0, 0.0, 1.7), (24.0, 0.0, 1.5), 215.0)}
LEG_PX = (560, 660)
CREDITS = (dress.CREDITS[0], "The colours are an artist's guess · every frame a pose that would stay up if it stopped · not reviewed by a specialist")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--carried", type=Path, default=CARRIED, help="the skin's matrices on both walks, from tools/bones_new_walk.py")
    parser.add_argument("--round", type=Path, default=shaped.ROUND, help="the rounded skin, from tools/bones_round.py")
    parser.add_argument("--study", type=Path, default=dress.read.STUDY, help="the study the pictures, the eyes and the tongue are taken from")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the scene is saved before it is drawn")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--frames-of", choices=FILMED, help="only draw one of the film's views from the saved scene, which --film asks of three Blenders at once")
    parser.add_argument("--self-test", action="store_true", help="hang a made-up animal twice and spoil it, with no study")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def fail(message: str) -> None:
    raise SystemExit(f"bones new walk view: {message}")


def kneed(worn: Worn) -> dict[str, np.ndarray]:
    """Which points of the skin are each knee's, by the carrier that holds them most."""
    most = worn.shares.argmax(axis=1)
    return {side: np.flatnonzero(np.isin(most, [k for k, name in enumerate(worn.carriers) if name in {f"{part}.{side}" for part in KNEE}])) for side in PAIR}


def as_wide(name: str, knees: Mapping[str, np.ndarray]) -> float:
    """How wide an animal of the opened scene is across its knees. The animal's right is where Blender's second axis is least."""
    there = worn_view.corners_of(f"{name}.skin.{SKIN}")[:, 1]
    return float(there[knees["L"]].max() - there[knees["R"]].min())


def misplaced(knees: Mapping[str, np.ndarray], told: Mapping[str, np.ndarray], frames: Sequence[int]) -> str | None:
    """Which animal, if any, does not stand on its own walk: as wide across the knees as the table tool found that walk to be."""
    for name, wide in told.items():
        for frame in frames:
            bpy.context.scene.frame_set(frame + 1)
            bpy.context.view_layer.update()
            found = as_wide(name, knees)
            if abs(found - float(wide[frame])) > WIDE:
                return f"at frame {frame + 1} the animal {name} is {found:.3f} m across the knees and not {float(wide[frame]):.3f}"
    return None


def dressed_alike(wanted: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]], names: Sequence[str] = tuple(WALKS)) -> str | None:
    """What is wrong with the skin the animals wear, which is one skin: only the walk may differ."""
    first, *others = (bpy.data.objects[f"{name}.skin.{SKIN}"].data for name in names)
    if any(other != first for other in others):
        return "the two animals do not wear one skin" if len(others) == 1 else "the animals do not wear one skin"
    return shaped.misfit(wanted, names[0])


def rounded_again(got: dress.Taken, done: Mapping[str, Any]) -> tuple[Worn, rounding.Net]:
    """The hung skin rounded as the rounding study rounded it, and the net it lies on."""
    known = np.column_stack([got.worn.shares, got.soft, got.bare])
    net = rounding.after(rounding.whole(got.worn.points, got.faces.astype(np.int64), known, done["free"], float(done["tip"])), int(done["rounds"]))
    if len(net.points) != len(done["points"]) or (net.faces != done["faces"]).any() or np.abs(net.points - done["points"]).max() > shaped.SAME:
        fail("rounded again, the skin is not the one the table was made from")
    return replace(got.worn, points=net.points, shares=net.values[:, : got.worn.shares.shape[1]]), net


def in_hide(got: dress.Taken, net: rounding.Net) -> tuple[Any, tuple[np.ndarray, np.ndarray, np.ndarray], dict[str, tuple[Any, np.ndarray, str]]]:
    """The rounded skin as a mesh in the leathery hide, what its triangles have to be, and what hangs on the head beside it."""
    hides = [dress.leather(one, f"leather {one.name}") for one in got.artists]
    mesh, *rest = shaped.skins(got.worn, got.faces, got.laid, got.which, got.soft, got.bare, net, hides)[SKIN]
    beside = {name: (dress.covered(mesh_of(name, there, tris), *got.coats[name]), there, PELVIS) for name, (there, tris) in got.hung.items()}
    return mesh, (rest[0], rest[1], rest[2]), beside


def alone(who: str) -> None:
    """Draw one animal, and move no other."""
    for thing in bpy.data.objects:
        name = thing.name.split(".")[0]
        if thing.type == "MESH" and thing.name != "Ground":
            thing.hide_render = thing.hide_viewport = name != who


def drawn(path: Path, who: str, seen_by: str, size: Sequence[int]) -> Path:
    scene = bpy.context.scene
    alone(who)
    scene.camera = bpy.data.objects[seen_by]
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGB"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return path


def frames_of(name: str, blend: Path, out: Path) -> None:
    bpy.ops.wm.open_mainfile(filepath=str(blend), use_scripts=False)
    who, seen_by, size = FILMED[name]
    scene = bpy.context.scene
    folder = out / "frames" / name
    folder.mkdir(parents=True, exist_ok=True)
    alone(who)
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        drawn(folder / f"{frame:04d}.png", who, seen_by, size)


def self_test() -> None:
    """Hang a made-up tube on two walks, save both, and see the opened scene held up and seven spoiled ones noticed, each for what is wrong with it."""
    points, faces, laid, made, worn, world = dress.made_up()
    worn = replace(worn, carriers=["knee.L", "shin.R"])
    # The made-up animal's upper end is its left knee and its lower end its right.
    other = np.array(world)
    other[:, 1, 2, 3] += 0.05
    soft, bare, which = points[:, 1:2] / 2 * shaped.SLOPES, 1 - points[:, 1] / 2, np.zeros(len(faces), dtype=np.int64)
    hide = dress.leather(made, "leather")
    known = {"rest": view.blender(points), "soft": soft, "bare": bare}
    whole = np.arange(len(points))
    films = {"before": world, "now": other}
    knees = kneed(worn)

    def skins(at: np.ndarray) -> np.ndarray:
        return np.einsum("nk,kij,nj->ni", worn.shares, at, np.column_stack([points, np.ones(len(points))]))[:, :3]

    told = {name: np.array([skins(at)[knees["R"], 2].max() - skins(at)[knees["L"], 2].min() for at in film]) for name, film in films.items()}

    mesh = dress.covered(mesh_of(f"skin.{SKIN}", points, faces), laid, which, [hide], **known)

    def staged_on(over: Mapping[str, np.ndarray]) -> list[Staged]:
        return [
            worn_view.stage(name, worn, film, film, ["pelvis", "femur"], lambda _: shift(0.0, 0.0, 0.1), {SKIN: (mesh, whole)}, {SKIN: INK}, {"Eye": (eye_mesh, eye, "pelvis")}, {"Eye": INK}, view.group(name), [0, 1, 2, 3], True)
            for name, film in over.items()
        ]

    eye = points[:8] * 0.1
    eye_mesh = mesh_of("Eye", eye, faces[:8])
    staged = staged_on(films)
    wanted = {SKIN: (faces, laid, which)}

    def wrong() -> str | None:
        found = worn_view.failing(worn_view.held_up(staged, [0, 1, 3]))
        return dressed_alike(wanted) or misplaced(knees, told, [0, 1, 3]) or found

    def spoil_swap() -> None:
        # Each animal on the other's walk, with nothing else about either wrong.
        first, second = bpy.data.objects[f"before.skin.{SKIN}"], bpy.data.objects[f"now.skin.{SKIN}"]
        first.modifiers[0].object, second.modifiers[0].object = second.modifiers[0].object, first.modifiers[0].object

    def spoil_one() -> None:
        # Both on the walk as it was.
        bpy.data.objects[f"now.skin.{SKIN}"].modifiers[0].object = bpy.data.objects[f"before.skin.{SKIN}"].modifiers[0].object

    def spoil_point() -> None:
        # Off the outline of both knees, so the width does not tell of it.
        bpy.data.objects[f"now.skin.{SKIN}"].data.vertices[2].co.x += 0.01

    def spoil_eye() -> None:
        bpy.data.objects["now.Eye"].parent = bpy.data.objects["now.femur"]

    def spoil_hide() -> None:
        bpy.data.objects[f"now.skin.{SKIN}"].data.materials[0] = bpy.data.materials["made"]

    def spoil_smooth() -> None:
        bpy.data.objects[f"before.skin.{SKIN}"].data.polygons[5].use_smooth = False

    def spoil_own() -> None:
        thing = bpy.data.objects[f"now.skin.{SKIN}"]
        thing.data = thing.data.copy()

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        made.use_fake_user = True
        worn_view.saved_and_opened(path)
        why = wrong()
        if why:
            fail(f"a sound scene was refused: {why}")
        for who in films:
            alone(who)
            seen = sorted(thing.name for thing in bpy.data.objects if thing.type == "MESH" and not thing.hide_render)
            if seen != [f"{who}.Eye", f"{who}.skin.{SKIN}"]:
                fail(f"with {who} alone, what is drawn is {seen}")
        spoiled = {}
        spoils = {
            spoil_swap: "across the knees",
            spoil_one: "the animal now is",
            spoil_point: "a corner of the skin",
            spoil_eye: "a corner of the bones",
            spoil_hide: "of the hide",
            spoil_smooth: "shaded flat",
            spoil_own: "do not wear one skin",
        }
        for spoil, says in spoils.items():
            bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
            spoil()
            why = wrong()
            if why is None or says not in why:
                fail(f"of {spoil.__name__} was said: {why}")
            spoiled[spoil.__name__] = why
    print(json.dumps({"self_test": "ok", "spoiled": spoiled}))


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    if args.frames_of:
        frames_of(args.frames_of, args.blend, args.out)
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    carried, done = walks.held(args.carried), walks.held(args.round)
    marks = [table["walks"][key]["sha256_of_matrices"] for key in WALKS]
    if [str(mark) for mark in carried["marked"]] != marks or str(carried["study_sha256"]) != table["source"]["adult"]["sha256"]:
        fail("the arrays are not the ones the table was made from")
    got = dress.taken(dress.TABLE, dress.WORN, dress.ADULT, dress.POSES, args.study)
    if str(got.held["marked"]) != marks[0] or str(done["marked"]) != marks[0]:
        fail("the skin was hung on another walk than the one the table calls the old one")
    count = len(got.world)
    worn, net = rounded_again(got, done)
    films = {key: walks.held(walk.poses) for key, walk in WALKS.items()}
    worlds = {key: np.asarray(films[key][f"{walk.name}.world"], dtype=np.float64) for key, walk in WALKS.items()}
    out = float(carried["out"])

    scene = bpy.context.scene
    scene.name = "Walk"
    scene.frame_start, scene.frame_end, scene.render.fps = 1, count, FPS
    dress.outside(scene)
    dress.cleared(got.coats)
    mesh, rest, beside = in_hide(got, net)
    whole, every = np.arange(len(worn.points)), list(range(count))

    def ground(_: int) -> np.ndarray:
        return shift(0.0, 0.0, -UNDER)

    staged = [
        worn_view.stage(key, worn, carried[f"{key}.set_out.carried"], worn_view.set_out(world, got.order, out), got.order, ground, {SKIN: (mesh, whole)}, {SKIN: INK}, beside, dict.fromkeys(beside, INK), view.group(key), every, True)
        for key, world in worlds.items()
    ]
    # The frame at which a lifted foot passes the one that is down, which is where the legs come nearest.
    ahead = np.abs(worlds["now"][:, got.order.index("meta"), 0, 3] - worlds["now"][:, got.order.index("meta_L"), 0, 3])
    passing = int(np.where(np.asarray(films["now"][f"{walks.NOW.name}.down"]).all(axis=1), np.inf, ahead).argmin())
    legs = {}
    for side, colour in PAIR.items():
        part, used = worn_view.dressed(f"leg.{side}", worn, carried[f"faces.leg.{side}"])
        part.materials.append(dress.flat(f"leg.{side}", colour, 0.6))
        part.polygons.foreach_set("use_smooth", np.ones(len(part.polygons), dtype=bool))
        legs[side] = (part, used)
    stills = [
        worn_view.stage(f"{key}-{case}", worn, carried[f"{key}.{case}.carried"], worn_view.set_out(world, got.order, by), got.order, ground, legs, dict.fromkeys(PAIR, INK), {}, {}, view.group(f"{key}-{case}"), [passing], False)
        for key, world in worlds.items()
        for case, by in (("as_scanned", 0.0), ("set_out", out))
    ]
    for one in stills:
        # A leg's skin alone has no bone to hold against the arrays; the pelvis's handle is all it hangs on that is not a leg.
        one.bones.clear()

    hips = float(worlds["now"][passing, got.order.index("femur"), 0, 3])
    for name, (target, at, lens) in VIEWS.items():
        thing = dress.camera(name, (hips + target[0], *target[1:]), (hips + at[0], *at[1:]), lens)
        if name != "Legs":
            start = float(thing.location.x)
            for frame in every:
                thing.location.x = start + float(got.by[frame][0] - got.by[passing][0])
                thing.keyframe_insert(data_path="location", frame=frame + 1)

    dress.unburdened()
    worn_view.saved_and_opened(args.blend)
    scene = bpy.context.scene
    checked = sorted({0, passing, count // 2, count - 1})
    found = worn_view.held_up([*staged, *stills], checked)
    whys = [worn_view.failing(found), dressed_alike({SKIN: rest}), misplaced(kneed(worn), {key: carried[f"{key}.set_out.knees"] for key in WALKS}, checked)]
    if any(whys) or scene.frame_end != count:
        fail(f"opened again, {next((why for why in whys if why), 'the scene has not the walk\'s frames')}")

    args.out.mkdir(parents=True, exist_ok=True)
    scene.frame_set(passing + 1)
    wide, tall = FILMED["front-now"][2]
    title = "T. rex, its legs let out at the hip"
    wider = [100 * float(one) for one in table["knees"]["wider"]]
    said = [
        (title, 30, 62, 42, INK, "LEFT"),
        (f"The same animal, steps and ground, but {wider[0]:.0f} to {wider[2]:.0f} cm wider across the knees.", 30, 104, 22, SOFT, "LEFT"),
        (SAYS["before"], 30, 152, 26, INK, "LEFT"),
        (SAYS["now"], 30 + wide + 20, 152, 26, INK, "LEFT"),
        ("How it walks from here on", 30, 170 + tall + 44, 26, INK, "LEFT"),
        *((credit, 30, FILM_PX[1] - 46 + 22 * k, 14.5, SOFT, "LEFT") for k, credit in enumerate(CREDITS)),
    ]
    places = {"front-before": (10, 170), "front-now": (30 + wide, 170), "side-now": (0, 170 + tall + 62)}
    paper = dress.sheet(args.out / "paper-walk.png", FILM_PX, said)
    shown = [(("-i", drawn(args.out / f"{name}.png", *FILMED[name])), *places[name]) for name in FILMED]
    dress.laid_out(paper, shown, args.out / "walk.png", "-frames:v", "1")

    across, down = LEG_PX
    size = (2 * across + 80, 170 + 2 * (down + 84) + 66)
    said = [("The two legs' skins from in front, one foot passing the other", 30, 64, 40, INK, "LEFT"), (f"Frame {passing + 1} of {count}, the animal's right in green. Under each, in how many frames the skins pass through each other.", 30, 106, 23, SOFT, "LEFT")]
    cells = []
    for k, (case, says) in enumerate(CASES.items()):
        for j, key in enumerate(WALKS):
            left, top = 30 + j * (across + 20), 170 + (down + 84) * k
            row = table["cases"][case][key]["through"]
            said.append((f"{SAYS[key]}, {says.format(100 * out)}", left, top - 12, 25, INK, "LEFT"))
            said.append((f"thighs {row['thighs']} · shanks {row['shanks']} · feet {row['feet']}, of {row['frames']}", left, top + down + 28, 23, SOFT, "LEFT"))
            cells.append((("-i", drawn(args.out / f"legs-{key}-{case}.png", f"{key}-{case}", "Legs", LEG_PX)), left, top))
    said += [(credit, 30, size[1] - 34 + 24 * k, 17, SOFT, "LEFT") for k, credit in enumerate(CREDITS[:1] + ("Hips set as wide as a scanned hip has them, or as the artist's own rig has them · not reviewed by a specialist",))]
    dress.laid_out(dress.sheet(args.out / "paper-legs.png", size, said), cells, args.out / "legs.png", "-frames:v", "1")
    if args.publish:
        for name in ("walk", "legs"):
            dress.as_webp(args.out / f"{name}.png", args.publish / f"{name}.webp")
    if args.film:
        asked = [bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--blend", str(args.blend), "--out", str(args.out)]
        working = [subprocess.Popen([*asked, "--frames-of", name], stdout=subprocess.DEVNULL) for name in FILMED]
        if sum(abs(one.wait()) for one in working):
            fail("a Blender stopped before its frames were drawn")
        moving = [(("-framerate", FPS, "-start_number", 1, "-i", args.out / "frames" / name / "%04d.png"), *places[name]) for name in FILMED]
        dress.laid_out(paper, moving, args.out / "new_walk.mp4", "-frames:v", count, "-r", FPS, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "21")
    print(json.dumps({"reopened": {**found, "skin_m": float(f"{found['skin_m']:.2g}"), "bones_m": float(f"{found['bones_m']:.2g}")}, "frame_shown": passing + 1, "wider_cm": [round(one, 1) for one in wider]}))


if __name__ == "__main__":
    main()
