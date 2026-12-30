"""Draw the adult in its hide on the walk in use and on the walk that keeps going, with both of its steps: two pictures and, with --film, a film.

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_fall_skin_view.py -- --publish docs/bones/v25 --film

It takes the skin that `tools/bones_round.py` rounded and hangs it three times,
as `tools/bones_new_walk_view.py` hung it twice, on the matrices that
`tools/bones_fall_skin.py` wrote. The three animals stand in one place and only
one is ever drawn. Beside them stand the two legs' skins alone, green and sand,
at one frame of each walk.

The film has two parts. First the walks go in step, frame for frame, and then
each at its own pace. A frame is drawn once and used wherever it is shown.

The saved file is opened again and every corner of every skin held against
the arrays, and the width across each animal's knees against what the table
tool found, before anything is drawn. `--self-test` hangs a made-up animal on
three walks and spoils it, with no study.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_hide_view as dress
import bones_new_walk_view as page
import bones_round_view as shaped
import bones_skin_view as worn_view
import bones_view as view
import bpy
import numpy as np
from bones import walks
from bones_hip_walk_view import mesh_of, shift
from bones_new_walk_view import PAIR, SKIN
from bones_skin_view import UNDER, Staged
from bones_view import FPS, INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v25" / "fall_skin.json"
CARRIED = ROOT / "build" / "bones" / "v25" / "carried.npz"
POSES = ROOT / "build" / "bones" / "v24" / "fall.npz"
BLEND = ROOT / "build" / "bones" / "v25" / "walks.blend"
OUT = ROOT / "build" / "bones" / "v25" / "views"
IN_USE, SAME_STEP, LONGER = WALKS = ("stands", "likeliest", "strides")
SAYS = {IN_USE: "The walk in use", SAME_STEP: "Keeps going, the same step", LONGER: "Keeps going, a longer step"}
# How each animal is drawn: from where, how large in pixels, and how far from the left.
SEEN = {"Quarter": ((700, 470), 10), "Front": ((350, 470), 720)}
FIRST, PITCH = 178, 524
FILM_PX = (1080, 1800)
LEG_PX = (340, 600)
# The legs alone are seen from a little farther off than Bones V22 saw them, as the body that stops over each foot takes them farther to the side.
LEG_LENS = 178.0
# The strip under each pair of legs: the frames of the stride from left to right, those in which the skins meet, and the one shown above it.
STRIP, TRACK, MET, MARK = 14, "0xDDE0E3", "0xB4452F", "0x1A1C21"
# Of the second part of the film: how long the new walks stand before they set off and after they have stopped, in seconds.
REST = 0.75
# How many Blenders draw the film's frames at once.
AT_ONCE = 4
CREDITS = (page.CREDITS[0], "The colours are an artist's guess · each leg set 12 cm out to the artist's hips · a rule's walk, not a recorded one · not reviewed by a specialist")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--carried", type=Path, default=CARRIED, help="the skin's matrices on the three walks, from tools/bones_fall_skin.py")
    parser.add_argument("--poses", type=Path, default=POSES, help="the walks, from tools/bones_fall.py")
    parser.add_argument("--round", type=Path, default=shaped.ROUND, help="the rounded skin, from tools/bones_round.py")
    parser.add_argument("--study", type=Path, default=dress.read.STUDY, help="the study the pictures, the eyes and the tongue are taken from")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the scene is saved before it is drawn")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--share", type=int, help="used by --film: draw one share of the film's frames from the saved scene")
    parser.add_argument("--self-test", action="store_true", help="hang a made-up animal on three walks and spoil it, with no study")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def fail(message: str) -> None:
    raise SystemExit(f"bones fall skin view: {message}")


def in_step(films: Mapping[str, Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Which frame of each walk to show so that all swing their feet together, for as long as the walk in use lasts."""
    used = films[IN_USE]
    k = np.arange(len(used["times"]))
    return {name: np.clip(k + int(one["stride"][0]) - int(used["stride"][0]), 0, len(one["times"]) - 1) for name, one in films.items()}


def own_pace(films: Mapping[str, Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Which frame of each walk to show so that a second of film is a second of each, until the new ones have stopped."""
    late, ends = {}, []
    for name, one in films.items():
        still = int(one["still"])
        late[name] = 0.0 if name == IN_USE else max(float(one["times"][still]) - REST, 0.0)
        if name != IN_USE:
            ends.append(float(one["times"][len(one["times"]) - 1 - still]) - late[name] + REST)
    film = np.arange(round(max(ends) * FPS) + 1) / FPS
    return {name: np.clip(np.searchsorted(one["times"], film + late[name] - 1e-9), 0, len(one["times"]) - 1) for name, one in films.items()}


def passing(world: np.ndarray, down: np.ndarray, order: Sequence[str]) -> int:
    """The frame at which a lifted foot passes the one that is down, which is where the legs come nearest."""
    ahead = np.abs(world[:, order.index("meta"), 0, 3] - world[:, order.index("meta_L"), 0, 3])
    return int(np.where(np.asarray(down).all(axis=1), np.inf, ahead).argmin())


def asked_for(orders: Sequence[Mapping[str, np.ndarray]]) -> list[tuple[str, int]]:
    """Every frame of every walk that the film shows anywhere, once."""
    return [(name, int(k)) for name in WALKS for k in np.unique(np.concatenate([order[name] for order in orders]))]


def shot(folder: Path, name: str, frame: int, seen_by: str) -> Path:
    return folder / f"{name}-{seen_by.lower()}" / f"{frame:04d}.png"


def share_of(blend: Path, out: Path, share: int) -> None:
    """Draw one share of the frames, each from both places while the animal stands in it."""
    bpy.ops.wm.open_mainfile(filepath=str(blend), use_scripts=False)
    asked = json.loads((out / "asked.json").read_text(encoding="utf-8"))
    mine = np.array_split(np.arange(len(asked)), AT_ONCE)[share]
    last = None
    for name, frame in (asked[k] for k in mine):
        if name != last:
            page.alone(name)
            last = name
        bpy.context.scene.frame_set(frame + 1)
        for seen_by, (size, _) in SEEN.items():
            page.drawn(shot(out / "frames", name, frame, seen_by), name, camera_of(name, seen_by), size)


def camera_of(name: str, seen_by: str) -> str:
    return f"{seen_by}.{name}"


def in_order(folder: Path, frames: Path, name: str, seen_by: str, order: Sequence[int]) -> Path:
    """The drawn frames under the numbers the film shows them at."""
    folder = folder / f"{name}-{seen_by.lower()}"
    folder.mkdir(parents=True, exist_ok=True)
    for k, frame in enumerate(order):
        there = folder / f"{k:04d}.png"
        there.unlink(missing_ok=True)
        os.symlink(shot(frames, name, int(frame), seen_by).resolve(), there)
    return folder


def lettered(table: Mapping[str, Any], line: str) -> list[tuple[str, float, float, float, Any, str]]:
    """The words of the page: a title, a line, and over each animal which walk it is on."""
    said = [("T. rex in its skin, on three walks", 30, 62, 42, INK, "LEFT"), (line, 30, 106, 23, SOFT, "LEFT")]
    for k, name in enumerate(WALKS):
        walk = table["walks"][name]
        said.append((f"{SAYS[name]} · {walk['step_m']:.2f} m a step, {walk['steps_a_second']:.2f} a second", 30, FIRST + PITCH * k - 16, 25, INK, "LEFT"))
    return said + [(credit, 30, FILM_PX[1] - 34 + 22 * k, 13.5, SOFT, "LEFT") for k, credit in enumerate(CREDITS)]


def places() -> list[tuple[str, str, int, int]]:
    """Which animal is seen from where, and where on the page."""
    return [(name, seen_by, left, FIRST + PITCH * k) for k, name in enumerate(WALKS) for seen_by, (_, left) in SEEN.items()]


def filmed(table: Mapping[str, Any], films: Mapping[str, Mapping[str, Any]], blend: Path, out: Path) -> Path:
    """Draw every frame that is shown, several Blenders at once, and lay both parts of the film on their pages."""
    slower = 1 / FPS / float(films[SAME_STEP]["times"][1] - films[SAME_STEP]["times"][0])
    parts = {f"In step, frame for frame: the two new walks are shown {slower:.1f} times slower than they go.": in_step(films), "Each at its own pace.": own_pace(films)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "asked.json").write_text(json.dumps(asked_for(list(parts.values()))), encoding="utf-8")
    asked = [bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--blend", str(blend), "--out", str(out)]
    working = [subprocess.Popen([*asked, "--share", str(k)], stdout=subprocess.DEVNULL) for k in range(AT_ONCE)]
    if sum(abs(one.wait()) for one in working):
        fail("a Blender stopped before its frames were drawn")
    done = []
    for n, (line, order) in enumerate(parts.items()):
        paper = dress.sheet(out / f"paper-{n}.png", FILM_PX, lettered(table, line))
        moving = [(("-framerate", FPS, "-start_number", 0, "-i", in_order(out / f"part-{n}", out / "frames", name, seen_by, order[name].tolist()) / "%04d.png"), left, top) for name, seen_by, left, top in places()]
        done.append(out / f"part-{n}.mp4")
        dress.laid_out(paper, moving, done[-1], "-frames:v", len(order[IN_USE]), "-r", FPS, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21")
    listed = out / "parts.txt"
    listed.write_text("".join(f"file '{path.name}'\n" for path in done), encoding="utf-8")
    dress.ffmpeg("-f", "concat", "-i", listed, "-c", "copy", "-movflags", "+faststart", out / "fall_skin.mp4")
    return out / "fall_skin.mp4"


def strip(runs: Sequence[Sequence[int]], count: int, frame: int, left: int, top: int, wide: int) -> list[tuple[int, int, int, int, str]]:
    """A strip of the stride's frames as boxes: the track, each run of frames in which two skins meet, and a mark at the frame shown."""

    def at(k: float) -> int:
        return left + round(wide * k / count)

    met = [(at(first - 1), top, at(last) - at(first - 1), STRIP, MET) for first, last in runs]
    return [(left, top, wide, STRIP, TRACK), *met, (at(frame + 0.5) - 1, top - 4, 3, STRIP + 8, MARK)]


def legs_sheet(table: Mapping[str, Any], out: Path, frame: int) -> Path:
    """The two legs' skins from in front on each walk, and under each in which frames they meet."""
    across, down = LEG_PX
    size = (3 * across + 100, 170 + down + 240)
    said = [("The two legs' skins from in front, one foot passing the other", 30, 60, 36, INK, "LEFT"), ("Hips as wide as the scan has them. The animal's right leg is green.", 30, 100, 23, SOFT, "LEFT")]
    cells, boxes = [], []
    for k, name in enumerate(WALKS):
        left, row = 30 + k * (across + 20), table["as_scanned"][name]["through"]
        said.append((SAYS[name], left, 158, 23, INK, "LEFT"))
        for j, part in enumerate(("thighs", "shanks", "feet")):
            top = 170 + down + 32 + 52 * j
            said.append((f"{part} meet in {row[part]} of {row['frames']} frames", left, top, 20, SOFT, "LEFT"))
            boxes += strip(table["when"][name][part], row["frames"], frame, left, top + 9, across)
        cells.append((("-i", page.drawn(out / f"legs-{name}.png", f"legs-{name}", "Legs", LEG_PX)), left, 170))
    said += [(credit, 30, size[1] - 32 + 20 * k, 13.5, SOFT, "LEFT") for k, credit in enumerate((CREDITS[0], f"Strips: one stride from left to right, red where the skins meet, and a mark at the frame shown, {frame + 1} · a rule's walk · not reviewed by a specialist"))]
    dress.laid_out(dress.sheet(out / "paper-legs.png", size, said), cells, out / "legs-bare.png", "-frames:v", "1")
    dress.ffmpeg("-i", out / "legs-bare.png", "-vf", ",".join(f"drawbox=x={x}:y={y}:w={wide}:h={tall}:color={colour}:t=fill" for x, y, wide, tall, colour in boxes), "-frames:v", "1", out / "legs.png")
    return out / "legs.png"


def self_test() -> None:
    """Hang a made-up tube on three walks, save them, and see the opened scene held up and six spoiled ones noticed, each for what is wrong with it; and see each frame of the film be the one it should."""
    points, faces, laid, made, worn, world = dress.made_up()
    worn = replace(worn, carriers=["knee.L", "shin.R"])
    films = {name: np.array(world) for name in WALKS}
    for k, name in enumerate(WALKS):
        # The made-up animal's upper end is its left knee and its lower end its right.
        films[name][:, 1, 2, 3] += 0.05 * k
    soft, bare, which = points[:, 1:2] / 2 * shaped.SLOPES, 1 - points[:, 1] / 2, np.zeros(len(faces), dtype=np.int64)
    mesh = dress.covered(mesh_of(f"skin.{SKIN}", points, faces), laid, which, [dress.leather(made, "leather")], rest=view.blender(points), soft=soft, bare=bare)
    knees = page.kneed(worn)

    def skins(at: np.ndarray) -> np.ndarray:
        return np.einsum("nk,kij,nj->ni", worn.shares, at, np.column_stack([points, np.ones(len(points))]))[:, :3]

    told = {name: np.array([skins(at)[knees["R"], 2].max() - skins(at)[knees["L"], 2].min() for at in film]) for name, film in films.items()}
    eye = points[:8] * 0.1
    eye_mesh = mesh_of("Eye", eye, faces[:8])
    staged: list[Staged] = [
        worn_view.stage(name, worn, film, film, ["pelvis", "femur"], lambda _: shift(0.0, 0.0, 0.1), {SKIN: (mesh, np.arange(len(points)))}, {SKIN: INK}, {"Eye": (eye_mesh, eye, "pelvis")}, {"Eye": INK}, view.group(name), [0, 1, 2, 3], True)
        for name, film in films.items()
    ]

    def wrong() -> str | None:
        found = worn_view.failing(worn_view.held_up(staged, [0, 1, 3]))
        return page.dressed_alike({SKIN: (faces, laid, which)}, WALKS) or page.misplaced(knees, told, [0, 1, 3]) or found

    def follow(name: str) -> Any:
        return bpy.data.objects[f"{name}.skin.{SKIN}"].modifiers[0]

    def spoil_swap() -> None:
        first, second = follow(SAME_STEP), follow(LONGER)
        first.object, second.object = second.object, first.object

    def spoil_last() -> None:
        follow(LONGER).object = follow(SAME_STEP).object

    def spoil_point() -> None:
        # Off the outline of both knees, so the width does not tell of it.
        bpy.data.objects[f"{LONGER}.skin.{SKIN}"].data.vertices[2].co.x += 0.01

    def spoil_eye() -> None:
        bpy.data.objects[f"{LONGER}.Eye"].parent = bpy.data.objects[f"{LONGER}.femur"]

    def spoil_hide() -> None:
        bpy.data.objects[f"{IN_USE}.skin.{SKIN}"].data.materials[0] = bpy.data.materials["made"]

    def spoil_own() -> None:
        thing = bpy.data.objects[f"{LONGER}.skin.{SKIN}"]
        thing.data = thing.data.copy()

    spoiled = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        made.use_fake_user = True
        worn_view.saved_and_opened(path)
        why = wrong()
        if why:
            fail(f"a sound scene was refused: {why}")
        for who in WALKS:
            page.alone(who)
            seen = sorted(thing.name for thing in bpy.data.objects if thing.type == "MESH" and not thing.hide_render)
            if seen != [f"{who}.Eye", f"{who}.skin.{SKIN}"]:
                fail(f"with {who} alone, what is drawn is {seen}")
        spoils = {spoil_swap: f"the animal {SAME_STEP} is", spoil_last: f"the animal {LONGER} is", spoil_point: "a corner of the skin", spoil_eye: "a corner of the bones", spoil_hide: "of the hide", spoil_own: "do not wear one skin"}
        for spoil, says in spoils.items():
            bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
            spoil()
            why = wrong()
            if why is None or says not in why:
                fail(f"of {spoil.__name__} was said: {why}")
            spoiled[spoil.__name__] = why
        ordered(Path(folder))
    print(json.dumps({"self_test": "ok", "spoiled": spoiled}))


def ordered(folder: Path) -> None:
    """The film's order on made-up walks whose every number can be written out: one frame a tick for the walk in use, and two for the new ones, which stand still for a while first."""
    slow = {"times": np.arange(49) / FPS, "stride": np.array([12, 36]), "still": np.array(0)}
    quick = {"times": np.arange(121) / (2 * FPS), "stride": np.array([48, 72]), "still": np.array(40)}
    films = {IN_USE: slow, SAME_STEP: quick, LONGER: {**quick, "still": np.array(38)}}
    step, pace = in_step(films), own_pace(films)
    late = {name: round(int(films[name]["still"]) - 2 * FPS * REST) for name in (SAME_STEP, LONGER)}
    # Each new walk moves for so many of its frames, is shown standing for REST at both ends, and the film lasts as long as the longer.
    long = max(round(((120 - 2 * int(films[name]["still"])) / (2 * FPS) + 2 * REST) * FPS) for name in (SAME_STEP, LONGER)) + 1
    wanted = {
        "in step": (step, {IN_USE: np.arange(49), SAME_STEP: np.arange(49) + 36, LONGER: np.arange(49) + 36}),
        "at their own paces": (pace, {IN_USE: np.minimum(np.arange(long), 48), **{name: np.minimum(late[name] + 2 * np.arange(long), 120) for name in (SAME_STEP, LONGER)}}),
    }
    for says, (found, right) in wanted.items():
        for name in WALKS:
            if found[name].tolist() != right[name].tolist():
                fail(f"{says}, the walk {name} is shown at {found[name].tolist()} and not {right[name].tolist()}")
    # A new walk that ends before the walk in use does stands at its last frame.
    brief = {"times": np.arange(4) / FPS, "stride": np.array([2, 4])}
    if in_step({IN_USE: {"times": np.arange(5) / FPS, "stride": np.array([1, 3])}, SAME_STEP: brief})[SAME_STEP].tolist() != [1, 2, 3, 3, 3]:
        fail("in step, a walk that has ended does not stand at its last frame")
    asked = asked_for([step, pace])
    if len(asked) != len(set(asked)) or set(asked) != {(name, int(k)) for order in (step, pace) for name in WALKS for k in order[name]}:
        fail("the frames asked for are not each frame that is shown, once")
    for name, k in asked[:3]:
        there = shot(folder / "frames", name, k, "Front")
        there.parent.mkdir(parents=True, exist_ok=True)
        there.write_text(f"{name} {k}", encoding="utf-8")
    listed = in_order(folder / "part", folder / "frames", asked[0][0], "Front", [asked[2][1], asked[0][1], asked[2][1]])
    if [(listed / f"{k:04d}.png").read_text(encoding="utf-8") for k in range(3)] != [f"{asked[k][0]} {asked[k][1]}" for k in (2, 0, 2)]:
        fail("the drawn frames are not in the order the film shows them")
    # Ten frames on a strip a hundred wide from 50: the third to the fifth and the last, and a mark in the middle of the fourth.
    if strip([[3, 5], [10, 10]], 10, 3, 50, 7, 100)[1:] != [(70, 7, 30, STRIP, MET), (140, 7, 10, STRIP, MET), (84, 3, 3, STRIP + 8, MARK)]:
        fail("a strip does not have the runs it was given where they belong")
    world = np.zeros((4, 2, 4, 4))
    world[:, 0, 0, 3], world[:, 1, 0, 3] = [0.0, 1.0, 2.0, 3.0], [0.1, 1.5, 2.2, 5.0]
    if passing(world, np.array([[True, True], [True, False], [True, False], [False, True]]), ["meta", "meta_L"]) != 2:
        fail("the frame shown is not the one at which a lifted foot passes the other")


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    if args.share is not None:
        share_of(args.blend, args.out, args.share)
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    carried, done, poses = walks.held(args.carried), walks.held(args.round), walks.held(args.poses)
    if str(carried["marked"]) != table["source"]["poses_sha256"] or str(poses["marked"]) != str(carried["marked"]) or str(carried["study_sha256"]) != table["source"]["adult"]["sha256"]:
        fail("the arrays are not the ones the table was made from")
    got = dress.taken(dress.TABLE, dress.WORN, dress.ADULT, dress.POSES, args.study)
    if str(got.held["marked"]) != str(done["marked"]) or str(done["study_sha256"]) != str(carried["study_sha256"]):
        fail("the skin is not the one the rounding study rounded")
    worn, net = page.rounded_again(got, done)
    films = {name: {what: poses[f"{name}.{what}"] for what in ("world", "down", "times", "stride", "still")} for name in WALKS}
    order, out = [str(name) for name in poses["segments"]], float(carried["out"])
    if order != got.order:
        fail("the walks have other bones than the skin was hung on")

    scene = bpy.context.scene
    scene.name = "Walks"
    scene.frame_start, scene.frame_end, scene.render.fps = 1, max(len(film["world"]) for film in films.values()), FPS
    dress.outside(scene)
    dress.cleared(got.coats)
    mesh, rest, beside = page.in_hide(got, net)
    whole = np.arange(len(worn.points))

    def ground(_: int) -> np.ndarray:
        return shift(0.0, 0.0, -UNDER)

    staged = [
        worn_view.stage(name, worn, carried[f"{name}.film.carried"], worn_view.set_out(np.asarray(film["world"], dtype=np.float64), order, out), order, ground, {SKIN: (mesh, whole)}, {SKIN: INK}, beside, dict.fromkeys(beside, INK), view.group(name), range(len(film["world"])), True)
        for name, film in films.items()
    ]
    # One moment of the stride for all three: where the lifted foot passes the other on the walk in use.
    first = {name: int(film["stride"][0]) for name, film in films.items()}
    kept = slice(*(int(k) for k in films[IN_USE]["stride"]))
    at = passing(films[IN_USE]["world"][kept], films[IN_USE]["down"][kept], order)
    legs = {}
    for side, colour in PAIR.items():
        part, used = worn_view.dressed(f"leg.{side}", worn, carried[f"faces.leg.{side}"])
        part.materials.append(dress.flat(f"leg.{side}", colour, 0.6))
        part.polygons.foreach_set("use_smooth", np.ones(len(part.polygons), dtype=bool))
        legs[side] = (part, used)
    hips = order.index("femur")
    # All three pairs of legs stand where the first does, so that one camera sees each alike.
    back = {name: float(films[name]["world"][first[name] + at, hips, 0, 3] - films[IN_USE]["world"][first[IN_USE] + at, hips, 0, 3]) for name in WALKS}
    stills = [
        worn_view.stage(f"legs-{name}", worn, carried[f"{name}.as_scanned.carried"], np.asarray(film["world"], dtype=np.float64)[first[name] :], order, lambda _, by=back[name]: shift(-by, 0.0, -UNDER), legs, dict.fromkeys(PAIR, INK), {}, {}, view.group(f"legs-{name}"), [at], False)
        for name, film in films.items()
    ]
    for one in stills:
        # A leg's skin alone has no bone to hold against the arrays; the pelvis's handle is all it hangs on that is not a leg.
        one.bones.clear()
    for name, film in films.items():
        for seen_by in SEEN:
            target, place, lens = page.VIEWS[seen_by]
            thing = dress.camera(camera_of(name, seen_by), target, place, lens)
            for frame in range(len(film["world"])):
                thing.location.x = place[0] + float(film["world"][frame, hips, 0, 3])
                thing.keyframe_insert(data_path="location", frame=frame + 1)
    target, place, _ = page.VIEWS["Legs"]
    there = float(films[IN_USE]["world"][first[IN_USE] + at, hips, 0, 3])
    dress.camera("Legs", (there + target[0], *target[1:]), (there + place[0], *place[1:]), LEG_LENS)

    dress.unburdened()
    worn_view.saved_and_opened(args.blend)
    scene = bpy.context.scene
    wrong = [page.dressed_alike({SKIN: rest}, WALKS)]
    found: dict[str, dict[str, Any]] = {}
    for name, one in zip(WALKS, staged, strict=True):
        checked = sorted({0, first[name] + at, len(films[name]["world"]) // 2, len(films[name]["world"]) - 1})
        found[name] = worn_view.held_up([one], checked)
        wrong += [worn_view.failing(found[name]), page.misplaced(page.kneed(worn), {name: carried[f"{name}.film.knees"]}, checked)]
    found["legs"] = worn_view.held_up(stills, [at])
    if any(wrong) or found["legs"]["skin_m"] > worn_view.SAVED:
        fail(f"opened again, {next((why for why in wrong if why), 'a corner of the legs alone is not where it was worked out to be')}")

    args.out.mkdir(parents=True, exist_ok=True)
    # From the side the middle of the time both feet are down, where a step shows its length; from in front one foot passing the other.
    paper = dress.sheet(args.out / "paper-walk.png", FILM_PX, lettered(table, "Left, with both feet down. Right, one foot passing the other."))
    shown = []
    for name, seen_by, left, top in places():
        scene.frame_set(first[name] + (0 if seen_by == "Quarter" else at) + 1)
        shown.append((("-i", page.drawn(args.out / f"{name}-{seen_by.lower()}.png", name, camera_of(name, seen_by), SEEN[seen_by][0])), left, top))
    dress.laid_out(paper, shown, args.out / "walk.png", "-frames:v", "1")
    scene.frame_set(at + 1)
    legs_sheet(table, args.out, at)
    if args.publish:
        for picture in ("walk", "legs"):
            dress.as_webp(args.out / f"{picture}.png", args.publish / f"{picture}.webp")
    if args.film:
        filmed(table, films, args.blend, args.out)
    print(json.dumps({"reopened": {name: [float(f"{one['skin_m']:.2g}"), float(f"{one['bones_m']:.2g}")] for name, one in found.items()}, "frame_shown": at + 1}))


if __name__ == "__main__":
    main()
