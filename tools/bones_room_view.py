"""Draw the adult before and after room was made for its knees: two pictures and, with --film, a film.

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_room_view.py -- --publish docs/bones/v27 --film

The skin as it was and the mended one of `tools/bones_room.py` are hung on the
same matrices, in the same hide, one stride of the walk in use long. The animals
stand in one place and only one is ever drawn. The mended skin keeps the hide's
place on every point, so nothing but its shape differs.

The first picture is a level cut through the animal, seen from above, with the
skin as it was, with the legs made alike and with the belly drawn in as well.
The second is both animals from in front. The film has both, before and after
beside each other, through one stride shown twice.

The saved file is opened again, and every corner of both skins held against the
arrays, before anything is drawn. `--self-test` hangs a made-up animal in two
shapes and spoils it, with no study.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_fall_skin_view as drew
import bones_go_over_view as cuts
import bones_hide_view as dress
import bones_new_walk_view as page
import bones_round_view as shaped
import bones_skin_view as worn_view
import bones_view as view
import bpy
import numpy as np
from bones import walks
from bones_hip_walk_view import mesh_of, shift
from bones_new_walk_view import SKIN
from bones_skin_view import UNDER, Staged, Worn
from bones_view import FPS, INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v27" / "room.json"
MENDED = ROOT / "build" / "bones" / "v27" / "mended.npz"
BLEND = ROOT / "build" / "bones" / "v27" / "room.blend"
OUT = ROOT / "build" / "bones" / "v27" / "views"
WAS, NOW = LOOKS = ("was", "now")
SAYS = {WAS: "As it was", "legs": "The two legs made alike", NOW: "The belly drawn in as well"}
WALK = walks.KEEPS_GOING.name
# From in front and low, so that the belly hangs between the knees: what is looked at and from where, ahead of the hips, to the left and up, in metres.
SEEN = ((0.3, 0.0, 1.7), (24.0, 0.0, 1.2), 230.0)
FRONT, FRONT_PX = "Low", (525, 580)
# How many pixels of the film each point of its cuts is across.
TIMES = 2
FILM_PX = (1080, 1540)
# How often the stride is shown, and how many Blenders draw its frames at once.
ROUNDS, AT_ONCE = 2, 4
CREDITS = (drew.CREDITS[0], "The skin is an artist's and the hide's colours a guess · each leg set 12 cm out to the artist's hips · a rule's walk, not a recorded one · not reviewed by a specialist")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--mended", type=Path, default=MENDED, help="the mended skin and the cuts, from tools/bones_room.py")
    parser.add_argument("--carried", type=Path, default=drew.CARRIED, help="the skin's matrices on the walk, from tools/bones_fall_skin.py")
    parser.add_argument("--poses", type=Path, default=drew.POSES, help="the walk, from tools/bones_fall.py")
    parser.add_argument("--round", type=Path, default=shaped.ROUND, help="the rounded skin, from tools/bones_round.py")
    parser.add_argument("--study", type=Path, default=dress.read.STUDY, help="the study the pictures, the eyes and the tongue are taken from")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the scene is saved before it is drawn")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--share", type=int, help="used by --film: draw one share of the film's frames from the saved scene")
    parser.add_argument("--self-test", action="store_true", help="hang a made-up animal in two shapes and spoil it, with no study")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def fail(message: str) -> None:
    raise SystemExit(f"bones room view: {message}")


def reshaped(mesh: Any, points: np.ndarray) -> Any:
    """The same mesh, in the same hide, with its points elsewhere."""
    other = mesh.copy()
    other.vertices.foreach_set("co", view.blender(points).astype(np.float32).ravel())
    other.update()
    return other


def both(worn: Worn, mesh: Any, mended: np.ndarray, carried: np.ndarray, world: np.ndarray, order: Sequence[str], where: Callable[[int], np.ndarray], beside: Mapping[str, tuple[Any, np.ndarray, str]]) -> list[Staged]:
    """The animal in its skin as it was and in the mended one, on the same walk."""
    dressed = {WAS: (worn, mesh), NOW: (replace(worn, points=mended), reshaped(mesh, mended))}
    whole = np.arange(len(worn.points))
    return [
        worn_view.stage(name, some, carried, world, order, where, {SKIN: (shape, whole)}, {SKIN: INK}, beside, dict.fromkeys(beside, INK), view.group(name), range(len(world)), True) for name, (some, shape) in dressed.items()
    ]


def wrong(staged: Sequence[Staged], wanted: tuple[np.ndarray, np.ndarray, np.ndarray], frames: Sequence[int]) -> str | None:
    """What the opened scene has wrong, by the first animal it is wrong of."""
    for name, one in zip(LOOKS, staged, strict=True):
        why = shaped.misfit({SKIN: wanted}, name) or worn_view.failing(worn_view.held_up([one], frames))
        if why:
            return f"{name}: {why}"
    return None


def order_of(count: int) -> list[int]:
    """The frames of the film: the stride as often as it is shown, whose last frame is its first with the other round's beginning."""
    return [*list(range(count - 1)) * ROUNDS, count - 1]


def shot(folder: Path, name: str, frame: int) -> Path:
    return folder / name / f"{frame:04d}.png"


def share_of(blend: Path, out: Path, share: int) -> None:
    """Draw one share of the stride's frames of both animals."""
    bpy.ops.wm.open_mainfile(filepath=str(blend), use_scripts=False)
    scene = bpy.context.scene
    asked = [(name, frame) for name in LOOKS for frame in range(scene.frame_end)]
    for name, frame in np.array_split(np.array(asked, dtype=object), AT_ONCE)[share]:
        scene.frame_set(frame + 1)
        page.drawn(shot(out / "frames", name, frame), name, FRONT, FRONT_PX)


def coloured(kinds: np.ndarray) -> np.ndarray:
    """A cut in colours, with the animal's head up the page."""
    out: np.ndarray = cuts.PAINTS[kinds][::-1]
    return out


def as_film(film: np.ndarray, order: Sequence[int], out: Path) -> tuple[Path, tuple[int, int]]:
    """The cuts of a stride one after the other as bare pixels, each point some pixels across, and how wide and high they are."""
    with out.open("wb") as opened:
        for frame in order:
            opened.write(coloured(film[frame]).repeat(TIMES, axis=0).repeat(TIMES, axis=1).tobytes())
    return out, (film.shape[2] * TIMES, film.shape[1] * TIMES)


def keyed(left: int, top: int) -> tuple[list[tuple[str, float, float, float, Any, str]], str]:
    """The words of the key to the cuts' colours, and the boxes beside them as ffmpeg draws them."""
    said: list[tuple[str, float, float, float, Any, str]] = []
    boxes = []
    for word, colour in (("the body", cuts.BODY), ("a leg", cuts.LEG), ("both in one place", cuts.BOTH)):
        boxes.append(f"drawbox=x={left}:y={top}:w=18:h=18:color=0x{''.join(f'{int(c):02X}' for c in colour)}:t=fill")
        said.append((word, left + 26, top + 15, 18, SOFT, "LEFT"))
        left += 60 + 10 * len(word)
    return said, ",".join(boxes)


def credited(size: Sequence[int]) -> list[tuple[str, float, float, float, Any, str]]:
    return [(credit, 30, size[1] - 34 + 20 * k, 13.5, SOFT, "LEFT") for k, credit in enumerate(CREDITS)]


def told(row: Mapping[str, Any]) -> list[str]:
    """What a skin has in the belly over the stride, in two lines."""
    if not row["sunk"]:
        return ["a knee in the belly in no frame", f"of the stride's {row['frames']}"]
    return [f"a knee in the belly in {row['sunk']} of {row['frames']} frames", f"at most {100 * row['deep_m'][1]:.1f} cm deep"]


def belly(table: Mapping[str, Any], mended: Mapping[str, Any], out: Path) -> Path:
    """The three cuts beside each other, and under each what is in the belly over the whole stride."""
    across, down = cuts.CUT_PX
    size = (3 * across + 100, 170 + down + 200)
    said = [("Room for the knees beside the belly", 30, 60, 36, INK, "LEFT"), ("A level cut through the animal, seen from above with its head up the page, where the right knee was deepest.", 30, 100, 20, SOFT, "LEFT")]
    rows = {WAS: table["sunk"]["was"]["set_out"][NOW], "legs": table["sunk"]["legs"][NOW], NOW: table["sunk"]["now"]["set_out"][NOW]}
    cells = []
    for k, (name, row) in enumerate(rows.items()):
        left = 30 + k * (across + 20)
        said.append((SAYS[name], left, 158, 23, INK, "LEFT"))
        cells.append((("-i", cuts.as_picture(coloured(mended[f"{name}.slice"]), out / f"cut-{name}.png", cuts.CUT_PX)), left, 170))
        said += [(line, left, 170 + down + 32 + 28 * j, 20, SOFT, "LEFT") for j, line in enumerate(told(row))]
    key, boxes = keyed(30, 170 + down + 98)
    dress.laid_out(dress.sheet(out / "paper-belly.png", size, [*said, *key, *credited(size)]), cells, out / "belly-bare.png", "-frames:v", "1")
    dress.ffmpeg("-i", out / "belly-bare.png", "-vf", boxes, "-frames:v", "1", out / "belly.png")
    return out / "belly.png"


def front(out: Path, frame: int) -> Path:
    """Both animals from in front."""
    wide, tall = FRONT_PX
    size = (1080, 160 + tall + 70)
    bpy.context.scene.frame_set(frame)
    said = [("The same moment, before and after", 10, 56, 36, INK, "LEFT"), ("From in front and low, as the right foot comes past the left.", 10, 96, 22, SOFT, "LEFT")]
    cells = []
    for k, name in enumerate(LOOKS):
        said.append(({WAS: "Before", NOW: "After"}[name], 10 + k * (wide + 10), 146, 24, INK, "LEFT"))
        cells.append((("-i", page.drawn(out / f"front-{name}.png", name, FRONT, FRONT_PX)), 10 + k * (wide + 10), 160))
    dress.laid_out(dress.sheet(out / "paper-front.png", size, [*said, *credited(size)]), cells, out / "front.png", "-frames:v", "1")
    return out / "front.png"


def filmed(table: Mapping[str, Any], mended: Mapping[str, Any], slower: float, blend: Path, out: Path) -> Path:
    """Draw the stride's frames, several Blenders at once, and lay them over the cuts of the same frames."""
    asked = [bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--blend", str(blend), "--out", str(out)]
    working = [subprocess.Popen([*asked, "--share", str(k)], stdout=subprocess.DEVNULL) for k in range(AT_ONCE)]
    if sum(abs(one.wait()) for one in working):
        fail("a Blender stopped before its frames were drawn")
    wide, tall = FRONT_PX
    order = order_of(len(mended[f"{WAS}.film"]))
    low = 170 + tall + 50
    said = [("Room for the knees beside the belly", 10, 56, 38, INK, "LEFT"), (f"The same walk twice, {slower:.1f} times slower than it goes. Below, a level cut seen from above.", 10, 98, 22, SOFT, "LEFT")]
    moving: list[tuple[Sequence[Any], int, int]] = []
    for k, name in enumerate(LOOKS):
        left = 10 + k * (wide + 10)
        moving.append((("-framerate", FPS, "-start_number", 0, "-i", linked(out, name, order) / "%04d.png"), left, 170))
        bare, (across, down) = as_film(mended[f"{name}.film"], order, out / f"cut-{name}.rgb")
        moving.append((("-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{across}x{down}", "-framerate", FPS, "-i", bare), left + (wide - across) // 2, low))
        said.append(({WAS: "Before", NOW: "After"}[name] + ": " + " ".join(told(table["sunk"][name]["set_out"][NOW])[:1]), left, 152, 20, INK, "LEFT"))
    key, boxes = keyed(10, low - 34)
    paper = dress.sheet(out / "paper-film.png", FILM_PX, [*said, *key, *credited(FILM_PX)])
    dress.ffmpeg("-i", paper, "-vf", boxes, "-frames:v", "1", out / "paper-film-keyed.png")
    dress.laid_out(out / "paper-film-keyed.png", moving, out / "room.mp4", "-frames:v", len(order), "-r", FPS, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart")
    return out / "room.mp4"


def linked(out: Path, name: str, order: Sequence[int]) -> Path:
    """The drawn frames of one animal under the numbers the film shows them at."""
    folder = out / "film" / name
    folder.mkdir(parents=True, exist_ok=True)
    for k, frame in enumerate(order):
        there = folder / f"{k:04d}.png"
        there.unlink(missing_ok=True)
        there.symlink_to(shot(out / "frames", name, frame).resolve())
    return folder


def self_test() -> None:
    """Hang a made-up tube in two shapes, save it, and see the opened scene held up and six spoiled ones noticed, each for what is wrong with it; and see the film's order and a cut's pixels be what they should."""
    points, faces, laid, made, worn, world = dress.made_up()
    # The tube is drawn in about its middle.
    mended = points * np.column_stack([np.ones(len(points)), np.ones(len(points)), 1 - 0.4 * np.sin(np.pi * points[:, 1] / 2)])
    soft, bare, which = points[:, 1:2] / 2 * shaped.SLOPES, 1 - points[:, 1] / 2, np.zeros(len(faces), dtype=np.int64)
    mesh = dress.covered(mesh_of(f"skin.{SKIN}", points, faces), laid, which, [dress.leather(made, "leather")], rest=view.blender(points), soft=soft, bare=bare)
    eye = points[:8] * 0.1
    staged = both(worn, mesh, mended, world, world, ["pelvis", "femur"], lambda _: shift(0.0, 0.0, 0.1), {"Eye": (mesh_of("Eye", eye, faces[:8]), eye, "pelvis")})
    wanted, frames = (faces, laid, which), [0, 1, 3]

    def thing(name: str) -> Any:
        return bpy.data.objects[f"{name}.skin.{SKIN}"]

    def spoil_same() -> None:
        thing(NOW).data = thing(WAS).data

    def spoil_swap() -> None:
        thing(WAS).data, thing(NOW).data = thing(NOW).data, thing(WAS).data

    def spoil_point() -> None:
        thing(NOW).data.vertices[2].co.x += 0.01

    def spoil_walk() -> None:
        thing(NOW).modifiers.clear()

    def spoil_hide() -> None:
        thing(NOW).data.materials[0] = bpy.data.materials["made"]

    def spoil_laid() -> None:
        thing(NOW).data.uv_layers[0].data[3].uv[0] += 0.1

    spoiled = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        made.use_fake_user = True
        worn_view.saved_and_opened(path)
        why = wrong(staged, wanted, frames)
        if why:
            fail(f"a sound scene was refused: {why}")
        spoils = {
            spoil_same: f"{NOW}: a corner of the skin",
            spoil_swap: f"{WAS}: a corner of the skin",
            spoil_point: f"{NOW}: a corner of the skin",
            spoil_walk: f"{NOW}: a corner of the skin",
            spoil_hide: f"{NOW}: of the hide",
            spoil_laid: f"{NOW}: the pictures lie elsewhere",
        }
        for spoil, says in spoils.items():
            bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
            spoil()
            why = wrong(staged, wanted, frames)
            if why is None or says not in why:
                fail(f"of {spoil.__name__} was said: {why}")
            spoiled[spoil.__name__] = why
        # Two frames of a cut two points long and three across: nothing, a leg and the body, and all three behind them.
        film = np.array([[[0, 1, 2], [3, 3, 3]], [[2, 2, 2], [1, 1, 1]]], dtype=np.uint8)
        bare, size = as_film(film, [1, 0], Path(folder) / "cut.rgb")
        seen = np.frombuffer(bare.read_bytes(), dtype=np.uint8).reshape(2, 2 * TIMES, 3 * TIMES, 3)
        if size != (3 * TIMES, 2 * TIMES) or seen[1, -1, ::TIMES].tolist() != [cuts.PAPER.tolist(), cuts.LEG.tolist(), cuts.BODY.tolist()] or (seen[1, 0] != cuts.BOTH).any() or (seen[0, 0] != cuts.LEG).any():
            fail("a cut's pixels are not what was cut")
        (Path(folder) / "frames" / NOW).mkdir(parents=True)
        for frame in range(3):
            shot(Path(folder) / "frames", NOW, frame).write_text(str(frame), encoding="utf-8")
        listed = linked(Path(folder), NOW, order_of(3))
        if [there.read_text(encoding="utf-8") for there in sorted(listed.iterdir())] != ["0", "1", "0", "1", "2"]:
            fail("the film does not show the stride as often as it should, or not in order")
    print(json.dumps({"self_test": "ok", "spoiled": spoiled}))


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    if args.share is not None:
        share_of(args.blend, args.out, args.share)
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    mended, carried, done, poses = (walks.held(path) for path in (args.mended, args.carried, args.round, args.poses))
    if any(str(held["marked"]) != table["source"]["poses_sha256"] for held in (mended, carried, poses)) or any(str(held["study_sha256"]) != table["source"]["adult"]["sha256"] for held in (mended, carried, done)):
        fail("the arrays are not the ones the table was made from")
    got = dress.taken(dress.TABLE, dress.WORN, dress.ADULT, dress.POSES, args.study)
    if str(got.held["marked"]) != str(done["marked"]) or got.order != [str(name) for name in poses["segments"]]:
        fail("the skin was hung on other bones than the walk's")
    worn, net = page.rounded_again(got, done)
    if mended["points"].shape != worn.points.shape:
        fail("the mended skin has other points than the skin it was made from")
    stride = slice(*(int(k) for k in poses[f"{WALK}.stride"]))
    world, times = np.asarray(poses[f"{WALK}.world"], dtype=np.float64)[stride], walks.times(poses, WALK)[stride]

    scene = bpy.context.scene
    scene.name = "Room"
    scene.frame_start, scene.frame_end, scene.render.fps = 1, len(world), FPS
    dress.outside(scene)
    dress.cleared(got.coats)
    mesh, rest, beside = page.in_hide(got, net)
    staged = both(worn, mesh, mended["points"], carried[f"{WALK}.set_out.carried"], worn_view.set_out(world, got.order, float(carried["out"])), got.order, lambda _: shift(0.0, 0.0, -UNDER), beside)
    hips = world[:, got.order.index("femur"), 0, 3]
    target, place, lens = SEEN
    seen_from = dress.camera(FRONT, (hips[0] + target[0], *target[1:]), (hips[0] + place[0], *place[1:]), lens)
    for frame, ahead in enumerate(hips):
        seen_from.location.x = float(ahead) + place[0]
        seen_from.keyframe_insert(data_path="location", frame=frame + 1)

    dress.unburdened()
    worn_view.saved_and_opened(args.blend)
    shown = int(table["sunk"]["was"]["set_out"][NOW]["deepest_frame"])
    checked = sorted({0, shown - 1, len(world) // 2, len(world) - 1})
    why = wrong(staged, rest, checked)
    if why:
        fail(f"opened again, {why}")
    args.out.mkdir(parents=True, exist_ok=True)
    pictures = [belly(table, mended, args.out), front(args.out, shown)]
    if args.publish:
        for picture in pictures:
            dress.as_webp(picture, args.publish / f"{picture.stem}.webp")
    if args.film:
        filmed(table, mended, 1 / FPS / float(times[1] - times[0]), args.blend, args.out)
    print(json.dumps({"drawn": [picture.name for picture in pictures], "frame_shown": shown, "checked": [frame + 1 for frame in checked]}))


if __name__ == "__main__":
    main()
