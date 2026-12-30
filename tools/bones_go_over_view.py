"""Draw what the legs' skin does to the belly on the walk the Tyrannosaurus had and on the one it goes over to, one stride of the new walk and, with --film, a film of both.

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_go_over_view.py -- --publish docs/bones/v26 --film

The first picture is of three level slices through the animal that
`tools/bones_go_over.py` cut, seen from above with the head up the page. The
second and the film put frames together that `tools/bones_fall_skin_view.py`
drew for its film, so that tool has to be run with --film before. `--self-test`
paints a made-up slice and puts made-up frames in order, with no study.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_fall_skin_view as drew
import bones_hide_view as dress
import bpy
import numpy as np
from bones import walks
from bones_view import FPS, INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v26" / "go_over.json"
SHOWN = ROOT / "build" / "bones" / "v26" / "shown.npz"
OUT = ROOT / "build" / "bones" / "v26" / "views"
WAS, NOW = WALKS = ("was", "now")
NAMES = {WAS: "stands", NOW: "strides"}
SAYS = {WAS: "As it walked until now", NOW: "As it walks from here on"}
CUTS = {WAS: "The walk until now", NOW: "The walk from here on", "artist": "The artist's own pose"}
# What a point of a slice is painted: outside the animal, in a leg, in the body, and in both.
PAPER, LEG, BODY, BOTH = PAINTS = np.array([[247, 247, 247], [201, 184, 140], [111, 138, 134], [180, 69, 47]], dtype=np.uint8)
CUT_PX = (340, 484)
# How many moments of the stride the second picture shows, and how large.
MOMENTS, MOMENT_PX = 4, (525, 352)
FIRST, PITCH = drew.FIRST, drew.PITCH
FILM_PX = (1080, 1300)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--shown", type=Path, default=SHOWN, help="the slices, from tools/bones_go_over.py")
    parser.add_argument("--poses", type=Path, default=drew.POSES, help="the walks, from tools/bones_fall.py")
    parser.add_argument("--frames", type=Path, default=drew.OUT / "frames", help="the frames tools/bones_fall_skin_view.py drew")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also put the film together")
    parser.add_argument("--self-test", action="store_true", help="paint a made-up slice and put made-up frames in order, with no study")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def fail(message: str) -> None:
    raise SystemExit(f"bones go over view: {message}")


def painted(whole: np.ndarray, body: np.ndarray) -> np.ndarray:
    """A slice in colours, with the animal's head up the page: the grid's rows go ahead and its columns to the right."""
    kind = np.where(whole < 1, 0, np.where(~body, 1, np.where(whole > 1, 3, 2)))
    out: np.ndarray = PAINTS[kind][::-1]
    return out


def as_picture(colours: np.ndarray, out: Path, size: Sequence[int]) -> Path:
    """Colours as a PNG of the size asked. Blender counts an image's rows from the bottom."""
    tall, wide = colours.shape[:2]
    picture = bpy.data.images.new("Cut", wide, tall)
    picture.pixels.foreach_set(np.dstack([colours[::-1] / 255, np.ones((tall, wide))]).astype(np.float32).ravel())
    picture.scale(*size)
    picture.filepath_raw, picture.file_format = str(out), "PNG"
    picture.save()
    bpy.data.images.remove(picture)
    return out


def belly(table: Mapping[str, Any], shown: Mapping[str, Any], out: Path) -> Path:
    """Three slices beside each other, and under each what is in the belly over the whole stride."""
    across, down = CUT_PX
    size = (3 * across + 100, 170 + down + 200)
    said: list[tuple[str, float, float, float, Any, str]] = [
        ("The knees are in the belly, before and after", 30, 60, 36, INK, "LEFT"),
        (f"A level cut {100 * table['slice']['above_the_belly_m']:.0f} cm above the belly's lowest point, seen from above, head up the page.", 30, 100, 21, SOFT, "LEFT"),
    ]
    cells = []
    for k, (name, says) in enumerate(CUTS.items()):
        left = 30 + k * (across + 20)
        said.append((says, left, 158, 23, INK, "LEFT"))
        cells.append((("-i", as_picture(painted(shown[f"{name}.slice.whole"], shown[f"{name}.slice.body"]), out / f"cut-{name}.png", CUT_PX)), left, 170))
        row = table["sunk"]["set_out"][name] if name in WALKS else table["sunk"]["artist"]["walk"]
        lines = [f"in the belly in {row['sunk']} of {row['frames']} frames", f"at most {100 * row['deep_m'][1]:.1f} cm deep"] if row["sunk"] else ["in the belly in no frame", f"of the {row['frames']} of the artist's walk"]
        said += [(line, left, 170 + down + 32 + 28 * j, 20, SOFT, "LEFT") for j, line in enumerate(lines)]
    key = [("the body", BODY), ("a leg", LEG), ("both in one place", BOTH)]
    left, boxes = 30, []
    for word, colour in key:
        boxes.append((left, 170 + down + 98, "0x" + "".join(f"{int(c):02X}" for c in colour)))
        said.append((word, left + 26, 170 + down + 113, 18, SOFT, "LEFT"))
        left += 60 + 10 * len(word)
    said += [
        (line, 30, size[1] - 34 + 20 * k, 13.5, SOFT, "LEFT")
        for k, line in enumerate((drew.CREDITS[0], "Each walk at the frame where a leg is deepest in the belly, each leg 12 cm out to the artist's hips · a rule's walk, not a recorded one · not reviewed by a specialist"))
    ]
    dress.laid_out(dress.sheet(out / "paper-belly.png", size, said), cells, out / "belly-bare.png", "-frames:v", "1")
    dress.ffmpeg("-i", out / "belly-bare.png", "-vf", ",".join(f"drawbox=x={x}:y={y}:w=18:h=18:color={colour}:t=fill" for x, y, colour in boxes), "-frames:v", "1", out / "belly.png")
    return out / "belly.png"


def moments(stride: Sequence[int]) -> list[int]:
    """Evenly spaced frames of the whole walk through the first half of its stride, from the middle of both feet down to the same with the other foot ahead."""
    first, end = (int(k) for k in stride)
    return [first + round((end - first) / 2 * k / (MOMENTS - 1)) for k in range(MOMENTS)]


def stride(table: Mapping[str, Any], frames: Path, chosen: Sequence[int], out: Path) -> Path:
    """The new walk at a few moments of a step."""
    wide, tall = MOMENT_PX
    size = (1080, 130 + 2 * (tall + 10) + 60)
    walk = table["walks"][NOW]
    said = [("The walk from here on", 10, 56, 38, INK, "LEFT"), (f"Four moments of one step: {walk['step_m']:.2f} m, {1 / walk['steps_a_second']:.1f} seconds.", 10, 100, 22, SOFT, "LEFT")]
    said += [(credit, 10, size[1] - 30 + 20 * k, 13, SOFT, "LEFT") for k, credit in enumerate(drew.CREDITS)]
    cells = []
    for k, frame in enumerate(chosen):
        source = drew.shot(frames, NAMES[NOW], frame, "Quarter")
        dress.ffmpeg("-i", source, "-vf", f"scale={wide}:{tall}", "-frames:v", "1", out / f"moment-{k}.png")
        cells.append((("-i", out / f"moment-{k}.png"), 10 + (k % 2) * (wide + 10), 130 + (k // 2) * (tall + 10)))
    dress.laid_out(dress.sheet(out / "paper-stride.png", size, said), cells, out / "stride.png", "-frames:v", "1")
    return out / "stride.png"


def ordered(poses: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Which frame of each walk to show so that a second of film is a second of each."""
    films = {name: {"times": walks.times(poses, name), "still": poses[f"{name}.still"]} for name in NAMES.values()}
    return drew.own_pace(films)


def filmed(table: Mapping[str, Any], order: Mapping[str, np.ndarray], frames: Path, out: Path) -> Path:
    """Both walks, the one until now above the new one, each at its own pace."""
    said = [("T. rex goes over to a walk that keeps going", 30, 62, 42, INK, "LEFT"), ("Each at its own pace.", 30, 106, 23, SOFT, "LEFT")]
    moving = []
    for k, name in enumerate(WALKS):
        walk = table["walks"][name]
        said.append((f"{SAYS[name]} · {walk['step_m']:.2f} m a step, {walk['steps_a_second']:.2f} a second", 30, FIRST + PITCH * k - 16, 25, INK, "LEFT"))
        for seen_by, (_, left) in drew.SEEN.items():
            listed = drew.in_order(out / "film", frames, NAMES[name], seen_by, order[NAMES[name]].tolist())
            moving.append((("-framerate", FPS, "-start_number", 0, "-i", listed / "%04d.png"), left, FIRST + PITCH * k))
    said += [(credit, 30, FILM_PX[1] - 34 + 22 * k, 13.5, SOFT, "LEFT") for k, credit in enumerate(drew.CREDITS)]
    paper = dress.sheet(out / "paper-film.png", FILM_PX, said)
    dress.laid_out(paper, moving, out / "go_over.mp4", "-frames:v", len(order[NAMES[WAS]]), "-r", FPS, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart")
    return out / "go_over.mp4"


def self_test() -> None:
    """See a made-up slice painted as it should be, the moments spread over a step, and two made-up walks shown at one pace."""
    whole = np.array([[0, 1, 1], [2, 2, 1]])
    body = np.array([[False, True, False], [True, False, True]])
    if painted(whole, body).tolist() != [[c.tolist() for c in row] for row in ((BOTH, LEG, BODY), (PAPER, BODY, LEG))]:
        fail("a slice is not painted as it was cut")
    if moments([10, 31]) != [10, 14, 17, 20]:
        fail(f"the moments of a step are {moments([10, 31])}")
    slow = {"stands.world": np.zeros((25, 1, 4, 4)), "stands.still": np.array(0)}
    quick = {"strides.world": np.zeros((97, 1, 4, 4)), "strides.times": np.arange(97) / (2 * FPS), "strides.still": np.array(36)}
    order = ordered({**slow, **quick})
    # The new walk moves for half a second and stands for three quarters of one before and after: two seconds, of which the old one has one.
    if order["stands"].tolist() != [*range(25), *[24] * 24] or order["strides"].tolist() != list(range(0, 98, 2)):
        fail(f"at their own paces the walks are shown at {[row.tolist() for row in order.values()]}")
    with tempfile.TemporaryDirectory() as folder:
        # A leg on the left of the head's end, the body on its right, and both in one place behind them.
        whole, body = np.full((40, 20), 2), np.full((40, 20), True)
        whole[20:], body[20:, :10] = 1, False
        held = bpy.data.images.load(str(as_picture(painted(whole, body), Path(folder) / "one.png", (10, 20))))
        seen = np.array(held.pixels[:]).reshape(20, 10, 4)[::-1, :, :3] * 255
        for (down, across), colour in (((2, 2), LEG), ((2, 7), BODY), ((17, 2), BOTH), ((17, 7), BOTH)):
            if np.abs(seen[down, across] - colour).max() > 1.5:
                fail(f"a slice's picture is {seen[down, across].round().tolist()} where it should be {colour.tolist()}")
    print(json.dumps({"self_test": "ok"}))


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    shown, poses = walks.held(args.shown), walks.held(args.poses)
    if str(shown["marked"]) != table["source"]["poses_sha256"] or str(poses["marked"]) != str(shown["marked"]):
        fail("the slices and the walks are not the ones the table was made from")
    order, chosen = ordered(poses), moments(poses[f"{NAMES[NOW]}.stride"])
    asked = {(name, int(k), seen_by) for name, row in order.items() for k in row for seen_by in drew.SEEN} if args.film else set()
    asked |= {(NAMES[NOW], k, "Quarter") for k in chosen}
    missing = [one for one in sorted(asked) if not drew.shot(args.frames, *one).is_file()]
    if missing:
        fail(f"{len(missing)} frames have not been drawn: run tools/bones_fall_skin_view.py with --film first")
    args.out.mkdir(parents=True, exist_ok=True)
    pictures = [belly(table, shown, args.out), stride(table, args.frames, chosen, args.out)]
    if args.publish:
        for picture in pictures:
            dress.as_webp(picture, args.publish / f"{picture.stem}.webp")
    if args.film:
        filmed(table, order, args.frames, args.out)
    print(json.dumps({"drawn": [picture.name for picture in pictures], "moments": [k + 1 for k in chosen], "film_frames": len(order[NAMES[WAS]]) if args.film else 0}))


if __name__ == "__main__":
    main()
