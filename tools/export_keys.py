"""Ask how an exported animal should be keyed: so many times a second, or where its motion needs a key.

Both exports wrote thirty keys a second, as the reference has, and both
found that the file leaves the study between keys, by 20 mm for a moment
in the run. A file with 120 keys a second did not, and was 1.16 MB
larger. This asks whether a file can follow the study as that one does
and be no larger than the one that strays.

The tenth refit's study is opened and written by `export_refit.py`'s own
steps, so the file of thirty keys a second made here is the second
export's. It is written again at 60, 120 and 240 keys a second. The file
of 120 is then thinned by `gltf_keys.py`, which drops the keys a
viewer's own blend gives back, in each of the two ways that module has
and at six tolerances.

Every file is played by the rules of the glTF 2.0 specification, with
`gltf_play.py`, and each point of its skin is compared with where the
study's own animal has it: at each thirtieth of a second, a quarter of
the way to the next, at the study's own frames, at each 120th of a
second and three tenths of the way from each of those to the next, which
is a key at none of the rates.

One thinned file is kept under build/ and opened again with Blender's
importer. The pictures and the film draw two files' skins as the
specification's rules place them, coloured by how far each point is from
the study at that moment.

Blender must be started with one thread, as for an export.

Run: just export-keys [--film] [--verify] [--quick]. Nothing is
published and the study is not saved.
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import candidate
import catalogue
import export_keys_chart as chart
import export_refit as refit
import gltf_keys as keys
import gltf_play as player
import refit_export_job as jobs
import rex_refit as base
from blender_rex import META, OUT, REFERENCE, SPECIES

VERSION = "export-keys-v1"
REVIEW = SPECIES / "reviews" / VERSION
BUILD = OUT / VERSION
# The animal: the tenth refit's, which the second export wrote.
JOB = refit.JOBS["refit-v10"]
SECOND_EXPORT = JOB.review / "export.json"
NAME = refit.NAME
RIG, SKIN, PARTS = refit.RIG, refit.SKIN, refit.PARTS
FPS, FINE = refit.FPS, refit.FINE
# Keys a second a file is written with. The first is the reference's and the exports'.
RATES = (30, 60, 120, 240)
# The file that is thinned: the slowest in which every key of the study is on a frame.
SOURCE = FINE
# Tolerances, as the length in millimetres a point one metre from a joint may be moved by a key that is dropped.
LENGTHS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
# The thinned file that is kept: the way it was thinned and its tolerance.
KEPT = ("farthest", 0.01)
KINDS = ("keys", "between", "frames", "fine", "off")
CHANGES = JOB.changes + " Keyed where the motion needs a key, not so many times a second."
MOVIE = "tyrannosaurus-keys.mp4"
CREDIT = refit.CREDIT
# How far a point is from the study, as a colour: this near and nearer is the skin's own grey, this far and farther the darkest red.
NEAR_MM, FAR_MM = 0.1, 20.0
GREY, RED = (0.62, 0.63, 0.64), (0.42, 0.02, 0.03)
TITLES = ("Thirty keys a second", "Keys where the motion needs them")
# How deep the bands of a picture that hold its words are, as shares of its width: the title's at the top, the caption's and credit's at the foot.
BANDS = (0.06, 0.072)
# What the film shows: its caption, the clip and how many times it is played. Each is seen from the side on which the file of thirty keys is farthest from the study.
SCENES = (
    ("Run, four times slower · the skin is coloured by how far it is from the study", "03_Run", 2),
    ("Attack, four times slower · grey within 0.1 mm of the study, darkest red 20 mm or more", "04_Attack", 1),
)


def fail(message):
    raise SystemExit(f"export keys: {message}")


def need(condition, message):
    if not condition:
        fail(message)


def arguments():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=REVIEW, help="numbers and pictures")
    parser.add_argument("--build", type=Path, default=BUILD, help="the kept model, the working files and the film")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing beside the page")
    parser.add_argument("--no-views", action="store_true", help="draw no pictures")
    parser.add_argument("--film", action="store_true", help="draw the film too")
    parser.add_argument("--every", type=int, default=1, help="one film frame in this many")
    parser.add_argument("--quick", action="store_true", help="two rates and two tolerances of one way, to look before a whole run. Saves nothing")
    parser.add_argument("--self-test", action="store_true", help="a made-up rig, no study")
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


# --- what a file is and how far it strays -------------------------------------------


def keyed(doc):
    """How many keys a file's clips hold, counting each value's own."""
    return sum(int(doc["accessors"][sampler["input"]]["count"]) for clip in doc["animations"] for sampler in clip["samplers"])


def brief(report):
    """What `export_refit.strayed` found, less what the tables here do not use."""
    return {
        clip: {kind: {name: row[name] for name in ("moments", "skin_farthest_mm", "skin_farthest_at_seconds", "skin_mean_mm")} for kind, row in kinds.items()}
        for clip, kinds in report.items()
    }  # fmt: skip


def summed(report):
    """The farthest the skin is from the study at each kind of moment in any clip, and at any moment at all with where that is."""
    by_kind = {kind: max(report[clip][kind]["skin_farthest_mm"] for clip in report) for kind in KINDS}
    clip, kind = max(((clip, kind) for clip in report for kind in KINDS), key=lambda pair: report[pair[0]][pair[1]]["skin_farthest_mm"])
    most = report[clip][kind]
    return {
        "farthest_mm": by_kind,
        "farthest_mm_at_any_moment": most["skin_farthest_mm"], "farthest_in": clip, "farthest_at_seconds": most["skin_farthest_at_seconds"], "farthest_at_a_moment_of_kind": kind,
        "mean_mm": {kind: sum(report[clip][kind]["skin_mean_mm"] * report[clip][kind]["moments"] for clip in report) / sum(report[clip][kind]["moments"] for clip in report) for kind in KINDS},
    }  # fmt: skip


def measured(doc, binary, like, order, truth, cut, scale):
    """One file: its size, its keys, and how far it is from the study at every compared moment."""
    model = player.Model(doc, binary)
    glb = refit.laid_out(model)
    same = all(np.array_equal(np.concatenate([part["points"] for part in glb[name][1]]), np.concatenate([part["points"] for part in like[name][1]])) for name in PARTS)
    need(same, "a file does not hold the same points in the same order as the file of thirty keys a second")
    broken = keys.faults(doc, binary)
    need(not broken, "a file's keys break the specification's rules: " + "; ".join(broken[:5]))
    report = brief(refit.strayed(model, glb, order, truth, cut, scale, KINDS))
    data = candidate.join_glb(doc, binary)
    return {
        "bytes": len(data), "bytes_deflated": len(zlib.compress(data, 9)), "bytes_by_use": candidate.bytes_by_use(doc),
        "keys": keyed(doc), "sets_of_moments": len({sampler["input"] for clip in doc["animations"] for sampler in clip["samplers"]}),
        **summed(report), "by_clip": report,
    }  # fmt: skip


def thinner(fine, way, length, scale):
    """The file with every key on a frame, thinned one way to one tolerance: the file and what the thinning says of itself."""
    doc, grown, told = keys.thinned(fine[0], fine[1], keys.tolerances(length / 1000, scale), way)
    binary = candidate.compact(doc, grown)
    left = told["farthest_key_left_out"]
    said = {
        "tolerance_mm_at_one_metre": length, "values_thinned": told["values_thinned"], "values_left_as_they_are": told["values_left_as_they_are"],
        "sets_of_moments": told["sets_of_moments"], "keys_by_clip": told["clips"],
        "farthest_key_left_out": {"rotation_mm_at_one_metre": left["rotation"] * 1000, "translation_mm": left["translation"] * scale * 1000, "scale_mm_in_a_metre": left["scale"] * 1000},
    }  # fmt: skip
    return (doc, binary), said


def unhashed(numbers):
    """The numbers less what names one run's bytes, which another machine need not write, and less what a file deflates to, which another build of zlib need not match."""

    def plain(row):
        return {name: value for name, value in row.items() if name != "bytes_deflated"}

    return {
        **numbers,
        "export": {name: value for name, value in numbers["export"].items() if name not in ("thirty_keys_sha256", "thirty_keys_is_the_second_exports_file", "deflated_by_zlib")},
        "rates": {rate: plain(row) for rate, row in numbers["rates"].items()},
        "thinned": {way: {length: plain(row) for length, row in rows.items()} if isinstance(rows, dict) else rows for way, rows in numbers["thinned"].items()},
        "kept": {name: value for name, value in numbers["kept"].items() if name != "sha256"},
    }  # fmt: skip


# --- pictures -------------------------------------------------------------------------


def heat(off_mm):
    """How far each point is from the study as a colour: the skin's grey up to the nearest length, the darkest red from the farthest, by the length's logarithm between."""
    part = np.clip((np.log10(np.maximum(off_mm, 1e-9)) - math.log10(NEAR_MM)) / (math.log10(FAR_MM) - math.log10(NEAR_MM)), 0.0, 1.0)
    colour = np.ones((len(part), 4), dtype=np.float32)
    colour[:, :3] = np.array(GREY) + (np.array(RED) - np.array(GREY)) * part[:, None]
    return colour


class Drawn:
    """One file's skin as a bare mesh that is put where the specification's rules put it, and coloured.

    A file writes a point once for each place it has on the texture, so
    a seam is two rows of points. Points that rest in one place on the
    same joints by the same shares move as one, and are one point of the
    mesh here, so that the surface is shaded as one surface.
    """

    def __init__(self, name, doc, binary, group):
        self.model = player.Model(doc, binary)
        self.glb = refit.laid_out(self.model)
        parts = self.glb[SKIN][1]
        starts = np.cumsum([0, *[len(part["points"]) for part in parts]])
        corners = np.concatenate([part["corners"] + start for part, start in zip(parts, starts[:-1], strict=True)])
        rest = np.concatenate([part["points"] for part in parts])
        same = np.concatenate([np.round(rest, 5), *[np.concatenate([np.round(part[what], 4) for part in parts]) for what in ("joints", "weights")]], axis=1)
        _, self.first, place = np.unique(same, axis=0, return_index=True, return_inverse=True)
        faces = place.ravel()[corners]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(refit.to_blender(rest[self.first]).tolist(), [], faces.tolist())
        mesh.shade_smooth()
        self.paint = mesh.color_attributes.new("Off", "FLOAT_COLOR", "POINT")
        mesh.color_attributes.active_color = self.paint
        self.thing = bpy.data.objects.new(name, mesh)
        group.objects.link(self.thing)

    def at(self, clip, seconds, there, scale):
        """Stand at a moment of a clip, coloured by the distance to where the study has each point. Returns the points, and the distances in millimetres."""
        points = refit.played(self.model, self.glb, SKIN, clip, seconds)
        off = np.linalg.norm(points - there, axis=1) * scale * 1000
        mesh = self.thing.data
        mesh.vertices.foreach_set("co", points[self.first].ravel())
        mesh.color_attributes["Off"].data.foreach_set("color", heat(off[self.first]).ravel())
        mesh.update()
        return points, off


def stage(scene, files, truth, cut):
    """A studio for two files' skins, both standing in one place."""
    group = bpy.data.collections.new("Studio · keys")
    scene.collection.children.link(group)
    casts = [Drawn(f"Skin {row}", *file, group) for row, file in enumerate(files)]
    low, high = truth[base.CLIPS[0]]["keys"][0][cut[SKIN]].min(axis=0), truth[base.CLIPS[0]]["keys"][0][cut[SKIN]].max(axis=0)
    centre, wide = (0.0, float(low[1] + high[1]) / 2, float(low[2] + high[2]) / 2), 1.3 * float(high[1] - low[1])
    studio = base.Studio(scene, wide, centre, group)
    studio.credit.data.body = CREDIT
    scene.display.shading.color_type = "VERTEX"
    return studio, casts


def pixels(path):
    """A picture's pixels, its rows running upward."""
    image = bpy.data.images.load(str(path))
    wide, high = image.size
    held = np.empty(wide * high * 4, dtype=np.float32)
    image.pixels.foreach_get(held)
    bpy.data.images.remove(image)
    return held.reshape(high, wide, 4)


def close_up(studio, casts, row, path):
    """A close picture whose words stand on bare paper.

    So close, the animal lies under the words. It is drawn without them,
    the words are drawn without it, and the bands of the second picture
    that hold words are laid over the first: the title's at the top of
    every row, and the caption's and credit's at the foot of the last.
    """
    words = (studio.title, studio.caption, studio.credit)
    hidden = [thing.hide_render for thing in words]
    for thing in words:
        thing.hide_render = True
    studio.draw(path)
    for thing, was in zip(words, hidden, strict=True):
        thing.hide_render = was
    shown(casts, -1)
    bare = path.with_name(path.stem + "-words.png")
    studio.draw(bare)
    shown(casts, row)
    animal, said = pixels(path), pixels(bare)
    top, foot = round(BANDS[0] * animal.shape[1]), round(BANDS[1] * animal.shape[1])
    animal[-top:] = said[-top:]
    if not studio.caption.hide_render:
        animal[:foot] = said[:foot]
    made = bpy.data.images.new("Close", animal.shape[1], animal.shape[0])
    made.pixels.foreach_set(animal.ravel())
    made.file_format = "PNG"
    made.save(filepath=str(path))
    bpy.data.images.remove(made)


def shown(casts, row):
    for at, cast in enumerate(casts):
        cast.thing.hide_render = at != row


def farthest(numbers, casts, truth, order, cut, scale, clip):
    """Where the file of thirty keys is farthest from the study in a clip, at a moment that is no key: the moment, which of the compared moments it is, the point, and the side to see it from."""
    seconds = numbers["rates"]["30"]["by_clip"][clip]["off"]["skin_farthest_at_seconds"]
    at = round(seconds * FINE - refit.OFF)
    points, off = casts[0].at(clip, seconds, truth[clip]["off"][at][cut[SKIN]][order[SKIN]].astype(np.float64), scale)
    point = points[int(np.argmax(off))]
    return seconds, at, Vector(point.tolist()), 0.0 if point[0] > 0 else math.pi


def stills(studio, casts, numbers, truth, order, cut, scale, out, work):
    """The two files at the moment the file of thirty keys is farthest from the study, whole and close, for the run and the attack."""
    made = []
    for clip, word in (("03_Run", "run"), ("04_Attack", "attack")):
        seconds, at, focus, side = farthest(numbers, casts, truth, order, cut, scale, clip)
        there = truth[clip]["off"][at][cut[SKIN]][order[SKIN]].astype(np.float64)
        for close in (False, True):
            rows = []
            for row, cast in enumerate(casts):
                _, off = cast.at(clip, seconds, there, scale)
                shown(casts, row)
                studio.title.data.body = f"{TITLES[row]} · {off.max():.2f} mm from the study at most"
                studio.caption.data.body = f"{word.capitalize()}, {seconds:.4f} s in · grey within {NEAR_MM:g} mm of the study, darkest red {FAR_MM:g} mm or more"
                studio.caption.hide_render = studio.credit.hide_render = row != len(casts) - 1
                studio.look(Vector((0.0, 0.0, 0.0)), round_=side, zoom=0.3 if close else 1.0, focus=focus if close else None)
                rows.append(work / f"{word}-{'close' if close else 'whole'}-{row}.png")
                if close:
                    close_up(studio, casts, row, rows[-1])
                else:
                    studio.draw(rows[-1])
            name = f"{word}-off{'-close' if close else ''}.webp"
            base.stacked(rows, out / name)
            made.append(name)
    return made


def film(args, scene, studio, casts, numbers, truth, order, cut, scale, build):
    """The run and the attack four times slower, at moments that are keys at no rate, the file of thirty keys above the kept one."""
    out = build / "film"
    steps = []
    for caption, clip, loops in SCENES:
        many = len(refit.moments(clip, "off"))
        side = farthest(numbers, casts, truth, order, cut, scale, clip)[3]
        steps += [(caption, clip, own % many, side) for own in range(loops * many)]
    kept = steps[:: args.every]
    for row, cast in enumerate(casts):
        (out / f"row-{row}").mkdir(parents=True, exist_ok=True)
        shown(casts, row)
        studio.caption.hide_render = studio.credit.hide_render = row != len(casts) - 1
        for at, (caption, clip, own, side) in enumerate(kept):
            seconds = refit.moments(clip, "off")[own]
            _, off = cast.at(clip, seconds, truth[clip]["off"][own][cut[SKIN]][order[SKIN]].astype(np.float64), scale)
            studio.title.data.body = f"{TITLES[row]} · {off.max():5.2f} mm from the study at most"
            studio.caption.data.body = caption
            studio.look(Vector((0.0, 0.0, 0.0)), round_=side)
            studio.draw(out / f"row-{row}" / f"{at:04d}.png")
    feeds = []
    for row in range(len(casts)):
        feeds += ["-framerate", f"{FPS}/{args.every}", "-i", str(out / f"row-{row}" / "%04d.png")]
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", *feeds, "-filter_complex", f"{''.join(f'[{row}:v]' for row in range(len(casts)))}vstack=inputs={len(casts)}",
         "-frames:v", str(len(kept)), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "21", str(out / MOVIE)],
        check=True,
    )  # fmt: skip
    print(f"export keys: film {out / MOVIE} · {len(kept)} frames, {len(steps) / FPS:.1f} seconds")


# --- a check that needs no study --------------------------------------------------------


def self_test():
    """A made-up rig that swings and turns: Blender writes it with a key on every frame, the keys are thinned, and Blender reads the thinned file."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FINE
    arm = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", arm)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    low = arm.edit_bones.new("low")
    low.head, low.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    high = arm.edit_bones.new("high")
    high.head, high.tail, high.parent = (0.0, 0.0, 1.0), (0.0, 0.0, 2.0), low
    bpy.ops.object.mode_set(mode="OBJECT")
    points = [(0.2, 0.0, 1.2), (-0.2, 0.0, 1.2), (-0.2, 0.0, 1.9), (0.2, 0.0, 1.9)]
    mesh = bpy.data.meshes.new("Flag")
    mesh.from_pydata(points, [], [(0, 1, 2, 3)])
    mesh.uv_layers.new()
    # The catalogue's reader wants a picture in every file, so the flag is painted with a small one.
    paint = bpy.data.materials.new("Paint")
    picture = paint.node_tree.nodes.new("ShaderNodeTexImage")
    picture.image = bpy.data.images.new("Dot", 4, 4)
    paint.node_tree.links.new(picture.outputs["Color"], next(node for node in paint.node_tree.nodes if node.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    mesh.materials.append(paint)
    flag = bpy.data.objects.new("Flag", mesh)
    scene.collection.objects.link(flag)
    flag.parent = rig
    flag.modifiers.new("Armature", "ARMATURE").object = rig
    flag.vertex_groups.new(name="high").add(list(range(len(points))), 1.0, "REPLACE")
    for bone in rig.pose.bones:
        bone.rotation_mode = "QUATERNION"
    last = 48
    for frame in range(last + 1):
        part = frame / last
        # The low bone swings out and back, which no two keys can say. The high bone turns evenly about one axis, which two can.
        rig.pose.bones["low"].rotation_quaternion = Matrix.Rotation(0.6 * math.sin(math.pi * part), 4, "X").to_quaternion()
        rig.pose.bones["low"].location = (0.0, 0.1 * part * part, 0.0)
        rig.pose.bones["high"].rotation_quaternion = Matrix.Rotation(-1.4 * part, 4, "Y").to_quaternion()
        for bone, path in (("low", "rotation_quaternion"), ("low", "location"), ("high", "rotation_quaternion")):
            rig.pose.bones[bone].keyframe_insert(path, frame=frame)
    rig.animation_data.action.name = "Swing"
    tolerance = keys.tolerances(1e-4, 1.0)
    with tempfile.TemporaryDirectory() as folder:
        doc, binary = refit.written(Path(folder) / "flag.glb")
        whole = player.Model(doc, binary)
        found = {}
        for way in keys.WAYS:
            thin, grown, told = keys.thinned(doc, binary, tolerance, way)
            packed = candidate.compact(thin, grown)
            found[way] = (thin, packed, told)
            need(told["kept"] < told["keys"], f"thinned by {way}, the flag kept every key")
            broken = keys.faults(thin, packed)
            need(not broken, f"thinned by {way}, the flag's keys break the specification's rules: " + "; ".join(broken[:3]))
        thin, packed, told = found["farthest"]
        need(all(told["farthest_key_left_out"][path] <= tolerance[path] * (1 + 1e-9) for path in tolerance), "a key dropped farthest first is farther from the blend than the tolerance")
        model = player.Model(thin, packed)
        names = {(whole.names[node], path): len(moments) for node, path, moments, _, _ in model.clips["Swing"]}
        need(names[("high", "rotation")] == 2, f"an even turn about one axis kept {names[('high', 'rotation')]} keys, where two say it")
        need(2 < names[("low", "rotation")] < last + 1, f"a swing out and back kept {names[('low', 'rotation')]} of its {last + 1} keys")
        node = model.meshes()["Flag"]
        parts = model.parts(node)
        worst = 0.0
        for step in range(4 * last + 1):
            seconds = step / (4 * FINE)
            apart = np.concatenate(model.drawn(node, model.placed("Swing", seconds), parts)) - np.concatenate(whole.drawn(node, whole.placed("Swing", seconds), parts))
            worst = max(worst, float(np.abs(apart).max()))
        # Two joints each within a tenth of a millimetre at a metre, and no point two metres from either.
        need(worst < 4e-4, f"the thinned flag is {worst:.2e} from the flag with every key")
        out = Path(folder) / "flag-thinned.glb"
        out.write_bytes(candidate.join_glb(thin, packed))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = FINE
        before = set(bpy.data.objects)
        need(bpy.ops.import_scene.gltf(filepath=str(out)) == {"FINISHED"}, "Blender could not import the thinned flag")
        back = next(thing for thing in bpy.data.objects if thing not in before and thing.type == "MESH" and refit.plain(thing.name) == "Flag")
        rig_back = next(thing for thing in bpy.data.objects if thing.type == "ARMATURE")
        base.play(rig_back, next(action for action in bpy.data.actions if action.name.startswith("Swing")))
        again = 0.0
        for frame in (0, last // 2, last):
            bpy.context.scene.frame_set(frame)
            bpy.context.view_layer.update()
            again = max(again, float(np.abs(base.drawn(back) - refit.to_blender(np.concatenate(model.drawn(node, model.placed("Swing", frame / FINE), parts)))).max()))
        need(again < 1e-3, f"Blender's importer and the player are {again:.2e} apart on the thinned flag")
    print(
        f"export keys: self-test passed · of {told['keys']} keys the flag keeps {told['kept']} farthest first and {found['pass'][2]['kept']} in one pass"
        f" · the thinned flag is within {worst:.1e} of the flag with every key and {again:.1e} of Blender's importer"
    )


# --- the study -----------------------------------------------------------------------------


def main():
    args = arguments()
    need(jobs.threads(sys.argv) == refit.THREADS, f"start Blender with --threads {refit.THREADS}, as `just export-keys` does: with more, no two runs write the same file")
    if args.self_test:
        self_test()
        return
    rates = (30, SOURCE) if args.quick else RATES
    lengths = (0.01, 0.1) if args.quick else LENGTHS
    ways = ("farthest",) if args.quick else keys.WAYS
    need(SECOND_EXPORT.is_file(), f"{SECOND_EXPORT} is missing")
    second = json.loads(SECOND_EXPORT.read_text())
    scene, found, clips, _, scale, plays = refit.opened(JOB)
    rig = found[RIG]
    things = [found[name] for name in PARTS]
    starts = np.cumsum([0, *[len(thing.data.vertices) for thing in things]])
    cut = {name: slice(int(starts[at]), int(starts[at + 1])) for at, name in enumerate(PARTS)}
    print("export keys: sampling the study")
    truth = refit.sampled(scene, rig, things, clips, KINDS)
    base.at_rest(rig)
    work = args.build / "work"
    work.mkdir(parents=True, exist_ok=True)
    data, record, rest, fine = refit.exported(scene, found, clips, args.build, JOB, work / "thirty.glb")
    files = {30: candidate.split_glb(data), SOURCE: fine}
    for rate in rates:
        if rate not in files:
            refit.retimed(scene, rate)
            files[rate] = refit.tidied(*refit.written(work / f"raw-{rate}.glb"), JOB)
    like = refit.laid_out(player.Model(*files[30]))
    order, _, _ = refit.ordered(player.Model(*files[30]), like, truth, cut, rest)
    numbers = {
        "about": "The tenth refit's animal written as a glTF file with keys at four rates, and with the keys of one of those files thinned two ways, each compared with the study moment by moment",
        "version": VERSION,
        "study": {
            "file": str(JOB.study.relative_to(ROOT)), "numbers": str(JOB.numbers.relative_to(ROOT)), "numbers_sha256": catalogue.digest(JOB.numbers.read_bytes()),
            "animal": JOB.group, "plays": plays, "metres_for_one_file_unit": scale, "skin_points": len(found[SKIN].data.vertices),
        },
        "export": {
            "blender": record["blender"], "threads": record["threads"], "exporter": record["exporter"], "deflated_by_zlib": zlib.ZLIB_RUNTIME_VERSION,
            "thirty_keys_sha256": catalogue.digest(data), "thirty_keys_is_the_second_exports_file": catalogue.digest(data) == second["file"]["sha256"],
        },
        "compared": {
            "rules": "glTF 2.0 specification, version 2.0.1", "between_at": refit.BETWEEN, "off_at": refit.OFF,
            "moments": {clip: {kind: len(refit.moments(clip, kind)) for kind in KINDS} for clip in base.CLIPS},
        },
        "rates": {}, "thinned": {"from_keys_a_second": SOURCE},
    }  # fmt: skip
    for rate in rates:
        print(f"export keys: playing the file of {rate} keys a second")
        numbers["rates"][str(rate)] = measured(*files[rate], like, order, truth, cut, scale)
    held = {}
    for way in ways:
        numbers["thinned"][way] = {}
        for length in lengths:
            print(f"export keys: thinning {way} to {length:g} mm and playing the file")
            held[(way, length)], said = thinner(files[SOURCE], way, length, scale)
            numbers["thinned"][way][f"{length:g}"] = {**said, **measured(*held[(way, length)], like, order, truth, cut, scale)}
    way, length = KEPT
    doc, binary = held[(way, length)]
    candidate.stamp(doc, META["provenance"], CHANGES, VERSION)
    kept_data = candidate.join_glb(doc, binary)
    # What the catalogue asks of any model of this animal: its credit and licence, its joints, its triangles, and its four clips at their lengths.
    catalogue.check_model(doc, REFERENCE, META["provenance"])
    need(len(kept_data) <= REFERENCE["budget_bytes"], "the kept file is over the site's ceiling")
    kept = args.build / NAME
    mine = work / refit.SECOND if args.verify or args.quick else kept
    mine.write_bytes(kept_data)
    print(f"export keys: wrote {mine} · {len(kept_data):,} bytes")
    numbers["kept"] = {
        "way": way, "tolerance_mm_at_one_metre": length, "bytes": len(kept_data), "sha256": catalogue.digest(kept_data),
        "clips": candidate.clips(doc), "says_it_is": doc["asset"]["extras"]["candidate"], "changes": CHANGES,
    }  # fmt: skip
    print("export keys: opening the kept file again in Blender")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    model = player.Model(doc, binary)
    numbers["kept"]["reopened_in_blender"] = refit.reopened(scene, refit.brought(mine), model, refit.laid_out(model), order, truth, cut, scale)
    numbers = base.tidy(numbers)
    path = args.out / "keys.json"
    if args.quick:
        for name, row in [(f"{rate} keys a second", numbers["rates"][str(rate)]) for rate in rates] + [(f"{way} to {length:g} mm", numbers["thinned"][way][f"{length:g}"]) for way in ways for length in lengths]:
            print(f"  {name:26s} {row['bytes']:9,d} B · {row['keys']:6d} keys · farthest mm " + " ".join(f"{kind} {row['farthest_mm'][kind]:.3f}" for kind in KINDS))
        print("  reopened in Blender, farthest mm: " + " ".join(f"{clip} {row['farthest_mm']:.3f}" for clip, row in numbers["kept"]["reopened_in_blender"].items()))
    elif args.verify:
        need(path.is_file(), f"{path} is missing")
        told = json.loads(path.read_text())
        gaps = base.differing(unhashed(numbers), unhashed(told))
        need(not gaps, "the numbers differ from keys.json:\n  " + "\n  ".join(gaps[:20]))
        print("export keys: the numbers agree with keys.json")
        if kept.is_file():
            same = catalogue.digest(kept.read_bytes()) == numbers["kept"]["sha256"]
            named = told["kept"]["sha256"] == numbers["kept"]["sha256"]
            print(
                f"export keys: this run's file and the one kept at {kept} are {'one file, byte for byte' if same else 'not one file'}"
                f" · the one kept is {'the file' if named else 'not the file'} keys.json names"
            )
            need(same, "a second run did not write the kept file again")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n")
        (args.out / "keys.svg").write_text(chart.figure(numbers))
        print(f"export keys: wrote {path} and keys.svg")
    if args.no_views and not args.film:
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    studio, casts = stage(scene, [files[30], (doc, binary)], truth, cut)
    if not args.no_views and not args.verify:
        out = work if args.quick else args.out
        print("export keys: pictures " + ", ".join(stills(studio, casts, numbers, truth, order, cut, scale, out, work)))
    if args.film:
        film(args, scene, studio, casts, numbers, truth, order, cut, scale, args.build)


if __name__ == "__main__":
    main()
