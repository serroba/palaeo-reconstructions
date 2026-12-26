"""Thin a glTF file's keys to those a viewer's own blend would not give back.

A file written with a key at every frame says most of its motion twice:
between two keys a viewer blends, and where the blend already passes
through a key, that key says nothing new. This drops such keys, clip by
clip and value by value, and writes the file with the keys that are
left. Nothing here knows of Blender, and nothing is changed but which
keys a clip keeps.

How far a key is from the blend is asked as a viewer would draw it, by
the rules `gltf_play.py` plays a file by: a translation or a scale is
blended along a straight line and compared number by number, a rotation
is blended along the shorter arc and compared by the angle between the
two. One tolerance is given for each kind of value. `tolerances` turns
one length into the three: the angle that moves a point one metre from
its joint by that length, that length as a translation, and the stretch
that lengthens a metre of bone by it.

Two ways of choosing the keys are here, and both are other people's.

`farthest_first` is the procedure of Ramer (1972) and of Douglas and
Peucker (1973) for thinning the points of a drawn line: keep the two
ends, find the point between them that is farthest from the line they
make, and if it is farther than the tolerance keep it and do the same on
either side of it. The distance here is taken at the key's own moment,
since a moment and a value have no common measure. Every key it drops is
within the tolerance of the blend of the kept keys either side of it.

`one_pass` is how the `keyframe-resample` package behind glTF
Transform's `resample` goes through a clip, as its plain JavaScript
version was read to: once, forwards, and a key is dropped if it is
within the tolerance of the blend from the last key kept to the very
next key. Keys dropped earlier are not asked again, so a run of dropped
keys can end farther from the blend than the tolerance. That package
compares a rotation's four numbers one by one, and keeps a key the
rotation turns half a turn or more through. Here both ways use the
angle to the blend along the shorter arc, which is large for such a key,
so that they are compared by one measure. This is that rule written
again, not that package, which was not run.

`left_out` says how far the farthest dropped key is from the blend of
the keys kept around it, whichever way chose them.

`faults` reads a file's keys against the rules the glTF 2.0
specification sets for them: a value's moments are single floats that
rise from nothing or later, the file says the first and the last of them
as their least and most, and there is one value for each moment, or
three where a spline is keyed. It is asked of every file thinned here.
It is not the Khronos validator, which checks a whole file.
"""

import copy
from collections.abc import Mapping
from typing import Any

import gltf_play as play
import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
Doc = Mapping[str, Any]

WAYS = ("farthest", "pass")
WIDTHS = {"translation": "VEC3", "rotation": "VEC4", "scale": "VEC3"}
FLOAT = 5126


def tolerances(length: float, metres_for_one_unit: float) -> dict[str, float]:
    """One length in metres as a tolerance for each kind of value, in the units a file keeps that kind in."""
    if length < 0 or metres_for_one_unit <= 0:
        raise ValueError("a tolerance is a length that is not negative, and a file's unit is some metres")
    return {"rotation": length, "translation": length / metres_for_one_unit, "scale": length}


def off(times: Array, values: Array, first: int, last: int, round_: bool) -> Array:
    """How far each key strictly between two keys is from what a viewer blends of those two at that key's moment.

    For a rotation this is the angle between the two in radians, and for
    anything else the largest difference in any one of its numbers.
    """
    part = (times[first + 1 : last] - times[first]) / (times[last] - times[first])
    if round_:
        return play.apart(play.arc(values[first][None], values[last][None], part), values[first + 1 : last])
    blend = values[first] + (values[last] - values[first]) * part[:, None]
    out: Array = np.abs(blend - values[first + 1 : last]).max(axis=1)
    return out


def checked(times: Array, values: Array, tolerance: float) -> tuple[Array, Array]:
    held = np.asarray(times, dtype=np.float64).ravel()
    rows = np.asarray(values, dtype=np.float64)
    if rows.ndim != 2 or len(rows) != len(held) or not len(held):
        raise ValueError("a keyed value needs one row of numbers for each moment, and at least one")
    if tolerance < 0:
        raise ValueError("a tolerance is not negative")
    if bool((np.diff(held) <= 0).any()):
        raise ValueError("the moments of a keyed value must rise")
    return held, rows


def farthest_first(times: Array, values: Array, tolerance: float, round_: bool = False) -> Mask:
    """The keys to keep: both ends, and between two kept keys the one farthest from their blend, while any is farther than the tolerance."""
    held, rows = checked(times, values, tolerance)
    keep: Mask = np.zeros(len(held), dtype=np.bool_)
    keep[0] = keep[-1] = True
    waiting = [(0, len(held) - 1)]
    while waiting:
        first, last = waiting.pop()
        if last - first < 2:
            continue
        far = off(held, rows, first, last, round_)
        worst = int(np.argmax(far))
        if far[worst] > tolerance:
            at = first + 1 + worst
            keep[at] = True
            waiting += [(first, at), (at, last)]
    return keep


def one_pass(times: Array, values: Array, tolerance: float, round_: bool = False) -> Mask:
    """The keys to keep, going through them once: a key stays if it is farther than the tolerance from the blend of the last key kept and the next key."""
    held, rows = checked(times, values, tolerance)
    keep: Mask = np.zeros(len(held), dtype=np.bool_)
    keep[0] = keep[-1] = True
    last = 0
    for at in range(1, len(held) - 1):
        if off(held, rows, last, at + 1, round_)[at - last - 1] > tolerance:
            keep[at] = True
            last = at
    return keep


def left_out(times: Array, values: Array, keep: Mask, round_: bool = False) -> float:
    """How far the farthest dropped key is from the blend of the keys kept either side of it."""
    held, rows = checked(times, values, 0.0)
    kept = np.flatnonzero(keep)
    if len(kept) < 2 or kept[0] != 0 or kept[-1] != len(held) - 1:
        raise ValueError("the first key and the last are always kept")
    worst = 0.0
    for first, last in zip(kept[:-1].tolist(), kept[1:].tolist(), strict=True):
        if last - first > 1:
            worst = max(worst, float(off(held, rows, first, last, round_).max()))
    return worst


CHOOSERS = {"farthest": farthest_first, "pass": one_pass}


def thinned(doc: Doc, binary: bytes, tolerance: Mapping[str, float], way: str = "farthest") -> tuple[dict[str, Any], bytes, dict[str, Any]]:
    """A file with the keys of its clips thinned, and what was done.

    Every value keyed with a straight blend at more than two moments is
    thinned by its own keys alone. Values that share the moments they
    are left with share them in the file, as the values of a clip shared
    them before. A value held in steps, keyed by a spline, kept as whole
    numbers or moved by a morph target is left as it is. The keys that
    are replaced stay in the file, unused, for the caller to drop.
    """
    if way not in CHOOSERS:
        raise ValueError(f"keys are thinned by one of {', '.join(WAYS)}")
    if len(doc.get("buffers", [])) != 1:
        raise ValueError("a file with one buffer is thinned here")
    out: dict[str, Any] = copy.deepcopy(dict(doc))
    grown = bytearray(binary[: out["buffers"][0]["byteLength"]])
    moments: dict[bytes, int] = {}
    told: dict[str, Any] = {"way": way, "tolerance": dict(tolerance), "keys": 0, "kept": 0, "values_thinned": 0, "values_left_as_they_are": 0, "farthest_key_left_out": dict.fromkeys(WIDTHS, 0.0), "clips": {}}

    def stored(rows: npt.NDArray[Any], kind: str, extra: dict[str, Any]) -> int:
        grown.extend(b"\0" * (-len(grown) % 4))
        data = np.ascontiguousarray(rows, dtype="<f4").tobytes()
        out["bufferViews"].append({"buffer": 0, "byteOffset": len(grown), "byteLength": len(data)})
        grown.extend(data)
        out["accessors"].append({"bufferView": len(out["bufferViews"]) - 1, "componentType": FLOAT, "count": len(rows), "type": kind, **extra})
        return len(out["accessors"]) - 1

    for clip in out.get("animations", []):
        paths: dict[int, set[str]] = {}
        for channel in clip["channels"]:
            paths.setdefault(int(channel["sampler"]), set()).add(str(channel["target"]["path"]))
        before = after = 0
        for at, sampler in enumerate(clip["samplers"]):
            count = int(doc["accessors"][sampler["input"]]["count"])
            before += count
            path = next(iter(paths.get(at, {""})))
            plain = (
                len(paths.get(at, ())) == 1 and path in WIDTHS and sampler.get("interpolation", "LINEAR") == "LINEAR" and count > 2
                and all(doc["accessors"][sampler[end]]["componentType"] == FLOAT and "sparse" not in doc["accessors"][sampler[end]] for end in ("input", "output"))
            )  # fmt: skip
            if not plain:
                told["values_left_as_they_are"] += 1
                after += count
                continue
            times, values = play.column(doc, binary, sampler["input"]), play.column(doc, binary, sampler["output"])
            round_ = path == "rotation"
            keep = CHOOSERS[way](times.astype(np.float64).ravel(), values.astype(np.float64), float(tolerance[path]), round_)
            told["farthest_key_left_out"][path] = max(told["farthest_key_left_out"][path], left_out(times.astype(np.float64).ravel(), values.astype(np.float64), keep, round_))
            told["values_thinned"] += 1
            after += int(keep.sum())
            left = np.ascontiguousarray(times.ravel()[keep], dtype="<f4")
            mark = left.tobytes()
            if mark not in moments:
                moments[mark] = stored(left, "SCALAR", {"min": [float(left[0])], "max": [float(left[-1])]})
            sampler["input"], sampler["output"] = moments[mark], stored(values[keep], WIDTHS[path], {})
        told["clips"][str(clip.get("name", ""))] = {"keys": before, "kept": after}
        told["keys"], told["kept"] = told["keys"] + before, told["kept"] + after
    grown.extend(b"\0" * (-len(grown) % 4))
    out["buffers"][0]["byteLength"] = len(grown)
    told["sets_of_moments"] = len(moments)
    return out, bytes(grown), told


def faults(doc: Doc, binary: bytes) -> list[str]:
    """What the keys of a file's clips break of the specification's rules for them, or nothing."""
    out = []
    for clip in doc.get("animations", []):
        for at, sampler in enumerate(clip["samplers"]):
            where = f"{clip.get('name', 'a clip')}, value {at}"
            moments, values = doc["accessors"][sampler["input"]], doc["accessors"][sampler["output"]]
            if moments["type"] != "SCALAR" or moments["componentType"] != FLOAT or not moments["count"]:
                out.append(f"{where}: its moments are not single floats")
                continue
            times = play.column(doc, binary, sampler["input"]).astype(np.float64).ravel()
            if times[0] < 0 or bool((np.diff(times) <= 0).any()):
                out.append(f"{where}: its moments do not rise from nothing or later")
            ends = (moments.get("min"), moments.get("max"))
            # A file keeps a moment as a single float and may say its least and most in more digits than that holds.
            if any(not isinstance(end, list) or len(end) != 1 for end in ends) or np.float32(ends[0][0]) != np.float32(times[0]) or np.float32(ends[1][0]) != np.float32(times[-1]):
                out.append(f"{where}: the file does not say the first and the last of its moments")
            if values["count"] != (3 if sampler.get("interpolation") == "CUBICSPLINE" else 1) * moments["count"]:
                out.append(f"{where}: it has not one value for each moment")
    return out
