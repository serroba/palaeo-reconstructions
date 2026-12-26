"""Where two glTF files that should be one file differ, by what the differing bytes are for.

An export run twice need not write the same bytes. The second export of
a refitted animal found that it does not when Blender has all of a
machine's threads: of two runs on one study, one tangent vector of
18,294 in one part came out a ten-thousandth apart in one of its
numbers, and nothing else differed. A hash of the whole file
cannot tell that from a moved point, so a hash is no check that a second
run made what the first did.

This says instead which bytes of the two files differ and what each is
used for: the place, normal or tangent of a point, an index, a key of a
clip, a picture. A file is its statements, which are JSON, and one block
of bytes those statements describe. The statements are compared as
values. The block is compared byte for byte, and each differing byte is
given to the accessor or the picture whose bytes it is, read as the
number it is part of. `beyond` then says whether anything differs that a
caller does not allow, and `tally` sets many files beside the first of
them, to say how often and where repeated runs part.

Plain Python, so it is asked of made-up files in the tests and needs
neither Blender nor numpy.
"""

import bisect
import hashlib
import json
import statistics
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Document = Mapping[str, Any]

# The specification's component types: how many bytes each takes and how struct reads it.
WIDTH = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
READ = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
NUMBERS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}

INDICES = "indices"
TIMES = "times of keys"
VALUES = "values of keys"
BIND = "bind matrices"
PICTURE = "pictures"
ELSEWHERE = "bytes no statement describes"
BLOCK = 1 << 16


@dataclass(frozen=True)
class Use:
    """What differs among the bytes of one use."""

    values: int  # numbers that differ, or bytes where the bytes are not numbers
    largest: float  # the largest difference between two such numbers, 0 where they are not numbers


@dataclass(frozen=True)
class Apart:
    """Where two files differ."""

    statements: bool  # the two files state the same things
    lengths: bool  # their blocks of bytes are of one length
    bytes: int  # bytes of the block that differ, counted only if the lengths agree
    by_use: Mapping[str, Use]
    where: tuple[tuple[int, int], ...] = ()  # each number that differs: where its stretch starts and which number of it

    @property
    def numbers(self) -> int:
        """How many numbers differ, and bytes that are no number's."""
        return sum(use.values for use in self.by_use.values())

    @property
    def same(self) -> bool:
        return self.statements and self.lengths and not self.bytes


def uses(doc: Document) -> dict[int, str]:
    """What each accessor of a file is for, by the name the format gives it."""
    found: dict[int, str] = {}
    for mesh in doc.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            for name, index in primitive.get("attributes", {}).items():
                found.setdefault(int(index), str(name))
            if "indices" in primitive:
                found.setdefault(int(primitive["indices"]), INDICES)
            for target in primitive.get("targets", []):
                for name, index in target.items():
                    found.setdefault(int(index), f"morph target {name}")
    for skin in doc.get("skins", []):
        if "inverseBindMatrices" in skin:
            found.setdefault(int(skin["inverseBindMatrices"]), BIND)
    for animation in doc.get("animations", []):
        for sampler in animation.get("samplers", []):
            found.setdefault(int(sampler["input"]), TIMES)
            found.setdefault(int(sampler["output"]), VALUES)
    return found


@dataclass(frozen=True)
class Span:
    """The bytes of one accessor or one picture."""

    start: int
    end: int
    use: str
    step: int  # bytes from one element to the next, 0 for a picture
    size: int  # bytes of one number
    numbers: int  # numbers in one element
    read: str  # how struct reads one number, "" for a picture

    def element(self, at: int) -> int | None:
        """Which number of the span a byte belongs to, or None if it lies between interleaved elements."""
        if not self.step:
            return at - self.start
        element, within = divmod(at - self.start, self.step)
        if within >= self.size * self.numbers:
            return None
        return element * self.numbers + within // self.size

    def number(self, block: bytes, index: int) -> float:
        element, part = divmod(index, self.numbers)
        return float(struct.unpack_from("<" + self.read, block, self.start + element * self.step + part * self.size)[0])


def spans(doc: Document) -> list[Span]:
    """Every stretch of the block that a statement describes, in the order they lie."""
    views = doc.get("bufferViews", [])
    named = uses(doc)
    found: list[Span] = []
    for index, accessor in enumerate(doc.get("accessors", [])):
        if "bufferView" not in accessor or not int(accessor.get("count", 0)):
            continue
        view = views[int(accessor["bufferView"])]
        size, numbers = WIDTH[int(accessor["componentType"])], NUMBERS[str(accessor["type"])]
        step = int(view.get("byteStride", 0)) or size * numbers
        start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
        end = start + (int(accessor["count"]) - 1) * step + size * numbers
        found.append(Span(start, end, named.get(index, "an accessor nothing uses"), step, size, numbers, READ[int(accessor["componentType"])]))
    for image in doc.get("images", []):
        if "bufferView" in image:
            view = views[int(image["bufferView"])]
            start = int(view.get("byteOffset", 0))
            found.append(Span(start, start + int(view["byteLength"]), PICTURE, 0, 1, 1, ""))
    return sorted(found, key=lambda span: (span.start, span.end))


def differing(block: bytes, other: bytes) -> list[int]:
    """The places where two blocks of one length differ."""
    found: list[int] = []
    for start in range(0, len(block), BLOCK):
        mine, theirs = block[start : start + BLOCK], other[start : start + BLOCK]
        if mine != theirs:
            found.extend(start + at for at, (a, b) in enumerate(zip(mine, theirs, strict=True)) if a != b)
    return found


def apart(doc: Document, block: bytes, other: Document, other_block: bytes) -> Apart:
    """Where two files differ. The differing bytes are named by the first file's statements."""
    statements, lengths = doc == other, len(block) == len(other_block)
    if not lengths:
        return Apart(statements, lengths, 0, {})
    places = differing(block, other_block)
    laid = spans(doc)
    starts = [span.start for span in laid]
    # A byte may lie in more than one accessor's stretch where views are interleaved. It belongs to the one whose number it is part of.
    hit: dict[tuple[int, int], None] = {}
    loose = 0
    for place in places:
        at = bisect.bisect_right(starts, place) - 1
        while at >= 0:
            span = laid[at]
            index = span.element(place) if place < span.end else None
            if index is not None:
                hit[(at, index)] = None
                break
            at -= 1
        else:
            loose += 1
    by_use: dict[str, Use] = {}
    for at, index in hit:
        span = laid[at]
        gap = abs(span.number(block, index) - span.number(other_block, index)) if span.read else 0.0
        was = by_use.get(span.use, Use(0, 0.0))
        by_use[span.use] = Use(was.values + 1, max(was.largest, gap))
    if loose:
        by_use[ELSEWHERE] = Use(loose, 0.0)
    return Apart(statements, lengths, len(places), dict(sorted(by_use.items())), tuple(sorted((laid[at].start, index) for at, index in hit)))


def worded(use: str, what: Use) -> str:
    """What differs in one use, in words."""
    if use == PICTURE:
        return f"{what.values} bytes of {PICTURE}"
    if use == ELSEWHERE:
        return f"{what.values} {ELSEWHERE}"
    return f"{what.values} of the numbers of {use}"


def told(found: Apart) -> str:
    """Where two files differ, in words."""
    if found.same:
        return "the same, byte for byte"
    said = []
    if not found.statements:
        said.append("their statements")
    if not found.lengths:
        said.append("the length of their bytes")
    for use, what in found.by_use.items():
        said.append(worded(use, what) + (f", by {what.largest:.3g} at most" if use not in (PICTURE, ELSEWHERE) else ""))
    return "apart in " + "; ".join(said)


def beyond(found: Apart, allowed: Mapping[str, float]) -> str:
    """What differs between two files that is not allowed, or nothing.

    `allowed` gives, for a use, the largest difference a number of that
    use may have. A use it does not name may not differ at all, and
    neither may the statements or the length.
    """
    if not found.statements:
        return "their statements differ"
    if not found.lengths:
        return "their bytes are not of one length"
    for use, what in found.by_use.items():
        if use not in allowed:
            return f"{worded(use, what)} differ"
        if what.largest > allowed[use]:
            return f"a number of {use} differs by {what.largest:.3g}, and {allowed[use]:.3g} is allowed"
    return ""


@dataclass(frozen=True)
class Tally:
    """Many files that should be one, each set beside the first of them."""

    files: int  # how many there are, the first included
    distinct: int  # how many different files they are
    as_the_first: int  # how many are the first, byte for byte, itself included
    unlike: int  # how many state other things than the first or are of another length
    uses: tuple[str, ...]  # what the bytes that differ from the first are for
    numbers: tuple[int, ...]  # in each file after the first, how many numbers differ from it
    places: int  # how many different numbers differ from the first in any file
    largest: float  # the largest difference between two such numbers

    def told(self) -> dict[str, Any]:
        """The tally as it is saved."""
        after = self.numbers
        return {
            "files": self.files, "different_files": self.distinct, "as_the_first": self.as_the_first,
            "stating_other_things_or_of_another_length": self.unlike, "what_differs": list(self.uses),
            "numbers_that_differ_from_the_first": {"fewest": min(after, default=0), "middle": float(statistics.median(after)) if after else 0.0, "most": max(after, default=0)},
            "different_numbers_that_differ_in_any": self.places, "largest_difference": self.largest,
        }  # fmt: skip


def tally(files: Sequence[tuple[Document, bytes]]) -> Tally:
    """Set every file after the first beside the first."""
    doc, block = files[0]
    found = [apart(doc, block, other, other_block) for other, other_block in files[1:]]
    kinds = {hashlib.sha256(json.dumps(one, sort_keys=True).encode() + one_block).digest() for one, one_block in files}
    where = {place for one in found for place in one.where}
    return Tally(
        files=len(files), distinct=len(kinds), as_the_first=1 + sum(one.same for one in found),
        unlike=sum(not (one.statements and one.lengths) for one in found),
        uses=tuple(sorted({use for one in found for use in one.by_use})),
        numbers=tuple(one.numbers for one in found), places=len(where),
        largest=max((use.largest for one in found for use in one.by_use.values()), default=0.0),
    )  # fmt: skip
