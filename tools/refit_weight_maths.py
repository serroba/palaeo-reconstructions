"""The arithmetic of sharing a skin's bone weights across a fold that a pose makes.

A rig moves each point of a skin by the bones that hold it, each bone
counted by the point's weight for it: the point goes where each bone
would take it, and the places are mixed by the weights. That is linear
blend skinning, and `blended` is it. The inner face of a thigh and the
belly beside it are two sheets of one skin a hand apart, and different
bones hold them. When the thigh swings, its bone takes one sheet and
leaves the other, and one goes through the other.
`tools/rex_weights.py` finds where a clip does that and shares the
weights there. This is what it works out. No Blender in it.

The rule is the sixth refit's, one step earlier. That refit moved the
skin near a fold as the space round it was moved, by giving each point
the mean of the moves of all the skin near it. Here each point takes the
mean of the weights of all the skin near it, whichever sheet that skin is
of, so the rig itself moves the skin there as it moves the space round
it. Two points with the same weights are moved by one and the same
mixture of the bones. Short of bones turned half a circle against each
other, that mixture turns and stretches what lay between the two points
and does not fold it, so the one cannot pass through the other. Two
sheets that lie side by side take nearly the same weights, and stay side
by side in every pose, not only in the one the weights were shared for.
`shared` is that mean, `refit_fold_maths.parted` with weights in place
of moves.

It has a price that the sixth refit's did not. A point whose weights are
mixed goes less far than either bone would take it, so the skin at a
shared fold lies nearer the joint than it did: a fold bent a right angle
with its weights shared half and half is about seven tenths as far from
the joint. The reach of the mean must still be several times the
distance between the sheets, and a longer one shares the weights of skin
that was never part of the fold.

A limb has a bone inside it that its skin must go on covering, and a
sheet that is left behind its bone uncovers it. `shared` can be told
which skin leads. That skin keeps its own weights, and only the skin
beside it takes a mean: of the leading skin's weights alone, so that the
body's sheet goes with the limb, or of both sheets', so that it goes
part of the way.

A point of the artist's skin is held by four bones at most, which is
also what a glTF file carries in one set of weights. A mean has more.
`limited` keeps each point's largest few and makes them add up to one
again.

Not every crossing is such a fold. A knee drawn up into the flank is two
parts of the body that lie most of a metre apart at rest and are brought
together by the pose. Sharing their weights would tie the knee to the
flank in every pose. `against` says which crossing pairs lie between a
limb and the body, and `gap` how far apart their two triangles lie at
rest, which tells a fold from such a meeting. `handed` is how much of
each point's weight went to other bones.

Whether the bones stay inside the skin is asked of each corner of a
published hull by rays sent from it, which count the skin they leave
through less the skin they enter through. A ray starts again a
hundredth of a millimetre past each sheet it meets. For a skin that
stands far from the origin that is too little to clear the sheet in
single precision: the ray meets the same triangle again, miscounts, and
calls a corner that lies deep inside the animal outside it. `wound` is
the count with no ray in it, in double precision:
the winding number of the skin about a point (Jacobson, Kavan and
Sorkine-Hornung 2013), which is the angles that its triangles fill as
seen from the point, added up. It is one inside a closed skin, two where
the skin holds a place twice and nothing outside.

Every skin here but the one `wound` is given has one point for each
place: points that lie in one place are counted as one first, by
`refit_wrap_maths.welded`.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from refit_fold_maths import mean_move, nearest, parted
from refit_wrap_maths import beside

Array = npt.NDArray[np.float64]
Faces = npt.NDArray[np.int64]
Pairs = npt.NDArray[np.int64]
Marked = npt.NDArray[np.bool_]


def against(pairs: Pairs, owner: Faces, names: Sequence[str], limbs: Sequence[str], body: Sequence[str]) -> Marked:
    """Which crossing pairs have one triangle on a limb and the other on the body.

    `owner` is the part of the body each triangle is of, as a place in
    `names`. A name is a part, or a part and its side: `thigh L` is of
    the limb `thigh`. A pair between two limbs, between two parts of the
    body or within one part is not marked.
    """
    kind = np.zeros(len(names), dtype=np.int64)
    for at, name in enumerate(names):
        part = name.rsplit(" ", 1)[0] if name.endswith((" L", " R")) else name
        kind[at] = 1 if part in limbs else 2 if part in body else 0
    if not len(pairs):
        return np.zeros(0, dtype=bool)
    found = kind[owner[np.asarray(pairs, dtype=np.int64)]]
    marked: Marked = found[:, 0] * found[:, 1] == 2
    return marked


def gap(points: Array, faces: Faces, pairs: Pairs) -> Array:
    """How far apart the two triangles of each pair lie in a skin: the least distance from a corner of one to a corner of the other."""
    if not len(pairs):
        return np.zeros(0)
    found = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    one, other = points[faces[found[:, 0]]], points[faces[found[:, 1]]]
    out: Array = np.linalg.norm(one[:, :, None, :] - other[:, None, :, :], axis=3).min(axis=(1, 2))
    return out


def limited(weights: Array, most: int) -> Array:
    """Each point's weights with only its largest `most` kept, made to add up to one again.

    Of two equal weights the one for the earlier bone is kept. A point
    that no bone holds is left with none.
    """
    if most < 1:
        raise ValueError("a point must be left at least one bone")
    if (np.asarray(weights) < 0).any():
        raise ValueError("a weight cannot be less than nothing")
    kept: Array = np.array(weights, dtype=np.float64)
    if kept.shape[1] > most:
        dropped = np.argsort(-kept, axis=1, kind="stable")[:, most:]
        np.put_along_axis(kept, dropped, 0.0, axis=1)
    total = kept.sum(axis=1, keepdims=True)
    out: Array = np.divide(kept, total, out=np.zeros_like(kept), where=total > 0)
    return out


def shared(
    points: Array,
    weights: Array,
    area: Array,
    seeds: Marked,
    reach: float | Array,
    full: float,
    fade: float,
    leads: Marked | None = None,
    alone: bool = True,
) -> tuple[Array, Array]:
    """A skin's weights with those near its seeds shared through space, and how much of the mean each point takes.

    `points` is the skin at rest and `weights` has a row for each point
    and a column for each bone. A point within `full` of a seed takes
    the mean of the weights of all the skin within `reach` of it, each
    point counted by the `area` it stands for and by how near it lies. A
    point beyond `fade` keeps its own, and between them a point takes
    part of each. `reach` is one length or a length for each point. The
    rows still add up to what they added up to.

    `leads` marks skin that keeps its own weights, a limb's. Only the
    other skin then takes a mean. With `alone` the mean is of the leading
    skin's weights alone, and a point with no leading skin within its
    reach keeps its own. Without, the mean is of all the skin's, as it is
    when no skin leads.
    """
    if leads is None:
        change, share = parted(points, weights, area, seeds, reach, full, fade)
        out: Array = weights + change
    else:
        if not 0 <= full < fade:
            raise ValueError("the share must fall from all to none over some length")
        out = np.array(weights, dtype=np.float64)
        share = np.zeros(len(points))
        if not seeds.any() or not leads.any():
            return out, share
        each: Array = np.broadcast_to(np.asarray(reach, dtype=np.float64), (len(points),))
        share = beside(np.maximum(nearest(points, points[seeds]) - full, 0.0), fade - full)
        share[leads] = 0.0
        if alone:
            # A mean of the leading skin's weights needs some of that skin within reach.
            share[nearest(points, points[leads]) >= each] = 0.0
        some = np.flatnonzero(share > 0)
        if len(some):
            out[some] += share[some, None] * (mean_move(points, out, area * leads if alone else area, reach, some) - out[some])
    # A mean of weights is never less than nothing, but the sum that makes it can end a hair below.
    out[out < 0] = 0.0
    return out, share


def wound(points: Array, faces: Faces, about: Array) -> Array:
    """How many times a closed skin goes round each of some places: its winding number about them.

    `faces` are the skin's triangles, their corners in order as seen from
    outside. A triangle fills an angle as seen from a place, counted as
    more than nothing where the place is behind it and less where it is
    in front. The angles of a closed skin add up to a whole number of
    full spheres: one for a place inside, none for a place outside, two
    where two parts of the skin both hold it, and less than none where
    the skin is inside out. A place on the skin itself has no such
    number.
    """
    out: Array = np.zeros(len(about))
    for at, place in enumerate(np.asarray(about, dtype=np.float64)):
        a, b, c = (points[faces[:, corner]] - place for corner in range(3))
        far_a, far_b, far_c = (np.linalg.norm(one, axis=1) for one in (a, b, c))
        over = np.einsum("ij,ij->i", a, np.cross(b, c))
        under = far_a * far_b * far_c + (a * b).sum(axis=1) * far_c + (b * c).sum(axis=1) * far_a + (c * a).sum(axis=1) * far_b
        out[at] = float(np.arctan2(over, under).sum()) / (2 * np.pi)
    return out


def handed(before: Array, after: Array) -> Array:
    """How much of each point's weight is held by other bones than held it before, from nothing to all."""
    out: Array = np.abs(np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64)).sum(axis=1) / 2
    return out


def blended(points: Array, weights: Array, turns: Array) -> Array:
    """Where a rig takes each point: where each bone would take it, mixed by the point's weights.

    `turns` has for each bone the three rows of the matrix that takes a
    point from where it lies at rest to where the bone has it now. The
    weights of a point are counted as shares of their sum, as Blender
    counts them. A point that no bone holds stays where it is.
    """
    if turns.ndim != 3 or turns.shape[1] < 3 or turns.shape[2] != 4 or len(turns) != weights.shape[1]:
        raise ValueError("there must be a matrix of three rows and four columns for each bone")
    total = weights.sum(axis=1, keepdims=True)
    part: Array = np.divide(weights, total, out=np.zeros_like(weights, dtype=np.float64), where=total > 0)
    out: Array = points * (total <= 0)
    for at in np.flatnonzero(part.any(axis=0)):
        out += part[:, at : at + 1] * (points @ turns[at, :3, :3].T + turns[at, :3, 3])
    return out
