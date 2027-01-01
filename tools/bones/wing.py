"""Close a limb on the hinges it has, and lay it on a body as one in a picture lies.

**The limb.** It is a row of three bones with four places: the joint it hangs
by, its two hinges and its tip. The two hinges are read off the row itself, as
it lay: each stands square to the two bones that meet there. So the limb can be
closed with nothing chosen but how far, and a last bone that lay out of the
plane of the first two goes on lying out of it as it must.

**The picture.** An animal seen from its side, perhaps turned a little towards
whoever looks, shows each bone by how far it goes across and up. What is
counted is how far the dots of the picture are from where the limb would show
them, in the limb's own millimetres.

**The body.** A body given in cubes has a distance at every place: more than
nothing outside it, less inside. A limb lies on it when its own skin is
neither held off it nor pressed into it, which is told by the few of its
corners that go the furthest in.

It knows of no animal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial.transform import Rotation

from .simm import Array

Flags = NDArray[np.bool_]


def unit(way: Array) -> Array:
    """A way made one long."""
    long = float(np.linalg.norm(way))
    if long < 1e-9:
        raise ValueError("no way at all")
    out: Array = way / long
    return out


def angle(one: Array, other: Array) -> float:
    """How many degrees are between two ways."""
    return float(np.degrees(np.arccos(np.clip(unit(one) @ unit(other), -1.0, 1.0))))


def about(point: Array, turn: Array) -> Array:
    """The matrix that turns everything about a point."""
    out = np.eye(4)
    out[:3, :3] = turn
    out[:3, 3] = point - turn @ point
    return out


def bends(joints: Array) -> tuple[float, float]:
    """How far each hinge of a row of four places is open, in degrees: nothing when it is shut, 180 when it is straight."""
    first, second, third, last = joints
    return angle(first - second, third - second), angle(second - third, last - third)


def hinges(joints: Array) -> tuple[Array, Array]:
    """The ways the two hinges stand, each such that a turn about it by more than nothing opens it."""
    first, second, third, last = joints
    return unit(np.cross(first - second, third - second)), unit(np.cross(second - third, last - third))


def out_of_plane(joints: Array) -> float:
    """How many degrees the last bone is turned out of the plane of the first two, about the line of the middle one from its first hinge to its second: nothing for a row that folds flat, as a letter Z does."""
    first, second, third, last = joints
    along = unit(third - second)
    across = np.cross(unit(np.cross(first - second, along)), along)
    aside = np.cross(along, across)
    hand = last - third
    return float(np.degrees(np.arctan2(hand @ aside, hand @ across)))


def closed(joints: Array, to: tuple[float, float]) -> Array:
    """The matrices of the three bones when the first stays and the two hinges are opened to so many degrees."""
    was = bends(joints)
    one, two = hinges(joints)
    middle = about(joints[1], Rotation.from_rotvec(one * np.radians(to[0] - was[0])).as_matrix())
    last = middle @ about(joints[2], Rotation.from_rotvec(two * np.radians(to[1] - was[1])).as_matrix())
    return np.stack([np.eye(4), middle, last])


def posed(joints: Array, turn: Array, to: tuple[float, float]) -> Array:
    """The same with the whole limb turned about the joint it hangs by. `turn` is a way that is as long as the turn is large, in radians."""
    out: Array = about(joints[0], Rotation.from_rotvec(turn).as_matrix()) @ closed(joints, to)
    return out


def carried(points: Array, matrix: Array) -> Array:
    """Places moved by one matrix."""
    out: Array = points @ matrix[:3, :3].T + matrix[:3, 3]
    return out


def placed(joints: Array, matrices: Array) -> Array:
    """Where the four places of a row go."""
    return np.array([carried(joints[n][None], matrices[max(n - 1, 0)])[0] for n in range(4)])


def between(joints: Array, turn: Array, to: tuple[float, float], share: float) -> Array:
    """The matrices when so much of the way from how the limb lay to how it is laid is gone."""
    was = bends(joints)
    return posed(joints, turn * share, (was[0] + share * (to[0] - was[0]), was[1] + share * (to[1] - was[1])))


def shown(ways: Array, turned: float) -> Array:
    """How far some ways go across a picture and up it, when an animal seen from its right is turned so many degrees towards whoever looks. Each way is told ahead, up and to the animal's right. Across is towards its head."""
    c, s = np.cos(np.radians(turned)), np.sin(np.radians(turned))
    return np.stack([ways[..., 0] * c - ways[..., 2] * s, ways[..., 1]], axis=-1)


def slope(way: Array) -> float:
    """How steeply a way goes up, seen square from the side, in degrees: less than nothing if it goes down. It is no matter whether it goes ahead or back."""
    return float(np.degrees(np.arctan2(way[1], abs(way[0]))))


@dataclass(frozen=True)
class Field:
    """How far from a body every cube round it is: where the first cube's middle is, the cubes' side, and the distances, less than nothing inside."""

    low: Array
    cell: float
    far: Array

    @classmethod
    def of(cls, body: Flags, low: Array, cell: float, room: int) -> Field:
        """The distances to a body in cubes, with so many empty cubes kept round it."""
        if not body.any():
            raise ValueError("there is no body to be near to")
        at = np.argwhere(body)
        first, last = np.maximum(at.min(axis=0) - room, 0), np.minimum(at.max(axis=0) + room + 1, body.shape)
        box = body[tuple(slice(a, b) for a, b in zip(first, last, strict=True))]
        # The cubes' middles on both sides of the skin are half a cube from it.
        return cls(low + cell * first, cell, cell * (np.where(box, 0.5, -0.5) + distance_transform_edt(~box) - distance_transform_edt(box)))

    def at(self, points: Array) -> Array:
        """How far each place is from the body. A place out of the cubes has the distance of the nearest of them."""
        out: Array = map_coordinates(self.far, ((points - self.low) / self.cell).T, order=1, mode="nearest")
        return out

    def rests(self, points: Array, most: float) -> float:
        """How far the corners that go in the furthest are from the body, when so many in a hundred are let go further."""
        return float(np.percentile(self.at(points), most))
