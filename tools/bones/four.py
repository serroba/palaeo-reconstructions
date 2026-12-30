"""An animal on four legs, each told only by where its foot goes from its near joint: when each foot is down, and how far a shoulder must move for a planted hand to stay where it is.

A body goes ahead at an even pace. While a foot is down it stays where it was
put, so its near joint and it come apart as fast as the body goes. If the
joints of the limb do not do all of that, the near joint itself must move in
the body: ahead of its middle place when the foot is set down, and behind it
when the foot is lifted. That is its slide.

Everything is ahead, up and to the right. It knows of no animal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .few import eased
from .simm import Array


@dataclass(frozen=True)
class Gait:
    """How far the body goes in a whole stride, what share of it each foot is down, and how long after a back foot the front one of the same side comes down, as a share of the stride."""

    stride: float
    back: float
    front: float
    after: float

    def starts(self, front: bool, left: bool) -> float:
        """When in the stride a foot comes down. The right back one does so at nought, and a left foot half a stride after the right."""
        return ((self.after if front else 0.0) + (0.5 if left else 0.0)) % 1.0


def through(at: float, starts: float, down: float) -> tuple[bool, float, float]:
    """Whether a foot is down at a time told in strides, how far it is through its time down or in the air, and when it last came down."""
    since = (at - starts) % 1.0
    if since < down:
        return True, since / down, at - since
    return False, (since - down) / (1.0 - down), at - since


def along(path: Array, share: float) -> Array:
    """A place on a path told at even moments."""
    at = share * (len(path) - 1)
    k = min(int(at), len(path) - 2)
    out: Array = path[k] + (at - k) * (path[k + 1] - path[k])
    return out


def slides(back: Array, going: float) -> Array:
    """How far ahead of its middle place a near joint is at each moment its foot is down, by how far behind it the foot has got and how far the body goes in that time."""
    out: Array = back - np.linspace(0.0, going, len(back))
    return out - 0.5 * (out.max() + out.min())


def done(back: Array, going: float) -> float:
    """What share of the body's way over a planted foot the limb's own joints make."""
    return float((back[-1] - back[0]) / going)


def flown(first: Array, last: Array, share: float, lift: float) -> Array:
    """Where a foot in the air is, from where it was lifted to where it comes down: slow at both ends, and up by one round-topped way."""
    out: Array = first + eased(share) * (last - first)
    out[1] += lift * np.sin(np.pi * share)
    return out
