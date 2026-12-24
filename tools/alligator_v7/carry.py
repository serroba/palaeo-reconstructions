"""Carry a muscle belly with the femur and keep it clear of bone (mm).

V5 moved a belly's sections by the displacement of the muscle's insertion.
The femur also turns, so at a walking height the belly's end arrived inside
the bone it attaches to and V5 stopped. Here the belly's end rides rigidly
with the femur, the sections between it and the tail follow in proportion,
and any section left too close to bone is pushed sideways before its
outline is trimmed. The trimming and the volume step follow V5's `reshape`.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "alligator_v6")]
import motion

v5 = motion.v5
N = v5.N
# V5's values: where along the body the sections stop following the femur,
# and the gap kept from sampled bone and from the neighbouring muscle.
REACH = {True: 1.0, False: 21.0}
MARGIN = 1.22
# A section may be squeezed on one side to this share of its outline before
# its centre is moved away from the bone instead.
FLOOR = 0.5


def carried(v, f, short, turn, shift, tree, target):
    """Sections of one belly for a femur moved by `turn` and `shift`.

    Returns the vertices and how far any section's centre was pushed.
    """
    ring = v.reshape(-1, N, 3)
    rest = ring.mean(1)
    x = rest[:, 0]
    reach = REACH[short]
    blend = np.clip((reach - x) / (reach - x[0]), 0, 1)
    delta = turn @ rest[0] + shift - rest[0]
    centre = rest.copy()
    centre[:, 0] += delta[0] * blend
    centre[:, 1:] += delta[1:] * (blend**1.6)[:, None]
    diff = ring - rest[:, None, :]
    radius = np.linalg.norm(diff, axis=2)
    rays = diff / radius[:, :, None]
    length = np.gradient(centre[:, 0]) / np.gradient(x)
    if length.min() <= 0.4:
        raise ValueError(("sections crowd together", short, float(length.min())))
    desired = radius / np.sqrt(gaussian_filter1d(length, 1.3))[:, None]
    active = x < reach + 3
    start = centre[active].copy()
    best, since = np.inf, 0
    for _ in range(200):
        cap = v5.limit_radii(centre[active], rays[active], tree, MARGIN)
        lack = np.clip(FLOOR * desired[active] - cap, 0, None)
        # Stop once every section has room, or when pushing no longer helps.
        since = 0 if lack.max() < best - 1e-3 else since + 1
        best = min(best, lack.max())
        if not lack.any() or since == 25:
            break
        push = -(lack[:, :, None] * rays[active]).sum(1)
        push /= (lack > 0).sum(1).clip(1)[:, None]
        centre[active] += 0.7 * gaussian_filter1d(push, 0.8, axis=0, mode="nearest")
    pushed = float(np.linalg.norm(centre[active] - start, axis=1).max())
    cap = np.full_like(radius, 60.0)
    cap[active] = v5.limit_radii(centre[active], rays[active], tree, MARGIN)
    if cap.min() <= 0:
        raise ValueError(
            ("centre within the margin of bone", short, centre[cap.min(1).argmin()])
        )
    weight = np.clip((reach + 4 - x) / 8, 0, 1)[:, None]

    def build(scale):
        wanted = desired * (1 + (scale - 1) * weight)
        frac = np.minimum(1.0, cap / wanted)
        for width in (1.25, 0.9):
            frac = np.minimum(
                frac, gaussian_filter(frac, (width, 1.0), mode=("nearest", "wrap"))
            )
        frac = np.minimum(
            frac + 0.014, gaussian_filter(frac, (0.62, 0.6), mode=("nearest", "wrap"))
        )
        return (centre[:, None, :] + rays * (wanted * frac)[:, :, None]).reshape(-1, 3)

    # Secant steps on the one free number, the growth of the free sections.
    a, out = 1.0, build(1.0)
    ea = target / v5.volume(out, f) - 1
    b = 1 + ea * (0.65 if short else 2.25)
    for _ in range(40):
        if abs(ea) < 8e-7:
            break
        trial = build(b)
        eb = target / v5.volume(trial, f) - 1
        step = -eb * (b - a) / (eb - ea) if eb != ea else 0.0
        a, ea, out = b, eb, trial
        b = b + float(np.clip(step, -0.5, 0.5))
    if abs(ea) >= 8e-7:
        raise ValueError(("volume not recovered", short, ea))
    return out, pushed


def tendon(old, start, end):
    """A link's tube laid straight from `start` to `end`, keeping its girth.

    `old` is the link as V4 stored it: one vertex, rings of twelve, one
    vertex. The new tube has the same rings at the same fractions.
    """
    rings = old[1:-1].reshape(-1, 12, 3)
    mid = rings.mean(1)
    girth = np.linalg.norm(rings - mid[:, None], axis=2).mean(1)
    path = np.r_[[old[0]], mid, [old[-1]]]
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    share = (run / run[-1])[1:-1]
    axis = (end - start) / np.linalg.norm(end - start)
    side = np.cross(axis, [0.0, 0, 1])
    side /= np.linalg.norm(side)
    up = np.cross(axis, side)
    angle = np.arange(12) * (2 * np.pi / 12)
    circle = np.cos(angle)[:, None] * side + np.sin(angle)[:, None] * up
    tube = (
        start
        + share[:, None, None] * (end - start)
        + girth[:, None, None] * circle[None]
    )
    return np.r_[[start], tube.reshape(-1, 3), [end]]


def normal_at(vertices, faces, vertex):
    """Outward normal of a bone's surface at one of its vertices."""
    a, b, c = vertices[faces[(faces == vertex).any(1)]].transpose(1, 0, 2)
    n = np.cross(b - a, c - a).sum(0)
    return n / np.linalg.norm(n)



def follow(link, start, end, power=1):
    """Move a link's two ends to their hosts and ease the rings between.

    A higher `power` keeps the belly end's movement near that end, so the
    part laid clear of bone stays where it was laid.
    """
    rings = (len(link) - 2) // 12
    w = np.r_[1, np.repeat(np.linspace(1, 0, rings + 2)[1:-1], 12), 0][:, None]
    return link + w**power * (start - link[0]) + (1 - w) * (end - link[-1])
