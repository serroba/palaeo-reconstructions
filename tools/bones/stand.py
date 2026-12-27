"""Stand a jointed model on planted feet: find the coordinates that keep chosen segments where they are planted.

A joint file says where every segment lies once its coordinates are given.
Standing asks the question the other way round. One segment, the pelvis, is
put somewhere; others, the ground under each foot, must stay where they are
planted; and the coordinates between are what is looked for. Each may only
take a value inside the range the file's authors gave it.

This is inverse kinematics as musculoskeletal modelling poses it: a
least-squares problem over the model's own coordinates. Points fixed in the
planted segment stand in for markers, and the distances between where the
coordinates put them and where they are planted are what is made small.
`plant` does it in two steps, each with a solver that already exists:

- **reach**: SciPy's `least_squares`, a trust-region-reflective method that
  keeps every coordinate inside its range, brings the marks to their places
  from several starts. If none gets there, the segment is not held, and the
  answer says how far off it stayed. That is a search that found nothing,
  not a proof that nothing is there;
- **choose**: a leg has more coordinates than a planted foot fixes, so many
  poses hold it. SciPy's SLSQP then moves among them to one that departs
  least from a pose to lean toward, each coordinate's departure counted as a
  share of its range. Which pose to lean toward is the caller's choice and
  not anatomy. The pose found is the least of those near where the reach
  ended: a leg can fold more than one way, and each way has a least of its
  own. Asked to look `wide`, `plant` chooses from every start that reached
  and keeps the least of what it found.

`farthest` walks the moved segment along a path until the feet can no longer
be held and says where that was. `flood` does the same over a grid of
places, outward from one where they are held.

Each planted segment is solved by itself, from the coordinates of the joints
between it and the moved segment. Two planted segments that share a
coordinate are refused and not approximated.

SciPy is brought in only where it is used. Blender's own Python has NumPy
and no SciPy, and the tool that plays a pose there needs this module's
measures, `moved` and `apart`, and not its solvers.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import radians

import numpy as np

from . import simm
from .simm import Array

# How far from a planted segment's origin its marks stand along each of its axes, in the model's units.
REACH = 0.5
MARKS: Array = np.array([[0.0, 0.0, 0.0], [REACH, 0.0, 0.0], [0.0, REACH, 0.0], [0.0, 0.0, REACH]])
# How far a mark may stay from its place for its segment to count as held, in the model's units.
HELD = 1e-6
# How near an end of its range a coordinate counts as at it, in degrees.
AT_END = 1e-3
# How many made-up starts the reach is tried from after the given ones.
TRIES = 4
# The cells beside a cell of a grid: the four at its sides, then the four at its corners.
BESIDE = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))

# How many times the reach may ask where the marks are before it stops.
ASKS = 120
# How many times the choosing solver is begun again from where it stopped before a pose counts as not chosen.
ROUNDS = 3
# How fast one of the six numbers of a foot's place has to change with some coordinate to count as saying anything.
SAYS = 1e-9

Link = tuple[simm.Joint, bool]
Cell = tuple[int, int]
# Something to make least in place of the departure from a pose: given coordinates, its value and how fast it changes with each, per degree.
Aim = Callable[[Mapping[str, float]], tuple[float, Mapping[str, float]]]


@dataclass(frozen=True)
class Held:
    """What standing came to: the coordinates found, and whether they hold what was planted."""

    values: dict[str, float]
    # The farthest any mark of any planted segment stays from its place.
    off: float
    held: bool
    # Whether the pose departs least from the pose leant toward of the poses near it, and is not only one that holds.
    least: bool
    # How far the pose departs from the pose leant toward: the sum of squared shares of range.
    departs: float
    # The coordinates that sit at an end of their range.
    ends: tuple[str, ...]


def chain(model: simm.Model, root: str, end: str) -> tuple[Link, ...]:
    """The joints from one segment to another, each with whether it is walked the way it is written."""
    for name in (root, end):
        if name not in model.segments:
            raise ValueError(f"{name} is no segment of this model")
    came: dict[str, tuple[str, simm.Joint, bool] | None] = {root: None}
    waiting = [root]
    while waiting:
        here = waiting.pop(0)
        for joint in model.joints:
            if joint.parent == here and joint.child not in came:
                came[joint.child] = (here, joint, True)
                waiting.append(joint.child)
            elif joint.child == here and joint.parent not in came:
                came[joint.parent] = (here, joint, False)
                waiting.append(joint.parent)
    if end not in came:
        raise ValueError(f"no joint reaches {end} from {root}")
    links: list[Link] = []
    step = came[end]
    while step is not None:
        before, joint, forward = step
        links.append((joint, forward))
        step = came[before]
    return tuple(reversed(links))


def through(model: simm.Model, links: Sequence[Link], values: Mapping[str, float]) -> Array:
    """The matrix from the last segment's frame to the first's, across the joints between."""
    out = np.eye(4)
    for joint, forward in links:
        step = simm.across(model, joint, values)
        out = out @ (step if forward else np.linalg.inv(step))
    return out


def rate(model: simm.Model, one: simm.Move) -> float:
    """How fast a move changes with its coordinate: the slope of the straight line it is read from."""
    if one.function is None or one.coordinate is None:
        return 0.0
    return simm.value(model, one, {one.coordinate: 1.0}) - simm.value(model, one, {one.coordinate: 0.0})


def spin(axis: tuple[float, float, float]) -> Array:
    """What a turn about an axis is multiplied by to give how fast it changes with its angle, in radians."""
    unit = np.array(axis, dtype=np.float64)
    x, y, z = (float(part) for part in unit / np.linalg.norm(unit))
    out = np.zeros((4, 4))
    out[:3, :3] = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]
    return out


def running(pieces: Sequence[tuple[Array, Mapping[str, Array]]]) -> Iterator[tuple[Array, dict[str, Array]]]:
    """The product of matrices so far, and how fast it changes with each coordinate, after each matrix in turn."""
    total = np.eye(4)
    slopes: dict[str, Array] = {}
    for piece, change in pieces:
        slopes = {name: slope @ piece for name, slope in slopes.items()}
        for name, grown in change.items():
            slopes[name] = slopes.get(name, np.zeros((4, 4))) + total @ grown
        total = total @ piece
        yield total, slopes


def chained(pieces: Sequence[tuple[Array, Mapping[str, Array]]]) -> tuple[Array, dict[str, Array]]:
    """The product of matrices, and how fast it changes with each coordinate, from each matrix and how fast it does."""
    total = np.eye(4)
    slopes: dict[str, Array] = {}
    for after in running(pieces):
        total, slopes = after
    return total, slopes


def sloped(model: simm.Model, joint: simm.Joint, values: Mapping[str, float]) -> tuple[Array, dict[str, Array]]:
    """A joint's matrix as `simm.across` gives it, and how fast it changes with each coordinate the joint reads, per degree."""
    amounts = {word: simm.value(model, one, values) for word, one in joint.moves.items()}
    pieces: list[tuple[Array, dict[str, Array]]] = []
    for word in joint.order:
        change: dict[str, Array] = {}
        if word == "t":
            piece = simm.shift((amounts["tx"], amounts["ty"], amounts["tz"]))
            for row, slide in enumerate(("tx", "ty", "tz")):
                one = joint.moves[slide]
                if one.coordinate is not None and rate(model, one):
                    change.setdefault(one.coordinate, np.zeros((4, 4)))[row, 3] += rate(model, one)
        else:
            axis = joint.axes[int(word[1]) - 1]
            piece = simm.turn(axis, amounts[word])
            one = joint.moves[word]
            if one.coordinate is not None and rate(model, one):
                change[one.coordinate] = spin(axis) @ piece * (radians(1.0) * rate(model, one))
        pieces.append((piece, change))
    return chained(pieces)


def crossed(model: simm.Model, links: Sequence[Link], values: Mapping[str, float]) -> list[tuple[Array, dict[str, Array]]]:
    """Each joint of a chain as it is walked: its matrix, and how fast that changes with each coordinate it reads, per degree."""
    pieces: list[tuple[Array, dict[str, Array]]] = []
    for joint, forward in links:
        step, change = sloped(model, joint, values)
        if not forward:
            step = np.linalg.inv(step)
            change = {name: -step @ grown @ step for name, grown in change.items()}
        pieces.append((step, change))
    return pieces


def through_sloped(model: simm.Model, links: Sequence[Link], values: Mapping[str, float]) -> tuple[Array, dict[str, Array]]:
    """What `through` gives, and how fast it changes with each coordinate of the chain, per degree."""
    return chained(crossed(model, links, values))


def turned_by(model: simm.Model, links: Sequence[Link]) -> tuple[str, ...]:
    """The coordinates the joints of a chain read, in the order the file lists them."""
    used = {one.coordinate for joint, _ in links for one in joint.moves.values() if one.coordinate is not None}
    return tuple(name for name in model.coordinates if name in used)


def moved(
    rest: Array, by: Sequence[float] = (0.0, 0.0, 0.0), yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, about: Sequence[float] | Array | None = None
) -> Array:
    """A segment shifted from where it rests and turned about its own origin, or about another point of the frame it stands in.

    The turns are in degrees about the axes of the frame it stands in: yaw
    about the second, pitch about the third and roll about the first, applied
    in that order. `about` is where the point turned about lies while the
    segment rests, and the shift moves that point with the segment.
    """
    turn = simm.turn((1.0, 0.0, 0.0), roll) @ simm.turn((0.0, 0.0, 1.0), pitch) @ simm.turn((0.0, 1.0, 0.0), yaw)
    pivot = np.array(rest[:3, 3] if about is None else about, dtype=np.float64)
    out = np.array(rest, dtype=np.float64)
    out[:3, :3] = turn[:3, :3] @ rest[:3, :3]
    out[:3, 3] = pivot + turn[:3, :3] @ (rest[:3, 3] - pivot) + np.array(by, dtype=np.float64)
    return out


def apart(have: Array, want: Array) -> float:
    """The farthest any mark of a segment lies from where the same mark of the planted segment does."""
    return float(np.linalg.norm(simm.moved(MARKS, have) - simm.moved(MARKS, want), axis=1).max())


def six(have: Array, want: Array) -> Array:
    """A segment's distance from its place and its turn from it, as six numbers. Near its place they vanish only there.

    Given how fast `have` changes in place of `have`, with `want`'s place
    taken away by the caller, the same sum gives how fast the six change.
    """
    turn = want[:3, :3].T @ have[:3, :3]
    twist = 0.5 * np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
    out: Array = np.concatenate([have[:3, 3] - want[:3, 3], REACH * twist])
    return out


def departure(model: simm.Model, values: Mapping[str, float], lean: Mapping[str, float] | None = None) -> float:
    """How far coordinates depart from a pose leant toward: the sum of squares of each one's share of its range."""
    toward = lean or {}
    total = 0.0
    for name, at in values.items():
        told = model.coordinates[name]
        if told.high > told.low:
            total += ((at - toward.get(name, told.default)) / (told.high - told.low)) ** 2
    return total


def at_ends(model: simm.Model, values: Mapping[str, float], within: float = AT_END) -> tuple[str, ...]:
    """The coordinates that sit at an end of the range the file gives them, or within so many degrees of one."""
    return tuple(name for name, at in values.items() if min(at - model.coordinates[name].low, model.coordinates[name].high - at) <= within)


def plant(
    model: simm.Model,
    root: str,
    at: Array,
    foot: str,
    where: Array,
    *,
    lean: Mapping[str, float] | None = None,
    start: Mapping[str, float] | None = None,
    pinned: Mapping[str, float] | None = None,
    choose: bool = True,
    wide: bool = False,
    tries: int = TRIES,
    aim: Aim | None = None,
) -> Held:
    """The coordinates between `root`, standing at `at`, and `foot` that keep `foot` at `where`.

    `at` and `where` are matrices to one frame, the one the model stands in.
    `pinned` coordinates keep the values given and are not looked for. The
    reach starts from `start`, then from the pose leant toward, then from
    `tries` made-up poses, and stops at the first that holds unless it is
    to look `wide`.

    Given an `aim`, the choosing step makes that least in place of the
    departure from the pose leant toward, and `least` then says whether
    that search ended. With coordinates pinned, some of the six numbers
    that say a foot is in its place can be zero whatever the others are,
    and SLSQP stops at equalities that say nothing. With an aim those are
    left out. Without one the step is as it was.
    """
    from scipy.optimize import least_squares, minimize

    links = chain(model, root, foot)
    toward = dict(lean or {})
    fixed = {name: float(value) for name, value in (pinned or {}).items()}
    for name in fixed:
        if name not in model.coordinates:
            raise ValueError(f"{name} is no coordinate of this model")
    every = turned_by(model, links)
    # A coordinate with no room to move is one that is pinned where it is.
    fixed.update({name: model.coordinates[name].low for name in every if name not in fixed and model.coordinates[name].high <= model.coordinates[name].low})
    names = [name for name in every if name not in fixed]
    low = np.array([model.coordinates[name].low for name in names])
    high = np.array([model.coordinates[name].high for name in names])
    held_at = {name: fixed[name] for name in every if name in fixed}
    wanted = simm.moved(MARKS, where)
    nowhere = np.array(where, dtype=np.float64)
    nowhere[:3, 3] = 0.0

    def given(q: Array) -> dict[str, float]:
        return {**held_at, **dict(zip(names, (float(v) for v in q), strict=True))}

    def marks(q: Array) -> Array:
        gaps: Array = (simm.moved(MARKS, at @ through(model, links, given(q))) - wanted).ravel()
        return gaps

    def marks_slope(q: Array) -> Array:
        slopes = through_sloped(model, links, given(q))[1]
        columns = []
        for name in names:
            grown = at @ slopes.get(name, np.zeros((4, 4)))
            columns.append((MARKS @ grown[:3, :3].T + grown[:3, 3]).ravel())
        return np.stack(columns, axis=1)

    def answer(q: Array, least: bool) -> Held:
        values = given(np.clip(q, low, high))
        values = {name: values[name] for name in every}
        off = apart(at @ through(model, links, values), where)
        return Held(values, off, off <= HELD, least and off <= HELD, departure(model, values, toward), at_ends(model, {n: values[n] for n in names}))

    if not names:
        return answer(np.zeros(0), True)

    def reach(first: Array) -> tuple[Array, float]:
        found = least_squares(marks, np.clip(first, low, high), jac=marks_slope, bounds=(low, high), method="trf", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=ASKS)
        return np.array(found.x), float(np.linalg.norm(found.fun.reshape(-1, 3), axis=1).max())

    rest = np.array([toward.get(name, model.coordinates[name].default) for name in names])
    starts = []
    if start is not None:
        starts.append(np.array([start.get(name, rest[k]) for k, name in enumerate(names)]))
    starts.append(rest)
    random = np.random.default_rng(len(names) * 1000 + len(links))
    starts.extend(random.uniform(low, high) for _ in range(tries))

    best: Array | None = None
    best_off = np.inf
    reached: list[Array] = []
    for first in starts:
        found, off = reach(first)
        if off < best_off:
            best, best_off = found, off
        if off <= HELD:
            reached.append(found)
            if not (wide and choose):
                break
    assert best is not None
    if not reached or not choose:
        return answer(best, False)

    span = high - low

    asked: dict[bytes, tuple[float, Mapping[str, float]]] = {}

    def aimed(q: Array) -> tuple[float, Mapping[str, float]]:
        """The aim at a pose, kept from one asking to the next: SLSQP asks for the value and for its slope apart."""
        assert aim is not None
        key = np.asarray(q, dtype=np.float64).tobytes()
        if key not in asked:
            asked.clear()
            asked[key] = aim(given(q))
        return asked[key]

    def cost(q: Array) -> float:
        if aim is not None:
            return float(aimed(q)[0])
        return float((((q - rest) / span) ** 2).sum())

    def cost_slope(q: Array) -> Array:
        if aim is not None:
            grows = aimed(q)[1]
            return np.array([grows.get(name, 0.0) for name in names])
        down: Array = 2.0 * (q - rest) / span**2
        return down

    def all_six(q: Array) -> Array:
        return six(at @ through(model, links, given(q)), where)

    def all_six_slope(q: Array) -> Array:
        slopes = through_sloped(model, links, given(q))[1]
        return np.stack([six(at @ slopes.get(name, np.zeros((4, 4))), nowhere) for name in names], axis=1)

    telling = np.arange(6)
    if aim is not None:
        said = np.zeros(6, dtype=bool)
        for first in (*reached, *starts):
            said |= np.abs(all_six_slope(np.clip(first, low, high))).max(axis=1) > SAYS
        telling = np.flatnonzero(said)

    def placed(q: Array) -> Array:
        some: Array = all_six(q)[telling]
        return some

    def placed_slope(q: Array) -> Array:
        some: Array = all_six_slope(q)[telling]
        return some

    def chosen_from(first: Array) -> Array | None:
        """The least departing pose SLSQP finds from one that holds the foot, or None if it does not say it has ended."""
        here = first
        for _ in range(ROUNDS):
            chosen = minimize(
                cost,
                here,
                jac=cost_slope,
                bounds=list(zip(low, high, strict=True)),
                constraints=[{"type": "eq", "fun": placed, "jac": placed_slope}],
                method="SLSQP",
                # A tighter target than this is never met, and SLSQP then runs to its last iteration with the same pose.
                options={"ftol": 1e-12, "maxiter": 200},
            )
            # SLSQP leaves the marks a little off their places. The first solver sets them back, which moves the pose by as little.
            settled, off = reach(np.array(chosen.x))
            if off > HELD or cost(settled) > cost(first) + 1e-9:
                return None
            if chosen.success:
                return settled
            # It can also arrive and go on to its last iteration without saying so. Begun again where it stopped, it then ends at once.
            here = settled
        return None

    least: Array | None = None
    for first in reached:
        settled = chosen_from(first)
        if settled is not None and (least is None or cost(settled) < cost(least)):
            least = settled
    if least is None:
        return answer(reached[0], False)
    return answer(least, True)


def hold(
    model: simm.Model,
    root: str,
    at: Array,
    plants: Mapping[str, Array],
    *,
    lean: Mapping[str, float] | None = None,
    start: Mapping[str, float] | None = None,
    pinned: Mapping[str, float] | None = None,
    choose: bool = True,
    wide: bool = False,
    tries: int = TRIES,
    aims: Mapping[str, Aim] | None = None,
) -> Held:
    """The coordinates that keep every planted segment at its place while `root` stands at `at`.

    Without choosing, the search stops at the first planted segment it cannot
    hold, and the answer then has the coordinates of the segments tried.
    `aims` gives a planted segment something of its own to make least.
    """
    claimed: dict[str, str] = {}
    for foot in plants:
        for name in turned_by(model, chain(model, root, foot)):
            if name in claimed:
                raise ValueError(f"{claimed[name]} and {foot} are both held by {name}, and planted segments are solved one at a time")
            claimed[name] = foot
    found: list[Held] = []
    for foot, where in plants.items():
        found.append(plant(model, root, at, foot, where, lean=lean, start=start, pinned=pinned, choose=choose, wide=wide, tries=tries, aim=(aims or {}).get(foot)))
        if not choose and not found[-1].held:
            break
    values = {name: value for one in found for name, value in one.values.items()}
    return Held(
        {name: values[name] for name in model.coordinates if name in values},
        max((one.off for one in found), default=0.0),
        all(one.held for one in found),
        all(one.least for one in found),
        sum(one.departs for one in found),
        tuple(name for name in model.coordinates if any(name in one.ends for one in found)),
    )


def farthest(
    stand: Callable[[float, Held | None], Held],
    far: float,
    stride: float,
    fine: float,
) -> tuple[float, Held | None]:
    """How far along a path the feet stay held: the last distance at which they are, to within `fine`, and the pose there.

    `stand` is given a distance along the path and the pose held at the last
    distance nearer, to start from. The path is walked from zero in strides
    until the feet are lost or `far` is reached, and the last stride is then
    halved until it is no longer than `fine`.
    """
    last = stand(0.0, None)
    if not last.held:
        return 0.0, None
    reached = 0.0
    lost: float | None = None
    while reached < far:
        ahead = min(reached + stride, far)
        tried = stand(ahead, last)
        if not tried.held:
            lost = ahead
            break
        reached, last = ahead, tried
    while lost is not None and lost - reached > fine:
        middle = 0.5 * (reached + lost)
        tried = stand(middle, last)
        if tried.held:
            reached, last = middle, tried
        else:
            lost = middle
    return reached, last


def flood(stand: Callable[[Cell, Held | None], Held], first: Cell, cells: Collection[Cell], probe: int = 0) -> dict[Cell, Held]:
    """The cells of a grid at which the feet are found held, each with a pose that holds them.

    `stand` is given a cell and the pose held at a cell beside it, to start
    from, or None. The search starts at `first` and tries every cell beside a
    held one, the four at its corners included: the rim of what a leg reaches
    can run corner to corner, and a search through sides alone stops there.
    A cell is given up only once it has been tried from every held cell
    beside it. With `probe`, every `probe`-th cell that no held cell touched
    is then tried from nothing, in case the held cells are not all joined,
    and the search goes on from any that holds.
    """
    held: dict[Cell, Held] = {}
    tried: dict[Cell, set[Cell]] = {}
    waiting: deque[Cell] = deque()

    def attempt(cell: Cell, beside: Cell | None) -> None:
        found = stand(cell, held[beside] if beside is not None else None)
        if found.held:
            held[cell] = found
            waiting.append(cell)

    def spread() -> None:
        while waiting:
            here = waiting.popleft()
            for step in BESIDE:
                beside = (here[0] + step[0], here[1] + step[1])
                if beside in cells and beside not in held and here not in tried.setdefault(beside, set()):
                    tried[beside].add(here)
                    attempt(beside, here)

    if first in cells:
        attempt(first, None)
        spread()
    if probe > 0:
        for cell in sorted(cells):
            if cell not in held and cell not in tried and cell[0] % probe == 0 and cell[1] % probe == 0:
                attempt(cell, None)
                spread()
    return held
