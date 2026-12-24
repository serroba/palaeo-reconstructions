"""Hull-times-factor estimates of soft tissue volume, and held-out tests of them.

The skeleton of a body region is wrapped in its convex hull, the smallest
convex solid that encloses the bones. The region's volume in life is then
estimated from the hull's volume by a rule learned from other animals.
This module holds the rules, the held-out scoring and the size trends.

Nothing here reads a file. The functions take numbers and `Animal` records,
so they are tested on made-up tables. Volumes can be in any one unit, except
that the fitted lines are reported for the unit they were fitted in.
"""

import math
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# Every array here holds 64-bit floats. The annotations do not record shapes.
Array = NDArray[np.float64]
Predictor = Callable[[float], float]

AXIAL = ("Head", "Neck", "Torso", "Tail")
PAIRED = ("Humeral", "Forearm", "Hand", "Thigh", "Shank", "MT", "Pes")
REGIONS = AXIAL + PAIRED
# A limb region is measured on one side. The whole body has two of each.
COPIES = {**dict.fromkeys(AXIAL, 1), **dict.fromkeys(PAIRED, 2)}
BODY = "Body"
BODY_NO_TAIL = "Body without tail"

PLAIN_HULL = "plain_hull"
MEDIAN = "median_ratio"
MEDIAN_FLOORED = "median_ratio_floored"
MEAN = "mean_ratio"
LOG_FIT = "log_fit"
LOG_FIT_TREE = "log_fit_tree"
RULES = (PLAIN_HULL, MEDIAN, MEDIAN_FLOORED, MEAN, LOG_FIT, LOG_FIT_TREE)
# Fewer donors than this and no rule is fitted. A line through three points
# has one spare measurement, which is not a fit worth scoring.
MIN_DONORS = 4


@dataclass(frozen=True)
class Animal:
    """One individual: hull and skin volume for each region that was measured."""

    name: str
    group: str
    hull: Mapping[str, float]
    skin: Mapping[str, float]

    def has(self, region: str) -> bool:
        return region in self.hull and region in self.skin


@dataclass(frozen=True)
class Tree:
    """Shared ancestry between the tips of a dated tree.

    `shared[i, j]` is the branch length from the root to the last common
    ancestor of tips i and j. On the diagonal it is the tip's own height.
    """

    names: tuple[str, ...]
    shared: Array

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def among(self, names: Sequence[str]) -> Array:
        index = [self.names.index(name) for name in names]
        return self.shared[np.ix_(index, index)]

    def apart(self, one: str, other: str) -> float:
        """Branch length from one tip up to its last common ancestor with another."""
        i, j = self.names.index(one), self.names.index(other)
        return float(self.shared[i, i] - self.shared[i, j])


@dataclass(frozen=True)
class _Node:
    name: str
    length: float
    children: tuple["_Node", ...]


def read_newick(text: str) -> Tree:
    """Read one rooted Newick tree with branch lengths and plain labels."""
    text = text.strip().rstrip(";").strip()
    at = 0

    def peek() -> str:
        return text[at : at + 1]

    def word(stops: str) -> str:
        nonlocal at
        start = at
        while at < len(text) and text[at] not in stops:
            at += 1
        return text[start:at].strip()

    def node() -> _Node:
        nonlocal at
        children = []
        if peek() == "(":
            while peek() != ")":
                at += 1  # past the opening bracket, or the comma after a child
                children.append(node())
                if peek() not in (",", ")"):
                    raise ValueError(f"expected a comma or bracket at character {at}")
            at += 1
        name = word(":,()")
        length = 0.0
        if peek() == ":":
            at += 1
            length = float(word(",()"))
        return _Node(name, length, tuple(children))

    root = node()
    if at != len(text):
        raise ValueError(f"text after the tree at character {at}")
    names: list[str] = []
    heights: list[float] = []
    joins: list[tuple[float, list[list[int]]]] = []

    def walk(here: _Node, above: float) -> list[int]:
        """Number the tips below a node and note where its children part."""
        height = above + here.length
        if not here.children:
            names.append(here.name)
            heights.append(height)
            return [len(names) - 1]
        below = [walk(child, height) for child in here.children]
        joins.append((height, below))
        return [tip for child in below for tip in child]

    walk(root, 0.0)
    if len(set(names)) != len(names) or "" in names:
        raise ValueError("every tip needs its own name")
    shared = np.diag(np.asarray(heights, float))
    for height, below in joins:
        for i, one in enumerate(below):
            for other in below[i + 1 :]:
                shared[np.ix_(one, other)] = height
                shared[np.ix_(other, one)] = height
    return Tree(tuple(names), shared)


def gls_line(x: Array, y: Array, cov: Array) -> tuple[float, float, float]:
    """Intercept and slope of y = a + b·x when the errors covary as `cov`.

    The third value is the restricted log-likelihood without its constant,
    for comparing covariances on the same x and y.
    """
    lower = np.linalg.cholesky(cov)
    design = np.linalg.solve(lower, np.column_stack([np.ones_like(x), x]))
    target = np.linalg.solve(lower, y)
    gram = design.T @ design
    beta = np.linalg.solve(gram, design.T @ target)
    left = target - design @ beta
    spare = len(y) - 2
    scale = max(float(left @ left) / spare, 1e-300)
    logdet = 2 * float(np.log(np.diag(lower)).sum()) + float(np.linalg.slogdet(gram)[1])
    return float(beta[0]), float(beta[1]), -0.5 * (spare * math.log(scale) + logdet)


def ols_line(x: Array, y: Array) -> tuple[float, float]:
    """Ordinary least squares intercept and slope."""
    a, b, _ = gls_line(x, y, np.eye(len(x)))
    return a, b


def pagel_line(x: Array, y: Array, shared: Array) -> tuple[float, float, float]:
    """Intercept, slope and Pagel's lambda of a line fitted along a tree.

    Lambda scales the covariance between species from none (0, the ordinary
    fit) to what a random walk along the tree gives (1). It is chosen in that
    interval by restricted maximum likelihood: a coarse scan, then a golden
    section search between the best point's neighbours.
    """
    unit = shared / shared.diagonal().max()

    def at(lam: float) -> tuple[float, float, float]:
        cov = unit * lam
        np.fill_diagonal(cov, unit.diagonal())
        try:
            return gls_line(x, y, cov)
        except np.linalg.LinAlgError:
            return math.nan, math.nan, -math.inf

    steps = 50
    best = max(range(steps + 1), key=lambda i: at(i / steps)[2])
    low, high = max(best - 1, 0) / steps, min(best + 1, steps) / steps
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(40):
        one, two = high - ratio * (high - low), low + ratio * (high - low)
        if at(one)[2] >= at(two)[2]:
            high = two
        else:
            low = one
    lam = (low + high) / 2
    # The scan's best point stays the answer unless the search improved on it.
    if at(best / steps)[2] >= at(lam)[2]:
        lam = best / steps
    a, b, _ = at(lam)
    return a, b, lam


def power(intercept: float, slope: float) -> Predictor:
    """Volume from hull volume by log10(volume) = intercept + slope·log10(hull)."""
    return lambda hull: float(10 ** (intercept + slope * math.log10(hull)))


def factor(scale: float) -> Predictor:
    """Volume as a fixed multiple of hull volume."""
    return lambda hull: scale * hull


def fit(
    rule: str, hull: Sequence[float], skin: Sequence[float], shared: Array | None = None
) -> Predictor:
    """Learn one rule from donors' hull and skin volumes of one region.

    The floored median never shrinks a hull. The first alligator study made
    that choice for the head. The fitted lines are not corrected for the bias
    of transforming back from logarithms, which is how MuSkeMo applies the
    published lines.
    """
    ratios = [s / h for h, s in zip(hull, skin, strict=True)]
    if rule == PLAIN_HULL:
        return factor(1.0)
    if rule == MEDIAN:
        return factor(statistics.median(ratios))
    if rule == MEDIAN_FLOORED:
        return factor(max(1.0, statistics.median(ratios)))
    if rule == MEAN:
        return factor(statistics.fmean(ratios))
    x, y = np.log10(np.asarray(hull, float)), np.log10(np.asarray(skin, float))
    if rule == LOG_FIT:
        return power(*ols_line(x, y))
    if rule == LOG_FIT_TREE and shared is not None:
        return power(*pagel_line(x, y, shared)[:2])
    raise ValueError(f"cannot fit {rule!r}")


def learn(
    rule: str, donors: Sequence[Animal], region: str, tree: Tree | None = None
) -> tuple[Predictor, int] | None:
    """Fit a rule on the donors that have the region. Also say how many did.

    The tree-aware line can only use donors that are tips of the tree.
    """
    use = [d for d in donors if d.has(region)]
    shared = None
    if rule == LOG_FIT_TREE:
        if tree is None:
            return None
        use = [d for d in use if d.name in tree]
        shared = tree.among([d.name for d in use])
    if len(use) < MIN_DONORS:
        return None
    hull, skin = [d.hull[region] for d in use], [d.skin[region] for d in use]
    return fit(rule, hull, skin, shared), len(use)


def parts_of(animals: Iterable[Animal]) -> tuple[str, ...]:
    """The regions a group's bodies are divided into: those any animal has."""
    seen = {region for animal in animals for region in animal.hull}
    return tuple(region for region in REGIONS if region in seen)


def body_volume(animal: Animal, parts: Sequence[str]) -> float | None:
    """Skin volume of the listed parts with both limbs, or None if one is missing."""
    if not all(part in animal.skin for part in parts):
        return None
    return sum(COPIES[part] * animal.skin[part] for part in parts)


def percent_error(estimate: float, truth: float) -> float:
    return 100.0 * (estimate - truth) / truth


def members(label: str, parts: Sequence[str]) -> list[str]:
    """The regions behind a label: itself, or the parts of a whole body."""
    if label == BODY:
        return list(parts)
    if label == BODY_NO_TAIL:
        return [part for part in parts if part != "Tail"]
    return [label]


def score(
    animal: Animal, predict: Mapping[str, Predictor], parts: Sequence[str]
) -> dict[str, float]:
    """Signed % error of each region's estimate, and of the two whole bodies.

    A whole body is the sum of its parts with paired limbs counted twice.
    It is scored only when every part has a measurement and an estimate.
    """
    errors = {}
    for label in (*parts, BODY, BODY_NO_TAIL):
        wanted = members(label, parts)
        if all(animal.has(part) and part in predict for part in wanted):
            estimate = sum(
                COPIES[part] * predict[part](animal.hull[part]) for part in wanted
            )
            truth = sum(COPIES[part] * animal.skin[part] for part in wanted)
            errors[label] = percent_error(estimate, truth)
    return errors


@dataclass(frozen=True)
class Outcome:
    """One test animal's signed % error, and how many donors the rule had."""

    species: str
    error: float
    donors: int


def holdout(
    tests: Sequence[Animal],
    donors: Sequence[Animal],
    tree: Tree | None = None,
    rules: Sequence[str] = RULES,
) -> dict[str, dict[str, list[Outcome]]]:
    """Estimate each test animal from the donors, never from itself.

    Returns region → rule → one outcome per test animal that could be scored.
    A test animal that is also a donor is left out of its own rule, so the
    same call does a leave-one-out test within a group and a transfer between
    two groups. A whole body's donor count is the smallest among its parts.
    """
    parts = parts_of(tests)
    out: dict[str, dict[str, list[Outcome]]] = {
        label: {rule: [] for rule in rules} for label in (*parts, BODY, BODY_NO_TAIL)
    }
    learned: dict[tuple[str, str, tuple[str, ...]], tuple[Predictor, int] | None] = {}
    for animal in tests:
        pool = [d for d in donors if d.name != animal.name]
        key = tuple(d.name for d in pool)
        for rule in rules:
            predict, count = {}, {}
            for part in parts:
                if (rule, part, key) not in learned:
                    learned[rule, part, key] = learn(rule, pool, part, tree)
                found = learned[rule, part, key]
                if found is not None:
                    predict[part], count[part] = found
            for label, error in score(animal, predict, parts).items():
                fewest = min(count[part] for part in members(label, parts))
                out[label][rule].append(Outcome(animal.name, error, fewest))
    return out


def apply(
    tests: Sequence[Animal], predict: Mapping[str, Predictor]
) -> dict[str, list[Outcome]]:
    """Score fixed rules, such as a published preset, on every test animal."""
    parts = parts_of(tests)
    out: dict[str, list[Outcome]] = {
        label: [] for label in (*parts, BODY, BODY_NO_TAIL)
    }
    for animal in tests:
        for label, error in score(animal, predict, parts).items():
            out[label].append(Outcome(animal.name, error, 0))
    return out


def summarise(outcomes: Sequence[Outcome]) -> dict[str, object]:
    """Median and range of the signed and of the absolute % error, with n.

    `worst` names the animal with the largest absolute error. With no outcome
    there is only `n`.
    """
    if not outcomes:
        return {"n": 0}
    signed = [o.error for o in outcomes]
    size = [abs(e) for e in signed]
    worst = max(outcomes, key=lambda o: (abs(o.error), o.species))
    return {
        "n": len(outcomes),
        "donors": [min(o.donors for o in outcomes), max(o.donors for o in outcomes)],
        "signed": [statistics.median(signed), min(signed), max(signed)],
        "absolute": [statistics.median(size), min(size), max(size)],
        "worst": worst.species,
    }


def _continued_fraction(a: float, b: float, x: float) -> float:
    """Lentz's evaluation of the incomplete beta function's continued fraction."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    result = d
    for m in range(1, 400):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            result *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return result


def _incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _continued_fraction(a, b, x) / a
    return 1.0 - front * _continued_fraction(b, a, 1.0 - x) / b


def t_quantile(p: float, spare: int) -> float:
    """The value Student's t stays below with probability p, for p of 0.5 or more."""
    if not 0.5 <= p < 1.0 or spare < 1:
        raise ValueError("needs 0.5 <= p < 1 and at least one spare measurement")

    def below(t: float) -> float:
        return 1.0 - 0.5 * _incomplete_beta(spare / 2.0, 0.5, spare / (spare + t * t))

    low, high = 0.0, 1.0
    while below(high) < p:
        high *= 2.0
    for _ in range(200):
        middle = (low + high) / 2.0
        if below(middle) < p:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


@dataclass(frozen=True)
class Trend:
    """A fitted straight line: y = intercept + slope·x over the range `x`.

    `interval` is the slope's 95 % interval. It treats the animals as
    independent, which relatives are not, so it is narrower than the data
    justify.
    """

    n: int
    slope: float
    intercept: float
    interval: tuple[float, float]
    x: tuple[float, float]


def trend(x: Sequence[float], y: Sequence[float]) -> Trend | None:
    """Ordinary least squares line of y on x. None with under four points."""
    n = len(x)
    if n < MIN_DONORS or len(y) != n:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    if sxx == 0.0:
        return None
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sxx
    intercept = my - slope * mx
    left = sum((b - intercept - slope * a) ** 2 for a, b in zip(x, y, strict=True))
    reach = t_quantile(0.975, n - 2) * math.sqrt(left / (n - 2) / sxx)
    return Trend(n, slope, intercept, (slope - reach, slope + reach), (min(x), max(x)))


def axial_volume(animal: Animal) -> float | None:
    """Head, neck and torso skin volume: a body size every animal here has."""
    return body_volume(animal, ("Head", "Neck", "Torso"))


def size_trends(animals: Sequence[Animal]) -> dict[str, Trend | None]:
    """How each region's skin-to-hull ratio changes with body size in a group.

    Both are taken as log10, so a slope of 0.1 means the ratio grows by a
    quarter for each tenfold increase in size. Size is `axial_volume`. The
    whole bodies use the animals that have every part.
    """
    parts = parts_of(animals)
    out: dict[str, Trend | None] = {}
    for label in (*parts, BODY, BODY_NO_TAIL):
        wanted = members(label, parts)
        x, y = [], []
        for animal in animals:
            size = axial_volume(animal)
            if size is None or not all(animal.has(part) for part in wanted):
                continue
            skin = sum(COPIES[part] * animal.skin[part] for part in wanted)
            hull = sum(COPIES[part] * animal.hull[part] for part in wanted)
            x.append(math.log10(size))
            y.append(math.log10(skin / hull))
        out[label] = trend(x, y)
    return out


def exponents(animals: Sequence[Animal]) -> dict[str, Trend | None]:
    """The fitted line of log10 skin on log10 hull volume for each region.

    A slope of one means the ratio does not change with the hull's size.
    """
    out: dict[str, Trend | None] = {}
    for part in parts_of(animals):
        use = [a for a in animals if a.has(part)]
        out[part] = trend(
            [math.log10(a.hull[part]) for a in use],
            [math.log10(a.skin[part]) for a in use],
        )
    return out
