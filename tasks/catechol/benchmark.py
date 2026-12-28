"""Offline Catechol evaluator (Boyne et al., 1227 measurements + RF digital twin)."""

import csv
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from statistics import fmean
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

SHA = "62d2e25e6ef3de018210c0a2115988ebbbd2969ab6e2072ad610706b29c8f392"
RANGES = ((0, 1), (2, 16), (175, 225))
LOOKUP_TOL = 0.001
COLS = ("SOLVENT A NAME", "SOLVENT B NAME", "SolventB%", "Residence Time", "Temperature")
Point = tuple[str, str, float, float, float]


@dataclass(frozen=True)
class Observation:
    id: int
    x: Point
    y: float
    source: str
    step: int


def fmt(x):
    return "; ".join([*x[:2], *(f"{v:.8f}".rstrip("0").rstrip(".") for v in x[2:])])


def same(a, b, tol=0.005):
    return a[:2] == b[:2] and all(abs(i - j) <= tol + 1e-12 for i, j in zip(a[2:], b[2:]))


def objective(x, p2, p3):
    total = p2 + p3
    return 5 * total + (p2 / total if total else 0.0) - 3 * (x[4] - 175) / 50 - x[3] / 20


def legal(x, space, bounds=RANGES):
    return (
        len(x) == 5
        and x[0] in space[0]
        and x[1] in space[1]
        and all(lo <= v <= hi for v, (lo, hi) in zip(x[2:], bounds))
    )


def check_data(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Expected the pinned Catechol measurement file at {path}")


class Oracle:
    Observation = Observation

    def __init__(self, path, rf_seed=42, rf_trees=500, lookup_tol=LOOKUP_TOL, strict_cold=False):
        check_data(path)
        self.data_sha256 = SHA
        self.lookup_tol = float(lookup_tol)
        self.strict_cold = bool(strict_cold)
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        xs = [(r[COLS[0]], r[COLS[1]], *(float(r[c]) for c in COLS[2:])) for r in rows]
        yields = [(float(r["Product 2"]), float(r["Product 3"])) for r in rows]
        self.space = tuple(tuple(sorted({x[i] for x in xs})) for i in (0, 1))
        self.encoder = OneHotEncoder(sparse_output=False).fit([x[:2] for x in xs])
        self.rf = RandomForestRegressor(n_estimators=rf_trees, random_state=rf_seed, n_jobs=1)
        self.rf.fit(self.features(xs), [objective(x, *p) for x, p in zip(xs, yields)])
        group = defaultdict(list)
        for x, p in zip(xs, yields):
            group[x].append(p)
        self.by_solvent = defaultdict(list)
        self.initial = []
        cold_bounds = RANGES if self.strict_cold else ((0, 1), (2, 15.99), (175, 225))
        for x, values in group.items():
            y = objective(x, *(fmean(v) for v in zip(*values)))
            self.by_solvent[x[:2]].append((x, y))
            if legal(x, self.space, cold_bounds):
                self.initial.append((x, y))
        med = np.median([y for x, y in self.initial])
        self.initial = [(x, y) for x, y in self.initial if y <= med]

    def deserialize_x(self, raw):
        return tuple(raw)

    def load_observation(self, d):
        return Observation(**{**d, "x": tuple(d["x"])})

    def legal(self, x):
        return legal(x, self.space)

    def same(self, a, b):
        return same(a, b)

    def fmt(self, x):
        return fmt(x)

    def features(self, xs):
        return np.column_stack((self.encoder.transform([x[:2] for x in xs]), [x[2:] for x in xs]))

    def cold(self, seed, count):
        rng = np.random.default_rng(seed)
        out = []
        for i in rng.permutation(len(self.initial)):
            x, y = self.initial[i]
            if not any(same(x, o.x) for o in out):
                out.append(Observation(len(out), x, y, "lookup", 0))
            if len(out) == count:
                return out
        raise ValueError("Not enough distinct cold-start points")

    def score(self, points):
        pts = [tuple(x) for x in points]
        if not all(legal(x, self.space) for x in pts):
            raise ValueError("Point outside Catechol design space")
        output = []
        missing = []
        for i, x in enumerate(pts):
            matches = []
            for p, y in self.by_solvent[tuple(x[:2])]:
                dists = [abs(u - v) for u, v in zip(x[2:], p[2:])]
                if max(dists) <= self.lookup_tol + 1e-12:
                    matches.append((sum(d * d for d in dists), y))
            if matches:
                output.append((min(matches)[1], "lookup"))
            else:
                missing.append(i)
                output.append(None)
        if missing:
            pred = self.rf.predict(self.features([pts[i] for i in missing]))
            for i, y in zip(missing, pred):
                output[i] = (float(y), "RF")
        return output

    def observe(self, x, step, length):
        x = tuple(x)
        y, source = self.score([x])[0]
        return Observation(length, x, y, source, step)
