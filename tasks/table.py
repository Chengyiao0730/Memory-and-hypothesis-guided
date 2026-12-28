"""Finite domains. The decoder and the Planner get features only, never the objective array."""

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data"
HPO = ("svm", "xgboost")
TITLES = dict(
    svm="HPO-B 5891 / 9889 · SVM",
    xgboost="HPO-B 6767 / 31 · XGBoost",
    hplc="HPLC · replicate mean",
    suzuki="Suzuki–Miyaura · yield",
)


@dataclass(frozen=True)
class Observation:
    id: int
    x: int
    y: float
    source: str
    step: int


class Domain:
    def __init__(self, name, X, fields, levels):
        self.name, self.fields, self.levels = name, fields, levels
        self.X = X
        span = np.ptp(X, axis=0)
        self.z = (X - X.min(0)) / np.where(span > 0, span, 1)
        active = np.flatnonzero(span > 0)
        axes = ", ".join(fields[i] for i in active)
        if levels:
            codes = ["".join("0123456789AB"[int(r[i])] for i in active) for r in X]
            self.scheme = f"Each symbol indexes a category (0..9, A=10, B=11) in this order: {axes}. The catalyst is fixed."
        else:
            # Two significant decimal places per coordinate, coarse then fine, with an X-only disambiguator.
            q = np.rint(99 * self.z[:, active]).astype(int)
            keys = ["".join(map(str, r)) for r in np.column_stack((q // 10, q % 10)).tolist()]
            groups = {}
            for i, k in enumerate(keys):
                groups.setdefault(k, []).append(i)
            codes = keys.copy()
            for k, ids in groups.items():
                if len(ids) > 1:
                    for j, i in enumerate(sorted(ids, key=lambda i: tuple(X[i]))):
                        codes[i] = k + str(j).zfill(len(str(len(ids) - 1)))
            self.scheme = (
                f"Encode each varying parameter in order ({axes}) from 00=min to 99=max. "
                "Write all tens digits first, then all units digits. Ties have a numeric suffix."
            )
        if len(set(codes)) != len(X):
            raise ValueError("Feature codes must be unique")
        self.codes = codes

    def fmt(self, i):
        if self.levels:
            return " ".join(str(int(v)) for v in self.X[i])
        return " ".join(f"{x:.7g}" for x in self.X[i])

    def describe(self, i):
        return dict(
            code=self.codes[i],
            parameters={
                field: (self.levels[j][int(x)] if self.levels else float(x))
                for j, (field, x) in enumerate(zip(self.fields, self.X[i]))
            },
        )

    def near(self, anchor, blocked, k=10):
        dist = (
            (self.X != self.X[anchor]).sum(axis=1).astype(float)
            if self.levels
            else np.square(self.z - self.z[anchor]).sum(axis=1)
        )
        dist[list(blocked)] = np.inf
        # Ties depend only on the code, never on source row order or labels.
        cut = np.partition(dist, k - 1)[k - 1]
        return sorted(np.flatnonzero(dist <= cut).tolist(), key=lambda i: (dist[i], self.codes[i]))[:k]


class Oracle:
    def __init__(self, name):
        self.name = name
        file = ROOT / (name + (".npz" if name in HPO else ".csv"))
        self.data_sha256 = hashlib.sha256(file.read_bytes()).hexdigest()
        if self.data_sha256 != json.loads((ROOT / "manifest.json").read_text())[file.name]:
            raise ValueError("Dataset checksum mismatch: " + str(file))
        levels = None
        if name in HPO:
            with np.load(file, allow_pickle=False) as z:
                X, raw, self.init, fields = z["X"], z["y"], z["init"], z["fields"].tolist()
            y = (raw - raw.min()) / np.ptp(raw)
            self.raw = raw
            self.source = "hpob_normalized"
        else:
            with file.open(encoding="utf-8-sig", newline="") as f:
                r = csv.DictReader(f)
                fields = r.fieldnames[:6]
                groups = {}
                for row in r:
                    key = tuple(row[f] if name == "suzuki" else float(row[f]) for f in fields)
                    groups.setdefault(key, []).append(float(row["objective"]))
            keys = sorted(groups)
            if name == "suzuki":
                levels = [sorted(set(c)) for c in zip(*keys)]
                X = np.array([[v.index(x) for x, v in zip(row, levels)] for row in keys], float)
            else:
                X = np.asarray(keys, float)
            y = np.array([fmean(groups[k]) for k in keys])
            self.source = "table_mean" if name == "hplc" else "table"
            self.cold_ids = np.flatnonzero(y <= np.median(y))
        if not (np.isfinite(X).all() and np.isfinite(y).all() and np.ptp(y) > 0 and len(y) == len(X)):
            raise ValueError("Invalid data")
        self._scores = y
        self.domain = Domain(name, X, fields, levels)
        self.fmt = self.domain.fmt

    def cold(self, seed, count):
        if self.name in HPO:
            ids = self.init[seed % 5]
        else:
            ids = np.random.default_rng(seed).choice(self.cold_ids, size=count, replace=False)
        if len(set(ids)) != count:
            raise ValueError("Invalid cold start")
        return [self.observe(int(x), 0, i) for i, x in enumerate(ids)]

    def same(self, x, y):
        return x == y

    def legal(self, x):
        return type(x) == int and 0 <= x < len(self._scores)

    def load_observation(self, data):
        return Observation(**data)

    def score(self, points):
        if not all(map(self.legal, points)):
            raise ValueError("Invalid table key")
        return [(float(self._scores[i]), self.source) for i in points]

    def observe(self, x, step, length):
        y, source = self.score([x])[0]
        return Observation(length, x, y, source, step)

    def offline(self):
        y = self._scores
        return dict(
            opt=float(y.max()),
            span=float(np.ptp(y)),
            q95=float(np.quantile(y, 0.95)),
            raw_min=float(self.raw.min()) if self.name in HPO else None,
            raw_span=float(np.ptp(self.raw)) if self.name in HPO else None,
        )


def build_task(name):
    from .finite_policy import Policy
    from .trie import FiniteGrammar

    oracle = Oracle(name)
    return SimpleNamespace(
        name=name,
        title=TITLES[name],
        oracle=oracle,
        make_grammar=lambda lm: FiniteGrammar(lm, oracle.domain.codes),
        make_policy=lambda method, imp, arm, seed, path: Policy(oracle.domain, method, imp, arm, path),
    )
