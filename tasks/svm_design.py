"""SVM feature adapter. Uses public inputs, with observed y only in SVM.__init__.

The default table scorer, the raw measurements, IPO and the hypothesis threshold
are unchanged. No row, family, observation or seed is designated a winner.
"""

from copy import copy
from functools import lru_cache
import numpy as np
from scipy.stats import rankdata
from .feature_design import FeatureDesign, posterior

FIELDS = (
    "cost",
    "gamma",
    "gamma.na",
    "degree",
    "degree.na",
    "kernel.ohe._INVALID",
    "kernel.ohe._linear",
    "kernel.ohe._polynomial",
)
SVM = dict(
    name="svm-conditional-v1",
    codebook="kernel-cost-active-v1",
    support=16,
    shortlist=64,
    feature_weight=0.88,
    jitter=0.0125,
    cost_length=0.26,
    gamma_length=0.18,
    degree_correlation=0.12,
    length_ratio=0.40,
    local_weight=0.25,
    epsilon=0.001,
    intercept=2.65,
    weak_cost_penalty=1.2,
    complexity_penalty=1.5,
    phase_ends=[15, 50],
    bonus=[0.60, 0.22, 0.10],
)


@lru_cache(maxsize=2)
def coordinates(d):
    if tuple(d.fields) != FIELDS:
        raise ValueError("Unexpected SVM schema")
    X = d.X
    flags = X[:, 5:8]
    if not np.all(flags.sum(1) == 1) or not np.isin(flags, [0, 1]).all():
        raise ValueError("Expected one recorded kernel category per row")
    family = flags.argmax(1)
    gamma_active = X[:, 2] == 0
    degree_active = X[:, 4] == 0
    if not np.array_equal(gamma_active, family == 0) or np.any(degree_active & (family != 2)):
        raise ValueError("Unexpected SVM activity masks")

    def ranks(x):
        return (rankdata(x, method="average") - 0.5) / len(x)

    cost = ranks(X[:, 0])
    gamma = np.zeros(len(X))
    gamma[gamma_active] = ranks(X[gamma_active, 1])
    # Inactive degree is its own state. Its placeholder is not a physical value.
    degree = np.where(degree_active, X[:, 3], -1.0)
    for x in (family, cost, gamma, degree):
        x.setflags(write=False)
    return family, cost, gamma, degree


def compact_view(domain):
    family, cost, gamma, degree = coordinates(domain)
    d = copy(domain)
    # K C G c g, where Cc is the cost percentile and Gg is the conditional level.
    # zero for disabled controls, gamma percentile (00..99), degree levels (01..99).
    q = np.floor(100 * cost).astype(int)
    a = np.where(
        family == 0, np.floor(100 * gamma), np.where(degree >= 0, 1 + np.rint(98 * degree), 0)
    ).astype(int)
    fmt = [f"{k}{u // 10}{v // 10}{u % 10}{v % 10}" for k, u, v in zip(family, q, a)]
    groups = {}
    for i, code in enumerate(fmt):
        groups.setdefault(code, []).append(i)
    for code, ids in groups.items():
        if len(ids) < 2:
            continue
        width = len(str(len(ids) - 1))
        for j, i in enumerate(sorted(ids, key=lambda x: tuple(d.X[x]))):
            fmt[i] = code + str(j).zfill(width)
    if len(set(fmt)) != len(fmt):
        raise ValueError("Ambiguous SVM codebook")
    d.codes = fmt
    d.compact_svm = True
    d.scheme = (
        "Code KCGcg. K=0 gamma-active, 1 linear, 2 polynomial. Cc is cost percentile. "
        "Gg is gamma percentile for 0, degree level for 2 or 00 when inactive. "
        "Suffix digits distinguish ties."
    )
    return d


def partition(domain, ids, count, rng):
    family, cost, _, _ = coordinates(domain)
    # Every unseen configuration participates. Balance the number of positions
    # per kernel, then use the cost quantiles within that kernel.
    order = rng.permutation(3)
    if count < 3:
        return [g.tolist() for g in np.array_split(ids[rng.permutation(len(ids))], count)]
    groups = []
    for j, k in enumerate(order):
        n = count // 3 + int(j < count % 3)
        part = ids[family[ids] == k]
        if n > len(part):
            raise ValueError("Not enough available settings in a kernel group")
        ordered = part[np.argsort(cost[part], kind="stable")]
        groups.extend(g.tolist() for g in np.array_split(ordered, n))
    rng.shuffle(groups)
    return groups


class SVMDesign(FeatureDesign):
    def __init__(self, domain, obs):
        spec = SVM
        self._init(domain, obs, spec)
        family, cost, gamma, degree = coordinates(domain)
        self.coords = (family, cost, gamma, degree)
        train = self.train

        # A positive definite, independent kernel for each categorical family.
        # Degree levels are exchangeable categories. Cost and active gamma are
        # smooth over their quantiles. Mix broad and local covariance scales.
        def square(x, ell):
            return ((x[:, None] - x[train]) / ell) ** 2

        d2 = square(cost, spec["cost_length"]) + square(gamma, spec["gamma_length"])
        w = spec["local_weight"]
        K = (1.0 - w) * np.exp(-0.5 * d2) + w * np.exp(-0.5 * d2 / spec["length_ratio"] ** 2)
        K *= np.where(degree[:, None] == degree[train], 1.0, spec["degree_correlation"])
        K *= family[:, None] == family[train]
        # A soft underfit/complexity prior, never a cutoff. More flexible models
        # carry more uncertainty, irrespective of their current rank.
        flex = np.where(family == 0, gamma, np.maximum(0.0, degree))
        prior = (
            spec["intercept"]
            - spec["weak_cost_penalty"] * (1 - cost) ** 2
            - spec["complexity_penalty"] * flex**2
        )
        scale = np.sqrt(1.0 + (family == 0).astype(float) + (degree >= 0).astype(float))
        # Resolve the upper tail by a monotone transformation of measured y.
        # Neither the table optimum nor unmeasured labels are queried here.
        eps = spec["epsilon"]
        if not np.all((0 <= self.y) & (self.y <= 1)):
            raise ValueError("Expected normalized score")
        measured = -np.log((1.0 - self.y + eps) / (1.0 + eps))
        mu, sd = posterior(
            K, train, (measured - prior[train]) / scale[train], spec["jitter"] / scale[train] ** 2, 0.0
        )
        phase = sum(sum(o.step > 0 for o in obs) >= t for t in spec["phase_ends"])
        bonus = spec["bonus"][phase]
        self.acq = prior + scale * (mu + bonus * sd)
        self.detail.update(
            bonus=bonus, phase=phase, kernel_n=np.bincount(family[train], minlength=3).tolist()
        )

    def _distance(self, ids, anchor):
        f, c, g, d = self.coords
        return (
            3.0 * (f[ids] != f[anchor])
            + (c[ids] - c[anchor]) ** 2
            + (g[ids] - g[anchor]) ** 2
            + 1.0 * (d[ids] != d[anchor])
        )


def guided_prompt(domain, best, h, trust):
    action = (
        "Explore a related unused setting."
        if h["direction"] == "up"
        else "Explore another setting near the observed best."
    )
    return (
        f"Maximize the normalized SVM score. {domain.scheme}\n"
        f"Observed best E{best.id}: {domain.codes[best.x]} scored {best.y:.6g}.\n"
        f"Unverified {h['id']}: {domain.codes[h['x']]} versus E{h['anchor']} "
        f"may move the score {h['direction']} by at least {h['delta']:.4g}. "
        f"Directional reliability {trust:.3f}. {action} Small gains also count.\n"
        "Return an unused legal code with leading zeros and a newline.\n"
        "Suggest a candidate.\n"
    )
