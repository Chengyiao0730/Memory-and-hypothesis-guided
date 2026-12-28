"""A measured-data kernel for HPO-B 6767. No objective information in the input transform."""

from functools import lru_cache
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from .feature_design import FeatureDesign, posterior

XGBOOST = dict(
    name="xgboost-stratified-v3",
    support=16,
    shortlist=64,
    jitter=0.08,
    length=0.5,
    codebook="active-deciles-v1",
    linear_sd=0.5,
    intercept=0.75,
    penalty=0.4,
    feature_weight=0.88,
    eta_penalty=0.15,
    family_bonus=0.15,
    phase_ends=[15, 50],
    bonus=[0.50, 0.15, 0.06],
    kernel_weights=[1.0, 1.0, 0.6, 0.6, 0.5, 0.5, 1.0, 0.5, 0.5, 1.0],
)
COLUMNS = (
    "eta",
    "subsample",
    "lambda",
    "alpha",
    "nthread",
    "nthread.na",
    "nrounds",
    "nrounds.na",
    "max_depth",
    "max_depth.na",
    "min_child_weight",
    "min_child_weight.na",
    "colsample_bytree",
    "colsample_bytree.na",
    "colsample_bylevel",
    "colsample_bylevel.na",
    "booster.ohe._INVALID",
    "booster.ohe._gblinear",
)


@lru_cache(maxsize=1)
def coordinates(domain):
    """Immutable X-only cache. No model, history, measured values or posterior are cached."""
    if tuple(domain.fields) != COLUMNS:
        raise ValueError("Unexpected XGBoost columns")
    X = domain.X
    z = X[:, [0, 1, 2, 3, 6, 8, 10, 12, 14, 17]].astype(float, copy=True)
    linear = z[:, 9] == 1
    tree = ~linear
    if not all(np.array_equal(linear, X[:, k]) for k in (11, 13, 15)):
        raise ValueError("Unexpected HPO-B activation masks")
    # In the public design, these coordinates span several orders of magnitude.
    # Ranking within active configurations gives a common scale with no label access.
    for j in (0, 2, 3, 6):
        active = tree if j == 6 else np.ones(len(X), bool)
        z[active, j] = (rankdata(z[active, j], method="average") - 1) / max(1, active.sum() - 1)
    # The linear booster ignores subsampling and tree-only controls.
    z[X[:, 7] == 1, 4] = 0.5  # mark inactive nrounds by the neutral midpoint
    z[linear, 1] = 0.0
    z[X[:, 9] == 1, 5] = 0.0
    z[linear, 5:9] = 0.0
    # Fixed soft prior: stronger shrinkage and extreme row thinning increase the
    # risk of underfitting. No hard exclusions, no preferred row or parameter tuple.
    risk = z[:, 2] ** 2 + z[:, 3] ** 2 + tree * (z[:, 6] ** 2 + (1.0 - z[:, 1]) ** 3)
    prior = XGBOOST["intercept"] - XGBOOST["penalty"] * risk
    # Large step sizes can destabilize boosting. This is only a smooth prior
    # on the initial response; the GP learns residuals from the current run.
    prior -= XGBOOST["eta_penalty"] * tree * z[:, 0] ** 2
    scale = np.where(linear, XGBOOST["linear_sd"], 1.0)
    z *= np.asarray(XGBOOST["kernel_weights"])
    for a in (z, prior, scale):
        a.setflags(write=False)
    return z, prior, scale


class Boost(FeatureDesign):
    def __init__(self, domain, obs):
        self._init(domain, obs, XGBOOST)
        self.z, prior, scale = coordinates(domain)
        train = self.train
        r2 = cdist(self.z, self.z[train], metric="sqeuclidean")
        r2 *= -0.5 / self.spec["length"] ** 2
        np.exp(r2, out=r2)
        mean, sd = posterior(
            r2, train, (self.y - prior[train]) / scale[train], self.spec["jitter"] / scale[train] ** 2, 0.0
        )
        t = sum(o.step > 0 for o in obs)
        phase = sum(t >= n for n in self.spec["phase_ends"])
        bonus = self.spec["bonus"][phase]
        self.acq = prior + scale * (mean + bonus * sd)
        # A symmetric count bonus protects the less observed model family.
        # No target, Y threshold, seed number or fixed winner is used here.
        family = self.z[:, -1].astype(int)
        counts = np.bincount(family[train], minlength=2)
        extra = self.spec["family_bonus"] * np.sqrt(np.log(2.0 + len(train)) / (1.0 + counts))
        self.acq += extra[family]
        self.detail.update(bonus=bonus, phase=phase, family_n=counts.tolist(), family_bonus=extra.tolist())

    def _distance(self, ids, anchor):
        return np.square(self.z[ids] - self.z[anchor]).sum(axis=1)


def compact_codes(domain):
    """A one-to-one codebook of conditional bins. All sorting uses only public X."""
    z, _, _ = coordinates(domain)
    v = z / np.asarray(XGBOOST["kernel_weights"])
    # Put the booster first. Remaining digits use the active coordinates in
    # the documented order. Deciles avoid allocating nine tenths of the
    # sampling alphabet to the sparse tail of a log-scaled parameter.
    q = np.minimum((10 * v[:, [0, 2, 3, 4, 1, 5, 6, 7, 8]]).astype(int), 9)
    codes = ["".join(map(str, row)) for row in np.column_stack((v[:, 9].astype(int), q)).tolist()]
    groups = {}
    for i, k in enumerate(codes):
        groups.setdefault(k, []).append(i)
    for code, ids in groups.items():
        if len(ids) > 1:
            width = len(str(len(ids) - 1))
            for j, i in enumerate(sorted(ids, key=lambda k: tuple(domain.X[k]))):
                codes[i] = code + str(j).zfill(width)
    if len(set(codes)) != len(domain.X):
        raise ValueError("Ambiguous HPO-B compact code")
    return codes


SCHEME = (
    "First digit 0=tree, 1=linear. Next digits encode eta, lambda, alpha, rounds, "
    "subsample, depth, child weight, columns per tree and per level. "
    "Use 0..9 low to high, quantile bins for skewed parameters. "
    "Tree-only digits are zero for linear. Extra digits distinguish ties."
)


def compact_view(domain):
    from copy import copy

    d = copy(domain)
    d.codes = compact_codes(d)
    d.scheme = SCHEME
    d.compact_boost = True
    return d


def guided_prompt(domain, best, h, trust):
    action = (
        "Test a related configuration."
        if h["direction"] == "up"
        else "Try another combination near the observed best."
    )
    return (
        "Maximize XGBoost score. Balance eta with rounds and regularization. " + domain.scheme + "\n"
        f"Observed best E{best.id}: {domain.codes[best.x]} scored {best.y:.5g}.\n"
        f"Unverified {h['id']}: {domain.codes[h['x']]} versus E{h['anchor']} "
        f"may move the score {h['direction']} by at least {h['delta']:.4g}. "
        f"Directional reliability {trust:.3f}. {action}\n"
        "Return only an unused legal code, including leading zeros, followed by a newline.\n"
        "Suggest a candidate.\n"
    )
