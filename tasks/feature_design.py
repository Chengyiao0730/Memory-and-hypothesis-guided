"""Optional on-policy support from measured outcomes and public features only.

The free Actor always has the full unseen domain. The guided Actor samples
without replacement on a smaller support; IPO still uses complete codes.
No ground-truth arrays, row scores, task extrema or seed numbers are inputs.
"""

from copy import copy
from math import sqrt
import numpy as np
from scipy.linalg import cho_solve, solve_triangular

SUZUKI = dict(
    name="suzuki-stratified-v2",
    support=16,
    shortlist=64,
    jitter=0.10,
    scale=0.25,
    prior=0.5,
    bonus=0.35,
    feature_weight=0.85,
)


def options(task):
    if task == "suzuki":
        return dict(SUZUKI)
    if task == "xgboost":
        from .boost_design import XGBOOST

        return dict(XGBOOST)
    if task == "svm":
        from .svm_design import SVM

        return dict(SVM)
    raise ValueError(task)


def update(domain, obs):
    if domain.name == "suzuki":
        return Suzuki(domain, obs)
    if domain.name == "xgboost":
        from .boost_design import Boost

        return Boost(domain, obs)
    if domain.name == "svm":
        from .svm_design import SVMDesign

        return SVMDesign(domain, obs)
    raise ValueError(domain.name)


def standard(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / max(1.0e-10, x.std())


def posterior(kernel, train_ids, y, noise, prior):
    """Unit marginal variance. The second axis indexes observed rows."""
    gram = kernel[train_ids]
    L = np.linalg.cholesky((gram + gram.T) * 0.5 + np.diag(np.broadcast_to(noise, len(y))))
    weights = cho_solve((L, True), y - prior, check_finite=False)
    out = prior + kernel @ weights
    p = solve_triangular(L, kernel.T, lower=True, check_finite=False)
    return out, np.sqrt(np.maximum(0.0, 1.0 - np.einsum("ij,ij->j", p, p)))


class FeatureDesign:
    def _init(self, domain, obs, spec):
        self.domain, self.spec = domain, spec
        self.train = np.asarray([o.x for o in obs], int)
        self.y = np.asarray([o.y for o in obs], float)
        if len(set(self.train)) != len(obs) or not np.isfinite(self.y).all():
            raise ValueError("Invalid observation history")
        self.detail = dict(variant=spec["name"], n_observed=len(obs))

    def _best(self, exclude, count):
        valid = np.isfinite(self.acq)
        valid[list(exclude)] = False
        if valid.sum() < count:
            raise ValueError("Insufficient unobserved support")
        scores = np.where(valid, self.acq, -np.inf)
        cut = np.partition(scores, -count)[-count]
        pool = np.flatnonzero(scores >= cut).tolist()
        return sorted(pool, key=lambda i: (-scores[i], self.domain.codes[i]))[:count]

    def _distance(self, ids, anchor):
        return np.count_nonzero(self.domain.X[ids] != self.domain.X[anchor], axis=1)

    def _menu(self, anchor, blocked, k=10):
        ids = self._best(blocked, max(self.spec["shortlist"], k))
        distances = self._distance(ids, anchor)
        order = sorted(range(len(ids)), key=lambda j: (distances[j], j))
        menu = [ids[j] for j in order[:k]]
        self.detail["planner_menu"] = menu
        return menu

    def planner_domain(self):
        d = copy(self.domain)
        d.near = self._menu
        return d

    def guided(self, exclude, count):
        size = max(count, self.spec["support"])
        ids = self._best(exclude, size)
        return None, dict(allowed=ids, count=count, k=size, metric=self.spec["name"])

    def rank(self, points, mu, sd, beta):
        aux = self.acq[points]
        learned = np.asarray(mu) + sqrt(beta) * np.asarray(sd)
        w = self.spec["feature_weight"]
        combined = w * standard(aux) + (1 - w) * standard(learned)
        if not np.isfinite(combined).all():
            raise ValueError("Nonfinite acquisition")
        self.detail.update(rule="joint_ucb", feature=aux.tolist(), joint=combined.tolist())
        return int(np.argmax(combined))


class Suzuki(FeatureDesign):
    def __init__(self, domain, obs):
        self._init(domain, obs, SUZUKI)
        if list(domain.fields) != [
            "reactant_1_smiles",
            "reactant_2_smiles",
            "catalyst_smiles",
            "ligand_smiles",
            "reagent_1_smiles",
            "solvent_1_smiles",
        ]:
            raise ValueError("Unexpected Suzuki columns")
        # Hamming kernel with one additional categorical factor for the reactant pair.
        # Every category is exchangeable. Codes have no numeric order in the model.
        X = domain.X
        distances = np.zeros((len(X), len(obs)), np.float64)
        for j in (0, 1, 3, 4, 5):
            distances += X[:, None, j] != X[self.train, j]
        distances += (X[:, None, 0] != X[self.train, 0]) | (X[:, None, 1] != X[self.train, 1])
        mu, sd = posterior(
            np.exp(-self.spec["scale"] * distances),
            self.train,
            self.y,
            self.spec["jitter"],
            self.spec["prior"],
        )
        self.acq = mu + self.spec["bonus"] * sd


def restricted_draw(lm, prompt, count, domain, support):
    # Same allowed prefixes as removing the complement from the full trie.
    # Importantly, decode back into global IDs before ranking or validation.
    from .trie import FiniteGrammar

    if not count <= len(support) == len(set(support)):
        raise ValueError("Invalid restricted support")
    trie = FiniteGrammar(lm, [domain.codes[i] for i in support])
    lm.use("actor")
    picked, answers = trie.draw_excluding(lm, prompt, count, [], lm.cfg["temperature"])
    points = [support[i] for i in picked]
    lm.last_batches = [dict(t=lm.cfg["temperature"], raw=points)]
    return points, answers, len(points)
