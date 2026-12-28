"""Stratify the *unlabelled* free proposal domain, without scoring a larger batch.

HPLC uses tubing-volume quantiles. Suzuki partitions by reactant pair. XGBoost
uses the booster family and learning-rate quantiles. Within
each disjoint group the top-down token distribution is entirely the Actor's.
All available rows remain eligible, including the tails of continuous ranges.
"""

from collections import Counter
from math import ceil
from itertools import chain
import numpy as np
import torch
import torch.nn.functional as F

COVERAGE = dict(
    hplc="tubing_quantiles_loop_cap",
    suzuki="reactant_pairs_marginal_caps",
    xgboost="booster_eta_stratified",
    svm="kernel_cost_stratified",
)
# Alphabet sizes at balanced coordinates. Caps apply only to free proposals.
# If a prefix has no remaining child below the quota, prefer its least used
# child. This cannot invalidate the pool or trigger any extra sampling.
CARDINALITY = {"hplc": {0: 10}, "suzuki": {2: 12, 3: 8, 4: 4}}


def partition(domain, count, exclude, rng):
    available = np.ones(len(domain.codes), bool)
    available[list(exclude)] = False
    if count < 1 or available.sum() < count:
        raise ValueError("Cannot partition this free branch")
    ids = np.flatnonzero(available)
    if domain.name == "hplc":
        j = domain.fields.index("tubing_volume")
        ordered = ids[np.argsort(domain.X[ids, j], kind="stable")]
        return [g.tolist() for g in np.array_split(ordered, count)]
    if domain.name == "svm":
        from .svm_design import partition as svm_partition

        return svm_partition(domain, ids, count, rng)
    if domain.name == "xgboost":
        # Preserve a full-support free route. The groups depend on X and
        # availability only. Every row appears in exactly one eligible set.
        if count == 1:
            return [ids.tolist()]
        family = domain.X[ids, domain.fields.index("booster.ohe._gblinear")]
        col = domain.fields.index("eta")
        n_tree = count // 2 + int(count % 2 and rng.integers(2))
        partitions = []
        for b, n in ((0, n_tree), (1, count - n_tree)):
            part = ids[family == b]
            if len(part) < n:
                raise ValueError("Too few distinct inputs for booster stratification")
            ordered = part[np.argsort(domain.X[part, col], kind="stable")]
            partitions.extend(g.tolist() for g in np.array_split(ordered, n))
        rng.shuffle(partitions)
        return partitions
    if domain.name != "suzuki":
        raise ValueError(domain.name)
    groups = {}
    for i in ids.tolist():
        key = tuple(domain.X[i, :2])
        groups.setdefault(key, []).append(i)
    bins = list(groups.values())
    rng.shuffle(bins)
    if len(bins) < count:
        # With 16 positions and 15 pairs, split one pair across two positions.
        # No group can force a repeated condition since the split is disjoint.
        while len(bins) < count:
            j = max(range(len(bins)), key=lambda k: len(bins[k]))
            source = bins.pop(j)
            rng.shuffle(source)
            bins.extend([source[::2], source[1::2]])
    elif len(bins) > count:
        bins = [list(chain.from_iterable(bins[j::count])) for j in range(count)]
    return bins


@torch.no_grad()
def stratified_draw(lm, prompt, count, domain, exclude, seed, step):
    rng = np.random.default_rng([int(seed), int(step), 2761])
    rows = partition(domain, count, exclude, rng)
    grammar = lm.grammar
    lm.use("actor")
    tokens = lm.tensor([lm.encode(prompt)])
    cache = None
    head = lm.model.lm_head
    w = head.weight[grammar.device_ids]
    b = None if head.bias is None else head.bias[grammar.device_ids]
    depth = 0
    while any(len(r) > 1 for r in rows):
        out = lm.model.model(input_ids=tokens, past_key_values=cache, use_cache=True)
        last = out.last_hidden_state[:, -1, :]
        cache = out.past_key_values
        if last.shape[0] == 1 and count > 1:
            cache.batch_repeat_interleave(count)
            last = last.expand(count, -1)
        logits = F.linear(last, w, b).float() / lm.cfg["temperature"]
        gumbel = (logits - torch.empty_like(logits).exponential_().log()).cpu().tolist()
        seen = Counter()
        xgb = domain.name == "xgboost"
        width = CARDINALITY.get(domain.name, {}).get(depth)
        cap = ceil(count / width) if width else count
        if xgb and 2 <= depth <= 9:
            # Keep the remaining controls from collapsing to one popular digit.
            # Do not count inert zeros of linear boosters in tree-only quotas.
            width = 10
            cap = ceil((count if depth < 5 else sum(domain.codes[r[0]][0] == "0" for r in rows)) / width)
        svm = domain.name == "svm"
        if svm and depth == 2:
            width = 10
            cap = max(1, ceil(sum(domain.codes[r[0]][0] == "0" for r in rows) / width))
        order = rng.permutation(count).tolist() if xgb or svm else range(count)
        next_token = [lm.pad] * count
        for j in order:
            r = rows[j]
            quota = not (xgb and depth >= 5 and domain.codes[r[0]][0] == "1")
            if svm and domain.codes[r[0]][0] != "0":
                quota = False
            if len(r) == 1:
                if quota and width and depth < len(domain.codes[r[0]]):
                    seen[grammar.lookup[domain.codes[r[0]][depth]]] += 1
                continue
            children = {}
            for i in r:
                symbol = domain.codes[i][depth]
                children.setdefault(grammar.lookup[symbol], []).append(i)
            choices = [k for k in sorted(children) if not quota or seen[k] < cap]
            if not choices:
                minimum = min(seen[k] for k in children)
                choices = [k for k in sorted(children) if seen[k] == minimum]
            k = max(choices, key=lambda k: gumbel[j][k])
            if quota:
                seen[k] += 1
            rows[j] = children[k]
            next_token[j] = grammar.ids[k]
        tokens = lm.tensor(next_token)[:, None]
        depth += 1
    points = [r[0] for r in rows]
    answers = [[grammar.ids[grammar.lookup[c]] for c in domain.codes[x]] + grammar.newline for x in points]
    lm.last_batches = [dict(t=lm.cfg["temperature"], raw=points, coverage=COVERAGE[domain.name])]
    return points, answers, len(points)
