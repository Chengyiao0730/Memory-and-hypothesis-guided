"""Deep kernel GP fitted by exact marginal likelihood, UCB pairs and weighted IPO."""

import math
import numpy as np
import torch
from torch import nn


class GP(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor([0.0, 0.0, -3.0, 0.0], device=device, dtype=torch.double))
        self.start_length = None

    @staticmethod
    def scale(z, bounds):
        lo, hi = bounds
        return 1.9 * (z.clamp(lo, hi) - lo) / (hi - lo).clamp_min(1e-9) - 0.95

    def kernel(self, a, b):
        r = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")
        if self.start_length is None:
            self.start_length = r.detach()[r > 0].median().nan_to_num(1.0).clamp_min(1e-4)
        d = math.sqrt(5.0) * r / (self.start_length * self.raw[0].exp())
        return self.raw[1].exp() * (1 + d + d.square() / 3) * torch.exp(-d)

    def condition(self, z, y):
        z = z.double()
        bounds = (z.min().detach(), z.max().detach())
        x = self.scale(z, bounds)
        k = self.kernel(x, x)
        k = (k + k.T) / 2 + (self.raw[2].exp() + 1e-6) * torch.eye(len(y), device=y.device, dtype=y.dtype)
        chol = torch.linalg.cholesky(k)
        delta = y - self.raw[3]
        alpha = torch.cholesky_solve(delta[:, None], chol)
        nll = 0.5 * (delta @ alpha[:, 0]) + chol.diag().log().sum() + 0.5 * len(y) * math.log(2 * math.pi)
        return nll / len(y), (x, bounds, chol, alpha)

    def predict(self, state, z):
        x, bounds, chol, alpha = state
        test = self.scale(z.double(), bounds)
        k = self.kernel(x, test)
        mu = k.T @ alpha[:, 0] + self.raw[3]
        proj = torch.linalg.solve_triangular(chol, k, upper=False)
        sd = (self.raw[1].exp() - proj.square().sum(0)).clamp_min(1e-12).sqrt()
        return mu, sd


class Critic:
    def __init__(self, lm, obs, cfg):
        self.lm = lm
        self.gp = GP(lm.device)
        self.texts = [lm.fmt(o.x) for o in obs]
        y = torch.tensor([o.y for o in obs], device=lm.device, dtype=torch.double)
        self.mean, self.sd = y.mean(), y.std(unbiased=False).clamp_min(1e-6)
        self.y = (y - self.mean) / self.sd
        parts = lm.adapters("critic")
        for part in parts:
            part.reset()
        lm.use("critic", train=True)
        opt = torch.optim.Adam(
            [
                dict(params=parts.parameters(), lr=cfg["critic_lr"]),
                dict(params=self.gp.parameters(), lr=cfg["gp_lr"]),
            ]
        )
        self.losses = []
        for _ in range(cfg["critic_steps"]):
            opt.zero_grad(set_to_none=True)
            loss, _ = self.gp.condition(lm.embeddings(self.texts), self.y)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [*parts.parameters(), *self.gp.parameters()], cfg["max_grad_norm"], error_if_nonfinite=True
            )
            opt.step()
            self.losses.append(float(loss.detach()))
        opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def score(self, points):
        self.lm.use("critic")
        _, state = self.gp.condition(self.lm.embeddings(self.texts), self.y)
        mu, sd = self.gp.predict(state, self.lm.embeddings([self.lm.fmt(x) for x in points]))
        return (mu * self.sd + self.mean).tolist(), (sd * self.sd).tolist()


def preferences(mu, sd, cfg):
    """Input contains natural actor draws only. An odd-sized pool drops its median."""
    acq = np.asarray(mu) + math.sqrt(cfg["ucb_beta"]) * np.asarray(sd)
    rank = sorted(range(len(acq)), key=lambda i: -acq[i])
    margin = cfg["margin_sd"] * acq.std()
    n = len(rank) // 2
    pairs = []
    for win in rank[:n]:
        possible = []
        for lose in rank[-n:]:
            gap = mu[win] - mu[lose]
            if gap <= 0 or acq[win] - acq[lose] < margin:
                continue
            z = gap / max(math.hypot(sd[win], sd[lose]), 1e-12)
            possible.append((win, lose, min(z, 1.0)))
        pairs.extend(sorted(possible, key=lambda p: -p[2])[: cfg["cap"]])
    return pairs


def ipo_loss(logs, ref, pairs, beta):
    win, lose, w = zip(*pairs)
    d = logs - ref
    return ((d[list(win)] - d[list(lose)] - 1 / (2 * beta)).square() * logs.new_tensor(w)).mean()


def ipo(lm, prompt, answers, pairs, cfg, optimizer=None, trace=None):
    if not pairs:
        return []
    prompts = [prompt] * len(answers) if isinstance(prompt, str) else prompt
    if len(prompts) != len(answers) or any(prompts[w] != prompts[l] for w, l, _ in pairs):
        raise ValueError("IPO requires a matched prompt within each pair")

    def score(ids):
        groups = {}
        for i in ids:
            groups.setdefault(prompts[i], []).append(i)
        values = {}
        for context, indices in groups.items():
            values.update(zip(indices, lm.logp(context, [answers[i] for i in indices]).unbind()))
        return torch.stack([values[i] for i in ids])

    actor = lm.adapters("actor")
    opt = (
        optimizer
        if optimizer is not None
        else torch.optim.AdamW(actor.parameters(), lr=cfg["actor_lr"], weight_decay=0.0)
    )
    lm.use(None)
    unique = sorted({i for w, l, _ in pairs for i in (w, l)})
    with torch.no_grad():
        ref = dict(zip(unique, score(unique).unbind()))
    lm.use("actor", train=True)
    losses = []
    for epoch in range(cfg["ipo_epochs"]):
        order = torch.randperm(len(pairs)).tolist()
        for j in range(0, len(order), cfg["pair_batch"]):
            chunk = [pairs[i] for i in order[j : j + cfg["pair_batch"]]]
            ids = sorted({i for w, l, _ in chunk for i in (w, l)})
            local = {i: k for k, i in enumerate(ids)}
            sub = [(local[w], local[l], weight) for w, l, weight in chunk]
            opt.zero_grad(set_to_none=True)
            current = score(ids)
            loss = ipo_loss(current, torch.stack([ref[i] for i in ids]), sub, cfg["ipo_beta"])
            if trace is not None:
                trace.append(loss.detach())
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
    opt.zero_grad(set_to_none=True)
    lm.use("actor")
    return losses
