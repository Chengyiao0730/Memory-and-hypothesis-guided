"""Deep kernel GP (with optional Semantic-Numeric Residual ARD kernel), UCB pairs, and weighted IPO."""
import math
import numpy as np
import torch
from torch import nn


class GP(nn.Module):
    def __init__(self, device, tab_dim=0, categorical=False):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor([0., 0., -3., 0.], device=device, dtype=torch.double))
        self.start_length = None
        self.tab_dim = int(tab_dim)
        self.categorical = bool(categorical)
        if self.tab_dim > 0:
            # Residual ARD kernel parameters learned jointly with LLM deep kernel via exact MLL.
            self.tab_log_var = nn.Parameter(torch.tensor(0., device=device, dtype=torch.double))
            self.tab_log_ls = nn.Parameter(torch.zeros(self.tab_dim, device=device, dtype=torch.double))
        else:
            self.register_parameter('tab_log_var', None)
            self.register_parameter('tab_log_ls', None)

    @staticmethod
    def scale(z, bounds):
        lo, hi = bounds
        return 1.9 * (z.clamp(lo, hi) - lo) / (hi - lo).clamp_min(1e-9) - .95

    def _llm_kernel(self, a, b):
        r = torch.cdist(a, b, compute_mode='donot_use_mm_for_euclid_dist')
        if self.start_length is None:
            self.start_length = r.detach()[r > 0].median().nan_to_num(1.).clamp_min(1e-4)
        ls = self.start_length * self.raw[0].clamp(-3.0, 3.0).exp()
        d = math.sqrt(5.) * r / ls
        return self.raw[1].clamp(-4.0, 4.0).exp() * (1 + d + d.square() / 3) * torch.exp(-d)

    def _tab_kernel(self, ua, ub):
        var = self.tab_log_var.clamp(-4.0, 4.0).exp()
        if self.categorical:
            # Exact PSD product-of-categoricals exponential Hamming ARD kernel.
            ell = self.tab_log_ls.clamp(-2.0, 2.5).exp()
            inv_ell2 = 1.0 / ell.square()
            diff = (ua[:, None, :] != ub[None, :, :]).to(dtype=torch.double)
            weighted = (diff * inv_ell2[None, None, :]).sum(dim=-1)
            return var * torch.exp(-weighted)
        # Exact PSD Matérn 5/2 ARD kernel on clean active coordinates.
        ell = self.tab_log_ls.clamp(-2.5, 2.5).exp()
        r = torch.cdist(ua / ell[None, :], ub / ell[None, :], compute_mode='donot_use_mm_for_euclid_dist')
        d = math.sqrt(5.) * r
        return var * (1 + d + d.square() / 3) * torch.exp(-d)

    def kernel(self, a, b, ua=None, ub=None):
        k = self._llm_kernel(a, b)
        if self.tab_dim > 0 and ua is not None and ub is not None:
            k = k + self._tab_kernel(ua, ub)
        return k

    def prior_variance(self):
        v = self.raw[1].clamp(-4.0, 4.0).exp()
        if self.tab_dim > 0:
            v = v + self.tab_log_var.clamp(-4.0, 4.0).exp()
        return v

    def condition(self, z, y, u=None, regularize=False):
        z = z.double()
        bounds = (z.min().detach(), z.max().detach())
        x = self.scale(z, bounds)
        k_base = self.kernel(x, x, u, u)
        k_sym = (k_base + k_base.T) / 2
        noise = self.raw[2].clamp(-8.0, 2.0).exp()
        eye = torch.eye(len(y), device=y.device, dtype=y.dtype)
        chol = None
        for jitter in (1e-6, 1e-5, 1e-4, 1e-3):
            try:
                chol = torch.linalg.cholesky(k_sym + (noise + jitter) * eye)
                break
            except RuntimeError:
                continue
        if chol is None:
            chol = torch.linalg.cholesky(k_sym + (noise + 1e-2) * eye)
        delta = y - self.raw[3]
        alpha = torch.cholesky_solve(delta[:, None], chol)
        nll = (.5 * (delta @ alpha[:, 0]) + chol.diag().log().sum() + .5 * len(y) * math.log(2 * math.pi)) / len(y)
        if regularize and self.tab_dim > 0:
            # Weak LogNormal prior centered at lengthscale=1 to prevent small-n overfitting.
            reg = 0.02 * (self.tab_log_ls.square().mean() + self.raw[0].square())
            reg = reg + 0.01 * (self.raw[1].square() + self.tab_log_var.square())
            nll = nll + reg / max(len(y), 1)
        return nll, (x, bounds, chol, alpha, u)

    def predict(self, state, z, u=None):
        x, bounds, chol, alpha, u_train = state
        test = self.scale(z.double(), bounds)
        k = self.kernel(x, test, u_train, u)
        mu = k.T @ alpha[:, 0] + self.raw[3]
        proj = torch.linalg.solve_triangular(chol, k, upper=False)
        sd = (self.prior_variance() - proj.square().sum(0)).clamp_min(1e-12).sqrt()
        return mu, sd


class Critic:
    def __init__(self, lm, obs, cfg):
        self.lm = lm
        self.domain = getattr(lm.task.oracle, 'domain', None) if cfg.get('residual_critic', False) else None
        self.texts = [lm.fmt(o.x) for o in obs]
        self.obs_x = [o.x for o in obs]
        if self.domain is not None:
            self.tab_dim = self.domain.cat_X.shape[1] if self.domain.is_categorical else self.domain.active_z.shape[1]
            self.gp = GP(lm.device, tab_dim=self.tab_dim, categorical=self.domain.is_categorical)
            self.u_train = self._features(self.obs_x)
        else:
            self.tab_dim = 0
            self.gp = GP(lm.device)
            self.u_train = None

        y = torch.tensor([o.y for o in obs], device=lm.device, dtype=torch.double)
        self.mean, self.sd = y.mean(), y.std(unbiased=False).clamp_min(1e-6)
        self.y = (y - self.mean) / self.sd
        parts = lm.adapters('critic')
        for part in parts:
            part.reset()
        lm.use('critic', train=True)
        opt = torch.optim.Adam([
            dict(params=parts.parameters(), lr=cfg['critic_lr']),
            dict(params=self.gp.parameters(), lr=cfg['gp_lr']),
        ])
        self.losses = []
        use_reg = self.domain is not None
        for _ in range(cfg['critic_steps']):
            opt.zero_grad(set_to_none=True)
            loss, _ = self.gp.condition(lm.embeddings(self.texts), self.y, u=self.u_train, regularize=use_reg)
            loss.backward()
            nn.utils.clip_grad_norm_([*parts.parameters(), *self.gp.parameters()],
                                     cfg['max_grad_norm'], error_if_nonfinite=True)
            opt.step()
            self.losses.append(float(loss.detach()))
        opt.zero_grad(set_to_none=True)

        # Fast GP-only hyperparameter refinement on frozen adapted embeddings (zero extra LLM forward passes).
        refine_steps = int(cfg.get('gp_refine_steps', 0)) if self.domain is not None else 0
        if refine_steps > 0:
            lm.use('critic')
            with torch.no_grad():
                z_fixed = lm.embeddings(self.texts).detach()
            gp_opt = torch.optim.Adam(self.gp.parameters(), lr=cfg['gp_lr'])
            for _ in range(refine_steps):
                gp_opt.zero_grad(set_to_none=True)
                loss, _ = self.gp.condition(z_fixed, self.y, u=self.u_train, regularize=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.gp.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
                gp_opt.step()
            gp_opt.zero_grad(set_to_none=True)
            self.losses.append(float(loss.detach()))

    def _features(self, points):
        if self.domain is None:
            return None
        if self.domain.is_categorical:
            arr = self.domain.cat_X[points]
            return torch.tensor(arr, device=self.lm.device, dtype=torch.long)
        arr = self.domain.active_z[points]
        return torch.tensor(arr, device=self.lm.device, dtype=torch.double)

    def ard_weights(self):
        """Return data-driven per-feature precision weights (1 / ell_d^2), normalized to mean 1."""
        if self.domain is None or self.gp.tab_log_ls is None:
            return None
        lo, hi = (-2.0, 2.5) if self.domain.is_categorical else (-2.5, 2.5)
        with torch.no_grad():
            ell = self.gp.tab_log_ls.detach().clamp(lo, hi).exp().cpu().numpy()
        w = 1.0 / np.square(np.maximum(ell, 1e-3))
        w = w / max(float(w.mean()), 1e-12)
        return np.clip(w, 0.05, 20.0)

    def kernel_summary(self):
        if self.domain is None:
            return None
        lo, hi = (-2.0, 2.5) if self.domain.is_categorical else (-2.5, 2.5)
        with torch.no_grad():
            return dict(
                var_llm=float(self.gp.raw[1].clamp(-4.0, 4.0).exp().item()),
                var_tab=float(self.gp.tab_log_var.clamp(-4.0, 4.0).exp().item()),
                noise=float(self.gp.raw[2].clamp(-8.0, 2.0).exp().item()),
                ard_lengths=self.gp.tab_log_ls.detach().clamp(lo, hi).exp().cpu().tolist(),
            )

    @torch.no_grad()
    def score(self, points):
        self.lm.use('critic')
        _, state = self.gp.condition(self.lm.embeddings(self.texts), self.y, u=self.u_train, regularize=False)
        u_test = self._features(points)
        mu, sd = self.gp.predict(state, self.lm.embeddings([self.lm.fmt(x) for x in points]), u=u_test)
        return (mu * self.sd + self.mean).tolist(), (sd * self.sd).tolist()


def preferences(mu, sd, cfg):
    """Input contains natural actor draws only. An odd-sized pool drops its median."""
    acq = np.asarray(mu) + math.sqrt(cfg['ucb_beta']) * np.asarray(sd)
    rank = sorted(range(len(acq)), key=lambda i: -acq[i])
    margin = cfg['margin_sd'] * acq.std()
    n = len(rank) // 2
    pairs = []
    for win in rank[:n]:
        possible = []
        for lose in rank[-n:]:
            gap = mu[win] - mu[lose]
            if gap <= 0 or acq[win] - acq[lose] < margin:
                continue
            z = gap / max(math.hypot(sd[win], sd[lose]), 1e-12)
            possible.append((win, lose, min(z, 1.)))
        pairs.extend(sorted(possible, key=lambda p: -p[2])[:cfg['cap']])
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

    actor = lm.adapters('actor')
    opt = optimizer if optimizer is not None else torch.optim.AdamW(actor.parameters(), lr=cfg['actor_lr'], weight_decay=0.)
    lm.use(None)
    unique = sorted({i for w, l, _ in pairs for i in (w, l)})
    with torch.no_grad():
        ref = dict(zip(unique, score(unique).unbind()))
    lm.use('actor', train=True)
    losses = []
    for epoch in range(cfg['ipo_epochs']):
        order = torch.randperm(len(pairs)).tolist()
        for j in range(0, len(order), cfg['pair_batch']):
            chunk = [pairs[i] for i in order[j:j + cfg['pair_batch']]]
            ids = sorted({i for w, l, _ in chunk for i in (w, l)})
            local = {i: k for k, i in enumerate(ids)}
            sub = [(local[w], local[l], weight) for w, l, weight in chunk]
            opt.zero_grad(set_to_none=True)
            current = score(ids)
            loss = ipo_loss(current, torch.stack([ref[i] for i in ids]), sub, cfg['ipo_beta'])
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
            if trace is not None:
                trace.append(loss.detach())
            opt.step()
            losses.append(float(loss.detach()))
    opt.zero_grad(set_to_none=True)
    lm.use('actor')
    return losses
