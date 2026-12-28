"""E0–E3 policies for finite domains: structured episodic memory, multi-scale generative menu,
hypothesis-anchored guided subspace, adaptive threshold, and domain-grounded prompts.
Never receives an oracle object or unobserved objective scores.
"""
from itertools import combinations
from string import ascii_uppercase
import numpy as np
from engine.planner import FINITE_E3_SYSTEMS, ask
from .table import TITLES


_ACTOR_HINTS = {
    'hplc': (
        'Optimize an automated HPLC injection setup to maximize chromatographic peak area. '
        'Preserve favorable volume alignment (sample_loop, additional_volume, tubing_volume) '
        'while balancing sample_flow, push_speed, and wait_time.'
    ),
    'suzuki': (
        'Optimize a Pd(OAc)2-catalyzed Suzuki-Miyaura reaction to maximize normalized yield. '
        'Match ligand, base, and solvent to the reactant pair (electrophile halide/triflate + boron nucleophile). '
        'Small steps replace one component at a time.'
    ),
    'svm': (
        'Optimize an SVM classifier on HPO-B to maximize normalized validation score. '
        'Match regularization cost to the chosen kernel (R=rbf with gamma, P=polynomial with degree, L=linear).'
    ),
    'xgboost': (
        'Optimize an XGBoost classifier on HPO-B to maximize normalized validation score. '
        'Select booster first (T=gbtree or L=gblinear), balance learning rate eta with nrounds, '
        'and tune tree capacity (max_depth, min_child_weight) and regularization (subsample, colsample, alpha, lambda).'
    ),
}


def adaptive_delta(obs, cfg):
    """Observed-history-only directional verification threshold (adapts across raw and plateau scales)."""
    ys = np.asarray([o.y for o in obs], dtype=float)
    iqr = float(np.quantile(ys, 0.75) - np.quantile(ys, 0.25))
    span = float(ys.max() - ys.min())
    return max(0.05 * iqr, 0.01 * span, 1e-4)


def _find_contrasts(domain, obs, best, count):
    """Find high-signal low-change observed pairs sharing regime to inform Planner causal reasoning."""
    max_diff = 1 if domain.is_categorical else 2
    pairs = []
    for a, b in combinations(obs, 2):
        if domain.regime[a.x] != domain.regime[b.x]:
            continue
        changed = domain.changed_fields(a.x, b.x)
        if not (1 <= len(changed) <= max_diff):
            continue
        lo, hi = (a, b) if a.y <= b.y else (b, a)
        gap = hi.y - lo.y
        if gap <= 1e-9:
            continue
        involves_best = int(a.id == best.id or b.id == best.id)
        pairs.append((involves_best, -len(changed), gap, lo, hi, changed))
    pairs.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    return [(lo, hi, ch) for _, _, _, lo, hi, ch in pairs[:count]]


def _build_guided_prompt(domain, best, anchor, h, trust, contrast_note=None):
    lines = [_ACTOR_HINTS[domain.name], domain.scheme]
    lines.append(f'Observed best E{best.id} (score {best.y:.6g}): {domain.actor_summary(best.x)}.')
    if best.id != anchor.id:
        lines.append(f'Hypothesis reference E{anchor.id} (score {anchor.y:.6g}): {domain.actor_summary(anchor.x)}.')
    if contrast_note:
        lines.append(contrast_note)
    changed = domain.changed_fields(anchor.x, h['x'])
    lines.append(
        f'Unverified hypothesis {h["id"]} vs E{anchor.id}: expected score {h["direction"]} '
        f'(threshold {h["delta"]:.5g}; recent reliability {trust:.3f}).'
    )
    lines.append(f'Proposed target: {domain.actor_summary(h["x"])}.')
    if changed:
        lines.append('Changed controls vs reference: ' + ', '.join(changed) + '.')
    if h['direction'] == 'up':
        lines.append('Explore this proposed pattern or close high-potential variations around the observed best.')
    else:
        lines.append('Avoid the proposed shift; explore alternative promising settings around the observed best.')
    lines.append('Return only one unused legal code and a newline. Keep all leading zeros.')
    lines.append('Suggest a candidate.')
    return '\n'.join(lines) + '\n'


class Policy:
    def __init__(self, domain, method, cfg, arm, path):
        if method not in ('E0', 'E1', 'E2', 'E3'):
            raise ValueError(f'Unknown finite-task method: {method}')
        self.d, self.method, self.cfg, self.arm, self.path = domain, method, cfg, arm, path
        self.hypotheses = []
        self.base = (
            f'Optimize {TITLES[domain.name]}. Maximize the objective.\n'
            f'{_ACTOR_HINTS[domain.name]}\n'
            f'{domain.scheme}\n'
            'Output only one unused legal code and a newline. Keep all leading zeros.\n'
        )

    def _retrieve(self, obs, delta, weights):
        """Structured episodic memory matching the main framework (elites, nearby lower, contrasts, verdicts)."""
        d, cfg = self.d, self.cfg
        elites = sorted(obs, key=lambda o: (-o.y, o.id))[:cfg['elite_count']]
        best = elites[0]
        dist_best = d.distances(best.x, weights=weights)
        low = [o for o in obs if o.y <= best.y - delta]
        near_low = sorted(low, key=lambda o: (dist_best[o.x], o.id))[:cfg['near_count']]
        contrasts = _find_contrasts(d, obs, best, cfg['control_pairs'])
        recent = list(obs[-cfg['basic_recent']:])

        roles = {}
        ordered = []
        for tag, group in (
            ('elite', elites),
            ('nearby_lower', near_low),
            ('contrast', [o for lo, hi, _ in contrasts for o in (lo, hi)]),
            ('recent', recent),
        ):
            for o in group:
                if o.id not in roles:
                    roles[o.id] = 'anchor' if o.id == best.id else tag
                    ordered.append(o)

        contrast_rows = [
            dict(lower_id=lo.id, higher_id=hi.id, changed_fields=ch, delta=round(hi.y - lo.y, 6))
            for lo, hi, ch in contrasts
        ]
        verdicts = [
            dict(id=h['id'], anchor=h['anchor'], direction=h['direction'],
                 changed=d.changed_fields(obs[h['anchor']].x, h['x']) if h['anchor'] < len(obs) else [],
                 change=round(float(h['change']), 6), status=h['status'])
            for h in self.hypotheses if h['status'] in ('supported', 'refuted', 'inconclusive')
        ][-cfg['recent_outcomes']:]
        return elites, ordered, roles, contrast_rows, verdicts, near_low

    def _build_menu(self, obs, elites, blocked, weights, frontier, k=10):
        """Multi-scale generative 10-option menu (X-only + Actor replay frontier; zero full-table BO)."""
        d = self.d
        best = elites[0]
        chosen = []
        chosen_roles = {}
        used = set(blocked)

        def add(idx, role):
            if idx not in used and len(chosen) < k:
                used.add(idx)
                chosen.append(idx)
                chosen_roles[idx] = role
                return True
            return False

        # 1. Local refinement (4 slots): nearest neighbors around best under learned ARD metric.
        # On Suzuki, prioritize 1-component substitutions first for crisp chemical comparisons.
        if d.is_categorical:
            ham = (d.cat_X != d.cat_X[best.x]).sum(axis=1)
            wdist = d.distances(best.x, weights=weights)
            one_step = [i for i in np.flatnonzero(ham == 1).tolist() if i not in used]
            one_step.sort(key=lambda i: (wdist[i], d.codes[i]))
            for i in one_step[:4]:
                add(i, 'local_refine')
        for i in d.near(best.x, used, k=4, weights=weights):
            if sum(r == 'local_refine' for r in chosen_roles.values()) >= 4:
                break
            add(i, 'local_refine')

        # 2. Multi-anchor / cross-regime (3 slots): neighbors of secondary elites + regime jump.
        target_multi = 3
        added_multi = 0
        for e in elites[1:]:
            if added_multi >= 2:
                break
            for i in d.near(e.x, used, k=2, weights=weights):
                if add(i, 'multi_anchor'):
                    added_multi += 1
                    break

        # Ensure at least one cross-regime option on multi-regime tasks (SVM kernels / XGBoost boosters / Suzuki pairs).
        all_regimes = np.unique(d.regime)
        if len(all_regimes) > 1 and added_multi < target_multi:
            best_reg = d.regime[best.x]
            other_mask = d.regime != best_reg
            dist_all = d.distances(best.x, weights=weights)
            other_ids = [i for i in np.flatnonzero(other_mask).tolist() if i not in used]
            if other_ids:
                # Pick closest cross-regime candidate (or from another elite's regime if distinct).
                other_ids.sort(key=lambda i: (dist_all[i], d.codes[i]))
                # Choose an intermediate neighbor in the alternate regime to avoid trivial duplicates.
                pick = other_ids[min(len(other_ids) - 1, 0)]
                if add(pick, 'cross_regime'):
                    added_multi += 1

        # Fill remaining multi_anchor slots with medium-radius perturbations around best.
        if added_multi < target_multi:
            near_med = d.near(best.x, used, k=min(40, len(d.codes) - len(used)), weights=weights)
            if near_med:
                for pos in (len(near_med) // 2, len(near_med) - 1, len(near_med) // 3):
                    if added_multi >= target_multi:
                        break
                    if add(near_med[pos], 'multi_anchor'):
                        added_multi += 1

        # 3. Actor replay frontier (remaining slots, typically 3): highest Critic-UCB unselected Actor draws!
        if frontier:
            ranked_frontier = sorted(
                ((ucb, idx) for idx, ucb in frontier.items() if idx not in used),
                key=lambda pair: (-pair[0], d.codes[pair[1]]),
            )
            for _, idx in ranked_frontier:
                if len(chosen) >= k:
                    break
                add(idx, 'actor_frontier')

        # Deterministic fallback if early rounds have fewer than 3 frontier points.
        if len(chosen) < k:
            rem_need = k - len(chosen)
            pool = d.near(best.x, used, k=min(max(rem_need * 8, 32), len(d.codes) - len(used)), weights=weights)
            if pool:
                stride = max(1, len(pool) // max(rem_need, 1))
                for idx in pool[::stride]:
                    if len(chosen) >= k:
                        break
                    add(idx, 'multi_anchor')
            for idx in d.near(best.x, used, k=k - len(chosen), weights=weights):
                add(idx, 'local_refine')

        return chosen, chosen_roles

    def reliability(self):
        """Sliding-window directional reliability over the last 6 decisive verdicts."""
        decisive = [g for g in self.hypotheses if g['status'] in ('supported', 'refuted')][-6:]
        pos = sum(g['status'] == 'supported' for g in decisive)
        neg = sum(g['status'] == 'refuted' for g in decisive)
        return (pos + 1) / (pos + neg + 2)

    def guided_support(self, obs, exclude, count, weights=None):
        """Hypothesis-anchored local subspace for the Guided Actor branch (X-only + observed history)."""
        d = self.d
        blocked = set(exclude)
        avail = len(d.codes) - len(blocked)
        if not 0 < count <= avail:
            raise ValueError('Inconsistent guided branch budget')
        best = max(obs, key=lambda o: (o.y, -o.id))
        target_k = 64 if len(d.codes) > 10000 else max(32, count * 4)
        k = min(avail, max(count, target_k))

        h = self.hypotheses[-1] if self.hypotheses else None
        active = h if (h and h['status'] == 'pending') else None

        if active is None:
            support = d.near(best.x, blocked, k=k, weights=weights)
            return support, dict(mode='best_local', anchor_id=best.id, k=len(support))

        if active['direction'] == 'up':
            half = max(count, k // 2)
            around_h = d.near(active['x'], blocked, k=min(avail, half), weights=weights)
            used = blocked | set(around_h)
            rem = max(0, k - len(around_h))
            around_best = d.near(best.x, used, k=min(len(d.codes) - len(used), rem), weights=weights) if rem else []
            support = around_h + around_best
            if len(support) < count:
                extra = d.near(best.x, blocked | set(support), k=count - len(support), weights=weights)
                support.extend(extra)
            return support, dict(mode='hypothesis_up_union', anchor_id=best.id,
                                 hypothesis_id=active['id'], target_x=active['x'], k=len(support))

        # direction == 'down': avoid immediate basin around rejected/negative proposal, search around best.
        avoid_k = min(8, max(0, avail - k))
        avoid = set(d.near(active['x'], blocked, k=avoid_k, weights=weights)) if avoid_k > 0 else set()
        support = d.near(best.x, blocked | avoid, k=k, weights=weights)
        if len(support) < count:
            support = d.near(best.x, blocked, k=max(count, k), weights=weights)
        return support, dict(mode='hypothesis_down_avoid', anchor_id=best.id,
                             hypothesis_id=active['id'], avoided=len(avoid), k=len(support))

    def plan(self, obs, step, pool, weights=None, frontier=None):
        d, cfg = self.d, self.cfg
        raw = self.base + 'Suggest a candidate.\n'
        t = step - cfg['warmup_rounds']
        if self.method == 'E0' or t <= 0:
            return [('free', raw, pool)], None, (None if self.method == 'E0' else dict(warmup=True))

        task_e3 = self.method == 'E3' and d.name in FINITE_E3_SYSTEMS
        best = max(obs, key=lambda o: (o.y, -o.id))
        delta = adaptive_delta(obs, cfg)

        short = ''
        if self.method in ('E1', 'E3'):
            short = f'Observed best E{best.id} (score {best.y:.6g}): {d.actor_summary(best.x)}. Explore promising alternatives.\n'
        if self.method == 'E1':
            n = pool // 2
            guided = self.base + short + 'Suggest a candidate.\n'
            return [('free', raw, pool - n), ('guided', guided, n)], None, dict(
                evidence=[best.id], anchor=best.id, actor_best_id=best.id,
                memory_mode='top1', ratio=n / pool,
            )

        blocked = {o.x for o in obs}
        for h in self.hypotheses:
            if h['status'] == 'pending' and step > h['expires']:
                h['status'] = 'expired'

        if self.method == 'E3':
            elites, visible, roles, contrasts, verdicts, near_low = self._retrieve(obs, delta, weights)
            planner_memory_mode = 'structured_episodic_v3'
        else:
            elites = [best]
            visible = list(dict.fromkeys([best, *obs[-cfg['basic_recent']:]]))
            roles = {o.id: ('anchor' if o.id == best.id else 'recent') for o in visible}
            contrasts, verdicts, near_low = [], [], []
            planner_memory_mode = 'best_recent'

        log = dict(
            evidence=[o.id for o in visible],
            anchor=best.id,
            memory_mode='structured_top1' if short else 'none',
            planner_memory_mode=planner_memory_mode,
            adaptive_delta=delta,
        )
        if short:
            log['actor_best_id'] = best.id

        if (t - 1) % cfg['planner_every'] == 0:
            if self.method == 'E3':
                menu, menu_roles = self._build_menu(obs, elites, blocked, weights, frontier, k=10)
            else:
                menu = d.near(best.x, blocked, k=10, weights=weights)
                menu_roles = {idx: 'local_refine' for idx in menu}
            options = {}
            for letter, idx in zip(ascii_uppercase, menu):
                options[letter] = dict(
                    role=menu_roles[idx],
                    field=d.changed_fields(best.x, idx),
                    value=d.describe(idx),
                    bounds=None,
                )
            req = dict(
                task=TITLES[d.name],
                observations=[dict(id=o.id, role=roles[o.id], y=o.y, **d.describe(o.x)) for o in visible],
                evidence=log['evidence'],
                anchor=best.id,
                minimum_change=delta,
                options=options,
            )
            if contrasts:
                req['contrasts'] = contrasts
            if verdicts:
                req['recent_verdicts'] = verdicts
            cache = self.path / 'planner' / f'{step:04d}.json'
            if task_e3:
                result = ask(req, self.arm['service'], cache, system_prompt=FINITE_E3_SYSTEMS[d.name])
            else:
                result = ask(req, self.arm['service'], cache)
            reply = result['answer']
            idx = menu[ascii_uppercase.index(reply['option'])]
            h = dict(
                id=f'H{len(self.hypotheses) + 1}',
                step=step,
                expires=step + cfg['ttl'] - 1,
                status='pending',
                x=idx,
                anchor=best.id,
                base=best.y,
                delta=delta,
                option_role=menu_roles[idx],
                **reply,
            )
            self.hypotheses.append(h)
            log.update(new=dict(h), planner=result, menu_roles=[menu_roles[i] for i in menu])

        free = self.base + short + 'Suggest a candidate.\n' if short and cfg['free_context'] else raw
        h = self.hypotheses[-1] if self.hypotheses else None
        if not h or h['status'] != 'pending':
            return [('free', free, pool)], None, log

        probe = None
        if cfg['probe_every'] and t % cfg['probe_every'] == 0 and h['x'] not in blocked:
            probe = h['x']
            log['probe_id'] = h['id']

        trust = self.reliability()
        floor = cfg['min_guided_fraction']
        ratio = floor + (1 - 2 * floor) * trust
        n = max(2, min(pool - 2, round(pool * ratio)))
        log.update(active_id=h['id'], reliability=trust, ratio=ratio)

        contrast_note = None
        if near_low:
            lo = near_low[0]
            contrast_note = f'Nearby lower-scoring contrast E{lo.id} (score {lo.y:.6g}): {d.actor_summary(lo.x)}.'

        if task_e3:
            anchor_obs = next((o for o in obs if o.id == h['anchor']), best)
            guided = _build_guided_prompt(d, best, anchor_obs, h, trust, contrast_note=contrast_note)
            log['guided_prompt_variant'] = f'{d.name}-e3-v3'
        else:
            anchor_obs = next((o for o in obs if o.id == h['anchor']), best)
            hint = (
                f'Unverified hypothesis {h["id"]}: moving from {d.codes[anchor_obs.x]} to {d.codes[h["x"]]} '
                f'may move the score {h["direction"]} by at least {h["delta"]:.5g}. '
                f'Past directional reliability {trust:.3f}. '
            )
            action = 'Explore nearby codes.' if h['direction'] == 'up' else 'Seek alternatives to this change.'
            guided = self.base + short + hint + action + '\nSuggest a candidate.\n'

        free_n = pool - n
        guided_n = n - int(probe is not None)
        branches = [('free', free, free_n), ('guided', guided, guided_n)]
        return [b for b in branches if b[2] > 0], probe, log

    def feedback(self, o, obs_history=None):
        out = []
        q75 = None
        if obs_history and len(obs_history) >= 8:
            q75 = float(np.quantile([x.y for x in obs_history], 0.75))
        for h in self.hypotheses:
            if h['status'] != 'pending' or o.step > h['expires'] or h['x'] != o.x:
                continue
            change = o.y - h['base']
            signed = change if h['direction'] == 'up' else -change
            if signed >= h['delta']:
                status = 'supported'
            elif signed <= -h['delta']:
                # Protect against sharp-peak false refutations when the probe lands in the top quartile.
                if h['direction'] == 'up' and q75 is not None and o.y >= q75:
                    status = 'inconclusive'
                    h['high_quartile_hit'] = True
                else:
                    status = 'refuted'
            else:
                status = 'inconclusive'
            h.update(change=change, status=status, observed_step=o.step, observation=o.id)
            out.append(dict(h))
        return out
