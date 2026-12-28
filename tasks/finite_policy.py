"""E0–E3 for finite domains. Never receives an oracle object."""

from string import ascii_uppercase
from engine.planner import FINITE_E3_SYSTEMS, ask
from .table import TITLES


def _hplc_setting(domain, index):
    # The legal code concatenates the six tens digits and then the six units digits.
    code = domain.codes[index]
    levels = " ".join(a + b for a, b in zip(code[:6], code[6:12]))
    values = ", ".join(f"{float(v):.5g}" for v in domain.X[index])
    return f"values [{values}] levels [{levels}] code {code}"


def _hplc_guided(domain, best, anchor, hypothesis, trust):
    """Only the observed best, the hypothesis and its original reference are exposed."""
    h = hypothesis
    lines = [
        "Choose a new HPLC setup for high mean peak area. Balance sample loading with delivery.",
        "Order: sample loop (mL), extra draw (mL), tubing (mL), flow (mL/min), push (Hz), wait (s).",
        "Each level runs from 00 (low) to 99 (high) for that control. The 12-digit code uses "
        "all six tens digits first, then all six units digits.",
        f"Observed best E{best.id} area {best.y:.6g}: {_hplc_setting(domain, best.x)}.",
    ]
    if anchor.id != best.id:
        # A different configuration may have taken the lead during this five-round cycle.
        lines.append(f"Original reference E{anchor.id}: {_hplc_setting(domain, anchor.x)}.")
    lines.extend(
        [
            f"Unverified hypothesis {h['id']} vs E{anchor.id}: area {h['direction']} by at least "
            f"{h['delta']:.5g}. Past directional reliability {trust:.3f}.",
            f"Proposed setup: {_hplc_setting(domain, h['x'])}.",
            (
                "Try the proposed pattern or a nearby variation. Preserve promising volume relationships."
                if h["direction"] == "up"
                else "Avoid the proposed combination. Vary the controls around the observed best instead."
            ),
            "Return one unused 12-digit code and a newline. Keep leading zeros.",
            "Suggest a candidate.",
        ]
    )
    return "\n".join(lines) + "\n"


_TASK_HINTS = {
    "suzuki": (
        "Maximize normalized Suzuki-Miyaura yield. The catalyst is fixed. Five categorical symbols "
        "encode reactant 1, reactant 2, ligand, base and solvent. A and B designate ligands 10 and 11. "
        "Categories are unordered. A small change means replacing one symbol. "
        "Consider ligand, base and solvent compatibility for the reactant pair."
    ),
    "svm": (
        "Maximize normalized SVM score. Match cost to the kernel and its active gamma or degree. "
        "Compare actual coordinates even when rounded codes coincide. The kernel flags form one group."
    ),
    "xgboost": (
        "Maximize normalized XGBoost score. Balance eta with available rounds and alpha with lambda. "
        "Use depth, child weight and sampling together only when active. "
        "For gblinear focus on regularization and eta. The booster flags form one group."
    ),
}


def _setting(domain, index):
    """Expose input coordinates only. Omit placeholders and show the active one-hot category."""
    code = domain.codes[index]
    if domain.name == "suzuki":
        return "code " + code
    row = dict(zip(domain.fields, domain.X[index]))
    parts = []
    for name, value in row.items():
        if name.endswith(".na") or row.get(name + ".na", 0):
            continue
        if ".ohe._" in name:
            if value:
                group, label = name.split(".ohe._", 1)
                parts.append(f"{group}={label}")
        else:
            parts.append(f"{name}={float(value):.4g}")
    return "code " + code + " (" + ", ".join(parts) + ")"


def _task_guided(domain, best, anchor, h, trust):
    if domain.name == "hplc":
        return _hplc_guided(domain, best, anchor, h, trust)
    if getattr(domain, "compact_svm", False):
        from .svm_design import guided_prompt

        return guided_prompt(domain, best, h, trust)
    if getattr(domain, "compact_boost", False):
        from .boost_design import guided_prompt

        return guided_prompt(domain, best, h, trust)
    lines = [_TASK_HINTS[domain.name]]
    if domain.name != "suzuki":
        # Use the exact ordered columns of this problem, including missingness indicators.
        lines.extend(
            [
                domain.scheme,
                "Coordinates are scaled. A .na flag of 1 marks an inactive value, omitted in summaries. "
                "INVALID is a legal category. Suffixes only distinguish rows.",
            ]
        )
    lines.append(f"Observed best E{best.id} score {best.y:.7g}: {_setting(domain, best.x)}.")
    if best.id != anchor.id:
        lines.append(f"Original reference E{anchor.id}: code {domain.codes[anchor.x]}.")
    lines.append(
        f"Unverified hypothesis {h['id']} vs E{anchor.id}: score {h['direction']}. "
        f"Validation threshold {h['delta']:.5g}. Past directional reliability {trust:.3f}."
    )
    lines.append("Proposed configuration: " + _setting(domain, h["x"]) + ".")
    if domain.name == "suzuki":
        changed = [key for key, a, b in zip(domain.fields, domain.X[anchor.x], domain.X[h["x"]]) if a != b]
        lines.append("Change from original reference: " + ", ".join(changed) + ".")
    if h["direction"] == "up":
        lines.append("Explore this pattern or a related unused configuration. Even a small gain helps.")
    else:
        lines.append("Explore an alternative around the observed best. Avoid the proposed combination.")
    lines.extend(
        ["Return only one unused legal code and a newline. Keep all leading zeros.", "Suggest a candidate."]
    )
    return "\n".join(lines) + "\n"


class Policy:
    def __init__(self, domain, method, cfg, arm, path):
        if method not in ("E0", "E1", "E2", "E3"):
            raise ValueError(f"Unknown finite-task method: {method}")
        self.d, self.method, self.cfg, self.arm, self.path = domain, method, cfg, arm, path
        self.hypotheses = []
        self.base = (
            f"Optimize {TITLES[domain.name]}. Maximize the objective. Choose a new configuration.\n"
            f"{domain.scheme}\nOutput only a legal code and a newline.\n"
        )

    def plan(self, obs, step, pool):
        d, cfg = self.d, self.cfg
        raw = self.base + "Suggest a candidate.\n"
        t = step - cfg["warmup_rounds"]
        if self.method == "E0" or t <= 0:
            return [("free", raw, pool)], None, (None if self.method == "E0" else dict(warmup=True))
        task_e3 = self.method == "E3" and d.name in FINITE_E3_SYSTEMS
        best = max(obs, key=lambda o: o.y)
        # Explicit Actor memory is independent of the evidence sent to the Planner.
        short = ""
        if self.method in ("E1", "E3"):
            short = f"Observed best E{best.id} code {d.codes[best.x]} score {best.y:.6g}. Explore alternatives.\n"
        if self.method == "E1":
            n = pool // 2
            guided = self.base + short + "Suggest a candidate.\n"
            return (
                [("free", raw, pool - n), ("guided", guided, n)],
                None,
                dict(
                    evidence=[best.id],
                    anchor=best.id,
                    actor_best_id=best.id,
                    memory_mode="top1",
                    ratio=n / pool,
                ),
            )
        # E2 and E3 share the evidence, menu, schedule, branch allocation and probe.
        # E2 gives the Actor the reference and proposal in the hypothesis, with no
        # separate observed-best record or score, including when FREE_CONTEXT=1.
        visible = list(dict.fromkeys([best, *obs[-cfg["basic_recent"] :]]))
        blocked = {o.x for o in obs}
        for h in self.hypotheses:
            if h["status"] == "pending" and step > h["expires"]:
                h["status"] = "expired"
        log = dict(
            evidence=[o.id for o in visible],
            anchor=best.id,
            memory_mode="top1" if short else "none",
            planner_memory_mode="best_recent",
        )
        if short:
            log["actor_best_id"] = best.id
        if (t - 1) % cfg["planner_every"] == 0:
            menu = d.near(best.x, blocked)
            options = {}
            for k, i in zip(ascii_uppercase, menu):
                changed = [f for f, a, b in zip(d.fields, d.X[best.x], d.X[i]) if a != b]
                options[k] = dict(field=changed, value=d.describe(i), bounds=None)
            # On a raw-scale instrument use observed range only, without looking at table extrema.
            delta = cfg["delta"]
            if d.name == "hplc":
                delta *= max(1.0, best.y - min(o.y for o in obs))
            req = dict(
                task=TITLES[d.name],
                observations=[dict(id=o.id, y=o.y, **d.describe(o.x)) for o in visible],
                evidence=log["evidence"],
                anchor=best.id,
                minimum_change=delta,
                options=options,
            )
            cache = self.path / "planner" / f"{step:04d}.json"
            if task_e3:
                result = ask(req, self.arm["service"], cache, system_prompt=FINITE_E3_SYSTEMS[d.name])
            else:
                result = ask(req, self.arm["service"], cache)
            reply = result["answer"]
            i = menu[ascii_uppercase.index(reply["option"])]
            h = dict(
                id=f"H{len(self.hypotheses) + 1}",
                step=step,
                expires=step + cfg["ttl"] - 1,
                status="pending",
                x=i,
                anchor=best.id,
                base=best.y,
                delta=delta,
                **reply,
            )
            self.hypotheses.append(h)
            log.update(new=dict(h), planner=result)
        free = self.base + short + "Suggest a candidate.\n" if short and cfg["free_context"] else raw
        h = self.hypotheses[-1] if self.hypotheses else None
        if not h or h["status"] != "pending":
            return [("free", free, pool)], None, log
        probe = None
        if cfg["probe_every"] and t % cfg["probe_every"] == 0 and h["x"] not in blocked:
            probe = h["x"]
            log["probe_id"] = h["id"]
        pos = sum(g["status"] == "supported" for g in self.hypotheses)
        neg = sum(g["status"] == "refuted" for g in self.hypotheses)
        trust = (pos + 1) / (pos + neg + 2)
        floor = cfg["min_guided_fraction"]
        ratio = floor + (1 - 2 * floor) * trust
        n = round(pool * ratio)
        log.update(active_id=h["id"], reliability=trust, ratio=ratio)
        if task_e3:
            guided = _task_guided(d, best, obs[h["anchor"]], h, trust)
            log["guided_prompt_variant"] = f"{d.name}-e3-v1"
        else:
            anchor = d.codes[obs[h["anchor"]].x]
            hint = (
                f"Unverified hypothesis {h['id']}: moving from {anchor} to {d.codes[h['x']]} "
                f"may move the score {h['direction']} by at least {h['delta']:.5g}. "
                f"Past directional reliability {trust:.3f}. "
            )
            action = (
                "Explore nearby codes." if h["direction"] == "up" else "Seek alternatives to this change."
            )
            guided = self.base + short + hint + action + "\nSuggest a candidate.\n"
        return [("free", free, pool - n), ("guided", guided, n - int(probe is not None))], probe, log

    def feedback(self, o):
        out = []
        for h in self.hypotheses:
            if h["status"] != "pending" or o.step > h["expires"] or h["x"] != o.x:
                continue
            change = o.y - h["base"]
            signed = change if h["direction"] == "up" else -change
            status = (
                "supported"
                if signed >= h["delta"]
                else ("refuted" if signed <= -h["delta"] else "inconclusive")
            )
            h.update(change=change, status=status, observed_step=o.step, observation=o.id)
            out.append(dict(h))
        return out
