"""Catechol policies. E3 uses E2 Planner history and Top-1 Actor memory."""

from itertools import combinations
import random
from statistics import median
from string import ascii_uppercase
from engine.planner import ask
from .benchmark import COLS, RANGES, fmt, legal, same


def base_prompt(space, context=""):
    return f"""You are an expert optimizer. Your goal is to find the optimal conditions to maximize the objective.
Search space:
- SOLVENT A NAME: {", ".join(space[0])}
- SOLVENT B NAME: {", ".join(space[1])}
- SolventB%: [0.0, 1.0]
- Residence Time: [2.0, 15.0]
- Temperature: [175.0, 225.0]
{context}Output format: one suggestion per line, values separated by semicolons in this exact order:
SOLVENT A NAME; SOLVENT B NAME; SolventB%; Residence Time; Temperature
Example:
1,1,1,3,3,3-Hexafluoropropan-2-ol; 2-Methyltetrahydrofuran [2-MeTHF]; 0.50; 8.00; 200.00
Rules:
- Copy parameter values EXACTLY from the lists above.
- Do NOT include parameter names, JSON, quotes, or any other formatting.
- Output ONLY the semicolon-separated values, nothing else.
Suggest a candidate.
"""


def distance(x, y):
    return (
        int(x[0] != y[0])
        + int(x[1] != y[1])
        + sum(abs(a - b) / (hi - lo) for a, b, (lo, hi) in zip(x[2:], y[2:], RANGES))
    ) / 5


def contrast(obs, best, count):
    groups = {}
    for a, b in combinations(obs, 2):
        changed = [j for j in range(5) if a.x[j] != b.x[j]]
        if len(changed) != 1:
            continue
        j = changed[0]
        if a.x[j] > b.x[j]:
            a, b = b, a
        groups.setdefault((j, a.x[j], b.x[j]), []).append((a, b))

    def key(pairs):
        return (any(best in pair for pair in pairs), len(pairs), abs(median(b.y - a.y for a, b in pairs)))

    top = max(groups.values(), key=key, default=[])
    return sorted(top, key=lambda ab: best not in ab)[:count]


def retrieve(obs, hypotheses, cfg):
    delta = cfg["delta"]
    elite = sorted(obs, key=lambda o: -o.y)[: cfg["elite_count"]]
    best = elite[0]
    near = sorted([o for o in obs if o.y <= best.y - delta], key=lambda o: distance(o.x, best.x))[
        : cfg["near_count"]
    ]
    matches = contrast(obs, best, cfg["control_pairs"])
    clues = [*elite, *near, *(o for ab in matches for o in ab)]
    evidence = list(dict.fromkeys(clues))
    notes = [
        "Observed results only. Higher objective is better. Order is A, B, B fraction, time, temperature."
    ]
    for o in evidence:
        tag = (
            "anchor"
            if o == best
            else ("elite" if o in elite else ("nearby lower" if o in near else "control"))
        )
        notes.append(f"E{o.id} ({tag}) {fmt(o.x)} -> {o.y:.5f}")
    if matches:
        for a, b in matches:
            j = next(j for j in range(5) if a.x[j] != b.x[j])
            notes.append(
                f"Matched E{a.id} to E{b.id}: only {COLS[j]} changed, difference {b.y - a.y:+.5f}."
            )
    else:
        notes.append("No single-variable controls yet. Other differences can confound comparisons.")
    recent = [h for h in hypotheses if h["status"] in ("supported", "refuted", "inconclusive")]
    recent.sort(key=lambda h: (distance(tuple(h["x"]), best.x), -h["observed_step"]))
    for h in recent[: cfg["recent_outcomes"]]:
        notes.append(
            f"{h['id']} vs E{h['anchor']}, {fmt(h['x'])}, predicted {h['direction']}, "
            f"observed {h['change']:+.5f} ({h['status']})"
        )
    pending = [h for h in hypotheses if h["status"] == "pending" and h["anchor"] == best.id]
    for h in pending[-cfg["pending_count"] :]:
        notes.append(
            f"Untested {h['id']} vs E{best.id}: {h['field']}={h['value']}, predicted {h['direction']}."
        )
    return best, [o.id for o in evidence], "\n".join(notes) + "\n"


class E0Policy:
    def __init__(self, settings, space):
        self.space = space
        self.hypotheses = []

    def plan(self, obs, step, pool):
        return [("free", base_prompt(self.space), pool)], None, {}

    def feedback(self, obs):
        return []


class Policy:
    def __init__(self, settings, arm, seed, path=None, space=None):
        self.arm, self.seed, self.path, self.space = arm, seed, path, space
        self.cfg = {**settings, **arm["overrides"]}
        self.hypotheses = []

    def proposals(self, best, obs, visible):
        menu = []
        blocked = [o.x for o in obs] + [tuple(h["x"]) for h in self.hypotheses if h["status"] != "expired"]

        def add(j, value):
            x = (*best.x[:j], value, *best.x[j + 1 :])
            if legal(x, self.space) and not any(same(x, z) for z in blocked):
                menu.append((j, x))
                return True
            return False

        for j, step in enumerate(self.cfg["steps"], 2):
            lo, hi = RANGES[j - 2]
            for sign in (-1, 1):
                for mult in (1, 2, 3):
                    value = round(min(hi, max(lo, best.x[j] + sign * step * mult)), 2)
                    if add(j, value):
                        break
        for j in (0, 1):
            levels = list(
                dict.fromkeys([o.x[j] for o in sorted(visible, key=lambda o: -o.y)] + list(self.space[j]))
            )
            for value in levels:
                if add(j, value):
                    break
        return menu

    def plan(self, obs, step, pool):
        arm, cfg = self.arm, self.cfg
        for h in self.hypotheses:
            if h["status"] == "pending" and step > h["expires"]:
                h["status"] = "expired"
        best = max(obs, key=lambda o: o.y)
        warmup = cfg.get("warmup_rounds", 0)
        eid = arm["id"]
        if eid in {"E4", "E5", "E8", "E9"} or eid.startswith(("PLAN_", "PROBE_")):
            eid = "E3"  # Keep the same memory and vary only the requested component.
        if step <= warmup and (eid == "E1" or arm["planner"] or arm["random_probe"]):
            return (
                [("free", base_prompt(self.space), pool)],
                None,
                dict(evidence=[], anchor=best.id, warmup=True),
            )

        # cat_top1_v1
        if eid in ("E1", "E3"):
            short = (
                "Observed best experiment so far (higher is better):\n"
                f"E{best.id} {fmt(best.x)} -> {best.y:.5f}\n"
                "Use this as a reference. Explore alternatives. Do not repeat it.\n"
            )
            if eid == "E1":
                n = pool // 2
                branches = [
                    ("free", base_prompt(self.space), pool - n),
                    ("guided", base_prompt(self.space, short), n),
                ]
                return (
                    branches,
                    None,
                    dict(
                        evidence=[best.id],
                        anchor=best.id,
                        actor_best_id=best.id,
                        ratio=n / pool,
                        memory_mode="cat_top1_v1",
                    ),
                )

        def history(items):
            return (
                "Observed A; B; fraction B; time; temperature -> objective (higher is better)\n"
                + "".join(f"E{o.id} {fmt(o.x)} -> {o.y:.5f}\n" for o in items)
            )

        # E3 shares E2's best + recent history for both Planner evidence and proposals.
        # Keep the structured retrieval logic for all other memory arms.
        if arm["memory"] and eid != "E3":
            best, evidence, notes = retrieve(obs, self.hypotheses, cfg)
        elif arm["raw"]:
            evidence, notes = [o.id for o in obs], history(obs)
        else:
            visible = list(dict.fromkeys([best, *obs[-cfg["basic_recent"] :]]))
            evidence, notes = [o.id for o in visible], history(visible)

        if eid == "E3":
            # Only the best observation goes into the Actor's memory.
            context = short
        elif arm["memory"] or arm["raw"]:
            context = "".join(line for line in notes.splitlines(True) if not line.startswith("Untested "))
        else:
            context = ""
        free_ctx = context if (cfg.get("free_context", True) or not arm["planner"]) else ""
        free = base_prompt(self.space, free_ctx)
        detail = dict(evidence=evidence, anchor=best.id)
        if eid == "E3":
            detail.update(
                planner_memory_mode="cat_e3_v3_best_recent", planner_basic_recent=cfg["basic_recent"]
            )
        plan_step = step - warmup
        due = cfg["probe_every"] > 0 and plan_step > 0 and plan_step % cfg["probe_every"] == 0
        probe = None

        if arm["random_probe"] and due:
            menu = self.proposals(best, obs, [o for o in obs if o.id in evidence])
            if menu:
                _, probe = random.Random(self.seed * 100000 + step).choice(menu)
                detail.update(random_probe=probe, menu=menu)
        if arm["planner"] and plan_step > 0 and (plan_step - 1) % cfg["planner_every"] == 0:
            menu = self.proposals(best, obs, [o for o in obs if o.id in evidence])
            if menu:
                options = {
                    letter: dict(field=COLS[j], value=x[j], bounds=list(RANGES[j - 2]) if j >= 2 else None)
                    for letter, (j, x) in zip(ascii_uppercase, menu)
                }
                request = dict(
                    observations=notes,
                    anchor=best.id,
                    evidence=evidence,
                    minimum_change=cfg["delta"],
                    options=options,
                )
                cache = self.path / "planner" / f"{step:04d}.json" if self.path else None
                log = ask(request, arm["service"], cache)
                reply = log["answer"]
                j, x = menu[ascii_uppercase.index(reply["option"])]
                h = dict(
                    id=f"H{len(self.hypotheses) + 1}",
                    step=step,
                    expires=step + cfg["ttl"] - 1,
                    anchor=best.id,
                    base=best.y,
                    field=COLS[j],
                    value=x[j],
                    x=x,
                    delta=cfg["delta"],
                    status="pending",
                    **reply,
                )
                self.hypotheses.append(h)
                detail.update(new=dict(h), planner=log)

        active = self.hypotheses[-1] if self.hypotheses else None
        if not active or active["status"] != "pending":
            return [("free", free, pool - int(probe is not None))], probe, detail
        if due and not any(same(tuple(active["x"]), o.x) for o in obs):
            probe = tuple(active["x"])
            detail["probe_id"] = active["id"]

        supported = sum(h["status"] == "supported" for h in self.hypotheses)
        refuted = sum(h["status"] == "refuted" for h in self.hypotheses)
        reliability = (supported + 1) / (supported + refuted + 2)
        floor = cfg["min_guided_fraction"]
        ratio = floor + (1 - 2 * floor) * reliability
        if arm["mode"] == "fixed":
            ratio = 0.5
        elif arm["mode"] == "single":
            ratio = 1.0
        free_n = pool - round(pool * ratio)
        guided_n = pool - free_n - int(probe is not None)
        detail.update(active_id=active["id"], reliability=reliability, ratio=ratio)
        hint = (
            f"Unverified prediction {active['id']}, relative to E{active['anchor']} "
            f"({fmt(obs[active['anchor']].x)}): changing only {active['field']} to "
            f"{active['value']} may move the score {active['direction']} by at least {active['delta']}. "
            f"Past direction reliability {reliability:.3f}. "
        )
        if eid == "E3":
            detail.update(
                memory_mode="cat_top1_v1", actor_best_id=best.id, hypothesis_anchor_id=active["anchor"]
            )
            if active["anchor"] == best.id:
                hint = hint.replace(f"({fmt(best.x)})", "(best above)", 1)
        zone = active["region"] if active["region"] is not None else active["value"]
        action = "Explore" if active["direction"] == "up" else "Seek alternatives to"
        guided = base_prompt(self.space, context + hint + f"{action} {active['field']} = {zone}.\n")
        branches = [("free", free, free_n), ("guided", guided, guided_n)]
        return [b for b in branches if b[2] > 0], probe, detail

    def feedback(self, obs):
        results = []
        for h in self.hypotheses:
            if h["status"] != "pending" or obs.step > h["expires"] or not same(tuple(h["x"]), obs.x):
                continue
            change = obs.y - h["base"]
            signed = change if h["direction"] == "up" else -change
            status = (
                "supported"
                if signed >= h["delta"]
                else "refuted"
                if signed <= -h["delta"]
                else "inconclusive"
            )
            h.update(status=status, change=change, observed_step=obs.step, observation=obs.id)
            results.append(dict(h))
        return results
