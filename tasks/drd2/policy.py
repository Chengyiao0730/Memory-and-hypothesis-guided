"""SMILES-DRD2 E0 baseline prompt and E3 Tanimoto-memory + RDKit local edit hypothesis policy."""

from itertools import combinations
import random
from string import ascii_uppercase
from engine.planner import ask

PLANNER_SYSTEM = """You plan local medicinal-chemistry modifications for an offline Dopamine D2 receptor (DRD2) activity optimization benchmark.
Maximize the DRD2 activity probability score (range 0 to 1, higher is better).
Use only the provided past observations and input molecular properties. Select one listed structural modification option relative to the anchor.
Predict whether the objective increases or decreases by at least the stated threshold relative to the anchor.
Return only JSON with option (letter), direction (up or down), evidence (nonempty array of supplied integer IDs),
confidence (0 to 1), and region (must be null). Do not add free text."""

# General medicinal-chemistry single-step SMARTS local edits
SMARTS_EDITS = [
    ("add_fluoro", "[cH:1]>>[c:1]F", "Substitute aromatic C-H with fluoro (-F)"),
    ("add_chloro", "[cH:1]>>[c:1]Cl", "Substitute aromatic C-H with chloro (-Cl)"),
    ("add_methyl", "[cH:1]>>[c:1]C", "Substitute aromatic C-H with methyl (-CH3)"),
    ("add_methoxy", "[cH:1]>>[c:1]OC", "Substitute aromatic C-H with methoxy (-OCH3)"),
    ("add_dimethylaminoethyl", "[cH:1]>>[c:1]CCN(C)C", "Attach basic 2-(dimethylamino)ethyl group"),
    ("add_propyl_piperidine", "[cH:1]>>[c:1]CCCN1CCCCC1", "Attach basic 3-(piperidin-1-yl)propyl group"),
    (
        "add_ethyl_piperazine",
        "[cH:1]>>[c:1]CCN1CCN(C)CC1",
        "Attach basic 2-(4-methylpiperazin-1-yl)ethyl group",
    ),
    ("bioisostere_pyridine", "[cH:1]>>[n:1]", "Replace aromatic C-H with ring nitrogen"),
    ("swap_Cl_to_F", "[c:1]Cl>>[c:1]F", "Replace aromatic chloro with fluoro"),
    ("swap_F_to_Cl", "[c:1]F>>[c:1]Cl", "Replace aromatic fluoro with chloro"),
    ("n_methylate", "[NH:1]>>[N:1]C", "N-methylate secondary amine or amide"),
    ("o_methylate", "[OH:1]>>[O:1]C", "O-methylate hydroxyl to methoxy"),
    ("homologate_methyl", "[CH3:1]>>[CH2:1]C", "Extend terminal methyl to ethyl"),
]


def base_prompt(context="", domain=None):
    from .selection import SOFT2

    return (context.strip() + "\n\n" if context.strip() else "") + SOFT2


def describe(smi, oracle):
    d = oracle.descriptors(smi)
    return f"{smi} [MW={d['mw']:.0f}, rings={d['rings']}, arom={d['arom']}, N={d['n_atoms']}, logP={d['logp']:.1f}]"


def contrast(obs, best, count, oracle):
    """Find activity-cliff / high-similarity pairs with clear DRD2 score differences."""
    pairs = []
    for a, b in combinations(obs, 2):
        dist = oracle.tanimoto_distance(a.x, b.x)
        if dist > 0.75:
            continue
        if a.y > b.y:
            a, b = b, a
        gap = b.y - a.y
        if gap >= 0.02:
            pairs.append((best in (a, b), gap / max(dist, 0.05), dist, a, b))
    pairs.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [(a, b, dist) for _, _, dist, a, b in pairs[:count]]


def retrieve(obs, hypotheses, cfg, oracle):
    delta = cfg["delta"]
    elite = sorted(obs, key=lambda o: -o.y)[: cfg["elite_count"]]
    best = elite[0]
    near = sorted(
        [o for o in obs if o.y <= best.y - delta], key=lambda o: oracle.tanimoto_distance(o.x, best.x)
    )[: cfg["near_count"]]
    matches = contrast(obs, best, cfg["control_pairs"], oracle)
    clues = [*elite, *near, *(o for a, b, _ in matches for o in (a, b))]
    evidence = list(dict.fromkeys(clues))
    notes = ["Observed SMILES results only. Higher DRD2 activity is better (range 0 to 1)."]
    for o in evidence:
        tag = (
            "anchor"
            if o == best
            else ("elite" if o in elite else ("nearby lower" if o in near else "control"))
        )
        notes.append(f"E{o.id} ({tag}) {describe(o.x, oracle)} -> {o.y:.5f}")
    if matches:
        for a, b, dist in matches:
            notes.append(
                f"Contrast E{a.id} -> E{b.id} (Tanimoto sim={1 - dist:.2f}): score {b.y - a.y:+.5f}."
            )
    else:
        notes.append("No close structural contrast pairs yet.")
    recent = [h for h in hypotheses if h["status"] in ("supported", "refuted", "inconclusive")]
    recent.sort(key=lambda h: (oracle.tanimoto_distance(h["x"], best.x), -h["observed_step"]))
    for h in recent[: cfg["recent_outcomes"]]:
        notes.append(
            f"{h['id']} vs E{h['anchor']} ({h['field']}), {h['x']}, predicted {h['direction']}, "
            f"observed {h['change']:+.5f} ({h['status']})"
        )
    pending = [h for h in hypotheses if h["status"] == "pending" and h["anchor"] == best.id]
    for h in pending[-cfg["pending_count"] :]:
        notes.append(
            f"Untested {h['id']} vs E{best.id}: {h['field']} -> {h['x']}, predicted {h['direction']}."
        )
    return best, [o.id for o in evidence], "\n".join(notes) + "\n"


class E0Policy:
    def __init__(self, settings, domain=None):
        self.domain = domain
        self.hypotheses = []

    def plan(self, obs, step, pool):
        return [("free", base_prompt(domain=self.domain), pool)], None, {}

    def feedback(self, obs):
        return []


class Policy:
    def __init__(self, settings, arm, seed, path=None, oracle=None):
        self.arm, self.seed, self.path, self.oracle = arm, seed, path, oracle
        self.cfg = {**settings, **arm["overrides"]}
        self.hypotheses = []
        self._rxns = None
        if oracle is not None and oracle.AllChem is not None:
            self._rxns = [
                (name, oracle.AllChem.ReactionFromSmarts(smarts), desc)
                for name, smarts, desc in SMARTS_EDITS
            ]

    def proposals(self, best, obs, visible):
        """Construct up to 8 RDKit-validated local structural analogs of `best.x`."""
        smi = best.x
        menu = []
        blocked = {o.x for o in obs} | {h["x"] for h in self.hypotheses if h["status"] != "expired"}

        def add(edit_name, cand, desc):
            can = self.oracle.canonicalize(cand)
            if can and can not in blocked and all(c != can for _, c, _ in menu):
                menu.append((edit_name, can, desc))
                return True
            return False

        if self._rxns is not None and self.oracle.Chem is not None:
            mol = self.oracle.Chem.MolFromSmiles(smi)
            if mol is not None:
                for edit_name, rxn, desc in self._rxns:
                    if len(menu) >= 8:
                        break
                    try:
                        prods = rxn.RunReactants((mol,))
                    except Exception:
                        continue
                    for prod_tuple in prods:
                        if not prod_tuple:
                            continue
                        try:
                            cand = self.oracle.Chem.MolToSmiles(prod_tuple[0], canonical=True)
                        except Exception:
                            continue
                        if add(edit_name, cand, desc):
                            break
        else:
            # Smoke fallback when rdkit is not installed
            for suffix, tag in [
                ("F", "add_fluoro"),
                ("C", "add_methyl"),
                ("N", "add_amine"),
                ("O", "add_oxygen"),
                ("CC", "extend_ethyl"),
                ("CN", "add_aminometh"),
            ]:
                add(tag, smi + suffix, f"Append {suffix} to anchor")

        # Fallback: sample simple valid analogs from reference library nearest to anchor if < 8
        if len(menu) < 8:
            for ref_smi, _ in sorted(
                self.oracle.initial, key=lambda kv: self.oracle.tanimoto_distance(kv[0], smi)
            ):
                if len(menu) >= 8:
                    break
                add("neighbor_scaffold", ref_smi, "Test structurally related reference analog")

        return menu[:8]

    def plan(self, obs, step, pool):
        arm, cfg, oracle = self.arm, self.cfg, self.oracle
        for h in self.hypotheses:
            if h["status"] == "pending" and step > h["expires"]:
                h["status"] = "expired"
        best = max(obs, key=lambda o: o.y)
        warmup = cfg.get("warmup_rounds", 0)
        if warmup > 0 and step <= warmup and (arm["planner"] or arm["random_probe"]):
            return (
                [("free", base_prompt(domain=oracle.domain), pool)],
                None,
                dict(evidence=[], anchor=best.id, warmup=True),
            )

        def history(items):
            return "Observed SMILES -> DRD2 activity (higher is better)\n" + "".join(
                f"E{o.id} {describe(o.x, oracle)} -> {o.y:.5f}\n" for o in items
            )

        if arm["memory"]:
            best, evidence, notes = retrieve(obs, self.hypotheses, cfg, oracle)
        elif arm["raw"]:
            evidence, notes = [o.id for o in obs], history(obs)
        else:
            visible = list(dict.fromkeys([best, *obs[-cfg["basic_recent"] :]]))
            evidence, notes = [o.id for o in visible], history(visible)

        context = (
            "".join(line for line in notes.splitlines(True) if not line.startswith("Untested "))
            if arm["memory"] or arm["raw"]
            else ""
        )
        free_ctx = context if (cfg.get("free_context", True) or not arm["planner"]) else ""
        free = base_prompt(free_ctx, oracle.domain)
        detail = dict(evidence=evidence, anchor=best.id)
        plan_step = step - warmup
        due = cfg["probe_every"] > 0 and plan_step > 0 and plan_step % cfg["probe_every"] == 0
        probe = None

        if arm["random_probe"] and due:
            menu = self.proposals(best, obs, [o for o in obs if o.id in evidence])
            if menu:
                _, probe, _ = random.Random(self.seed * 100000 + step).choice(menu)
                detail.update(random_probe=probe, menu=[dict(field=f, x=x, desc=d) for f, x, d in menu])

        if arm["planner"] and plan_step > 0 and (plan_step - 1) % cfg["planner_every"] == 0:
            menu = self.proposals(best, obs, [o for o in obs if o.id in evidence])
            if menu:
                options = {
                    letter: dict(field=field, value=cand, description=desc, bounds=None)
                    for letter, (field, cand, desc) in zip(ascii_uppercase, menu)
                }
                request = dict(
                    observations=notes,
                    anchor=best.id,
                    evidence=evidence,
                    minimum_change=cfg["delta"],
                    options=options,
                )
                cache = self.path / "planner" / f"{step:04d}.json" if self.path else None
                log = ask(request, arm["service"], cache, system_prompt=PLANNER_SYSTEM)
                reply = log["answer"]
                field, cand, desc = menu[ascii_uppercase.index(reply["option"])]
                h = dict(
                    id=f"H{len(self.hypotheses) + 1}",
                    step=step,
                    expires=step + cfg["ttl"] - 1,
                    anchor=best.id,
                    base=best.y,
                    field=field,
                    value=cand,
                    x=cand,
                    description=desc,
                    delta=cfg["delta"],
                    status="pending",
                    **reply,
                )
                self.hypotheses.append(h)
                detail.update(new=dict(h), planner=log)

        active = self.hypotheses[-1] if self.hypotheses else None
        if not active or active["status"] != "pending":
            return [("free", free, pool - int(probe is not None))], probe, detail
        if due and not any(oracle.same(active["x"], o.x) for o in obs):
            probe = active["x"]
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
        action = "Explore analogs similar to" if active["direction"] == "up" else "Avoid modifications like"
        hint = (
            f"Unverified prediction {active['id']}, relative to E{active['anchor']} ({obs[active['anchor']].x}): "
            f"{active['description']} -> {active['x']} may move DRD2 activity {active['direction']} by at least {active['delta']}. "
            f"Past direction reliability {reliability:.3f}. {action} {active['x']}.\n"
        )
        guided = base_prompt(context + hint, oracle.domain)
        branches = [("free", free, free_n), ("guided", guided, guided_n)]
        return [b for b in branches if b[2] > 0], probe, detail

    def feedback(self, obs):
        results = []
        for h in self.hypotheses:
            if h["status"] != "pending" or obs.step > h["expires"] or not self.oracle.same(h["x"], obs.x):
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
