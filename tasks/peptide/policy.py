"""Peptide-AMP E0 baseline prompt and E3 structured memory + local edit hypothesis policy."""

from itertools import combinations
import random
from string import ascii_uppercase
from engine.planner import ask
from .benchmark import AMINO_ACIDS, MIN_LEN, MAX_LEN, legal, same

CATIONIC = set("KR")
ANIONIC = set("DE")
HYDROPHOBIC = set("AILMFWV")
AROMATIC = set("FWY")

PLANNER_SYSTEM = """You plan local sequence mutations for an offline antimicrobial peptide (AMP) optimization benchmark.
Maximize the composite AMP objective score (range 0 to 1, higher is better).
Use only the provided past observations and input sequence properties. Select one listed mutation option relative to the anchor.
Predict whether the objective increases or decreases by at least the stated threshold relative to the anchor.
Return only JSON with option (letter), direction (up or down), evidence (nonempty array of supplied integer IDs),
confidence (0 to 1), and region (must be null). Do not add free text."""


def base_prompt(context=""):
    return f"""You are an expert peptide designer. Your goal is to design antimicrobial peptide sequences that maximize the objective score.
Search space:
- Alphabet: standard 20 amino acids ({AMINO_ACIDS})
- Sequence length: {MIN_LEN} to {MAX_LEN} residues
{context}Output format: one bare amino-acid sequence per line.
Example:
GIGKFLHSAKKFGKAFVGEIMNS
Rules:
- Use ONLY uppercase letters from {AMINO_ACIDS}.
- Do NOT include labels, spaces, numbering, JSON, quotes, or explanations.
- Output ONLY the peptide sequence, nothing else.
Suggest a candidate.
"""


def seq_stats(seq):
    """Input-only sequence descriptors (never touches the oracle)."""
    n = len(seq)
    pos = sum(c in CATIONIC for c in seq)
    neg = sum(c in ANIONIC for c in seq)
    hyd = sum(c in HYDROPHOBIC for c in seq) / n
    aro = sum(c in AROMATIC for c in seq)
    return dict(len=n, pos=pos, neg=neg, net_kr_de=pos - neg, hydro=hyd, aro=aro)


def describe(seq):
    s = seq_stats(seq)
    return f"{seq} [len={s['len']}, K+R={s['pos']}, D+E={s['neg']}, hydro={s['hydro']:.2f}, aro={s['aro']}]"


def distance(a, b):
    """Normalized sequence + composition distance in [0, 1]."""
    sa, sb = seq_stats(a), seq_stats(b)
    comp_d = (
        abs(sa["len"] - sb["len"]) / 45.0
        + abs(sa["net_kr_de"] - sb["net_kr_de"]) / 10.0
        + abs(sa["hydro"] - sb["hydro"])
        + abs(sa["aro"] - sb["aro"]) / 6.0
    ) / 4.0
    # Positional mismatch over shared prefix + length diff
    m = max(len(a), len(b))
    shared = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
    seq_d = shared / max(1, m)
    return 0.5 * min(1.0, comp_d) + 0.5 * seq_d


def contrast(obs, best, count):
    """Find informative similar-sequence pairs with clear score gaps."""
    pairs = []
    for a, b in combinations(obs, 2):
        d = distance(a.x, b.x)
        if d > 0.45:
            continue
        if a.y > b.y:
            a, b = b, a
        gap = b.y - a.y
        if gap >= 0.02:
            pairs.append((best in (a, b), gap / max(d, 0.05), a, b))
    pairs.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [(a, b) for _, _, a, b in pairs[:count]]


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
    notes = ["Observed peptide results only. Higher objective is better (range 0 to 1)."]
    for o in evidence:
        tag = (
            "anchor"
            if o == best
            else ("elite" if o in elite else ("nearby lower" if o in near else "control"))
        )
        notes.append(f"E{o.id} ({tag}) {describe(o.x)} -> {o.y:.5f}")
    if matches:
        for a, b in matches:
            sa, sb = seq_stats(a.x), seq_stats(b.x)
            notes.append(
                f"Contrast E{a.id} -> E{b.id}: len {sa['len']}->{sb['len']}, "
                f"K+R {sa['pos']}->{sb['pos']}, hydro {sa['hydro']:.2f}->{sb['hydro']:.2f}, "
                f"score {b.y - a.y:+.5f}."
            )
    else:
        notes.append("No close sequence contrast pairs yet.")
    recent = [h for h in hypotheses if h["status"] in ("supported", "refuted", "inconclusive")]
    recent.sort(key=lambda h: (distance(h["x"], best.x), -h["observed_step"]))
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
    def __init__(self, settings):
        self.hypotheses = []

    def plan(self, obs, step, pool):
        return [("free", base_prompt(), pool)], None, {}

    def feedback(self, obs):
        return []


class Policy:
    def __init__(self, settings, arm, seed, path=None):
        self.arm, self.seed, self.path = arm, seed, path
        self.cfg = {**settings, **arm["overrides"]}
        self.hypotheses = []

    def proposals(self, best, obs, visible):
        """Construct up to 8 concrete, legal local sequence edits around anchor `best.x`."""
        seq = best.x
        menu = []
        blocked = {o.x for o in obs} | {h["x"] for h in self.hypotheses if h["status"] != "expired"}

        def add(edit_name, cand, desc):
            if legal(cand) and cand not in blocked and all(c != cand for _, c, _ in menu):
                menu.append((edit_name, cand, desc))
                return True
            return False

        # 1. Replace an anionic (D/E) or polar residue with cationic K/R
        for target_set, repl, tag in [
            (ANIONIC, "K", "replace_anionic_with_K"),
            (set("STNQGP"), "K", "add_cationic_K"),
            (set("STNQGP"), "R", "add_cationic_R"),
        ]:
            idxs = [i for i, c in enumerate(seq) if c in target_set]
            if idxs:
                i = idxs[len(idxs) // 2]
                add(
                    tag,
                    seq[:i] + repl + seq[i + 1 :],
                    f"Mutate pos {i + 1} ({seq[i]}->{repl}) to increase positive charge",
                )

        # 2. Introduce amphipathic hydrophobic/aromatic residue (W, L, F)
        for repl, tag in [
            ("W", "introduce_aromatic_W"),
            ("L", "introduce_hydrophobic_L"),
            ("F", "introduce_aromatic_F"),
        ]:
            idxs = [i for i, c in enumerate(seq) if c not in CATIONIC and c != repl]
            if idxs:
                i = idxs[0 if repl == "W" else (len(idxs) // 2 if repl == "L" else -1)]
                add(
                    tag,
                    seq[:i] + repl + seq[i + 1 :],
                    f"Mutate pos {i + 1} ({seq[i]}->{repl}) to tune amphipathicity",
                )

        # 3. Replace destabilizing proline/serine/cysteine with alanine/leucine
        for i, c in enumerate(seq):
            if c in "PSC":
                if add(
                    "stabilize_residue", seq[:i] + "L" + seq[i + 1 :], f"Replace {c} at pos {i + 1} with L"
                ):
                    break

        # 4. Append a short cationic-amphipathic dipeptide if room
        if len(seq) <= MAX_LEN - 2:
            for motif in ("KW", "KL", "RK", "LK"):
                if add(
                    f"extend_{motif}",
                    seq + motif,
                    f"Extend C-terminus with {motif} (len {len(seq)}->{len(seq) + 2})",
                ):
                    break

        # 5. Trim 2 terminal residues if sufficiently long
        if len(seq) >= MIN_LEN + 5:
            add("trim_c_term", seq[:-2], f"Trim 2 C-terminal residues (len {len(seq)}->{len(seq) - 2})")

        # 6. Swap adjacent residues to shift hydrophobic moment periodicity
        for i in range(len(seq) - 1):
            if seq[i] != seq[i + 1]:
                swapped = seq[:i] + seq[i + 1] + seq[i] + seq[i + 2 :]
                if add(
                    "swap_adjacent",
                    swapped,
                    f"Swap positions {i + 1}-{i + 2} ({seq[i : i + 2]}->{seq[i + 1] + seq[i]})",
                ):
                    break

        # 7. Local crossover with another high-scoring sequence if still < 8
        for other in sorted(visible, key=lambda o: -o.y):
            if len(menu) >= 8:
                break
            if other.x != seq:
                cut1, cut2 = len(seq) // 2, len(other.x) // 2
                child = (seq[:cut1] + other.x[cut2:])[:MAX_LEN]
                add("recombine_elite", child, f"Recombine N-half of anchor with C-half of E{other.id}")

        # 8. Deterministic fallback single-point mutations if needed
        rng = random.Random(self.seed * 1000 + len(obs))
        for _ in range(30):
            if len(menu) >= 8:
                break
            i = rng.randrange(len(seq))
            aa = rng.choice("KRWLIFAV")
            if aa != seq[i]:
                add("local_point_mut", seq[:i] + aa + seq[i + 1 :], f"Mutate pos {i + 1} ({seq[i]}->{aa})")

        return menu[:8]

    def plan(self, obs, step, pool):
        arm, cfg = self.arm, self.cfg
        for h in self.hypotheses:
            if h["status"] == "pending" and step > h["expires"]:
                h["status"] = "expired"
        best = max(obs, key=lambda o: o.y)
        warmup = cfg.get("warmup_rounds", 0)
        if warmup > 0 and step <= warmup and (arm["planner"] or arm["random_probe"]):
            return [("free", base_prompt(), pool)], None, dict(evidence=[], anchor=best.id, warmup=True)

        def history(items):
            return "Observed peptide sequences -> objective (higher is better)\n" + "".join(
                f"E{o.id} {describe(o.x)} -> {o.y:.5f}\n" for o in items
            )

        if arm["memory"]:
            best, evidence, notes = retrieve(obs, self.hypotheses, cfg)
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
        free = base_prompt(free_ctx)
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
        if due and not any(same(active["x"], o.x) for o in obs):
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
        action = "Explore sequences similar to" if active["direction"] == "up" else "Avoid mutations like"
        hint = (
            f"Unverified prediction {active['id']}, relative to E{active['anchor']} ({obs[active['anchor']].x}): "
            f"{active['description']} -> {active['x']} may move the score {active['direction']} by at least {active['delta']}. "
            f"Past direction reliability {reliability:.3f}. {action} {active['x']}.\n"
        )
        guided = base_prompt(context + hint)
        branches = [("free", free, free_n), ("guided", guided, guided_n)]
        return [b for b in branches if b[2] > 0], probe, detail

    def feedback(self, obs):
        results = []
        for h in self.hypotheses:
            if h["status"] != "pending" or obs.step > h["expires"] or not same(h["x"], obs.x):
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
