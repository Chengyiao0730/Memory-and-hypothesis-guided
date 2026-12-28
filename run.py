import config
from dataclasses import asdict
from importlib.metadata import version as pkg_version
import json
import math
import os
import random
import re
import time

from engine.report import read, save, report
from engine.experiments import select, specification

ROOT = config.ROOT


def validate(cfg):
    imp = cfg["improvement"]
    positive = (
        "rounds",
        "actor_batch",
        "embed_batch",
        "critic_steps",
        "ipo_epochs",
        "initial",
        "pair_batch",
        "cap",
        "cpu_threads",
        "max_draw_attempts",
        "rf_trees",
    )
    if any(type(cfg[k]) is not int or cfg[k] < 1 for k in positive):
        raise ValueError("Training budgets and batch sizes must be positive integers in config.py")
    if (
        not cfg["seeds"]
        or any(type(s) is not int or s < 0 for s in cfg["seeds"])
        or len(set(cfg["seeds"])) != len(cfg["seeds"])
    ):
        raise ValueError("Choose distinct nonnegative integer seeds in config.py")
    if (
        type(cfg["pool"]) is not int
        or cfg["pool"] < 4
        or cfg["ucb_beta"] < 0
        or any(
            cfg[k] <= 0
            for k in ("temperature", "ipo_beta", "actor_lr", "critic_lr", "gp_lr", "max_grad_norm")
        )
        or not 0 < cfg["lora"]["top_fraction"] <= 1
        or not 0 <= cfg["lora"]["dropout"] < 1
        or not cfg["lora"]["targets"]
        or cfg["lora"]["rank"] < 1
    ):
        raise ValueError("Invalid model or training settings in config.py")
    if (
        any(
            type(imp[k]) is not int or imp[k] < 1
            for k in (
                "planner_every",
                "ttl",
                "basic_recent",
                "elite_count",
                "near_count",
                "control_pairs",
                "recent_outcomes",
                "pending_count",
            )
        )
        or type(imp["probe_every"]) is not int
        or imp["probe_every"] < 0
        or type(imp.get("warmup_rounds", 0)) is not int
        or imp.get("warmup_rounds", 0) < 0
        or type(imp.get("free_context", True)) is not bool
        or not 0 < imp["min_guided_fraction"] <= 0.5
        or imp["delta"] <= 0
    ):
        raise ValueError("Invalid IMPROVEMENT settings in config.py")
    if cfg["task"] == "catechol" and (len(imp.get("steps", [])) != 3 or min(imp["steps"]) <= 0):
        raise ValueError("Catechol requires 3 positive step sizes in TASK_DEFAULTS['catechol']['steps']")


HPLC_DESIGN = {
    "fields": [
        "sample_loop",
        "additional_volume",
        "tubing_volume",
        "sample_flow",
        "push_speed",
        "wait_time",
    ],
    # Fixed development prior on sensitivity (in units of each feature's span).
    # No preferred parameter value or direction. A smaller scale means that
    # changing the parameter can change the response more quickly.
    "prior_length": [0.50, 0.75, 0.15, 0.75, 0.75, 0.75],
    "long_length": 0.75,
    "short_length": 0.15,
    "noise": 0.10,
    "likelihood_temperature": 2.0,
    "prior_weight": 0.5,
    "numeric_weight": 0.8,
    "support_size": 20,
    "anchors": 2,
    "initial_coverage_rounds": 3,
    "coverage_length": 0.14,
}


class HPLCDesign:
    """An input metric and pool-only GP acquisition, refitted on measured setups.

    Candidate generation still belongs to the two Qwen branches. A score is
    predicted only for rows in the current pool, never for the entire table.
    This object has no access to the oracle. It has no state across rounds.
    """

    def __init__(self, domain, obs):
        import numpy as np
        from scipy.spatial.distance import cdist

        spec = HPLC_DESIGN
        if domain.name != "hplc" or list(domain.fields) != spec["fields"]:
            raise ValueError("Unexpected HPLC input columns")
        self.domain = domain
        self.anchors = sorted(obs, key=lambda o: (-o.y, o.id))[: spec["anchors"]]
        ids = [o.x for o in obs]
        z = domain.z[ids]
        y = np.asarray([o.y for o in obs], dtype=float)
        if not ids or not np.isfinite(y).all() or not np.isfinite(z).all():
            raise ValueError("Invalid HPLC observations")
        self.location = float(y.mean())
        self.spread = max(float(y.std()), 1e-6)
        y = (y - self.location) / self.spread

        # One short length per alternative. Relative Gaussian log marginal
        # likelihoods use only measurements made before the current round.
        eye = np.eye(len(y))

        def condition(coords):
            r2 = cdist(coords, coords, metric="sqeuclidean")
            chol = np.linalg.cholesky(np.exp(-0.5 * r2) + spec["noise"] * eye)
            return chol, np.linalg.solve(chol, y)

        dim = z.shape[1]
        lengths = np.full((dim, dim), spec["long_length"])
        np.fill_diagonal(lengths, spec["short_length"])
        evidence = []
        for ell in lengths:
            chol, target = condition(z / ell)
            evidence.append(-np.log(np.diag(chol)).sum() - 0.5 * (target @ target))
        logw = np.asarray(evidence) / spec["likelihood_temperature"]
        weights = np.exp(logw - logw.max())
        weights /= weights.sum()
        w = spec["prior_weight"]
        precision = w / np.square(spec["prior_length"]) + (1.0 - w) * (weights @ (lengths**-2))
        self.length = 1.0 / np.sqrt(precision)
        self.z = domain.z / self.length
        self.train = self.z[ids]
        # Cold-start records are restricted to the lower half in this task.
        # Before a larger response has been measured, avoid trusting a GP
        # fit exclusively to poor responses. Prefer representative settings
        # not strongly covered by the cold-start observations.
        cold = np.array([o.y for o in obs if o.step == 0], dtype=float)
        self.coverage = len(obs) - len(cold) < spec["initial_coverage_rounds"]
        self.cold = (
            len(cold) > 0
            and len(obs) - len(cold) < 15
            and max(y0.y for y0 in obs) <= cold.max() + 2.0 * cold.std()
        )
        self.chol, self.target = condition(self.train)
        self.detail = dict(
            n_observed=len(ids),
            length=self.length.tolist(),
            weights=weights.tolist(),
            anchor_ids=[o.id for o in self.anchors],
        )

    def planner_domain(self):
        # tasks.table.Domain.near uses z for distances. X, codes, field names
        # and prompt encoding stay untouched. Never mutate the shared domain.
        from copy import copy

        view = copy(self.domain)
        view.z = self.z
        return view

    def guided(self, exclude, count):
        import numpy as np

        blocked = set(exclude)
        size = len(self.domain.codes)
        if not 0 < count <= size - len(blocked):
            raise ValueError("Inconsistent HPLC guided budget")
        k = min(size - len(blocked), max(count, HPLC_DESIGN["support_size"]))
        dist = np.min([np.square(self.z - self.z[o.x]).sum(axis=1) for o in self.anchors], axis=0)
        rows = [i for i in range(size) if i not in blocked]
        support = sorted(rows, key=lambda i: (dist[i], self.domain.codes[i]))[:k]
        allowed = set(support)
        forbidden = [i for i in range(size) if i not in allowed]
        return forbidden, dict(
            anchor_ids=[o.id for o in self.anchors],
            allowed=support,
            count=count,
            metric="fitted_scaled_l2",
            k=k,
        )

    def rank(self, points, mu, sd, beta):
        import numpy as np
        from scipy.spatial.distance import cdist

        # Critic, IPO pairs and the probe remain unchanged. Compare both UCBs
        # in standard-deviation units within the very same generated pool.
        r2 = cdist(self.train, self.z[points], metric="sqeuclidean")
        proj = np.linalg.solve(self.chol, np.exp(-0.5 * r2))
        m = self.target @ proj
        s = np.sqrt(np.maximum(0.0, 1.0 - np.square(proj).sum(axis=0)))

        def std(a):
            return (a - a.mean()) / max(float(a.std()), 1e-8)

        numeric = m + math.sqrt(beta) * s
        qwen = np.asarray(mu) + math.sqrt(beta) * np.asarray(sd)
        w = HPLC_DESIGN["numeric_weight"]
        joint = w * std(numeric) + (1.0 - w) * std(qwen)
        rule = "joint_ucb"
        if self.coverage or self.cold:
            rule = "balanced_coverage"
            center = -np.square(self.domain.z[points] - 0.5).sum(axis=1)
            # Prefer gaps on the sensitive input. The direction and optimum
            # of that input are unknown. All references are already measured.
            k = self.domain.fields.index("tubing_volume")
            u = self.domain.z[points, k]
            z = self.train[:, k] * self.length[k]
            similarity = np.exp(
                -0.5 * ((u[None, :] - z[:, None]) / HPLC_DESIGN["coverage_length"]) ** 2
            ).max(axis=0)
            joint = w * std(std(center) - std(similarity)) + (1.0 - w) * std(qwen)
        if not np.isfinite(joint).all():
            raise ValueError("Invalid acquisition score")
        self.detail.update(
            numeric_mu=(m * self.spread + self.location).tolist(),
            numeric_sd=(s * self.spread).tolist(),
            joint=joint.tolist(),
            rule=rule,
        )
        # First draw wins exact ties. No labels or dataset row ordering.
        return int(np.argmax(joint))


def protocol(task, cfg):
    import torch, transformers, sklearn

    validate(cfg)
    if cfg["task"] == "hplc":
        cfg["protocol_version"] = "transfer-2-hplc-stratified-v2"
        cfg["hplc_design"] = HPLC_DESIGN
    elif cfg["task"] in ("suzuki", "xgboost", "svm"):
        from tasks.feature_design import options

        cfg["feature_design"] = options(cfg["task"])
        cfg["protocol_version"] = "transfer-2-" + cfg["feature_design"]["name"]
    if cfg["task"] in config.TABLES:
        from tasks.coverage_design import COVERAGE

        cfg["free_coverage"] = COVERAGE.get(cfg["task"], "compact_trie")
        cfg["resolved_policy"] = "memory_until_next_plan"
    cfg["data_sha256"] = task.oracle.data_sha256
    import hashlib

    source_files = (
        [ROOT / "run.py", ROOT / "config.py"]
        + sorted((ROOT / "engine").glob("*.py"))
        + sorted((ROOT / "tasks").rglob("*.py"))
    )
    cfg["implementation"] = hashlib.sha256(b"".join(p.read_bytes() for p in source_files)).hexdigest()
    if cfg["task"] == "drd2":
        import hashlib
        from tasks.drd2.selection import SOFT2

        cfg["oracle_sha256"] = hashlib.sha256(task.oracle.model_path.read_bytes()).hexdigest()
        cfg["drd2_fixed"]["prompt_sha256"] = hashlib.sha256(SOFT2.encode()).hexdigest()
    versions = dict(
        torch=str(torch.__version__), transformers=transformers.__version__, sklearn=sklearn.__version__
    )
    if not cfg["tiny"] and cfg.get("aligned", {}).get("outlines", False):
        try:
            versions["outlines_core"] = pkg_version("outlines_core")
        except Exception:
            versions["outlines_core"] = "installed"
    cfg["versions"] = versions
    if not cfg["tiny"]:
        model_dir = config.resolve_path(cfg["model"])
        if not model_dir.is_dir():
            raise SystemExit(
                f"MODEL_DIR does not exist: {model_dir}. Check config.py or set MODEL_DIR env var."
            )
        from transformers import AutoConfig

        model = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        if model.model_type not in ("qwen2", "qwen3"):
            raise ValueError("Use a dense Qwen2.5 or Qwen3 base checkpoint")
        cfg["architecture"] = model.model_type
        cfg["revision"] = model_stamp(model_dir)
        device = torch.device(cfg["device"])
        if not torch.cuda.is_available() or device.type != "cuda":
            raise SystemExit("The 7B presets require CUDA. Check DEVICE in config.py.")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise SystemExit(f"DEVICE {device} is not visible. Check config.py.")
        torch.cuda.set_device(index)
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("A GPU with BF16 support is required.")
    return cfg


def lock_protocol(root, cfg):
    target = root / "protocol.json"
    if target.exists():
        previous = read(target)
        changes = [k for k in set(cfg) | set(previous) if k != "device" and previous.get(k) != cfg.get(k)]
        if changes:
            raise SystemExit(
                "Protocol mismatch (" + ", ".join(changes) + "). Change RUN_NAME in config.py."
            )
    else:
        save(target, cfg)


def set_seed(seed):
    import torch

    random.seed(seed)
    torch.manual_seed(seed)


def checkpoint(path, lm, step, obs, policy, optimizer=None):
    import torch

    tmp = path / "last.tmp"
    state = dict(step=step, observations=[asdict(o) for o in obs], hypotheses=policy.hypotheses)
    payload = dict(actor=lm.adapters("actor").state_dict(), state=json.dumps(state))
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path / "last.pt")


def optimize(path, seed, method, task, lm, cfg):
    # Scope the conditional codebook to XGBoost or SVM design E0/E3. Never alter the
    # oracle, global codebook or unrelated methods in multi-method runs.
    if "feature_design" not in cfg or task.name not in ("xgboost", "svm") or method not in ("E0", "E3"):
        return _optimize(
            path,
            seed,
            method,
            task,
            lm,
            cfg,
            task.oracle.domain if hasattr(task.oracle, "domain") else None,
        )
    if task.name == "xgboost":
        from tasks.boost_design import compact_view
    else:
        from tasks.svm_design import compact_view
    from tasks.trie import FiniteGrammar

    old_grammar, old_fmt = lm.grammar, lm.fmt
    if not hasattr(lm, "_boost_view"):
        d = compact_view(task.oracle.domain)
        lm._boost_view = (d, FiniteGrammar(lm, d.codes))
    d, lm.grammar = lm._boost_view
    lm.fmt = d.codes.__getitem__
    try:
        return _optimize(path, seed, method, task, lm, cfg, d)
    finally:
        lm.grammar, lm.fmt = old_grammar, old_fmt


def _optimize(path, seed, method, task, lm, cfg, domain):
    import torch
    from engine.learning import Critic, preferences, ipo

    oracle = task.oracle
    arm = specification(method, cfg["tiny"], cfg["task"])
    flags = arm.get("switches", {})
    if getattr(domain, "compact_boost", False) or getattr(domain, "compact_svm", False):
        from tasks.finite_policy import Policy

        policy = Policy(domain, method, cfg["improvement"], arm, path)
    else:
        policy = task.make_policy(method, cfg["improvement"], arm, seed, path)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "metrics.json").exists():
        return read(path / "metrics.json")
    obs = oracle.cold(seed, cfg["initial"])
    save(path / "initial.json", [asdict(o) for o in obs])
    set_seed(seed)
    for part in lm.adapters("actor"):
        part.reset()
    keep_opt = cfg.get("aligned", {}).get("keep_opt", False)
    actor_opt = (
        torch.optim.AdamW(lm.adapters("actor").parameters(), lr=cfg["actor_lr"], weight_decay=0.0)
        if keep_opt
        else None
    )
    lm._embed_cache.clear()
    lm._logp_cache.clear()
    start = 1
    if (path / "last.pt").exists():
        weights = torch.load(path / "last.pt", map_location=lm.device, weights_only=True)
        lm.adapters("actor").load_state_dict(weights["actor"])
        if actor_opt is not None and "optimizer" in weights:
            actor_opt.load_state_dict(weights["optimizer"])
        state = json.loads(weights["state"])
        obs = [oracle.load_observation(o) for o in state["observations"]]
        policy.hypotheses = state["hypotheses"]
        start = state["step"] + 1
        del weights
    for step in range(start, cfg["rounds"] + 1):
        before = time.perf_counter()
        set_seed(seed * 100000 + step)
        critic = Critic(lm, obs, cfg)
        design = None
        if "hplc_design" in cfg and method in ("E3", "E0"):
            design = HPLCDesign(oracle.domain, obs)
            if method == "E3":
                policy.d = design.planner_domain()
        feature_on = "feature_design" in cfg and method in ("E0", "E3")
        if feature_on:
            from tasks.feature_design import update, restricted_draw

            design = update(domain, obs)
            if method == "E3":
                policy.d = design.planner_domain()
        branches, probe, plan = policy.plan(obs, step, cfg["pool"])
        if (
            design is not None
            and method == "E3"
            and step > cfg["improvement"]["warmup_rounds"]
            and len(branches) == 1
            and probe is None
            and policy.hypotheses
            and policy.hypotheses[-1]["status"] in ("supported", "refuted", "inconclusive")
        ):
            # The test may have been selected naturally before the scheduled
            # probe. Keep the memory arm active without reusing a resolved H.
            top = max(obs, key=lambda o: o.y)
            n = cfg["pool"] // 2
            raw = branches[0][1]
            guided = (
                policy.base + f"Observed best E{top.id} code {domain.codes[top.x]} "
                f"score {top.y:.6g}. Explore a related new configuration.\nSuggest a candidate.\n"
            )
            branches = [("free", raw, cfg["pool"] - n), ("guided", guided, n)]
            plan.update(guided_prompt_variant="resolved_memory", ratio=n / cfg["pool"])
        if plan:
            save(path / "plans" / f"{step:04d}.json", plan)
        forced = probe is not None
        blocked = [o.x for o in obs] + ([probe] if forced else [])
        points, answers, contexts, origins = [], [], [], []
        spans, prompts, branch_batches = {}, {}, {}
        draws = 0
        b1_novel = 0
        locality = None
        for branch, raw_context, count in branches:
            start_index = len(points)
            context = lm.format_prompt(raw_context)
            exclude = blocked + points
            if design is not None and method == "E3" and branch == "guided" and count > 0:
                exclude, locality = design.guided(exclude, count)
            if (
                design is not None
                and branch == "free"
                and cfg["task"] in ("suzuki", "hplc", "xgboost", "svm")
            ):
                from tasks.coverage_design import stratified_draw

                fresh, ids, attempts = stratified_draw(lm, context, count, domain, exclude, seed, step)
            elif feature_on and branch == "guided" and count > 0:
                fresh, ids, attempts = restricted_draw(lm, context, count, domain, locality["allowed"])
            else:
                try:
                    fresh, ids, attempts = lm.generate(context, count, exclude)
                except RuntimeError as exc:
                    if task.name == "drd2" and str(exc).startswith("DRD2:"):
                        save(
                            path / "sampling_failures" / f"{step:04d}_{branch}.json",
                            dict(
                                step=step,
                                branch=branch,
                                need=count,
                                error=str(exc),
                                batches=lm.last_batches,
                            ),
                        )
                    raise
            if branch == "guided" and locality is not None and not set(fresh).issubset(locality["allowed"]):
                raise RuntimeError("Guided decoder returned a point outside its input mask")
            if len(fresh) != count or len(ids) != count:
                raise RuntimeError("Incomplete candidate branch")
            if lm.last_batches:
                seen_b1 = list(blocked + points)
                for rx in lm.last_batches[0]["raw"]:
                    if not any(oracle.same(rx, y) for y in seen_b1):
                        seen_b1.append(rx)
                        b1_novel += 1
                        if len(seen_b1) - len(blocked + points) >= count:
                            break
            spans[branch] = (start_index, start_index + count)
            prompts[branch] = context
            branch_batches[branch] = list(lm.last_batches)
            points.extend(fresh)
            answers.extend(ids)
            contexts.extend([context] * count)
            origins.extend([branch] * count)
            draws += attempts
        n = len(points)
        if forced:
            points.append(probe)
            origins.append("test")
        if (
            len(points) != cfg["pool"]
            or not all(oracle.legal(x) for x in points)
            or any(oracle.same(x, y) for i, x in enumerate(points) for y in points[:i] + [o.x for o in obs])
        ):
            raise RuntimeError("Invalid, repeated or missing candidate")
        mu, sd = critic.score(points)
        pairs = []
        for lo, hi in spans.values():
            if hi - lo > 1:
                pairs.extend((lo + w, lo + l, wt) for w, l, wt in preferences(mu[lo:hi], sd[lo:hi], cfg))
        if flags.get("IPO_GUARD"):
            from engine.guard import guarded

            losses = guarded(lm, contexts, answers, pairs, cfg, path, step, optimizer=actor_opt)
        else:
            losses = ipo(lm, contexts, answers, pairs, cfg, optimizer=actor_opt)
        slot = random.Random(700000000 + seed * 100000 + step).randrange(n)
        idx = n if forced else spans[origins[slot]][0]
        if design is not None:
            if forced:
                design.detail["rule"] = "probe"
            else:
                idx = design.rank(points, mu, sd, cfg["ucb_beta"])
        if flags:
            from tasks.drd2.selection import choose

            original_idx = idx
            bounds = [u + math.sqrt(cfg["ucb_beta"]) * s for u, s in zip(mu, sd)]
            idx, matches = choose(
                points, bounds, flags, step, original_idx, forced, cfg["drd2_fixed"]["priority_rounds"]
            )
        new = oracle.observe(points[idx], step, len(obs))
        obs.append(new)
        feedback = policy.feedback(new)
        candidates = [
            dict(
                x=x,
                origin=origins[i],
                mu=u,
                sigma=s,
                ucb=u + math.sqrt(cfg["ucb_beta"]) * s,
                selected=i == idx,
            )
            for i, (x, u, s) in enumerate(zip(points, mu, sd))
        ]
        record = dict(
            step=step,
            prompts=prompts,
            spans=spans,
            prompt_tokens={k: len(lm.encode(v)) for k, v in prompts.items()},
            answer_ids=answers,
            draws=draws,
            batches=branch_batches,
            candidates=candidates,
            pairs=pairs,
            ipo_losses=losses,
            critic_losses=critic.losses,
            probe=forced,
            selected_index=idx,
            observation=asdict(new),
            verdicts=feedback,
            seconds=round(time.perf_counter() - before, 3),
        )
        if locality is not None:
            record["feature_support" if feature_on else "hplc_local"] = locality
        if design is not None:
            record["feature_design" if feature_on else "hplc_design"] = design.detail
        if task.name == "drd2":
            from tasks.drd2.diagnostics import round_counts

            record["sampling"] = round_counts(record)
            record.update(
                switches=flags,
                original_index=original_idx,
                matches=matches,
                plain_ucb_index=max(range(n), key=bounds.__getitem__),
                shared_incumbent_id=None,
                ipo_steps=len(losses),
            )
        if hasattr(domain, "describe"):
            record["selected_configuration"] = domain.describe(new.x)
        save(path / "rounds" / f"{step:04d}.json", record)
        checkpoint(path, lm, step, obs, policy, optimizer=actor_opt)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(
            f"[{cfg['task']}] {method} seed={seed} {step}/{cfg['rounds']} y={new.y:.4f} "
            f"bsf={max(o.y for o in obs):.4f} B1={b1_novel}/{n} draws={draws} "
            f"pairs={len(pairs)} test={forced} {record['seconds']:.1f}s",
            flush=True,
        )
        if task.name == "drd2":
            from tasks.drd2.diagnostics import format_counts

            print("[DRD2 sampling] " + format_counts(record["sampling"]), flush=True)
    save(path / "observations.json", [asdict(o) for o in obs])
    save(path / "hypotheses.json", policy.hypotheses)
    if task.name == "drd2":
        from tasks.drd2.diagnostics import export_sampling

        export_sampling(path)
    from engine.report import evaluate

    return evaluate(path, oracle, cfg)


def model_stamp(folder):
    import hashlib

    files = list(sorted(folder.glob("*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors found in {folder}")
    index = folder / "model.safetensors.index.json"
    if index.exists() and not set(read(index)["weight_map"].values()) <= {p.name for p in files}:
        raise FileNotFoundError("Incomplete local model shards")
    # Light fingerprint. Avoid reading the full 15 GB checkpoint on every worker.
    h = hashlib.sha256()
    for p in [
        folder / "config.json",
        folder / "tokenizer_config.json",
        folder / "tokenizer.json",
        index,
        *files,
    ]:
        if p.is_file():
            h.update(f"{p.name}/{p.stat().st_size}".encode())
            with p.open("rb") as f:
                if p.suffix == ".safetensors":
                    h.update(f.read(65536))
                    f.seek(max(0, p.stat().st_size - 65536))
                h.update(f.read())
    return h.hexdigest()


def plan(methods, root):
    """Preview budgets and paths without loading any model or calling a service."""
    if methods == ["EBase"]:
        from engine.ebase_config import settings

        cfg, model, _ = settings()
        planners = []
    else:
        cfg = config.settings()
        validate(cfg)
        model = cfg["model"]
        planners = [m for m in methods if specification(m, True)["planner"]]
    info = {k: cfg[k] for k in ("task", "preset", "seeds", "rounds", "initial", "pool")}
    info.update(
        methods=methods,
        model=str(model),
        output=str(root),
        planner_methods=planners,
        planner_mode=("mock" if cfg["tiny"] else config.PLANNER_MODE) if planners else None,
        warmup_setting=cfg.get("improvement", {}).get("warmup_rounds"),
        free_context=cfg.get("improvement", {}).get("free_context"),
    )
    if cfg["task"] == "drd2" and methods != ["EBase"]:
        info["drd2_flags"] = {m: config.drd2_flags(m) for m in methods}
    print(json.dumps(info, indent=2))


def main(single=None):
    methods = select(single or config.EXPERIMENT)
    tag = (config.RUN_NAME or f"{config.TASK}_{'_'.join(methods)}_{config.PRESET}").replace(",", "_")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tag):
        raise ValueError("Invalid RUN_NAME")
    root = config.resolve_path(config.OUTPUT_DIR) / tag
    if config.ACTION in ("compare", "plot"):
        if read(root / "protocol.json").get("method") == "EBase":
            from engine.ebase_metrics import report as baseline_report

            return baseline_report(root)
        return report(root)
    if config.ACTION not in ("plan", "train", "check"):
        raise ValueError("Use ACTION=plan, train, check, compare or plot")
    if config.PLANNER_MODE not in ("remote", "local"):
        raise ValueError("Use PLANNER_MODE=remote or local")
    if config.PLANNER_MODE == "local":
        if not (config.TASK in config.TABLES and methods == ["E3"] and config.PRESET == "paper"):
            raise ValueError("In-process Planner requires a tabular task, E3 and PRESET=paper")
        if (
            config.ACTION != "plan"
            and not (config.resolve_path(config.LOCAL_PLANNER_DIR) / "config.json").is_file()
        ):
            raise FileNotFoundError("Set LOCAL_PLANNER_DIR to the Qwen3-4B checkpoint")
    if config.ACTION == "plan":
        return plan(methods, root)
    if methods == ["EBase"]:
        from engine.ebase import train

        return train()
    cfg = config.settings()
    from tasks import load_task
    from engine.language import Language
    from engine.e13 import evaluate_actor, source_info
    import torch

    torch.set_num_threads(cfg["cpu_threads"])
    task = load_task(cfg["task"], tiny=cfg["tiny"], cfg=cfg)
    protocol(task, cfg)
    arms = {name: specification(name, cfg["tiny"]) for name in methods}
    if "E13" in arms:
        arms["E13"].update(source_info(cfg))
    print(
        f"Task={task.name} methods={methods} preset={config.PRESET} model={cfg['model']} "
        f"device={cfg['device']} seeds={cfg['seeds']} initial={cfg['initial']} rounds={cfg['rounds']} "
        f"free_ctx={cfg['improvement']['free_context']} warmup={cfg['improvement']['warmup_rounds']} "
        f"output={root}",
        flush=True,
    )
    for name, arm in arms.items():
        print(name, "Planner", arm.get("service", {}).get("model", "OFF"), flush=True)
    if config.ACTION == "check":
        set_seed(cfg["model_seed"])
        lm = Language(cfg, task)
        for s in cfg["seeds"]:
            task.oracle.cold(s, cfg["initial"])
        print(
            "OK",
            type(lm.model).__name__,
            type(lm.grammar).__name__,
            "No remote request or training performed.",
        )
        return
    lock_protocol(root, cfg)
    for name, arm in arms.items():
        target = root / name / "arm.json"
        if target.exists() and read(target) != arm:
            raise ValueError("Method or service changed. Use a new RUN_NAME.")
        save(target, arm)
    lm = None
    for name in methods:
        for seed in cfg["seeds"]:
            path = root / name / f"seed_{seed:03d}"
            if (path / "metrics.json").exists():
                if name == "E13":
                    from engine.e13 import source_path
                    import hashlib

                    prev = read(path / "source.json")
                    digest = hashlib.sha256((source_path(seed) / "last.pt").read_bytes()).hexdigest()
                    if digest != prev["sha256"]:
                        raise ValueError("E13 source checkpoint changed. Use a new RUN_NAME.")
                print("Already complete:", path)
                continue
            if lm is None:
                set_seed(cfg["model_seed"])
                lm = Language(cfg, task)
                print(
                    f"VRAM profile: embed_bs={lm.embed_bs}, actor_bs={lm.actor_bs}, force_actor_ck={lm.force_actor_ck}, grammar={type(lm.grammar).__name__}",
                    flush=True,
                )
            if name == "E13":
                evaluate_actor(path, seed, task, lm, cfg, set_seed)
            else:
                optimize(path, seed, name, task, lm, cfg)
    report(root)


if __name__ == "__main__":
    main()
