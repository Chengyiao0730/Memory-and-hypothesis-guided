"""Context-stripped, raw Actor evaluation. No filtering away duplicates and no online feedback."""

import hashlib
import json
import math
from statistics import fmean
import torch
import config
from .report import read, save, table


def source_path(seed):
    return config.resolve_path(config.SOURCE_RUN) / config.SOURCE_EXPERIMENT / f"seed_{seed:03d}"


def source_info(cfg):
    root = config.resolve_path(config.SOURCE_RUN)
    prior = read(root / "protocol.json")
    required = [
        "task",
        "tiny",
        "data_sha256",
        "lora",
        "rounds",
        "initial",
        "model_seed",
        "temperature",
        "rf_seed",
        "rf_trees",
    ]
    for k in required:
        if prior.get(k) != cfg[k]:
            raise ValueError(
                f"E13 source mismatch for {k}. Match the training preset, data, model and seed."
            )
    aligned = dict(prior.get("aligned", {}))
    if aligned.get("schema") == 1:
        aligned.setdefault("outlines", bool((prior.get("versions") or {}).get("outlines_core")))
        if "lookup_tol" not in aligned and "tolerance" in aligned:
            aligned["lookup_tol"] = aligned["tolerance"]
    for k in ("outlines", "chat", "strict_cold", "lookup_tol"):
        if aligned.get(k) != cfg["aligned"].get(k):
            raise ValueError(f"E13 source mismatch for {k}")
    if not cfg["tiny"]:
        if prior.get("revision") not in (None, "local", cfg["revision"]):
            raise ValueError("E13 base fingerprint mismatch")
        if prior.get("revision") in (None, "local") and prior.get("model") != cfg["model"]:
            raise ValueError("Legacy checkpoint requires the original MODEL_DIR path")
    for seed in cfg["seeds"]:
        f = source_path(seed) / "last.pt"
        if not f.is_file():
            raise FileNotFoundError(f"Missing {f}. Point SOURCE_RUN to the matching training shard.")
    arm = read(root / config.SOURCE_EXPERIMENT / "arm.json")
    if arm.get("id", config.SOURCE_EXPERIMENT) != config.SOURCE_EXPERIMENT:
        raise ValueError("E13 training method does not match the arm metadata")
    return dict(
        training_arm=hashlib.sha256(json.dumps(arm, sort_keys=True).encode()).hexdigest(),
        training_version=prior.get("implementation", "legacy"),
        training_planner=(arm.get("service") or {}).get("model"),
    )


@torch.no_grad()
def evaluate_actor(path, seed, task, lm, cfg, set_seed):
    from tasks.catechol.policy import base_prompt

    oracle = task.oracle
    src = source_path(seed)
    checkpoint = src / "last.pt"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state" in weights:
        state = json.loads(weights["state"])
    elif "step" in weights and "obs" in weights:
        state = {"step": weights["step"], "observations": weights["obs"]}
    else:
        raise ValueError(f"Unrecognized checkpoint format in {checkpoint}")
    obs = [oracle.load_observation(o) for o in state["observations"]]
    if (
        state["step"] != cfg["rounds"]
        or len(obs) != cfg["initial"] + cfg["rounds"]
        or obs[-1].step != cfg["rounds"]
    ):
        raise ValueError("E13 requires completed training")
    if obs[: cfg["initial"]] != oracle.cold(seed, cfg["initial"]):
        raise ValueError("Cold start mismatch")
    if (src / "metrics.json").is_file() and not math.isclose(
        max(o.y for o in obs), read(src / "metrics.json")["BSF"], abs_tol=1e-8
    ):
        raise ValueError("E13 checkpoint does not match the training BSF")
    lm.adapters("actor").load_state_dict(weights["actor"], strict=True)
    del weights
    lm.use("actor")
    prompt = lm.format_prompt(base_prompt(oracle.space))
    set_seed(1400000000 + seed)
    samples = []
    for j in range(0, cfg["eval_draws"], 16):
        n = min(16, cfg["eval_draws"] - j)
        samples.extend(lm.grammar.draw(lm, prompt, n, cfg["temperature"], cfg["temperature"]))
    points = [x for x, _ in samples]
    if len(points) != cfg["eval_draws"] or not all(map(oracle.legal, points)):
        raise ValueError("Incomplete E13 draw")
    scores = oracle.score(points)
    rows = []
    best = max(o.y for o in obs)
    unique = []
    for i, (x, (y, source)) in enumerate(zip(points, scores)):
        novel = not any(oracle.same(x, o.x) for o in obs)
        first = not any(oracle.same(x, t) for t in unique)
        if first:
            unique.append(x)
        rows.append(
            dict(
                index=i,
                point=oracle.fmt(x),
                y=y,
                source=source,
                novel=int(novel),
                first=int(first),
                better_than_training_best=int(y > best),
            )
        )
    ys = [r["y"] for r in rows]
    metrics = dict(
        ActorMean=fmean(ys),
        ActorTop10=fmean(sorted(ys, reverse=True)[:10]),
        ActorBest=max(ys),
        UniqueRate=len(unique) / len(rows),
        NovelRate=fmean(r["novel"] for r in rows),
        BeatTrainingBestRate=fmean(r["better_than_training_best"] for r in rows),
    )
    save(
        path / "source.json",
        dict(
            path=str(src),
            sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            prompt=prompt,
            training_best=best,
            eval_seed=1400000000 + seed,
        ),
    )
    save(path / "initial.json", [vars(o) for o in obs[: cfg["initial"]]])
    table(path / "samples.csv", rows)
    save(path / "metrics.json", metrics)
    print("E13", config.SOURCE_EXPERIMENT, seed, metrics, flush=True)
