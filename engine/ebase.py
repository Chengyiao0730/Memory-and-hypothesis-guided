"""Original-domain GGOLLuM training entry point. Configure via config.py or environment."""

import math
import os
import random
import time
from dataclasses import asdict
from importlib.metadata import version

import numpy as np
import torch

import config
from engine.ebase_config import settings
from engine.benchmark import Benchmark, Observation
from engine.files import lock, read, save, sha, verify
from engine.learning import Critic, preferences, ipo
from engine.ebase_metrics import evaluate, report


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def protocol(cfg, model_dir, oracle):
    packages = ["torch", "transformers", "tokenizers", "numpy"]
    packages.extend(["peptides"] if cfg["task"] == "peptide" else ["rdkit", "scikit-learn"])
    code = [
        "config.py",
        "run.py",
        "engine/ebase.py",
        "engine/ebase_config.py",
        "engine/files.py",
        "engine/gpt2.py",
        "engine/learning.py",
        "engine/benchmark.py",
        "engine/ebase_metrics.py",
        "models/ebase.json",
    ]
    return dict(
        cfg,
        weights_sha256=verify(cfg["task"], model_dir, not cfg["tiny"]),
        data=oracle.hashes,
        library=oracle.stats,
        selection="first_valid_novel",
        prompt="bos_only",
        versions={p: version(p) for p in packages},
        code={p: sha(config.ROOT / p) for p in code},
    )


def sample(lm, oracle, obs, cfg, path, step):
    # Preserve order, duplicates and invalid slots. Do not top up to 16 unique points.
    observed = {o.x for o in obs}
    rejected = []
    for _ in range(cfg["max_empty_pools"]):
        batch = lm.draw(cfg["pool"])
        if len(batch) != cfg["pool"]:
            raise RuntimeError("Incomplete actor batch")
        xs = [oracle.canonical(x) for x, _ in batch]
        pick = next((i for i, x in enumerate(xs) if x is not None and x not in observed), None)
        if pick is not None:
            return batch, xs, pick, rejected
        rejected.append([x for x, _ in batch])
    save(path / "sampling_failures" / f"{step:04d}.json", dict(step=step, exhausted=rejected))
    raise RuntimeError(f"No valid novel observation at step {step}. Inspect {path}/sampling_failures.")


def round_step(path, lm, oracle, cfg, obs, step, seed):
    set_seed(seed * 100000 + step)
    start = time.perf_counter()
    critic = Critic(lm, obs, cfg)
    batch, xs, chosen, rejected = sample(lm, oracle, obs, cfg, path, step)
    valid = [i for i, x in enumerate(xs) if x is not None]
    mu, sd = critic.score([xs[i] for i in valid])
    local_pairs = preferences(mu, sd, cfg)
    pairs = [(valid[a], valid[b], wt) for a, b, wt in local_pairs]
    losses = ipo(lm, "", [batch[i][1] for i in valid], local_pairs, cfg)
    candidates = [
        dict(
            raw=raw,
            x=x,
            valid=x is not None,
            selected=i == chosen,
            origin="actor",
            mu=None,
            sigma=None,
            ucb=None,
        )
        for i, ((raw, _), x) in enumerate(zip(batch, xs))
    ]
    for i, mean, std in zip(valid, mu, sd):
        candidates[i].update(mu=mean, sigma=std, ucb=mean + math.sqrt(cfg["ucb_beta"]) * std)
    # The sole online observation. No objective values were used to rank the pool.
    observation = oracle.observe(xs[chosen], step, len(obs))
    record = dict(
        step=step,
        prompts={"actor": ""},
        bos_token_id=lm.bos,
        draws=len(batch) * (1 + len(rejected)),
        rejected_pools=rejected,
        candidates=candidates,
        answer_ids=[ids for _, ids in batch],
        pairs=pairs,
        critic_losses=critic.losses,
        ipo_losses=losses,
        probe=False,
        selected_index=chosen,
        observation=asdict(observation),
        seconds=time.perf_counter() - start,
    )
    save(path / "rounds" / f"{step:04d}.json", record)
    return observation, record


def optimize(path, seed, cfg, lm, oracle):
    path.mkdir(parents=True, exist_ok=True)
    obs = oracle.cold(seed, cfg["initial"])
    initial = [asdict(o) for o in obs]
    if (path / "initial.json").exists() and read(path / "initial.json") != initial:
        raise ValueError(f"Cold start changed in {path}")
    save(path / "initial.json", initial)
    actor = lm.adapters("actor")
    set_seed(seed)
    for part in actor:
        part.reset()
    checkpoint = path / "last.pt"
    start = 1
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=lm.device, weights_only=True)
        actor.load_state_dict(saved["actor"])
        start = saved["step"] + 1
        for step in range(1, start):
            row = read(path / "rounds" / f"{step:04d}.json")
            if row["step"] != step:
                raise ValueError("Invalid checkpoint trajectory")
            obs.append(Observation(**row["observation"]))
        print(f"Resume seed {seed} after {start - 1} rounds", flush=True)
    for step in range(start, cfg["rounds"] + 1):
        new, rec = round_step(path, lm, oracle, cfg, obs, step, seed)
        obs.append(new)
        tmp = path / "last.pt.tmp"
        torch.save({"step": step, "actor": actor.state_dict()}, tmp)
        os.replace(tmp, checkpoint)
        print(
            f"[{cfg['task']}] EBase seed={seed} {step}/{cfg['rounds']} y={new.y:.5f} "
            f"bsf={max(o.y for o in obs):.5f} valid={sum(c['valid'] for c in rec['candidates'])}"
            f"/{cfg['pool']} draws={rec['draws']} pairs={len(rec['pairs'])} "
            f"index={rec['selected_index']} {rec['seconds']:.2f}s",
            flush=True,
        )
    evaluate(path, oracle, cfg)


def train():
    cfg, folder, root = settings()
    action = config.ACTION
    if action in {"compare", "plot"}:
        with lock(root):
            report(root)
        return
    if action not in {"train", "check"}:
        raise ValueError("ACTION=train|check|compare|plot")
    if str(cfg["device"]).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available")
    torch.set_num_threads(cfg["cpu_threads"])
    print(
        f"Task={cfg['task']} method=EBase preset={cfg['preset']} model={cfg['model']} "
        f"device={cfg['device']} seeds={cfg['seeds']} rounds={cfg['rounds']} output={root}",
        flush=True,
    )
    if cfg["tiny"]:
        print("SMOKE ONLY: random GPT-2. Never report these scores as paper results.", flush=True)
    oracle = Benchmark(cfg["task"])
    proto = protocol(cfg, folder, oracle)
    print("Library:", proto["library"], flush=True)
    if action == "check":
        print("Preflight OK (files, oracle and device)")
        return
    with lock(root):
        target = root / "protocol.json"
        if target.exists():
            old = read(target)
            diff = [k for k in set(old) | set(proto) if old.get(k) != proto.get(k) and k != "device"]
            if diff:
                raise ValueError(f"Settings changed: {diff}. Choose a new RUN_NAME.")
        elif (root / "EBase").exists():
            raise ValueError("Refusing to resume without protocol.json")
        else:
            save(target, proto)
        save(
            root / "EBase" / "arm.json",
            dict(
                id="EBase",
                model=cfg["model"],
                planner=None,
                memory=False,
                selection="first_valid_novel",
            ),
        )
        lm = None
        for seed in cfg["seeds"]:
            path = root / "EBase" / f"seed_{seed:03d}"
            if (path / "metrics.json").is_file():
                print("Already complete:", path)
                continue
            if lm is None:
                from engine.gpt2 import Language

                set_seed(cfg["model_seed"])
                lm = Language(folder, cfg)
            optimize(path, seed, cfg, lm, oracle)
        report(root)
