"""Unified GGOLLuM runner for all 3 tasks (Catechol / Peptide-AMP / SMILES-DRD2)."""
import config
from dataclasses import asdict
from importlib.metadata import version as pkg_version
import json
import math
import os
import random
import re
import sys
import time

from engine.report import read, save, report
from engine.experiments import select, specification

ROOT = config.ROOT


def validate(cfg):
    imp = cfg["improvement"]
    positive = ("rounds", "actor_batch", "embed_batch", "critic_steps", "ipo_epochs", "initial",
                "pair_batch", "cap", "cpu_threads", "max_draw_attempts", "rf_trees")
    if any(type(cfg[k]) is not int or cfg[k] < 1 for k in positive):
        raise ValueError("Training budgets and batch sizes must be positive integers in config.py")
    if not cfg["seeds"] or any(type(s) is not int or s < 0 for s in cfg["seeds"]) or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Choose distinct nonnegative integer seeds in config.py")
    if (type(cfg["pool"]) is not int or cfg["pool"] < 4 or cfg["ucb_beta"] < 0
            or any(cfg[k] <= 0 for k in ("temperature", "ipo_beta", "actor_lr", "critic_lr", "gp_lr", "max_grad_norm"))
            or not 0 < cfg["lora"]["top_fraction"] <= 1 or not 0 <= cfg["lora"]["dropout"] < 1
            or not cfg["lora"]["targets"] or cfg["lora"]["rank"] < 1):
        raise ValueError("Invalid model or training settings in config.py")
    if (any(type(imp[k]) is not int or imp[k] < 1 for k in
            ("planner_every", "ttl", "basic_recent", "elite_count", "near_count", "control_pairs", "recent_outcomes", "pending_count"))
            or type(imp["probe_every"]) is not int or imp["probe_every"] < 0
            or type(imp.get("warmup_rounds", 0)) is not int or imp.get("warmup_rounds", 0) < 0
            or type(imp.get("free_context", True)) is not bool
            or not 0 < imp["min_guided_fraction"] <= .5 or imp["delta"] <= 0):
        raise ValueError("Invalid IMPROVEMENT settings in config.py")
    if cfg["task"] == "catechol" and (len(imp.get("steps", [])) != 3 or min(imp["steps"]) <= 0):
        raise ValueError("Catechol requires 3 positive step sizes in TASK_DEFAULTS['catechol']['steps']")


def protocol(task, cfg):
    import torch, transformers, sklearn
    validate(cfg)
    cfg["data_sha256"] = task.oracle.data_sha256
    import hashlib
    sources = [ROOT / "run.py", ROOT / "config.py"] + sorted((ROOT/"engine").glob("*.py")) + sorted((ROOT/"tasks").rglob("*.py"))
    cfg["implementation"] = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    cfg["micro_batch"] = dict(actor=config.ACTOR_BS_OVERRIDE, embed=config.EMBED_BS_OVERRIDE,
                              checkpoint=config.FORCE_ACTOR_CHECKPOINT)
    cfg["protocol_version"] = 2
    if cfg["task"] == "drd2":
        import hashlib
        from tasks.drd2.selection import SOFT2
        cfg["protocol_version"] = 4
        cfg["oracle_sha256"] = hashlib.sha256(task.oracle.model_path.read_bytes()).hexdigest()
        cfg["drd2_fixed"]["prompt_sha256"] = hashlib.sha256(SOFT2.encode()).hexdigest()
    versions = dict(torch=str(torch.__version__), transformers=transformers.__version__, sklearn=sklearn.__version__)
    if not cfg["tiny"] and cfg.get("aligned", {}).get("outlines", False):
        try:
            versions["outlines_core"] = pkg_version("outlines_core")
        except Exception:
            versions["outlines_core"] = "installed"
    cfg["versions"] = versions
    if not cfg["tiny"]:
        model_dir = config.resolve_path(cfg["model"])
        if not model_dir.is_dir():
            raise SystemExit(f"MODEL_DIR does not exist: {model_dir}. Check config.py or set MODEL_DIR env var.")
        from transformers import AutoConfig
        if AutoConfig.from_pretrained(model_dir,local_files_only=True).model_type != "qwen2":
            raise ValueError("Simple requires a Qwen2.5 checkpoint. Use core for Qwen3.")
        cfg["revision"] = "local"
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
    target = root / 'protocol.json'
    if target.exists():
        previous = read(target)
        changes = [k for k in set(cfg) | set(previous) if k != 'device' and previous.get(k) != cfg.get(k)]
        if changes:
            raise SystemExit('Protocol mismatch (' + ', '.join(changes) + '). Change RUN_NAME in config.py.')
    else:
        save(target, cfg)


def set_seed(seed):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)


def checkpoint(path, lm, step, obs, policy, optimizer=None):
    import torch
    tmp = path / 'last.tmp'
    state = dict(step=step, observations=[asdict(o) for o in obs], hypotheses=policy.hypotheses)
    payload = dict(actor=lm.adapters('actor').state_dict(), state=json.dumps(state))
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path / 'last.pt')


def optimize(path, seed, method, task, lm, cfg):
    import torch
    from engine.learning import Critic, preferences, ipo
    oracle = task.oracle
    arm = specification(method, cfg["tiny"], cfg["task"])
    flags = arm.get("switches", {})
    policy = task.make_policy(method, cfg["improvement"], arm, seed, path)
    path.mkdir(parents=True, exist_ok=True)
    if (path / 'metrics.json').exists():
        return read(path / 'metrics.json')
    obs = oracle.cold(seed, cfg['initial'])
    save(path / 'initial.json', [asdict(o) for o in obs])
    set_seed(seed)
    for part in lm.adapters('actor'):
        part.reset()
    keep_opt = cfg.get('aligned', {}).get('keep_opt', False)
    actor_opt = torch.optim.AdamW(lm.adapters('actor').parameters(), lr=cfg['actor_lr'], weight_decay=0.) if keep_opt else None
    start = 1
    if (path / 'last.pt').exists():
        weights = torch.load(path / 'last.pt', map_location=lm.device, weights_only=True)
        lm.adapters('actor').load_state_dict(weights['actor'])
        if actor_opt is not None and 'optimizer' in weights:
            actor_opt.load_state_dict(weights['optimizer'])
        state = json.loads(weights['state'])
        obs = [oracle.load_observation(o) for o in state['observations']]
        policy.hypotheses = state['hypotheses']
        start = state['step'] + 1
        del weights
    for step in range(start, cfg['rounds'] + 1):
        before = time.perf_counter()
        set_seed(seed * 100000 + step)
        critic = Critic(lm, obs, cfg)
        branches, probe, plan = policy.plan(obs, step, cfg['pool'])
        if plan:
            save(path / 'plans' / f'{step:04d}.json', plan)
        forced = probe is not None
        blocked = [o.x for o in obs] + ([probe] if forced else [])
        points, answers, contexts, origins = [], [], [], []
        spans, prompts, branch_batches = {}, {}, {}
        draws = 0
        b1_novel = 0
        for branch, raw_context, count in branches:
            start_index = len(points)
            context = lm.format_prompt(raw_context)
            try:
                fresh, ids, attempts = lm.generate(context, count, blocked + points)
            except RuntimeError as exc:
                if task.name == "drd2" and str(exc).startswith("DRD2:"):
                    save(path / "sampling_failures" / f"{step:04d}_{branch}.json",
                         dict(step=step, branch=branch, need=count, error=str(exc), batches=lm.last_batches))
                raise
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
            origins.append('test')
        if (len(points) != cfg['pool'] or not all(oracle.legal(x) for x in points)
                or any(oracle.same(x, y) for i, x in enumerate(points) for y in points[:i] + [o.x for o in obs])):
            raise RuntimeError('Invalid, repeated or missing candidate')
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
        if flags:
            from tasks.drd2.selection import choose
            original_idx = idx
            bounds = [u+math.sqrt(cfg["ucb_beta"])*s for u,s in zip(mu,sd)]
            idx, matches = choose(points, bounds, flags, step, original_idx, forced,
                                  cfg["drd2_fixed"]["priority_rounds"])
        new = oracle.observe(points[idx], step, len(obs))
        obs.append(new)
        feedback = policy.feedback(new)
        candidates = [dict(x=x, origin=origins[i], mu=u, sigma=s,
                           ucb=u + math.sqrt(cfg['ucb_beta']) * s, selected=i == idx)
                      for i, (x, u, s) in enumerate(zip(points, mu, sd))]
        record = dict(step=step, prompts=prompts, spans=spans, prompt_tokens={k: len(lm.encode(v)) for k, v in prompts.items()},
                      answer_ids=answers, draws=draws, batches=branch_batches, candidates=candidates,
                      pairs=pairs, ipo_losses=losses, critic_losses=critic.losses,
                      probe=forced, selected_index=idx, observation=asdict(new), verdicts=feedback,
                      seconds=round(time.perf_counter() - before, 3))
        if task.name == "drd2":
            from tasks.drd2.diagnostics import round_counts
            record["sampling"] = round_counts(record)
            record.update(switches=flags, original_index=original_idx, matches=matches,
                          plain_ucb_index=max(range(n),key=bounds.__getitem__),
                          shared_incumbent_id=None, ipo_steps=len(losses))
        save(path / 'rounds' / f'{step:04d}.json', record)
        checkpoint(path, lm, step, obs, policy, optimizer=actor_opt)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(f"[{cfg['task']}] {method} seed={seed} {step}/{cfg['rounds']} y={new.y:.4f} "
              f"bsf={max(o.y for o in obs):.4f} B1={b1_novel}/{n} draws={draws} "
              f"pairs={len(pairs)} test={forced} {record['seconds']:.1f}s", flush=True)
        if task.name == "drd2":
            from tasks.drd2.diagnostics import format_counts
            print("[DRD2 sampling] " + format_counts(record["sampling"]), flush=True)
    save(path / 'observations.json', [asdict(o) for o in obs])
    save(path / 'hypotheses.json', policy.hypotheses)
    from engine.report import evaluate
    if task.name == "drd2":
        from tasks.drd2.diagnostics import export_sampling
        export_sampling(path)
    return evaluate(path, oracle, cfg)


def main(single=None):
    if len(sys.argv) > 1:
        raise SystemExit("This project takes no command-line arguments. Use config.py or env vars and run python run.py.")
    version = "simple" if config.TASK == "drd2" else "v1"
    tag = config.RUN_NAME or f"{config.TASK}_{version}_{config.PRESET}"
    tag = tag.replace(",", "_")
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', tag):
        raise SystemExit("Choose a short ASCII RUN_NAME without slashes in config.py.")
    root = config.resolve_path(config.OUTPUT_DIR) / tag
    if config.ACTION in ("compare", "plot"):
        if not (root / "protocol.json").is_file():
            raise SystemExit(f"No results at {root}. Check RUN_NAME in config.py.")
        if config.ACTION == "plot":
            from engine.figures import export
            export(root)
        else:
            report(root)
        return
    if config.ACTION == "check":
        cfg=config.settings()
        validate(cfg)
        print("Task",cfg["task"],"seeds",cfg["seeds"],"rounds",cfg["rounds"],"run",tag)
        from tasks import load_task
        import torch
        from engine.language import Language
        torch.set_num_threads(cfg["cpu_threads"])
        task=load_task(cfg["task"], tiny=cfg["tiny"], cfg=cfg)
        protocol(task, cfg)
        print("LoRA",cfg["lora"])
        for name in select(single or config.EXPERIMENT):
            arm=specification(name,cfg["tiny"],cfg["task"])
            print(name,arm.get("switches",{}),"Planner",arm["planner"])
        set_seed(cfg["model_seed"])
        lm=Language(cfg, task)
        for s in cfg["seeds"]:
            task.oracle.cold(s,cfg["initial"])
        print("OK",type(lm.model).__name__,type(lm.grammar).__name__,"No remote request or training performed.")
        return
    if config.ACTION != "train":
        raise SystemExit("Check ACTION in config.py (train / compare / plot).")
    cfg = config.settings()
    methods = select(single or config.EXPERIMENT)
    for name in methods:
        specification(name, cfg["tiny"], cfg["task"])
    from tasks import load_task
    task = load_task(cfg["task"], tiny=cfg["tiny"], cfg=cfg)
    cfg = protocol(task, cfg)
    import torch
    from engine.language import Language
    torch.set_num_threads(cfg["cpu_threads"])
    lock_protocol(root, cfg)
    for name in methods:
        target = root / name / "arm.json"
        arm = specification(name, cfg["tiny"], cfg["task"])
        if target.exists() and arm != read(target):
            raise SystemExit(f"Settings for {name} changed. Choose a new RUN_NAME.")
        if 'switches' in arm:
            print(name, arm['switches'], 'LoRA', cfg['lora']['targets'], flush=True)
        save(target, arm)
    aligned = cfg.get("aligned", {})
    imp = cfg.get("improvement", {})
    retry_ver = cfg.get("drd2_retry", {}).get("version")
    print(f"Task: {cfg['task']} | Methods: {methods} | Model: {cfg['model']} | device: {cfg['device']} | output: {root} "
          f"| chat={aligned.get('chat')} outlines={aligned.get('outlines')} keep_opt={aligned.get('keep_opt')} "
          f"fixed_temp={aligned.get('fixed_temp')} free_ctx={imp.get('free_context')} warmup={imp.get('warmup_rounds')}"
          + (f" drd2_retry={retry_ver}" if retry_ver else ""),
          flush=True)
    if cfg["task"] == "drd2":
        print(f"DRD2 domain: {cfg['drd2_domain']} | seeds={cfg['seeds']} rounds={cfg['rounds']}", flush=True)
    lm = None
    for name in methods:
        for seed in cfg['seeds']:
            path = root / name / f'seed_{seed:03d}'
            if (path / 'metrics.json').exists():
                print('Already complete:', path)
                continue
            if lm is None:
                set_seed(cfg['model_seed'])
                lm = Language(cfg, task)
                print(f"VRAM profile: embed_bs={lm.embed_bs}, actor_bs={lm.actor_bs}, force_actor_ck={lm.force_actor_ck}, grammar={type(lm.grammar).__name__}", flush=True)
            if cfg["task"]=="drd2":
                lm._embed_cache.clear()
                lm._logp_cache.clear()
            optimize(path, seed, name, task, lm, cfg)
        report(root, draw_figures=name == methods[-1])


if __name__ == '__main__':
    main()
