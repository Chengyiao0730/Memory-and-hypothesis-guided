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
    source_files = [ROOT / 'run.py'] + sorted((ROOT / 'engine').glob('*.py')) + sorted((ROOT / 'tasks').rglob('*.py'))
    cfg["implementation"] = hashlib.sha256(b"".join(p.read_bytes() for p in source_files)).hexdigest()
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


def checkpoint(path, lm, step, obs, policy, optimizer=None, frontier=None, last_bsf_step=0):
    import torch
    tmp = path / 'last.tmp'
    state = dict(step=step, observations=[asdict(o) for o in obs], hypotheses=policy.hypotheses)
    if frontier is not None:
        state['frontier'] = {str(k): float(v) for k, v in frontier.items()}
        state['last_bsf_step'] = int(last_bsf_step)
    payload = dict(actor=lm.adapters('actor').state_dict(), state=json.dumps(state))
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path / 'last.pt')


def optimize(path, seed, method, task, lm, cfg):
    import torch
    from engine.learning import Critic, preferences, ipo
    from engine.guard import guarded
    oracle = task.oracle
    finite = hasattr(oracle, 'domain')
    arm = specification(method, cfg["tiny"])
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
    lm._embed_cache.clear()
    lm._logp_cache.clear()
    start = 1
    actor_frontier = {}
    last_bsf_step = 0
    if (path / 'last.pt').exists():
        weights = torch.load(path / 'last.pt', map_location=lm.device, weights_only=True)
        lm.adapters('actor').load_state_dict(weights['actor'])
        if actor_opt is not None and 'optimizer' in weights:
            actor_opt.load_state_dict(weights['optimizer'])
        state = json.loads(weights['state'])
        obs = [oracle.load_observation(o) for o in state['observations']]
        policy.hypotheses = state['hypotheses']
        actor_frontier = {int(k): float(v) for k, v in state.get('frontier', {}).items()}
        last_bsf_step = int(state.get('last_bsf_step', 0))
        start = state['step'] + 1
        del weights

    for step in range(start, cfg['rounds'] + 1):
        before = time.perf_counter()
        set_seed(seed * 100000 + step)
        critic = Critic(lm, obs, cfg)
        ard_w = critic.ard_weights()
        if finite:
            branches, probe, plan = policy.plan(obs, step, cfg['pool'], weights=ard_w, frontier=actor_frontier)
        else:
            branches, probe, plan = policy.plan(obs, step, cfg['pool'])
        if plan:
            save(path / 'plans' / f'{step:04d}.json', plan)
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
            if finite:
                if branch == 'guided' and count > 0:
                    allowed, locality = policy.guided_support(obs, exclude, count, weights=ard_w)
                    fresh, ids, attempts = lm.generate(
                        context, count, exclude,
                        allowed=allowed, temperature=cfg['temperature'], capacity_prior=0.5,
                    )
                    if not set(fresh).issubset(set(allowed)):
                        raise RuntimeError("Guided decoder returned a point outside its anchored support")
                else:
                    # Capacity-calibrated unbiased exploration on numeric Tries; standard temperature on Suzuki.
                    free_t = cfg['temperature'] if oracle.domain.is_categorical else max(cfg['temperature'], 1.5)
                    free_cap = 0.5 if oracle.domain.is_categorical else 1.0
                    fresh, ids, attempts = lm.generate(
                        context, count, exclude,
                        allowed=None, temperature=free_t, capacity_prior=free_cap,
                    )
            else:
                fresh, ids, attempts = lm.generate(context, count, exclude)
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
        ucb = [u + math.sqrt(cfg['ucb_beta']) * s for u, s in zip(mu, sd)]

        # Update Actor replay frontier with unselected natural Actor draws (purely generative).
        if finite:
            obs_set = {o.x for o in obs}
            for x_pt, val in zip(points[:n], ucb[:n]):
                if x_pt not in obs_set:
                    actor_frontier[x_pt] = float(val)
            if len(actor_frontier) > 64:
                top_f = sorted(actor_frontier.items(), key=lambda kv: -kv[1])[:64]
                actor_frontier = dict(top_f)

        pairs = []
        for lo, hi in spans.values():
            if hi - lo > 1:
                pairs.extend((lo + w, lo + l, wt) for w, l, wt in preferences(mu[lo:hi], sd[lo:hi], cfg))
        if finite and cfg.get('ipo_guard', False):
            losses = guarded(lm, contexts, answers, pairs, cfg, path, step, optimizer=actor_opt)
        else:
            losses = ipo(lm, contexts, answers, pairs, cfg, optimizer=actor_opt)

        if finite and cfg.get('ucb_top', False):
            best_ucb_idx = max(range(len(ucb)), key=lambda i: ucb[i])
            if forced:
                # Critic-gated probe verification: prioritize strong Planner probes without wasting budget on low-UCB outliers.
                probe_rank = 1 + sum(1 for v in ucb if v > ucb[n])
                if probe_rank <= 4 or (step - last_bsf_step) >= 5:
                    idx = n
                    selection_rule = f'probe_gated(rank={probe_rank})'
                else:
                    idx = best_ucb_idx
                    selection_rule = f'ucb_top_over_probe(rank={probe_rank})'
            else:
                idx = best_ucb_idx
                selection_rule = 'ucb_top'
        else:
            slot = random.Random(700000000 + seed * 100000 + step).randrange(n)
            idx = n if forced else spans[origins[slot]][0]
            selection_rule = 'probe' if forced else 'branch_first'

        prev_best = max(o.y for o in obs)
        new = oracle.observe(points[idx], step, len(obs))
        if new.y > prev_best:
            last_bsf_step = step
        obs.append(new)
        if finite:
            actor_frontier.pop(new.x, None)
            feedback = policy.feedback(new, obs)
        else:
            feedback = policy.feedback(new)

        candidates = [
            dict(x=x, origin=origins[i], mu=u, sigma=s, ucb=ucb[i], selected=i == idx)
            for i, (x, u, s) in enumerate(zip(points, mu, sd))
        ]
        record = dict(
            step=step, prompts=prompts, spans=spans,
            prompt_tokens={k: len(lm.encode(v)) for k, v in prompts.items()},
            answer_ids=answers, draws=draws, batches=branch_batches, candidates=candidates,
            pairs=pairs, ipo_losses=losses, critic_losses=critic.losses,
            probe=forced, selected_index=idx, selection_rule=selection_rule,
            observation=asdict(new), verdicts=feedback,
            seconds=round(time.perf_counter() - before, 3),
        )
        if locality is not None:
            record['guided_locality'] = locality
        ksum = critic.kernel_summary()
        if ksum is not None:
            record['critic_kernel'] = ksum
        if finite:
            record['selected_configuration'] = oracle.domain.describe(new.x)
        save(path / 'rounds' / f'{step:04d}.json', record)
        checkpoint(path, lm, step, obs, policy, optimizer=actor_opt,
                   frontier=actor_frontier if finite else None, last_bsf_step=last_bsf_step)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(f"[{cfg['task']}] {method} seed={seed} {step}/{cfg['rounds']} y={new.y:.4f} "
              f"bsf={max(o.y for o in obs):.4f} B1={b1_novel}/{n} draws={draws} "
              f"pairs={len(pairs)} test={forced} rule={selection_rule} {record['seconds']:.1f}s", flush=True)

    save(path / 'observations.json', [asdict(o) for o in obs])
    save(path / 'hypotheses.json', policy.hypotheses)
    from engine.report import evaluate
    return evaluate(path, oracle, cfg)


def model_stamp(folder):
    import hashlib
    files = list(sorted(folder.glob('*.safetensors')))
    if not files:
        raise FileNotFoundError(f'No safetensors found in {folder}')
    index = folder / 'model.safetensors.index.json'
    if index.exists() and not set(read(index)['weight_map'].values()) <= {p.name for p in files}:
        raise FileNotFoundError('Incomplete local model shards')
    h = hashlib.sha256()
    for p in [folder / 'config.json', folder / 'tokenizer_config.json', folder / 'tokenizer.json', index, *files]:
        if p.is_file():
            h.update(f'{p.name}/{p.stat().st_size}'.encode())
            with p.open('rb') as f:
                if p.suffix == '.safetensors':
                    h.update(f.read(65536))
                    f.seek(max(0, p.stat().st_size - 65536))
                h.update(f.read())
    return h.hexdigest()


def main(single=None):
    methods = select(single or config.EXPERIMENT)
    tag = config.RUN_NAME or f"{config.TASK}_{'_'.join(methods)}_{config.PRESET}"
    tag = tag.replace(',', '_')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', tag):
        raise ValueError("Invalid RUN_NAME")
    root = config.resolve_path(config.OUTPUT_DIR) / tag
    if config.ACTION in ('compare', 'plot'):
        return report(root)
    if config.ACTION not in ('train', 'check'):
        raise ValueError('ACTION=train/check/compare/plot')
    cfg = config.settings()
    from tasks import load_task
    from engine.language import Language
    from engine.e13 import evaluate_actor, source_info
    import torch
    torch.set_num_threads(cfg['cpu_threads'])
    task = load_task(cfg['task'], tiny=cfg['tiny'], cfg=cfg)
    protocol(task, cfg)
    arms = {name: specification(name, cfg['tiny']) for name in methods}
    if 'E13' in arms:
        arms['E13'].update(source_info(cfg))
    print(f"Task={task.name} methods={methods} preset={config.PRESET} version={cfg['protocol_version']} "
          f"model={cfg['model']} device={cfg['device']} seeds={cfg['seeds']} initial={cfg['initial']} "
          f"rounds={cfg['rounds']} free_ctx={cfg['improvement']['free_context']} "
          f"warmup={cfg['improvement']['warmup_rounds']} output={root}", flush=True)
    if task.name != 'catechol':
        print(f"Finite v3: residual_critic={cfg['residual_critic']} ucb_top={cfg['ucb_top']} "
              f"ipo_guard={cfg['ipo_guard']} gp_refine={cfg['gp_refine_steps']}", flush=True)
    for name, arm in arms.items():
        print(name, 'Planner', arm.get('service', {}).get('model', 'OFF'), flush=True)
    if config.ACTION == 'check':
        set_seed(cfg['model_seed'])
        lm = Language(cfg, task)
        for s in cfg['seeds']:
            task.oracle.cold(s, cfg['initial'])
        print('OK', type(lm.model).__name__, type(lm.grammar).__name__, 'No remote request or training performed.')
        return
    lock_protocol(root, cfg)
    for name, arm in arms.items():
        target = root / name / 'arm.json'
        if target.exists() and read(target) != arm:
            raise ValueError('Method or service changed. Use a new RUN_NAME.')
        save(target, arm)
    lm = None
    for name in methods:
        for seed in cfg['seeds']:
            path = root / name / f'seed_{seed:03d}'
            if (path / 'metrics.json').exists():
                if name == 'E13':
                    from engine.e13 import source_path
                    import hashlib
                    prev = read(path / 'source.json')
                    digest = hashlib.sha256((source_path(seed) / 'last.pt').read_bytes()).hexdigest()
                    if digest != prev['sha256']:
                        raise ValueError('E13 source checkpoint changed. Use a new RUN_NAME.')
                print('Already complete:', path)
                continue
            if lm is None:
                set_seed(cfg['model_seed'])
                lm = Language(cfg, task)
                print(f"VRAM profile: embed_bs={lm.embed_bs}, actor_bs={lm.actor_bs}, "
                      f"force_actor_ck={lm.force_actor_ck}, grammar={type(lm.grammar).__name__}", flush=True)
            if name == 'E13':
                evaluate_actor(path, seed, task, lm, cfg, set_seed)
            else:
                optimize(path, seed, name, task, lm, cfg)
    report(root)


if __name__ == '__main__':
    main()
