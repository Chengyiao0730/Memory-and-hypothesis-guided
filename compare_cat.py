"""Read-only, paired comparisons across Catechol backbone models."""

from collections import defaultdict
from pathlib import Path
import sys
from engine.report import read, table, paired, average, save, METRICS

COMMON = (
    'data_sha256',
    'task',
    'tiny',
    'rounds',
    'initial',
    'pool',
    'rf_seed',
    'rf_trees',
    'lora',
    'critic_steps',
    'ipo_epochs',
    'temperature',
    'critic_lr',
    'actor_lr',
    'ipo_beta',
    'ucb_beta',
    'gp_lr',
    'max_grad_norm',
    'model_seed',
    'cap',
    'pair_batch',
    'margin_sd',
    'max_draw_attempts',
)


def compare(out, sources):
    protocol = None
    groups = defaultdict(dict)
    sources_log = []
    initials = {}
    models = {}
    arm_configs = {}
    task_type = None
    for label, path in sources:
        if label not in ('B1', 'B2'):
            raise ValueError("Specify B1=... or B2=... for every source")
        cfg = read(path / 'protocol.json')
        if cfg['task'] != 'catechol':
            raise ValueError('Catechol only')
        check = {k: cfg[k] for k in COMMON}
        check['aligned'] = {
            k: cfg['aligned'].get(k)
            for k in ('chat', 'outlines', 'strict_cold', 'lookup_tol', 'keep_opt', 'fixed_temp')
        }
        check['draws'] = cfg.get('eval_draws')
        if protocol and check != protocol:
            raise ValueError(
                f"Unmatched protocol in {path}: {[k for k in check if check[k] != protocol[k]]}"
            )
        protocol = check
        if models.setdefault(label, cfg['model']) != cfg['model']:
            raise ValueError('Multiple model paths for ' + label)
        files = sorted(path.glob('*/arm.json'))
        if not files:
            raise ValueError(f'No method metadata in {path}')
        for f in files:
            arm = read(f)
            m = f.parent.name
            kind = 'actor' if m.startswith('E13') else 'train'
            if task_type and task_type != kind:
                raise ValueError("Compare E13 separately")
            task_type = kind
            if kind == 'actor':
                m = 'E13_' + arm['source_experiment']
            group = label + '_' + m
            signature = (arm, cfg['improvement'], cfg['implementation'], cfg.get('revision'))
            if arm_configs.setdefault(group, signature) != signature:
                raise ValueError('Mixing different settings in ' + group)
            settings = cfg['improvement']
            sources_log.append(
                dict(
                    group=group,
                    folder=str(path),
                    base=cfg['model'],
                    source_code=cfg['implementation'],
                    planner=(arm.get('service') or {}).get('model', arm.get('training_planner', 'off')),
                    warmup=settings.get('warmup_rounds'),
                    free_context=settings.get('free_context'),
                    versions=cfg.get('versions'),
                )
            )
            for seed in cfg['seeds']:
                p = f.parent / f'seed_{seed:03d}'
                if seed in groups[group]:
                    raise ValueError(f'Duplicate {group}/{seed}')
                init = read(p / 'initial.json')
                if initials.setdefault(seed, init) != init:
                    raise ValueError('Cold starts differ for seed ' + str(seed))
                groups[group][seed] = read(p / 'metrics.json')
    if len(groups) < 2 or any(set(g) != set(initials) for g in groups.values()):
        raise ValueError("Supply at least two conditions with identical seed sets.")
    if not protocol['tiny'] and sorted(initials) != list(range(20)):
        print('WARNING: subset only.')
    if len(models) > 1 and len(set(models.values())) < len(models):
        raise ValueError('B1 and B2 use the same model path')
    fields = (
        METRICS + ('BSF_AUC',)
        if task_type == 'train'
        else tuple(next(iter(next(iter(groups.values())).values())))
    )
    rows = [
        dict(method=g, seed=s, **{k: u[k] for k in fields})
        for g, values in groups.items()
        for s, u in sorted(values.items())
    ]
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'source_audit.json', sources_log)
    table(
        out / 'comparison.csv',
        [dict(method=g, n=len(v), **average(list(v.values()), fields)) for g, v in groups.items()],
    )
    table(out / 'per_seed.csv', rows)
    table(out / 'paired.csv', paired(rows, fields, False))
    print('Compared:', sorted(groups), 'paired seeds:', len(initials))
    print('Review the recorded model paths, training settings and planner in source_audit.json.')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        raise SystemExit('python compare_cat.py OUTPUT B1=runs/first B2=runs/second')
    sources = []
    for arg in sys.argv[2:]:
        label, separator, path = arg.partition('=')
        if not separator or not path:
            raise SystemExit('Provide each source as B1=runs/first or B2=runs/second')
        sources.append((label, Path(path)))
    compare(Path(sys.argv[1]), sources)
