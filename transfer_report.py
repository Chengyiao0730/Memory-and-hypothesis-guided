"""Report one merged result per transfer task. Each task may have its own E0..E3 subset."""

from pathlib import Path
from statistics import fmean
import sys

from engine.experiments import ONLINE
from engine.report import read, table, paired, check_planners
from tasks.table import HPO

TASKS = ('hplc', 'suzuki', 'svm', 'xgboost')
FIELDS = ('BSF', 'Mean', 'Top10', 'PoolMean', 'Regret', 'RegretAUC', 'Top5Rate')
MATCH = (
    'protocol_version',
    'preset',
    'model',
    'revision',
    'pool',
    'lora',
    'temperature',
    'implementation',
    'seeds',
    'versions',
    'actor_lr',
    'critic_lr',
    'ipo_epochs',
    'critic_steps',
    'gp_lr',
    'micro_batch',
    'ipo_beta',
    'ucb_beta',
    'pair_batch',
)


def summarize(rows, metric, method, hpo):
    groups = {}
    for row in rows:
        if row['method'] == method:
            key = row['seed'] % 5 if hpo else row['seed']
            groups.setdefault(key, []).append(row[metric])
    if not groups or any(None in values for values in groups.values()):
        return None
    return fmean(fmean(values) for values in groups.values())


def evaluate(roots, out):
    results, contrasts, seen = [], [], set()
    reference = planner = None
    for root in roots:
        cfg = read(root / 'protocol.json')
        task = cfg['task']
        if task not in TASKS or task in seen:
            raise ValueError('Provide exactly one merged folder per transfer task.')
        seen.add(task)
        if cfg["preset"] == "paper":
            expected = (5, 100) if task in HPO else (10, 50)
            if (cfg["initial"], cfg["rounds"]) != expected or cfg["pool"] != 16:
                raise ValueError(f"Incorrect paper budget for {task}")
        check = {k: cfg[k] for k in MATCH if k in cfg}
        # The task-specific geometry differs. Verify every profile before
        # checking the shared model, schedule and training parameters.
        if task == 'hplc':
            from run import HPLC_DESIGN

            if cfg.get('hplc_design') != HPLC_DESIGN:
                raise ValueError('Different design settings for HPLC')
            expected = 'hplc-stratified-v2'
        else:
            from tasks.feature_design import options

            profile = options(task)
            if cfg.get('feature_design') != profile:
                raise ValueError(f'Different design settings for {task}')
            expected = profile['name']
        if cfg.get('protocol_version') != 'transfer-2-' + expected:
            raise ValueError(f'Incorrect design protocol for {task}')
        check['protocol_version'] = 'transfer-2-design'
        seeds = check['seeds'] = sorted(check['seeds'])
        check['schedule'] = {
            k: cfg['improvement'][k]
            for k in ('warmup_rounds', 'planner_every', 'free_context', 'probe_every')
        }
        if reference is not None and reference != check:
            raise ValueError('Cross-task model, seed list, training protocol or schedule differs.')
        reference = check
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError(f'Empty or duplicate seeds in {task}')
        if cfg['preset'] == 'paper' and seeds != list(range(20)):
            raise ValueError('Formal transfer summary requires seeds 0..19.')
        arms = {f.parent.name: read(f) for f in sorted(root.glob('*/arm.json'))}
        if not arms or not set(arms) <= set(ONLINE):
            raise ValueError(f'{root} needs one or more arms in {ONLINE}')
        check_planners(arms)
        for name, arm in arms.items():
            if arm['id'] != name:
                raise ValueError(f'Mismatched arm in {root / name}')
            if name in ('E2', 'E3'):
                if planner is not None and planner != arm['service']:
                    raise ValueError('Planner settings differ across tasks.')
                planner = arm['service']
        rows = []
        for seed in seeds:
            start = None
            for method in arms:
                p = root / method / f'seed_{seed:03d}'
                init = read(p / 'initial.json')
                if start is not None and init != start:
                    raise ValueError(f'Initial observations differ in {task} seed {seed}')
                start = init
                stats = read(p / 'metrics.json')
                if stats['OnlineCalls'] != cfg['rounds']:
                    raise ValueError(f'Unequal budget in {p}')
                rows.append(dict(method=method, seed=seed, **stats))
        hpo = task in HPO
        fields = [f for f in FIELDS if all(r[f] is not None for r in rows)]
        matched = list(paired(rows, fields, hpo))
        contrasts.extend(dict(task=task, budget=cfg['rounds'], **r) for r in matched)
        baseline = {r['metric']: r for r in matched if r['contrast'] == 'E3 - E0'}
        for f in FIELDS:
            values = {m: summarize(rows, f, m, hpo) for m in ONLINE}
            comparison = baseline.get(f, {})
            results.append(
                dict(
                    task=task,
                    protocol=cfg["protocol_version"],
                    budget=cfg['rounds'],
                    metric=f,
                    direction='min' if f.startswith('Regret') else 'max',
                    **values,
                    **{
                        k: comparison.get(k)
                        for k in (
                            'contrast',
                            'delta',
                            'ci_low',
                            'ci_high',
                            'paired_seeds',
                            'unit',
                            'units',
                            'wins',
                            'ties',
                            'losses',
                        )
                    },
                )
            )
    if seen != set(TASKS):
        raise ValueError('Missing ' + str(set(TASKS) - seen))
    main = [r for r in results if r['metric'] == 'RegretAUC']
    summary = dict(preset=reference['preset'], metric='RegretAUC', tasks=len(main))
    for method in ONLINE:
        values = [r[method] for r in main if r[method] is not None]
        summary[method] = fmean(values) if values else None
        summary[method + '_tasks'] = len(values)
    # A partial baseline is paired only on the intersection of tasks.
    deltas = [r['delta'] for r in main if r['delta'] is not None]
    summary.update(
        paired_tasks=len(deltas),
        macro_delta=fmean(deltas) if deltas else None,
        tasks_improved=sum(d < 0 for d in deltas) if deltas else None,
    )
    out.mkdir(parents=True, exist_ok=False)
    table(out / 'transfer.csv', results)
    if contrasts:
        table(out / 'transfer_paired.csv', contrasts)
    table(out / 'macro.csv', [summary])
    print('Primary outcome: RegretAUC (lower is better). Blank cells indicate missing arms.')
    for r in main:
        print(r['task'], {m: r[m] for m in ONLINE if r[m] is not None})
    print(summary)
    print(out)


if __name__ == '__main__':
    if len(sys.argv) != 6:
        raise SystemExit('python transfer_report.py OUTPUT HPLC SUZUKI SVM XGBOOST')
    evaluate([Path(x) for x in sys.argv[2:]], Path(sys.argv[1]))
