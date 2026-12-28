"""Offline metrics and paired comparisons across Catechol, Peptide-AMP, and SMILES-DRD2."""
import csv
import json
import os
from statistics import fmean, stdev

METRICS = ('BSF', 'Mean', 'Top10', 'PoolMean')
TASK_LABELS = {
    'catechol': 'Catechol',
    'peptide': 'Peptide-AMP',
    'drd2': 'SMILES-DRD2',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def table(path, rows):
    rows = list(rows)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics(initial, selected, pools):
    return dict(BSF=max([*initial, *selected]), Mean=fmean(selected),
                Top10=fmean(sorted(selected, reverse=True)[:10]) if len(selected) >= 10 else None,
                PoolMean=fmean(pools))


def evaluate(path, oracle, cfg):
    initial = [o['y'] for o in read(path / 'initial.json')]
    selected, pools, trajectory = [], [], []
    deser = getattr(oracle, 'deserialize_x', lambda x: x)
    for step in range(1, cfg['rounds'] + 1):
        row = read(path / 'rounds' / f'{step:04d}.json')
        points = [deser(p['x']) for p in row['candidates']]
        if len(points) != cfg['pool']:
            raise ValueError('Inconsistent pool size')
        chosen = row['observation']
        if points[row['selected_index']] != deser(chosen['x']):
            raise ValueError('Selected candidate mismatch')
        selected.append(chosen['y'])
        scores = [y for y, source in oracle.score(points)]
        pools.append(fmean(scores))
        actor_mean = fmean(y for p, y in zip(row['candidates'], scores) if p['origin'] != 'test')
        trajectory.append(dict(step=step, actor_pool=actor_mean, score=selected[-1], source=chosen['source'],
                               probe=int(row['probe']), pairs=len(row['pairs']), pool_this_round=pools[-1],
                               **metrics(initial, selected, pools)))
    table(path / 'trajectory.csv', trajectory)
    scores = metrics(initial, selected, pools)
    scores.update(BSF_AUC=fmean(t['BSF'] for t in trajectory),
                  ActorPoolMean=fmean(t['actor_pool'] for t in trajectory))
    save(path / 'metrics.json', scores)
    return scores


def average(rows, fields=METRICS):
    out = {}
    for name in fields:
        xs = [r[name] for r in rows if r[name] is not None]
        out[name] = fmean(xs) if xs else None
        out[name + '_sd'] = stdev(xs) if len(xs) > 1 else None
    return out


def show(name, data):
    def fmt(m):
        if data[m] is None:
            return 'NA'
        sd = data.get(m + '_sd')
        return f'{data[m]:.5f}' + (f' +/- {sd:.5f}' if sd is not None else '')
    print(f'{name:20s} ' + ' '.join(f'{fmt(m):>22s}' for m in METRICS), flush=True)


def diagnostics(path, arm):
    verdicts = read(path / 'hypotheses.json')
    supported = sum(h['status'] == 'supported' for h in verdicts)
    refuted = sum(h['status'] == 'refuted' for h in verdicts)
    uncertain = sum(h['status'] == 'inconclusive' for h in verdicts)
    tested = supported + refuted + uncertain
    plans = [read(p) for p in sorted((path / 'plans').glob('*.json'))] if (path / 'plans').is_dir() else []
    events, pin, pout, calls, planner_time = [], 0, 0, 0, 0.
    for p in plans:
        log = p.get('planner')
        if not log:
            continue
        calls += 1
        planner_time += log.get('seconds', 0.)
        for e in log.get('events', []):
            events.append(e)
            pin += e.get('prompt_tokens', 0)
            pout += e.get('completion_tokens', 0)
    svc = arm.get('service') or {}
    a, b = svc.get('input_per_million'), svc.get('output_per_million')
    cost = None if None in (a, b, pin, pout) else (a * pin + b * pout) / 1e6
    rows = [read(p) for p in sorted((path / 'rounds').glob('*.json'))]
    return dict(hypotheses=len(verdicts), supported=supported, refuted=refuted, inconclusive=uncertain,
                accuracy=supported / (supported + refuted) if supported + refuted else None,
                coverage=tested / len(verdicts) if verdicts else None,
                inconclusive_rate=uncertain / tested if tested else None,
                observations=len(rows), probes=sum(r['probe'] for r in rows),
                planning_steps=calls, http_requests=len(events),
                invalid_rate=sum(e['status'] == 'invalid' for e in events) / len(events) if events else None,
                input_tokens=pin, output_tokens=pout, estimated_cost=cost,
                planner_seconds=planner_time, search_seconds=sum(r['seconds'] for r in rows))


def report(root, draw_figures=True):
    output = _summarize(root)
    if draw_figures:
        import config
        if config.PLOT_ENABLED:
            from .figures import export
            export(root, automatic=True)
    return output


def _summarize(root):
    plan = read(root / 'protocol.json')
    seeds = plan['seeds']
    arms = {p.parent.name: read(p) for p in sorted(root.glob('*/arm.json'))}
    output, raw, diag, by_arm = [], [], [], {}
    fields = (*METRICS, 'BSF_AUC', 'ActorPoolMean')
    initials = {}
    tlabel = TASK_LABELS.get(plan.get('task', ''), plan.get('task', 'Task'))
    print('\n' + (f'SMOKE ({tlabel}) | random actor + mock planner' if plan['tiny'] else f'{tlabel} | Qwen2.5-7B Base'))
    print(' ' * 21 + ' '.join(f'{m:>22s}' for m in METRICS))
    for name, arm in arms.items():
        paths = [root / name / f'seed_{s:03d}' for s in seeds]
        if not all((p / 'metrics.json').is_file() for p in paths):
            print('Pending:', name)
            continue
        by_arm[name] = {}
        for seed, path in zip(seeds, paths):
            initial = read(path / 'initial.json')
            if initials.setdefault(seed, initial) != initial:
                raise ValueError(f'Inconsistent cold start for seed {seed}')
            values = read(path / 'metrics.json')
            raw.append(dict(experiment=name, seed=seed, **values))
            diag.append(dict(experiment=name, seed=seed, **diagnostics(path, arm)))
            by_arm[name][seed] = values
        stats = average(list(by_arm[name].values()), fields)
        show(name, stats)
        output.append(dict(experiment=name, label=arm['label'], seeds=len(seeds), rounds=plan['rounds'], **stats))
    if not output:
        raise RuntimeError('No completed experiments in this RUN_NAME.')
    deltas, paired = [], []
    comparisons = [(n, 'E0') for n in by_arm if n != 'E0']
    comparisons += [(n, 'E3') for n in by_arm if n not in ('E0', 'E1', 'E2', 'E3', 'E6', 'E7')]
    comparisons += [('E3', 'E1'), ('E3', 'E2'), ('E3', 'E6'), ('E1', 'E7'), ('E6', 'E1'), ('E5', 'E4')]
    for x, y in comparisons:
        if x not in by_arm or y not in by_arm:
            continue
        diff = []
        for seed in seeds:
            a, b = by_arm[x][seed], by_arm[y][seed]
            d = {k: a[k] - b[k] if None not in (a[k], b[k]) else None for k in fields}
            paired.append(dict(contrast=f'{x}-{y}', seed=seed, **d))
            diff.append(d)
        deltas.append(dict(contrast=f'{x}-{y}', seeds=len(seeds), **average(diff, fields)))
    table(root / 'comparison.csv', output)
    table(root / 'summary.csv', output)
    table(root / 'per_seed.csv', raw)
    table(root / 'diagnostics.csv', diag)
    if deltas:
        table(root / 'paired_differences.csv', deltas)
        table(root / 'paired_seeds.csv', paired)
    from .study_view import render
    render(root, plan, output)
    print('Results:', root / 'comparison.csv')
    return output
