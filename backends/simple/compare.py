"""Read completed matched DRD2 runs. No GPU, model weights or Planner key needed."""
import csv
import json
import math
import os
from pathlib import Path
import re
from datetime import datetime
from statistics import fmean
import config
from engine.report import read, save, table, report, average, METRICS
from engine.figures import _trajectory, _quantile


def check(ok,message):
    if not ok:
        raise ValueError(message)


def tags(value):
    xs = [s.strip() for s in value.split(',')]
    check(all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',x) for x in xs) and len(set(xs))==len(xs),
          'Use distinct names, for example COMPARE_RUNS=latest,first')
    return xs


def sources(base,tag,arm):
    dirs = [base/tag,base/(tag+'_'+arm)]
    for prefix in (tag,tag+"_"+arm):
        dirs += sorted(d for d in base.glob(prefix+'_g*') if re.fullmatch(re.escape(prefix)+r'_g\d+',d.name))
    for d in dirs:
        if (d/arm/'arm.json').is_file():
            yield d


def collect(base,tag,arms):
    paths,settings,cold,by_arm = {},None,{},{}
    for method in arms:
        paths[method]={}
        for d in sources(base,tag,method):
            proto = read(d/'protocol.json')
            check(proto['task']=='drd2' and 'drd2_fixed' in proto,f'Wrong project version at {d}')
            plan = {k:v for k,v in proto.items() if k not in ('seeds','device')}
            if settings is None:
                settings = plan
            different=[k for k in settings.keys()|plan.keys() if settings.get(k)!=plan.get(k)]
            check(not different,f'Incompatible shared settings for {tag} in {d}: {different}')
            arm=read(d/method/'arm.json')
            check(arm.get('id')==method and by_arm.setdefault(method,arm)==arm, f'Planner/arm mismatch in {d}')
            for seed in proto['seeds']:
                path = d/method/f'seed_{seed:03d}'
                check(seed not in paths[method], f'Duplicate seed {method}/{seed} in {tag}')
                check((path/'metrics.json').is_file() and (path/'trajectory.csv').is_file(),f'Incomplete: {path}')
                initial = read(path/'initial.json')
                check(cold.setdefault(seed,initial)==initial,f'Mismatched cold start: {path}')
                check(len(initial)==proto['initial'], f'Bad initialization in {path}')
                metrics = read(path/'metrics.json')
                with (path/'trajectory.csv').open(encoding='utf-8-sig') as fd:
                    trajectory=list(csv.DictReader(fd))
                check([int(r['step']) for r in trajectory]==list(range(1,1+plan['rounds'])), f'Incomplete trajectory: {path}')
                check(len(list((path/'rounds').glob('*.json')))==plan['rounds'],f'Round count mismatch: {path}')
                for metric in METRICS:
                    val=metrics[metric]
                    if val is None and metric=='Top10' and plan['rounds']<10:
                        continue
                    check(math.isfinite(val) and math.isclose(val,float(trajectory[-1][metric])), f'{path}: mismatched {metric}')
                paths[method][seed]=path.resolve()
        check(paths[method],f'Missing {tag} / {method}. Use COMPARE_METHODS=E0 for an E0-only report.')
    seeds=sorted(cold)
    check(all(sorted(paths[a])==seeds for a in arms),f'Unpaired seeds for {tag}')
    if os.getenv("SEEDS"):
        check(seeds==sorted(config.PRESETS[config.PRESET]['seeds']),f'{tag} does not match expected SEEDS.')
    return {**settings,'seeds':seeds,'device':'cpu'},paths,by_arm,cold


def chart(out, curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    series=list(dict.fromkeys((r["case"],r["method"]) for r in curves))
    num_rows=(len(series)+2)//3
    fig.subplots_adjust(top=.91-.043*num_rows,hspace=.42,wspace=.19,left=.075,right=.97,bottom=.09)
    palette=plt.get_cmap("tab10")
    for i,ax in enumerate(axes.flat):
        field=METRICS[i]
        ax.set_title(dict(BSF='Best so far',Mean='Mean selected score',Top10='Mean of top 10',PoolMean='Mean candidate pool score')[field],loc='left')
        ax.set_xlabel("Round")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7,integer=True))
        ax.grid(axis='y',alpha=.25)
        ax.spines[['top','right']].set_visible(False)
        for j,(tag,method) in enumerate(series):
            rows=[r for r in curves if (r['case'],r['method'],r['metric'])==(tag,method,field)]
            if not rows:
                continue
            x=[r['step'] for r in rows]
            c=palette(j%10)
            ax.fill_between(x,[r['p25'] for r in rows],[r['p75'] for r in rows],alpha=.10,color=c)
            ax.plot(x,[r['mean'] for r in rows],lw=1.9,label=f'{tag} / {method}',color=c,ls='--' if method=='E0' else '-')
        if not ax.lines:
            ax.text(.5,.5,'Available after 10 rounds',transform=ax.transAxes,ha='center')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.955),ncol=3,frameon=False)
    fig.suptitle('DRD2    /    Mean over paired seeds and interquartile range',x=.074,ha='left',fontsize=16)
    for ext in ['png','pdf']:
        fig.savefig(out/f'four_metrics.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    chosen={}
    explicit=os.environ.get('COMPARE_SERIES','').strip()
    if explicit:
        check(not os.getenv('COMPARE_RUNS') and not os.getenv('COMPARE_METHODS'),
              'Use COMPARE_SERIES alone or COMPARE_RUNS with COMPARE_METHODS.')
        for item in explicit.split(','):
            name,sep,arm=item.strip().partition(':')
            check(sep and arm in ('E0','E3') and arm not in chosen.get(name,[]),
                  'Use distinct case:method pairs, e.g. COMPARE_SERIES=a:E0,b:E3')
            tags(name)
            chosen.setdefault(name,[]).append(arm)
    else:
        arms=tags(os.getenv('COMPARE_METHODS','E0,E3'))
        check(set(arms)<=set(('E0','E3')),'COMPARE_METHODS must contain E0 and/or E3')
        chosen={name:arms for name in tags(os.environ.get('COMPARE_RUNS',config.RUN_NAME or ''))}
    names=list(chosen)
    base=config.resolve_path(config.OUTPUT_DIR)
    groups={name:collect(base,name,chosen[name]) for name in names}
    first,_,_,cold=groups[names[0]]
    for name,(cfg,_,_,init) in groups.items():
        for field in ('seeds','initial','rounds','pool','tiny','data_sha256','oracle_sha256'):
            check(cfg[field]==first[field],f'Incomparable {field} in {name}')
        check(cold==init, f'Incomparable seed initializations in {name}')
    out=base/'_comparisons'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    summary,per_seed,curves,deltas,paired,settings=[],[],[],[],[],{}
    for tag,(cfg,paths,methods,_) in groups.items():
        arms=chosen[tag]
        root=out/tag
        check(tag not in ('comparison.csv','per_seed.csv','curves.csv','paired_differences.csv','paired_seeds.csv',
                          'versus_reference.csv','versus_reference_seeds.csv','settings.json','four_metrics.png','four_metrics.pdf'),
              f'Reserved comparison output file: {tag}')
        save(root/'protocol.json',cfg)
        settings[tag]=dict(shared=cfg,arms=methods)
        for arm in arms:
            save(root/arm/'arm.json',methods[arm])
            traces=[]
            values=[]
            for seed in cfg['seeds']:
                path=paths[arm][seed]
                (root/arm/path.name).symlink_to(path,target_is_directory=True)
                traces.append(_trajectory(path,cfg['rounds']))
                v=read(path/'metrics.json')
                values.append(v)
                per_seed.append(dict(case=tag,method=arm,seed=seed,**v))
            summary.append(dict(case=tag,method=arm,n=len(values),**average(values)))
            for metric in METRICS:
                for step in sorted(traces[0][metric]):
                    scores=sorted(tr[metric][step] for tr in traces)
                    curves.append(dict(case=tag,method=arm,metric=metric,step=step,mean=fmean(scores),
                                       p25=_quantile(scores,.25),p75=_quantile(scores,.75)))
        if len(arms)==2:
            local=[]
            for seed in cfg['seeds']:
                a,b=[read(paths[k][seed]/'metrics.json') for k in ('E0','E3')]
                val={k:b[k]-a[k] if None not in (a[k],b[k]) else None for k in METRICS}
                local.append(val)
                paired.append(dict(case=tag,seed=seed,contrast="E3-E0",**val))
            deltas.append(dict(case=tag,contrast="E3-E0",n=len(local),**average(local)))
        report(root)
    for name,rows in [('comparison',summary),('per_seed',per_seed),('curves',curves),
                       ('paired_differences',deltas),('paired_seeds',paired)]:
        if rows:
            table(out/(name+'.csv'),rows)
    # These contrasts may include several changes. Keep them out of within-condition E3-E0.
    contrasts,paired_reference=[],[]
    benchmark=names[0],chosen[names[0]][0]
    scores={(r['case'],r['method'],r['seed']):r for r in per_seed}
    for tag in names:
        for arm in chosen[tag]:
            if (tag,arm)==benchmark:
                continue
            pairs=[]
            label=f'{tag}:{arm} minus {benchmark[0]}:{benchmark[1]}'
            for seed in first['seeds']:
                a=scores[benchmark[0],benchmark[1],seed]
                b=scores[tag,arm,seed]
                diff={k:b[k]-a[k] if None not in (a[k],b[k]) else None for k in METRICS}
                paired_reference.append(dict(contrast=label,seed=seed,**diff))
                pairs.append(diff)
            contrasts.append(dict(contrast=label,n=len(pairs),**average(pairs)))
    if contrasts:
        table(out/'versus_reference.csv',contrasts)
        table(out/'versus_reference_seeds.csv',paired_reference)
    save(out/'settings.json',settings)
    chart(out,curves)
    print('Comparison:',out)


if __name__=='__main__':
    main()
