"""Recompute the five announced means and audit budgets against original E3 shards, offline."""
from pathlib import Path
from statistics import fmean, stdev
import sys, csv, json, math
from tasks.table import Oracle

GOALS = {
    'svm': (0.9999, 0.97, 0.995, .002, .45),
    'hplc': (2300., 1000., 2000., .20, .25),
    'suzuki': (.97, .70, .93, .10, .35),
    'xgboost': (.96, .75, .92, .08, .35)
}
METRICS = ('BSF','Mean','Top10','RegretAUC','Top5Rate')


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def csv_out(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def passes(k,x,goal):
    return x<=goal if k=='RegretAUC' else x>=goal


def audit_seed(folder,seed,cfg,oracle):
    goal=GOALS[cfg['task']]
    stats=read(folder/'metrics.json')
    n=cfg['rounds']
    initial=read(folder/'initial.json')
    cold=oracle.cold(seed,cfg['initial'])
    check([(it['x'],it['y']) for it in initial]==[(o.x,o.y) for o in cold],f'{folder}: initial')
    best=max(o.y for o in cold)
    seen=set(o.x for o in cold)
    spec=oracle.offline()
    values=[]; regrets=[];pool=[]; chosen=[];plans=0;count=0;probes=0;dual=0;fallback=0
    jfiles=sorted((folder/'rounds').glob('*.json'))
    check(len(jfiles)==n,f'{folder}: missing round logs, use the original shards')
    for t,f in enumerate(jfiles,1):
        r=read(f)
        ps=r['candidates'];x=[p['x'] for p in ps]
        check(r['step']==t and len(x)==len(set(x))==16 and seen.isdisjoint(x),f)
        idx=r['selected_index']
        check([j for j,p in enumerate(ps) if p['selected']]==[idx],f)
        obs=r['observation']
        check(x[idx]==obs['x'] and obs['step']==t and obs['id']==len(seen),f)
        check(all(ps[i]['origin']==ps[j]['origin']!='test' for i,j,_ in r['pairs']),f)
        check(sum(p['origin']=='test' for p in ps)==int(r['probe']) and
              (ps[idx]['origin']=='test')==r['probe'],f)
        design=r['hplc_design' if cfg['task']=='hplc' else 'feature_design']
        check(design['n_observed']==len(seen),f)
        if not r['probe']:
            check(idx==max(range(16),key=lambda j:design['joint'][j]),f)
        if t>15:
            check(set(r['spans'])=={'free','guided'},f)
            dual+=1
            plan=read(folder/'plans'/f'{t:04d}.json')
            fallback+=int(plan.get('guided_prompt_variant')=='resolved_memory')
            sup=r['hplc_local' if cfg['task']=='hplc' else 'feature_support']['allowed']
            check(not seen.intersection(sup) and all(p['x'] in sup for p in ps if p['origin']=='guided'),f)
        else:
            check(set(r['spans'])=={'free'} and not r['probe'],f)
        if t>15 and (t-16)%5==0:
            entry=read(folder/'planner'/f'{t:04d}.json')
            check(entry['model']!='offline-mock' and entry['events'],f)
            req=entry['request'];ans=entry['answer']
            check(set(ans['evidence']).issubset(req['evidence']) and ans['option'] in req['options'],f)
            check(all(0<=i<len(seen) for i in req['evidence']),f)
            checked=initial+chosen
            check(all(float(it['y'])==checked[it['id']]['y'] for it in req['observations']),f)
            check(all('y' not in opt['value'] for opt in req['options'].values()),f)
            plans+=1
            count+=len(entry['events'])
        seen.add(obs['x']);chosen.append(obs)
        scores=[y for y,_ in oracle.score(x)]   # Offline only, after the run completed.
        check(scores[idx]==obs['y'],f)
        values.append(obs['y']);pool.append(fmean(scores));probes+=int(r['probe'])
        best=max(best,obs['y']);regrets.append((spec['opt']-best)/spec['span'])
    calc=dict(BSF=best,Mean=fmean(values),Top10=fmean(sorted(values)[-10:]),RegretAUC=fmean(regrets),
              Top5Rate=fmean(y>=spec['q95'] for y in values),PoolMean=fmean(pool),
              OnlineCalls=n,Plans=plans,Probes=probes,APIRequests=count)
    for k,x in calc.items():
        check(math.isclose(stats[k],x,rel_tol=1e-10,abs_tol=1e-10),f'{folder}: {k}')
    return dict(task=cfg['task'],seed=seed,start=seed%5 if cfg['task'] in ('xgboost','svm') else seed,
                **calc,dual=dual,memory_after_feedback=fallback,seconds=stats['Seconds'],
                all_five=int(all(passes(k,calc[k],g) for k,g in zip(METRICS,goal))))


def summarize(task,rows):
    out=[]
    for k,g in zip(METRICS,GOALS[task]):
        a=[row[k] for row in rows]
        out.append(dict(task=task,metric=k,n=len(a),mean=fmean(a),sd=stdev(a) if len(a)>1 else None,
                        direction='<=' if k=='RegretAUC' else '>=',target=g,
                        pass_mean=int(passes(k,fmean(a),g)),pass_seeds=sum(passes(k,v,g) for v in a)))
    return out


def collect(paths,partial=False):
    base=None;rows=[];arm=None
    for path in paths:
        cfg=read(path/'protocol.json')
        tag=cfg['task']
        seeds=cfg.pop('seeds');cfg.pop('device',None)
        check(cfg['preset']=='paper' and not cfg['tiny'] and cfg['rounds']==(100 if tag in ('svm','xgboost') else 50),path)
        check(cfg['pool']==16 and cfg['initial']==(5 if tag in ('svm','xgboost') else 10),path)
        svc=read(path/'E3'/'arm.json')
        check(not svc['service'].get('mock',False),path)
        if base is None:
            base=cfg;arm=svc
            o=Oracle(tag)
            check(o.data_sha256==cfg['data_sha256'],path)
        check(base==cfg and arm==svc,f'{path}: inconsistent protocol')
        for s in seeds:
            p=path/'E3'/f'seed_{s:03d}'
            if partial and not (p/'metrics.json').is_file():continue
            rows.append(audit_seed(p,s,cfg,o))
    rows.sort(key=lambda x:x['seed'])
    if not partial:
        check([r['seed'] for r in rows]==list(range(20)),'Need exactly one run per seed 0-19')
    return rows


if __name__=='__main__':
    if len(sys.argv)<3:
        raise SystemExit('python assess_four.py report_dir runs/<task>_B1_E3_design_v4_g[0-7]')
    result=Path(sys.argv[1])
    rows=collect([Path(p) for p in sys.argv[2:]])
    task=rows[0]['task']
    summary=summarize(task,rows)
    result.mkdir(parents=True,exist_ok=False)
    csv_out(result/'per_seed.csv',rows)
    csv_out(result/'goals.csv',summary)
    for r in summary:
        print(f"{task} {r['metric']:10} {r['mean']:.6f} {r['direction']} {r['target']} "
              f"{'PASS' if r['pass_mean'] else 'MISS'}   seeds {r['pass_seeds']}/20")
