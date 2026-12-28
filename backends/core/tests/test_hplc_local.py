"""Regression checks for HPLC E3's input-only local guided decoder."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import os
import random

import torch

import config
import run
from engine.language import Language
from engine.report import read
from tasks import load_task
from tasks.table import Oracle


class LocalTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_opt_in(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(run.hplc_mode("hplc"), "legacy")
            os.environ["HPLC_MODE"]="local"
            for task in ("xgboost","svm","catechol","suzuki"):
                self.assertEqual(run.hplc_mode(task),"legacy")
            self.assertEqual(run.hplc_mode("hplc"),"local")
            os.environ["HPLC_MODE"]="typo"
            with self.assertRaises(ValueError):
                run.hplc_mode("hplc")

    def test_support_without_labels(self):
        oracle=Oracle("hplc")
        obs=oracle.cold(13,10)
        known={o.x for o in obs}
        reserved, *free=oracle.domain.near(max(obs,key=lambda o:o.y).x,known)
        exclude=known | {reserved} | set(free)
        best=max(obs,key=lambda o:o.y)
        d=oracle.domain
        expected=sorted(set(range(len(d.codes)))-exclude,
                        key=lambda i:(sum((d.z[i]-d.z[best.x])**2),d.codes[i]))
        with patch.object(oracle,'score',side_effect=AssertionError("labels unavailable")):
            for count in [1,4,7,8,10,12]:
                blocked,detail=run.local_support(d,obs,exclude,count)
                self.assertEqual(detail['allowed'],expected[:max(count,10)])
                self.assertEqual(detail['anchor_id'],best.id)
                self.assertTrue(set(blocked).issuperset(exclude))
                self.assertEqual(set(range(len(d.codes)))-set(blocked), set(detail['allowed']))
            with self.assertRaises(ValueError):
                run.local_support(d,obs,set(range(len(d.codes))),1)

    def test_end_to_end(self):
        cfg=config.settings("smoke","hplc")
        cfg.update(seeds=[35],pool=16,rounds=5,initial=10,critic_steps=1,ipo_epochs=1)
        cfg["improvement"].update(warmup_rounds=2,planner_every=3,probe_every=3,free_context=False)
        obj=load_task('hplc',cfg=cfg)
        with patch.dict(os.environ,HPLC_MODE='local'), TemporaryDirectory() as folder:
            run.protocol(obj,cfg)
            root=Path(folder)
            self.assertEqual(cfg['protocol_version'],'transfer-2-hplc-local-v1')
            run.lock_protocol(root,cfg)
            with self.assertRaises(SystemExit):
                run.lock_protocol(root,dict(cfg,hplc_mode='legacy'))
            run.set_seed(cfg['model_seed'])
            lm=Language(cfg,obj)
            def trial(label, mode, limit, method='E3'):
                path=root/label
                calls=[]
                def count_one(xs):
                    self.assertEqual(len(xs),1)
                    calls.extend(xs)
                    return oracle_score(xs)
                oracle_score=obj.oracle.score
                with patch.object(obj.oracle,'score',count_one), patch('engine.report.evaluate',return_value=None):
                    run.optimize(path,35,method,obj,lm,dict(cfg,hplc_mode=mode,rounds=limit))
                rows=[read(path/'rounds'/f'{i:04d}.json') for i in range(1,limit+1)]
                seen={r['x'] for r in read(path/'initial.json')}
                for r in rows:
                    r.pop("seconds")
                    c=r['candidates']
                    self.assertEqual(len(c),16)
                    self.assertEqual(len({v['x'] for v in c}),16)
                    self.assertTrue(seen.isdisjoint(v['x'] for v in c))
                    n=16-int(r['probe'])
                    self.assertEqual(len(r['answer_ids']),n)
                    self.assertEqual(r['draws'],n)
                    slot=random.Random(700000000+35*100000+r['step']).randrange(n)
                    expected=n if r['probe'] else r['spans'][c[slot]['origin']][0]
                    self.assertEqual(r['selected_index'],expected)
                    self.assertEqual(c[expected]['x'],r['observation']['x'])
                    seen.add(c[expected]['x'])
                    local=method=='E3' and mode=='local' and 'guided' in r['spans']
                    self.assertEqual(local,'hplc_local' in r)
                    if local:
                        allowed=set(r['hplc_local']['allowed'])
                        self.assertTrue(all((v['x'] in allowed)==(v['origin']=='guided') for v in c))
                    self.assertTrue(all(c[i]['origin']==c[j]['origin']!='test' for i,j,_ in r['pairs']))
                self.assertEqual(calls[:10],[r['x'] for r in read(path/'initial.json')])
                self.assertEqual(calls[10:],[r['observation']['x'] for r in rows if r['step']>limit-len(calls)+10])
                return rows
            old=trial('old','legacy',5)
            new=trial('new','local',5)
            self.assertEqual(new[:2],old[:2])
            self.assertEqual(new[2]['prompts'],old[2]['prompts'])
            self.assertEqual(new[2]['batches']['free'],old[2]['batches']['free'])
            self.assertEqual(new[2]['hplc_local']['k'],10)
            self.assertEqual(trial('resumed','local',3),new[:3])
            self.assertEqual(trial('resumed','local',5),new)
            for method in ('E0','E1','E2'):
                self.assertEqual(trial('a'+method,'legacy',3,method),trial('b'+method,'local',3,method))


if __name__=='__main__':
    main()

