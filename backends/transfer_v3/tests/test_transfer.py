"""Offline regression tests for GGOLLuM-Transfer v3. No GPU, downloaded weights, or external Planner needed."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import config
from engine.experiments import select, specification
from engine.report import check_planners, read
from tasks import load_task
from transfer_report import TASKS


class TransferTests(unittest.TestCase):
    def test_configuration(self):
        profiles = deepcopy(config.PLANNERS)
        for key in ('small', 'large'):
            profiles[key].update(base_url='http://localhost:8000/v1/', model=key, require_key=True)
        with patch.object(config, 'PLANNERS', profiles), patch.dict(os.environ, {}, clear=True):
            for task in TASKS:
                with patch.object(config, 'TASK', task):
                    self.assertEqual(select('E0,E1,E2,E3'), ['E0', 'E1', 'E2', 'E3'])
                    with self.assertRaises(ValueError):
                        select('E4')
                    self.assertNotIn('service', specification('E1', False))
                    cfg = config.settings('paper', task)
                    self.assertEqual(cfg['protocol_version'], 'transfer-3')
                    self.assertEqual(cfg['improvement']['warmup_rounds'], 5)
                    self.assertTrue(cfg['residual_critic'])
                    self.assertTrue(cfg['ucb_top'])
                    self.assertTrue(cfg['ipo_guard'])
            cat_cfg = config.settings('paper', 'catechol')
            self.assertEqual(cat_cfg['protocol_version'], 'transfer-2')
            self.assertEqual(cat_cfg['improvement']['warmup_rounds'], 15)

            with self.assertRaises(ValueError):
                specification('E2', False)
            os.environ.update(VLLM_SMALL_KEY='test-a', VLLM_LARGE_KEY='test-b')
            arms = {m: specification(m, False) for m in ('E2', 'E3', 'E4')}
            check_planners(arms)
            self.assertEqual(arms['E2']['service'], arms['E3']['service'])
            self.assertEqual(arms['E2']['service']['model'], 'small')
            self.assertEqual(arms['E4']['service']['model'], 'large')
            self.assertNotIn('test-a', str(arms))
            self.assertEqual(arms['E4']['service']['base_url'], 'http://localhost:8000/v1')
            os.environ['PLANNER_MODEL'] = 'override'
            self.assertEqual(specification('E3', False)['service']['model'], 'override')
            arms['E3']['service']['model'] = 'different'
            with self.assertRaises(ValueError):
                check_planners(arms)

    def test_semantic_interface(self):
        for task in TASKS:
            with self.subTest(task=task):
                obj = load_task(task, cfg=config.settings('smoke', task))
                d = obj.oracle.domain
                self.assertEqual(len(set(d.codes)), len(d.X))
                sample_fmt = d.fmt(0)
                self.assertNotIn('_INVALID', sample_fmt)
                self.assertNotIn('nthread', sample_fmt)
                if task == 'suzuki':
                    self.assertIn('Pd(OAc)2', sample_fmt)
                    self.assertIn('Ligand(pos3)', d.legend)
                elif task == 'svm':
                    kernels = {d.describe(i)['parameters']['kernel'] for i in range(len(d.X))}
                    self.assertEqual(kernels, {'rbf', 'linear', 'polynomial'})
                    self.assertIn('cost', d.log_cols)
                    self.assertIn('gamma', d.log_cols)
                elif task == 'xgboost':
                    boosters = {d.describe(i)['parameters']['booster'] for i in range(len(d.X))}
                    self.assertEqual(boosters, {'gbtree', 'gblinear'})
                    self.assertNotIn('nthread', d.describe(0)['parameters'])
                    self.assertIn('eta', d.log_cols)
                elif task == 'hplc':
                    self.assertIn('mL/min', sample_fmt)

    def test_methods(self):
        with TemporaryDirectory() as folder:
            for task in TASKS:
                with self.subTest(task=task), patch.object(config, 'TASK', task):
                    cfg = config.settings('paper', task)
                    imp = dict(cfg['improvement'], warmup_rounds=5, free_context=True)
                    obj = load_task(task, cfg=cfg)
                    obs = obj.oracle.cold(0, cfg['initial'])
                    best = max(obs, key=lambda o: (o.y, -o.id))
                    path = Path(folder) / task

                    def make(m):
                        return obj.make_policy(m, imp, specification(m, True), 0, path / m)

                    base = make('E0').plan(obs, 6, 16)[0]
                    for m in ('E1', 'E2', 'E3'):
                        self.assertEqual(make(m).plan(obs, 5, 16)[0], base)
                    branches, probe, log = make('E1').plan(obs, 6, 16)
                    self.assertIsNone(probe)
                    self.assertEqual(log['evidence'], [best.id])
                    self.assertEqual([n for _, _, n in branches], [8, 8])
                    self.assertEqual(branches[0][1], base[0][1])
                    self.assertIn('Observed best', branches[1][1])
                    self.assertFalse((path / 'E1' / 'planner').exists())

                    for m in ('E2', 'E3'):
                        policy = make(m)
                        unseen = [i for i in range(len(obj.oracle._scores)) if i not in {o.x for o in obs}][:5]
                        frontier = {i: float(i) for i in unseen}
                        branches, probe, log = policy.plan(obs, 6, 16, frontier=frontier)
                        self.assertIsNone(probe)
                        self.assertIn('Unverified', branches[1][1])
                        for _, text, _ in branches:
                            self.assertEqual('Observed best' in text, m == 'E3')
                        # Test anchored guided support contains no excluded points and enough candidates.
                        excl = [o.x for o in obs]
                        sup, loc = policy.guided_support(obs, excl, 6)
                        self.assertGreaterEqual(len(sup), 6)
                        self.assertTrue(set(sup).isdisjoint(excl))
                        self.assertIn('mode', loc)
                        # Test probe round and feedback
                        branches, probe, info = policy.plan(obs, 10, 16, frontier=frontier)
                        self.assertEqual(probe, log['new']['x'])
                        self.assertEqual(sum(b[2] for b in branches), 15)
                        outcome = obj.oracle.observe(probe, 10, len(obs))
                        self.assertNotEqual(policy.feedback(outcome, obs + [outcome])[0]['status'], 'pending')
                        self.assertFalse(policy.feedback(outcome, obs + [outcome]))
                    # Verify E3 structured episodic memory & multi-scale roles in Planner request
                    e3_req = read(path / 'E3' / 'planner' / '0006.json')['request']
                    self.assertEqual(len(e3_req['options']), 10)
                    self.assertTrue(all('role' in v for v in e3_req['options'].values()))
                    self.assertIn('anchor', {o['role'] for o in e3_req['observations']})


if __name__ == '__main__':
    unittest.main()
