"""Check the actual policy boundary with a mock Planner, without creating an LM."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import unittest

from launcher import modules, prepare


class WarmupTests(unittest.TestCase):
    def test_peptide(self):
        with patch.dict(os.environ,dict(TASK="peptide",EXPERIMENT="E3",PRESET="paper",
                                        WARMUP_ROUNDS="15",FREE_CONTEXT="0",BACKEND="auto")):
            backend=prepare()
            with TemporaryDirectory() as d, modules(backend):
                import config
                from engine.experiments import specification
                from tasks import load_task
                cfg=config.settings()
                task=load_task("peptide",tiny=True,cfg=cfg)
                obs=task.oracle.cold(0,cfg["initial"])
                policy=task.make_policy("E3",cfg["improvement"],specification("E3",True),0,Path(d))
                for step in (1,15):
                    branches,probe,info=policy.plan(obs,step,16)
                    self.assertEqual([(name,n) for name,_,n in branches],[("free",16)])
                    self.assertIsNone(probe)
                    self.assertTrue(info["warmup"])
                self.assertFalse((Path(d)/"planner").exists())
                branches,probe,info=policy.plan(obs,16,16)
                self.assertEqual([(name,n) for name,_,n in branches],[("free",8),("guided",8)])
                self.assertIn("new",info)
                self.assertIsNone(probe)
                branches,probe,info=policy.plan(obs,20,16)
                self.assertIsNotNone(probe)
                self.assertEqual(sum(n for _,_,n in branches)+1,16)
