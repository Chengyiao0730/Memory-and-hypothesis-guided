"""Fast regression tests of the public interface. No GPU, network or model files."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def run(**kwargs):
    env = {k:os.environ[k] for k in ("HOME","PATH","SYSTEMROOT","PYTHONPATH") if k in os.environ}
    env.update(ACTION="plan", PRESET="paper")
    return subprocess.run([sys.executable, "-B", "-c", "import run; run.main()"],
                          env=dict(env, **kwargs), cwd=ROOT, capture_output=True, text=True)


def plan(**kwargs):
    result = run(**kwargs)
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


class InterfaceTests(unittest.TestCase):
    def test_schedule(self):
        for task in ("catechol","peptide","drd2","hplc","suzuki","svm","xgboost"):
            p=plan(TASK=task,EXPERIMENT="E0,E3")
            self.assertEqual(p["seeds"],list(range(20)))
            self.assertEqual(p["pool"],16)
            self.assertEqual(p["warmup_setting"],15)
            self.assertFalse(p["free_context"])
            self.assertEqual(p["rounds"],50 if task in ("hplc","suzuki") else 100)
            self.assertEqual(p["initial"],5 if task in ("svm","xgboost") else 10)
            self.assertEqual(p["planner_methods"],["E3"])
            self.assertEqual(p["backend"],"simple" if task in ("peptide","drd2") else "core")

    def test_baselines_and_overrides(self):
        for task in ("peptide","drd2"):
            self.assertEqual(plan(TASK=task,EXPERIMENT="EBase")["backend"],"ebase")
        p=plan(TASK="catechol",EXPERIMENT="E1,E2,E3,E4",SEEDS="0-2,18",WARMUP_ROUNDS="0")
        self.assertEqual(p["planner_methods"],["E2","E3","E4"])
        self.assertEqual(p["warmup_setting"],0)
        self.assertEqual(p["seeds"],[0,1,2,18])
        self.assertEqual(plan(TASK="catechol",EXPERIMENT="E13",SOURCE_RUN="runs/x")["planner_methods"],[])
        self.assertEqual(plan(TASK="svm",EXPERIMENT="E3",BACKEND="transfer_v3")["warmup_setting"],5)
        for task in ("hplc","suzuki","xgboost","svm"):
            self.assertEqual(plan(TASK=task,EXPERIMENT="E3")["transfer_setting"],"design")
        self.assertEqual(plan(TASK="catechol",EXPERIMENT="E5",BACKEND="simple")["backend"],"simple")

    def test_invalid_requests(self):
        for req in (dict(TASK="peptide",BACKEND="core"),dict(TASK="svm",EXPERIMENT="E4"),
                    dict(TASK="hplc",EXPERIMENT="EBase"),dict(TASK="svm", SVM_MODE="typo"),dict(TASK="catechol",EXPERIMENT="E13"),
                    dict(TASK="peptide",EXPERIMENT="EBase,E0"),dict(SEEDS="19-0"),dict(SEEDS="1-3,3"),
                    dict(EXPERIMENT="E0,E0"),dict(RUN_NAME="../bad")):
            self.assertNotEqual(run(**req).returncode,0,req)


if __name__=="__main__":
    unittest.main()
