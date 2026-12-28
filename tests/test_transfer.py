"""Offline regression tests. No GPU, downloaded weights, or external Planner needed."""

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
        for key in ("small", "large"):
            profiles[key].update(base_url="http://localhost:8000/v1/", model=key, require_key=True)
        with patch.object(config, "PLANNERS", profiles), patch.dict(os.environ, {}, clear=True):
            for task in TASKS:
                with patch.object(config, "TASK", task):
                    self.assertEqual(select("E0,E1,E2,E3"), ["E0", "E1", "E2", "E3"])
                    with self.assertRaises(ValueError):
                        select("E4")
                    self.assertNotIn("service", specification("E1", False))
            with self.assertRaises(ValueError):
                specification("E2", False)
            os.environ.update(VLLM_SMALL_KEY="test-a", VLLM_LARGE_KEY="test-b")
            arms = {m: specification(m, False) for m in ("E2", "E3", "E4")}
            check_planners(arms)
            self.assertEqual(arms["E2"]["service"], arms["E3"]["service"])
            self.assertEqual(arms["E2"]["service"]["model"], "small")
            self.assertEqual(arms["E4"]["service"]["model"], "large")
            self.assertNotIn("test-a", str(arms))
            self.assertEqual(arms["E4"]["service"]["base_url"], "http://localhost:8000/v1")
            os.environ["PLANNER_MODEL"] = "override"
            self.assertEqual(specification("E3", False)["service"]["model"], "override")
            arms["E3"]["service"]["model"] = "different"
            with self.assertRaises(ValueError):
                check_planners(arms)

    def test_methods(self):
        with TemporaryDirectory() as folder:
            for task in TASKS:
                with self.subTest(task=task), patch.object(config, "TASK", task):
                    cfg = config.settings("paper", task)
                    imp = dict(cfg["improvement"], warmup_rounds=15, free_context=True)
                    obj = load_task(task, cfg=cfg)
                    obs = obj.oracle.cold(0, cfg["initial"])
                    best = max(obs, key=lambda o: o.y)
                    path = Path(folder) / task

                    def make(m):
                        return obj.make_policy(m, imp, specification(m, True), 0, path / m)

                    base = make("E0").plan(obs, 16, 16)[0]
                    for m in ("E1", "E2", "E3"):
                        self.assertEqual(make(m).plan(obs, 15, 16)[0], base)
                    branches, probe, log = make("E1").plan(obs, 16, 16)
                    self.assertIsNone(probe)
                    self.assertEqual(log["evidence"], [best.id])
                    self.assertEqual([n for _, _, n in branches], [8, 8])
                    self.assertEqual(branches[0][1], base[0][1])
                    self.assertIn("Observed best", branches[1][1])
                    self.assertFalse((path / "E1" / "planner").exists())
                    for m in ("E2", "E3"):
                        policy = make(m)
                        branches, probe, log = policy.plan(obs, 16, 16)
                        self.assertIsNone(probe)
                        self.assertIn("Unverified", branches[1][1])
                        for _, text, _ in branches:
                            self.assertEqual("Observed best" in text, m == "E3")
                        branches, probe, info = policy.plan(obs, 20, 16)
                        self.assertEqual(probe, log["new"]["x"])
                        self.assertEqual(sum(b[2] for b in branches), 15)
                        outcome = obj.oracle.observe(probe, 20, len(obs))
                        self.assertNotEqual(policy.feedback(outcome)[0]["status"], "pending")
                        self.assertFalse(policy.feedback(outcome))
                    logs = [read(path / m / "planner" / "0016.json") for m in ("E2", "E3")]
                    self.assertEqual(logs[0]["request"], logs[1]["request"])


if __name__ == "__main__":
    unittest.main()
