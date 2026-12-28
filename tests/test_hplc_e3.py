"""Offline HPLC E3 prompt-contract tests with current bundled candidate inputs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import config
from engine.planner import HPLC_E3_SYSTEM
from engine.report import read
from tasks.finite_policy import Policy, _hplc_setting
from tasks.table import Observation, Oracle


class HPLCExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = Oracle("hplc")
        cls.domain = cls.oracle.domain
        cls.obs = cls.oracle.cold(3, 10)
        cls.cfg = dict(
            config.settings("paper", "hplc")["improvement"], warmup_rounds=15, free_context=False
        )

    def test_all_codes_and_leading_zeros(self):
        for i, code in enumerate(self.domain.codes):
            self.assertEqual(len(code), 12)
            levels = " ".join(f"{int(n):02d}" for n in np.rint(99 * self.domain.z[i]))
            self.assertIn(f"levels [{levels}] code {code}", _hplc_setting(self.domain, i))

    def test_only_e3_guided_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            methods = {
                name: Policy(self.domain, name, self.cfg, dict(service=dict(mock=True)), Path(tmp) / name)
                for name in ("E0", "E1", "E2", "E3")
            }
            base = methods["E0"].plan(self.obs, 15, 16)[0]
            for name, policy in methods.items():
                self.assertEqual(base, policy.plan(self.obs, 15, 16)[0])
                branches, probe, log = policy.plan(self.obs, 16, 16)
                self.assertIsNone(probe)
                self.assertEqual(sum(n for _, _, n in branches), 16)
                self.assertEqual(branches[0][1], base[0][1])
                self.assertEqual(any("mean peak area" in text for _, text, _ in branches), name == "E3")
            e2, e3 = (read(Path(tmp) / m / "planner/0016.json") for m in ("E2", "E3"))
            self.assertEqual(e2["request"], e3["request"])
            self.assertNotEqual(e2["signature"], e3["signature"])
            self.assertEqual(e3["prompt_variant"], "hplc-e3-v1")
            self.assertIn("peak area", HPLC_E3_SYSTEM)
            menu = e3["request"]["options"]
            self.assertEqual(len(menu), 10)
            for item in menu.values():
                self.assertEqual(set(item["value"]), {"code", "parameters"})
            policy = methods["E3"]
            h = policy.hypotheses[0]
            h["direction"] = "down"
            best = max(self.obs, key=lambda o: o.y)
            blocked = {o.x for o in self.obs} | {h["x"]}
            alternative = next(i for i in range(len(self.domain.X)) if i not in blocked)
            # Force a lead change between planning cycles to check the two references.
            changed = self.obs + [Observation(10, alternative, best.y + 1, "test", 16)]
            branches, probe, _ = policy.plan(changed, 20, 16)
            prompt = branches[1][1]
            self.assertEqual(probe, h["x"])
            self.assertEqual(sum(n for _, _, n in branches), 15)
            self.assertIn("Observed best E10 ", prompt)
            self.assertIn(f"Original reference E{best.id}:", prompt)
            self.assertIn("Avoid the proposed combination", prompt)
            self.assertTrue(prompt.endswith("Suggest a candidate.\n"))


if __name__ == "__main__":
    unittest.main()
