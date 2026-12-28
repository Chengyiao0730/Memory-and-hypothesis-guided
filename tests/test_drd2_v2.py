import unittest
from unittest.mock import patch

import config
from engine.experiments import specification
from tasks import load_task
from tasks.drd2.syntax import Prefix
from tasks.drd2.policy import base_prompt
from tasks.drd2.diagnostics import round_counts, rates


class TestDRD2Domain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config.settings("drd2_30", "drd2")
        cls.task = load_task("drd2", cfg=cls.cfg)
        cls.o = cls.task.oracle
        cls.rules = cls.cfg["drd2_domain"]

    def state(self, *tokens):
        p = Prefix()
        left = self.rules["max_chars"]
        for token in tokens:
            left -= len(token)
            p = p.advance(token, self.rules, left)
            if p is None:
                break
        return p

    def test_balancing_and_real_token_boundaries(self):
        for s in [
            "c1ccccc1",
            "C1CCCCC1",
            "Clc1ccccc1",
            "Brc1ccccc1",
            "C1CCC(CC1)C(=O)O",
            "N[C@@H](C)c1ccccc1",
            "c1cc[nH]c1C",
            "C12CCCCC1CCCC2",
            "C1CCCCC1C1CCCCC1",
        ]:
            self.assertTrue(self.o.legal(s), s)
            for i in range(1, len(s)):
                self.assertTrue(self.state(s[:i], s[i:]).complete(self.rules), (s, i))
            self.assertTrue(self.state(*s).complete(self.rules))
        for s in [
            "C1CCCCC",
            "C1CCCCC1(",
            "C1CCCCC1[",
            "C1CCCCC1=",
            "C1CCCCC1(C",
            "CCC)CCC",
            "C1CCCCC1]",
            "C1CCCCC1()",
            "C1CCCCC1[[N]]",
            "C11CCCCC",
            "CCCCCC",
        ]:
            p = self.state(s)
            self.assertFalse(p and p.complete(self.rules), s)
        self.assertIsNone(Prefix().advance("C1CCC", self.rules, 0))
        self.assertIsNone(Prefix().advance("C1CCCCC1)", self.rules, 30))

    def test_graph_only_and_no_label_calls(self):
        with patch.object(self.o, "_eval_one", side_effect=AssertionError("no scoring in checks")):
            self.assertTrue(self.o.legal("c1ccccc1"))
            self.assertFalse(self.o.legal("C1CCCC1"))  # 5 heavy
            self.assertFalse(self.o.legal("CCCCCOC"))
            self.assertTrue(self.o.legal("CCCCCc1ccccc1"))
            self.assertFalse(self.o.legal("CCCCCCc1ccccc1"))
            self.assertFalse(self.o.legal("CCC(CC)CCCc1ccccc1"))
            self.assertTrue(self.o.legal("C1CCCCC1" + "O" * 39))  # 45
            self.assertFalse(self.o.legal("C1CCCCC1" + "O" * 40))
            self.assertTrue(self.o.legal("C1CCCCC1C1CCCCC1"))
            self.assertTrue(self.o.legal("c1ccccc1OCCCCC"))
            self.assertFalse(self.o.legal("C1CCCCC1.C"))
            self.assertEqual(self.o.canonicalize_reference("CCCCCC"), "CCCCCC")

    def test_cold_policy_and_hypotheses(self):
        self.assertEqual(self.cfg["seeds"], [0, 13, 18])
        self.assertEqual(self.cfg["rounds"], 30)
        paper = config.settings("paper", "drd2")
        for key in (
            "critic_steps",
            "actor_lr",
            "lora",
            "pool",
            "ipo_epochs",
            "ipo_beta",
            "critic_lr",
            "pair_batch",
        ):
            self.assertEqual(self.cfg[key], paper[key])
        for task in ("peptide", "catechol"):
            self.assertNotIn("drd2_domain", config.settings("paper", task))
        imp = self.cfg["improvement"]
        e0 = self.task.make_policy("E0", imp, specification("E0", True), 0, None)
        e3 = self.task.make_policy("E3", imp, specification("E3", True), 0, None)
        for seed in (0, 13, 18):
            obs = self.o.cold(seed, 10)
            self.assertEqual(e0.plan(obs, 1, 16)[0], e3.plan(obs, 1, 16)[0])
            self.assertEqual(e0.plan(obs, 1, 16)[0][0][1], base_prompt())
            menu = e3.proposals(max(obs, key=lambda x: x.y), obs, obs)
            self.assertTrue(menu)
            self.assertTrue(all(self.o.legal(s) for _, s, _ in menu))

    def test_diagnostic_denominators(self):
        a = dict(sampled=8, raw=["a", "b", "a"], actor_scale=1.0, accepted=2)
        b = dict(sampled=16, raw=["c"], actor_scale=0.5, accepted=1)
        row = dict(batches=dict(free=[a, b], guided=[a]), probe=True, observation={"y": 0.02885837})
        c = round_counts(row)
        self.assertEqual(c["actors"], 5)
        self.assertEqual(c["probes"], 1)
        self.assertEqual(c["full_valid"], 6)
        self.assertEqual(c["full_accepted"], 4)
        self.assertEqual(rates(c)["scaled_actor"], 0.2)
        self.assertEqual(rates(c)["plateau_rate"], 1)


if __name__ == "__main__":
    unittest.main()
