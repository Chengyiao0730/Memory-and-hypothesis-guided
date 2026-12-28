import itertools
import os
import unittest
from unittest.mock import patch

import config
from engine.experiments import specification
from tasks.drd2.selection import choose, SOFT2
from tasks.drd2.policy import base_prompt


class ThreeFlags(unittest.TestCase):
    def test_one_lora_in_all_tasks(self):
        expected = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        for task in ("drd2", "catechol", "peptide"):
            c = config.settings("paper", task)
            self.assertEqual(c["lora"]["targets"], expected)
            self.assertEqual("switches" in specification("E3", True, task), task == "drd2")
        self.assertEqual(base_prompt(), SOFT2)
        self.assertTrue(base_prompt("evidence").endswith(SOFT2))

    def test_flags_single_and_combined(self):
        names = ["IPO_GUARD", "UCB_TOP", "STRUCT_PRIORITY"]
        for bits in itertools.product((0, 1), repeat=3):
            with patch.dict(os.environ, {k: str(v) for k, v in zip(names, bits)}):
                for method in ("E0", "E3"):
                    self.assertEqual(config.drd2_flags(method), dict(zip(names, map(bool, bits))))
        with patch.dict(os.environ, dict(IPO_GUARD="0,1", UCB_TOP="1,0", STRUCT_PRIORITY="1")):
            self.assertEqual(list(config.drd2_flags("E0").values()), [False, True, True])
            self.assertEqual(list(config.drd2_flags("E3").values()), [True, False, True])
        with patch.dict(os.environ, dict(UCB_TOP="typo")):
            self.assertRaises(ValueError, config.drd2_flags, "E0")

    def test_selection(self):
        points = ["a", "b", "c", "d"]
        scores = [0, 1, 3, 2]
        with patch("tasks.drd2.selection.compliant", side_effect=lambda s: s in ("b", "d")):
            for priority, top, want in [(0, 0, 0), (1, 0, 1), (0, 1, 2), (1, 1, 3)]:
                flags = {"STRUCT_PRIORITY": priority, "UCB_TOP": top}

                def run(step, forced=False, old=0):
                    return choose(points, scores, flags, step, old, forced, 15)

                self.assertEqual(run(15)[0], want)
                self.assertEqual(run(16), (2 if top else 0, None))
                self.assertEqual(run(5, True), (3, None))
                if not top:
                    self.assertEqual(run(16, old=2), (2, None))
        with patch("tasks.drd2.selection.compliant", return_value=False):
            self.assertEqual(choose(points, scores, flags, 2, 0, False, 15), (2, []))
