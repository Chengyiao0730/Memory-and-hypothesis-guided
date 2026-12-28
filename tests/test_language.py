"""Unit tests for the shared Qwen sampling interface using synthetic task grammars."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from engine.language import Language


def sampler(name, grammar):
    lm = Language.__new__(Language)
    lm.cfg = dict(temperature=1.0, tiny=True, max_draw_attempts=4)
    lm.aligned = {}
    lm.task = SimpleNamespace(name=name, oracle=SimpleNamespace(legal=lambda x: x >= 0))
    lm.grammar = grammar
    lm.same = lambda a, b: a == b
    lm.use = Mock()
    return lm


class LanguageDispatchTests(unittest.TestCase):
    def test_finite_trie(self):
        for name in ("hplc", "suzuki", "svm", "xgboost"):
            with self.subTest(task=name):
                draw = Mock(return_value=([2, 9], [[12], [19]]))
                lm = sampler(name, SimpleNamespace(draw_excluding=draw))
                self.assertEqual(lm.generate("p", 2, [0]), ([2, 9], [[12], [19]], 2))
                lm.use.assert_called_once_with("actor")
                draw.assert_called_once_with(lm, "p", 2, [0], 1.0)
                self.assertEqual(lm.last_batches, [{"t": 1.0, "raw": [2, 9]}])

    def test_catechol_and_peptide_grammar_arguments(self):
        for name in ("catechol", "peptide"):
            with self.subTest(task=name):
                draw = Mock(side_effect=[[(0, [10]), (1, [11])], [(1, [21]), (2, [22])]])
                lm = sampler(name, SimpleNamespace(draw=draw))
                self.assertEqual(lm.generate("p", 2, [0]), ([1, 2], [[11], [22]], 4))
                self.assertEqual(len(lm.last_batches), 2)
                if name == "catechol":
                    self.assertEqual(draw.call_args_list[0].args[-2:], (1.0, 1.0))
                    self.assertEqual(lm.last_batches[0], dict(ts=1.0, tc=1.0, raw=[0, 1]))
                else:
                    self.assertEqual(draw.call_args_list[0].args[-2:], (1.0, 0))
                    self.assertEqual(draw.call_args_list[1].args[-2:], (1.0, 1))

    def test_retry_accounting_and_scale_cleanup(self):
        adapter = SimpleNamespace(scale=8.0)
        scales = []

        def draw(lm, prompt, count, temperature, attempt):
            scales.append(adapter.scale)
            if attempt == 0:
                return [(0, [10]), (1, [11])]
            return [(-1, [20]), (1, [21]), (2, [22])]

        lm = sampler("drd2", SimpleNamespace(draw=draw, last_sampled=4))
        lm.adapters = Mock(return_value=[adapter])
        lm.cfg["drd2_retry"] = {"schedule": [[0, 1.0], [1, 0.5]]}
        self.assertEqual(lm.generate("p", 2, [0]), ([1, 2], [[11], [22]], 8))
        self.assertEqual(scales, [8.0, 4.0])
        self.assertEqual([b["accepted"] for b in lm.last_batches], [1, 1])
        self.assertEqual(adapter.scale, 8.0)
        lm.grammar.draw = Mock(side_effect=[[], RuntimeError("interrupted")])
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            lm.generate("p", 2, [0])
        self.assertEqual(adapter.scale, 8.0)
