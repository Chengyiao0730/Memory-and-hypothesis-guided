"""Offline tests use actual bundled tokenizers/oracles and randomly initialized weights."""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from safetensors.torch import save_file
from transformers import GPT2Config, GPT2LMHeadModel

from engine.benchmark import Benchmark
from engine.files import read, verify, save
from engine.gpt2 import Language, load_gpt
from engine.learning import ipo, ipo_loss, preferences
from merge_shards import merge
from engine import ebase as run
from engine.ebase_config import MODELS, settings
import config


def smoke(task):
    with patch.multiple(config, TASK=task, DEVICE="cpu", PRESET="smoke", EXPERIMENT="EBase", SEEDS=[0]):
        return settings()[:2]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.oracle = {t: Benchmark(t) for t in ("peptide", "drd2")}

    def test_protocol(self):
        shards = ["0-2", "3-5", "6-8", "9-11", "12-13", "14-15", "16-17", "18-19"]
        self.assertEqual(sum(map(config.parse_seeds, shards), []), list(range(20)))
        for val in ("2-0", "0-1,1", "cat"):
            with self.assertRaises(ValueError):
                config.parse_seeds(val)
        for t in self.oracle:
            cfg, folder = smoke(t)
            verify(t, folder, False)
            with patch.multiple(config, PRESET="paper", TASK=t, EXPERIMENT="EBase", SEEDS=[]):
                c, _, _ = settings()
                self.assertEqual(
                    (c["rounds"], c["pool"], c["ipo_epochs"], c["pair_batch"]), (100, 16, 5, 32)
                )
                self.assertFalse(c["tiny"])
                self.assertEqual(c["method"], "EBase")

    def test_model_directory(self):
        with patch.multiple(
            config,
            PRESET="paper",
            TASK="drd2",
            EXPERIMENT="EBase",
            SEEDS=[0, 2],
            MODEL_DIR="models/Qwen2.5-7B",
            EBASE_MODEL_DIR="",
            RUN_NAME="ebase_test",
        ):
            cfg, folder, out = settings()
            self.assertEqual(folder, config.ROOT / "models" / "gpt2_zinc_87m")
            self.assertEqual(cfg["seeds"], [0, 2])
            self.assertEqual(out.name, "ebase_test")
            with patch.object(config, "EBASE_MODEL_DIR", "models/other-gpt2"):
                self.assertEqual(settings()[1], config.ROOT / "models" / "other-gpt2")

    def test_cold_and_oracles(self):
        for t, b in self.oracle.items():
            for seed in range(20):
                obs = b.cold(seed, 10)
                self.assertEqual(len({o.x for o in obs}), 10)
                self.assertTrue(all(o.y <= b.median for o in obs))
                self.assertEqual(obs, b.cold(seed, 10))
        self.assertAlmostEqual(
            next(iter(self.oracle["peptide"].cache.values())), 0.7622970398624564, places=7
        )
        mol = self.oracle["drd2"]
        self.assertAlmostEqual(mol.score(["CC(=O)Oc1ccccc1C(=O)O"])[0], 0.00030779248192998733, places=8)
        self.assertIsNone(mol.canonical("C("))
        self.assertEqual(mol.canonical("C(C)O"), "CCO")
        self.assertEqual(mol.canonical("CCCCCCC"), "CCCCCCC")

    def test_shared_cold_starts(self):
        from tasks import load_task

        for name, benchmark in self.oracle.items():
            qwen = load_task(name).oracle
            for seed in range(20):
                with self.subTest(task=name, seed=seed):
                    reference = benchmark.cold(seed, 10)
                    observed = qwen.cold(seed, 10)
                    self.assertEqual([v.x for v in reference], [v.x for v in observed])
                    for a, b in zip(reference, observed):
                        self.assertAlmostEqual(a.y, b.y, delta=1e-8)

    def test_first_valid_novel_preserves_duplicates(self):
        b = self.oracle["drd2"]
        obs = b.cold(0, 10)

        class Stub:
            @staticmethod
            def draw(n):
                return [(x, [1]) for x in ["C(", obs[0].x, "CCCO", "CCCO", "CCCCO"]]

        _, xs, pick, rejected = run.sample(Stub(), b, obs, dict(pool=5, max_empty_pools=1), None, 1)
        self.assertEqual(pick, 2)
        self.assertIsNone(xs[0])
        self.assertEqual(xs[2], xs[3])
        self.assertFalse(rejected)

    def test_grammar(self):
        cfg, folder = smoke("peptide")
        lm = Language(folder, cfg)
        nl = lm.tokenizer.token_to_id("Ċ")
        self.assertFalse(lm.mask.allowed[4, nl])
        self.assertTrue(lm.mask.allowed[5, nl] and lm.mask.allowed[5, lm.eos])
        self.assertFalse(lm.mask.allowed[49, lm.tokenizer.token_to_id("LL")])
        for x, ids in lm.draw(16):
            self.assertEqual(self.oracle["peptide"].canonical(x), x)
            self.assertTrue(ids)

    def test_ref_and_ipo(self):
        cfg, folder = smoke("drd2")
        lm = Language(folder, cfg)
        ans = [lm.tokenizer.encode(x).ids + [lm.eos] for x in ("CCC", "CO", "CN")]
        ref = lm.logp("", ans).detach()
        self.assertTrue(torch.allclose(ref, torch.cat([lm.logp("", [a]) for a in ans]), atol=1e-4))
        c = [p.detach().clone() for p in lm.adapters("critic").parameters()]
        losses = ipo(lm, "", ans, [(0, 1, 1.0), (2, 1, 0.3)], cfg)
        self.assertTrue(losses and not torch.equal(ref, lm.logp("", ans)))
        lm.use(None)
        self.assertTrue(torch.equal(ref, lm.logp("", ans)))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(c, lm.adapters("critic").parameters())))
        self.assertAlmostEqual(ipo_loss(ref, ref, [(0, 1, 0.5)], 0.02).item(), 312.5)
        self.assertEqual(preferences([1.0, 1.0], [1.0, 1.0], cfg), [])

    def test_both_checkpoint_formats(self):
        for task in self.oracle:
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)
                c = GPT2Config(
                    n_embd=32,
                    n_head=2,
                    n_layer=2,
                    vocab_size=100,
                    n_positions=64,
                    bos_token_id=0,
                    eos_token_id=2,
                )
                c.to_json_file(p / "config.json")
                state = GPT2LMHeadModel(c).state_dict()
                file = p / MODELS[task]["weight"]
                if task == "peptide":
                    del state["lm_head.weight"]
                    save_file(state, str(file))
                else:
                    state["transformer.h.0.attn.masked_bias"] = torch.tensor(-1e4)
                    torch.save(state, file)
                model = load_gpt(p, dict(task=task, tiny=False))
                self.assertTrue(torch.equal(model.lm_head.weight, state["transformer.wte.weight"]))

    def test_resume(self):
        cfg, folder = smoke("peptide")
        cfg["rounds"] = 3
        run.set_seed(137)
        lm = Language(folder, cfg)
        b = self.oracle["peptide"]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            a, other = Path(tmp) / "a", Path(tmp) / "other"
            run.optimize(a, 13, cfg, lm, b)
            run.optimize(other, 13, dict(cfg, rounds=1), lm, b)
            run.optimize(other, 13, cfg, lm, b)
            self.assertEqual(read(a / "metrics.json"), read(other / "metrics.json"))
            self.assertEqual(
                read(a / "rounds/0003.json")["answer_ids"],
                read(other / "rounds/0003.json")["answer_ids"],
            )

    def test_merged_metrics(self):
        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()),
            patch.dict(os.environ, {"OUTPUT_DIR": d}),
            patch.multiple(
                config,
                TASK="drd2",
                OUTPUT_DIR=d,
                ACTION="train",
                PRESET="smoke",
                EXPERIMENT="EBase",
                DEVICE="cpu",
                CPU_THREADS=2,
            ),
        ):
            for i in (0, 1):
                with patch.multiple(config, SEEDS=[i], RUN_NAME=f"s{i}"):
                    run.train()
            with self.assertRaises(ValueError):
                merge("bad", ["s0", "s0"])
            merge("all", ["s0", "s1"])
            dst = Path(d) / "all"
            self.assertEqual(read(dst / "protocol.json")["seeds"], [0, 1])
            for file in ("figures/four_metrics.png", "summary.csv", "per_seed.csv", "curves.csv"):
                self.assertTrue((dst / file).is_file())
            for i in (0, 1):
                stats = read(dst / f"EBase/seed_{i:03d}/metrics.json")
                self.assertEqual(stats["online_evaluations"], 12)
                self.assertLessEqual(stats["Top10"], stats["BSF"])

            # Exercise the read-only interface against two test-only Qwen fixtures.
            from compare import compare
            import shutil

            old = Path(d) / "mock"
            for arm in ("E0", "E3"):
                shutil.copytree(dst / "EBase", old / arm)
            plan = read(dst / "protocol.json")
            save(old / "protocol.json", plan)
            compare("descriptive", dst, old, old)
            self.assertTrue((Path(d) / "descriptive/figures/four_metrics.png").is_file())
            other = Path(d) / "mock2"
            save(other / "protocol.json", dict(plan, drd2_fixed={"prompt": "changed"}))
            with self.assertRaisesRegex(ValueError, "drd2_fixed"):
                compare("blocked", dst, old, other)


if __name__ == "__main__":
    unittest.main()
