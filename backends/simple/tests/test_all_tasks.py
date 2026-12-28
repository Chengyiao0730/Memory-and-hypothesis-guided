"""Unified CPU end-to-end tests covering all 3 tasks: Catechol, Peptide-AMP, and SMILES-DRD2."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import torch

import config
from engine.experiments import specification
from engine.language import Language
from engine.learning import Critic, ipo
from engine.report import read, save, report
from run import lock_protocol, optimize, validate
from tasks import load_task


class TestUnifiedGGOLLuM(unittest.TestCase):
    def _run_task(self, task_name):
        torch.set_num_threads(2)
        cfg = config.settings("smoke", task_name)
        cfg["rounds"] = 3
        cfg["pool"] = 6
        cfg["critic_steps"] = 1
        cfg["improvement"]["probe_every"] = 2
        cfg["improvement"]["planner_every"] = 1
        validate(cfg)

        task = load_task(task_name, tiny=True, cfg=cfg)
        oracle = task.oracle
        obs = oracle.cold(0, cfg["initial"])
        self.assertEqual(len(obs), cfg["initial"])
        if task_name == "drd2":
            # v2 narrows new proposals only, not the common initial observations.
            self.assertTrue(all(oracle.canonicalize_reference(o.x) == o.x and (o.x, o.y) in oracle.initial
                                for o in obs))
        else:
            self.assertTrue(all(oracle.legal(o.x) for o in obs))

        # Verify Plan A + Plan B policy switching cleanly on all 3 tasks
        arm_e3 = specification("E3", True)
        imp_ab = {**cfg["improvement"], "free_context": False, "warmup_rounds": 2}
        pol_ab = task.make_policy("E3", imp_ab, arm_e3, 0, None)
        b_w, p_w, info_w = pol_ab.plan(obs, 1, 6)
        self.assertEqual(len(b_w), 1)
        self.assertEqual(b_w[0][2], 6)
        self.assertIsNone(p_w)
        self.assertTrue(info_w.get("warmup"))
        b_post, _, info_post = pol_ab.plan(obs, 3, 6)
        self.assertEqual(len(b_post), 2)
        self.assertNotIn("Observed", b_post[0][1])  # Plan A: free branch truly free
        self.assertIn("Observed", b_post[1][1])     # Guided branch has memory + hypothesis
        self.assertIn("planner", info_post)

        # Verify frozen base invariance and LoRA updates
        torch.manual_seed(137)
        lm = Language(cfg, task)
        prefix = "Suggest a candidate.\n"
        points, answers, _ = lm.generate(prefix, 4, [o.x for o in obs])
        self.assertEqual(len(points), 4)
        self.assertTrue(all(oracle.legal(x) for x in points))

        lm.use(None)
        with torch.no_grad():
            before = lm.logp(prefix, answers)
        critic = Critic(lm, obs, cfg)
        self.assertTrue(any(m.b.weight.abs().sum() > 0 for m in lm.adapters("critic")))
        mu, sd = critic.score(points)
        self.assertTrue(all(s > 0 for s in sd))
        ipo(lm, prefix, answers, [(0, 1, 0.75)], cfg)
        self.assertTrue(any(m.b.weight.abs().sum() > 0 for m in lm.adapters("actor")))
        lm.use(None)
        with torch.no_grad():
            torch.testing.assert_close(lm.logp(prefix, answers), before, rtol=0, atol=0)

        # Full E0 + E3 run, KEEP_OPT resume, report & paper figures
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_full = {**cfg, "data_sha256": oracle.data_sha256, "protocol_version": 2}
            lock_protocol(root, cfg_full)
            for method in ("E0", "E3"):
                save(root / method / "arm.json", specification(method, True))
                seed_dir = root / method / "seed_000"
                res = optimize(seed_dir, 0, method, task, lm, cfg_full)
                self.assertIn("BSF", res)
                if task_name == "drd2":
                    for saved in (seed_dir / "rounds").glob("*.json"):
                        row = read(saved)
                        self.assertTrue(all(oracle.legal(c["x"]) for c in row["candidates"]))
                        self.assertEqual(row["sampling"]["actors"], cfg["pool"] - int(row["probe"]))
                    self.assertTrue((seed_dir / "drd2_sampling.csv").is_file())
                self.assertTrue((seed_dir / "trajectory.csv").is_file())
                self.assertTrue((seed_dir / "metrics.json").is_file())

            if task_name == "drd2":
                chk = subprocess.run([sys.executable, "drd2_check.py", str(root)],
                                     capture_output=True, text=True, check=True)
                self.assertIn("completed seeds", chk.stdout)

            # Test atomic resume with KEEP_OPT=True
            cfg_opt = {**cfg_full, "aligned": {**cfg_full["aligned"], "keep_opt": True}}
            lm_opt = Language(cfg_opt, task)
            a_dir, b_dir = root / "opt_a", root / "opt_b"
            optimize(a_dir, 0, "E0", task, lm_opt, {**cfg_opt, "rounds": 1})
            ckpt = torch.load(a_dir / "last.pt", map_location="cpu", weights_only=True)
            self.assertIn("optimizer", ckpt)
            b_dir.mkdir()
            (b_dir / "last.pt").write_bytes((a_dir / "last.pt").read_bytes())
            save(b_dir / "rounds" / "0001.json", read(a_dir / "rounds" / "0001.json"))
            optimize(b_dir, 0, "E0", task, lm_opt, {**cfg_opt, "rounds": 2})
            self.assertEqual(len(read(b_dir / "observations.json")), cfg["initial"] + 2)

            out = report(root, draw_figures=True)
            self.assertEqual(len(out), 2)
            self.assertTrue((root / "comparison.csv").is_file())
            self.assertTrue((root / "paired_differences.csv").is_file())
            self.assertTrue((root / "comparison.html").is_file())
            self.assertTrue((root / "figures" / f"figure1_{task_name}.png").is_file())
            self.assertTrue((root / "figures" / "four_metrics.png").is_file())

    def test_catechol_end_to_end(self):
        self._run_task("catechol")

    def test_peptide_end_to_end(self):
        self._run_task("peptide")

    def test_drd2_end_to_end(self):
        self._run_task("drd2")


if __name__ == "__main__":
    unittest.main()
