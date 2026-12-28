"""Tests for the HPLC design. No network, no 7B weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch

import config
import run
from engine.language import Language
from engine.report import read
from tasks import load_task
from tasks.table import Observation, Oracle


class HPLCDesignTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_protocol(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = config.settings("smoke", "hplc")
            task = load_task("hplc", cfg=cfg)
            run.protocol(task, cfg)
            self.assertEqual(cfg["protocol_version"], "transfer-2-hplc-stratified-v2")
            self.assertEqual(cfg["hplc_design"], run.HPLC_DESIGN)
            run.lock_protocol(root, cfg)
            with self.assertRaises(SystemExit):
                run.lock_protocol(root, dict(cfg, pool=8))
            with self.assertRaises(SystemExit):
                run.lock_protocol(
                    root, dict(cfg, hplc_design=dict(cfg["hplc_design"], numeric_weight=0.75))
                )

    def test_pool_ranking_without_unobserved_labels(self):
        oracle = Oracle("hplc")
        d = oracle.domain
        obs = oracle.cold(37, 10)
        idx = [o.x for o in obs]
        initial_z = d.z.copy()
        with (
            patch.object(oracle, "score", side_effect=AssertionError("label accessed")),
            patch.object(oracle, "offline", side_effect=AssertionError("offline stats accessed")),
        ):
            model = run.HPLCDesign(d, obs)
            view = model.planner_domain()
            self.assertIsNot(view, d)
            self.assertEqual(view.codes, d.codes)
            q = model.anchors[0].x
            distance = np.sum(((d.z - d.z[q]) / model.length) ** 2, axis=1)
            free = sorted(set(range(len(d.codes))) - set(idx), key=lambda i: (distance[i], d.codes[i]))[:10]
            self.assertEqual(view.near(q, set(idx)), free)
            exclude = idx + free
            forbidden, info = model.guided(exclude, 8)
            dist = np.min(
                [np.sum(((d.z - d.z[a.x]) / model.length) ** 2, axis=1) for a in model.anchors], axis=0
            )
            expected = sorted(set(range(len(d.codes))) - set(exclude), key=lambda i: (dist[i], d.codes[i]))[
                :20
            ]
            self.assertEqual(info["allowed"], expected)
            self.assertEqual(set(forbidden).union(expected), set(range(len(d.codes))))
            self.assertFalse(set(expected).intersection(forbidden))
            pts = free[:8] + expected[:8]
            mean = np.arange(16, dtype=float)
            sd = mean[::-1] * 0.2
            choice = model.rank(pts, mean, sd, 4.0)
            detail = model.detail
            self.assertEqual(len(detail["numeric_mu"]), 16)
            # Independent dense solve of posterior moments.
            y = np.array([o.y for o in obs])
            Z = d.z[pts] / model.length
            T = d.z[idx] / model.length
            K = lambda a, b: np.exp(-0.5 * np.square(a[:, None] - b[None, :]).sum(-1))
            cov = K(T, T) + np.eye(10) * run.HPLC_DESIGN["noise"]
            P = np.linalg.solve(cov, K(T, Z))
            m = y.mean() + P.T @ (y - y.mean())
            sig = y.std() * np.sqrt(np.maximum(0.0, 1.0 - (K(T, Z) * P).sum(0)))
            np.testing.assert_allclose(detail["numeric_mu"], m)
            np.testing.assert_allclose(detail["numeric_sd"], sig)
            std = lambda v: (v - v.mean()) / v.std()
            self.assertEqual(detail["rule"], "balanced_coverage")
            center = -np.square(d.z[pts] - 0.5).sum(1)
            similarity = np.exp(-0.5 * ((d.z[pts, 2][None, :] - d.z[idx, 2, None]) / 0.14) ** 2).max(axis=0)
            joint = 0.8 * std(std(center) - std(similarity)) + 0.2 * std(mean + 2 * sd)
            self.assertEqual(choice, int(np.argmax(joint)))
            np.testing.assert_allclose(joint, detail["joint"])
            # Force a later large measured response and check the normal UCB rule.
            hist = obs + [
                Observation(10 + i, expected[-i - 1], 3 * y.max() + 1.0, "unit", i + 1) for i in range(3)
            ]
            later = run.HPLCDesign(d, hist)
            choice = later.rank(pts, mean, sd, 4.0)
            detail = later.detail
            self.assertEqual(detail["rule"], "joint_ucb")
            m, sig = np.asarray(detail["numeric_mu"]), np.asarray(detail["numeric_sd"])
            joint = 0.8 * std(m + 2 * sig) + 0.2 * std(mean + 2 * sd)
            np.testing.assert_allclose(joint, detail["joint"])
            self.assertEqual(choice, int(np.argmax(joint)))
            np.testing.assert_array_equal(initial_z, d.z)

    def test_flat_response_and_invalid_columns(self):
        d = Oracle("hplc").domain
        obs = [Observation(i, i, 0.0, "unit", 0) for i in range(10)]
        m = run.HPLCDesign(d, obs)
        m.rank(list(range(10, 26)), [0.0] * 16, [0.0] * 16, 4.0)
        self.assertTrue(np.isfinite(m.detail["joint"]).all())
        with self.assertRaises(ValueError):
            m.guided(range(len(d.X)), 8)
        with patch.object(d, "fields", list(reversed(d.fields))):
            with self.assertRaises(ValueError):
                run.HPLCDesign(d, obs)

    def test_trajectory_resume_probes_and_matched_control(self):
        cfg = config.settings("smoke", "hplc")
        cfg.update(seeds=[13], rounds=6, pool=16, initial=10, critic_steps=1, ipo_epochs=1)
        cfg["improvement"].update(warmup_rounds=2, planner_every=2, probe_every=2, free_context=False)
        task = load_task("hplc", cfg=cfg)
        with TemporaryDirectory() as tmp:
            run.protocol(task, cfg)
            run.set_seed(cfg["model_seed"])
            lm = Language(cfg, task)

            def trial(name, n, method="E3", resume=0):
                folder = Path(tmp) / name
                calls = []
                score = task.oracle.score

                def once(xs):
                    self.assertEqual(len(xs), 1)
                    calls.extend(xs)
                    return score(xs)

                with (
                    patch.object(task.oracle, "score", side_effect=once),
                    patch.object(task.oracle, "offline", side_effect=AssertionError("offline leak")),
                    patch("engine.report.evaluate", return_value={}),
                ):
                    run.optimize(folder, 13, method, task, lm, dict(cfg, rounds=n))
                init = read(folder / "initial.json")
                rows = [read(folder / "rounds" / f"{t:04d}.json") for t in range(1, n + 1)]
                self.assertEqual(
                    calls, [o["x"] for o in init] + [r["observation"]["x"] for r in rows[resume:]]
                )
                used = {o["x"] for o in init}
                for t, r in enumerate(rows, 1):
                    del r["seconds"]
                    pts = r["candidates"]
                    xs = {p["x"] for p in pts}
                    self.assertEqual(len(pts), 16)
                    self.assertEqual(len(xs), 16)
                    self.assertFalse(used & xs)
                    used.add(r["observation"]["x"])
                    self.assertTrue(
                        all(pts[i]["origin"] == pts[j]["origin"] != "test" for i, j, _ in r["pairs"])
                    )
                    if method in ("E3", "E0"):
                        v = r["hplc_design"]
                        self.assertEqual(v["n_observed"], 9 + t)
                        if r["probe"]:
                            self.assertIn(t, (4, 6))
                            self.assertEqual(v["rule"], "probe")
                            self.assertEqual(r["selected_index"], 15)
                            self.assertEqual(pts[15]["origin"], "test")
                        else:
                            self.assertEqual(r["selected_index"], int(np.argmax(v["joint"])))
                        if "guided" in r["spans"]:
                            self.assertEqual(r["hplc_local"]["k"], 20)
                            self.assertTrue(
                                all(
                                    p["origin"] != "guided" or p["x"] in r["hplc_local"]["allowed"]
                                    for p in pts
                                )
                            )
                    else:
                        self.assertNotIn("hplc_design", r)
                return rows

            full = trial("new", 6)
            self.assertGreaterEqual(sum(r["probe"] for r in full), 1)
            self.assertEqual(trial("resume", 3), full[:3])
            self.assertEqual(trial("resume", 6, resume=3), full)
            control = trial("control", 4, "E0")
            self.assertEqual(control[:2], full[:2])
            self.assertTrue(all(set(r["spans"]) == {"free"} and not r["probe"] for r in control))
            for label in ("E1", "E2"):
                self.assertEqual(trial("a" + label, 4, label), trial("b" + label, 4, label))


if __name__ == "__main__":
    main()
