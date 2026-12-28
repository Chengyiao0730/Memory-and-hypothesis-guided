import tempfile, unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
import run, config
from engine.report import read
from engine.language import Language
from tasks import load_task
from tasks.table import Oracle
from tasks.feature_design import update, posterior
from tasks.boost_design import compact_view, coordinates


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_feature_only(self):
        for task in ("suzuki", "xgboost"):
            o = Oracle(task)
            obs = o.cold(13, 5 if task == "xgboost" else 10)
            used = [g.x for g in obs]
            d = o.domain
            with (
                patch.object(o, "score", side_effect=AssertionError("objective accessed")),
                patch.object(o, "offline", side_effect=AssertionError("offline scale accessed")),
            ):
                if task == "xgboost":
                    d = compact_view(o.domain)
                m = update(d, obs)
                self.assertTrue(np.isfinite(m.acq).all())
                pick = m.planner_domain().near(used[0], set(used))
                self.assertEqual(len(set(pick)), 10)
                self.assertTrue(set(pick).isdisjoint(used))
                _, s = m.guided(used + pick, 8)
                self.assertTrue(set(s["allowed"]).isdisjoint(used + pick))
                self.assertEqual(len(s["allowed"]), 16)
                xx = s["allowed"]
                c = m.rank(xx, np.arange(16), np.zeros(16), 4.0)
                self.assertEqual(c, int(np.argmax(m.detail["joint"])))

    def test_kernel_scale(self):
        rng = np.random.default_rng(11)
        z = rng.normal(size=(24, 5))
        K = np.exp(-np.square(z[:, None] - z[None, :]).sum(2) / 4.0)
        ids = np.arange(0, 24, 3)
        y = rng.normal(size=len(ids))
        scale = np.where(np.arange(24) % 2, 0.5, 1.0)
        mu, sd = posterior(K[:, ids], ids, y / scale[ids], 0.08 / scale[ids] ** 2, 0.0)
        S = K * scale[None, :] * scale[:, None]
        A = np.linalg.solve(S[ids][:, ids] + 0.08 * np.eye(len(y)), S[ids])
        np.testing.assert_allclose(scale * mu, A.T @ y)
        np.testing.assert_allclose(scale * sd, np.sqrt(S.diagonal() - (A * S[ids]).sum(0)))

    def test_compact_is_bijective(self):
        o = Oracle("xgboost")
        d = compact_view(o.domain)
        self.assertEqual(len(set(d.codes)), len(o.domain.X))
        self.assertEqual(len(d.codes), len(o.domain.codes))
        self.assertIsNot(d.codes, o.domain.codes)
        rows = sorted(d.codes)
        self.assertFalse(any(y.startswith(x) for x, y in zip(rows, rows[1:])))
        self.assertEqual([v[0] for v in d.codes], list(map(str, d.X[:, 17].astype(int))))
        self.assertFalse(coordinates(d)[0].flags.writeable)
        for j in [1, 11, 13, 15]:
            self.assertEqual(d.describe(j)["parameters"], o.domain.describe(j)["parameters"])

    def test_one_online_call_and_restart(self):
        for name in ("suzuki", "xgboost", "svm"):
            cfg = config.settings("smoke", name)
            cfg.update(seeds=[0], rounds=6, critic_steps=1, ipo_epochs=1)
            cfg["improvement"].update(warmup_rounds=2, planner_every=2, probe_every=2, free_context=False)
            task = load_task(name, cfg=cfg)
            with tempfile.TemporaryDirectory() as tmp:
                run.protocol(task, cfg)
                run.set_seed(cfg["model_seed"])
                lm = Language(cfg, task)
                grammar, fmt = lm.grammar, lm.fmt

                def trial(tag, n, method="E3", offset=0):
                    path = Path(tmp) / tag
                    with patch.object(task.oracle, "observe", wraps=task.oracle.observe) as measure:
                        if tag == "resume" and not offset:
                            checkpoint = run.checkpoint

                            def interruption(path, lm, step, *args, **kwargs):
                                checkpoint(path, lm, step, *args, **kwargs)
                                if step == n:
                                    raise InterruptedError("test checkpoint")

                            with (
                                patch.object(run, "checkpoint", interruption),
                                self.assertRaises(InterruptedError),
                            ):
                                run.optimize(path, 0, method, task, lm, cfg)
                            self.assertFalse((path / "metrics.json").exists())
                        else:
                            run.optimize(path, 0, method, task, lm, dict(cfg, rounds=n))
                        self.assertEqual(
                            [c.args[1] for c in measure.call_args_list if c.args[1]],
                            list(range(offset + 1, n + 1)),
                        )
                    self.assertIs(lm.grammar, grammar)
                    self.assertEqual(lm.fmt, fmt)
                    seen = {o["x"] for o in read(path / "initial.json")}
                    out = []
                    for t in range(1, n + 1):
                        r = read(path / "rounds" / f"{t:04d}.json")
                        pts = r["candidates"]
                        self.assertEqual(len(pts), 16)
                        ids = {c["x"] for c in pts}
                        self.assertEqual(len(ids), 16)
                        self.assertFalse(ids.intersection(seen))
                        seen.add(r["observation"]["x"])
                        self.assertTrue(
                            all(pts[i]["origin"] == pts[j]["origin"] != "test" for i, j, _ in r["pairs"])
                        )
                        if method in ("E0", "E3"):
                            if name == "xgboost":
                                booster = [
                                    task.oracle.domain.X[p["x"], 17] for p in pts if p["origin"] == "free"
                                ]
                                self.assertLessEqual(abs(sum(booster) - len(booster) / 2), 0.5)
                            trace = r["feature_design"]
                            self.assertEqual(
                                r["selected_index"], 15 if r["probe"] else np.argmax(trace["joint"])
                            )
                            if "guided" in r["spans"]:
                                allowed = r["feature_support"]["allowed"]
                                self.assertTrue(
                                    all(p["x"] in allowed for p in pts if p["origin"] == "guided")
                                )
                            if t <= 2 or method == "E0":
                                self.assertEqual(list(r["spans"]), ["free"])
                        else:
                            self.assertNotIn("feature_design", r)
                        out.append((r["observation"], r["answer_ids"], r["pairs"], r["ipo_losses"]))
                    return out

                full = trial("full", 6)
                self.assertEqual(full[:2], trial("control", 2, "E0"))
                self.assertEqual(full[:3], trial("resume", 3))
                resumed = trial("resume", 6, offset=3)
                self.assertEqual(len(full), len(resumed))
                for a, b in zip(full, resumed):
                    self.assertEqual(a[:2], b[:2])
                    self.assertEqual([pair[:2] for pair in a[2]], [pair[:2] for pair in b[2]])
                    # Recomputing the frozen trunk without its former padding peers
                    # can change single-precision reductions in the last few bits.
                    np.testing.assert_allclose(a[2], b[2], rtol=2.0e-5, atol=2.0e-6)
                    np.testing.assert_allclose(a[3], b[3], rtol=2.0e-5, atol=2.0e-6)
                for arm in ("E1", "E2"):
                    trial(arm, 3, arm)

    def test_out_of_scope(self):
        cfg = config.settings("smoke", "hplc")
        run.protocol(load_task("hplc", cfg=cfg), cfg)
        self.assertNotIn("feature_design", cfg)

    def test_public_strata(self):
        from tasks.coverage_design import partition

        for task in ("suzuki", "hplc"):
            o = Oracle(task)
            d = o.domain
            ids = [g.x for g in o.cold(13, 10)]
            for n in [16, 12, 8, 4]:
                pools = partition(d, n, ids, np.random.default_rng(0))
                self.assertEqual(len(pools), n)
                self.assertTrue(all(pools))
                full = sum(pools, [])
                self.assertEqual(len(full), len(set(full)))
                self.assertEqual(set(full), set(range(len(d.codes))) - set(ids))
                if task == "hplc":
                    ranges = [d.X[a, 2] for a in pools]
                    self.assertTrue(all(l.max() <= r.min() for l, r in zip(ranges, ranges[1:])))
                elif n == 16:
                    pairs = [set(map(tuple, d.X[g, :2])) for g in pools]
                    self.assertTrue(all(len(p) == 1 for p in pairs))
                    self.assertEqual(len(set.union(*pairs)), 15)

    def test_booster_coverage(self):
        from tasks.coverage_design import partition

        o = Oracle("xgboost")
        d = compact_view(o.domain)
        observed = o.cold(3, 5)
        deny = [a.x for a in observed]
        for n in (4, 7, 8, 11, 16):
            g = partition(d, n, deny, np.random.default_rng(12))
            ids = sum(g, [])
            self.assertEqual(len(g), n)
            self.assertEqual(len(ids) + len(deny), len(d.X))
            self.assertEqual(len(set(ids)), len(ids))
            self.assertTrue(set(deny).isdisjoint(ids))
            booster = [set(d.X[a, 17]) for a in g]
            self.assertTrue(all(len(b) == 1 for b in booster))
            self.assertLessEqual(abs(sum(b == {1.0} for b in booster) - n / 2), 0.5)
        trace = update(d, observed).detail
        self.assertEqual(sum(trace["family_n"]), 5)
        self.assertEqual(np.argmin(trace["family_n"]), np.argmax(trace["family_bonus"]))
