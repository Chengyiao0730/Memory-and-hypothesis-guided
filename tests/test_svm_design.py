"""No unmeasured scores or dataset statistics are exposed to the SVM adapter."""

import unittest
from unittest.mock import patch
import numpy as np
from tasks.table import Oracle, Observation
from tasks.svm_design import compact_view, coordinates, SVMDesign
from tasks.coverage_design import partition


class SVMPublicTests(unittest.TestCase):
    def setUp(self):
        self.o = Oracle("svm")
        self.d = compact_view(self.o.domain)

    def test_codes(self):
        d = self.d
        ordered = sorted(d.codes)
        self.assertEqual(len(set(ordered)), len(d.X))
        self.assertFalse(any(y.startswith(x) for x, y in zip(ordered, ordered[1:])))
        f, c, g, r = coordinates(d)
        self.assertEqual([k[0] for k in d.codes], list(map(str, f)))
        self.assertTrue((g[f != 0] == 0).all())
        self.assertTrue((r[f != 2] == -1).all())
        self.assertTrue(all(not a.flags.writeable for a in (f, c, g, r)))
        self.assertEqual(len(set(self.o.domain.codes)), len(d.X))
        for i in (0, 1, 222):
            self.assertEqual(d.describe(i)["parameters"], self.o.domain.describe(i)["parameters"])

    def test_no_label_reads(self):
        d = self.d
        obs = [
            Observation(i, x, y, "synthetic", 0)
            for i, (x, y) in enumerate(zip([9, 20, 77, 312, 1100], [0.71, 0.8, 0.992, 0.993, 1.0]))
        ]
        used = [o.x for o in obs]
        with (
            patch.object(self.o, "score", side_effect=AssertionError("labels")),
            patch.object(self.o, "offline", side_effect=AssertionError("statistics")),
        ):
            fit = SVMDesign(d, obs)
            self.assertTrue(np.isfinite(fit.acq).all())
            menu = fit.planner_domain().near(used[-1], set(used))
            self.assertTrue(len(set(menu)) == 10 and not set(used) & set(menu))
            _, local = fit.guided(used + menu, 8)
            self.assertTrue(
                len(set(local["allowed"])) == 16 and not set(local["allowed"]) & set(used + menu)
            )
            ix = fit.rank(local["allowed"], np.zeros(16), np.zeros(16), 4.0)
            self.assertEqual(ix, int(np.argmax(fit.detail["joint"])))
            changed = obs[:-1] + [Observation(4, 1100, 0.0, "synthetic", 0)]
            self.assertFalse(np.array_equal(fit.acq, SVMDesign(d, changed).acq))

    def test_group_coverage(self):
        d = self.d
        family = coordinates(d)[0]
        for s in range(20):
            r = np.random.default_rng(s)
            ids = r.choice(len(d.X), 105, replace=False).tolist()
            for count in [1, 3, 4, 8, 12, 15, 16]:
                groups = partition(d, count, ids, r)
                self.assertEqual(len(groups), count)
                merged = sum(groups, [])
                self.assertEqual(len(set(merged)), len(merged))
                self.assertEqual(set(merged), set(range(len(d.X))) - set(ids))
                if count >= 3:
                    self.assertTrue(all(len(set(family[v])) == 1 for v in groups))
                    n = np.bincount([family[v[0]] for v in groups], minlength=3)
                    self.assertLessEqual(int(n.max() - n.min()), 1)
