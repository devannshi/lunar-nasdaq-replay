import unittest
from pathlib import Path
import os
import numpy as np
import pandas as pd
from inputs import load, endpoints, angles
from research import bins, payoffs
from walkforward import folds, replay, costs


class WalkTests(unittest.TestCase):
    def test_no_future_price_use(self):
        rng = np.random.default_rng(12)
        d = pd.date_range("2017-01-03", "2026-10-20", freq="B")
        f = list(folds(d))
        z = rng.integers(0, 8, len(d))
        r = rng.normal(size=(len(d), 7))
        baseline = replay(z, r, f)[0]
        for year, train, test in f:
            revised = r.copy()
            revised[test[0] :] = rng.normal(size=revised[test[0] :].shape)
            rerun = replay(z, revised, f)[0]
            np.testing.assert_array_equal(baseline[test], rerun[test])
            self.assertLess(train[-1], test[0])
        combined = np.concatenate([te for _, _, te in f])
        self.assertEqual(len(combined), len(set(combined)))

    def test_normalization_and_cost(self):
        p = pd.DataFrame([[100, 102, 120, 123]], columns=["a", "b", "c", "d"])
        r = payoffs(p)
        np.testing.assert_allclose(
            r * costs(p), [[0, 2300, -2300, 200, -200, 250, -250]]
        )
        np.testing.assert_allclose(
            costs(p), [[0, 100, 100, 100, 100, 10000 / 120, 10000 / 120]]
        )

    @unittest.skipUnless(
        os.getenv("NQ_PATH"), "set NQ_PATH for source-backed regression"
    )
    def test_independent_folds(self):
        p, _ = endpoints(
            load("sync", Path(os.environ["NQ_PATH"])), "2017-01-03", "2026-10-20"
        )
        z = bins(angles(p.index))
        r = payoffs(p)
        actual = pd.read_csv("results/fold_results.csv")
        null = pd.read_csv("results/null_summary.csv")
        for name, objective in [("Points", r), ("Entry bps", r * costs(p))]:
            selected = []
            for year in range(2020, 2027):
                train = (p.index.year >= year - 3) & (p.index.year < year)
                test = p.index.year == year
                # Independent implementation with DataFrame grouping and scalar table cells.
                mat = pd.DataFrame(objective[train]).groupby(z[train]).sum()
                policy = mat.idxmax(axis=1).to_dict()
                action = [policy[phase] for phase in z[test]]
                selected.extend(r[test][np.arange(test.sum()), action])
                actualrow = actual[
                    (actual.objective == name)
                    & (actual.policy == "Rolling")
                    & (actual.unit == "Points")
                    & (actual.year == str(year))
                    & (actual.cost_points == 0)
                ]
                self.assertAlmostEqual(
                    float(actualrow.total.iloc[0]),
                    r[test][np.arange(test.sum()), action].sum(),
                )
            result = null[
                (null.objective == name)
                & (null.unit == "Points")
                & (null.statistic == "gross")
                & (null["null"] == "rotation")
            ]
            self.assertAlmostEqual(float(result.observed.iloc[0]), sum(selected))
        # Published diagnostic benchmark, aggregate exact in points.
        self.assertEqual(r[p.index.year >= 2020, 1].sum(), 4794.5)


if __name__ == "__main__":
    unittest.main()
