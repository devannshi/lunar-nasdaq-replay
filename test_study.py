"""Offline unit tests; the end-to-end regression test also runs when data is present."""

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from inputs import endpoints, lunar_angle
from research import (
    VIDEO,
    bins,
    blocks,
    execute,
    fit,
    fixed_reference,
    metrics,
    payoffs,
)


class Checks(unittest.TestCase):
    def test_sectors(self):
        np.testing.assert_array_equal(
            bins([0, 22.499, 22.5, 180, 337.499, 337.5, 360]), [0, 0, 1, 4, 7, 0, 0]
        )

    def test_known_eclipse_and_full_moon(self):
        for t, expected in [("2024-04-08 18:21", 0), ("2024-04-23 23:49", 180)]:
            angle = lunar_angle(pd.Timestamp(t, tz="UTC"))
            self.assertLess(abs((angle - expected + 180) % 360 - 180), 0.05)

    def test_session_edges(self):
        d = pd.date_range("2024-11-26", "2024-11-29 16:00", freq="min")
        df = pd.DataFrame({"open": 1.0, "close": 2.0}, index=d)
        df.loc["2024-11-26 10:29", "close"] = 3
        df.loc["2024-11-26 15:00", "open"] = 4
        df.loc["2024-11-26 15:59", "close"] = 5
        df = df.drop(pd.Timestamp("2024-11-27 10:29"))
        p, a = endpoints(df, "2024-11-26", "2024-11-29")
        self.assertEqual(a["excluded"], ["2024-11-27"])
        self.assertEqual(a["short_sessions"], 1)
        np.testing.assert_array_equal(payoffs(p), [[0, 4, -4, 2, -2, 1, -1]])

    def test_exhaustive(self):
        y = np.random.default_rng(8).normal(size=(20, 7))
        z = np.arange(20) % 3
        best = max(
            execute(np.array(w)[z], y).sum()
            for w in itertools.product(range(7), repeat=3)
        )
        self.assertAlmostEqual(execute(fit(z, y)[z], y).sum(), best)
        self.assertTrue((fit(z, y)[3:] == 0).all())

    def test_cost_and_drawdown(self):
        actions = np.array([1, 0, 2])
        r = np.array([[0, -2, 2], [0, 4, -4], [0, -3, 3]])
        x = metrics(actions, r, 0.5)
        self.assertEqual(
            (x["pf"], x["total"], x["max_dd"], x["trades"]), (1, 0, 2.5, 2)
        )

    def test_rotation_and_bootstrap(self):
        r = np.array([[0, 1], [0, -2], [0, -1]])
        self.assertEqual(fixed_reference(np.array([1, 0, 0]), r)["at_least"], 1)
        np.testing.assert_array_equal(blocks(np.ones(12), 3, 50), [1, 1])

    def test_map(self):
        self.assertEqual(VIDEO.tolist(), [5, 2, 6, 2, 1, 2, 1, 1])

    @unittest.skipUnless(
        Path("data/NQ.parquet").exists(), "download source for integration"
    )
    def test_reproduction(self):
        from study import run

        with tempfile.TemporaryDirectory() as d:
            run(Path("data/NQ.parquet"), None, Path(d))
            for name in [
                "references",
                "returns",
                "uncertainty",
                "phases",
                "placebos",
                "boundary",
                "concentration",
            ]:
                pd.testing.assert_frame_equal(
                    pd.read_csv(Path(d) / (name + ".csv")),
                    pd.read_csv("results/" + name + ".csv"),
                    atol=1e-7,
                    rtol=1e-7,
                )


if __name__ == "__main__":
    unittest.main()
