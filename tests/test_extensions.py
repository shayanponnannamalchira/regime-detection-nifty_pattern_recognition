"""Tests for the forward-looking validation and the nowcast."""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from regimes.config import Config  # noqa: E402
from regimes.features import compute_features  # noqa: E402
from regimes.informativeness import (  # noqa: E402
    forward_outcomes,
    incremental_vol_test,
    regime_conditional_table,
    turbulent_return_test,
)
from regimes.nowcast import nowcast, nowcast_markdown  # noqa: E402
from regimes.synthetic import make_synthetic  # noqa: E402

DATA = make_synthetic(n_days=1300, n_stocks=10, seed=5)
CFG = Config(hmm_backend="numpy", ae_backend="sklearn", n_init=2)
X = compute_features(DATA, CFG)
PX = DATA.index_close


class TestForwardOutcomes(unittest.TestCase):
    def test_windows_are_strictly_in_the_future(self):
        h = 21
        fo = forward_outcomes(PX, h)
        lr = np.log(PX).diff()
        t = 400
        exp_vol = lr.iloc[t + 1: t + 1 + h].std() * np.sqrt(252)
        exp_ret = np.log(PX.iloc[t + h] / PX.iloc[t])
        exp_dd = PX.iloc[t + 1: t + 1 + h].min() / PX.iloc[t] - 1
        self.assertAlmostEqual(fo["fwd_vol"].iloc[t], exp_vol, places=12)
        self.assertAlmostEqual(fo["fwd_ret"].iloc[t], exp_ret, places=12)
        self.assertAlmostEqual(fo["fwd_dd"].iloc[t], exp_dd, places=12)
        self.assertTrue(fo["fwd_vol"].iloc[-h:].isna().all())     # no forward window at the end

    def test_vol_regime_predicts_higher_future_vol(self):
        """On planted data the true crisis state must be followed by higher realised vol."""
        truth = DATA.true_regimes.loc[X.index].to_frame("truth")
        tbl = regime_conditional_table(truth, PX)
        vol = tbl.filter(like="_vol").iloc[:, 0]
        self.assertGreater(vol.loc[("truth", 2)], vol.loc[("truth", 0)])

    def test_incremental_test_runs_and_is_bounded(self):
        truth = DATA.true_regimes.loc[X.index].to_frame("truth")
        res = incremental_vol_test(truth, PX, X[CFG.vol_col], 3)
        r = res.loc["truth"]
        self.assertGreaterEqual(r["R2_vol_plus_regime"], r["R2_vol_only"] - 1e-12)   # nested model
        self.assertTrue(0 <= r["F_pvalue_median"] <= 1)


    def test_turbulent_return_gap_matches_group_means(self):
        truth = DATA.true_regimes.loc[X.index].to_frame("truth")
        res = turbulent_return_test(truth, PX, 3).loc["truth"]
        y = (np.log(PX.shift(-21) / PX) * 12).reindex(X.index)
        top = truth["truth"] == 2
        self.assertAlmostEqual(res["ann_return_gap"], y[top].mean() - y[~top].mean(), places=10)
        self.assertEqual(res["turbulent_spells"], (top & ~top.shift(fill_value=False)).sum())


class TestNowcast(unittest.TestCase):
    def test_nowcast_structure_and_probabilities(self):
        nc = nowcast(X, PX, CFG, 3, ["HMM", "GMM", "VolQ"])
        self.assertEqual(nc["as_of"], str(X.index[-1].date()))
        p = nc["methods"]["HMM"]["probabilities"]
        self.assertAlmostEqual(sum(p.values()), 1.0, places=6)
        self.assertAlmostEqual(sum(nc["methods"]["HMM"]["probabilities_in_21d"].values()), 1.0, places=6)
        self.assertIn(nc["consensus"]["regime"], (0, 1, 2))
        self.assertIn("Consensus", nowcast_markdown(nc))


class TestRealLoaderOffline(unittest.TestCase):
    """load_real() on a fake cached download: no internet needed."""

    def test_coverage_filter_and_cleaning(self):
        import tempfile

        from regimes.data import data_quality_report, load_real

        idx = pd.bdate_range("2015-01-01", periods=300)
        rng = np.random.default_rng(0)
        close = pd.DataFrame({"^NSEI": 8000 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))),
                              "AAA.NS": 100 + np.arange(300.0), "BBB.NS": 50 + np.arange(300.0)}, index=idx)
        close.loc[idx[:200], "BBB.NS"] = np.nan                  # recent listing -> must be dropped
        close.loc[idx[10], "^NSEI"] = np.nan                     # holiday row in the index -> dropped
        vol = pd.DataFrame(1e6, index=idx, columns=close.columns)
        vol.loc[idx[50], "AAA.NS"] = 0                           # zero volume -> treated as missing
        raw = pd.concat({"Close": close, "Volume": vol}, axis=1)
        with tempfile.TemporaryDirectory() as d:
            raw.to_pickle(Path(d) / "yf_raw.pkl")
            data = load_real(Config(cache_dir=d))
        self.assertEqual(len(data.index_close), 299)
        self.assertEqual(list(data.stock_close.columns), ["AAA.NS"])
        self.assertFalse(bool(data.coverage.loc["BBB.NS", "kept"]))
        self.assertTrue(np.isnan(data.stock_volume.loc[idx[50], "AAA.NS"]))
        dq = data_quality_report(data)
        self.assertEqual(dq["constituents_kept"], 1)


if __name__ == "__main__":
    unittest.main()
