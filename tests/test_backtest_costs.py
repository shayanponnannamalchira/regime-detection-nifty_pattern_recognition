"""Tests for annualisation, futures roll costs and the unfinished-day filter."""
import numpy as np
import pandas as pd
import pytest

from regimes.backtest import CostProfile, add_roll_costs, metrics, run_backtest
from regimes.data import drop_unfinished_day


def test_cagr_uses_calendar_years_not_252_day_years():
    """An index that exactly doubles in 5 calendar years has a CAGR of 2^(1/5)-1 however many days it trades."""
    for days in (1000, 1230, 1300):
        idx = pd.DatetimeIndex(np.linspace(pd.Timestamp("2015-01-01").value, pd.Timestamp("2020-01-01").value, days + 1))
        px = pd.Series(2 ** (np.arange(days + 1) / days), index=idx)
        df = run_backtest(px, pd.Series(1.0, index=idx), CostProfile("free", 0, 0), 0.05, 1)
        assert metrics(df, 0.05)["CAGR"] == pytest.approx(2 ** 0.2 - 1, abs=2e-4)


def test_roll_cost_is_charged_once_a_month_on_the_held_position():
    idx = pd.bdate_range("2020-01-01", "2020-12-31")
    px = pd.Series(100.0, index=idx)
    cost = CostProfile("t", 3.0, 7.0)
    for exposure, expected in ((1.0, 11 * 10), (0.5, 11 * 5), (0.0, 0)):        # the final month is not rolled
        df = run_backtest(px, pd.Series(exposure, index=idx), cost, 0.0, 1)
        rolled = add_roll_costs(df, cost)
        assert (rolled["cost"] - df["cost"]).sum() * 1e4 == pytest.approx(expected)
        assert (df["ret"] - rolled["ret"]).sum() * 1e4 == pytest.approx(expected)


def test_todays_row_is_dropped_until_the_market_has_closed():
    raw = pd.DataFrame({"x": [1, 2]}, index=pd.to_datetime(["2026-12-10", "2026-12-11"]))
    at = lambda t: pd.Timestamp(t, tz="Asia/Kolkata").tz_convert("UTC")
    assert len(drop_unfinished_day(raw, at("2026-12-11 11:00"))) == 1
    assert len(drop_unfinished_day(raw, at("2026-12-11 16:00"))) == 2
    assert len(drop_unfinished_day(raw, at("2026-12-12 09:00"))) == 2
