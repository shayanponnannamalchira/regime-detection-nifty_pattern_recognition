"""
Data loading.

Two sources:
  * load_real()      - NIFTY 50 index + constituents via yfinance (needs internet).
  * make_synthetic() - see synthetic.py; regime-switching data with KNOWN regimes,
                       used to unit-test that the pipeline can recover planted structure.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import Config
from .tickers import NIFTY50_YF


@dataclass
class MarketData:
    index_close: pd.Series          # NIFTY 50 level (price index, no dividends)
    stock_close: pd.DataFrame       # constituents, split/dividend adjusted
    stock_volume: pd.DataFrame      # constituents, shares traded
    source: str                     # "real" or "synthetic"
    true_regimes: pd.Series | None = None   # only for synthetic data
    coverage: pd.DataFrame | None = None    # per-ticker coverage report (real data)

    def truncate(self, end_pos: int) -> "MarketData":
        """Keep only the first `end_pos` rows. Used by the causality unit test."""
        idx = self.index_close.index[:end_pos]
        return MarketData(
            self.index_close.loc[idx], self.stock_close.loc[idx], self.stock_volume.loc[idx],
            self.source,
            None if self.true_regimes is None else self.true_regimes.loc[idx],
            self.coverage,
        )


# One-day NIFTY moves above 15% are almost always bad prints - except these, which really happened.
KNOWN_GENUINE_JUMPS = {
    "2009-05-18": "General-election result: NIFTY +17.7%, trading halted twice on upper circuit",
}


def _download(tickers: list[str], cfg: Config, retries: int = 3) -> pd.DataFrame:
    """
    yfinance batch download with per-ticker retries.
    Batch mode occasionally drops symbols (rate limits, sqlite cache lock), so anything that comes back
    empty is retried one at a time, with a short back-off.
    """
    import time

    import yfinance as yf  # imported lazily so the rest of the repo works offline

    kw = dict(start=cfg.start, end=cfg.end, auto_adjust=True, progress=False)
    raw = yf.download(tickers, group_by="column", threads=False, **kw)
    if raw is None or len(raw) == 0:
        raise RuntimeError("yfinance returned no data - check your internet connection.")
    close, volume = raw["Close"].copy(), raw["Volume"].copy()

    missing = [t for t in tickers if t not in close.columns or close[t].notna().sum() == 0]
    for attempt in range(retries):
        if not missing:
            break
        time.sleep(2 * (attempt + 1))
        still = []
        for t in missing:
            try:
                d = yf.download(t, **kw)
            except Exception:
                d = None
            if d is None or len(d) == 0:
                still.append(t)
                continue
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            close[t], volume[t] = d["Close"].reindex(close.index), d["Volume"].reindex(close.index)
        missing = still
    if missing:
        print(f"  WARNING: no data for {missing} after {retries} retries - skipped (reported in coverage).")
    return pd.concat({"Close": close, "Volume": volume}, axis=1)


def drop_unfinished_day(raw: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """
    During market hours Yahoo returns a row for today with the last traded price, not a close, and partial volume.
    Keep today's row only once the NSE close (15:30 IST) has passed, with 15 minutes of slack.
    """
    now = now.tz_convert("Asia/Kolkata")
    days = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
    if (now.hour, now.minute) >= (15, 45):
        return raw
    return raw[days < now.tz_localize(None).normalize()]


def load_real(cfg: Config, refresh: bool = False) -> MarketData:
    """Download (or load cached) prices for the index and its constituents."""
    import json
    from datetime import datetime

    cache = Path(cfg.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    f, meta_f = cache / "yf_raw.pkl", cache / "yf_meta.json"
    tickers = [cfg.index_ticker] + NIFTY50_YF

    if f.exists() and not refresh:
        raw = pd.read_pickle(f)
    else:
        print(f"  downloading {len(tickers)} symbols from Yahoo Finance ...", flush=True)
        raw = drop_unfinished_day(_download(tickers, cfg), pd.Timestamp.now(tz="UTC"))
        raw.to_pickle(f)
        meta_f.write_text(json.dumps({"downloaded_at": datetime.now().isoformat(timespec="seconds"),
                                      "start": cfg.start, "end": cfg.end, "tickers": tickers}, indent=2))

    close, volume = raw["Close"], raw["Volume"]
    if cfg.index_ticker not in close.columns:
        raise RuntimeError(f"{cfg.index_ticker} missing from download.")

    idx_close = close[cfg.index_ticker].dropna()
    idx_close = idx_close[idx_close > 0]
    idx_close = idx_close[~idx_close.index.duplicated(keep="last")].sort_index()
    idx_close.index = pd.DatetimeIndex(idx_close.index).tz_localize(None)
    idx_close.name = cfg.index_ticker
    jumps = idx_close.pct_change().abs()
    bad = [str(d.date()) for d in jumps[jumps > 0.15].index if str(d.date()) not in KNOWN_GENUINE_JUMPS]
    if bad:
        print("  WARNING: suspicious index jumps (>15%/day, not on the known-genuine list) on:", bad)

    close.index = pd.DatetimeIndex(close.index).tz_localize(None)
    volume.index = pd.DatetimeIndex(volume.index).tz_localize(None)
    stocks = close.drop(columns=[cfg.index_ticker], errors="ignore").reindex(idx_close.index)
    vols = volume.drop(columns=[cfg.index_ticker], errors="ignore").reindex(idx_close.index)

    # Coverage filter: keep only stocks with (almost) the whole history.
    # This is itself a survivorship filter - we report it rather than hide it.
    cov = stocks.notna().mean()
    first = stocks.apply(lambda s: s.first_valid_index())
    report = pd.DataFrame({"coverage": cov, "first_date": first})
    report["kept"] = report["coverage"] >= cfg.min_coverage
    report.index.name = "ticker"
    keep = report.index[report["kept"]]

    stocks = stocks[keep].ffill(limit=5)
    vols = vols.reindex(columns=keep).ffill(limit=5)
    vols = vols.where(vols > 0)  # zero volume = missing, not "no trading"

    return MarketData(idx_close, stocks, vols, "real", None, report)


def data_quality_report(data: MarketData) -> dict:
    """A few numbers that tell a reader whether the raw data can be trusted."""
    px = data.index_close
    r = px.pct_change().dropna()
    gaps = px.index.to_series().diff().dt.days
    return {
        "index_first_date": str(px.index[0].date()),
        "index_last_date": str(px.index[-1].date()),
        "index_trading_days": int(len(px)),
        "calendar_gaps_over_5_days": int((gaps > 5).sum()),
        "largest_up_day": f"{r.max():+.2%} on {r.idxmax().date()}",
        "largest_down_day": f"{r.min():+.2%} on {r.idxmin().date()}",
        "constituents_requested": int(len(data.coverage)) if data.coverage is not None else None,
        "constituents_kept": int(data.stock_close.shape[1]),
        "stock_price_missing_share": float(data.stock_close.isna().mean().mean()),
        "stock_volume_missing_share": float(data.stock_volume.isna().mean().mean()),
        "known_genuine_jumps": KNOWN_GENUINE_JUMPS,
    }
