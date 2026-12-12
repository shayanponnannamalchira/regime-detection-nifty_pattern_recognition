#!/usr/bin/env python
"""
What regime is NIFTY 50 in right now?

    python nowcast.py              # uses the cached download (data_cache/)
    python nowcast.py --refresh    # pulls the latest closes from Yahoo Finance first

Fits every method on all history up to the latest close and prints each one's call for today,
the HMM's filtered probabilities and its 21-day-ahead outlook. Writes results/real/nowcast.json.
Takes ~1 minute (the autoencoder dominates; --no-ae makes it a few seconds).
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
warnings.filterwarnings("ignore")

from regimes.config import Config  # noqa: E402
from regimes.data import load_real  # noqa: E402
from regimes.features import compute_features  # noqa: E402
from regimes.models import BASELINE_METHODS, MAIN_METHODS  # noqa: E402
from regimes.nowcast import nowcast, nowcast_markdown  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download prices before nowcasting")
    ap.add_argument("--no-ae", action="store_true", help="skip the autoencoder (much faster)")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--out", default="results/real")
    args = ap.parse_args()

    cfg = Config()
    k = args.k or cfg.n_regimes
    methods = tuple(m for m in MAIN_METHODS if not (args.no_ae and m == "AE")) + BASELINE_METHODS
    data = load_real(cfg, refresh=args.refresh)
    X = compute_features(data, cfg)
    nc = nowcast(X, data.index_close, cfg, k, methods)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "nowcast.json").write_text(json.dumps(nc, indent=2))
    print(nowcast_markdown(nc))


if __name__ == "__main__":
    main()
