import pandas as pd

from src.crypto import accum_scalp as az
from src.crypto import forward as fw
from src.crypto import long_finder as lf


def test_hashes_frozen():
    assert fw.rule_hash(az.build, az.HOLDS) == az.FWD_HASH
    assert fw.rule_hash(lf.build, lf.SIGNALS, lf.COMBO) == lf.FWD_HASH


def test_summary_split():
    t = pd.DataFrame({"Signal": pd.to_datetime(["2026-11-01", "2026-12-09", "2026-12-10"], utc=True),
                      "netto": [0.01, 0.02, -0.01]})
    r = fw.summary("x", t)
    assert r["Backtest Trades"] == 1 and r["Forward Trades"] == 2
    assert abs(r["Forward Ø netto"] - 0.005) < 1e-12
    assert fw.summary("y", pd.DataFrame())["Forward Trades"] == 0
