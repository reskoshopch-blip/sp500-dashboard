import numpy as np
import pandas as pd

from src.crypto import accum_scalp as az


def _df(n=96 * 120, seed=6):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-06-01", periods=n, freq="15min", tz="UTC")
    c = 60000 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999, "close": c,
                         "pos": 55 + np.cumsum(rng.normal(0, 0.3, n)).clip(-15, 15),
                         "ba_ratio": rng.uniform(-0.3, 0.6, n)}, index=idx)


def test_rules():
    df = _df()
    d = az.build(df)
    i = 3000
    r4 = df["close"].iloc[i] / df["close"].iloc[i - 16] - 1
    ba = df["ba_ratio"].iloc[i - 15:i + 1].mean()
    assert d["sig_bids"].iloc[i] == bool(r4 <= -0.007 and ba >= 0.15)
    assert (d["sig_beide"] <= (d["sig_bids"] | d["sig_wale"])).all()
    assert (d["sig_bids_r"] <= d["sig_bids"]).all() and (d["sig_bids_r"] <= d["ruhig"]).all()


def test_no_lookahead():
    df = _df()
    a, b = az.build(df), az.build(df.iloc[:6000])
    cols = [f"sig_{k}{x}" for k in az.SETUPS for x in ("", "_r")]
    pd.testing.assert_frame_equal(a[cols].iloc[:6000], b[cols])


def test_stats_status():
    d = az.build(_df())
    t = az.stats(d)
    assert len(t) == 2 * len(az.SETUPS) * len(az.HOLDS) and "Ø brutto" in t
    assert set(az.status(d)["active"]) == set(az.SETUPS)
