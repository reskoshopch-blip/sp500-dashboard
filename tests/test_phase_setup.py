import numpy as np
import pandas as pd

from src.crypto import phase_setup as pz


def _df(n=24 * 400, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-06-01", periods=n, freq="h", tz="UTC")
    c = 70000 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c,
                         "pos": 55 + np.cumsum(rng.normal(0, 0.4, n)).clip(-15, 15),
                         "ba_ratio": rng.uniform(-0.4, 0.5, n)}, index=idx)


def _phase(df):
    days = pd.date_range(df.index[0].tz_convert(None).normalize(), df.index[-1].tz_convert(None).normalize())
    return pd.Series(np.where(np.arange(len(days)) % 7 < 3, "akkumulation", "trend_ab"), index=days)


def test_phase_from_previous_day():
    df = _df()
    ph = _phase(df)
    d = pz.build(df, ph)
    t = d.index[500]
    prev = t.tz_convert(None).normalize() - pd.Timedelta(days=1)
    assert d.loc[t, "phase_prev"] == ph.loc[prev]


def test_setup_subset_of_pattern():
    d = pz.build(_df(), _phase(_df()))
    assert (d["sig_akku"] <= d["sig_muster"]).all()
    assert (d.loc[d["sig_akku"], "phase_prev"] == "akkumulation").all()


def test_stats():
    d = pz.build(_df(), _phase(_df()))
    t = pz.stats(d)
    assert len(t) == len(pz.VARIANTS) * len(pz.HOLDS)
