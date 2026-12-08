import numpy as np
import pandas as pd

from src.crypto import positioning as ps


def _df(n=96 * 120, seed=2):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    c = 60000 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999,
                         "close": c, "pos": 55 + np.cumsum(rng.normal(0, 0.3, n)).clip(-20, 20),
                         "acc": 60 + np.cumsum(rng.normal(0, 0.4, n)).clip(-25, 25)}, index=idx)


def test_long_pct_conversion():
    assert abs(ps._to_long_pct(pd.Series([0.55, 0.6]), "longAccount").iloc[0] - 55) < 1e-9
    assert abs(ps._to_long_pct(pd.Series([1.0, 1.5]), "longShortRatio").iloc[0] - 50) < 1e-9
    assert ps._to_long_pct(pd.Series([55.0, 60.0]), "longPct").iloc[0] == 55


def test_rules_exact():
    d = _df()
    b = ps.build(d)
    i = 500
    ret = (d["close"].iloc[i] / d["close"].iloc[i - 48] - 1) * 100
    p12 = d["pos"].iloc[i] - d["pos"].iloc[i - 48]
    assert b["sig_short_pos"].iloc[i] == bool(ret >= 1 and p12 <= -2)
    assert b["sig_flush"].iloc[i] == bool(ret <= -1 and p12 <= -2)


def test_no_lookahead():
    d = _df()
    a, b = ps.build(d), ps.build(d.iloc[:5000])
    cols = [f"sig_{k}" for k in ps.SETUPS] + ["ret12", "pos12", "acc12"]
    pd.testing.assert_frame_equal(a[cols].iloc[:5000], b[cols])


def test_stats_and_trades():
    b = ps.build(_df())
    t = ps.stats(b)
    assert len(t) == len(ps.SETUPS) and "Urteil" in t
    for k in ps.SETUPS:
        tr = ps.trades(b, k)
        if len(tr) > 1:   # eine Position je Setup, Abstand ≥ Haltedauer
            assert (tr["Einstieg"].iloc[1:].to_numpy() > tr["Ausstieg"].iloc[:-1].to_numpy()).all()
    s = ps.status(b)
    assert set(s["active"]) == set(ps.SETUPS)


def test_missing_accounts():
    b = ps.build(_df().drop(columns=["acc"]))
    assert not b["sig_long_acc"].any()
