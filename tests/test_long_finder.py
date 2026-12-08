import numpy as np
import pandas as pd

from src.crypto import long_finder as lf


def _df(n=6 * 730, seed=4):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    c = 80000 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c,
                         "vd_whale": rng.normal(0, 1e6, n), "fund": rng.normal(0.003, 0.006, n),
                         "glob": 60 + np.cumsum(rng.normal(0, 0.3, n)).clip(-15, 15),
                         "acc": 60 + np.cumsum(rng.normal(0, 0.6, n)).clip(-20, 20),
                         "mlr_pct": rng.uniform(0, 100, n).round(), "fg": rng.uniform(5, 90, n).round()}, index=idx)


def test_rules():
    d = lf.build(_df())
    i = 900
    r24 = d["close"].iloc[i] / d["close"].iloc[i - 6] - 1
    w24 = d["vd_whale"].iloc[i - 5:i + 1].sum()
    assert d["sig_cvd_div"].iloc[i] == bool(r24 <= -0.02 and w24 > 0)
    assert d["sig_fund_drop"].iloc[i] == bool(d["fund"].iloc[i] < 0 and r24 <= -0.03)
    assert d["sig_mlr_low"].iloc[i] == bool(d["mlr_pct"].iloc[i] <= 10)


def test_no_lookahead():
    df = _df()
    a, b = lf.build(df), lf.build(df.iloc[:2000])
    cols = [f"sig_{k}" for k in lf.SIGNALS] + ["score"]
    pd.testing.assert_frame_equal(a[cols].iloc[:2000], b[cols])


def test_score_and_combo():
    d = lf.build(_df())
    assert d["score"].between(0, len(lf.SIGNALS)).all()
    assert (d["sig_combo"] == (d["score"] >= 2)).all()


def test_stats_trades_status():
    d = lf.build(_df())
    t = lf.stats(d)
    assert len(t) == len(lf.SIGNALS) + 1 and "Urteil" in t
    tr = lf.trades(d, "cvd_div")
    if len(tr) > 1:
        assert (tr["Einstieg"].iloc[1:].to_numpy() > tr["Ausstieg"].iloc[:-1].to_numpy()).all()
    s = lf.status(d)
    assert all(s["available"].values()) and 0 <= s["score"] <= 6


def test_missing_sources():
    d = lf.build(_df().drop(columns=["glob", "fg", "vd_whale"]))
    assert not d["sig_crowd_short"].any() and not d["sig_fg_fund"].any() and not d["sig_cvd_div"].any()
    s = lf.status(d)
    assert not s["available"]["crowd_short"] and s["available"]["fund_drop"]


def test_htf():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2025-01-01", periods=730, freq="D", tz="UTC")
    c = 80000 * np.exp(np.cumsum(rng.normal(0, 0.03, 730)))
    df = pd.DataFrame({"open": np.r_[c[0], c[:-1]], "high": c * 1.02, "low": c * 0.98, "close": c,
                       "ba_ratio": rng.uniform(-0.8, 0.8, 730)}, index=idx)
    d = lf.build_htf(df)
    assert (d["htf_long"] == (df["ba_ratio"] > 0.6)).all()
    t = lf.htf_stats(d)
    assert len(t) == 8 and set(t["Richtung"]) == {"Long", "Short"}


def test_fetch_htf_series_index(monkeypatch):
    import src.crypto.btc_signal as bs
    from src.crypto import konsens as ks
    ix = pd.date_range("2025-01-01", periods=40, freq="D", tz="UTC")
    monkeypatch.setattr(bs, "fetch_klines", lambda *a, **k: pd.DataFrame(
        {"ts": ix, "open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(40.0) + 1}))
    monkeypatch.setattr(ks, "orderbook_inputs", lambda *a, **k: pd.DataFrame(
        {"ba_ratio": np.linspace(-1, 1, 40)}, index=ix + pd.Timedelta(hours=3)))
    d = lf.fetch_htf(40)
    assert d["ba_ratio"].notna().sum() == 40
