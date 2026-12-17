import numpy as np
import pandas as pd

from src.commodity import margin_risk as mr


def _px(n=1500, seed=4, shock_at=None):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n)
    sig = np.full(n, 0.012)
    if shock_at:
        sig[shock_at:shock_at + 15] = 0.05
    c = 1800 * np.exp(np.cumsum(rng.normal(0, sig)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, sig / 2)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, sig / 2)))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": rng.integers(1e5, 3e5, n)},
                        index=idx)


def _cot(idx, code="088691", seed=1):
    rng = np.random.default_rng(seed)
    w = pd.date_range(idx[0], idx[-1], freq="W-TUE")
    oi = 500000 + np.cumsum(rng.normal(0, 5000, len(w)))
    return pd.DataFrame({"date": w, "code": code, "oi": oi, "nc_long": oi * 0.4 + rng.normal(0, 8000, len(w)),
                         "nc_short": oi * 0.2})


def test_score_range_and_no_lookahead():
    px = _px()
    cot = _cot(px.index)
    d = mr.score(mr.features(px, cot=cot))
    s = d["score"].dropna()
    assert len(s) > 500 and s.between(0, 100).all()
    d2 = mr.score(mr.features(px.iloc[:1200], cot=cot[cot["date"] <= px.index[1199] - pd.Timedelta(days=3)]))
    pd.testing.assert_series_equal(d["score"].iloc[:1200], d2["score"], check_names=False)


def test_shock_raises_score():
    px = _px(shock_at=1300)
    d = mr.score(mr.features(px))
    assert d["score"].iloc[1305:1312].mean() > d["score"].iloc[1100:1250].mean() + 15
    assert mr.warnings(d.iloc[:1305]) != [] or d["s_vol"].iloc[1304] > 80


def test_margin_coverage_and_eval():
    px = _px(shock_at=1300)
    m = pd.DataFrame({"date": [px.index[0], px.index[1310]], "code": "GC", "initial": [9000, 12000],
                      "maintenance": [8000, 11000]})
    res = {"GC": mr.score(mr.features(px, margins=m, mult=100))}
    assert res["GC"]["s_margin"].notna().any()
    ev = mr.margin_events(m)
    assert list(ev["typ"]) == ["Erhöhung"]
    t = mr.evaluate(res, ev)
    assert set(t["Horizont"]) == {"5 Tage", "10 Tage", "20 Tage"} and (t["Basisrate"] > 0).all()
    es = mr.event_study(res, ev)
    assert len(es) == 1
    rk = mr.ranking(res)
    assert rk.iloc[0]["Stufe"] != "–"
