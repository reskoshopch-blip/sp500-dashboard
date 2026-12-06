import numpy as np
import pandas as pd

from src.crypto import btc_ml as ml


def _data(n=1800, seed=2):
    ix = pd.date_range("2019-01-01", periods=n, freq="D")
    r = np.random.default_rng(seed)
    c = 8000 * np.exp(np.cumsum(r.normal(0.001, 0.03, n)))
    bt = pd.DataFrame({"close": c, "delta": r.normal(0, 1e7, n), "fg": r.uniform(5, 95, n),
                       "funding": r.normal(0.01, 0.01, n)}, index=ix)
    fin, fout = r.gamma(5, 4000, n), r.gamma(5, 4000, n)
    cm = pd.DataFrame({"PriceUSD": c, "FlowInExNtv": fin, "FlowOutExNtv": fout,
                       "SplyExNtv": 2.8e6 + np.cumsum(fin - fout)}, index=ix)
    return ml.features(cm, bt)


def test_target_uses_next_day_entry():
    d = _data()
    y = ml.target(d, 7)
    c = d["close"]
    assert y.iloc[100] == float(c.iloc[108] / c.iloc[101] - 1 > 0)
    assert y.iloc[-8:].isna().all()


def test_walk_forward_purges_and_random_is_coinflip():
    d = _data()
    pr = ml.walk_forward(d, 30, start="2019-01-01", first_test="2020-06-01")
    assert pr.index.min() >= pd.Timestamp("2020-06-01")
    auc = ml.scores(pr)["AUC"]
    assert 0.38 < auc < 0.62                           # Zufallsdaten → kein «Können»
    eq = ml.strategy(d, pr)
    assert {"ML-Modell", "Buy & Hold", "Trend (Kurs > 200-T.-Schnitt)"} <= set(eq.columns)


def test_walk_forward_finds_real_signal():
    d = _data()
    y = ml.target(d, 7)
    d["fg"] = y.fillna(0.5) * 50 + np.random.default_rng(3).normal(0, 10, len(d))   # Merkmal mit echter Info
    pr = ml.walk_forward(d, 7, ["fg"], start="2019-01-01", first_test="2020-06-01")
    assert ml.scores(pr)["AUC"] > 0.8
