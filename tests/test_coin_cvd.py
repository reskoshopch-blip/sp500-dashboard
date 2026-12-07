import numpy as np
import pandas as pd

from src.crypto import coin_cvd as cc


def _data(n=2000, coins=("BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "LINK", "AVAX"), informative=False, seed=1):
    ix = pd.date_range("2025-12-01", periods=n, freq="4h", tz="UTC")
    r = np.random.default_rng(seed)
    out = {}
    for c in coins:
        ret = r.normal(0, 0.01, n)
        w = r.normal(0, 1e6, n)
        if informative:                                   # Wale kaufen vor steigenden Kursen (zum Prüfen der Messung)
            ret = ret + pd.Series(w / 1e6 * 0.004).shift(1).fillna(0).to_numpy()
        px = 10 * np.exp(np.cumsum(ret))
        out[c] = pd.DataFrame({"open": np.r_[px[0], px[:-1]], "close": px, "quote_volume": 5e7, "w": w,
                               "r": r.normal(0, 1e6, n)}, index=ix)
    return out


def test_score_causal_and_ranking():
    d = _data()
    p = cc.panel(d, 7)
    t = p["score"].index[800]
    rk = cc.ranking(p, t)
    assert list(rk["Rang"]) == list(range(1, len(rk) + 1)) and rk["Score"].is_monotonic_decreasing
    d2 = {k: v.copy() for k, v in d.items()}
    d2["ETH"].iloc[900:, d2["ETH"].columns.get_loc("w")] = 9e9          # Zukunft ändern
    assert np.isclose(cc.panel(d2, 7)["score"].loc[t, "ETH"], p["score"].loc[t, "ETH"])


def test_forward_uses_next_open():
    p = cc.panel(_data(), 7)
    t = p["close"].index[500]
    f = cc.forward(p, t, 42)
    assert np.isclose(f["BTC"], p["close"]["BTC"].iloc[542] / p["open"]["BTC"].iloc[501] - 1)


def test_backtest_random_vs_informative():
    s_rand = cc.summary(cc.backtest(cc.panel(_data(), 1), 3, 1))
    s_info = cc.summary(cc.backtest(cc.panel(_data(informative=True), 1), 3, 1))
    assert s_info.loc[0, "Top − Alle"] > s_rand.loc[0, "Top − Alle"]
    assert s_info.loc[0, "Top − Alle"] > 0
