"""BTC Multi-Timeframe: Indikatoren, Walk-Forward, Gesamtbild und Seitenaufbau (ohne Netzwerk)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.crypto import mtf_prob as mp


def _df(n=1500, drift=0.0, seed=1, signal=False):
    rng = np.random.default_rng(seed)
    buy = rng.uniform(0.35, 0.65, n)
    ret = rng.normal(drift, 0.004, n)
    if signal:  # Käuferüberhang heute -> Anstieg in den nächsten Kerzen (lernbarer Zusammenhang)
        ret[1:] += (buy[:-1] - 0.5) * 0.02
    close = 60000 * np.exp(np.cumsum(ret))
    qv = rng.uniform(5e6, 2e7, n)
    return pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC"),
                         "open": np.r_[close[0], close[:-1]], "high": close * 1.002, "low": close * 0.998,
                         "close": close, "quote_volume": qv, "delta": (2 * buy - 1) * qv, "closed": True})


def test_features_no_lookahead():
    d = _df(400)
    a = mp.features(d)
    b = mp.features(d.iloc[:300])
    pd.testing.assert_frame_equal(a.iloc[:300][mp.FEATURES], b[mp.FEATURES])


def test_target_and_walk_forward_detects_signal():
    tf = mp.TFS["1h"]
    r = mp.analyze(_df(2000, signal=True), mp.TF("1h", "1 Std", 1, 1, "1 Std", 60, 200))
    assert r["eval"]["auc"] > 0.56 and r["eval"]["edge"]
    assert 0 <= r["prob"] <= 1
    assert tf.horizon == 24


def test_random_walk_has_no_edge():
    r = mp.analyze(_df(2000, seed=7), mp.TFS["1h"])
    assert r["eval"]["auc"] < 0.6
    assert {c["Zustand"] for c in r["checks"]} <= {"bullish", "bärisch", "neutral"}


def test_summary_pullback():
    def res(p):
        return {"prob": p}
    amp, txt = mp.summary({"5m": res(0.4), "15m": res(0.42), "1h": res(0.5), "4h": res(0.6), "1d": res(0.62)})
    assert amp == "neutral" and "Pullback" in txt
    assert mp.summary({"5m": res(0.6), "15m": res(0.6), "4h": res(0.6), "1d": res(0.6)})[0] == "bullish"
    assert mp.summary({"5m": res(0.4), "15m": res(0.4), "4h": res(0.4), "1d": res(0.4)})[0] == "bärisch"


def test_page_renders(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import src.crypto.mtf_prob as m
    monkeypatch.setattr(m, "load", lambda tf: _df(1200, seed=3))

    def app():
        import src.crypto.mtf_prob as m2
        import numpy as np2
        import pandas as pd2

        def fake(tf, n=1200):
            rng = np2.random.default_rng(3)
            close = 60000 * np2.exp(np2.cumsum(rng.normal(0, 0.004, n)))
            qv = rng.uniform(5e6, 2e7, n)
            return pd2.DataFrame({"ts": pd2.date_range("2026-01-01", periods=n, freq="1h", tz="UTC"),
                                  "open": close, "high": close * 1.002, "low": close * 0.998, "close": close,
                                  "quote_volume": qv, "delta": rng.uniform(-0.3, 0.3, n) * qv, "closed": True})
        m2.load = fake
        from src.pages import btc_mtf
        btc_mtf.page()

    at = AppTest.from_function(app, default_timeout=120).run()
    assert not at.exception, at.exception
    assert any("Gesamtbild" in (e.value or "") for e in list(at.success) + list(at.error) + list(at.warning))


def test_setups_no_edge_on_random_walk():
    flags = []
    for seed in range(15):
        d = mp.add_target(mp.features(_df(3000, seed=seed)), 24)
        stats = mp.setup_stats(d, 24)
        assert {x["key"] for x in stats} == set(mp.SETUPS)
        flags += [x["Vorteil"] for x in stats]
    assert sum(flags) / len(flags) < 0.08


def test_new_features_present():
    d = mp.features(_df(400))
    for c in ("stoch_rsi", "macd_h", "bb_pct", "vwap_d", "div_bear", "sweep_hi"):
        assert c in d and d[c].iloc[-50:].notna().all()


def test_signal_outcomes():
    full = mp.features(_df(1500, seed=4))
    past = full.iloc[:1300].reset_index(drop=True)
    out = mp.signal_outcomes(full, past, 24, 240)
    assert set(out.columns) >= {"Zeit", "Richtung", "Ergebnis", "Nach Horizont"}
    assert set(out["Ergebnis"]) <= {"✅", "❌", "⏳ offen"}


def test_momentum_regime_matches_pine_logic():
    # 25 ruhige Kerzen, dann eine grosse grüne Kerze (Wechsel auf grün), dann eine grosse rote (Wechsel auf rot)
    n = 30
    o = np.full(n, 100.0); c = o + 0.1; h = c + 0.2; l = o - 0.2
    c[24], h[24] = 103.0, 103.2          # grosse grüne Kerze: TR >> Schnitt, close>open, close>close[1]
    o[26], c[26], l[26] = 102.5, 98.0, 97.8  # grosse rote Kerze
    o[27:] = c[27:] = 98.0; h[27:] = 98.2; l[27:] = 97.8
    d = pd.DataFrame({"open": o, "high": h, "low": l, "close": c})
    reg, ch = mp.momentum_regime(d)
    assert reg.iloc[23] == 0 and ch.iloc[24] and reg.iloc[24] == 1 and reg.iloc[25] == 1
    assert ch.iloc[26] and reg.iloc[26] == -1 and not ch.iloc[27:].any()


def test_entry_model_setups_present():
    d = mp.features(_df(1500, seed=2))
    s = mp.setups(d)
    for k in ("long_umr", "short_umr", "long_entry", "short_entry"):
        assert k in s
    assert (s["long_entry"] <= s["long_umr"]).all()
