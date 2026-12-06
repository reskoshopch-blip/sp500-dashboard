import httpx
import numpy as np
import pandas as pd

from src.crypto import hyblock_api as hb
from src.crypto import konsens as ks


def _inputs(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    d = pd.DataFrame({"oi_delta": rng.normal(0, 1e7, n), "vol_delta": rng.normal(0, 5e7, n),
                      "liq_long": rng.exponential(1e5, n), "liq_short": rng.exponential(1e5, n)}, index=idx)
    for i in (900, 1200):                     # zwei Kapitulationen einbauen
        d.iloc[i] = [-9e7, -4e8, 5e7, 0]
    return d


def test_kapitulation_signals():
    d = ks.kapitulation(_inputs())
    assert d["sig_long"].iloc[900] and d["sig_long"].iloc[1200]
    assert d["sig_long"].sum() <= 10


def test_evaluate_and_vote():
    d = ks.kapitulation(_inputs())
    c = pd.Series(60000 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.003, len(d)))), index=d.index)
    rows = ks.evaluate(d["sig_long"], c, c * 1.002, c * 0.998)
    assert rows[0]["Signale"] == 2
    assert ks.vote([1, 1, 1, -1, -1], "A") == "bullish" and ks.vote([1, 1, -1, -1, -1], "A") == "bärisch"
    assert ks.vote([1, 1, 1, -1, -1], "B") == "neutral" and ks.vote([1, None, 1, 1, 1], "A").startswith("unvoll")


def test_hyblock_inputs_paging(monkeypatch):
    now = 1_796_000_000
    def handler(req):
        p = req.url.path.split("/")[-1]; q = dict(req.url.params)
        st, en = int(q["startTime"]), int(q["endTime"])
        ts = list(range(st - st % 3600 + 3600, min(en, now), 3600))[:1000]
        if p == "openInterestDelta":
            return httpx.Response(404)
        if p == "openInterest":
            return httpx.Response(200, json={"data": [{"openDate": t, "close": 1e9 + t % 7 * 1e6} for t in ts]})
        if p == "volumeDelta":
            return httpx.Response(200, json={"data": [{"openDate": t, "volumeDelta": 1.0} for t in ts]})
        if p == "liquidation":
            return httpx.Response(200, json={"data": [{"openDate": t, "longLiquidation": 2.0, "shortLiquidation": 3.0} for t in ts]})
        return httpx.Response(404)
    orig = hb.Hyblock.__init__
    monkeypatch.setattr(hb.Hyblock, "__init__", lambda self, key=None, transport=None, timeout=12: orig(self, "k", httpx.MockTransport(handler)))
    d = ks.hyblock_inputs("1h", bars=300, end=now)
    assert {"oi_delta", "vol_delta", "liq_long", "liq_short"} <= set(d.columns)
    assert len(d) > 900


def test_orderbuch_signals():
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
    d = ks.orderbuch(pd.DataFrame({"ba_ratio": [0.5, 0.1, -0.5, 0.4, -0.41]}, index=idx))
    assert d["sig_long"].tolist() == [True, False, False, False, False]
    assert d["sig_short"].tolist() == [False, False, True, False, True]


def test_orderbook_inputs_optional_panels(monkeypatch):
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")

    def fake(h, path, tf, start, end, **p):
        if path == "bidAskRatio":
            assert p["exchange"] == "binance_spot" and p["depth"] == "0,2"
            return pd.DataFrame({"bidAskRatio": [0.5, -0.2, 0.1]}, index=idx)
        if path == "botTracker":
            raise RuntimeError("nicht im Plan")
        return pd.DataFrame({"max": [100, 150, 90]}, index=idx)
    monkeypatch.setattr(ks, "_paged", fake)
    monkeypatch.setattr(ks.hb.Hyblock, "close", lambda self: None)
    d = ks.orderbook_inputs("1h", 3, key="x", end=1_800_000_000)
    assert list(d.columns) == ["ba_ratio", "slippage"]


def _cvd_frame(n=200):
    import numpy as np
    import pandas as pd
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"vd_all": np.zeros(n), "vd_whale": np.zeros(n), "vd_retail": np.zeros(n)}, index=idx)


def test_cvd_divergenz_bull_and_bear():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    df = _cvd_frame()
    close = pd.Series(100.0, index=df.index)
    close.iloc[100:124] = np.linspace(100, 96, 24)      # −4 % in 24 h
    close.iloc[124:] = 96
    df.loc[df.index[100:124], "vd_whale"] = 5.0          # Wale kaufen dabei
    close.iloc[150:174] = np.linspace(96, 100, 24)       # +4 %
    close.iloc[174:] = 100
    df.loc[df.index[150:174], "vd_whale"] = -5.0         # Wale verkaufen
    d = ks.cvd_divergenz(df, close, close, close)
    assert d["sig_long"].iloc[120:124].any() and not d["sig_long"].iloc[:100].any()
    assert d["sig_short"].iloc[170:174].any() and not d["sig_short"].iloc[:150].any()
    # Anchored CVD startet täglich neu
    a = ks.anchored(pd.Series(1.0, index=df.index))
    assert a.iloc[0] == 1 and a.iloc[23] == 24 and a.iloc[24] == 1


def test_cvd_divergenz_whale_vs_retail_and_fallback():
    import pandas as pd
    from src.crypto import konsens as ks
    df = _cvd_frame(60)
    df["vd_whale"], df["vd_retail"] = 1.0, -1.0
    close = pd.Series(100.0, index=df.index)
    d = ks.cvd_divergenz(df, close, close, close)
    assert d["wr_long"].iloc[-1] and not d["wr_short"].iloc[-1]
    d2 = ks.cvd_divergenz(df[["vd_all"]], close, close, close)     # ohne Grössen-Buckets
    assert "wr_long" not in d2 and "sig_long" in d2


def test_cvd_inputs_buckets_and_fallback(monkeypatch):
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    monkeypatch.setattr(ks.hb.Hyblock, "close", lambda self: None)
    seen = []

    def ok(h, path, tf, s, e, **p):
        seen.append((p["exchange"], p["bucket"]))
        return pd.DataFrame({"volumeDelta": [1, 2, 3]}, index=idx)
    monkeypatch.setattr(ks, "_paged", ok)
    d = ks.cvd_inputs("1h", 3, key="x", end=1_800_000_000)
    assert ("binance_perp_stable", "1,2,3") in seen and ("binance_perp_stable", "5,6") in seen
    assert set(d.columns) == {"vd_all", "vd_retail", "vd_whale", "vd_spot"} and not d.attrs["fallback"]

    def bad_buckets(h, path, tf, s, e, **p):
        if p["bucket"] != "all":
            raise RuntimeError("422")
        return pd.DataFrame({"volumeDelta": [1, 2, 3]}, index=idx)
    monkeypatch.setattr(ks, "_paged", bad_buckets)
    d = ks.cvd_inputs("1h", 3, key="x", end=1_800_000_000)
    assert list(d.columns) == ["vd_all", "vd_spot"] and d.attrs["fallback"]


def test_orderbuch_tag_thresholds():
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC")
    d = ks.orderbuch_tag(pd.DataFrame({"ba_ratio": [0.7, 0.5, 0.0, -0.3, -0.5]}, index=idx))
    assert d["strong_long"].tolist() == [True, False, False, False, False]
    assert d["sig_long"].tolist() == [True, True, False, False, False]
    assert d["abs_short"].tolist() == [False, False, False, True, True]
    assert not d["sig_short"].any()          # Perzentil braucht Geschichte
    assert d["strong_short"].tolist() == [False, False, False, False, True]


def test_orderbook_inputs_depth_no_extras(monkeypatch):
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
    calls = []

    def fake(h, path, tf, start, end, **p):
        calls.append((path, p.get("depth")))
        return pd.DataFrame({"bidAskRatio": [0.5, -0.2, 0.1]}, index=idx)
    monkeypatch.setattr(ks, "_paged", fake)
    monkeypatch.setattr(ks.hb.Hyblock, "close", lambda self: None)
    d = ks.orderbook_inputs("1d", 3, key="x", end=1_800_000_000, depth="0,10", extras=False)
    assert calls == [("bidAskRatio", "0,10")] and list(d.columns) == ["ba_ratio"]


def test_liqlevels_delta_and_signals(monkeypatch):
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=900, freq="h", tz="UTC")
    calls = []

    def fake(h, path, tf, s, e, **p):
        calls.append(path)
        if path in ("liqLevelsSize", "liquidationLevelsSize", "liqLevelSize", "liqLevelsCount"):
            raise RuntimeError("404")
        if path == "liquidationLevelSize":
            v = np.sin(np.arange(900) / 20)
            return pd.DataFrame({"longSize": 1 + v, "shortSize": 1 - v}, index=idx)
        return pd.DataFrame({"delta": np.arange(900) % 7 - 3}, index=idx)
    monkeypatch.setattr(ks, "_paged", fake)
    monkeypatch.setattr(ks, "_catalog_paths", lambda h, kind: [])
    monkeypatch.setattr(ks.hb.Hyblock, "close", lambda self: None)
    d = ks.liqlevel_inputs("1h", 100, key="x", end=1_800_000_000)
    assert list(d.columns) == ["size_delta", "count_delta"]
    assert d.attrs["info"]["liquidationLevelSize"] == "ok"
    assert np.allclose(d["size_delta"].values, 2 * np.sin(np.arange(900) / 20))
    s = ks.liqlevels(d)
    assert s["sig_short"].any() and s["sig_long"].any()
    assert not (s["sig_short"] & s["sig_long"]).any()


def test_paged_clamps_history():
    import time
    from src.crypto import konsens as ks
    seen = []

    class H:
        def get(self, path, **p):
            seen.append(p["startTime"])
            return {"data": []}
    now = int(time.time())
    ks._paged(H(), "bidAskRatio", "1d", now - 2000 * 86400, now)
    assert min(seen) >= now - ks.MAX_HISTORY_DAYS * 86400 - 5


def test_catalog_discovery():
    from src.crypto import konsens as ks

    class H:
        def get(self, path, **p):
            return {"data": [{"name": "liquidationHeatmap"}, {"path": "/v2/liqLevelsSizeX"}, {"name": "liqLevelsCountX"}]}
    assert ks._catalog_paths(H(), "size") == ["liqLevelsSizeX"]
    assert ks._catalog_paths(H(), "count") == ["liqLevelsCountX"]


def test_konsens_score_needs_two_models():
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC")
    z = pd.Series(False, index=idx)
    base = pd.DataFrame({"close": 100.0, "high": 101.0, "low": 99.0}, index=idx)
    mk = lambda: base.assign(sig_long=z.copy(), sig_short=z.copy())
    cvd, liq, ob = mk(), mk(), mk()
    cvd.loc[idx[10], "sig_long"] = True                       # +2 für 24 h – allein kein Konsens
    ob.loc[idx[12], "sig_long"] = True                        # +1 für 4 h → zusammen +3, 2 Modelle
    liq.loc[idx[50], "sig_short"] = True                      # −1 allein: nie Konsens
    cvd.loc[idx[60], "sig_short"] = True                      # −2 dazu → −3, 2 Modelle
    d = ks.konsens_score({"cvd_div_1h": cvd, "liqlevels_1h": liq, "orderbuch_1h": ob})
    assert d.loc[idx[10], "score"] == 2 and not d.loc[idx[10], "kons_long"]
    assert d.loc[idx[12], "kons_long"] and d.loc[idx[15], "kons_long"] and not d.loc[idx[16], "kons_long"]
    assert d.loc[idx[55], "score"] == -1 and not d.loc[idx[55], "kons_short"]
    assert d.loc[idx[60], "kons_short"] and d.loc[idx[73], "kons_short"] and not d.loc[idx[74], "kons_short"]
    assert ks.konsens_score({}).empty


def test_kapitulation_needs_price_drop():
    import pandas as pd
    from src.crypto import konsens as ks
    inp = _inputs(1500)
    d0 = ks.kapitulation(inp)
    assert d0["sig_long"].any()
    flat = inp.assign(close=100.0)
    assert not ks.kapitulation(flat)["sig_long"].any()           # kein Rückgang → kein Signal
    first = d0.index[d0["sig_long"]][0]
    c = pd.Series(100.0, index=inp.index)
    c[c.index >= first] = 98.0                                   # −2 % genau beim Signal
    assert ks.kapitulation(inp.assign(close=c)).loc[first, "sig_long"]


def test_konsens_liq_counts_only_phase_start():
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=200, freq="h", tz="UTC")
    base = pd.DataFrame({"close": 100.0, "high": 101.0, "low": 99.0}, index=idx)
    liq = base.assign(sig_long=False, sig_short=False)
    liq.loc[idx[10:150], "sig_short"] = True                     # 140 Std. dauerhaft überlongt
    d = ks.konsens_score({"liqlevels_1h": liq})
    assert d.loc[idx[20], "score"] == -1 and d.loc[idx[33], "score"] == -1 and d.loc[idx[34], "score"] == 0


def test_umr_model_signals_on_change():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    n = 120
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    c = np.full(n, 100.0)
    o = c.copy()
    c[60], o[60] = 105.0, 100.0           # grosse grüne Kerze → Regime grün
    c[61:], o[61:] = 105.0, 105.0
    c[90], o[90] = 99.0, 105.0            # grosse rote Kerze → Regime rot
    c[91:], o[91:] = 99.0, 99.0
    px = pd.DataFrame({"open": o, "close": c, "high": np.maximum(o, c) + 0.1, "low": np.minimum(o, c) - 0.1}, index=idx)
    d = ks.umr(px)
    assert d["sig_long"].iloc[60] and d["sig_short"].iloc[90]
    assert d["sig_long"].sum() == 1 and d["sig_short"].sum() == 1
    assert "umr_1h" in ks.WEIGHTS


def test_cvd_rsi_divergence_variant_d():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    n = 120
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"vd_all": rng.normal(0, 1, n), "vd_whale": rng.normal(0, 1, n),
                       "vd_spot": rng.normal(0, 1, n)}, index=idx)
    df.iloc[80:100, df.columns.get_loc("vd_spot")] = 5.0      # Spot kauft stark
    df.iloc[80:100, df.columns.get_loc("vd_all")] = -20.0     # Perps verkaufen viel stärker → Gesamt fällt
    close = pd.Series(100.0, index=idx)
    d = ks.cvd_divergenz(df, close, close, close)
    assert d["rd_short"].iloc[85:100].any() and not d["rd_long"].iloc[85:100].any()
    assert d["rsi_spot"].iloc[95] > 70 and d["rsi_all"].iloc[95] < 30


def test_cvd_rsi_variant_e_size_buckets():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    n = 120
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"vd_all": rng.normal(0, 1, n), "vd_whale": rng.normal(0, 1, n),
                       "vd_retail": rng.normal(0, 1, n)}, index=idx)
    df.iloc[80:100, df.columns.get_loc("vd_retail")] = -5.0    # Kleine verkaufen
    df.iloc[80:100, df.columns.get_loc("vd_whale")] = 5.0      # Wale kaufen
    close = pd.Series(100.0, index=idx)
    d = ks.cvd_divergenz(df, close, close, close)
    assert d["re_short"].iloc[85:100].any() and not d["re_long"].iloc[85:100].any()   # Kleine tief, Wale hoch → Short


def test_model6_short_only_and_common_period():
    import pandas as pd
    from src.crypto import konsens as ks
    assert ks.SLOTS["1h"] == 9 and len(ks.models_for("1h")) == 8          # Heatmap am 06.12.2026 entfernt
    assert len(ks.models_for("4h")) == 4
    idx = pd.date_range("2026-01-01", periods=50, freq="h", tz="UTC")
    base = pd.DataFrame({"close": 100.0, "high": 101.0, "low": 99.0}, index=idx)
    m6 = base.assign(sig_long=False, sig_short=False)
    m6.loc[idx[10:30], "sig_short"] = True
    m6.loc[idx[40], "sig_long"] = True
    d = ks.konsens_score({"cvdrsi_1h": m6})
    assert d.loc[idx[10], "score"] == -1 and d.loc[idx[22], "score"] == 0 and d.loc[idx[40], "score"] == 0
    assert ks.WEIGHTS["cvdrsi_1h"][0] == 0
    # gemeinsamer Zeitraum: ein Modell mit längerer Historie verlängert den Konsens nicht
    long_idx = pd.date_range("2025-12-01", periods=1000, freq="h", tz="UTC")
    cvd = pd.DataFrame({"close": 100.0, "high": 101.0, "low": 99.0, "sig_long": False, "sig_short": False},
                       index=long_idx)
    d = ks.konsens_score({"cvd_div_1h": cvd, "orderbuch_1h": base.assign(sig_long=False, sig_short=False)})
    assert d.index.min() == idx[0] and d.index.max() == idx[-1]


def test_boden_zone_and_daily_konsens():
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=60, freq="D", tz="UTC")
    bt = pd.DataFrame({"close": 100.0, "boden": False, "boden_stark": False, "top_gier": False, "fg": 50.0}, index=idx)
    bt.loc[idx[10], "boden"] = True
    b = ks.boden_zone(bt)
    assert b["sig_long"].sum() == 1 and not b["sig_short"].any()
    ob = pd.DataFrame({"close": 100.0, "high": 101.0, "low": 99.0, "sig_long": False, "sig_short": False}, index=idx)
    ob.loc[idx[20], "sig_long"] = True
    d = ks.konsens_score({"boden_1d": b, "orderbuch_1d": ob})
    assert d.loc[idx[20], "kons_long"] and d.loc[idx[33], "kons_long"] and not d.loc[idx[34], "kons_long"]
    assert not d.loc[idx[15], "kons_long"]          # Boden allein reicht nicht
    assert len(ks.models_for("1d")) == 2


def test_trend_heatmap_and_daily_orderbook():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    # Trend: steigend → +1, nur aus abgeschlossenen Tagen
    days = pd.date_range("2025-01-01", periods=400, freq="D", tz="UTC")
    daily = pd.DataFrame({"close": np.linspace(30000, 90000, 400)}, index=days)
    hrs = pd.date_range(days[-50], periods=24 * 49, freq="h")
    px = pd.DataFrame({"open": 95000.0, "high": 95500.0, "low": 94500.0, "close": 95000.0}, index=hrs)
    t = ks.langfrist_trend(px, daily)
    assert (t["trend"].iloc[-10:] == 1).all() and t["sig_long"].iloc[-1]
    assert t["ema"].iloc[0] == daily["close"].ewm(span=ks.TREND_SPAN, adjust=False,
                                                  min_periods=ks.TREND_SPAN // 2).mean().iloc[-51]
    px2 = px.assign(close=20000.0, high=20100.0, low=19900.0, open=20000.0)
    assert (ks.langfrist_trend(px2, daily)["trend"] == -1).all()
    # Heatmap: Levels bleiben bis der Kurs hindurchläuft
    n = 600
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    c = np.full(n, 100.0)
    hp = pd.DataFrame({"open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "quote_volume": 1.0}, index=idx)
    h = ks.liq_heatmap(hp, near=0.05)
    assert h["frame"]["liq_above"].iloc[-1] > 0 and h["frame"]["liq_below"].iloc[-1] > 0
    hp2 = hp.copy()
    hp2.iloc[-1, hp2.columns.get_loc("low")] = 50.0          # Absturz holt alle Long-Levels ab
    h2 = ks.liq_heatmap(hp2)
    assert h2["long"][:, -1].sum() == 0 and h2["short"][:, -1].sum() > 0
    sig = ks.heatmap_signal(h["frame"])
    assert not sig["sig_long"].iloc[:240].any()
    # Tages-Orderbuch: dauernd negative Ratio → kein Short, nur ungewöhnlich tiefe Werte
    di = pd.date_range("2024-01-01", periods=300, freq="D", tz="UTC")
    r = pd.Series(-0.3, index=di)
    r.iloc[250] = -0.6
    ob = ks.orderbuch_tag(pd.DataFrame({"ba_ratio": r}))
    assert ob["abs_short"].sum() == 300 and ob["sig_short"].sum() == 1 and ob["sig_short"].iloc[250]


def test_bodentop_hourly_uses_previous_day_and_fills_forward():
    import pandas as pd
    from src.crypto import konsens as ks
    days = pd.date_range("2026-11-20", periods=10, freq="D", tz="UTC")
    bt = pd.DataFrame({"boden_score": [1, 1, 1, 4, 4, 4, 1, 1, 4, 4], "top_hitze": 1, "close": 60000.0}, index=days)
    hrs = pd.date_range("2026-11-20", periods=24 * 14, freq="h", tz="UTC")
    px = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=hrs)
    d = ks.bodentop_hourly(px, bt)
    assert not d.loc["2026-11-23 05:00", "sig_long"]        # Tag mit Score 4 zählt erst ab dem Folgetag
    assert d.loc["2026-11-24 05:00", "sig_long"]
    assert d["sig_long"].iloc[-1] and d["stale_days"].iloc[-1] > 0   # nach Tabellenende weitergetragen
    k = ks.konsens_score({"bodentop_1h": d, "liqheat_1h": px.assign(sig_long=False, sig_short=False)})
    assert k.index.max() == hrs[-1] and k["score"].iloc[-1] == 2


def test_bodentop_top_counts_minus_one():
    import pandas as pd
    from src.crypto import konsens as ks
    days = pd.date_range("2026-11-20", periods=5, freq="D", tz="UTC")
    bt = pd.DataFrame({"boden_score": 1, "top_hitze": [1, 5, 5, 5, 5], "close": 60000.0}, index=days)
    hrs = pd.date_range("2026-11-20", periods=24 * 6, freq="h", tz="UTC")
    px = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=hrs)
    d = ks.bodentop_hourly(px, bt)
    assert not d.loc["2026-11-21 05:00", "sig_short"] and d.loc["2026-11-22 05:00", "sig_short"]
    k = ks.konsens_score({"bodentop_1h": d, "liqheat_1h": px.assign(sig_long=False, sig_short=False)})
    assert k["score"].iloc[-1] == -1


def test_long_filter_waits_for_price_confirmation():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=60, freq="h", tz="UTC")
    c = np.r_[np.linspace(100, 80, 30), np.linspace(80, 90, 30)]          # fällt, dann Erholung
    base = pd.DataFrame({"open": c, "high": c + 0.2, "low": c - 0.2, "close": c}, index=idx)
    a = base.assign(sig_long=True, sig_short=False)                          # Dauer-Long (+2)
    b = base.assign(sig_long=True, sig_short=False)
    raw = ks.konsens_score({"bodentop_1h": a, "cvd_div_1h": b})
    f = ks.konsens_score({"bodentop_1h": a, "cvd_div_1h": b}, long_threshold=4, confirm_long=True)
    assert raw["kons_long"].iloc[5]                      # ohne Filter: Long mitten im Fall
    assert not f["kons_long"].iloc[:30].any()            # mit Filter: nicht während neuer Tiefs
    assert f["kons_long"].iloc[40:].all()                # nach der Wende schon
    k = ks.konsens_score({"bodentop_1h": a, "liqheat_1h": base.assign(sig_long=True, sig_short=False)},
                         long_threshold=4, confirm_long=True)
    assert not k["kons_long"].any()                      # +3 reicht mit Filter nicht mehr


def test_flush_and_market_order_parsing():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    n = 900
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    c = np.full(n, 100.0)
    c[-5:] = 95.0                                                  # −5 % am Ende
    df = pd.DataFrame({"liq_long": rng.uniform(0, 1, n), "mo_total": rng.uniform(0, 1, n), "close": c}, index=idx)
    df.iloc[-1, :2] = [50.0, 50.0]                                # extreme Liqs + Orders
    d = ks.flush(df)
    assert d["sig_long"].iloc[-1] and d["sig_long"].sum() == 1

    class H:
        def get(self, path, **p):
            if path != "marketOrderCount":
                raise RuntimeError("404")
            return {"data": [{"openDate": 1_767_225_600 + i * 3600, "buyCount": 2, "sellCount": 3} for i in range(5)]}
    s = ks.market_orders(H(), "1h", 1_767_225_600, 1_767_225_600 + 5 * 3600)
    assert s is not None and (s == 5).all() and "marketOrderCount" in ks.market_orders.last_info


def test_safe_trades():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    n = 900
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    c = np.full(n, 100.0)
    c[500:] = 96.0                      # −4 % → Long A
    c[700:] = 99.0                      # +3,1 % → Short B (ohne Liq-Daten)
    px = pd.DataFrame({"open": c, "high": c, "low": c, "close": c}, index=idx)
    w = np.where((np.arange(n) >= 480) & (np.arange(n) < 520), 1e6, -1e6)
    d = ks.safe_trades(pd.DataFrame({"vd_whale": w}, index=idx), px)
    assert d["safe_long_a"].iloc[500] and not d["safe_long_b"].iloc[500]
    assert d["safe_short_b"].iloc[700] and not d["safe_short_a"].any()


def test_safe_short_c_overlong():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    n = 900
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    c = np.full(n, 100.0)
    c[800:] = 102.5                                   # +2,5 %
    px = pd.DataFrame({"open": c, "high": c, "low": c, "close": c}, index=idx)
    liq = pd.DataFrame({"size_delta": np.r_[np.random.default_rng(1).normal(0, 1, 799), np.full(101, 9.0)]}, index=idx)
    d = ks.safe_trades(pd.DataFrame({"vd_whale": 1e6}, index=idx), px, liq)   # Wale kaufen mit
    assert d["safe_short_c"].iloc[800] and not d["safe_short_a"].any() and not d["safe_short_b"].any()


def test_safe_trades_boden_top_zones():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    n = 900
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    c = np.full(n, 100.0)
    px = pd.DataFrame({"open": c, "high": c, "low": c, "close": c}, index=idx)
    days = pd.date_range("2025-12-01", periods=70, freq="D", tz="UTC")
    bt = pd.DataFrame({"boden_score": 1, "top_hitze": 1, "close": 1.0}, index=days)
    bt.loc["2026-01-10", "boden_score"] = 5
    bt.loc["2026-01-20", "top_hitze"] = 5
    d = ks.safe_trades(pd.DataFrame({"vd_whale": 1.0}, index=idx), px, None, bt)
    assert d.loc["2026-01-11 03:00", "safe_boden"] and not d.loc["2026-01-10 03:00", "safe_boden"]
    assert d.loc["2026-01-21 03:00", "safe_top"]
    assert len(ks.SAFE) == 7


def test_signals_4h():
    import numpy as np
    import pandas as pd
    from src.crypto import konsens as ks
    idx = pd.date_range("2026-01-01", periods=10, freq="4h", tz="UTC")
    d = pd.DataFrame({"close": 1.0, "p2p": [0, 3, 0, 0, 0, 0, 0, 0, 0, 0], "funding": -0.02,
                      "count_delta": [0, 60, 60, 0, 0, -100, -100, 0, 0, 0],
                      "ba510": [0.7, -0.5, 0, 0, 0, 0, 0, 0, 0, 0]}, index=idx)
    assert ks.signals_4h("p2p_4h", d)["sig_long"].tolist()[:2] == [False, True]
    assert ks.signals_4h("funding_4h", d)["sig_long"].all()
    lc = ks.signals_4h("liqcount_4h", d)
    assert lc["sig_short"].iloc[2] and lc["sig_long"].iloc[6]           # Summe 120 → Short, −80 → Long
    ob = ks.signals_4h("ob510_4h", d)
    assert ob["sig_short"].iloc[1] and not ob["sig_long"].any() and ob["info_long"].iloc[0]
    k = ks.konsens_score({"p2p_4h": ks.signals_4h("p2p_4h", d), "funding_4h": ks.signals_4h("funding_4h", d)},
                         threshold=ks.THRESHOLD_4H)
    assert k["kons_long"].iloc[1]


def test_p2p_param_sets_and_paged_override():
    from src.crypto import konsens as ks

    class H:
        calls = []
        def endpoint_info(self, path):
            return {"parameters": [{"name": "stablecoin", "allowedValues": ["usdt", "usdc"]}]}
        def allowed(self, path, n):
            return ["usdt", "usdc"] if n == "stablecoin" else []
        def get(self, path, **p):
            H.calls.append(p)
            return {"data": []}
    sets = ks._p2p_param_sets(H(), "stablecoinPremiumP2P")
    assert sets[0] == {"coin": None} and {"stablecoin": "usdc"} in sets
    ks._paged(H(), "x", "4h", 1_767_225_600, 1_767_225_600 + 3600 * 8, coin=None, stablecoin="usdc")
    assert "coin" not in H.calls[-1] and H.calls[-1]["stablecoin"] == "usdc"


def test_first_num_partial_match():
    import pandas as pd
    from src.crypto import konsens as ks
    d = pd.DataFrame({"usdtPremium": [1.0], "usdcPremium": [2.5]})
    assert ks._first_num(d, ("usdc", "premium")).iloc[0] == 2.5


def test_replay_end_is_blocked_for_cache():
    import pandas as pd
    import src.pages.btc_konsens as P
    a = P._rp_end(pd.Timestamp("2026-08-03 05:00", tz="UTC"))
    b = P._rp_end(pd.Timestamp("2026-08-05 17:00", tz="UTC"))
    assert a == b                                            # gleicher Block → gleicher Cache
    assert a >= pd.Timestamp("2026-08-05 17:00", tz="UTC").timestamp() + 72 * 3600
    assert P._rp_end(pd.Timestamp.now(tz="UTC")) <= pd.Timestamp.now(tz="UTC").timestamp()


# ── Audit ──
def _px(n=2000, seed=1, freq="1h"):
    ix = pd.date_range("2026-01-01", periods=n, freq=freq, tz="UTC")
    c = 50000 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.004, n)))
    return pd.DataFrame({"open": np.r_[c[0], c[:-1]], "high": c * 1.002, "low": c * 0.998, "close": c}, index=ix)


def test_audit_trades_next_bar_entry_no_overlap_and_costs():
    from src.crypto import audit as au
    px = _px(200)
    sig = pd.Series(False, index=px.index)
    sig.iloc[[10, 11, 12, 20, 60]] = True          # 10–12 eine Episode, 20 fällt in offene Position
    tr = au.trades(sig, px, "Long", 24, fee=0.001, slip=0, fund8h=0)
    assert list(tr["Signal"]) == [px.index[10], px.index[60]]
    assert tr["Einstieg"].iloc[0] == px.index[11]                       # nächste Kerze
    g = px["close"].iloc[34] / px["open"].iloc[11] - 1
    assert abs(tr["brutto"].iloc[0] - g) < 1e-12 and abs(tr["netto"].iloc[0] - (g - 0.002)) < 1e-12
    ts = au.trades(sig, px, "Short", 24, fee=0, slip=0, fund8h=0)
    assert abs(ts["brutto"].iloc[0] + g) < 1e-12


def test_audit_metrics_wilson_and_drawdown():
    from src.crypto import audit as au
    tr = pd.DataFrame({"netto": [0.1, -0.05, -0.05, 0.02]})
    m = au.metrics(tr, 365)
    assert m["Trades"] == 4 and m["Trefferquote"] == 0.5 and m["Verlustserie"] == 2
    assert m["KI 95 % von"] < 0.5 < m["KI 95 % bis"]
    assert abs(m["Max. Drawdown"] - (0.95 * 0.95 - 1)) < 1e-12
    assert abs(m["Profit Factor"] - 0.12 / 0.10) < 1e-12


def test_audit_random_baseline_detects_perfect_foresight():
    from src.crypto import audit as au
    px = _px(3000, 2)
    fwd = px["close"].shift(-24) / px["open"].shift(-1) - 1
    sig = fwd > 0.03                                   # «Zukunftswissen» → muss hoch signifikant sein
    r, tr = au.evaluate("cheat", sig, px, "Long", 24)
    assert r["Trades"] > 10 and r["p vs. Zufall"] < 0.01
    rnd = pd.Series(np.random.default_rng(3).random(3000) < 0.01, index=px.index)
    r2, _ = au.evaluate("rnd", rnd, px, "Long", 24)
    assert r2["p vs. Zufall"] > 0.01


def test_audit_walk_forward_uses_only_past_and_verdict():
    from src.crypto import audit as au
    px = _px(24 * 120, 4)
    kd = px.copy()
    kd["score"] = np.random.default_rng(5).integers(-5, 6, len(px)).astype(float)
    kd["n_long"] = (kd["score"] > 0) * 2
    kd["n_short"] = (kd["score"] < 0) * 2
    rounds, oos = au.walk_forward(kd, "Long", (2, 3, 4), 3, 24, 21, 7)
    assert len(rounds) == (120 - 21) // 7
    assert (oos["Signal"] >= px.index[0] + pd.Timedelta(days=21)).all()      # nie im ersten Trainingsfenster
    code, lab, why = au.verdict({"Trades": 5, "Ø netto": 0.01}, None, {"Trades": 0}, 0.5)
    assert code == 1
    code, _, _ = au.verdict({"Trades": 80, "Ø netto": 0.01}, {"Trades": 40, "Ø netto": -0.002}, {"Trades": 0}, 0.01)
    assert code == 2
    code, _, _ = au.verdict({"Trades": 80, "Ø netto": 0.01}, {"Trades": 40, "Ø netto": 0.004}, {"Trades": 3}, 0.01)
    assert code == 4


def test_audit_freeze_hash_matches_rules():
    from src.crypto import audit as au
    assert au.rules_hash() == au.FREEZE_HASH, "konsens.py geändert → Forward-Test ungültig (Freeze bewusst neu setzen)"


def test_audit_long_heatmap_blocks_match_full():
    from src.crypto import audit_data as ad
    px = _px(3000, 6)
    px["quote_volume"] = np.random.default_rng(7).gamma(2, 5e8, len(px))
    full = ks.heatmap_signal(ks.liq_heatmap(px)["frame"])
    blk = ad.heatmap_long(px, chunk=1000, warm=720)
    assert len(blk) == len(full) and (blk.index == full.index).all()
    a, b = full["liq_above"].iloc[800:], blk["liq_above"].iloc[800:]
    assert np.corrcoef(a, b)[0, 1] > 0.99
    assert (full["sig_long"] == blk["sig_long"]).mean() > 0.97


def test_audit_long_cut_for_replay():
    from src.crypto import audit_data as ad
    px = _px(500, 8)
    res = {"series": {"umr_1h": ks.umr(px)}, "safe": px.assign(x=1), "errors": {}}
    t = px.index[300]
    out = ad.cut(res, t)
    assert out["series"]["umr_1h"].index.max() == t and out["safe"].index.max() == t
    assert res["series"]["umr_1h"].index.max() == px.index[-1]          # Original unverändert
