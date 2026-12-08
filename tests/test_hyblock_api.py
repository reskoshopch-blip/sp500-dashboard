import json

import httpx
import numpy as np
import pandas as pd

from src.crypto import hyblock_api as hb


def test_pick_bucket():
    opts = ["all", "0_10k", "10k_100k", "100k_10m", "1m_infinity"]
    assert hb.pick_bucket(opts, 0, 1e4) == "0_10k"
    assert hb.pick_bucket(opts, 1e5, 1e7) == "100k_10m"
    assert hb.pick_bucket(["0-10K", "100K-10M"], 1e5, 1e7) == "100K-10M"


def _transport():
    now = 1_790_000_000

    def handler(req: httpx.Request):
        assert req.headers["x-api-key"] == "k"
        p = req.url.path.split("/")[-1]
        q = dict(req.url.params)
        if p == "endpointInfo":
            return httpx.Response(200, json={"params": [{"name": "bucket", "allowedValues": ["all", "0_10k", "100k_10m"]}]})
        if p == "volumeDelta":
            rng = np.random.default_rng(len(q.get("bucket", "")) + len(q["exchange"]))
            data = [{"openDate": now + i * 3600, "volumeDelta": float(v)} for i, v in enumerate(rng.normal(0, 1e6, 300))]
            return httpx.Response(200, json={"data": data, "metadata": {}})
        if p == "liquidationHeatmap":
            data = [{"startingPrice": 60000 + i * 25, "endingPrice": 60025 + i * 25, "side": "short" if i % 2 else "long",
                     "size": i, "timestamp": now} for i in range(10)]
            return httpx.Response(200, json={"data": data})
        return httpx.Response(404)
    return httpx.MockTransport(handler)


def test_orderflow_and_heatmap(monkeypatch):
    t = _transport()
    orig = hb.Hyblock.__init__
    monkeypatch.setattr(hb.Hyblock, "__init__", lambda self, key=None, transport=None, timeout=30: orig(self, "k", t))
    of = hb.orderflow("1h", bars=200)
    assert of["retail_bucket"] == "1,2,3" and of["whale_bucket"] == "5,6"
    f = of["frame"]
    for c in ("cvd_spot", "cvd_perp", "cvd_retail", "cvd_whale", "cvdrsi_spot", "cvdrsi_perp"):
        assert c in f
    assert f["cvdrsi_spot"].dropna().between(0, 100).all()
    h = hb.liquidation_heatmap("7d")
    assert len(h) == 9 and set(h["side"]) == {"long", "short"}


def test_no_key(monkeypatch):
    monkeypatch.delenv("HYBLOCK_API_KEY", raising=False)
    assert hb.api_key() is None


def test_liquidity_pools():
    n = 200
    x = np.sin(np.linspace(0, 12, n)) * 1000 + 60000
    df = pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC"), "high": x + 50, "low": x - 50})
    p = hb.liquidity_pools(df)
    assert {"hoch", "tief"} <= set(p["kind"]) and p["swept"].dtype == bool
    assert (p["touches"] >= 1).all()


def test_probe_bucket(monkeypatch):
    hb._BUCKET_CACHE.clear()

    def handler(req):
        b = dict(req.url.params).get("bucket")
        if b == "0-10K":
            return httpx.Response(200, json={"data": [{"openDate": 1790000000, "volumeDelta": 1.0}]})
        return httpx.Response(400, json={"error": "invalid bucket"})
    h = hb.Hyblock("k", httpx.MockTransport(handler))
    assert hb.probe_bucket(h, ["0_10k", "0-10K"]) == "0-10K"
    assert hb.RETAIL_BUCKET == "1,2,3" and hb.WHALE_BUCKET == "5,6"


def test_rate_limit_retries(monkeypatch):
    import httpx

    from src.crypto import hyblock_api as hb
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(429, json={"detail": "x"}) if calls["n"] < 3 else httpx.Response(200, json={"ok": 1})
    monkeypatch.setattr(hb.time, "sleep", lambda s: None)
    h = hb.Hyblock("k", transport=httpx.MockTransport(handler))
    assert h.get("volumeDelta") == {"ok": 1} and calls["n"] == 3


def test_rsi_sma_matches_hyblock_example():
    import pandas as pd

    from src.crypto import hyblock_api as hb
    v = [-7.74, -6.06, -1.74, -17.13, 15.54, -11.94, -29.56, -13.14, -28.64, -6.73, 1.53, 19.13, -21.61, -13.76,
         -21.89, -7.42, -11.39, -19.78, -13.95, -1.92, -7.84, 1.58, -3.55, 1.49, 2.45, -0.93, -1.07, 1.33, 5.26,
         4.03, -4.96, 5.68, 1.04, -11.51, -13.70, -9.54, -9.53, 4.12]   # Binance-Spot-Delta (Mio.) bis 16:00 UTC
    r = hb.rsi_sma(pd.Series([0.0] + v).cumsum())
    assert abs(r.iloc[-1] - 31.85) < 0.5        # Hyblock-Chart zeigte 31.85
