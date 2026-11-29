"""BTC Boden/Top: Abruf (simuliert), Signale, Backtest, WPD-Verlauf und Seite."""
from __future__ import annotations

import httpx
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.crypto import boden_top as B

DAYS = pd.date_range("2024-01-01", periods=400, freq="D")


def price():
    rng = np.random.default_rng(3)
    close = 60000 * np.exp(np.cumsum(rng.normal(0, 0.02, len(DAYS))))
    delta = rng.normal(0, 1e8, len(DAYS))
    return pd.DataFrame({"close": close, "delta": delta}, index=DAYS)


def handler(req: httpx.Request):
    u = str(req.url)
    if "alternative.me" in u:
        vals = [10 if i % 50 < 6 else (80 if i % 50 > 44 else 50) for i in range(len(DAYS))]
        return httpx.Response(200, json={"data": [{"value": str(v), "timestamp": str(int(t.timestamp()))}
                                                  for v, t in zip(vals, DAYS)]})
    if "fundingRate" in u:
        start = int(req.url.params["startTime"])
        if start > int(DAYS[-1].timestamp() * 1000):
            return httpx.Response(200, json=[])
        rows = [{"fundingTime": int(t.timestamp() * 1000) + h * 28800000,
                 "fundingRate": str(-0.0001 if i % 50 < 4 else 0.0001)}
                for i, t in enumerate(DAYS) for h in range(3)]
        rows = [r for r in rows if r["fundingTime"] >= start][:1000]
        return httpx.Response(200, json=rows)
    if "topLongShortPositionRatio" in u or "topLongShortAccountRatio" in u:
        pos = "Position" in u
        return httpx.Response(200, json=[{"timestamp": int(t.timestamp() * 1000),
                                          "longAccount": str(0.45 if pos else 0.55)} for t in DAYS[-30:]])
    return httpx.Response(404)


def client():
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_run_signals_and_backtest(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    m = B.run(client=client(), price=price())
    s = m["status"]
    assert round(s["wpd"], 1) == -10.0 and s["level"] in {"boden", "stark", "top", "neutral"}
    bt = pd.DataFrame(m["backtest"]).set_index("Signal")
    assert bt.loc["Fear & Greed < 20 + Funding negativ", "Tage"] > 0
    d = pd.read_parquet(tmp_path / "geo" / "btc_boden_top.parquet")
    assert d["funding"].notna().sum() > 300 and d["boden"].any() and d["top_gier"].any()
    # WPD wird fortgeschrieben: zweiter Lauf behält ältere Werte
    B.run(client=client(), price=price())
    assert len(pd.read_parquet(tmp_path / "geo" / "btc_wpd_history.parquet")) == 30


def test_funding_failure_still_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    def h(req):
        return httpx.Response(451, text="restricted") if "binance" in str(req.url) else handler(req)
    m = B.run(client=httpx.Client(transport=httpx.MockTransport(h)), price=price())
    assert "funding" in m["errors"] and m["status"]["funding"] is None


def test_page(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DASHBOARD_CLOUD", raising=False)
    at = AppTest.from_string("from src.pages import btc_boden_top\nbtc_boden_top.page()\n", default_timeout=60)
    at.run()
    assert not at.exception and at.info
    B.run(client=client(), price=price())
    at = AppTest.from_string("from src.pages import btc_boden_top\nbtc_boden_top.page()\n", default_timeout=60)
    at.run()
    assert not at.exception and len(at.metric) == 5 and len(at.dataframe) >= 1
