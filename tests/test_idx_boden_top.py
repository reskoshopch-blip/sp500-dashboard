"""Index Boden/Top: Signale, Backtest, Lauf mit Fake-Kursen und Seite."""
from __future__ import annotations

import httpx
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.markets import idx_boden_top as I

IDX = pd.bdate_range("2005-01-03", "2026-11-27")


def downloader(tickers, start):
    rng = np.random.default_rng(5)
    n = len(IDX)
    ret = rng.normal(0.0004, 0.012, n)
    ret[1000:1040] -= 0.02                         # Crash
    ret[1040:1100] += 0.01                         # Erholung
    px = 1000 * np.exp(np.cumsum(ret))
    vix = np.clip(18 - 400 * pd.Series(ret).rolling(10, min_periods=1).mean().values, 9, 80)
    vix[1020:1045] = 45
    vix3m = vix * 0.95 + 1.5
    vix3m[1020:1045] = 38
    out = {}
    for t in tickers:
        if t in ("^NDX", "^GSPC"):
            out[t] = pd.Series(px, index=IDX)
        elif t in ("^VIX", "^VXN"):
            out[t] = pd.Series(vix, index=IDX)
        elif t == "^VIX3M":
            out[t] = pd.Series(vix3m, index=IDX)
    return out


def cnn(req):
    rows = [{"x": int(t.timestamp() * 1000), "y": 15.0 if 1010 <= i < 1050 else 55.0} for i, t in enumerate(IDX)]
    return httpx.Response(200, json={"fear_and_greed_historical": {"data": rows}})


def test_run_and_signals(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    m = I.run(downloader=downloader, cnn_client=httpx.Client(transport=httpx.MockTransport(cnn)))
    assert set(m["markets"]) == {"NDX", "SPX"}
    d = pd.read_parquet(tmp_path / "markets" / "idx_NDX.parquet").set_index("d")
    assert d["boden"].any() and d["panik_vorbei"].any() and d["boden_stark"].any()
    bt = pd.DataFrame(m["markets"]["NDX"]["backtest"])
    assert bt.iloc[0]["Signal"].startswith("Basis") and len(bt) >= 4


def test_cnn_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    bad = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(418)))
    m = I.run(downloader=downloader, cnn_client=bad)
    assert "cnn_fear_greed" in m["errors"] and m["markets"]["SPX"]["status"]["fg"] is None


def test_page(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DASHBOARD_CLOUD", raising=False)
    at = AppTest.from_string("from src.pages import idx_boden_top\nidx_boden_top.page()\n", default_timeout=60)
    at.run()
    assert not at.exception and at.info
    I.run(downloader=downloader, cnn_client=httpx.Client(transport=httpx.MockTransport(cnn)))
    at = AppTest.from_string("from src.pages import idx_boden_top\nidx_boden_top.page()\n", default_timeout=60)
    at.run()
    assert not at.exception and len(at.metric) == 5
    at.radio(key="idx_mkt").set_value("SPX").run()
    assert not at.exception
