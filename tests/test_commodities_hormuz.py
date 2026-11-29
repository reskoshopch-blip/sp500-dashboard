"""Rohstoff-Inflationsdruck und Hormus-Tracker mit simulierten Kursen und GDELT."""
from __future__ import annotations

import httpx
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.geo import commodities as C
from src.geo import hormuz as Z

IDX = pd.bdate_range("2012-01-02", "2026-11-27")


def downloader(tickers, start):
    rng = np.random.default_rng(len(tickers))
    return {t: pd.Series(50 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(IDX)))), index=IDX) for t in tickers}


def gdelt(req):
    mode = req.url.params["mode"]
    days = pd.date_range("2026-08-30", "2026-11-28")
    if mode == "artlist":
        return httpx.Response(200, json={"articles": [{"title": "Tanker seized near Hormuz", "domain": "example.com",
                                                       "url": "https://example.com/a", "seendate": "20261128T101500Z",
                                                       "sourcecountry": "UK"}]})
    vals = [{"date": f"{t:%Y%m%d}T000000Z", "value": (40 if i > 80 else 10) if mode == "timelinevolraw"
             else (-6 if i > 80 else -2)} for i, t in enumerate(days)]
    return httpx.Response(200, json={"timeline": [{"series": "x", "data": vals}]})


def test_commodities(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    m = C.run(downloader=downloader)
    assert m["score"] is not None and 0 <= m["score"] <= 100 and set(m["groups"]) == {"Energie", "Nahrung", "Industrie"}
    t = pd.read_parquet(tmp_path / "geo" / "commodities_table.parquet")
    assert len(t) == len(C.COMMODITIES) and "Weizen" in set(t["Rohstoff"])
    assert len(m["backtest"]) == 4


def test_hormuz(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    m = Z.run(client=httpx.Client(transport=httpx.MockTransport(gdelt)), downloader=downloader)
    assert m["level"] in {"ruhig", "erhöht", "angespannt", "kritisch"} and m["headlines"][0]["quelle"] == "example.com"
    assert "Nachrichten-Menge" in m["components"] and m["components"]["Nachrichten-Menge"] > 80
    # GDELT-Ausfall: Score aus Marktdaten, alter Nachrichtenverlauf bleibt erhalten
    bad = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429, text="slow down")))
    monkeypatch.setattr(Z.time, "sleep", lambda s: None)
    m2 = Z.run(client=bad, downloader=downloader)
    assert "gdelt" in m2["errors"] and len(pd.read_parquet(tmp_path / "geo" / "hormuz_news.parquet")) > 50


def test_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    for mod in ("commodities", "hormuz"):
        at = AppTest.from_string(f"from src.pages import {mod}\n{mod}.page()\n", default_timeout=60)
        at.run()
        assert not at.exception and at.info
    C.run(downloader=downloader)
    Z.run(client=httpx.Client(transport=httpx.MockTransport(gdelt)), downloader=downloader)
    for mod in ("commodities", "hormuz"):
        at = AppTest.from_string(f"from src.pages import {mod}\n{mod}.page()\n", default_timeout=60)
        at.run()
        assert not at.exception and len(at.metric) == 4
