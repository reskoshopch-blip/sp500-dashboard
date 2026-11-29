"""Strasse-von-Hormus-Tracker: python -m src.geo.hormuz

Durch die Strasse von Hormus fliesst rund ein Fünftel des weltweiten Öls. Der Tracker fasst zusammen, wie
angespannt die Lage ist – aus Daten, die Spannungen dort erfahrungsgemäss sofort zeigen:

* Nachrichten (GDELT, weltweite Online-Medien): Anzahl Artikel zu «Strait of Hormuz» und deren Tonalität,
  dazu die neuesten Schlagzeilen. GDELT liefert nur die letzten 3 Monate → Verlauf wird fortgeschrieben.
* Öl-Volatilität (OVX), Brent-Sprung über 5 Tage, Brent-WTI-Prämie (Nahost-Risiko verteuert Brent).
* Tanker-Aktien (Frontline, DHT, Scorpio Tankers) gegenüber dem S&P 500: Frachtraten steigen bei Störungen.
* Gold über 5 Tage als Fluchtwährung.

Jeder Baustein wird als Perzentil (0–100) seiner eigenen Historie gemessen; der Hormus-Score ist der Schnitt
der verfügbaren Bausteine: < 40 ruhig, 40–65 erhöht, 65–80 angespannt, ≥ 80 kritisch.
Kein Ersatz für Schiffsverfolgung (AIS) – frei verfügbare AIS-Daten zur Meerenge gibt es nicht.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import httpx
import numpy as np
import pandas as pd

from src.config import get_settings
from src.ml.prices import fetch_prices, load_prices
from src.utils import atomic_write_text

GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"
QUERY = '("strait of hormuz" OR "hormuz")'
HEADERS = {"User-Agent": "Mozilla/5.0 (dashboard; Hormuz tracker)"}
TICKERS = {"BZ=F": "Brent", "CL=F": "WTI", "^OVX": "Öl-Volatilität (OVX)", "FRO": "Frontline", "DHT": "DHT",
           "STNG": "Scorpio Tankers", "^GSPC": "S&P 500", "GC=F": "Gold"}
TANKERS = ["FRO", "DHT", "STNG"]
SUBDIR = "hormuz_prices"
LEVELS = [(80, "kritisch"), (65, "angespannt"), (40, "erhöht"), (0, "ruhig")]


def geo_dir():
    d = get_settings().data_dir / "geo"
    d.mkdir(parents=True, exist_ok=True)
    return d


def level(score: float | None) -> str:
    if score is None or pd.isna(score):
        return "unbekannt"
    return next(name for th, name in LEVELS if score >= th)


def _gdelt(client: httpx.Client, mode: str, **extra) -> dict:
    params = {"query": QUERY, "mode": mode, "format": "json", "timespan": "3m", **extra}
    for attempt in range(3):
        r = client.get(GDELT, params=params)
        if r.status_code == 200 and r.text.strip().startswith("{"):
            return r.json()
        time.sleep(5 * (attempt + 1))                      # GDELT drosselt bei schnellen Abfragen
    r.raise_for_status()
    raise RuntimeError(f"GDELT antwortet nicht mit JSON ({r.text[:80]})")


def _timeline(js: dict) -> pd.Series:
    tl = (js.get("timeline") or [{}])[0].get("data") or []
    s = pd.Series({pd.to_datetime(x["date"][:8]): float(x["value"]) for x in tl})
    return s.groupby(level=0).sum().sort_index() if len(s) else s


def fetch_news(client: httpx.Client) -> tuple[pd.DataFrame, list[dict]]:
    vol = _timeline(_gdelt(client, "timelinevolraw"))
    time.sleep(1)
    tone = _timeline(_gdelt(client, "timelinetone"))
    time.sleep(1)
    arts = _gdelt(client, "artlist", maxrecords=15, sort="datedesc", timespan="3d").get("articles") or []
    heads = [{"titel": a.get("title", ""), "quelle": a.get("domain", ""), "url": a.get("url", ""),
              "zeit": a.get("seendate", ""), "land": a.get("sourcecountry", "")} for a in arts]
    return pd.DataFrame({"news": vol, "tone": tone}), heads


def pct_rank(s: pd.Series, window: int = 756, min_periods: int = 60) -> pd.Series:
    def f(a):
        a = a[~np.isnan(a)]
        if len(a) < 2:
            return np.nan
        h, x = a[:-1], a[-1]
        return ((h < x).mean() + 0.5 * (h == x).mean()) * 100     # Mittelrang bei Gleichstand
    return s.dropna().rolling(window, min_periods=min_periods).apply(f, raw=True).reindex(s.index)


def build(px: dict[str, pd.Series], news: pd.DataFrame) -> pd.DataFrame:
    idx = px["BZ=F"].index if "BZ=F" in px else pd.DatetimeIndex([])
    d = pd.DataFrame(index=idx)
    for t in TICKERS:
        if t in px:
            d[t] = px[t].reindex(idx).ffill(limit=5)
    comp = {}
    if "^OVX" in d:
        comp["c_ovx"] = pct_rank(d["^OVX"])
    if "BZ=F" in d:
        comp["c_brent5"] = pct_rank(d["BZ=F"].pct_change(5))
    if {"BZ=F", "CL=F"} <= set(d):
        comp["c_spread"] = pct_rank(d["BZ=F"] - d["CL=F"])
    tk = [t for t in TANKERS if t in d]
    if tk and "^GSPC" in d:
        rel = d[tk].pct_change(10).mean(axis=1) - d["^GSPC"].pct_change(10)
        comp["c_tanker"] = pct_rank(rel)
    if "GC=F" in d:
        comp["c_gold"] = pct_rank(d["GC=F"].pct_change(5))
    d = d.join(pd.DataFrame(comp))
    if len(news):
        n = news.astype(float).sort_index()
        n["news7"] = n["news"].rolling(7, min_periods=3).mean()
        n["tone7"] = n["tone"].rolling(7, min_periods=3).mean()
        n["c_news"] = pct_rank(n["news7"], window=365, min_periods=30)
        n["c_tone"] = 100 - pct_rank(n["tone7"], window=365, min_periods=30)   # negativer Ton = höher
        n = n[["news", "tone", "news7", "tone7", "c_news", "c_tone"]]
        full = d.index.union(n.index)
        n = n.reindex(full).ffill(limit=3)                 # Wochenend-Nachrichten auf den nächsten Handelstag
        d = d.reindex(full).ffill(limit=3).join(n)
        d = d[d.index >= idx.min()] if len(idx) else d
    cols = [c for c in d.columns if c.startswith("c_")]
    # Nachrichten doppelt gewichten: sie reagieren als Erstes auf Vorfälle in der Meerenge
    weights = {c: (2.0 if c in ("c_news", "c_tone") else 1.0) for c in cols}
    w = pd.DataFrame({c: d[c].notna() * weights[c] for c in cols})
    d["score"] = sum(d[c].fillna(0) * weights[c] for c in cols) / w.sum(axis=1).replace(0, np.nan)
    return d


NAMES = {"c_news": "Nachrichten-Menge", "c_tone": "Nachrichten negativ", "c_ovx": "Öl-Volatilität (OVX)",
         "c_brent5": "Brent-Sprung 5 Tage", "c_spread": "Brent-WTI-Prämie", "c_tanker": "Tanker-Aktien vs. S&P",
         "c_gold": "Gold 5 Tage"}


def run(client: httpx.Client | None = None, downloader=None) -> dict:
    s = get_settings()
    gd = geo_dir()
    info = fetch_prices(s, list(TICKERS), start="2012-01-01", subdir=SUBDIR, require_benchmark=False,
                        downloader=downloader, max_age_hours=6)
    px = load_prices(s, list(TICKERS), subdir=SUBDIR, include_benchmark=False)
    errors = {"kurse": info["failed"]} if info.get("failed") else {}
    own = client is None
    client = client or httpx.Client(timeout=40, headers=HEADERS)
    heads: list[dict] = []
    try:
        news_new, heads = fetch_news(client)
    except Exception as exc:  # noqa: BLE001
        errors["gdelt"] = str(exc)[:120]
        news_new = pd.DataFrame(columns=["news", "tone"])
    finally:
        if own:
            client.close()
    p = gd / "hormuz_news.parquet"
    old = pd.read_parquet(p).set_index("d") if p.exists() else pd.DataFrame(columns=["news", "tone"])
    news = pd.concat([old, news_new.rename_axis("d")])
    news = news[~news.index.duplicated(keep="last")].sort_index()
    if len(news):
        news.rename_axis("d").reset_index().to_parquet(p, index=False)
    if "BZ=F" not in px:
        raise RuntimeError("Brent-Kurs fehlt" + (f" ({errors})" if errors else ""))
    d = build(px, news)
    d.rename_axis("d").reset_index().to_parquet(gd / "hormuz_daily.parquet", index=False)
    last = d.dropna(subset=["score"]).iloc[-1]
    comps = {NAMES[c]: float(last[c]) for c in NAMES if c in d and pd.notna(last.get(c))}
    meta = {"updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "date": f"{last.name:%Y-%m-%d}",
            "score": float(last["score"]), "level": level(last["score"]), "components": comps,
            "brent": float(last["BZ=F"]), "brent_5d": float(d["BZ=F"].pct_change(5).iloc[-1]),
            "ovx": float(last["^OVX"]) if "^OVX" in d and pd.notna(last.get("^OVX")) else None,
            "news7": float(last["news7"]) if "news7" in d and pd.notna(last.get("news7")) else None,
            "headlines": heads, "errors": errors}
    atomic_write_text(gd / "hormuz.json", json.dumps(meta, ensure_ascii=False, default=float))
    return meta


def main() -> int:
    try:
        m = run()
    except Exception as exc:  # noqa: BLE001
        print(f"Hormus-Tracker fehlgeschlagen: {exc}", file=sys.stderr)
        return 1
    print(f"Hormus {m['date']}: Score {m['score']:.0f} ({m['level']}), Brent {m['brent']:.2f}, "
          f"{len(m['headlines'])} Schlagzeilen. Fehler: {m['errors'] or 'keine'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
