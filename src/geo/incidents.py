"""Vorfall-Ticker Hormus / Rotes Meer: Angriffe auf Tanker, Huthi-Attacken, Beschlagnahmungen, Marine-Aktionen.

Quelle: GDELT (weltweite Online-Medien, alle 15 Min. aktualisiert), live abgefragt. Zwei Suchen, dann lokale
Einordnung nach Schlüsselwörtern im Titel. Das sind MEDIENBERICHTE, keine bestätigten Lagemeldungen – offizielle
Warnungen für die Schifffahrt veröffentlicht UKMTO (ukmto.org).
"""
from __future__ import annotations

import re
import time

import httpx
import pandas as pd

GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"
HEADERS = {"User-Agent": "Mozilla/5.0 (dashboard; Hormuz incident ticker)"}
REGION = ('(hormuz OR houthi OR houthis OR "red sea" OR "gulf of oman" OR "persian gulf" OR "bab el-mandeb" '
          'OR "gulf of aden" OR yemen)')
QUERIES = [
    f'(tanker OR vessel OR ship OR "merchant ship" OR "cargo ship") {REGION} sourcelang:english',
    '(houthi OR houthis OR irgc OR "revolutionary guard") (attack OR missile OR drone OR seized OR strike OR '
    'targeted) sourcelang:english',
]
UKMTO = "https://www.ukmto.org/recent-incidents"

# Einordnung: erste passende Kategorie gewinnt (Reihenfolge = Schwere)
CATS = [
    ("🔴 Angriff", r"\b(attack(ed|s)?|struck|strikes?|hit by|missiles?|drones?|explosions?|exploded|blast|fire on board|"
                  r"ablaze|sunk|sinks|sinking|rocket|projectile|torpedo|mine[sd]?\b)"),
    ("🟠 Beschlagnahmt", r"\b(seiz(e|ed|es|ure)|boarded|hijack(ed|ing)?|captured|detained|commandeer)"),
    ("🟡 Militär / Warnung", r"\b(navy|naval|warship|destroyer|carrier|escort|irgc|revolutionary guard|military|"
                            r"threat(en|ens|ened)?|warn(s|ed|ing)?|blockade|close the strait|closure)"),
    ("⚪ Schifffahrt / Markt", r"\b(tanker|shipping|freight|insurance|rates?|reroute|diverts?|suez|traffic|oil)"),
]
HUTHI = re.compile(r"\bhouthis?\b|\bhuthis?\b|\bansar ?allah\b", re.I)


def classify(title: str) -> str:
    t = title.lower()
    for name, pat in CATS:
        if re.search(pat, t):
            return name
    return "⚪ Sonstiges"


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower())[:70]


def _query(client: httpx.Client, q: str, timespan: str, n: int) -> list[dict]:
    params = {"query": q, "mode": "artlist", "format": "json", "sort": "datedesc", "maxrecords": n,
              "timespan": timespan}
    for attempt in range(3):
        r = client.get(GDELT, params=params)
        if r.status_code == 200 and r.text.strip().startswith("{"):
            return r.json().get("articles") or []
        time.sleep(5 * (attempt + 1))                      # GDELT: höchstens 1 Abfrage pro 5 Sek.
    raise RuntimeError(f"GDELT antwortet nicht ({r.status_code}: {r.text[:80]})")


def to_frame(arts: list[dict]) -> pd.DataFrame:
    rows = []
    for a in arts:
        title = (a.get("title") or "").strip()
        if not title:
            continue
        rows.append({"zeit": pd.to_datetime(a.get("seendate"), format="%Y%m%dT%H%M%SZ", utc=True, errors="coerce"),
                     "titel": title, "quelle": a.get("domain", ""), "url": a.get("url", ""),
                     "land": a.get("sourcecountry", ""), "kategorie": classify(title),
                     "huthi": bool(HUTHI.search(title))})
    df = pd.DataFrame(rows, columns=["zeit", "titel", "quelle", "url", "land", "kategorie", "huthi"])
    if df.empty:
        return df
    df["_k"] = df["titel"].map(_norm)
    df = df.sort_values("zeit", ascending=False).drop_duplicates("_k").drop_duplicates("url").drop(columns="_k")
    return df.reset_index(drop=True)


def fetch(timespan: str = "7d", n: int = 100, client: httpx.Client | None = None) -> pd.DataFrame:
    own = client is None
    client = client or httpx.Client(timeout=30, headers=HEADERS)
    arts: list[dict] = []
    try:
        for i, q in enumerate(QUERIES):
            if i:
                time.sleep(5)
            arts += _query(client, q, timespan, n)
    finally:
        if own:
            client.close()
    return to_frame(arts)


def summary(df: pd.DataFrame, hours: int = 24) -> dict:
    if df.empty:
        return {"n": 0}
    recent = df[df["zeit"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)]
    return {"n": len(recent), "angriffe": int((recent["kategorie"] == "🔴 Angriff").sum()),
            "beschlagnahmt": int((recent["kategorie"] == "🟠 Beschlagnahmt").sum()),
            "huthi": int(recent["huthi"].sum()), "letzter_angriff": df.loc[df["kategorie"] == "🔴 Angriff", "zeit"].max()}
