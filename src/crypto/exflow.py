"""BTC-Börsenflüsse (On-Chain, Tageswerte) von Coin Metrics – kostenlos, ohne Schlüssel.

Getestet 2018–05/2026 (je Hälfte getrennt, Regel vorher festgelegt):
- Abfluss-Spike (Netto-Fluss z ≤ −2 gegen 365 Tage) → nächste 7 Tage: 2018–21 69 % höher, Ø +3,7 % (normal +1,1 %);
  2022–26 68 % höher, Ø +1,7 % (normal +0,5 %). Einziges Signal, das in beiden Hälften gleich wirkt.
- Reserve-Veränderung 7 Tage: schwache negative Rangkorrelation zur Folgewoche (IC −0,14 / −0,17), aber als Schwelle
  (Perzentil ≥ 90 / ≤ 10) dreht sie zwischen den Hälften → nur Anzeige, kein Signal.
- Zufluss-Spike als «Kapitulation» und alles über 30–90 Tage: kein stabiler Zusammenhang.
"""
from __future__ import annotations

import hashlib
import io

import httpx
import numpy as np
import pandas as pd

API = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CSV = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv"
METRICS = ("PriceUSD", "FlowInExNtv", "FlowOutExNtv", "SplyExNtv")
Z_WIN = 365
Z_OUT = -2.0        # Abfluss-Spike
HOLD = 7            # Tage aktiv / Horizont
GAP = 10            # neue Episode erst nach 10 Tagen ohne Signal
FREEZE = pd.Timestamp("2026-12-06")
FREEZE_HASH = "6b18692c9f27"


def rules_hash() -> str:
    """Fingerabdruck der Regel: Konstanten + Code von features(). Ändert er sich, ist der Forward-Test nicht sauber."""
    import inspect
    src = repr((METRICS, Z_WIN, Z_OUT, HOLD, GAP)) + inspect.getsource(features).replace("\r\n", "\n")
    return hashlib.sha256(src.encode()).hexdigest()[:12]


def _api(client: httpx.Client, start: str = "2017-01-01") -> pd.DataFrame:
    rows, url = [], API
    params = {"assets": "btc", "metrics": ",".join(METRICS), "frequency": "1d", "start_time": start,
              "page_size": 10000}
    while url:
        r = client.get(url, params=params)
        r.raise_for_status()
        js = r.json()
        rows += js.get("data", [])
        url, params = js.get("next_page_url"), None
    if not rows:
        raise ValueError("Coin Metrics: keine Daten")
    d = pd.DataFrame(rows)
    d["time"] = pd.to_datetime(d["time"]).dt.tz_localize(None).dt.normalize()
    return d.set_index("time")


def fetch(client: httpx.Client | None = None) -> tuple[pd.DataFrame, str]:
    """Community-API (aktuell); wenn nicht erreichbar oder Metriken fehlen: GitHub-CSV (hinkt Monate hinterher)."""
    own = client is None
    client = client or httpx.Client(timeout=30, follow_redirects=True)
    try:
        try:
            d = _api(client)
            if set(METRICS) <= set(d.columns):
                src = "Coin Metrics Community-API"
            else:
                raise ValueError(f"Metriken fehlen: {sorted(set(METRICS) - set(d.columns))}")
        except Exception as exc:  # noqa: BLE001
            r = client.get(CSV)
            r.raise_for_status()
            d = pd.read_csv(io.StringIO(r.text), usecols=["time", *METRICS], low_memory=False)
            d["time"] = pd.to_datetime(d["time"])
            d = d.set_index("time")
            src = f"Coin Metrics GitHub-CSV (API: {str(exc)[:80]})"
    finally:
        if own:
            client.close()
    d = d[list(METRICS)].apply(pd.to_numeric, errors="coerce").sort_index()
    return d.loc["2017-01-01":], src


def features(d: pd.DataFrame) -> pd.DataFrame:
    out = d.copy()
    out = out[out["SplyExNtv"].notna() | out["FlowInExNtv"].notna()]
    out["net"] = out["FlowInExNtv"] - out["FlowOutExNtv"]
    roll = out["net"].rolling(Z_WIN, min_periods=180)
    out["netz"] = (out["net"] - roll.mean()) / roll.std()
    out["res7"] = out["SplyExNtv"].pct_change(7)
    out["res30"] = out["SplyExNtv"].pct_change(30)
    sig = out["netz"] <= Z_OUT
    out["sig_out"] = sig
    start = sig & ~sig.shift(1, fill_value=False).rolling(GAP, min_periods=1).max().astype(bool)
    out["start_out"] = start
    out["active_out"] = start.astype(float).rolling(HOLD, min_periods=1).max().astype(bool)
    p = out["PriceUSD"]
    out["f7"] = p.shift(-1 - HOLD) / p.shift(-1) - 1        # Einstieg am Folgetag
    return out


def evaluate(f: pd.DataFrame, a: str | pd.Timestamp, b: str | pd.Timestamp | None = None) -> dict:
    s = f.loc[a:b] if b is not None else f.loc[a:]
    e = s.loc[s["start_out"], "f7"].dropna()
    base = s["f7"].dropna()
    return {"Signale": int(len(e)), "7 T. höher": float((e > 0).mean()) if len(e) else np.nan,
            "Ø 7 T.": float(e.mean()) if len(e) else np.nan,
            "Normal höher": float((base > 0).mean()) if len(base) else np.nan,
            "Ø normal": float(base.mean()) if len(base) else np.nan}
