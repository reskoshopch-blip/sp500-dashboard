"""Hyblock-Capital-API (v2) für das Dashboard: CVD nach Ordergrösse, CVD-RSI, Liquidations-Heatmap.

Schlüssel: Umgebungsvariable HYBLOCK_API_KEY (PC: .env, Streamlit Cloud: Settings → Secrets). Er wird nie
angezeigt oder gespeichert. Ohne Schlüssel liefern alle Funktionen None und die Seite zeigt nur freie Daten.
Doku: https://docs.hyblockcapital.com – Header x-api-key, Basis https://api.hyblockcapital.com/v2.

Die erlaubten Werte (Börsen-IDs, Ordergrössen-Buckets) liest das Modul zur Laufzeit aus /endpointInfo bzw.
/catalog, damit es auch funktioniert, wenn Hyblock die Namen ändert.
"""
from __future__ import annotations

import os
import re
import time

import httpx
import numpy as np
import pandas as pd

BASE = "https://api.hyblockcapital.com/v2"
SPOT_EX, PERP_EX = "binance_spot", "binance_perp_stable"
TF_SECONDS = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}


class HyblockError(RuntimeError):
    pass


def api_key() -> str | None:
    k = (os.getenv("HYBLOCK_API_KEY") or "").strip().strip('"').strip("'")
    return k or None


_LAST = [0.0]
MIN_GAP = 0.25          # Sekunden zwischen zwei Anfragen (alle Seiten zusammen, gleicher Prozess)


def _throttle() -> None:
    with _LOCK:
        wait = _LAST[0] + MIN_GAP - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _LAST[0] = time.monotonic()


import threading as _th  # noqa: E402
_LOCK = _th.Lock()


class Hyblock:
    def __init__(self, key: str | None = None, transport: httpx.BaseTransport | None = None, timeout: float = 12):
        self.key = key or api_key()
        if not self.key:
            raise HyblockError("Kein HYBLOCK_API_KEY eingetragen.")
        self.c = httpx.Client(base_url=BASE, timeout=timeout, transport=transport,
                              headers={"x-api-key": self.key, "User-Agent": "dashboard"})
        self._info: dict[str, dict] = {}

    def get(self, path: str, **params) -> dict:
        params = {k: v for k, v in params.items() if v is not None}
        waits = (2, 5, 10, 20)                      # Rate-Limit: geduldig wiederholen statt aufgeben
        for attempt in range(len(waits) + 1):
            _throttle()
            r = self.c.get(f"/{path}", params=params)
            if r.status_code == 429 and attempt < len(waits):
                try:
                    ra = float(r.headers.get("Retry-After", ""))
                except ValueError:
                    ra = 0.0
                time.sleep(min(max(ra, waits[attempt]), 30))
                continue
            break
        if r.status_code in (401, 403):
            raise HyblockError(f"{path}: Zugriff verweigert ({r.status_code}) – Schlüssel oder Abo prüfen.")
        if r.status_code >= 400:
            raise HyblockError(f"{path}: HTTP {r.status_code} {r.text[:160]}")
        return r.json()

    def close(self) -> None:
        self.c.close()

    # ── erlaubte Werte ──
    def endpoint_info(self, name: str) -> dict:
        if name not in self._info:
            try:
                self._info[name] = self.get("endpointInfo", endpointName=name)
            except httpx.TimeoutException:
                self._info[name] = {}
            except Exception:  # noqa: BLE001
                self._info[name] = {}
        return self._info[name]

    def allowed(self, endpoint: str, param: str) -> list[str]:
        """Erlaubte Werte eines Parameters aus /endpointInfo (tolerant gegenüber dem Antwortformat)."""
        info = self.endpoint_info(endpoint)
        found: list[str] = []

        def walk(o, key=None):
            if isinstance(o, dict):
                name = o.get("name") or o.get("param") or o.get("parameter") or key
                for k2 in ("allowedValues", "allowed", "values", "enum", "options"):
                    if name == param and isinstance(o.get(k2), list):
                        found.extend(str(v.get("value", v)) if isinstance(v, dict) else str(v) for v in o[k2])
                for k, v in o.items():
                    walk(v, k)
            elif isinstance(o, list):
                if key == param and all(isinstance(v, (str, int, float)) for v in o):
                    found.extend(str(v) for v in o)
                for v in o:
                    walk(v, key)
        walk(info)
        return list(dict.fromkeys(found))


# ── Hilfen ──
def _frame(js: dict, value_key: str | None = None) -> pd.DataFrame:
    rows = js.get("data") if isinstance(js, dict) else js
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    tcol = next((c for c in ("openDate", "timestamp", "time", "date") if c in d), None)
    if tcol is None:
        return pd.DataFrame()
    d["ts"] = pd.to_datetime(d[tcol].astype("int64"), unit="s" if d[tcol].astype("int64").max() < 1e11 else "ms",
                             utc=True)
    return d.drop(columns=[tcol]).set_index("ts").sort_index()


def _size_value(label: str) -> float:
    m = re.match(r"([\d.]+)\s*([kKmMbB]?)", label.strip())
    if not m:
        return float("inf") if label.lower() in ("inf", "infinity", "∞", "max") else float("nan")
    mult = {"k": 1e3, "m": 1e6, "b": 1e9}.get(m.group(2).lower(), 1)
    return float(m.group(1)) * mult


def pick_bucket(options: list[str], lo: float, hi: float) -> str | None:
    """Bucket wie '0_10k', '100k-10m' o.ä. finden, der [lo, hi] am besten trifft."""
    best, score = None, None
    for o in options:
        parts = re.split(r"[_\-–|,]|to", o.lower())
        parts = [p for p in parts if p.strip()]
        if len(parts) != 2:
            continue
        a, b = _size_value(parts[0]), _size_value(parts[1])
        if np.isnan(a) or np.isnan(b):
            continue
        s = abs(np.log10(max(a, 1)) - np.log10(max(lo, 1))) + abs(np.log10(min(b, 1e12)) - np.log10(min(hi, 1e12)))
        if score is None or s < score:
            best, score = o, s
    return best


def rsi_sma(s: pd.Series, n: int = 14) -> pd.Series:
    """RSI mit einfachem Durchschnitt (Cutler) – so rechnet Hyblocks «Cumulative CVD RSI» (am 08.12.2026 gegen
    Hyblock geprüft: Spot 31,8 vs. Hyblock 31,85; Wilder-RSI gab 19)."""
    d = s.diff()
    up = d.clip(lower=0).rolling(n, min_periods=n).mean()
    dn = (-d.clip(upper=0)).rolling(n, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


# ── Daten ──
def volume_delta(h: Hyblock, exchange: str, tf: str, bucket: str = "all", limit: int = 1000,
                 start: int | None = None, end: int | None = None) -> pd.Series:
    js = h.get("volumeDelta", coin="BTC", exchange=exchange, timeframe=tf, bucket=bucket, limit=limit,
               sort="asc", startTime=start, endTime=end, advanceFilter="none")
    d = _frame(js)
    col = next((c for c in ("volumeDelta", "delta", "value") if c in d), None)
    return d[col].astype(float).rename(f"{exchange}:{bucket}") if col else pd.Series(dtype=float)


# Hyblock nummeriert die Ordergrössen: 1=0–100, 2=100–1k, 3=1k–10k, 4=10k–100k, 5=100k–1M, 6=1M–10M, 7=10M+
# (laut /endpointInfo volumeDelta; mehrere Nummern mit Komma werden zusammengezählt)
RETAIL_BUCKET, WHALE_BUCKET = "1,2,3", "5,6"
RETAIL_CANDIDATES = [RETAIL_BUCKET]
WHALE_CANDIDATES = [WHALE_BUCKET]
_BUCKET_CACHE: dict[str, str | None] = {}


def probe_bucket(h: "Hyblock", candidates: list[str], tf: str = "1h") -> str | None:
    """Findet den Bucket-Namen, den die API akzeptiert, indem kleine Abfragen ausprobiert werden (Ergebnis gemerkt)."""
    ck = candidates[0]
    if ck in _BUCKET_CACHE:
        return _BUCKET_CACHE[ck]
    found = None
    for b in candidates:
        try:
            s = volume_delta(h, SPOT_EX, tf, b, limit=5)
            if len(s):
                found = b
                break
        except Exception:  # noqa: BLE001
            continue
    _BUCKET_CACHE[ck] = found
    return found


def diagnose_buckets(key: str | None = None) -> dict:
    """Zeigt, was die API zu den Ordergrössen von volumeDelta sagt (Schlüssel wird nie ausgegeben)."""
    h = Hyblock(key)
    out: dict = {}
    try:
        for name in ("volumeDelta", "volume", "cvd"):
            try:
                out[f"endpointInfo {name}"] = str(h.get("endpointInfo", endpointName=name))[:2500]
            except Exception as exc:  # noqa: BLE001
                out[f"endpointInfo {name}"] = f"Fehler: {exc}"[:300]
        out["erlaubte bucket-Werte"] = h.allowed("volumeDelta", "bucket")
        tried = {}
        for b in RETAIL_CANDIDATES + WHALE_CANDIDATES:
            try:
                tried[b] = f"{len(volume_delta(h, PERP_EX, '1h', b, limit=5))} Werte"
            except Exception as exc:  # noqa: BLE001
                tried[b] = str(exc)[:200]
        out["Versuche"] = tried
    finally:
        h.close()
    return out


def diagnose(key: str | None = None) -> dict:
    """Rohantworten für die Fehlersuche (Schlüssel wird nie ausgegeben)."""
    h = Hyblock(key)
    out = {}
    try:
        for name in ("endpointInfo?volumeDelta", "catalog"):
            try:
                js = h.get("endpointInfo", endpointName="volumeDelta") if name.startswith("endpoint") else h.get("catalog")
                out[name] = str(js)[:1500]
            except Exception as exc:  # noqa: BLE001
                out[name] = f"Fehler: {exc}"
        out["retail_bucket"] = probe_bucket(h, RETAIL_CANDIDATES)
        out["whale_bucket"] = probe_bucket(h, WHALE_CANDIDATES)
    finally:
        h.close()
    return out


def orderflow(tf: str, bars: int = 500, key: str | None = None, end: int | None = None) -> dict:
    """CVD je Ordergrösse (Spot), Spot- und Perp-CVD und deren RSI für eine Zeiteinheit."""
    h = Hyblock(key)
    try:
        start = (end or int(time.time())) - TF_SECONDS[tf] * (bars + 20)
        buckets = h.allowed("volumeDelta", "bucket")
        retail, whale = RETAIL_BUCKET, WHALE_BUCKET
        out = {"buckets": buckets, "retail_bucket": retail, "whale_bucket": whale, "errors": {}}
        series = {}
        for name, ex, b in (("spot", SPOT_EX, "all"), ("perp", PERP_EX, "all"),
                            ("retail", SPOT_EX, retail), ("whale", SPOT_EX, whale)):
            if not b:
                continue
            try:
                series[name] = volume_delta(h, ex, tf, b, limit=1000, start=start, end=end)
            except Exception as exc:  # noqa: BLE001
                out["errors"][name] = str(exc)[:160]
        df = pd.DataFrame(series)
        for c in list(df.columns):
            df[f"cvd_{c}"] = df[c].fillna(0).cumsum()
        if "cvd_spot" in df:
            df["cvdrsi_spot"] = rsi(df["cvd_spot"])
        if "cvd_perp" in df:
            df["cvdrsi_perp"] = rsi(df["cvd_perp"])
        out["frame"] = df
        return out
    finally:
        h.close()


def liquidation_heatmap(lookback: str = "7d", key: str | None = None, timestamp: int | None = None) -> pd.DataFrame:
    """Geschätzte Liquidations-Zonen: je Preisband (start–end) die Grösse je Seite, aktuellster Zeitpunkt."""
    h = Hyblock(key)
    try:
        js = h.get("liquidationHeatmap", coin="BTC", exchange=PERP_EX, lookback=lookback, leverage="all",
                   scaling="relative", timestamp=timestamp)
    finally:
        h.close()
    rows = js.get("data") if isinstance(js, dict) else js
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    need = {"startingPrice", "endingPrice", "size"}
    if not need <= set(d.columns):
        return pd.DataFrame()
    if "timestamp" in d:
        d = d[d["timestamp"] == d["timestamp"].max()]
    d["side"] = d.get("side", "all")
    g = d.groupby(["startingPrice", "endingPrice", "side"], as_index=False)["size"].sum()
    return g[g["size"] > 0].sort_values("startingPrice")


# ── freie Liquidität (ohne Hyblock) ──
def liquidity_pools(df: pd.DataFrame, left: int = 5, right: int = 5, tol: float = 0.0015) -> pd.DataFrame:
    """Offene Swing-Hochs/-Tiefs (dort liegen Stops). Gleich hohe Punkte (±tol) werden zu einem Pool gezählt.
    swept = Kurs ist seither darüber (Hoch) bzw. darunter (Tief) gelaufen."""
    hi, lo = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    rows = []
    for i in range(left, n - right):
        if hi[i] == hi[i - left:i + right + 1].max():
            later = hi[i + 1:]
            rows.append({"i": i, "ts": df["ts"].iloc[i], "price": hi[i], "kind": "hoch",
                         "swept": bool((later > hi[i]).any())})
        if lo[i] == lo[i - left:i + right + 1].min():
            later = lo[i + 1:]
            rows.append({"i": i, "ts": df["ts"].iloc[i], "price": lo[i], "kind": "tief",
                         "swept": bool((later < lo[i]).any())})
    p = pd.DataFrame(rows)
    if p.empty:
        return p
    p["touches"] = 1
    for k in ("hoch", "tief"):
        m = p["kind"] == k
        prices = p.loc[m, "price"].to_numpy()
        p.loc[m, "touches"] = [int((np.abs(prices - x) / x <= tol).sum()) for x in prices]
    return p


DEPTH_URL = "https://data-api.binance.vision/api/v3/depth"


def orderbook_walls(price: float, band: float = 0.05, bin_pct: float = 0.002, top: int = 6,
                    client: httpx.Client | None = None) -> pd.DataFrame:
    """Grösste Bid-/Ask-Blöcke im Binance-Spot-Orderbuch (±band um den Kurs), in Preisbänder gebündelt."""
    own = client is None
    client = client or httpx.Client(timeout=15)
    try:
        r = client.get(DEPTH_URL, params={"symbol": "BTCUSDT", "limit": 5000})
        r.raise_for_status()
        js = r.json()
    finally:
        if own:
            client.close()
    rows = [(float(p), float(q), "bid") for p, q in js.get("bids", [])] + \
           [(float(p), float(q), "ask") for p, q in js.get("asks", [])]
    d = pd.DataFrame(rows, columns=["price", "qty", "side"])
    d = d[(d["price"] > price * (1 - band)) & (d["price"] < price * (1 + band))]
    if d.empty:
        return d
    step = price * bin_pct
    d["bin"] = (d["price"] / step).round() * step
    d["usd"] = d["price"] * d["qty"]
    g = d.groupby(["bin", "side"], as_index=False)["usd"].sum()
    return g.sort_values("usd", ascending=False).groupby("side").head(top).sort_values("bin")
