"""Coin-Screener nach CVD: Welche Coins kaufen die Wale, während Retail verkauft?

Score (VORHER festgelegt) je Coin und 4h-Kerze:
    (Wal-CVD 100k–10M  −  Retail-CVD 0–10k) über die letzten L Kerzen  /  Handelsvolumen (USD) über L Kerzen
Hoch = Wale kaufen netto gegen Retail. Rangliste über alle Coins zum gleichen Zeitpunkt (nur Vergangenheit).
Test: zu jedem Zeitpunkt die Top-N kaufen, H Kerzen halten, gegen den Durchschnitt aller Coins (gleich gewichtet).
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

COINS = ("BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK", "SUI", "DOT", "LTC", "BCH", "NEAR",
         "APT", "ARB", "OP", "INJ", "AAVE", "UNI", "TRX", "ATOM", "FIL", "ETC")
TF = "4h"
BARS_DAY = 6
COST_RT = 0.002            # 0,2 % je Kauf+Verkauf (Gebühr + Slippage, Altcoins etwas teurer als BTC)


def _one(coin: str, days: int, key: str | None) -> tuple[str, pd.DataFrame | None, str | None]:
    from src.crypto import hyblock_api as hb
    from src.crypto import konsens as ks
    from src.crypto.btc_signal import fetch_klines
    try:
        kl = fetch_klines(f"{coin}USDT", days, None, None, TF)
        kl["ts"] = pd.to_datetime(kl["ts"], utc=True)
        px = kl.set_index("ts")[["open", "close", "quote_volume"]]
        h = hb.Hyblock(key)
        end = int(time.time())
        start = end - days * 86400
        cols = {}
        try:
            for name, b in (("w", hb.WHALE_BUCKET), ("r", hb.RETAIL_BUCKET)):
                d = ks._paged(h, "volumeDelta", TF, start, end, coin=coin, exchange=hb.PERP_EX, bucket=b,
                              advanceFilter="none")
                v = ks._num(d, ("volumeDelta", "delta", "value"))
                if v is not None:
                    cols[name] = v
        finally:
            h.close()
        if len(cols) < 2:
            return coin, None, "kein CVD nach Grösse"
        return coin, px.join(pd.DataFrame(cols), how="left"), None
    except Exception as exc:  # noqa: BLE001
        return coin, None, str(exc)[:120]


def fetch(days: int = 365, coins: tuple = COINS, key: str | None = None) -> tuple[dict, dict]:
    data, err = {}, {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for coin, df, e in ex.map(lambda c: _one(c, days, key), coins):
            if df is not None and len(df) > 100:
                data[coin] = df
            else:
                err[coin] = e or "zu wenig Daten"
    return data, err


def panel(data: dict, lookback_days: int = 7) -> dict[str, pd.DataFrame]:
    """Breite Tabellen (Zeit × Coin): close, open, score, whale_share, retail_share, ret_lb."""
    L = lookback_days * BARS_DAY
    close = pd.DataFrame({c: d["close"] for c, d in data.items()}).sort_index()
    opn = pd.DataFrame({c: d["open"] for c, d in data.items()}).reindex(close.index)
    qv = pd.DataFrame({c: d["quote_volume"] for c, d in data.items()}).reindex(close.index)
    w = pd.DataFrame({c: d["w"] for c, d in data.items()}).reindex(close.index).fillna(0)
    r = pd.DataFrame({c: d["r"] for c, d in data.items()}).reindex(close.index).fillna(0)
    vol = qv.rolling(L, min_periods=L // 2).sum()
    ws = w.rolling(L, min_periods=L // 2).sum() / vol
    rs = r.rolling(L, min_periods=L // 2).sum() / vol
    return {"close": close, "open": opn, "score": ws - rs, "whale_share": ws, "retail_share": rs,
            "ret_lb": close / close.shift(L) - 1}


def ranking(p: dict, t: pd.Timestamp) -> pd.DataFrame:
    if t not in p["score"].index:
        t = p["score"].index[p["score"].index <= t][-1]
    row = pd.DataFrame({"Score": p["score"].loc[t], "Wale (Anteil am Volumen)": p["whale_share"].loc[t],
                        "Retail (Anteil am Volumen)": p["retail_share"].loc[t], "Kurs Rückblick": p["ret_lb"].loc[t]})
    row = row.dropna(subset=["Score"]).sort_values("Score", ascending=False)
    row.insert(0, "Rang", range(1, len(row) + 1))
    return row


def forward(p: dict, t: pd.Timestamp, h_bars: int) -> pd.Series:
    """Rendite je Coin von der Eröffnung der nächsten Kerze bis zum Schluss h Kerzen danach."""
    ix = p["close"].index
    i = ix.get_indexer([t])[0]
    if i < 0 or i + h_bars >= len(ix):
        return pd.Series(dtype=float)
    return p["close"].iloc[i + h_bars] / p["open"].iloc[i + 1] - 1


def backtest(p: dict, top_n: int = 3, h_days: int = 7) -> pd.DataFrame:
    """Nicht überlappend: alle H Tage neu wählen. Je Periode Top-N, Alle, Bottom-N (gleich gewichtet, nach Kosten)."""
    h = h_days * BARS_DAY
    sc = p["score"]
    valid = sc.index[sc.notna().sum(axis=1) >= max(top_n * 2, 6)]
    rows = []
    for t in valid[::h]:
        f = forward(p, t, h)
        s = sc.loc[t].dropna()
        f = f.reindex(s.index).dropna()
        s = s.reindex(f.index)
        if len(s) < top_n * 2:
            continue
        top = s.nlargest(top_n).index
        bot = s.nsmallest(top_n).index
        rows.append({"t": t, "Top": f[top].mean() - COST_RT, "Alle": f.mean() - COST_RT, "Bottom": f[bot].mean() - COST_RT,
                     "BTC": f.get("BTC", np.nan) - COST_RT, "top_coins": ", ".join(top), "n": len(s)})
    return pd.DataFrame(rows).set_index("t") if rows else pd.DataFrame()


def summary(bt: pd.DataFrame) -> pd.DataFrame:
    if bt.empty:
        return pd.DataFrame()
    mid = bt.index[0] + (bt.index[-1] - bt.index[0]) / 2
    rows = []
    for nm, part in (("alles", bt), ("1. Hälfte", bt[bt.index < mid]), ("2. Hälfte", bt[bt.index >= mid])):
        sp = part["Top"] - part["Alle"]
        t_stat = sp.mean() / (sp.std(ddof=1) / np.sqrt(len(sp))) if len(sp) > 2 and sp.std() > 0 else np.nan
        rows.append({"Zeitraum": nm, "Perioden": len(part), "Ø Top": part["Top"].mean(), "Ø Alle": part["Alle"].mean(),
                     "Ø Bottom": part["Bottom"].mean(), "Top − Alle": sp.mean(),
                     "Top schlägt Alle": (sp > 0).mean(), "t-Wert": t_stat})
    return pd.DataFrame(rows)
