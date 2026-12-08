"""Akkumulations-Scalps (BTC 15m): kurze Long-Trades 1–4 Std. Eigene Seite in «Positionierung», mit nichts verbunden.

Regeln VOR dem Test festgelegt (Hyblock-Vortests 08.12.2026, 15m, 2 Jahre):
  A Bids fangen den Fall: Kurs 4 h ≤ −0,7 % UND Bid/Ask Spot 0–2 % (4-h-Schnitt) ≥ +0,15   → Vortest 4 h 56 % höher
  B Wale kaufen den Dip:  Kurs 12 h ≤ −1 %  UND Top Trader Positions 12 h ≥ +2 Punkte          → Vortest 4 h 57 % höher
  C Beides gleichzeitig (A und B innerhalb der letzten 4 h)
Filter «ruhige Phase» (Jonas, 08.12.2026, vor dem Test festgelegt): Volatilität der 24 h VOR dem Fall (Std. der
15m-Renditen, Fenster endet 4 h vor dem Signal) ≤ Median der letzten 30 Tage. Signale nur in ruhigen Märkten.
Long, Einstieg nächste 15m-Kerze, Halten 1 h oder 4 h. Achtung: Vortest-Bewegungen sind klein (Median ~+0,13 % in 4 h),
die Kosten (~0,14 % hin und zurück) entscheiden – darum werden brutto UND netto gezeigt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.crypto import audit as au

HOLDS = (4, 16)          # 1 h, 4 h
SETUPS = {"bids": "🧱 Bids fangen den Fall",
          "wale": "🐋 Wale kaufen den Dip",
          "beide": "⭐ Beides zusammen"}
RULES = {"bids": "Kurs 4 h ≤ −0,7 % UND Bid/Ask Spot 0–2 % im 4-h-Schnitt ≥ +0,15",
         "wale": "Kurs 12 h ≤ −1 % UND Top Trader Positions Long-Anteil 12 h ≥ +2 Punkte",
         "beide": "A und B beide innerhalb der letzten 4 Stunden aktiv"}
RUHIG_RULE = ("Volatilität der 24 Std. vor dem Fall (endet 4 Std. vor dem Signal) ≤ Median der letzten 30 Tage")


def fetch(days: int = 180, key: str | None = None) -> tuple[pd.DataFrame, dict]:
    from src.crypto import konsens as ks
    from src.crypto import positioning as ps
    df, info = ps.fetch(days, key)
    try:
        ob = ks.orderbook_inputs("15m", days * 96, key, None, "0,2", False)
        df = df.join(ob[["ba_ratio"]].groupby(level=0).last(), how="left")
        df["ba_ratio"] = df["ba_ratio"].ffill(limit=2)
    except Exception as exc:  # noqa: BLE001
        info["bid_ask"] = str(exc)[:200]
    return df, info


def build(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["close"]
    nan = pd.Series(np.nan, index=d.index)
    d["ret4h"] = c / c.shift(16) - 1
    d["ret12h"] = c / c.shift(48) - 1
    d["ba16"] = d["ba_ratio"].rolling(16, min_periods=12).mean() if "ba_ratio" in d else nan
    d["pos12"] = (d["pos"] - d["pos"].shift(48)) if "pos" in d else nan
    lr = np.log(c).diff()
    d["vol24"] = lr.rolling(96, min_periods=80).std().shift(16)
    d["vol_med"] = d["vol24"].rolling(2880, min_periods=960).median()
    d["ruhig"] = (d["vol24"] <= d["vol_med"]).fillna(False)
    day = d.index.floor("D")
    d["pos_anchor"] = (d["pos"] - d["pos"].groupby(day).transform("first")) if "pos" in d else nan
    d["sig_bids"] = ((d["ret4h"] <= -0.007) & (d["ba16"] >= 0.15)).fillna(False)
    d["sig_wale"] = ((d["ret12h"] <= -0.01) & (d["pos12"] >= 2)).fillna(False)
    rec = lambda s: s.rolling(16, min_periods=1).max().astype(bool)  # noqa: E731
    d["sig_beide"] = (rec(d["sig_bids"]) & rec(d["sig_wale"]) & (d["sig_bids"] | d["sig_wale"])).fillna(False)
    for k in SETUPS:
        d[f"sig_{k}_r"] = d[f"sig_{k}"] & d["ruhig"]
    return d


def stats(d: pd.DataFrame) -> pd.DataFrame:
    px = d[["open", "high", "low", "close"]].dropna()
    if len(px) < 500:
        return pd.DataFrame()
    days = (px.index[-1] - px.index[0]) / pd.Timedelta(days=1)
    mid = px.index[0] + (px.index[-1] - px.index[0]) / 2
    rows = []
    for filt, suf in (("nur ruhig", "_r"), ("ohne Filter", "")):
      for k, name in SETUPS.items():
        for hold in HOLDS:
            tr = au.trades(d[f"sig_{k}{suf}"].reindex(px.index).fillna(False), px, "Long", hold, gap=16)
            r = au.metrics(tr, days)
            p, z = au.random_p(px, "Long", hold, r["Trades"], r.get("Ø netto", np.nan))
            h1 = tr.loc[tr["Signal"] < mid, "netto"] if len(tr) else pd.Series(dtype=float)
            h2 = tr.loc[tr["Signal"] >= mid, "netto"] if len(tr) else pd.Series(dtype=float)
            n, avg = r["Trades"], r.get("Ø netto", np.nan)
            both = len(h1) >= 5 and len(h2) >= 5 and h1.mean() > 0 and h2.mean() > 0
            verdict = ("– zu wenig Fälle" if n < 20 else
                       "✅ funktioniert (nach Kosten)" if both and np.isfinite(p) and p < 0.05 and avg > 0 else
                       "🟡 positiv nach Kosten, nicht signifikant" if avg > 0 else
                       "🟠 nur vor Kosten positiv" if len(tr) and tr["brutto"].mean() > 0 else "❌ kein Vorteil")
            rows.append({"Filter": filt, "Setup": name, "Halten": "1 Std." if hold == 4 else "4 Std.", "Trades": n,
                         "Treffer": r.get("Trefferquote"), "Ø brutto": tr["brutto"].mean() if len(tr) else np.nan,
                         "Ø netto": avg, "Ø Zufall": z, "p vs. Zufall": p,
                         "1. Hälfte Ø": h1.mean() if len(h1) else np.nan, "2. Hälfte Ø": h2.mean() if len(h2) else np.nan,
                         "Profit Factor": r.get("Profit Factor"), "Urteil": verdict, "key": k})
    return pd.DataFrame(rows)


def trades(d: pd.DataFrame, key: str, hold: int = 16, ruhig: bool = True) -> pd.DataFrame:
    px = d[["open", "high", "low", "close"]].dropna()
    return au.trades(d[f"sig_{key}{'_r' if ruhig else ''}"].reindex(px.index).fillna(False), px, "Long", hold, gap=16)


def status(d: pd.DataFrame, ruhig: bool = True) -> dict:
    last, suf = d.iloc[-4:], ("_r" if ruhig else "")
    return {"t": d.index[-1], "row": d.iloc[-1], "ruhig": bool(d["ruhig"].iloc[-1]),
            "active": {k: bool(last[f"sig_{k}{suf}"].any()) for k in SETUPS}}


# Forward-Test (eingefroren 08.12.2026, siehe src/crypto/forward.py)
FWD_MODELS = {"bids": "🧱 Bids fangen den Fall · ruhig · 4 Std.", "wale": "🐋 Wale kaufen den Dip · ruhig · 4 Std."}
FWD_HASH = "0654d9e4d499"   # Fingerabdruck von build() + HOLDS beim Einfrieren
