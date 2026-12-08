"""Setup in der Marktphase: Jonas' Akkumulations-Muster (1h) NUR, wenn die Tages-Marktphase «Bullische Akkumulation»
ist. Regeln VOR dem Test festgelegt (aus Jonas' Charts 08.12.2026):
  Muster (1h): Kurs 12 h ≤ −0,5 % UND Top Trader Positions 12 h ≥ +1,5 Punkte UND Bid/Ask Spot 0–2 % (6-h-Schnitt) ≥ +0,1
  Phase: Marktphase des VORTAGS = Akkumulation (kein Blick in die Zukunft)
Long, Einstieg nächste 1h-Kerze, Halten 1 bzw. 3 Tage. Zum Vergleich: dasselbe Muster ohne Phasen-Filter
(Hyblock-Vortest: ~50 %, kein Vorteil).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.crypto import audit as au

HOLDS = (24, 72)
VARIANTS = {"muster": "Muster allein (alle Phasen)",
            "akku": "Muster + Phase Akkumulation",
            "akku_kap": "Muster + Phase Akkumulation oder Kapitulation"}


def fetch(days: int = 730, key: str | None = None) -> tuple[pd.DataFrame, dict]:
    import time

    from src.crypto import hyblock_api as hb
    from src.crypto import konsens as ks
    from src.crypto import long_finder as lf
    from src.crypto.btc_signal import fetch_klines
    info: dict = {}
    kl = fetch_klines("BTCUSDT", days, None, None, "1h")
    df = pd.DataFrame({c: kl[c].to_numpy(float) for c in ("open", "high", "low", "close")},
                      index=pd.to_datetime(kl["ts"], utc=True))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    try:
        ob = ks.orderbook_inputs("1h", days * 24, key, None, "0,2", False)
        df = df.join(ob[["ba_ratio"]].groupby(level=0).last(), how="left")
    except Exception as exc:  # noqa: BLE001
        info["bid_ask"] = str(exc)[:200]
    h = hb.Hyblock(key)
    try:
        end = int(time.time())
        s = lf._series(h, ks, hb, "pos", "1h", end - days * 86400, end, info)
        if s is not None:
            df = df.join(s.groupby(level=0).last().rename("pos"), how="left")
    finally:
        h.close()
    for c in ("ba_ratio", "pos"):
        if c in df:
            df[c] = df[c].ffill(limit=2)
    return df, info


def build(df: pd.DataFrame, phase_daily: pd.Series) -> pd.DataFrame:
    """phase_daily: Index = Tag (naiv), Wert = Phasen-Key. Stunde am Tag D bekommt die Phase von D−1."""
    d = df.copy()
    nan = pd.Series(np.nan, index=d.index)
    d["ret12"] = d["close"] / d["close"].shift(12) - 1
    d["pos12"] = (d["pos"] - d["pos"].shift(12)) if "pos" in d else nan
    d["ba6"] = d["ba_ratio"].rolling(6, min_periods=4).mean() if "ba_ratio" in d else nan
    pat = (d["ret12"] <= -0.005) & (d["pos12"] >= 1.5) & (d["ba6"] >= 0.1)
    ph = phase_daily.copy()
    ph.index = pd.to_datetime(ph.index).tz_localize(None).normalize() + pd.Timedelta(days=1)   # Vortag
    day = d.index.tz_convert(None).normalize()
    d["phase_prev"] = ph.reindex(day).to_numpy()
    d["sig_muster"] = pat.fillna(False)
    d["sig_akku"] = (pat & d["phase_prev"].eq("akkumulation")).fillna(False)
    d["sig_akku_kap"] = (pat & d["phase_prev"].isin(["akkumulation", "kapitulation"])).fillna(False)
    return d


def stats(d: pd.DataFrame) -> pd.DataFrame:
    px = d[["open", "high", "low", "close"]].dropna()
    if len(px) < 200:
        return pd.DataFrame()
    days = (px.index[-1] - px.index[0]) / pd.Timedelta(days=1)
    rows = []
    for k, name in VARIANTS.items():
        for hold in HOLDS:
            tr = au.trades(d[f"sig_{k}"].reindex(px.index).fillna(False), px, "Long", hold)
            r = au.metrics(tr, days)
            p, z = au.random_p(px, "Long", hold, r["Trades"], r.get("Ø netto", np.nan))
            n, avg = r["Trades"], r.get("Ø netto", np.nan)
            rows.append({"Variante": name, "Halten": f"{hold // 24} Tag(e)", "Trades": n,
                         "Treffer": r.get("Trefferquote"), "Ø netto": avg, "Ø Zufall": z, "p vs. Zufall": p,
                         "Profit Factor": r.get("Profit Factor"),
                         "Urteil": "– zu wenig Fälle" if n < 8 else
                         ("✅ besser als Zufall" if np.isfinite(p) and p < 0.05 and avg > 0 else
                          "🟡 positiv, nicht signifikant" if avg > 0 else "❌ kein Vorteil"), "key": k})
    return pd.DataFrame(rows)


def trades(d: pd.DataFrame, key: str, hold: int = 72) -> pd.DataFrame:
    px = d[["open", "high", "low", "close"]].dropna()
    return au.trades(d[f"sig_{key}"].reindex(px.index).fillna(False), px, "Long", hold)
