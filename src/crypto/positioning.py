"""Top-Trader-Positionierung (Binance, 15m): eigene Sektion, mit nichts anderem verbunden.

Regeln VOR dem Test festgelegt (aus Jonas' Chart-Beispielen, Vortest mit Hyblock-Signalstatistik 08.12.2026):
- Fenster 12 h (48 Kerzen à 15 min), Veränderung des Long-Anteils in Prozentpunkten
- Einstieg Eröffnung der nächsten Kerze, feste Haltedauer, Kosten wie im Audit, eine Position je Setup,
  neue Episode frühestens 1 Tag nach dem letzten Signal
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.crypto import audit as au

WIN = 48            # 12 h
GAP = 96            # 1 Tag
BAR_DAY = 96

# key: (Name, Richtung, Haltedauer in Kerzen, Regel-Text)
SETUPS = {
    "short_pos": ("🔴 Kurs ↑ · Wale (Positions) ↓", "Short", 3 * BAR_DAY,
                  "Kurs 12 h ≥ +1 % UND Top Trader Positions Long-Anteil 12 h ≤ −2 Punkte → Short, 3 Tage halten"),
    "long_acc": ("🟢 Kurs ↓ · Konten (Accounts) shorten", "Long", 3 * BAR_DAY,
                 "Kurs 12 h ≤ −1 % UND Top Trader Accounts Long-Anteil 12 h ≤ −3 Punkte → Long, 3 Tage halten"),
    "scalp_pos": ("⚡ Kurs ↓ · Wale kaufen den Dip (Scalp)", "Long", 16,
                  "Kurs 12 h ≤ −1 % UND Positions 12 h ≥ +2 Punkte → Long, nur 4 Stunden halten"),
    "flush": ("⚠️ Kurs ↓ · Wale steigen mit aus (Flush)", "Short", BAR_DAY,
              "Kurs 12 h ≤ −1 % UND Positions 12 h ≤ −2 Punkte → Fortsetzung, Short 1 Tag (bzw. kein Long)"),
}
PATHS = {"pos": ("topTraderPositions", "topTraderPosition", "topTradersPositions"),
         "acc": ("topTraderAccounts", "topTraderAccount", "topTradersAccounts")}
PATTERNS = {"pos": r"top.?trader.*position", "acc": r"top.?trader.*account"}
PREFER = ("longPct", "longPercentage", "longPercent", "longAccount", "longPosition", "longRatio", "long")


def _to_long_pct(s: pd.Series, col: str) -> pd.Series:
    """Long-Anteil in % (0–100). Akzeptiert 0–1-Anteile und Long/Short-Verhältnisse."""
    s = pd.to_numeric(s, errors="coerce")
    med = s.dropna().median() if s.notna().any() else np.nan
    if "ratio" in col.lower() and "long" in col.lower() and not col.lower().startswith("long"):
        return s / (1 + s) * 100
    if col.lower() in ("longshortratio", "ratio") and np.isfinite(med) and 0.2 < med < 5:
        return s / (1 + s) * 100
    if np.isfinite(med) and med <= 1.0:
        return s * 100
    return s


def fetch(days: int = 365, key: str | None = None) -> tuple[pd.DataFrame, dict]:
    """15m-Kurse (Binance) + Top Trader Positions/Accounts Long-% (Hyblock, Binance-Perp). Nur in der App."""
    import time

    from src.crypto import hyblock_api as hb
    from src.crypto import konsens as ks
    from src.crypto.btc_signal import fetch_klines
    info: dict = {}
    kl = fetch_klines("BTCUSDT", days, None, None, "15m")
    px = pd.DataFrame({c: kl[c].to_numpy(float) for c in ("open", "high", "low", "close")},
                      index=pd.to_datetime(kl["ts"], utc=True))
    px = px[~px.index.duplicated(keep="last")].sort_index()
    h = hb.Hyblock(key)
    cols = {}
    try:
        end = int(time.time())
        start = end - days * 86400
        for k, paths in PATHS.items():
            for path in list(dict.fromkeys(list(paths) + ks._catalog_find(h, PATTERNS[k]))):
                for ex in (hb.PERP_EX, "binance_perp_stable", "binance", None):
                    try:
                        d = ks._paged(h, path, "15m", start, end, exchange=ex)
                    except Exception as exc:  # noqa: BLE001
                        info.setdefault(f"{k}_versuche", []).append(f"{path}/{ex}: {str(exc)[:80]}")
                        if "404" in str(exc):
                            break
                        continue
                    if d is None or d.empty:
                        continue
                    col = next((c for n in PREFER for c in d.columns if str(c) == n), None) or \
                        next((c for n in PREFER for c in d.columns if n.lower() in str(c).lower()
                              and "short" not in str(c).lower()), None)
                    if col is None:
                        info.setdefault(f"{k}_versuche", []).append(f"{path}/{ex}: Spalten {list(d.columns)[:8]}")
                        continue
                    s = _to_long_pct(d[col], str(col))
                    if s.notna().sum() > 500:
                        cols[k] = s
                        info[f"{k}_quelle"] = f"{path} ({ex or 'ohne exchange'}), Feld «{col}»"
                        break
                if k in cols:
                    break
    finally:
        h.close()
    df = px.join(pd.DataFrame(cols).groupby(level=0).last(), how="left")
    for k in ("pos", "acc"):
        if k in df:
            df[k] = df[k].ffill(limit=4)
    return df, info


def build(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["close"]
    d["ret12"] = (c / c.shift(WIN) - 1) * 100
    for k in ("pos", "acc"):
        d[f"{k}12"] = d[k] - d[k].shift(WIN) if k in d else np.nan
    up, dn = d["ret12"] >= 1, d["ret12"] <= -1
    s = {
        "short_pos": up & (d["pos12"] <= -2),
        "long_acc": dn & (d["acc12"] <= -3),
        "scalp_pos": dn & (d["pos12"] >= 2),
        "flush": dn & (d["pos12"] <= -2),
    }
    for k, v in s.items():
        d[f"sig_{k}"] = v.fillna(False).astype(bool)
    return d


def stats(d: pd.DataFrame) -> pd.DataFrame:
    px = d[["open", "high", "low", "close"]].dropna()
    if len(px) < 2:
        return pd.DataFrame()
    mid = px.index[0] + (px.index[-1] - px.index[0]) / 2
    rows = []
    for k, (name, side, hold, _r) in SETUPS.items():
        tr = au.trades(d[f"sig_{k}"].reindex(px.index).fillna(False), px, side, hold, gap=GAP)
        days = (px.index[-1] - px.index[0]) / pd.Timedelta(days=1)
        r = au.metrics(tr, days)
        r["p vs. Zufall"], r["Ø Zufall"] = au.random_p(px, side, hold, r["Trades"], r.get("Ø netto", np.nan))
        h1 = tr.loc[tr["Signal"] < mid, "netto"] if len(tr) else pd.Series(dtype=float)
        h2 = tr.loc[tr["Signal"] >= mid, "netto"] if len(tr) else pd.Series(dtype=float)
        n, p, avg = r["Trades"], r.get("p vs. Zufall", np.nan), r.get("Ø netto", np.nan)
        both = len(h1) >= 3 and len(h2) >= 3 and h1.mean() > 0 and h2.mean() > 0
        if n < 10:
            verdict = "– zu wenig Fälle"
        elif both and np.isfinite(p) and p < 0.05 and avg > 0:
            verdict = "✅ funktioniert" if n >= 20 else "🟡 stark, aber wenige Fälle"
        elif both and avg > 0:
            verdict = "🟡 positiv, nicht signifikant"
        else:
            verdict = "❌ kein Vorteil"
        rows.append({"Setup": name, "Richtung": side, "Halten": _hold_txt(hold), "Trades": n,
                     "Treffer": r.get("Trefferquote"), "KI 95 % von": r.get("KI 95 % von"),
                     "KI 95 % bis": r.get("KI 95 % bis"), "Ø netto": avg, "Ø Zufall": r.get("Ø Zufall"),
                     "p vs. Zufall": p, "1. Hälfte Ø": h1.mean() if len(h1) else np.nan,
                     "2. Hälfte Ø": h2.mean() if len(h2) else np.nan, "Trades 1./2.": f"{len(h1)}/{len(h2)}",
                     "Profit Factor": r.get("Profit Factor"), "Max. Drawdown": r.get("Max. Drawdown"),
                     "Urteil": verdict, "key": k})
    return pd.DataFrame(rows)


def trades(d: pd.DataFrame, key: str) -> pd.DataFrame:
    _n, side, hold, _r = SETUPS[key]
    px = d[["open", "high", "low", "close"]].dropna()
    return au.trades(d[f"sig_{key}"].reindex(px.index).fillna(False), px, side, hold, gap=GAP)


def _hold_txt(bars: int) -> str:
    h = bars / 4
    return f"{h:.0f} Std." if h < 24 else f"{h / 24:.0f} Tag(e)"


def status(d: pd.DataFrame, look: int = 16) -> dict:
    """Aktive Setups der letzten `look` Kerzen (4 h) + aktuelle 12-h-Werte."""
    if d.empty:
        return {}
    last = d.iloc[-1]
    act = {}
    for k in SETUPS:
        rec = d[f"sig_{k}"].iloc[-look:]
        act[k] = rec[rec].index[-1] if rec.any() else None
    return {"t": d.index[-1], "ret12": last.get("ret12"), "pos12": last.get("pos12"), "acc12": last.get("acc12"),
            "pos": last.get("pos"), "acc": last.get("acc"), "active": act}
