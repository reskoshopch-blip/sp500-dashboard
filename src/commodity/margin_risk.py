"""Commodity Margin Risk Detector – Frühwarnung für mögliche Margin-Erhöhungen (CME) bei Rohstoff-Futures.

Grundsatz (Spezifikation Jonas, 17.12.2026): beobachtbare Risikofaktoren auswerten, keine Absichten unterstellen.
Statistische Warnungen und offiziell bestätigte Margin-Änderungen werden immer getrennt gezeigt.

Stufe 1 (jetzt): REGELBASIERTER Score 0–100 – vorher festgelegt, nichts an Margin-Ereignisse angepasst:
  Volatilität 40 %  = Ø Perzentil von RV10, Vola-Beschleunigung (RV5/RV20), ATR-Ausdehnung (ATR14/ATR60), IV-Sprung
  Positionierung 20 % = Ø Perzentil von |OI-Änderung 4 Wochen|, Extremität Spekulanten-Netto (Abstand vom Median)
  Liquidität 20 %   = Ø Perzentil von Spread-Schätzung (Corwin-Schultz aus Hoch/Tief), Volumen-Anomalie, Kurslücken
  Margin 20 %       = Margin-Deckung: aktuelle Margin ÷ (Kontraktwert × 3-Tage-Bewegung 99 %); tief = Risiko.
                      Fehlt die Margin-Historie, wird auf die übrigen 80 % umgewichtet.
  Perzentile nur gegen die eigene Vergangenheit (3 Jahre, rollend) → kein Blick in die Zukunft.
Stufe 2 (erst mit CME-Margin-Historie): Test des Scores gegen echte Erhöhungen in 5/10/20 Handelstagen
  (PR-AUC, Präzision, Lift, chronologisch). ML (LightGBM o. ä.) nur, wenn es den Regel-Score im Test schlägt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MARKETS = {
    "GC": {"name": "Gold", "yf": "GC=F", "cot": "088691", "iv": "GVZCLS", "mult": 100, "unit": "Unzen"},
    "SI": {"name": "Silber", "yf": "SI=F", "cot": "084691", "iv": None, "mult": 5000, "unit": "Unzen"},
    "CL": {"name": "WTI Rohöl", "yf": "CL=F", "cot": "067651", "iv": "OVXCLS", "mult": 1000, "unit": "Barrel"},
    "BZ": {"name": "Brent Rohöl", "yf": "BZ=F", "cot": "06765T", "iv": "OVXCLS", "mult": 1000, "unit": "Barrel"},
    "HG": {"name": "Kupfer", "yf": "HG=F", "cot": "085692", "iv": None, "mult": 25000, "unit": "Pfund"},
    "NG": {"name": "Erdgas", "yf": "NG=F", "cot": "023651", "iv": None, "mult": 10000, "unit": "MMBtu"},
}
WEIGHTS = {"vol": 0.4, "pos": 0.2, "liq": 0.2, "margin": 0.2}
LEVELS = [(20, "🟢 tief"), (40, "🟡 moderat"), (60, "🟠 erhöht"), (80, "🔴 hoch"), (101, "🚨 kritisch")]
PCT_WIN = 756            # 3 Jahre Handelstage
MARGIN_FILE = Path(__file__).with_name("cme_margins.csv")   # aus den CME-PDFs: date,code,initial,maintenance


def level(score: float) -> str:
    if not np.isfinite(score):
        return "–"
    return next(name for lim, name in LEVELS if score <= lim)


# ---------------------------------------------------------------- Daten
def fetch_prices(start: str = "2015-01-01") -> dict[str, pd.DataFrame]:
    import yfinance as yf
    tick = [m["yf"] for m in MARKETS.values()]
    raw = yf.download(tick, start=start, auto_adjust=False, progress=False, group_by="ticker", threads=True)
    out = {}
    for code, m in MARKETS.items():
        try:
            df = raw[m["yf"]][["Open", "High", "Low", "Close", "Volume"]].copy()
        except KeyError:
            continue
        df.columns = ["open", "high", "low", "close", "volume"]
        df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else \
            pd.to_datetime(df.index)
        df = df.dropna(subset=["close"])
        if len(df):
            out[code] = df
    return out


def fetch_iv() -> dict[str, pd.Series]:
    from src.fundamental.sources import fred_downloader
    out = {}
    for sid in {m["iv"] for m in MARKETS.values() if m["iv"]}:
        try:
            out[sid] = fred_downloader(sid)
        except Exception:  # noqa: BLE001
            pass
    return out


def fetch_cot() -> pd.DataFrame:
    from src.fundamental.sources import cot_downloader
    return cot_downloader([m["cot"] for m in MARKETS.values()])


def load_margins(path: Path = MARGIN_FILE) -> pd.DataFrame:
    """CME-Margin-Historie (Outright, Front-Monat): date, code, initial, maintenance – leer, solange nicht eingelesen."""
    if not path.exists():
        return pd.DataFrame(columns=["date", "code", "initial", "maintenance"])
    m = pd.read_csv(path, parse_dates=["date"])
    return m.sort_values(["code", "date"])


def margin_events(m: pd.DataFrame) -> pd.DataFrame:
    """Jede Änderung der Maintenance-Margin je Rohstoff: Datum (wirksam), alt, neu, Änderung %."""
    rows = []
    for code, g in m.groupby("code"):
        g = g.sort_values("date")
        ch = g["maintenance"].pct_change()
        for (_, r), c in zip(g.iterrows(), ch):
            if np.isfinite(c) and c != 0:
                rows.append({"date": r["date"], "code": code, "maintenance": r["maintenance"], "change": c,
                             "typ": "Erhöhung" if c > 0 else "Senkung"})
    return pd.DataFrame(rows, columns=["date", "code", "maintenance", "change", "typ"])


# ---------------------------------------------------------------- Features
def _pct(s: pd.Series) -> pd.Series:
    """Perzentil (0–100) des aktuellen Werts gegen die letzten 3 Jahre – nur Vergangenheit."""
    return s.rolling(PCT_WIN, min_periods=250).rank(pct=True) * 100


def _corwin_schultz(h: pd.Series, lo: pd.Series) -> pd.Series:
    """Bid/Ask-Spread-Schätzung aus Tageshoch/-tief (Corwin & Schultz 2012), negative Werte = 0."""
    b = np.log(h / lo) ** 2
    beta = b + b.shift(1)
    gamma = np.log(np.maximum(h, h.shift(1)) / np.minimum(lo, lo.shift(1))) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return s.clip(lower=0)


def features(px: pd.DataFrame, iv: pd.Series | None = None, cot: pd.DataFrame | None = None,
             margins: pd.DataFrame | None = None, mult: float = 1.0) -> pd.DataFrame:
    d = px.copy()
    r = np.log(d["close"]).diff()
    for n in (5, 10, 20):
        d[f"rv{n}"] = r.rolling(n).std() * np.sqrt(252)
    d["vol_accel"] = d["rv5"] / d["rv20"]
    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["close"].shift()).abs(),
                    (d["low"] - d["close"].shift()).abs()], axis=1).max(axis=1)
    d["atr_exp"] = tr.rolling(14).mean() / tr.rolling(60).mean()
    d["gap"] = (d["open"] - d["close"].shift()).abs() / tr.rolling(20).mean()
    d["spread"] = _corwin_schultz(d["high"], d["low"]).rolling(20, min_periods=10).mean()
    d["vol_anom"] = d["volume"] / d["volume"].rolling(60, min_periods=20).median()
    if iv is not None and len(iv):
        ivs = iv.reindex(d.index, method="ffill")
        d["iv"] = ivs
        d["iv_jump"] = ivs / ivs.shift(5) - 1
    if cot is not None and len(cot):
        c = cot.sort_values("date").set_index("date")
        c = c[~c.index.duplicated(keep="last")]
        c.index = c.index + pd.Timedelta(days=3)          # Dienstagsdaten erscheinen Freitag
        net = (c["nc_long"] - c["nc_short"]) / c["oi"]
        cc = pd.DataFrame({"oi": c["oi"], "oi_chg4": c["oi"].pct_change(4), "net_spec": net})
        cc = cc.reindex(cc.index.union(d.index)).ffill().reindex(d.index)
        d[["oi", "oi_chg4", "net_spec"]] = cc[["oi", "oi_chg4", "net_spec"]]
        # Extremität: Abstand vom rollenden 3-Jahres-Median (wöchentlich ≈ 156 Wochen)
        med = cc["net_spec"].rolling(PCT_WIN, min_periods=250).median()
        d["spec_extreme"] = (cc["net_spec"] - med).abs()
    if margins is not None and len(margins):
        mm = margins.set_index("date")["maintenance"].sort_index()
        mm = mm[~mm.index.duplicated(keep="last")]
        d["margin"] = mm.reindex(mm.index.union(d.index)).ffill().reindex(d.index)
        # Deckung: Margin ÷ (Kontraktwert × 99-%-Bewegung über 3 Tage)
        move = r.rolling(60, min_periods=20).std() * np.sqrt(3) * 2.33
        d["coverage"] = d["margin"] / (d["close"] * mult * move)
    return d


def score(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()

    def avg(cols):
        p = [_pct(d[c]) for c in cols if c in d and d[c].notna().sum() > 250]
        return pd.concat(p, axis=1).mean(axis=1) if p else pd.Series(np.nan, index=d.index)
    d["s_vol"] = avg(["rv10", "vol_accel", "atr_exp", "iv_jump"])
    if "oi_chg4" in d:
        d["oi_chg4_abs"] = d["oi_chg4"].abs()
    d["s_pos"] = avg(["oi_chg4_abs", "spec_extreme"])
    d["s_liq"] = avg(["spread", "vol_anom", "gap"])
    d["s_margin"] = (100 - _pct(d["coverage"])) if "coverage" in d and d["coverage"].notna().sum() > 250 \
        else pd.Series(np.nan, index=d.index)
    parts = pd.DataFrame({k: d[f"s_{k}"] for k in WEIGHTS})
    w = pd.DataFrame({k: np.where(parts[k].notna(), WEIGHTS[k], 0.0) for k in WEIGHTS}, index=d.index)
    d["score"] = (parts.fillna(0) * w).sum(axis=1) / w.sum(axis=1).replace(0, np.nan)
    return d


def warnings(d: pd.DataFrame) -> list[str]:
    """Statistische Warnungen (KEINE offizielle Ankündigung) für den letzten Tag."""
    r = d.iloc[-1]
    out = []
    pv = lambda c: _pct(d[c]).iloc[-1] if c in d and d[c].notna().sum() > 250 else np.nan  # noqa: E731
    if pv("vol_accel") >= 95:
        out.append("Volatilität beschleunigt stark (RV5/RV20 im obersten 5 %)")
    if "oi_chg4_abs" in d and pv("oi_chg4_abs") >= 95:
        out.append("Open Interest verändert sich extrem (4 Wochen)")
    if pv("spread") >= 90 or pv("gap") >= 95:
        out.append("Liquidität verschlechtert sich (Spread-Schätzung/Kurslücken)")
    if "coverage" in d and pv("coverage") <= 10:
        out.append("Margin deckt die aktuelle Bewegung nur noch knapp")
    n_hi = sum(1 for k in WEIGHTS if np.isfinite(r.get(f"s_{k}", np.nan)) and r[f"s_{k}"] >= 75)
    if n_hi >= 2:
        out.append(f"{n_hi} Risikobereiche gleichzeitig hoch")
    return out


def build(px: dict, iv: dict, cot: pd.DataFrame | None, margins: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    out = {}
    for code, m in MARKETS.items():
        if code not in px:
            continue
        c = cot[cot["code"] == m["cot"]] if cot is not None and len(cot) else None
        mg = margins[margins["code"] == code] if margins is not None and len(margins) else None
        out[code] = score(features(px[code], iv.get(m["iv"]) if m["iv"] else None, c, mg, m["mult"]))
    return out


def ranking(res: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for code, d in res.items():
        r = d.iloc[-1]
        rows.append({"Rohstoff": MARKETS[code]["name"], "code": code, "Score": r["score"], "Stufe": level(r["score"]),
                     "Volatilität": r["s_vol"], "Positionierung": r["s_pos"], "Liquidität": r["s_liq"],
                     "Margin-Deckung": r["s_margin"], "RV10": r["rv10"], "Δ Score 5 T.": r["score"] - d["score"].iloc[-6],
                     "Warnungen": len(warnings(d))})
    return pd.DataFrame(rows).sort_values("Score", ascending=False)


# ---------------------------------------------------------------- Test gegen echte Margin-Erhöhungen (Stufe 2)
def evaluate(res: dict[str, pd.DataFrame], events: pd.DataFrame, horizons=(5, 10, 20)) -> pd.DataFrame:
    """Sagt der Score Erhöhungen in den nächsten N Handelstagen voraus? Gepoolt über alle Rohstoffe."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows = []
    for h in horizons:
        ys, ss = [], []
        for code, d in res.items():
            ev = events[(events["code"] == code) & (events["typ"] == "Erhöhung")]["date"]
            if ev.empty:
                continue
            idx = d.index
            y = pd.Series(0, index=idx)
            for t in ev:
                pos = idx.searchsorted(t)                   # Tage vor dem Wirksamwerden
                y.iloc[max(pos - h, 0):pos] = 1
            ok = d["score"].notna() & (idx >= ev.min() - pd.Timedelta(days=365))
            ys.append(y[ok]); ss.append(d["score"][ok])
        if not ys:
            continue
        y, s = pd.concat(ys), pd.concat(ss)
        base = y.mean()
        hi = s >= 61
        rows.append({"Horizont": f"{h} Tage", "Tage": len(y), "Basisrate": base,
                     "PR-AUC": average_precision_score(y, s), "ROC-AUC": roc_auc_score(y, s) if y.nunique() > 1 else np.nan,
                     "Präzision bei Score ≥ 61": y[hi].mean() if hi.any() else np.nan,
                     "Lift": (y[hi].mean() / base) if hi.any() and base > 0 else np.nan,
                     "Anteil Tage ≥ 61": hi.mean()})
    return pd.DataFrame(rows)


def event_study(res: dict[str, pd.DataFrame], events: pd.DataFrame, after: int = 10) -> pd.DataFrame:
    """Was passierte nach bestätigten Erhöhungen? Kurs, Vola, Open Interest (wöchentlich) in den N Tagen danach."""
    rows = []
    for _, e in events[events["typ"] == "Erhöhung"].iterrows():
        d = res.get(e["code"])
        if d is None:
            continue
        pos = d.index.searchsorted(e["date"])
        if pos <= 0 or pos + after >= len(d):
            continue
        a, b = d.iloc[pos - 1], d.iloc[pos + after]
        rows.append({"Datum": e["date"].date(), "Rohstoff": MARKETS[e["code"]]["name"], "Erhöhung": e["change"],
                     f"Kurs {after} T.": b["close"] / a["close"] - 1,
                     f"Vola vorher→nachher": (b["rv10"] / a["rv10"] - 1) if a["rv10"] else np.nan,
                     f"OI {after} T.": (b["oi"] / a["oi"] - 1) if "oi" in d and a.get("oi") else np.nan,
                     "Score am Vortag": a["score"]})
    return pd.DataFrame(rows)
