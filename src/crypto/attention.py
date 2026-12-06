"""Aufmerksamkeits-Warnung: Wikipedia-Aufrufe «Bitcoin» als Zeichen, dass eine grosse Bewegung kommt.

Keine Richtungs-Stimme im Konsens (Spitzen kommen an Tops UND an Panik-Böden). Einordnung VORHER festgelegt:
- Spitze  = log-Aufrufe ≥ 2 Standardabweichungen über dem 365-T.-Schnitt (Wert vom Vortag, nur Vergangenheit)
- Euphorie (Top-Warnung)   = Spitze und Kurs ≤ 5 % unter dem 30-T.-Hoch
- Panik (Boden-Hinweis)    = Spitze und Kurs ≥ 15 % unter dem 30-T.-Hoch
- sonst                    = Spitze ohne klare Lage
Liegt bewusst NICHT in konsens.py (Freeze-Fingerabdruck der Regeln bleibt gleich).
"""
from __future__ import annotations

import httpx
import numpy as np
import pandas as pd

Z_SPIKE = 2.0
NEAR_HIGH = 0.95
PANIC = 0.85
GAP = 10
CTX = {"euphorie": ("🔴 Euphorie-Spitze", "Top-Warnung", "Short"),
       "panik": ("🟢 Panik-Spitze", "Boden-Hinweis", "Long"),
       "neutral": ("⚪ Spitze ohne klare Lage", "nur Risiko", None)}


def fetch_wiki() -> pd.Series:
    from src.crypto.feature_lab import UA, _wiki
    with httpx.Client(timeout=40, follow_redirects=True, headers=UA) as c:
        s = _wiki(c)
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s.sort_index()


def build(wiki: pd.Series, close: pd.Series) -> pd.DataFrame:
    close = close.copy()
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    d = pd.DataFrame({"close": close})
    lw = np.log(wiki.where(wiki > 0)).reindex(d.index).shift(1)            # Vortag (Tag ist erst danach komplett)
    r = lw.rolling(365, min_periods=180)
    d["wz"] = (lw - r.mean()) / r.std()
    spike = d["wz"] >= Z_SPIKE
    d["start"] = spike & ~spike.shift(1, fill_value=False).rolling(GAP, min_periods=1).max().astype(bool)
    hi30 = close.rolling(30, min_periods=20).max()
    d["ctx"] = np.select([close >= hi30 * NEAR_HIGH, close <= hi30 * PANIC], ["euphorie", "panik"], "neutral")
    lr = np.log(close).diff()
    d["f7"] = close.shift(-8) / close.shift(-1) - 1
    d["f30"] = close.shift(-31) / close.shift(-1) - 1
    d["vol_next"] = lr[::-1].rolling(30).std()[::-1].shift(-1) * np.sqrt(365)
    d["vol_med"] = (lr.rolling(30).std() * np.sqrt(365)).rolling(365, min_periods=180).median()
    d["move30"] = d["f30"].abs()
    return d


def stats(d: pd.DataFrame) -> pd.DataFrame:
    """Je Lage: Fälle, 30 T. höher, Ø 30 T., Treffer in erwarteter Richtung, Schwankung danach vs. normal, Hälften."""
    s = d.dropna(subset=["wz"])
    if s.empty:
        return pd.DataFrame()
    mid = s.index[0] + (s.index[-1] - s.index[0]) / 2
    base_move = s["move30"].median()
    rows = []
    for key, (name, meaning, side) in CTX.items():
        e = s[s["start"] & s["ctx"].eq(key)].dropna(subset=["f30"])
        if side == "Short":
            hit = (e["f30"] < 0)
        elif side == "Long":
            hit = (e["f30"] > 0)
        else:
            hit = pd.Series(dtype=bool)
        h1, h2 = e[e.index < mid], e[e.index >= mid]
        sg = -1 if side == "Short" else 1
        rows.append({"Lage": name, "Bedeutung": meaning, "Fälle": len(e),
                     "30 T. höher": (e["f30"] > 0).mean() if len(e) else np.nan,
                     "Ø 30 T.": e["f30"].mean() if len(e) else np.nan,
                     "Treffer (erwartete Richtung)": hit.mean() if len(hit) else np.nan,
                     "1. Hälfte Ø in Richtung": (h1["f30"] * sg).mean() if side and len(h1) else np.nan,
                     "2. Hälfte Ø in Richtung": (h2["f30"] * sg).mean() if side and len(h2) else np.nan,
                     "Bewegung 30 T. (Median)": e["move30"].median() if len(e) else np.nan,
                     "Bewegung normal": base_move})
    allx = s.dropna(subset=["f30"])
    rows.append({"Lage": "Alle Tage (Basis)", "Bedeutung": "", "Fälle": len(allx),
                 "30 T. höher": (allx["f30"] > 0).mean(), "Ø 30 T.": allx["f30"].mean(),
                 "Bewegung 30 T. (Median)": base_move, "Bewegung normal": base_move})
    return pd.DataFrame(rows)


def status(d: pd.DataFrame) -> dict:
    s = d.dropna(subset=["wz"])
    if s.empty:
        return {}
    t = s.index[-1]
    rec = s.loc[t - pd.Timedelta(days=GAP):]
    st_ = rec[rec["start"]]
    active = bool((rec["wz"] >= Z_SPIKE).any())
    ctx = st_["ctx"].iloc[-1] if len(st_) else (rec.loc[rec["wz"] >= Z_SPIKE, "ctx"].iloc[-1] if active else None)
    return {"t": t, "wz": float(s["wz"].iloc[-1]), "active": active, "ctx": ctx,
            "since": st_.index[-1] if len(st_) else None}
