"""BTC Multi-Timeframe-Wahrscheinlichkeit: viele Indikatoren je Zeiteinheit → kalibrierte Aufwärts-Wahrscheinlichkeit.

Je Zeiteinheit (5m, 15m, 1h, 4h, 1d) werden aus öffentlichen Binance-Spot-Kerzen Indikatoren berechnet
(Trend/EMA-Struktur, Momentum/RSI, Spot-CVD aus dem Taker-Volumen, Range-Position, Volumen, Volatilität,
Regime). Eine logistische Regression schätzt daraus, wie wahrscheinlich BTC nach `horizon` Kerzen höher steht.

Ehrlichkeit vor Optik: Die angezeigte Trefferquote stammt aus einem Walk-Forward-Test (das Modell sieht nur
Vergangenheit, mit Lücke von `horizon` Kerzen zwischen Training und Test). Hat ein Timeframe im Test keinen
Vorteil (AUC unter MIN_AUC), wird das deutlich markiert – die Zahl ist dann kaum besser als ein Münzwurf.

Nicht enthalten (braucht Hyblock-API): Wal-/Retail-CVD nach Ordergrösse, Liquidation-Levels/Heatmap, Funding,
True Retail Accounts. Das CVD hier ist das gesamte Binance-Spot-Taker-Delta (alle Ordergrössen).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.crypto.btc_signal import fetch_klines

MIN_AUC = 0.53          # darunter: kein verlässlicher Vorteil
BULL, BEAR = 0.55, 0.45  # Schwellen für bullish / bärisch


@dataclass(frozen=True)
class TF:
    key: str
    label: str
    days: int          # Historie für Training/Test
    horizon: int       # Prognose-Horizont in Kerzen
    horizon_label: str
    ttl: int           # Cache-Dauer in Sekunden
    view_bars: int     # Kerzen im Chart


TFS: dict[str, TF] = {t.key: t for t in [
    TF("5m", "5 Min", 12, 12, "1 Std", 30, 288),
    TF("15m", "15 Min", 40, 16, "4 Std", 30, 288),
    TF("1h", "1 Std", 180, 24, "1 Tag", 60, 240),
    TF("4h", "4 Std", 700, 18, "3 Tage", 300, 240),
    TF("1d", "1 Tag", 2600, 7, "1 Woche", 900, 365),
]}

FEATURES = ["r1", "r5", "r20", "ema20_d", "ema50_d", "ema200_d", "ema50_slope", "rsi", "cvd5", "cvd20",
            "absorption", "range_pos", "vol_z", "atr_pct", "regime"]


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Indikatoren je Kerze – nur aus Daten bis zu dieser Kerze (kein Blick in die Zukunft)."""
    d = df.copy()
    c, qv = d["close"], d["quote_volume"].replace(0, np.nan)
    lr = np.log(c)
    d["r1"], d["r5"], d["r20"] = lr.diff(1), lr.diff(5), lr.diff(20)
    d["ema20"], d["ema50"], d["ema200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    for n in (20, 50, 200):
        d[f"ema{n}_d"] = c / d[f"ema{n}"] - 1
    d["ema50_slope"] = d["ema50"] / d["ema50"].shift(10) - 1
    d["rsi"] = rsi(c)
    # Spot-CVD normiert: Netto-Taker-Delta / Umsatz (−1 = nur Verkäufer, +1 = nur Käufer)
    d["cvd5"] = d["delta"].rolling(5).sum() / qv.rolling(5).sum()
    d["cvd20"] = d["delta"].rolling(20).sum() / qv.rolling(20).sum()
    d["absorption"] = np.where(d["r20"] < 0, d["cvd20"], 0.0)       # Preis fällt, Spot kauft
    hi, lo = d["high"].rolling(50).max(), d["low"].rolling(50).min()
    d["range_pos"] = (c - lo) / (hi - lo).replace(0, np.nan)
    lv = np.log(qv)
    d["vol_z"] = (lv - lv.rolling(50).mean()) / lv.rolling(50).std()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - c.shift()).abs(), (d["low"] - c.shift()).abs()], axis=1).max(axis=1)
    d["atr_pct"] = tr.ewm(alpha=1 / 14, adjust=False).mean() / c
    e20_up = d["ema20"] > d["ema20"].shift(3)
    d["regime"] = np.select([(c > d["ema20"]) & (d["ema20"] > d["ema50"]) & e20_up,
                             (c < d["ema20"]) & (d["ema20"] < d["ema50"]) & ~e20_up], [1, -1], 0)
    return d


def add_target(d: pd.DataFrame, horizon: int) -> pd.DataFrame:
    out = d.copy()
    fwd = out["close"].shift(-horizon) / out["close"] - 1
    out["fwd"] = fwd
    out["y"] = (fwd > 0).astype(float).where(fwd.notna())
    return out


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500))


def walk_forward(d: pd.DataFrame, horizon: int, folds: int = 5, test_share: float = 0.5) -> pd.Series:
    """Out-of-Sample-Wahrscheinlichkeiten: die zweite Hälfte der Daten in `folds` Blöcken, jeweils trainiert auf
    allem davor (mit `horizon` Kerzen Abstand, damit kein Ziel ins Training leckt)."""
    lab = d.dropna(subset=FEATURES + ["y"])
    oos = pd.Series(np.nan, index=d.index)
    n = len(lab)
    start = int(n * (1 - test_share))
    if n < 300 or start < 150:
        return oos
    edges = np.linspace(start, n, folds + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        train = lab.iloc[: max(0, a - horizon)]
        test = lab.iloc[a:b]
        if len(train) < 150 or train["y"].nunique() < 2 or test.empty:
            continue
        m = _model().fit(train[FEATURES], train["y"])
        oos.loc[test.index] = m.predict_proba(test[FEATURES])[:, 1]
    return oos


def evaluate(d: pd.DataFrame, oos: pd.Series) -> dict:
    t = d.assign(p=oos).dropna(subset=["p", "y"])
    if len(t) < 50:
        return {"n": len(t), "auc": np.nan, "acc": np.nan, "base": np.nan, "brier": np.nan,
                "bull_n": 0, "bull_hit": np.nan, "bear_n": 0, "bear_hit": np.nan, "edge": False}
    y, p = t["y"], t["p"]
    auc = roc_auc_score(y, p) if y.nunique() > 1 else np.nan
    bull, bear = t[p > BULL], t[p < BEAR]
    return {"n": len(t), "auc": float(auc), "acc": float(((p > 0.5) == (y == 1)).mean()),
            "base": float(y.mean()), "brier": float(((p - y) ** 2).mean()),
            "bull_n": len(bull), "bull_hit": float(bull["y"].mean()) if len(bull) else np.nan,
            "bear_n": len(bear), "bear_hit": float(1 - bear["y"].mean()) if len(bear) else np.nan,
            "edge": bool(auc == auc and auc >= MIN_AUC)}


def checklist(row: pd.Series) -> list[dict]:
    """Einzelne Indikatoren der aktuellen Kerze als bullish / neutral / bärisch."""
    def st(v, bull, bear):
        return "bullish" if bull(v) else "bärisch" if bear(v) else "neutral"
    items = [
        ("Regime (EMA20/50 + Steigung)", row["regime"], lambda v: v > 0, lambda v: v < 0,
         {1: "bullish", 0: "neutral", -1: "bärisch"}.get(int(row["regime"]), "–")),
        ("Preis vs. EMA 200", row["ema200_d"], lambda v: v > 0, lambda v: v < 0, f"{row['ema200_d'] * 100:+.1f} %"),
        ("EMA 50 Steigung", row["ema50_slope"], lambda v: v > 0.001, lambda v: v < -0.001,
         f"{row['ema50_slope'] * 100:+.2f} %"),
        ("RSI 14", row["rsi"], lambda v: 50 < v < 70, lambda v: 30 < v < 50, f"{row['rsi']:.0f}"),
        ("Spot-CVD (20 Kerzen)", row["cvd20"], lambda v: v > 0.02, lambda v: v < -0.02, f"{row['cvd20'] * 100:+.1f} %"),
        ("Spot-CVD (5 Kerzen)", row["cvd5"], lambda v: v > 0.02, lambda v: v < -0.02, f"{row['cvd5'] * 100:+.1f} %"),
        ("Absorption (Preis ↓, Spot kauft)", row["absorption"], lambda v: v > 0.02, lambda v: False,
         "ja" if row["absorption"] > 0.02 else "nein"),
        ("Position in 50-Kerzen-Range", row["range_pos"], lambda v: v > 0.6, lambda v: v < 0.4,
         f"{row['range_pos'] * 100:.0f} %"),
    ]
    return [{"Indikator": n, "Wert": txt, "Zustand": st(v, b, s)} for n, v, b, s, txt in items]


def label(p: float) -> str:
    if p != p:
        return "–"
    return "bullish" if p > BULL else "bärisch" if p < BEAR else "neutral"


def analyze(df: pd.DataFrame, tf: TF) -> dict:
    """Komplette Auswertung einer Zeiteinheit aus Binance-Kerzen (Spalten wie btc_signal.to_frame)."""
    d = add_target(features(df), tf.horizon)
    closed = d[d["closed"]] if "closed" in d else d
    oos = walk_forward(closed, tf.horizon)
    ev = evaluate(closed, oos)
    lab = closed.dropna(subset=FEATURES + ["y"])
    last = closed.dropna(subset=FEATURES).iloc[-1]
    prob = np.nan
    coefs = {}
    if len(lab) >= 150 and lab["y"].nunique() > 1:
        m = _model().fit(lab[FEATURES], lab["y"])
        prob = float(m.predict_proba(last[FEATURES].to_frame().T.astype(float))[:, 1][0])
        coefs = dict(zip(FEATURES, m[-1].coef_[0]))
    d["p_oos"] = oos
    return {"tf": tf, "frame": d, "last": last, "prob": prob, "label": label(prob), "eval": ev,
            "checks": checklist(last), "coefs": coefs}


def summary(results: dict[str, dict]) -> tuple[str, str]:
    """Gesamtbild aus übergeordneten (4h, 1d) und kurzen (5m, 15m) Zeiteinheiten. Rückgabe: (Ampel, Text)."""
    def avg(keys):
        v = [results[k]["prob"] for k in keys if k in results and results[k]["prob"] == results[k]["prob"]]
        return float(np.mean(v)) if v else np.nan
    htf, mid, ltf = avg(["4h", "1d"]), avg(["1h"]), avg(["5m", "15m"])
    if htf != htf:
        return "neutral", "Zu wenige Daten für ein Gesamtbild."
    up_h, up_l = htf > 0.5, ltf > 0.5 if ltf == ltf else None
    if htf > BULL and (ltf != ltf or ltf > 0.5):
        return "bullish", "Übergeordnet und kurzfristig bullish – Trend und Timing stimmen überein."
    if htf < BEAR and (ltf != ltf or ltf < 0.5):
        return "bärisch", "Übergeordnet und kurzfristig bärisch – Trend und Timing stimmen überein."
    if up_h and up_l is False:
        return "neutral", ("Pullback im übergeordneten Aufwärtstrend: 4h/1d bullish, 5m/15m bärisch. "
                           "Auf Long-Trigger warten (Sweep + Regime-Wechsel), nicht in den Abverkauf kaufen.")
    if not up_h and up_l:
        return "neutral", ("Gegenbewegung im übergeordneten Abwärtstrend: 4h/1d bärisch, 5m/15m bullish. "
                           "Eher Short-Zone abwarten als Long jagen.")
    return "neutral", f"Kein klares Bild (4h/1d {htf:.0%}, 1h {mid:.0%}, 5m/15m {ltf:.0%}). Abwarten."


def load(tf: TF) -> pd.DataFrame:
    return fetch_klines("BTCUSDT", days=tf.days, interval=tf.key)
